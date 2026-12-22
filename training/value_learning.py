"""Training of one value network (the paper's runs), with the checkpoint selection of the paper marked [paper runs]:
the checkpoint is selected during training by the value of the anchor it picks. At every validation (epoch 1,
every 5 epochs and the last, on all 6,000 validation maps, as before) the mean of V(a1)/J* over the maps is
computed from the same forward pass: a1 is the outdoor site with the highest predicted value, V(a1)/J* its
label (the cached V/Q*), i.e. k = 1 of the value-checkpoint screen (pipeline.nms_order ranking; four-head
network: the mean over its four objectives). Only the best checkpoint is kept (best_select.pt; ties keep
the earlier epoch), plus the final weights; the three lowest-loss checkpoints are no longer kept.
Loss, model, optimizer, batch size, augmentation, validation loss, cosine decay over the budget and resume
are unchanged."""
import math
import os
import random
import socket
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import json
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset_value import CachedMaps, read, require  # noqa: E402
from models.discriminative import ValueDCNet  # noqa: E402

NETWORKS = {'all': [0, 1, 2, 3], 'SNR-Cov': [0], 'SINR-Cov': [1], 'SINR-Sum': [2], 'SINR-Cap': [3]}
SEED = 19552026                       # network i uses SEED + i
EPOCHS = 400                          # the paper's value networks


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)

BATCH = 16                 # the pilot's smoke-tested batch on a Quadro RTX 6000
LR, WEIGHT_DECAY, LR_MIN = 1e-3, 1e-4, 1e-6


def loss(pred, target, mask):
    error = (pred - target).abs()
    huber = torch.where(error <= .01, .5 * error.square(), .01 * (error - .005))
    weight = torch.where(target >= .99, 5., 1.) * mask
    denominator = weight.sum((-2, -1))
    require(bool((denominator > 0).all()), 'No feasible pixels in loss.')
    return ((huber * weight).sum((-2, -1)) / denominator).mean()


def seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


def make_loader(run, split, channels, training, seed, workers):
    return DataLoader(CachedMaps(run, split, channels, training), batch_size=BATCH, shuffle=training,
                      num_workers=workers, pin_memory=True, worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(seed))


def environment(device):
    env = dict(torch=str(torch.__version__), numpy=np.__version__, host=socket.gethostname(),
               job=os.environ.get('SLURM_JOB_ID'), device=device)
    if device == 'cuda':
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    return env


def anchor_values(pred, target, mask):
    """[paper runs] V(a1)/J* per map and output channel: the label V/Q* at the outdoor site with the highest
    predicted value (ties: the first in row-major order, as pipeline.nms_order ranks the candidate sites);
    NaN where Q* = 0 (all labels of the map are 0)."""
    m = mask.expand_as(pred)
    a1 = pred.masked_fill(~m, float('-inf')).flatten(2).argmax(-1, keepdim=True)
    value = target.flatten(2).gather(-1, a1)[..., 0]
    q_positive = target.masked_fill(~m, 0.).flatten(2).amax(-1) > 0
    return torch.where(q_positive, value, torch.full_like(value, float('nan'))).double().cpu().numpy()


def validate(model, batches, device):
    """Mean validation loss and [paper runs] V(a1)/J* of every validation map (maps x channels)."""
    model.eval()
    total, count, va1 = 0., 0, []
    with torch.no_grad():
        for x, target, mask in batches:
            x, target, mask = [v.to(device, non_blocking=True) for v in (x, target, mask)]
            pred = model(x)
            value = loss(pred, target, mask)
            require(bool(torch.isfinite(value)), 'Non-finite validation loss.')
            total += value.item() * len(x); count += len(x)
            va1.append(anchor_values(pred, target, mask))
    return total / count, np.concatenate(va1)


def atomic(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def train(run, network, hours=10000, device='cuda', epochs=EPOCHS, workers=3):
    """Trains NETWORKS[network] on all training maps; resumes from networks/<name>/last.pt if present."""
    start = time.monotonic()
    deadline = start + hours * 3600 - 900                         # stop starting epochs 15 min before the limit
    channels = NETWORKS[network]
    index = list(NETWORKS).index(network)
    seed = SEED + index
    out = run / 'networks' / network
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device == 'cuda':
        require(torch.cuda.is_available(), 'No GPU visible.')
        torch.cuda.manual_seed_all(seed)
    save(out / ('environment_%s.json' % os.environ.get('SLURM_JOB_ID', 'local')), environment(device))

    model = ValueDCNet(len(channels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n_train = len(read(str(run / 'ids.json'))['train'])
    steps = epochs * math.ceil(n_train / BATCH)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=LR_MIN)
    history, best, done = [], None, 0
    if (out / 'last.pt').is_file():
        state = torch.load(out / 'last.pt', map_location=device, weights_only=False)
        require(state['network'] == network and state['epochs'] == epochs, 'last.pt belongs to another setting.')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history, best, done = state['history'], state['best'], state['epoch']   # [paper runs] best
        print('Resuming %s after epoch %d' % (network, done), flush=True)
    else:
        # Smoke: one full batch forward/backward before the first epoch (fails fast on memory).
        x, target, mask = next(iter(make_loader(run, 'train', channels, True, seed, 0)))
        x, target, mask = [v.to(device) for v in (x, target, mask)]
        value = loss(model(x), target, mask); value.backward(); optimizer.zero_grad(set_to_none=True)
        require(bool(torch.isfinite(value)), 'Non-finite smoke loss.')
        print('Smoke batch passed: loss %.4e' % value.item(), flush=True)
    status = dict(network=network, channels=channels, epochs=epochs, batch=BATCH, lr=LR, lr_min=LR_MIN,
                  weight_decay=WEIGHT_DECAY, schedule='cosine per step', seed=seed, train_maps=n_train,
                  val_maps=len(read(str(run / 'ids.json'))['val']))
    val_batches = make_loader(run, 'val', channels, False, seed, workers)
    epoch_seconds = 0.
    for epoch in range(done + 1, epochs + 1):
        if epoch_seconds and time.monotonic() + 1.25 * epoch_seconds > deadline:
            save(out / 'training.json', dict(status, status='paused_time_limit', completed_epochs=epoch - 1, best=best))
            print('Paused before epoch %d (time limit); resubmit this network to resume.' % epoch, flush=True)
            return 'paused'
        t0 = time.monotonic()
        model.train(); total = 0.; count = 0
        for x, target, mask in make_loader(run, 'train', channels, True, seed * 1000 + epoch, workers):
            x, target, mask = [v.to(device, non_blocking=True) for v in (x, target, mask)]
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(x), target, mask)
            require(bool(torch.isfinite(value)), 'Non-finite training loss.')
            value.backward(); optimizer.step(); scheduler.step()
            total += value.item() * len(x); count += len(x)
        record = dict(epoch=epoch, train_loss=total / count, lr=scheduler.get_last_lr()[0])
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            vl, va1 = validate(model, val_batches, device)
            record['val_loss'] = vl
            # [paper runs] selection: mean V(a1)/J* over the validation maps (four-head: mean over its objectives)
            with np.errstate(all='ignore'):
                per_objective = [float(v) for v in np.nanmean(va1, axis=0)]
            selection = float(np.mean(per_objective))
            record.update(val_va1=per_objective, val_va1_mean=selection,
                          val_va1_maps=[int(n) for n in np.isfinite(va1).sum(0)])
            if np.isfinite(selection) and (best is None or selection > best['value']):
                atomic(dict(model=model.state_dict(), epoch=epoch, val_loss=vl, value=selection,
                            per_objective=per_objective, network=network, channels=channels), out / 'best_select.pt')
                best = dict(epoch=epoch, value=selection, per_objective=per_objective, val_loss=vl,
                            path=str(out / 'best_select.pt'))
                save(out / 'best_select.json', best)
            record['best_epoch'] = best['epoch'] if best else None
        if epoch == epochs:                                            # [paper runs] final weights
            atomic(dict(model=model.state_dict(), epoch=epoch, network=network, channels=channels),
                   out / ('epoch_%03d.pt' % epoch))
        epoch_seconds = time.monotonic() - t0
        record['epoch_s'] = epoch_seconds
        history.append(record); save(out / 'training_history.json', history)
        atomic(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    epoch=epoch, epochs=epochs, network=network, history=history, best=best), out / 'last.pt')
        print(record, flush=True)
    require(best, 'No finite selection value.')
    save(out / 'training.json', dict(status, status='completed', completed_epochs=epochs, best=best))
    return 'completed'
