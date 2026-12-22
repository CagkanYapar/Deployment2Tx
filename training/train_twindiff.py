#!/usr/bin/env python3
"""TwinDiff training: direct epsilon- or clean-field (x0)-prediction diffusion on the reference pairs (Section 6.4).

Each optimization example uses ONE timestep, ONE noise draw and ONE network
forward pass. Complete reverse trajectories occur only in held-out validation.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.diffusion_2tx import create_diffusion_2tx_model  # noqa: E402
from data.release import Release, joint_metric  # noqa: E402
from training.twindiff_common import (METRICS, RADIONET, SIZE,  # noqa: E402
                       Diffusion, PairDataset, RadioScorer, evaluate_candidates,
                       load_checkpoint, log, make_splits, save_checkpoint,
                       seed_everything, seed_for, seed_worker, write_json)


def train_epoch(model, loader, optimizer, diffusion, device, prediction_type,
                weighting='uniform', gamma=5.0, log_every=100):
    model.train()
    total, count = 0.0, 0
    start = time.perf_counter()
    for index, (building, _, fields, cities) in enumerate(loader):
        building, fields = building.to(device), fields.to(device)
        t = torch.randint(diffusion.steps, (len(fields),), device=device)
        noise = torch.randn_like(fields)
        noisy = diffusion.add_noise(fields, noise, t)
        optimizer.zero_grad(set_to_none=True)
        pred = model(building, noisy, t, [loader.dataset.metric] * len(fields))
        loss = diffusion.loss(pred, fields, noise, t, prediction_type, weighting, gamma)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss at cities {}'.format(cities))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError('Non-finite gradients at cities {}'.format(cities))
        optimizer.step()
        total += loss.item() * len(fields)
        count += len(fields)
        if (index + 1) % log_every == 0 or index + 1 == len(loader):
            log('  Train {}/{} batches; loss={:.7g}; {:.0f}s'.format(
                index + 1, len(loader), total / count, time.perf_counter() - start))
    if not count:
        raise ValueError('Training loader is empty.')
    return total / count


@torch.no_grad()
def validate_denoising(model, loader, diffusion, device, prediction_type,
                       seed, weighting='uniform', gamma=5.0):
    model.eval()
    total_loss, total_field, count = 0.0, 0.0, 0
    for building, _, fields, cities in loader:
        building, fields = building.to(device), fields.to(device)
        noises, times = [], []
        for city in cities:
            rng = torch.Generator().manual_seed(seed_for(seed, city, 0, 'validation_loss'))
            times.append(torch.randint(diffusion.steps, (1,), generator=rng).item())
            noises.append(torch.randn(2, SIZE, SIZE, generator=rng))
        noise = torch.stack(noises).to(device)
        t = torch.tensor(times, device=device, dtype=torch.long)
        noisy = diffusion.add_noise(fields, noise, t)
        pred = model(building, noisy, t, [loader.dataset.metric] * len(fields))
        loss = diffusion.loss(pred, fields, noise, t, prediction_type, weighting, gamma)
        a, s = diffusion.coefficients(t)
        clean_pred = (noisy - s * pred) / a if prediction_type == 'epsilon' else pred
        # Diagnostic only; the training objective above is ordered and unclipped.
        field_mse = (clean_pred - fields).square().flatten(1).mean(1)
        if not torch.isfinite(loss) or not torch.isfinite(field_mse).all():
            raise FloatingPointError('Non-finite validation output.')
        total_loss += loss.item() * len(fields)
        total_field += field_mse.sum().item()
        count += len(fields)
    return {'native_loss': total_loss / count, 'ordered_clean_mse': total_field / count}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prediction-type', choices=['epsilon', 'x0'], required=True)
    p.add_argument('--metric-name', required=True,
                   help='objective: SNR-Cov, SINR-Cov, SINR-Sum, SINR-Cap (or the generator name)')
    p.add_argument('--save-dir', type=Path, required=True, help='Must not already exist, including on resume.')
    p.add_argument('--data-root', type=Path, required=True, help='release root (RadioMapSeerDeployment2Tx)')
    p.add_argument('--buildings-dir', type=Path, required=True, help='city maps (buildings.zip of the DataPort page)')
    p.add_argument('--radionet-path', type=Path, default=RADIONET, help='SAIPP-Net checkpoint')
    p.add_argument('--split-file', type=Path, help='Use a previously saved splits.json instead of rediscovering IDs.')
    p.add_argument('--max-building-id', type=int, default=59999)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--evaluation-seed', type=int, default=2026)
    p.add_argument('--num-epochs', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--loss-weighting', choices=['uniform', 'equivalent-epsilon', 'min-snr'], default='uniform')
    p.add_argument('--snr-gamma', type=float, default=5.0)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--diffusion-steps', type=int, default=1000)
    p.add_argument('--inference-steps', type=int, default=50)
    p.add_argument('--val-interval', type=int, default=10)
    p.add_argument('--val-limit', type=int, default=1000)
    p.add_argument('--train-limit', type=int, default=0, help='Optional smoke-test limit; 0 uses all training cities.')
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--checkpoint-interval', type=int, default=50)
    p.add_argument('--skip-radio-val', action='store_true', help='For a local smoke test only; no best_metric.pt will be created.')
    p.add_argument('--resume', type=Path, help='Trusted v1 checkpoint; writes all continuation files into a NEW save-dir.')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    args.metric_name = joint_metric(args.metric_name)
    positive = ('num_epochs', 'batch_size', 'cpu_threads', 'val_interval',
                'val_limit', 'log_every', 'checkpoint_interval', 'snr_gamma')
    for name in positive:
        if getattr(args, name) <= 0:
            p.error('--{} must be positive'.format(name.replace('_', '-')))
    if args.num_workers < 0 or args.train_limit < 0:
        p.error('num-workers and train-limit must be nonnegative')
    if not 1 <= args.inference_steps <= args.diffusion_steps:
        p.error('inference-steps must be in [1, diffusion-steps]')
    return args


def main():
    args = parse_args()
    # Never use an existing run folder. Originals and previous experiments are read-only.
    if args.save_dir.exists():
        raise FileExistsError('Refusing to reuse {}. Choose a NEW save-dir.'.format(args.save_dir))
    args.save_dir.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update(version=1, img_size=SIZE, target_range=[0.0, 1.0],
                  clip_clean=True, architecture='uploaded_diffusion_concat',
                  training_samples_per_example=1, torch_version=torch.__version__)
    write_json(args.save_dir / 'config.json', config)
    log('NEW run: {}\nPrediction: {}; metric: {}; image: 150x150'.format(
        args.save_dir, args.prediction_type, args.metric_name))
    log('Training: one noise/time draw and one forward pass per example. Held-out sampling K=1.')
    seed_everything(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type == 'cuda':
        log('GPU: {}'.format(torch.cuda.get_device_name(device)))
        torch.backends.cudnn.benchmark = False
    release = Release(args.data_root, args.buildings_dir)
    resume = load_checkpoint(args.resume, 'cpu') if args.resume else None
    if resume is not None:
        if resume.get('version') != 1:
            raise ValueError('Resume accepts v1 checkpoints only. Legacy checkpoints can be evaluated separately.')
        old = resume['config']
        for key in ('prediction_type', 'metric_name', 'diffusion_steps', 'loss_weighting',
                    'snr_gamma', 'batch_size', 'lr', 'weight_decay', 'num_epochs', 'seed',
                    'split_seed', 'train_limit', 'data_root', 'buildings_dir'):
            if config[key] != old[key]:
                raise ValueError('Resume configuration mismatch for {}: {} versus {}'.format(key, config[key], old[key]))
        split_path = args.split_file or Path(old['save_dir']) / 'splits.json'
    else:
        split_path = args.split_file
    if split_path:
        with split_path.open() as stream:
            splits = json.load(stream)
    else:
        splits = make_splits(release, args.metric_name, args.max_building_id, args.split_seed)
    for key in ('train', 'val', 'test'):
        if not splits.get(key):
            raise ValueError('Empty or absent {} split'.format(key))
    if (set(splits['train']) & set(splits['val']) or set(splits['train']) & set(splits['test'])
            or set(splits['val']) & set(splits['test'])):
        raise ValueError('Train/val/test IDs overlap.')
    write_json(args.save_dir / 'splits.json', splits)
    train_ids = splits['train'][:args.train_limit] if args.train_limit else splits['train']
    # Fixed, representative subset sampled once, not the first lexically sorted city IDs.
    rng = np.random.RandomState(args.evaluation_seed)
    val_ids = list(rng.permutation(splits['val'])[:args.val_limit])
    write_json(args.save_dir / 'validation_ids.json', val_ids)
    training = PairDataset(train_ids, release, args.metric_name, augment=True)
    validation = PairDataset(val_ids, release, args.metric_name, augment=False)
    order_rng = torch.Generator().manual_seed(args.seed)
    loader_opts = dict(num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                       worker_init_fn=seed_worker, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                              generator=order_rng, **loader_opts)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False, **loader_opts)
    model = create_diffusion_2tx_model(img_size=SIZE).to(device)
    diffusion = Diffusion(args.diffusion_steps, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs, eta_min=1e-6)
    first_epoch, best_metric, best_loss = 1, -float('inf'), float('inf')
    if resume is not None:
        model.load_state_dict(resume['model_state_dict'])
        optimizer.load_state_dict(resume['optimizer_state_dict'])
        lr_schedule.load_state_dict(resume['scheduler_state_dict'])
        first_epoch = resume['epoch'] + 1
        # The continuation writes to a new directory: select the best within
        # this segment so it always has its own usable best checkpoints.
        # Previous best models remain available in the original run folder.
        torch.set_rng_state(resume['torch_rng'])
        random.setstate(resume['python_rng'])
        np.random.set_state(resume['numpy_rng'])
        order_rng.set_state(resume['loader_rng'])
        if device.type == 'cuda' and resume['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(resume['cuda_rng'])
        if first_epoch > args.num_epochs:
            raise ValueError('Checkpoint already completed the requested training schedule.')
        log('Resuming epoch {} into NEW directory. Worker augmentation streams restart.'.format(first_epoch))
        log('Best checkpoints will be selected within this continuation; earlier best models remain in their original directory.')
        del resume
    scorer = None if args.skip_radio_val else RadioScorer(
        args.radionet_path, args.buildings_dir, device)
    with (args.save_dir / 'history.jsonl').open('x') as history:
        for epoch in range(first_epoch, args.num_epochs + 1):
            start = time.perf_counter()
            loss = train_epoch(model, train_loader, optimizer, diffusion, device,
                                args.prediction_type, args.loss_weighting, args.snr_gamma, args.log_every)
            lr_schedule.step()
            record = {'epoch': epoch, 'training_loss': loss, 'lr': optimizer.param_groups[0]['lr']}
            improved_loss, improved_metric = False, False
            if epoch == first_epoch or epoch % args.val_interval == 0 or epoch == args.num_epochs:
                val = validate_denoising(model, val_loader, diffusion, device, args.prediction_type,
                                         args.evaluation_seed, args.loss_weighting, args.snr_gamma)
                record['validation'] = val
                if val['native_loss'] < best_loss:
                    best_loss, improved_loss = val['native_loss'], True
                if scorer is not None:
                    log('Held-out generation / RadioNet validation, K=1, {} cities'.format(len(val_ids)))
                    radio = evaluate_candidates(model, validation, val_ids, args.metric_name,
                                                 diffusion, args.prediction_type, scorer, device,
                                                 k_values=(1,), inference_steps=args.inference_steps,
                                                 seed=args.evaluation_seed, sample_batch=1)
                    record['radio'] = radio
                    value = radio['by_k']['1']['mean_objective']
                    if value > best_metric:
                        best_metric, improved_metric = value, True
            record['seconds'] = time.perf_counter() - start
            history.write(json.dumps(record, allow_nan=False) + '\n')
            history.flush()
            log('Epoch {}/{}: {}'.format(epoch, args.num_epochs, json.dumps(record)))
            checkpoint = {
                'version': 1, 'epoch': epoch, 'prediction_type': args.prediction_type,
                'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': lr_schedule.state_dict(), 'best_metric': best_metric,
                'best_loss': best_loss, 'config': config,
                'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
                'python_rng': random.getstate(), 'loader_rng': order_rng.get_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
            save_checkpoint(args.save_dir / 'last.pt', checkpoint)
            if improved_loss:
                save_checkpoint(args.save_dir / 'best_denoising.pt', checkpoint)
            if improved_metric:
                save_checkpoint(args.save_dir / 'best_metric.pt', checkpoint)
            if epoch % args.checkpoint_interval == 0:
                save_checkpoint(args.save_dir / 'epoch_{:04d}.pt'.format(epoch), checkpoint)
    log('Finished. Outputs: {}'.format(args.save_dir))


if __name__ == '__main__':
    main()
