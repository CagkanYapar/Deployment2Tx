#!/usr/bin/env python3
"""Fixed-1Tx diffusion model: checkpoint selection and test evaluation (Table 8 of the paper).

Sampler: the DDIM loop of train_fixed_diffusion.sample_diffusion (1,000 training steps, 50 inference steps, eta 0),
with the initial noise of sample s of map b drawn after torch.manual_seed(1000 b + s).
Decoder: the argmax of the sample over the outdoor pixels (city map / 255 <= 0.5), first maximum in row-major order.
Scoring: the stored score map of the map and objective; ratio = 100 * value / score_max. Best of N: the first
maximum of the training objective among samples 0..N-1. Estimator: mean of the per-map ratios (std with ddof 1).

--mode select: one sample per map (s = 0) on all validation maps for each candidate checkpoint (the paper: the best
    and the final weights of a 400- and an 800-epoch run); the candidate with the highest mean ratio is selected.
--mode test: 100 samples per test map with the selected checkpoint; --chunk c --num_chunks n splits the maps.
--mode report: merges the chunk files of --out and prints the row for N = 1, 5, 10, 20, 50, 100.

  python -m evaluation.eval_fixed_diffusion --mode select --data_root R --buildings_dir B --metric_name SINR-Sum \\
      --candidates runs/fd400/best_metric_model.pth runs/fd400/checkpoint_epoch400.pth \\
                   runs/fd800/best_metric_model.pth runs/fd800/checkpoint_epoch800.pth --out results/fd_SINR-Sum
  python -m evaluation.eval_fixed_diffusion --mode test --data_root R --buildings_dir B --metric_name SINR-Sum \\
      --checkpoint runs/fd800/best_metric_model.pth --chunk 0 --num_chunks 6 --out results/fd_SINR-Sum
  python -m evaluation.eval_fixed_diffusion --mode report --metric_name SINR-Sum --out results/fd_SINR-Sum
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, fixed_metric  # noqa: E402
from evaluation import eval_utils as U  # noqa: E402

NS = [1, 5, 10, 20, 50, 100]
CS = U.CS


def decode(m, outdoor):
    """Outdoor argmax, first maximum in row-major order; (-1, -1) if the map has no outdoor pixel."""
    if not outdoor.any():
        return (-1, -1)
    a = m.copy()
    a[~outdoor] = -np.inf
    o = np.unravel_index(int(np.argmax(a)), a.shape)
    return (int(o[0]), int(o[1]))


def best_of_n(vals, best, ns):
    """vals (n, S): the objective's values of the samples; per map and N the first maximum among samples 0..N-1."""
    n = vals.shape[0]
    ratio = np.full((n, len(ns)), np.nan)
    sel = np.full((n, len(ns)), -1, np.int16)
    for j, N in enumerate(ns):
        X = np.where(np.isfinite(vals[:, :N]), vals[:, :N], -np.inf)
        idx = np.argmax(X, 1)
        v = X[np.arange(n), idx]
        ok = np.isfinite(v)
        ratio[:, j] = np.where(ok, 100.0 * v / best, np.nan)
        sel[:, j] = np.where(ok, idx, -1)
    return ratio, sel


class Sampler:
    def __init__(self, steps=50, batch=100, device=None):
        import torch
        from training.train_fixed_diffusion import DDIMScheduler
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.torch = torch
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.sched = DDIMScheduler(num_train_timesteps=1000)
        self.steps, self.batch = steps, batch

    def load(self, path):
        from models.diffusion import create_diffusion_model
        from models.fixed_tx1_model_utils import patch_diffusion
        model = create_diffusion_model(conditioning='concat', img_size=CS)
        patch_diffusion(model, in_channels=3)                       # city map + Tx1 field + noisy target
        ck = self.torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        return model.to(self.device).eval(), int(ck.get('epoch', -1))

    def initial_noise(self, seeds):
        torch = self.torch
        xs = []
        for s in seeds:
            torch.manual_seed(int(s))
            if self.device.type == 'cuda':
                torch.cuda.manual_seed(int(s))
            xs.append(torch.randn(1, 1, CS, CS, device=self.device))
        return torch.cat(xs, 0)

    def sample(self, model, cond, seeds):
        """The loop of sample_diffusion (DDIM, eta 0, criterion 'power') from per-sample seeded noise."""
        torch = self.torch
        x = self.initial_noise(seeds)
        b = cond.size(0)
        step_size = self.sched.num_train_timesteps // self.steps
        with torch.no_grad():
            for t in range(self.sched.num_train_timesteps - 1, 0, -step_size):
                tb = torch.full((b,), t, device=cond.device, dtype=torch.long)
                x = self.sched.step(model(cond, x, tb, ['power'] * b), t, x)
        out = x[:, 0].float().cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError('non-finite values in a generated sample')
        return out


def dataset(release, ids, metric):
    from data.dataset_fixed import FixedTx1Dataset
    ds = FixedTx1Dataset(list(ids), release, metric_name=metric, target_type='tx2_PL', augment=False, use_center=True)
    if len(ds.valid_ids) != len(ids):
        raise RuntimeError('%d of %d maps have missing files' % (len(ids) - len(ds.valid_ids), len(ids)))
    return ds


def pass_one(S, model, release, ids, metric, workers):
    """One sample per map (s = 0), S.batch maps per forward pass; ratio of the objective at the outdoor site."""
    loader = S.torch.utils.data.DataLoader(dataset(release, ids, metric), batch_size=S.batch, shuffle=False,
                                           num_workers=workers)
    ratios = []
    for inputs, _c, _t, bids in loader:
        maps = S.sample(model, inputs.to(S.device), [1000 * int(b) for b in bids])
        for i, b in enumerate(bids):
            o = decode(maps[i], U.outdoor_crop(release, b))
            dec, best = U.fixed_scores(release, b, metric)
            ratios.append(100.0 * dec[o] / best if o[0] >= 0 else np.nan)
    return np.array(ratios)


def select(a, release, metric):
    from data.dataset_fixed import get_fixed_tx1_splits
    S = Sampler(a.steps, a.batch)
    _, val_ids, _ = get_fixed_tx1_splits(release)
    val_ids = val_ids[:a.max_maps] if a.max_maps else val_ids
    res = []
    for path in a.candidates:
        model, epoch = S.load(path)
        t0 = time.time()
        r = pass_one(S, model, release, val_ids, metric, a.num_workers)
        res.append(dict(checkpoint=os.path.abspath(path), epoch=epoch, **U.stats(r)))
        print('%-60s epoch %4d  %.4f%%  (%d maps, %.0f s)' % (path, epoch, res[-1]['mean'], res[-1]['n'],
                                                              time.time() - t0), flush=True)
        del model
    chosen = max(range(len(res)), key=lambda i: res[i]['mean'])
    print('selected: %s' % res[chosen]['checkpoint'])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'selection.json'), 'w') as f:
        json.dump(dict(objective=metric, maps=len(val_ids), candidates=res, selected=res[chosen]), f, indent=1)


def test(a, release, metric):
    from data.dataset_fixed import get_fixed_tx1_splits
    S = Sampler(a.steps, a.batch)
    _, _, test_ids = get_fixed_tx1_splits(release)
    ids = sorted(test_ids, key=int)[a.chunk::a.num_chunks]
    ids = ids[:a.max_maps] if a.max_maps else ids
    model, epoch = S.load(a.checkpoint)
    loader = S.torch.utils.data.DataLoader(dataset(release, ids, metric), batch_size=1, shuffle=False,
                                           num_workers=a.num_workers)
    n, ns = len(ids), a.samples
    out = dict(ids=np.array([int(b) for b in ids]), outdoor=np.full((n, ns, 2), -1, np.int16),
               vals=np.full((n, ns, len(U.FIXED_METRICS)), np.nan), best=np.full((n, len(U.FIXED_METRICS)), np.nan))
    t0 = time.time()
    for pos, (inputs, _c, _t, bids) in enumerate(loader):
        b = str(bids[0])
        cond = inputs.to(S.device)
        seeds = [1000 * int(b) + s for s in range(ns)]
        maps = np.concatenate([S.sample(model, cond.repeat(len(sl), 1, 1, 1), sl)
                               for sl in (seeds[j:j + S.batch] for j in range(0, ns, S.batch))], 0)
        outdoor = U.outdoor_crop(release, b)
        decs = [U.fixed_scores(release, b, m) for m in U.FIXED_METRICS]
        for s in range(ns):
            o = decode(maps[s], outdoor)
            if o[0] >= 0:
                out['outdoor'][pos, s] = o
                out['vals'][pos, s] = [dec[o] for dec, _b in decs]
        out['best'][pos] = [bs for _d, bs in decs]
        if (pos + 1) % 50 == 0:
            print('%d/%d maps, %.0f s' % (pos + 1, n, time.time() - t0), flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'chunk%02d_of_%02d.npz' % (a.chunk, a.num_chunks))
    np.savez_compressed(path, checkpoint=np.array(os.path.abspath(a.checkpoint)), epoch=np.array(epoch),
                        objective=np.array(metric), **out)
    print('wrote %s (%d maps, %.0f s)' % (path, n, time.time() - t0))


def report(a, metric):
    files = sorted(glob.glob(os.path.join(a.out, 'chunk*_of_*.npz')))
    if not files:
        sys.exit('no chunk files in %s' % a.out)
    zs = [np.load(f) for f in files]
    if len({str(z['objective']) for z in zs}) != 1 or str(zs[0]['objective']) != metric:
        sys.exit('the chunk files belong to another objective')
    k = U.FIXED_METRICS.index(metric)
    vals = np.concatenate([z['vals'][:, :, k] for z in zs])
    best = np.concatenate([z['best'][:, k] for z in zs])
    ids = np.concatenate([z['ids'] for z in zs])
    if len(set(ids.tolist())) != len(ids):
        sys.exit('a map occurs in two chunk files')
    ns = [N for N in NS if N <= vals.shape[1]]
    ratio, _ = best_of_n(vals, best, ns)
    rows = {'N=%d' % N: U.stats(ratio[:, j]) for j, N in enumerate(ns)}
    for r, st in rows.items():
        print('Fixed-1Tx diffusion %s %-6s %.2f +- %.2f  (%d maps)' % (U.FIXED_NAME[metric], r, st['mean'], st['std'],
                                                                     st['n']))
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(dict(objective=metric, maps=len(ids), files=files, rows=rows), f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', required=True, choices=['select', 'test', 'report'])
    p.add_argument('--data_root')
    p.add_argument('--buildings_dir')
    p.add_argument('--metric_name', required=True)
    p.add_argument('--candidates', nargs='+', help='select: the candidate checkpoints')
    p.add_argument('--checkpoint', help='test: the selected checkpoint')
    p.add_argument('--chunk', type=int, default=0)
    p.add_argument('--num_chunks', type=int, default=1)
    p.add_argument('--samples', type=int, default=100)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--batch', type=int, default=100, help='samples (test) or maps (select) per forward pass')
    p.add_argument('--max_maps', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    metric = fixed_metric(a.metric_name)
    if a.mode == 'report':
        return report(a, metric)
    if not (a.data_root and a.buildings_dir):
        p.error('--data_root and --buildings_dir are required')
    release = Release(a.data_root, a.buildings_dir)
    if a.mode == 'select':
        if not a.candidates:
            p.error('--candidates is required')
        select(a, release, metric)
    else:
        if not a.checkpoint:
            p.error('--checkpoint is required')
        test(a, release, metric)


if __name__ == '__main__':
    main()
