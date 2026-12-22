#!/usr/bin/env python3
"""Fixed-1Tx search baselines (Section 6.6 of the paper; Tables 7 and 9): grid search and random-site search.
CPU only: every candidate's value is read from the stored score maps of the release (no SAIPP-Net call).

Per test map and objective (the seven Fixed-1Tx objectives):
  1. Grid search, stride s: one site per s x s cell that contains outdoor pixels, the outdoor pixel closest to the
     cell centre (the joint grid's definition); the best grid site and its value. s = 1 is the exhaustive search.
  2. Random sites, budget N: the exact expected best value of N sites drawn uniformly without replacement from the
     outdoor pixels, E[max] = sum_j v_(j) C(j-1, N-1) / C(L, N) (the paper's rows "Random Tx2", N = 1, and
     "Random (100)"); and one seeded draw (nested prefixes of one permutation per map, seed (2026, map id)).
Ratio: 100 * value / score_max of the stored score map; mean and std (ddof 1) over the maps.

  python -m baselines.grid_fixed --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings --out results/grid_fixed
  python -m baselines.grid_fixed --report --out results/grid_fixed
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release  # noqa: E402
from evaluation import eval_utils as U  # noqa: E402

OFF, CS = 53, 150
STRIDES = [1, 3, 4, 5, 6, 7, 9, 10, 11, 13, 15, 17, 20, 21, 25, 30, 31, 37, 41, 51, 75]   # the paper's run
BUDGETS = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000]
SEED = 2026
LG = np.array([math.lgamma(i) if i > 0 else np.inf for i in range(CS * CS + 3)])   # lgamma(n), n = 0..22502


def grid_sites(outdoor, s):
    """One site per s x s cell that contains outdoor pixels: the outdoor pixel closest to the cell centre
    (first minimum in row-major order). The definition of baselines/grid_joint.py."""
    if s == 1:
        ys, xs = np.nonzero(outdoor)
        return ys, xs
    sy, sx = [], []
    for y0 in range(0, CS, s):
        y1 = min(y0 + s, CS)
        for x0 in range(0, CS, s):
            x1 = min(x0 + s, CS)
            ys, xs = np.nonzero(outdoor[y0:y1, x0:x1])
            if ys.size == 0:
                continue
            cy, cx = (y1 - 1 - y0) / 2.0, (x1 - 1 - x0) / 2.0
            k = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
            sy.append(y0 + int(ys[k]))
            sx.append(x0 + int(xs[k]))
    return np.array(sy, dtype=np.int64), np.array(sx, dtype=np.int64)


def expected_max(vs, N):
    """Exact E[max] of N values drawn without replacement from vs (sorted ascending)."""
    L = vs.size
    if N >= L:
        return float(vs[-1]), 1.0
    j = np.arange(N, L + 1)                      # 1-based rank of the maximum
    lw = (LG[j] - LG[N] - LG[j - N + 1]) - (LG[L + 1] - LG[N + 1] - LG[L - N + 1])
    w = np.exp(lw)
    return float(np.dot(w, vs[j - 1])), float(w.sum())


def process_map(release, b, strides, budgets):
    outdoor = U.outdoor_crop(release, b)
    oy, ox = np.nonzero(outdoor)
    nK = len(U.FIXED_METRICS)
    r = dict(grid_n=np.zeros(len(strides), np.int32), grid_val=np.full((len(strides), nK), np.nan),
             rnd_exp=np.full((len(budgets), nK), np.nan), rnd_val=np.full((len(budgets), nK), np.nan),
             best=np.full(nK, np.nan), n_out=np.int32(oy.size))
    if oy.size == 0:
        return r
    G = [grid_sites(outdoor, s) for s in strides]
    for si, (gy, gx) in enumerate(G):
        r['grid_n'][si] = gy.size
    rng = np.random.default_rng([SEED, int(b)])
    perm = rng.permutation(oy.size)
    for k, metric in enumerate(U.FIXED_METRICS):
        D, best = U.fixed_scores(release, b, metric)
        r['best'][k] = best
        for si, (gy, gx) in enumerate(G):
            if gy.size:
                r['grid_val'][si, k] = D[gy, gx].max()
        v = D[oy, ox]
        vs, pv = np.sort(v), v[perm]
        for bi, N in enumerate(budgets):
            r['rnd_exp'][bi, k] = expected_max(vs, N)[0]
            r['rnd_val'][bi, k] = pv[:N].max()
    return r


def report(out):
    files = sorted(glob.glob(os.path.join(out, 'grid_fixed_*.npz')))
    if not files:
        sys.exit('no grid_fixed_*.npz in %s' % out)
    Z = [np.load(f) for f in files]
    strides, budgets = Z[0]['strides'].tolist(), Z[0]['budgets'].tolist()
    A = {k: np.concatenate([z[k] for z in Z]) for k in ('ids', 'grid_n', 'grid_val', 'rnd_exp', 'rnd_val', 'best')}
    names = [U.FIXED_NAME[m] for m in U.FIXED_METRICS]
    pct = lambda v: 100.0 * v / A['best'][:, None, :]
    rows, lines = {}, ['Fixed-1Tx search on %d maps: mean +- std of the per-map ratios' % len(A['ids'])]
    lines.append('%-14s %6s' % ('', 'sites') + ''.join('%17s' % n for n in names) + '%8s' % 'Avg.')
    for label, P, n in ([('grid s=%d' % s, pct(A['grid_val'])[:, i], A['grid_n'][:, i].mean())
                         for i, s in enumerate(strides)]
                        + [('random N=%d' % N, pct(A['rnd_exp'])[:, i], N) for i, N in enumerate(budgets)]):
        cols = [U.stats(P[:, k]) for k in range(len(names))]
        rows[label] = dict(sites=float(n), columns=dict(zip(names, cols)),
                           average=float(np.mean([c['mean'] for c in cols])))
        lines.append('%-14s %6.0f' % (label, n) + ''.join('%9.2f +- %5.2f' % (c['mean'], c['std']) for c in cols)
                     + '%8.2f' % rows[label]['average'])
    print('\n'.join(lines))
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(dict(maps=len(A['ids']), files=files, rows=rows,
                       note='random rows: exact expectation over the draws; rnd_val in the files: one seeded draw'),
                  f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root')
    ap.add_argument('--buildings_dir')
    ap.add_argument('--city_start', type=int, default=0)
    ap.add_argument('--city_end', type=int, default=None)
    ap.add_argument('--strides', default=','.join(str(s) for s in STRIDES))
    ap.add_argument('--budgets', default=','.join(str(N) for N in BUDGETS))
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.report:
        return report(a.out)
    if not (a.data_root and a.buildings_dir):
        ap.error('--data_root and --buildings_dir are required')
    release = Release(a.data_root, a.buildings_dir)
    strides = [int(v) for v in a.strides.split(',')]
    budgets = [int(v) for v in a.budgets.split(',')]
    test = sorted(release.split_ids('sorted')[2], key=int)
    i1 = len(test) if a.city_end is None else min(a.city_end, len(test))
    ids = test[a.city_start:i1]
    res = {}
    t0 = time.time()
    for i, b in enumerate(ids):
        for k, v in process_map(release, b, strides, budgets).items():
            res.setdefault(k, []).append(v)
        if (i + 1) % 250 == 0:
            print('%d/%d maps, %.0f s' % (i + 1, len(ids), time.time() - t0), flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'grid_fixed_%d_%d.npz' % (a.city_start, i1))
    np.savez_compressed(path, ids=np.array([int(b) for b in ids]), strides=np.array(strides),
                        budgets=np.array(budgets), objectives=np.array(U.FIXED_METRICS),
                        **{k: np.array(v) for k, v in res.items()})
    print('wrote %s (%d maps, %.0f s)' % (path, len(ids), time.time() - t0))


if __name__ == '__main__':
    main()
