#!/usr/bin/env python3
"""Reference cross tables (Tables 2 and 3 of the paper): the reference deployment of each row objective, evaluated
under every column objective, as 100 * J_col(reference of row) / J_col(reference of col); mean and std (ddof 1) of
the per-map ratios over the test maps. The diagonal is 100%.

  --setting fixed: the best Tx2 site of each Fixed-1Tx objective, values from the stored score maps (CPU).
  --setting joint: the reference pair of each Joint-2Tx objective, scored like every Joint-2Tx table
                   (SAIPP-Net fields clipped to [0, 1], compute_2tx_metrics).

  python -m analysis.gt_cross --setting fixed --data_root R --buildings_dir B --out results/gt_cross_fixed
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release  # noqa: E402
from evaluation import eval_utils as U  # noqa: E402


def fixed_ratios(release, city):
    D = [release.landscape_values(city, m) for m in U.FIXED_METRICS]
    out = np.full((len(D), len(D)), np.nan)
    for r, m in enumerate(U.FIXED_METRICS):
        meta = release.landscape_meta(city, m)
        y, x = int(meta['best_tx2_y']), int(meta['best_tx2_x'])
        for c, (values, best) in enumerate(D):
            out[r, c] = 100.0 * values[y, x] / best
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--setting', required=True, choices=['fixed', 'joint'])
    U.add_data_args(p)
    p.add_argument('--out', required=True, help='output prefix (.npz and .json are written)')
    a = p.parse_args()
    release = Release(a.data_root, a.buildings_dir)
    ids = sorted(U.split_maps(release, a.split, a.max_maps), key=int)
    if a.setting == 'joint':
        import torch
        S = U.JointScoring(release, a.radionet_path, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        metrics, names = U.JOINT_METRICS, [U.PAPER_NAME[m] for m in U.JOINT_METRICS]
    else:
        metrics, names = U.FIXED_METRICS, [U.FIXED_NAME[m] for m in U.FIXED_METRICS]
    R = np.full((len(ids), len(metrics), len(metrics)), np.nan)
    t0 = time.time()
    for i, city in enumerate(ids):
        if a.setting == 'fixed':
            R[i] = fixed_ratios(release, city)
        else:
            S.new_map(city)
            for r, m in enumerate(metrics):
                R[i, r] = S.ratios(U.ref_sites(release, city, m))
        if (i + 1) % 500 == 0:
            print('%d/%d maps, %.0f s' % (i + 1, len(ids), time.time() - t0), flush=True)
    rows = {names[r]: {names[c]: U.stats(R[:, r, c]) for c in range(len(metrics))} for r in range(len(metrics))}
    print('%s reference cross table on %d maps (row: reference of; column: evaluated under)' % (a.setting, len(ids)))
    print('%-11s' % '' + ''.join('%17s' % n for n in names))
    for r in names:
        print('%-11s' % r + ''.join('%9.2f +- %5.2f' % (rows[r][c]['mean'], rows[r][c]['std']) for c in names))
    U.write_results(a.out, dict(setting=a.setting, maps=len(ids), rows=rows), ids=np.array([int(c) for c in ids]),
                    ratios=R, objectives=np.array(metrics))


if __name__ == '__main__':
    main()
