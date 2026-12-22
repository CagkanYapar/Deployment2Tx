#!/usr/bin/env python3
"""Validation search of the HDBSCAN setting of a SumField or ObjField model (Section 6.3 of the paper).

The rule, fixed before the search: on the 6,000 validation maps, a model keeps (threshold percentile, min cluster
size) = (90, 5) unless another setting of the grid {80, 85, 90, 95} x {5, 10, 25} reaches at least 0.2 pp more on its
training objective (mean of the per-map ratios); then it takes the best setting. If that setting has the lowest
percentile of the grid (80), the search is extended once to {70, 75, 80} x {3, 5}, with the same rule relative to
(80, 5). The test maps are not used.

  python -m evaluation.select_hdbscan --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --checkpoint runs/sumfield_SINR-Sum/best_select_model.pth --metric_name SINR-Sum --field_target combined_PL \\
      --out results/hdbscan_SumField_SINR-Sum
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, joint_metric  # noqa: E402
from evaluation import eval_utils as U, sumobj_lib as L  # noqa: E402
from evaluation.eval_sumobj import load_model, method_of, run  # noqa: E402

GRID = [(t, c) for t in (80, 85, 90, 95) for c in (5, 10, 25)]
GRID2 = [(t, c) for t in (70, 75, 80) for c in (3, 5)]
MARGIN = 0.2


def adopt(means, base):
    best = max(means, key=lambda s: means[s])
    return best if means[best] - means[base] >= MARGIN else base


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    U.add_data_args(p)
    p.set_defaults(split='val')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--metric_name', required=True)
    p.add_argument('--field_target', required=True, choices=['combined_PL', 'sinr', 'capacity'])
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.split != 'val':
        p.error('the setting is chosen on the validation maps')
    metric = joint_metric(a.metric_name)
    k = U.JOINT_METRICS.index(metric)
    release = Release(a.data_root, a.buildings_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    S = U.JointScoring(release, a.radionet_path, device)
    model = load_model(a.checkpoint, device)
    ids = U.split_maps(release, 'val', a.max_maps)
    means = {}

    def evaluate(settings):
        for s in settings:
            if s not in means:
                r = run(release, metric, a.field_target, ids, S, device, L.hdb_params(*s), model=model, log_every=0)
                means[s] = U.stats(r['ratios'][:, k])['mean']
                print('  %s %2d/%-2d  %.4f%%' % (U.PAPER_NAME[metric], s[0], s[1], means[s]), flush=True)

    evaluate(GRID)
    chosen = adopt({s: means[s] for s in GRID}, (90, 5))
    stage = 1
    if chosen[0] == min(t for t, _ in GRID):
        evaluate(GRID2)
        chosen = adopt({s: means[s] for s in GRID2}, (80, 5))
        stage = 2
    out = dict(method=method_of(a.field_target), objective=metric, maps=len(ids), chosen=list(chosen), stage=stage,
               margin_pp=MARGIN, validation_means={'%d/%d' % s: v for s, v in sorted(means.items())})
    print('chosen setting: %d/%d (stage %d)' % (chosen[0], chosen[1], stage))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + '.json', 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
