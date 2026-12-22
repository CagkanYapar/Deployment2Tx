#!/usr/bin/env python3
"""TwinField test evaluation (Table 10): forward pass, outdoor argmax of each channel with the collision rule,
scoring of the pair under all four Joint-2Tx objectives against their reference pairs.

The pipeline of the paper's tables: the model as the paper's evaluator loads it (load_model_i), its forward pass
(tf_forward), decode_outdoor_distinct, SAIPP-Net radio maps clipped to [0, 1], the per-map ratios.

  python -m evaluation.eval_twinfield --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --checkpoint runs/twinfield_L2_SINR-Sum/best_metric_model.pth --metric_name SINR-Sum \\
      --out results/twinfield_L2_SINR-Sum
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, joint_metric  # noqa: E402
from evaluation import eval_utils as U  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    U.add_data_args(p)
    p.add_argument('--checkpoint', required=True, help='best_metric_model.pth of train_twinfield.py')
    p.add_argument('--metric_name', required=True, help='training objective of the model')
    p.add_argument('--out', required=True, help='output prefix (.npz and .json are written)')
    a = p.parse_args()
    metric = joint_metric(a.metric_name)
    release = Release(a.data_root, a.buildings_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    S = U.JointScoring(release, a.radionet_path, device)
    model = S.ev.load_model_i(os.path.dirname(os.path.abspath(a.checkpoint)), device,
                              os.path.basename(a.checkpoint)).eval()
    ids = U.split_maps(release, a.split, a.max_maps)
    sites, ratios, values, repaired = [], [], [], 0
    t0 = time.time()
    for i, city in enumerate(ids):
        img_256, img_150 = S.new_map(city)
        ch = U.tf_forward(model, img_150, device)
        s, rep = U.decode_outdoor_distinct(ch[0], ch[1], img_150 <= 0.5)
        repaired += int(rep)
        sites.append(s)
        values.append(S.values(s))
        ratios.append(S.ratios(s))
        if (i + 1) % 500 == 0:
            print('%d/%d maps, %.0f s' % (i + 1, len(ids), time.time() - t0), flush=True)
    ratios = np.array(ratios)
    summary = dict(method='TwinField', objective=metric, checkpoint=os.path.abspath(a.checkpoint), split=a.split,
                   maps=len(ids), collision_repairs=repaired,
                   columns={U.PAPER_NAME[m]: U.stats(ratios[:, k]) for k, m in enumerate(U.JOINT_METRICS)})
    U.print_row('TwinField %s' % U.PAPER_NAME[metric], summary['columns'], [U.PAPER_NAME[m] for m in U.JOINT_METRICS])
    U.write_results(a.out, summary, ids=np.array([int(c) for c in ids]), sites=np.array(sites, np.int16),
                    values=np.array(values), ratios=ratios, columns=np.array(U.JOINT_METRICS))


if __name__ == '__main__':
    main()
