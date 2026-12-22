#!/usr/bin/env python3
"""SumField / ObjField test evaluation (Table 10), and the check rows "HDBSCAN on the exact targets".

Model: the predicted map as an 8-bit image (sumobj_lib.predict_u8), HDBSCAN extraction with the model's setting
(threshold percentile, min cluster size; default: the paper's setting of the model, sumobj_lib.PAPER_SETTINGS),
scoring of the pair under all four objectives against their reference pairs (clipped SAIPP-Net radio maps).
--exact_target: the same extraction on the exact target of the model (the stored 8-bit image of the reference pair)
instead of the prediction; this is a check of the extraction, not a placement method.

  python -m evaluation.eval_sumobj --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --checkpoint runs/sumfield_SINR-Sum/best_select_model.pth --metric_name SINR-Sum --field_target combined_PL \\
      --out results/sumfield_SINR-Sum
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, joint_metric  # noqa: E402
from data.dataset_joint import FIELD_TARGET_FILES  # noqa: E402
from evaluation import eval_utils as U, sumobj_lib as L  # noqa: E402
from models.discriminative import create_model_deep  # noqa: E402

BATCH = 16


def method_of(field_target):
    return 'SumField' if field_target == 'combined_PL' else 'ObjField'


def exact_target_u8(release, city, metric, field_target):
    path = os.path.join(release.joint_dir(metric), FIELD_TARGET_FILES[field_target].format(id=city))
    return np.array(Image.open(path).convert('L'))[L.OFF:L.OFF + L.CS, L.OFF:L.OFF + L.CS]


def run(release, metric, field_target, ids, S, device, params, model=None, exact=False, log_every=500):
    """Placements, values and ratios of the maps; returns a dict of arrays."""
    sites, values, ratios, clusters = [], [], [], []
    t0 = time.time()
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        images = [S.ev.load_building_image(release.buildings_dir, c) for c in chunk]
        if exact:
            fields = [exact_target_u8(release, c, metric, field_target) for c in chunk]
        else:
            x = torch.from_numpy(np.stack([im150 for _, im150 in images]).astype(np.float32)[:, None])
            fields = L.predict_u8(model, x.to(device), torch, F)
        for c, (img_256, img_150), field in zip(chunk, images, fields):
            S.new_map(c)
            s, n_clusters = L.decode(S.hd, field, img_150 <= 0.5, params)
            sites.append(s)
            clusters.append(n_clusters)
            values.append(S.values(s))
            ratios.append(S.ratios(s))
        if log_every and (i // BATCH + 1) % max(1, log_every // BATCH) == 0:
            print('%d/%d maps, %.0f s' % (min(i + BATCH, len(ids)), len(ids), time.time() - t0), flush=True)
    return dict(sites=np.array(sites, np.int16), values=np.array(values), ratios=np.array(ratios),
                clusters=np.array(clusters, np.int16))


def load_model(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    state = ck.get('model_state_dict', ck)
    return L.build_model(create_model_deep, state, device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    U.add_data_args(p)
    p.add_argument('--checkpoint', help='best_select_model.pth of train_field.py (not needed with --exact_target)')
    p.add_argument('--metric_name', required=True)
    p.add_argument('--field_target', required=True, choices=['combined_PL', 'sinr', 'capacity'])
    p.add_argument('--threshold_pct', type=float, default=None, help="default: the paper's setting of the model")
    p.add_argument('--min_cluster_size', type=int, default=None)
    p.add_argument('--exact_target', action='store_true')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    metric = joint_metric(a.metric_name)
    method = method_of(a.field_target)
    theta, c = L.PAPER_SETTINGS[(method, metric)]
    theta = a.threshold_pct if a.threshold_pct is not None else theta
    c = a.min_cluster_size if a.min_cluster_size is not None else c
    params = L.hdb_params(theta, c)
    release = Release(a.data_root, a.buildings_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    S = U.JointScoring(release, a.radionet_path, device)
    model = None if a.exact_target else load_model(a.checkpoint, device)
    ids = U.split_maps(release, a.split, a.max_maps)
    r = run(release, metric, a.field_target, ids, S, device, params, model=model, exact=a.exact_target)
    coincident = int(sum(1 for s in r['sites'] if tuple(s[0]) == tuple(s[1])))
    label = ('Exact %s target' % method) if a.exact_target else method
    summary = dict(method=label, objective=metric, field_target=a.field_target, hdbscan=params, split=a.split,
                   maps=len(ids), coincident_pairs=coincident, checkpoint=a.checkpoint,
                   columns={U.PAPER_NAME[m]: U.stats(r['ratios'][:, k]) for k, m in enumerate(U.JOINT_METRICS)})
    U.print_row('%s %s' % (label, U.PAPER_NAME[metric]), summary['columns'], [U.PAPER_NAME[m] for m in U.JOINT_METRICS])
    U.write_results(a.out, summary, ids=np.array([int(x) for x in ids]), columns=np.array(U.JOINT_METRICS), **r)


if __name__ == '__main__':
    main()
