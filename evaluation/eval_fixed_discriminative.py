#!/usr/bin/env python3
"""Fixed-1Tx heatmap and score map models: test evaluation (Table 7 of the paper).

Heatmap (target tx2_PL): the coordinate the model returns (hard argmax over the outdoor pixels of its output).
Score map (target scoremap): the K highest-scoring outdoor sites of the predicted score map, in the model's order;
K = 1 is the top site, for K > 1 the site with the highest stored value of the training objective among the first K.
Scoring: the stored score map of the map and objective (value = score_min + code / 65535 * (score_max - score_min)),
ratio = 100 * value / score_max. The values of all seven Fixed-1Tx objectives at the chosen site are recorded.

  python -m evaluation.eval_fixed_discriminative --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --checkpoint runs/fixed_scoremap_SINR-Sum/best_metric_model.pth --metric_name SINR-Sum --target_type scoremap \\
      --out results/fixed_scoremap_SINR-Sum
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, fixed_metric  # noqa: E402
from data.dataset_fixed import FixedTx1Dataset, get_fixed_tx1_splits  # noqa: E402
from evaluation import eval_utils as U  # noqa: E402
from models.discriminative import create_model_deep  # noqa: E402
from models.fixed_tx1_model_utils import patch_discriminative  # noqa: E402

KS = [1, 5, 10, 50, 200]
OFF, CS = U.OFF, U.CS


def extract_topk(score_map, k, building_mask=None):
    """The k highest-scoring sites with building pixels excluded, sorted by descending score."""
    s = np.array(score_map, copy=True)
    if building_mask is not None:
        s[building_mask] = -np.inf
    flat = s.ravel()
    k = min(int(k), flat.size)
    idx = np.argpartition(flat, -k)[-k:]
    idx = idx[np.argsort(flat[idx])[::-1]]
    w = s.shape[1]
    return np.stack([idx // w, idx % w], axis=1), flat[idx]


def load_model(path, target_type, device):
    coord = 'hard_argmax' if target_type == 'tx2_PL' else 'soft_argmax'
    model = create_model_deep(arch='dcnet_150', coord_method=coord, temperature=1.0, use_masking=True, img_size=150)
    patch_discriminative(model, in_channels=2)
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    return model.to(device).eval(), ck.get('epoch', '?')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_root', required=True)
    p.add_argument('--buildings_dir', required=True)
    p.add_argument('--checkpoint', required=True, help='best_metric_model.pth of train_fixed.py')
    p.add_argument('--metric_name', required=True, help='training objective (paper or generator name)')
    p.add_argument('--target_type', required=True, choices=['tx2_PL', 'scoremap'])
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--max_maps', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    metric = fixed_metric(a.metric_name)
    if metric not in U.FIXED_METRICS:
        p.error('the Fixed-1Tx test evaluation covers the seven objectives of Table 7')
    release = Release(a.data_root, a.buildings_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, val_ids, test_ids = get_fixed_tx1_splits(release)
    ids = {'val': val_ids, 'test': test_ids}[a.split]
    ids = ids[:a.max_maps] if a.max_maps else ids
    ds = FixedTx1Dataset(ids, release, metric_name=metric, target_type=a.target_type, augment=False, use_center=True)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
    model, epoch = load_model(a.checkpoint, a.target_type, device)
    heat = a.target_type == 'tx2_PL'
    kk = U.FIXED_METRICS.index(metric)
    out_ids, sites, vals, best, ref_ok, invalid = [], [], [], [], 0, 0
    t0 = time.time()
    with torch.no_grad():
        for inputs, gt, _target, bids in loader:
            logits, coords = model(inputs.to(device))
            for i, b in enumerate(bids):
                b = str(b)
                outdoor = U.outdoor_crop(release, b)
                D, B = zip(*[U.fixed_scores(release, b, m) for m in U.FIXED_METRICS])
                D = np.stack(D)
                g = np.rint(gt[i].numpy()).astype(int)                      # reference site (crop frame)
                ref_ok += int(abs(D[kk, g[0], g[1]] - B[kk]) <= max(1e-9 * abs(B[kk]),
                                                                    0.5 * (D[kk].max() - D[kk].min()) / 65535.0 + 1e-12))
                if heat:
                    q = np.rint(coords[i].float().cpu().numpy()).astype(int)
                    if 0 <= q[0] < CS and 0 <= q[1] < CS and outdoor[q[0], q[1]]:
                        v = {K: D[:, q[0], q[1]] for K in KS[:1]}
                        s = {K: q for K in KS[:1]}
                    else:
                        invalid += 1
                        v = {KS[0]: np.full(len(B), np.nan)}
                        s = {KS[0]: np.array([-1, -1])}
                else:
                    tk, sc = extract_topk(logits[i, 0].float().cpu().numpy(), max(KS), ~outdoor)
                    valid = np.isfinite(sc)
                    invalid += int((~valid).sum())
                    cand = np.where(valid[:, None], D[:, tk[:, 0], tk[:, 1]].T, np.nan)      # (200, 7)
                    v, s = {}, {}
                    for K in KS:
                        j = 0 if K == 1 else int(np.nanargmax(cand[:K, kk]))
                        v[K], s[K] = cand[j], tk[j]
                out_ids.append(int(b))
                sites.append(np.stack([s[K] for K in sorted(s)]))
                vals.append(np.stack([v[K] for K in sorted(v)]))
                best.append(B)
    vals, best = np.array(vals), np.array(best)                     # (n, nK, 7), (n, 7)
    ratio = 100.0 * vals / best[:, None, :]
    ks = KS[:1] if heat else KS
    label = 'Heatmap' if heat else 'Score map'
    rows = {('argmax' if heat else 'K=%d' % K): U.stats(ratio[:, j, kk]) for j, K in enumerate(ks)}
    summary = dict(method='Fixed-1Tx %s' % label.lower(), objective=metric, checkpoint=os.path.abspath(a.checkpoint),
                   epoch=str(epoch), split=a.split, maps=len(out_ids), invalid_sites=invalid,
                   reference_site_check='%d of %d maps' % (ref_ok, len(out_ids)), rows=rows,
                   seconds=round(time.time() - t0, 1))
    for r, st in rows.items():
        print('%s %s %-7s %.2f +- %.2f  (%d maps)' % (label, U.FIXED_NAME[metric], r, st['mean'], st['std'], st['n']))
    if ref_ok != len(out_ids):
        print('WARNING: the reference site of %d maps is not the maximum of the stored score map'
              % (len(out_ids) - ref_ok))
    U.write_results(a.out, summary, ids=np.array(out_ids), K=np.array(ks), sites=np.array(sites, np.int16),
                    values=vals, best=best, ratios=ratio, objectives=np.array(U.FIXED_METRICS))


if __name__ == '__main__':
    main()
