#!/usr/bin/env python3
"""ValueField test evaluation (Table 12 of the paper).

For each test map, objective, value network (the objective's own network, or the four-output network) and budget
(k anchors, K partner proposals per anchor), one deployment request (value_pipeline.Deployment.request) returns a
pair. The pair and the reference pair of each objective are scored like every Joint-2Tx table (eval_utils.JointScoring:
SAIPP-Net fields clipped to [0, 1], compute_2tx_metrics); ratio = 100 * J(pair) / J(reference pair).
Also recorded: the number of distinct sites evaluated with SAIPP-Net (Sites), max over the k anchors of V(a)/J* from
the value map (Anchors), and, per map, the mean of V(t)/J* over all outdoor sites (the "Random site" row).

  python -m evaluation.eval_valuefield --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --value_run runs/value --partners runs/partner88/checkpoint_epoch200.pth \\
          runs/fixed_scoremap_SINR-Cov0/best_metric_model.pth runs/fixed_scoremap_SINR-Sum/best_metric_model.pth \\
          runs/fixed_scoremap_SINR-Cap/best_metric_model.pth \\
      --shard 0 --num_shards 12 --out results/valuefield
  python -m evaluation.eval_valuefield --report --out results/valuefield
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release  # noqa: E402
from evaluation import eval_utils as U, value_pipeline as P  # noqa: E402

NK, NM, NB = len(P.KINDS), 4, len(P.BUDGETS)
KMAX = max(k for k, _ in P.BUDGETS)


def evaluate_map(dep, S, release, city, kinds):
    image = P.read_image(release.buildings_dir, int(city))
    building, cand = P.candidates(image)
    lab = release.value_map(city)
    P.require(np.array_equal(cand, lab['cand_yx'].astype(np.int64)), 'map %s: candidate order differs' % city)
    V = lab['V'].astype(np.float64)
    qstar = lab['ref_score'].astype(np.float64)
    r = dict(yx=np.full((NK, NM, NB, 2, 2), -1, np.int16), ratio=np.full((NK, NM, NB, NM), np.nan),
             fields=np.zeros((NK, NM, NB), np.int16), ceiling=np.full((NK, NM, NB), np.nan),
             random_site=(V / qstar[:, None]).mean(axis=1))
    networks = sorted({P.network_for(kind, m)[0] for kind in kinds for m in range(NM)})
    preds = {name: dep.predict(building, name) for name in networks}
    S.new_map(city)
    for ik, kind in enumerate(P.KINDS):
        if kind not in kinds:
            continue
        for m in range(NM):
            network, head = P.network_for(kind, m)
            for ib, (k, K) in enumerate(P.BUDGETS):
                res = dep.request(image, network, head, m, k, K, pred=preds[network])
                r['yx'][ik, m, ib] = res['yx']
                r['fields'][ik, m, ib] = res['fields']
                r['ratio'][ik, m, ib] = S.ratios([[y - U.OFF, x - U.OFF] for y, x in res['yx']])
                r['ceiling'][ik, m, ib] = V[m, res['anchors']].max() / qstar[m]
    return r


def report(out):
    files = sorted(glob.glob(os.path.join(out, 'shard_*_of_*.npz')))
    if not files:
        sys.exit('no shard files in %s' % out)
    parts = [dict(np.load(f)) for f in files]
    m = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if len(set(m['ids'].tolist())) != len(m['ids']):
        sys.exit('a map occurs in two shard files')
    own = np.stack([m['ratio'][:, :, j, :, j] for j in range(NM)], axis=2)      # maps x kinds x objectives x budgets
    tables, lines = {}, ['ValueField on %d maps: mean +- std of the per-map ratios' % len(m['ids'])]
    lines.append('%-10s %-10s' % ('network', '(k,K)') + ''.join('%17s' % o for o in P.JOINT) + '%8s%8s%9s'
                 % ('Avg.', 'Sites', 'Anchors'))
    for ik, kind in enumerate(P.KINDS):
        if not np.isfinite(own[:, ik]).any():
            continue
        for ib, (k, K) in enumerate(P.BUDGETS):
            cols = {P.JOINT[j]: U.stats(own[:, ik, j, ib]) for j in range(NM)}
            row = dict(columns=cols, average=float(np.mean([c['mean'] for c in cols.values()])),
                       sites=float(m['fields'][:, ik, :, ib].mean()),
                       anchors=float(100 * m['ceiling'][:, ik, :, ib].mean()))
            tables['%s|(%d,%d)' % (kind, k, K)] = row
            lines.append('%-10s %-10s' % (kind, '(%d,%d)' % (k, K)) + ''.join(
                '%9.2f +- %5.2f' % (cols[o]['mean'], cols[o]['std']) for o in P.JOINT)
                + '%8.2f%8.1f%9.2f' % (row['average'], row['sites'], row['anchors']))
    rnd = 100 * m['random_site'].mean(axis=0)
    lines.append('Random site (exact partner): ' + '  '.join('%s %.2f' % (o, v) for o, v in zip(P.JOINT, rnd))
                 + '  Avg. %.2f' % rnd.mean())
    print('\n'.join(lines))
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(dict(maps=len(m['ids']), files=files, tables=tables,
                       random_site={o: float(v) for o, v in zip(P.JOINT, rnd)}), f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_root')
    p.add_argument('--buildings_dir')
    p.add_argument('--radionet_path', default='./checkpoints/saipp_net.pt')
    p.add_argument('--value_run', help='run folder of training/train_value.py (networks/<name>/best_select.pt)')
    p.add_argument('--partners', nargs=4, help='partner checkpoints: SNR-Cov (-88 dBm), SINR-Cov, SINR-Sum, SINR-Cap')
    p.add_argument('--kinds', nargs='+', default=list(P.KINDS), choices=P.KINDS)
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--max_maps', type=int, default=0)
    p.add_argument('--report', action='store_true', help='merge the shard files of --out and print Table 12')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.report:
        return report(a.out)
    if not (a.data_root and a.buildings_dir and a.value_run and a.partners):
        p.error('--data_root, --buildings_dir, --value_run and --partners are required')
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    release = Release(a.data_root, a.buildings_dir)
    names = sorted({P.network_for(kind, m)[0] for kind in a.kinds for m in range(NM)})
    value = {n: os.path.join(a.value_run, 'networks', n, 'best_select.pt') for n in names}
    models = P.Models(a.radionet_path, value, a.partners, device)
    dep = P.Deployment(models)
    S = U.JointScoring(release, a.radionet_path, device)
    ids = sorted(U.split_maps(release, a.split), key=int)[a.shard::a.num_shards]
    ids = ids[:a.max_maps] if a.max_maps else ids
    res = {}
    t0 = time.time()
    for i, city in enumerate(ids):
        r = evaluate_map(dep, S, release, city, a.kinds)
        for k, v in r.items():
            res.setdefault(k, []).append(v)
        if (i + 1) % 25 == 0 or i + 1 == len(ids):
            print('%d/%d maps, %.2f s per map' % (i + 1, len(ids), (time.time() - t0) / (i + 1)), flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'shard_%02d_of_%02d.npz' % (a.shard, a.num_shards))
    np.savez_compressed(path, ids=np.array([int(c) for c in ids]), **{k: np.array(v) for k, v in res.items()})
    with open(path[:-4] + '.json', 'w') as f:
        json.dump(dict(maps=len(ids), seconds=time.time() - t0, value=models.value_records,
                       partners=models.partner_records, kinds=a.kinds, device=device), f, indent=1)
    print('wrote %s' % path)


if __name__ == '__main__':
    main()
