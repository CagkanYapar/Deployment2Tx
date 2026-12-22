#!/usr/bin/env python3
"""Greedy two-transmitter placement on the Joint-2Tx test maps (quoted in Sections 1, 4.4, 6.6 and 9 of the paper).

For objective m, the anchor is the maximizer of the single-transmitter objective S1[m] (the first maximizer in
candidate order), the partner is its best partner P[m, anchor], and the pair scores V[m, anchor]. Quality:
100 * V[m, anchor] / ref_score[m], the optimum of the map. Everything is read from the value maps of the release
(ValueMaps/maps/<id>.npz), so there are no SAIPP-Net calls.

  python -m baselines.greedy --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings --out results/greedy
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, VALUE_ROWS  # noqa: E402


def greedy(S1, V, Pm, qstar):
    """Per objective: anchor, partner, S1 ties, joint score, Q*, quality (fraction)."""
    out = []
    for m in range(4):
        a = int(np.argmax(S1[m]))                  # first maximizer in candidate order
        out.append(dict(anchor=a, partner=int(Pm[m, a]), ties=int((S1[m] == S1[m, a]).sum()),
                        score=float(V[m, a]), qstar=float(qstar[m]), quality=float(V[m, a]) / float(qstar[m])))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_root', required=True)
    p.add_argument('--buildings_dir', required=True)
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--out', required=True, help='output prefix (.npz and .json are written)')
    a = p.parse_args()
    release = Release(a.data_root, a.buildings_dir)
    ids = sorted(release.split_ids('sorted')[('train', 'val', 'test').index(a.split)], key=int)
    Q = np.full((len(ids), 4), np.nan)
    pairs = np.full((len(ids), 4, 2, 2), -1, np.int16)
    for i, city in enumerate(ids):
        z = release.value_map(city)
        S1, V, Pm = z['S1'].astype(np.float64), z['V'].astype(np.float64), z['P']
        qstar, cand = z['ref_score'].astype(np.float64), z['cand_yx']
        if not (np.isfinite(S1).all() and np.isfinite(V).all() and (qstar > 0).all()):
            sys.exit('map %s: invalid value map' % city)
        for m, r in enumerate(greedy(S1, V, Pm, qstar)):
            if r['partner'] == r['anchor'] or r['score'] > r['qstar'] * (1 + 1e-6):
                sys.exit('map %s: invalid greedy pair' % city)
            Q[i, m] = 100.0 * r['quality']
            pairs[i, m] = [cand[r['anchor']], cand[r['partner']]]
    cols = {VALUE_ROWS[m]: dict(mean=float(Q[:, m].mean()), std=float(Q[:, m].std(ddof=1)) if len(ids) > 1 else None,
                                below95_pct=float((Q[:, m] < 95.0).mean() * 100.0)) for m in range(4)}
    for name, c in cols.items():
        print('Greedy %-8s %.2f%% of the optimum (%.1f%% of the maps below 95%%)' % (name, c['mean'], c['below95_pct']))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out + '.npz', ids=np.array([int(c) for c in ids]), quality_pct=Q, pairs=pairs)
    with open(a.out + '.json', 'w') as f:
        json.dump(dict(split=a.split, maps=len(ids), columns=cols), f, indent=1)


if __name__ == '__main__':
    main()
