"""A small synthetic release in the DataPort layout, for the tests: random city maps and fields, tables with
consistent sites, value maps of the right shapes, and a SAIPP-Net checkpoint with random weights.

    python tests/make_mock_release.py OUT [--maps 12]

Writes OUT/RadioMapSeerDeployment2Tx/, OUT/buildings/ and OUT/saipp_net.pt. The numbers mean nothing; they only
exercise the code paths.
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import FIXED, JOINT, VALUE_ROWS  # noqa: E402

OFF = 53


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def png(path, arr):
    Image.fromarray(arr).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--maps', type=int, default=12)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    root = os.path.join(a.out, 'RadioMapSeerDeployment2Tx')
    bdir = os.path.join(a.out, 'buildings')
    for d in [bdir] + [os.path.join(root, 'Joint2Tx', n) for n, _ in JOINT] + \
             [os.path.join(root, 'Fixed1Tx', n) for n, _ in FIXED] + [os.path.join(root, 'Fixed1Tx', 'Tx1'),
              os.path.join(root, 'ValueMaps', 'maps')] + [os.path.join(root, 'ValueMaps', 'anchor_fields', n)
                                                          for n in VALUE_ROWS]:
        os.makedirs(d, exist_ok=True)
    n = a.maps
    ids = list(range(n))
    perm = [str(i) for i in ids]
    np.random.RandomState(42).shuffle(perm)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    split = {c: 'train' for c in perm[:n_train]}
    split.update({c: 'val' for c in perm[n_train:n_train + n_val]})
    split.update({c: 'test' for c in perm[n_train + n_val:]})
    maps_rows, pair_rows, land_rows, value_rows = [], [], [], []
    yy, xx = np.mgrid[0:256, 0:256]
    for city in ids:
        b = np.zeros((256, 256), np.uint8)
        for _ in range(12):                                   # rectangular buildings
            y0, x0 = rng.integers(0, 240, 2)
            h, w = rng.integers(4, 20, 2)
            b[y0:y0 + h, x0:x0 + w] = 255
        png(os.path.join(bdir, '%d.png' % city), b)
        free = b[OFF:OFF + 150, OFF:OFF + 150] < 128
        cand = np.argwhere(free) + OFF                         # row-major order
        L = len(cand)
        maps_rows.append([city, split[str(city)], L, 'stage2', 'passed'])

        def field(site):
            d = np.hypot(yy - site[0], xx - site[1])
            f = np.clip(1.0 - d / 120.0, 0, 1) * (b < 128)
            return np.floor(255 * f).astype(np.uint8)

        for name, metric in JOINT:
            i, j = rng.choice(L, 2, replace=False)
            t1, t2 = cand[i], cand[j]
            f1, f2 = field(t1), field(t2)
            d = os.path.join(root, 'Joint2Tx', name)
            png(os.path.join(d, '%d_tx1_PL.png' % city), f1)
            png(os.path.join(d, '%d_tx2_PL.png' % city), f2)
            png(os.path.join(d, '%d_combined_PL.png' % city), np.maximum(f1, f2))
            if name in ('SINR-Cov', 'SINR-Sum'):
                png(os.path.join(d, '%d_sinr.png' % city), rng.integers(0, 255, (256, 256), dtype=np.uint8))
            if name == 'SINR-Cap':
                png(os.path.join(d, '%d_capacity.png' % city), rng.integers(0, 255, (256, 256), dtype=np.uint8))
            pair_rows.append([city, split[str(city)], name, t1[0], t1[1], t2[0], t2[1], '100.0', '100.0', '100.0',
                              t1[0], t1[1], t2[0], t2[1]])
        t1 = cand[rng.integers(L)]
        png(os.path.join(root, 'Fixed1Tx', 'Tx1', '%d_tx1_PL.png' % city), field(t1))
        for name, metric in FIXED:
            codes = np.zeros((256, 256), np.uint16)
            vals = rng.integers(0, 65536, L).astype(np.uint16)
            best = int(rng.integers(L))
            vals[best] = 65535
            codes[cand[:, 0], cand[:, 1]] = vals
            d = os.path.join(root, 'Fixed1Tx', name)
            png(os.path.join(d, '%d_scoremap.png' % city), codes)
            png(os.path.join(d, '%d_tx2_PL.png' % city), field(cand[best]))
            lo, hi = float(rng.uniform(10, 100)), float(rng.uniform(200, 400))
            land_rows.append([city, split[str(city)], name, t1[0], t1[1], cand[best][0], cand[best][1], repr(lo),
                              repr(hi), 0])
        V = rng.uniform(0.5, 1.0, (4, L)).astype(np.float32)
        P = np.array([(np.arange(L) + 1 + rng.integers(0, L - 1)) % L for _ in range(4)], np.uint16)
        for k in range(4):
            P[k][P[k] == np.arange(L)] = (np.arange(L)[P[k] == np.arange(L)] + 1) % L
        ref_score = V.max(axis=1).astype(np.float64)
        ref_idx = np.array([[int(V[k].argmax()), int(P[k][V[k].argmax()])] for k in range(4)], np.int32)
        ref_idx.sort(axis=1)
        anchors = rng.integers(0, L, 4).astype(np.int32)
        row = rng.integers(0, 65536, (4, L)).astype(np.uint16)
        row_min = np.zeros(4, np.float32)
        row_max = np.zeros(4, np.float32)
        for k in range(4):
            a_k = anchors[k]
            row[k, a_k] = 0
            row[k, P[k, a_k]] = 65535
            row_max[k] = V[k, a_k]
            row_min[k] = V[k, a_k] * 0.5
        np.savez(os.path.join(root, 'ValueMaps', 'maps', '%d.npz' % city), cand_yx=cand.astype(np.uint16), V=V, P=P,
                 S1=(V * 0.6).astype(np.float32), ref_idx=ref_idx, ref_score=ref_score, row_anchor=anchors, row=row,
                 row_min=row_min, row_max=row_max, row_branch=np.array(['uniform_all'] * 4),
                 row_anchor_masked=np.ones(4, bool), metric_names=np.array([m for _, m in JOINT]))
        for k, name in enumerate(VALUE_ROWS):
            png(os.path.join(root, 'ValueMaps', 'anchor_fields', name, '%d_anchor_PL.png' % city),
                field(cand[anchors[k]]))
            value_rows.append([city, split[str(city)], name, anchors[k], cand[anchors[k]][0], cand[anchors[k]][1],
                               'uniform_all', repr(float(row_min[k])), repr(float(row_max[k])), 0])
    write_csv(os.path.join(root, 'maps.csv'), ['map_id', 'split', 'n_sites', 'value_map_stage', 'value_map_status'],
              maps_rows)
    write_csv(os.path.join(root, 'objectives.csv'), ['setting', 'objective', 'folder', 'generator_metric', 'definition'],
              [['joint', n, 'Joint2Tx/' + n, m, ''] for n, m in JOINT] +
              [['fixed1tx', n, 'Fixed1Tx/' + n, m, ''] for n, m in FIXED])
    write_csv(os.path.join(root, 'Joint2Tx', 'reference_pairs.csv'),
              ['map_id', 'split', 'objective', 'tx1_y', 'tx1_x', 'tx2_y', 'tx2_x', 'score_search', 'score_fp32',
               'optimum_fp32', 'opt_tx1_y', 'opt_tx1_x', 'opt_tx2_y', 'opt_tx2_x'], pair_rows)
    write_csv(os.path.join(root, 'Fixed1Tx', 'landscapes.csv'),
              ['map_id', 'split', 'objective', 'tx1_y', 'tx1_x', 'best_tx2_y', 'best_tx2_x', 'score_min', 'score_max',
               'constant'], land_rows)
    write_csv(os.path.join(root, 'ValueMaps', 'rows.csv'),
              ['map_id', 'split', 'objective', 'anchor_index', 'anchor_y', 'anchor_x', 'anchor_branch', 'row_min',
               'row_max', 'constant_row'], value_rows)
    import torch
    from models.saipp_net import RadioNet
    torch.manual_seed(0)
    torch.save(RadioNet(inputs=2).state_dict(), os.path.join(a.out, 'saipp_net.pt'))
    print('mock release with %d maps in %s' % (n, a.out))


if __name__ == '__main__':
    main()
