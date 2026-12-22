#!/usr/bin/env python3
"""Sensitivity to transmitter-location errors (Section 4.4, Table 4 and Fig. 3 of the paper).

The transmitter of the reference deployment is moved to every feasible outdoor pixel of the central region at
nominal distance r (annulus [r - 0.5, r + 0.5), r = 1, 2, 3, 5, 10, 15, 20); rho_m(r) is the mean retained objective,
100 J(moved) / J(reference): destinations equally weighted within an annulus, then roles, then maps
(Eq. (sensitivity_retention)). The report uses the common cohort: the maps on which every objective, radius and
role has a feasible destination (5,883 Fixed-1Tx and 5,881 Joint-2Tx test maps in the paper).
  --setting fixed: Tx2 is moved, Tx1 stays; values from the stored score maps (CPU).
  --setting joint: each transmitter of the reference pair is moved in turn; batched SAIPP-Net fields clipped to
                   [0, 1] and the generator's paired expressions (GPU). Coincidence with the other one is excluded.

  python -m analysis.sensitivity --setting joint --data_root R --buildings_dir B --shard 0 --num_shards 8 --out results/sens_joint
  python -m analysis.sensitivity --setting joint --report --out results/sens_joint
"""
import argparse
import glob
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release  # noqa: E402
from analysis import sensitivity_fixed_core as F, sensitivity_joint_core as J  # noqa: E402

NAMES = {'fixed': dict(zip(F.METRICS, ['SNR-Cov', 'SINR-Cov0', 'SINR-Cov5', 'SINR-Cov10', 'SINR-Sum', 'SNR-Cap',
                                       'SINR-Cap'])),
         'joint': dict(zip(J.METRICS, ['SNR-Cov', 'SINR-Cov', 'SINR-Sum', 'SINR-Cap']))}


def read_city_release(release, city):
    """read_city of the paper's joint study: city map (outdoor: value < 127.5; input: value / 255) and the
    reference pair of each objective with the search's stored score (rank 0 of its CSV)."""
    from PIL import Image
    with open(release.building_path(city), 'rb') as f:
        payload = f.read()
    with Image.open(io.BytesIO(payload)) as im:
        if im.mode != 'L' or im.size != (256, 256):
            raise ValueError('Expected 256x256 uint8 grayscale building: {}'.format(city))
        image = np.array(im)
    outdoor = image < 127.5
    building = image.astype(np.float32) / np.float32(255.)
    references = {}
    for metric in J.METRICS:
        row = release.reference_row(city, metric)
        coords = [float(row[k]) for k in ('tx1_y', 'tx1_x', 'tx2_y', 'tx2_x')]
        if any(not np.isfinite(v) or int(v) != v for v in coords):
            raise ValueError('Noninteger reference coordinates: {} {}'.format(city, metric))
        value = float(row['score_search'])
        if not np.isfinite(value) or value < 0:
            raise ValueError('Invalid stored reference score: {} {}'.format(city, metric))
        references[metric] = {'pair': [list(map(int, coords[:2])), list(map(int, coords[2:]))], 'stored_score': value}
    return building, outdoor, references


def compute(a, release):
    ids = sorted(release.split_ids('sorted')[2], key=int)[a.shard::a.num_shards]
    ids = ids[:a.max_maps] if a.max_maps else ids
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, '%s_shard_%02d_of_%02d.jsonl' % (a.setting, a.shard, a.num_shards))
    if os.path.exists(path):
        sys.exit('%s exists' % path)
    t0 = time.time()
    if a.setting == 'joint':
        from analysis.radionet_batched import RadioPredictor
        predictor = RadioPredictor(a.radionet_path, a.device, a.batch_size, lambda m: print(m, flush=True))
    else:
        offsets = {r: F.ring_offsets(r) for r in F.RADII}
    with open(path + '.part', 'w') as out:
        for i, city in enumerate(ids):
            if a.setting == 'fixed':
                outdoor = F.read_outdoor(release.building_path(city))
                rows = []
                for metric in F.METRICS:
                    score, info = F.read_landscape_release(release, city, metric, outdoor)
                    rows += [F.ring_stats(score, outdoor, info, r, offsets[r]) for r in F.RADII]
                rec = dict(city_id=str(city), rows=rows)
            else:
                building, outdoor, refs = read_city_release(release, city)
                plan = J.plan_city(outdoor, refs)
                fields, _ = predictor.predict(building, plan['locations'], outdoor)
                references, role_rows, _ = J.evaluate_plan(plan, fields, a.score_batch)
                rec = dict(city_id=str(city), references=references, role_rows=role_rows)
            out.write(json.dumps(rec) + '\n')
            if (i + 1) % 100 == 0:
                print('%d/%d maps, %.0f s' % (i + 1, len(ids), time.time() - t0), flush=True)
    os.replace(path + '.part', path)
    print('wrote %s (%d maps, %.0f s)' % (path, len(ids), time.time() - t0))


def report(a):
    files = sorted(glob.glob(os.path.join(a.out, '%s_shard_*.jsonl' % a.setting)))
    if not files:
        sys.exit('no %s shard files in %s' % (a.setting, a.out))
    recs = [json.loads(line) for f in files for line in open(f)]
    ids = [r['city_id'] for r in recs]
    if len(set(ids)) != len(ids):
        sys.exit('a map occurs in two shard files')
    if a.setting == 'fixed':
        summary, common = F.summarize([x for r in recs for x in r['rows']], F.METRICS, F.RADII, ids)
        sel = lambda s: s['cohort'] == 'common_all_metrics_radii'
        metrics = F.METRICS
    else:
        flat = [x for r in recs for x in J.city_rows(r['city_id'], r['references'], r['role_rows'])]
        summary, common = J.summarize(flat, set(ids))
        sel = lambda s: s['cohort'] == 'common_all_metrics_radii_conventions' and s['convention'] == 'clipped'
        metrics = J.METRICS
    radii = [r for r in F.RADII if r > 0]
    table = {(s['metric'], s['radius_px']): s['retention_mean_pct'] for s in summary if sel(s)}
    lines = ['%s sensitivity: mean retained objective rho_m(r) in %%, common cohort of %d of %d maps'
             % (a.setting, len(common), len(ids)), '%-11s' % 'r (px)' + ''.join('%8d' % r for r in radii)]
    for m in metrics:
        lines.append('%-11s' % NAMES[a.setting][m] + ''.join('%8s' % ('-' if table[(m, r)] is None else '%.2f' % table[(m, r)])
                                                             for r in radii))
    print('\n'.join(lines))
    with open(os.path.join(a.out, '%s_summary.json' % a.setting), 'w') as f:
        json.dump(dict(setting=a.setting, maps=len(ids), common_cohort=len(common), files=files, summary=summary), f,
                  indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--setting', required=True, choices=['fixed', 'joint'])
    p.add_argument('--data_root')
    p.add_argument('--buildings_dir')
    p.add_argument('--radionet_path', default='./checkpoints/saipp_net.pt')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch_size', type=int, default=32, help='joint: SAIPP-Net fields per batch')
    p.add_argument('--score_batch', type=int, default=64, help='joint: pairs per scoring batch')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--max_maps', type=int, default=0)
    p.add_argument('--report', action='store_true')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.report:
        return report(a)
    if not (a.data_root and a.buildings_dir):
        p.error('--data_root and --buildings_dir are required')
    compute(a, Release(a.data_root, a.buildings_dir))


if __name__ == '__main__':
    main()
