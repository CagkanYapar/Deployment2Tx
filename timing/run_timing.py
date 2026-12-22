#!/usr/bin/env python3
"""Timing of the placement methods with the protocol of the paper (Section 8 and Appendix "Timing"; Tables 15 and 16).

Each requested method is timed as one group: every configuration (objective, budget) on each map, one untimed warm-up
request, then three timed requests per configuration and map in a seeded random order (timing/protocol.py). Each
request is a placement request of timing/requests.py. The Tx1 radio map of the Fixed-1Tx methods is computed once
per map before timing and supplied to every Fixed-1Tx request (the paper's protocol). One output file per method:
<out>/timing_<method>.json (times, placements, SAIPP-Net calls of every request, the environment, the checkpoints).

--models: a JSON file with the checkpoints, by method and objective (paper or generator names; relative paths are
relative to the current folder). Methods without an entry are skipped; the search baselines need none:
  {"heatmap":         {"SNR-Cov": "runs/fixed_hm_SNR-Cov/best_metric_model.pth", ...},
   "scoremap":        {"SINR-Sum": "runs/fixed_sm_SINR-Sum/best_metric_model.pth", ...},
   "fixed_diffusion": {"SINR-Sum": "<the checkpoint selected by eval_fixed_diffusion --mode select>", ...},
   "twinfield_l2":    {...}, "twinfield_s2": {...},
   "sumfield":        {...}, "objfield": {...},          (best_select_model.pth of train_field.py)
   "twindiff_x0":     {...}, "twindiff_eps": {...},      (best_metric.pt of train_twindiff.py)
   "valuefield":      {"value_run": "runs/value", "partners": [SNR-Cov -88 dBm, SINR-Cov, SINR-Sum, SINR-Cap]}}
--budgets METHOD=LIST overrides the budgets of a method, e.g. scoremap=1,10 twindiff_x0=1,10 grid_joint=15
valuefield=single:1:1,four-head:3:5 random_joint=pairs10,sites50.

The paper's times were taken on one NVIDIA Quadro RTX 6000 with four CPU cores, PyTorch 2.8.0 and CUDA 12.8. Their
request code used the dataset generator's modules (SAIPP-Net calls and, for Fixed-1Tx, the scoring on the CPU) and,
for the joint grid search, compiled scoring kernels; the requests here use the modules of this repository, so their
times can differ slightly. The exhaustive search (the baseline of the speedups) is the dataset generator and is not
part of this repository.

  python -m timing.run_timing --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --radionet_path checkpoints/saipp_net.pt --models timing_models.json --out results/timing
  python -m timing.run_timing --report --out results/timing
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from timing import protocol as T  # noqa: E402

ORDER = ('heatmap', 'scoremap', 'fixed_diffusion', 'grid_fixed', 'random_fixed', 'twinfield_l2', 'twinfield_s2',
         'sumfield', 'objfield', 'twindiff_x0', 'twindiff_eps', 'valuefield', 'grid_joint', 'random_joint')


def parse_budgets(items, methods):
    out = {}
    for item in items or []:
        name, _, values = item.partition('=')
        if name not in methods or not values:
            raise SystemExit('--budgets: expected METHOD=LIST with METHOD one of %s, got %r' % (', '.join(methods), item))
        if name == 'valuefield':
            out[name] = [(k, int(a), int(b)) for k, a, b in (v.split(':') for v in values.split(','))]
        elif name == 'random_joint':
            out[name] = values.split(',')
        else:
            out[name] = [int(v) for v in values.split(',')]
    return out


def map_inputs(release, maps, fixed, radio, torch):
    """per map: the decoded city map, the 8-bit map, their hashes; Fixed-1Tx: the Tx1 site and radio map"""
    from data.release import FIXED
    inputs, records = {}, {}
    for m in maps:
        u8 = T.read_u8(release.building_path(m))
        b = T.read_building(release.building_path(m))
        center = b[T.CROP, T.CROP]
        rec = dict(building_sha256=T.hash_array(b), outdoor_sites=int((center < .5).sum()))
        try:
            rec['n_sites_release'] = release.n_sites(m)
        except KeyError:
            pass
        inp = dict(building=b, u8=u8)
        if fixed:
            metas = [release.landscape_meta(m, metric) for _, metric in FIXED]
            tx1 = (metas[0]['tx1_y'], metas[0]['tx1_x'])
            T.require(all((d['tx1_y'], d['tx1_x']) == tx1 for d in metas), 'map %s: the objectives list other Tx1 '
                      'sites' % m)
            f1, dt = radio.tx1_field(b, tx1)
            rec.update(tx1=list(tx1), tx1_field_sha256=T.hash_array(f1), tx1_field_seconds=dt)
            p = release.fixed_tx1_path(m)
            if os.path.isfile(p):
                stored = T.read_u8(p)[T.CROP, T.CROP].astype(np.int16)
                new = np.clip(f1[T.CROP, T.CROP] * 255., 0, 255).astype(np.uint8).astype(np.int16)
                d = np.abs(new - stored)
                rec['tx1_8bit_vs_release'] = dict(crop_pixels_different=int((d != 0).sum()), max_difference=int(d.max()))
            inp.update(tx1=tx1, f1=f1)
        inputs[m], records[str(m)] = inp, rec
    return inputs, records


def run(a):
    import torch
    T.threads(torch, 4)
    from data.release import Release, fixed_metric, joint_metric, FIXED, JOINT
    from timing import requests as Q
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        T.log('NOTE: no GPU visible; the requests run on the CPU (the paper times on one GPU)')
    with open(a.models) as f:
        spec = json.load(f)
    methods = [m for m in ORDER if m in a.methods]
    skipped = [m for m in methods if m not in Q.NO_CHECKPOINT and m not in spec]
    for m in skipped:
        T.log('%s: no entry in %s, skipped' % (m, a.models))
    methods = [m for m in methods if m not in skipped]
    T.require(methods, 'nothing to time')
    budgets = parse_budgets(a.budgets, ORDER)
    release = Release(a.data_root, a.buildings_dir)

    def objectives_of(cls):
        allm = [m for _, m in (FIXED if cls.setting == 'Fixed1Tx' else JOINT)]
        if not a.objectives:
            return allm
        conv = fixed_metric if cls.setting == 'Fixed1Tx' else joint_metric
        want = set()
        for name in a.objectives:
            try:
                want.add(conv(name))
            except (KeyError, ValueError):
                pass
        return [m for m in allm if m in want]

    classes = [Q.METHODS[m] for m in methods]
    fixed = any(c.setting == 'Fixed1Tx' for c in classes)
    radio = Q.Radio(a.radionet_path, device) if fixed or any(c.needs_radio for c in classes) else None
    T.fp32(torch)
    with torch.inference_mode():
        inputs, input_records = map_inputs(release, a.maps, fixed, radio, torch)
    for m, r in input_records.items():
        T.log('map %s: %d outdoor sites%s' % (m, r['outdoor_sites'], (', Tx1 %s, 8-bit Tx1 radio map vs release: %s'
              % (r['tx1'], r.get('tx1_8bit_vs_release'))) if fixed else ''))
    ctx = SimpleNamespace(device=device, radio=radio, radionet_path=a.radionet_path,
                          diffusion_steps=a.diffusion_steps, inference_steps=a.inference_steps)
    os.makedirs(a.out, exist_ok=True)
    for name, cls in zip(methods, classes):
        path = os.path.join(a.out, 'timing_%s.json' % name)
        if os.path.exists(path):
            T.log('%s exists, %s skipped (move it away to time it again)' % (path, name))
            continue
        objectives = objectives_of(cls)
        if not objectives:
            T.log('%s: none of the objectives %s applies, skipped' % (name, a.objectives))
            continue
        t0 = time.time()
        method = cls(ctx, spec.get(name), objectives, budgets.get(name))
        if not method.objectives:
            T.log('%s: no checkpoint for the requested objectives, skipped' % name)
            continue
        T.fp32(torch)                                          # model code may change the backend flags
        cases = method.cases(a.maps)
        T.log('%s: %d configurations x %d maps, models loaded in %.0f s' % (name, len(cases) // len(a.maps),
                                                                          len(a.maps), time.time() - t0))

        def request(c, method=method):
            out = method.request(c, inputs[c['map']])
            info = dict(out.get('info') or {})
            info['calls'] = method.calls()
            out['info'] = info
            return out

        env = T.environment(torch)
        with torch.inference_mode():
            rec = T.run_timed(cases, request, torch, reps=a.reps, seed=a.seed, tag=name,
                              before=lambda c, method=method: method.clear_calls())
        T.save_json(path, dict(method=name, label=method.label, setting=method.setting, env=env, args=vars(a),
                               checkpoints=method.checkpoints, inputs=input_records, records=rec,
                               finished=time.strftime('%Y-%m-%d %H:%M:%S')))
        bad = [k for k, r in rec.items() if not r['same_as_warmup']]
        T.log('%s: wrote %s (%d configurations; %d returned another placement than their warm-up)' % (name, path,
                                                                                                        len(rec), len(bad)))
        del method
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def fmt(s):
    return '%.2f ms' % (1e3 * s) if s < 1 else '%.3f s' % s


def report(out):
    rank = {m: i for i, m in enumerate(ORDER)}
    files = sorted(glob.glob(os.path.join(out, 'timing_*.json')),
                   key=lambda f: rank.get(os.path.basename(f)[7:-5], len(ORDER)))
    if not files:
        raise SystemExit('no timing_*.json in %s' % out)
    rows = []
    for p in files:
        d = json.load(open(p))
        groups = {}
        for key, r in d['records'].items():
            groups.setdefault(key.rsplit('|', 1)[0], []).append(r)
        for rs in groups.values():
            c = rs[0]['case']
            med = {str(r['case']['map']): r['median_s'] for r in rs}
            calls = [(r['warmup_info'] or {}).get('calls', []) for r in rs]
            rows.append(dict(setting=d['setting'], method=d['label'], objective=c['objective'], budget=c['budget_label'],
                             mean_s=float(np.mean(list(med.values()))), maps=med,
                             same_as_warmup=all(r['same_as_warmup'] for r in rs),
                             saipp_calls=float(np.mean([len(x) for x in calls])),
                             saipp_fields=float(np.mean([sum(x) for x in calls])), gpu=d['env'].get('gpu', 'cpu'),
                             file=os.path.basename(p)))
    print('== %s: mean over the maps of the per-map median ==' % out)
    print('%-9s %-30s %-10s %-22s %12s %7s %8s  %s' % ('setting', 'method', 'objective', 'budget', 'time', 'calls',
                                                       'fields', 'same'))
    for r in rows:
        print('%-9s %-30s %-10s %-22s %12s %7.1f %8.1f  %s' % (r['setting'], r['method'], r['objective'], r['budget'],
                                                           fmt(r['mean_s']), r['saipp_calls'], r['saipp_fields'],
                                                           'yes' if r['same_as_warmup'] else 'NO'))
    print('\n== ranges over the objectives (as in the paper\'s table) ==')
    groups = {}
    for r in rows:
        groups.setdefault((r['setting'], r['method'], r['budget']), []).append(r['mean_s'])
    for (s, m, b), v in groups.items():
        print('%-9s %-30s %-22s %d obj.  %s - %s' % (s, m, b, len(v), fmt(min(v)), fmt(max(v))))
    path = os.path.join(out, 'timing_rows.csv')
    maps = sorted({m for r in rows for m in r['maps']}, key=int)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['setting', 'method', 'objective', 'budget', 'mean_s'] + ['median_s_map_%s' % m for m in maps] +
                   ['same_as_warmup', 'saipp_calls', 'saipp_fields', 'gpu', 'file'])
        for r in rows:
            w.writerow([r['setting'], r['method'], r['objective'], r['budget'], '%.6f' % r['mean_s']] +
                       ['%.6f' % r['maps'][m] if m in r['maps'] else '' for m in maps] +
                       [int(r['same_as_warmup']), '%.1f' % r['saipp_calls'], '%.1f' % r['saipp_fields'], r['gpu'],
                        r['file']])
    print('\nwritten %s' % path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_root', help='release root (RadioMapSeerDeployment2Tx)')
    p.add_argument('--buildings_dir', help='city maps (buildings.zip of the DataPort page)')
    p.add_argument('--radionet_path', default='./checkpoints/saipp_net.pt', help='SAIPP-Net checkpoint')
    p.add_argument('--models', help='JSON file with the checkpoints (see above)')
    p.add_argument('--methods', nargs='+', default=list(ORDER), choices=ORDER)
    p.add_argument('--objectives', nargs='+', default=None, help='default: all objectives of each method')
    p.add_argument('--budgets', nargs='+', default=None, metavar='METHOD=LIST')
    p.add_argument('--maps', type=int, nargs='+', default=list(T.MAPS))
    p.add_argument('--reps', type=int, default=T.REPS)
    p.add_argument('--seed', type=int, default=T.SEED, help='order of the timed requests')
    p.add_argument('--diffusion_steps', type=int, default=50, help='DDIM steps of Fixed-1Tx diffusion (paper: 50)')
    p.add_argument('--inference_steps', type=int, default=50, help='DDIM steps of TwinDiff (paper: 50)')
    p.add_argument('--report', action='store_true', help='print the table of the timing files in --out')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    if a.report:
        return report(a.out)
    if not (a.data_root and a.buildings_dir and a.models):
        p.error('--data_root, --buildings_dir and --models are required')
    try:
        run(a)
    except T.Stop as e:
        print('ERROR: %s' % e, file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
