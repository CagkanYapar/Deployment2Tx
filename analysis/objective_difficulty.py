#!/usr/bin/env python3
"""Placement quality relative to a random placement (Table 14 of the paper), from the results of the other scripts.

Input: a CSV with the columns setting (fixed or joint), objective (paper name), method, mean_pct: the mean ratio of
each method from the tables printed by the evaluation and baseline scripts, with one row per objective for the
method "Random" (Fixed-1Tx: the expected value of one random site, baselines/grid_fixed.py, "random N=1";
Joint-2Tx: one random pair, baselines/grid_joint.py, "sites1"). Optionally the summaries of analysis/sensitivity.py
for the 1-px loss, 100 - rho_m(1).
Output: per objective the share of the gap between the random placement and the optimum that each method closes,
100 (mean - random) / (100 - random) in %.

  python -m analysis.objective_difficulty --means means.csv --sensitivity results/sens_fixed/fixed_summary.json \
      results/sens_joint/joint_summary.json
"""
import argparse
import csv
import json

NAMES = {'constr_cov_gc-84.0': 'SNR-Cov', 'sinr_cov_N-84.0_G0.0': 'SINR-Cov0', 'sinr_cov_N-84.0_G5.0': 'SINR-Cov5',
         'sinr_cov_N-84.0_G10.0': 'SINR-Cov10', 'sinr_sum_N-84.0': 'SINR-Sum', 'cap_constr_N-84.0': 'SNR-Cap',
         'cap_sinr_N-84.0': 'SINR-Cap', 'constr_cov_gc0.2': 'SNR-Cov'}
JOINT_NAMES = {'sinr_cov_N-84.0_G0.0': 'SINR-Cov'}


def one_px_loss(path):
    s = json.load(open(path))
    out = {}
    for e in s['summary']:
        common = e['cohort'].startswith('common') and e.get('convention', 'clipped') == 'clipped'
        if common and e['radius_px'] == 1:
            names = JOINT_NAMES if s['setting'] == 'joint' else {}
            out[(s['setting'], names.get(e['metric'], NAMES[e['metric']]))] = 100.0 - e['retention_mean_pct']
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--means', required=True)
    p.add_argument('--sensitivity', nargs='*', default=[])
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.means)))
    loss = {}
    for path in a.sensitivity:
        loss.update(one_px_loss(path))
    rand = {(r['setting'], r['objective']): float(r['mean_pct']) for r in rows if r['method'] == 'Random'}
    methods = [m for m in dict.fromkeys(r['method'] for r in rows) if m != 'Random']
    for setting in ('fixed', 'joint'):
        objs = [o for (s, o) in rand if s == setting]
        if not objs:
            continue
        print('%s: share of the gap closed (%%)' % setting)
        print('%-24s' % '' + ''.join('%12s' % o for o in objs))
        print('%-24s' % 'Random (% of optimum)' + ''.join('%12.2f' % rand[(setting, o)] for o in objs))
        if loss:
            print('%-24s' % '1-px loss (pp)' + ''.join('%12s' % ('%.2f' % loss[(setting, o)] if (setting, o) in loss
                                                                  else '-') for o in objs))
        for m in methods:
            v = {r['objective']: float(r['mean_pct']) for r in rows if r['setting'] == setting and r['method'] == m}
            if v:
                cells = ['%12.1f' % (100.0 * (v[o] - rand[(setting, o)]) / (100.0 - rand[(setting, o)])) if o in v
                         else '%12s' % '-' for o in objs]
                print('%-24s' % m[:24] + ''.join(cells))


if __name__ == '__main__':
    main()
