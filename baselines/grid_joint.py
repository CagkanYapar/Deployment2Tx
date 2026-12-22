#!/usr/bin/env python3
"""Joint-2Tx search baselines (Section 6.6 of the paper; Tables 10 and 13): grid search and random-site search.

Candidate sets of each test map (outdoor pixels of the 150 x 150 region, building_mask = crop > 0.5):
  grid<s>, s in --strides: the region is split into s x s cells, starting at pixel 0 (the last row and column
           of cells are narrower when 150 is not a multiple of s). Every cell that contains outdoor pixels
           contributes one site: its outdoor pixel closest to the cell center (ties: smallest flat index).
  sites<N>, N in --budgets: the sites of the first N uniformly random pairs (seed 2026 and map id), in order of
           first appearance. sites1 is one random pair ("Random pair"), sites50 about 100 random sites
           ("Random (100)").
For every set, all unordered pairs of distinct sites are scored for the four joint objectives on the GPU (batched
SAIPP-Net fields, clipped to [0, 1]) and the best pair per objective is selected (ties: the first pair (i, j), i < j,
in the order of the site list). Each selected pair and the reference pairs are then scored like every Joint-2Tx
table: one SAIPP-Net call per site, center crop, clipped to [0, 1], compute_2tx_metrics (ExactScorer).

  python -m baselines.grid_joint --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --city_start 0 --city_end 500 --out results/grid_joint
  python -m baselines.grid_joint --report --out results/grid_joint
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release  # noqa: E402
from evaluation import joint_eval_utils as ev  # noqa: E402

REF_KEYS = ['constr_cov_gc0.2', 'sinr_cov_N-84.0_G0.0', 'sinr_sum_N-84.0', 'cap_sinr_N-84.0']
EVAL_KEYS = ['constr_cov', 'sinr_cov_G0.0', 'sinr_sum', 'cap_sinr']
SHORT = ['SNR-Cov', 'SINR-Cov', 'SINR-Sum', 'SINR-Cap']
OFF, CS = 53, 150
FLAGS = {'no_gt': 1, 'ref_outside': 2, 'ref_indoor': 4, 'ref_coincident': 8, 'nonfinite': 16, 'few_sites': 32}
N_TEST_PAIRS = 2          # random pairs per set for check V2 (in addition to the selected pairs)


def log(*a):
    print(*a, flush=True)


def random_pairs(n_sites, n_pairs, seed, map_id):
    """Uniformly random pairs of distinct sites, reproducible from (seed, map id)."""
    if n_sites < 2:
        raise ValueError('fewer than two sites')
    rng = np.random.default_rng([int(seed), int(map_id)])
    u = rng.random((n_pairs, 2))
    a = np.minimum((u[:, 0] * n_sites).astype(np.int64), n_sites - 1)
    b = np.minimum((u[:, 1] * (n_sites - 1)).astype(np.int64), n_sites - 2)
    b = b + (b >= a)
    return a, b


def grid_sites(outdoor, s):
    """One site per s x s cell that contains outdoor pixels: the outdoor pixel closest to the cell center."""
    sites = []
    for y0 in range(0, CS, s):
        y1 = min(y0 + s, CS)
        for x0 in range(0, CS, s):
            x1 = min(x0 + s, CS)
            ys, xs = np.nonzero(outdoor[y0:y1, x0:x1])          # row-major = increasing flat index
            if ys.size == 0:
                continue
            cy, cx = (y1 - 1 - y0) / 2.0, (x1 - 1 - x0) / 2.0
            k = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))  # first minimum = smallest flat index
            sites.append((y0 + int(ys[k]), x0 + int(xs[k])))
    return sites


def random_sites(out_idx, n_pairs, seed, map_id, budgets):
    """Sites of the first N random pairs, in order of first appearance; prefix length per N."""
    ia, ib = random_pairs(out_idx.size, n_pairs, seed, map_id)
    order, seen, prefix = [], set(), {}
    for j in range(n_pairs):
        for k in (ia[j], ib[j]):
            s = divmod(int(out_idx[k]), CS)
            if s not in seen:
                seen.add(s)
                order.append(s)
        if (j + 1) in budgets:
            prefix[j + 1] = len(order)
    return order, prefix


class ExactScorer(object):
    """The scorer of the paper's Joint-2Tx tables: evaluator fields (one call per site, cached), center crop, clipped to
    [0, 1], compute_2tx_metrics on the outdoor pixels."""

    def __init__(self, ev, radionet, device, img_256, bm):
        self.ev, self.radionet, self.device, self.img_256, self.bm = ev, radionet, device, img_256, bm
        self.raw, self.clip = {}, {}

    def field(self, site):
        site = (int(site[0]), int(site[1]))
        if site not in self.raw:
            y, x = site
            if not (0 <= y < CS and 0 <= x < CS):
                raise ValueError('site %s outside the crop' % (site,))
            f = self.ev.run_radionet_for_location(self.radionet, self.img_256,
                                                  np.array([y, x], dtype=np.float32), self.device)
            self.raw[site] = np.asarray(f)[OFF:OFF + CS, OFF:OFF + CS]
            self.clip[site] = np.clip(self.raw[site], 0.0, 1.0)
        return site

    def metrics(self, a, b, clipped=True):
        a, b = self.field(a), self.field(b)
        src = self.clip if clipped else self.raw
        m = self.ev.compute_2tx_metrics(src[a], src[b], building_mask=self.bm)
        return np.array([float(m[k]) if (m and m.get(k) is not None) else np.nan for k in EVAL_KEYS])


class PairSearch(object):
    """Batched SAIPP-Net fields and all-pairs scoring on the GPU. Reproduces the operations of the evaluator's
    f_to_prx_lin and compute_2tx_metrics in float32 (same order of operations); only the summation order and
    the device's pow/log2 differ."""

    def __init__(self, ev, radionet, device, batch, block):
        self.ev, self.net, self.device, self.batch, self.block = ev, radionet, device, batch, block
        tau = float(ev.TAU)
        self.range_eff = 100.0 * (1.0 - tau)
        self.pl_trnc_eff = 100.0 * tau - 147.0
        if float(ev.P_TX1_DBM) != float(ev.P_TX2_DBM):
            raise SystemExit('unequal transmit powers are not supported')
        self.p_tx = float(ev.P_TX1_DBM)
        self.n_lin = 10.0 ** (float(ev.N_PRIME_DBM) / 10.0)
        self.gc_lin = 10.0 ** (float(ev.CONSTR_THR_DBM) / 10.0)
        self.g0_lin = 10.0 ** (0.0 / 10.0)

    def fields(self, img_256, sites):
        """Clipped center-crop fields, (len(sites), 150*150) float32 on the device, in the order of sites."""
        n = len(sites)
        out = torch.empty((n, CS * CS), dtype=torch.float32, device=self.device)
        bt = torch.from_numpy(np.ascontiguousarray(img_256, dtype=np.float32)).to(self.device)[None, None]
        with torch.no_grad():
            for k0 in range(0, n, self.batch):
                ch = sites[k0:k0 + self.batch]
                m = len(ch)
                tx = torch.zeros((m, 1, 256, 256), dtype=torch.float32, device=self.device)
                ys = torch.tensor([min(max(y + OFF, 0), 255) for y, _ in ch], dtype=torch.long, device=self.device)
                xs = torch.tensor([min(max(x + OFF, 0), 255) for _, x in ch], dtype=torch.long, device=self.device)
                tx[torch.arange(m, device=self.device), 0, ys, xs] = 1.0
                inp = torch.cat([bt.expand(m, -1, -1, -1), tx], dim=1)
                f = self.net(inp)[:, 0, OFF:OFF + CS, OFF:OFF + CS]
                out[k0:k0 + m] = torch.clamp(f, 0.0, 1.0).reshape(m, CS * CS)
        return out

    def power(self, f):
        x = f * self.range_eff
        x = x + self.pl_trnc_eff
        x = x + self.p_tx
        x = x / 10.0
        return torch.pow(10.0, x)

    def pair_values(self, F, rec):
        """F: (n, 150*150) clipped fields; rec: receiver indices. Returns V (4, n, n) float32, objective values
        of pair (i, j) for i < j and -inf elsewhere; objectives in the order of EVAL_KEYS."""
        n = F.shape[0]
        V = torch.full((4, n, n), float('-inf'), dtype=torch.float32, device=self.device)
        if n < 2:
            return V
        with torch.no_grad():
            P = self.power(F[:, rec])                          # (n, R)
            PN = P + self.n_lin
            A = (P > self.gc_lin).to(torch.float32)
            cnt = A.sum(dim=1)
            cov = cnt[:, None] + cnt[None, :] - A @ A.t()      # constructive coverage counts (exact in float32)
            del A
            B = self.block
            for i0 in range(0, n, B):
                Pi, PNi = P[i0:i0 + B], PN[i0:i0 + B]
                for j0 in range(i0, n, B):
                    Pj, PNj = P[j0:j0 + B], PN[j0:j0 + B]
                    s1 = Pi[:, None, :] / PNj[None, :, :]
                    s2 = Pj[None, :, :] / PNi[:, None, :]
                    torch.maximum(s1, s2, out=s1)
                    del s2
                    V[2, i0:i0 + B, j0:j0 + B] = s1.sum(dim=-1)
                    V[1, i0:i0 + B, j0:j0 + B] = (s1 >= self.g0_lin).sum(dim=-1).to(torch.float32)
                    s1.add_(1.0)
                    torch.log2(s1, out=s1)
                    V[3, i0:i0 + B, j0:j0 + B] = s1.sum(dim=-1)
                    del s1
            V[0] = cov
            lower = torch.ones((n, n), dtype=torch.float32, device=self.device).triu(diagonal=1) == 0
            V[:, lower] = float('-inf')
        return V


def best_pairs(V, m=None):
    """Best (i, j) per objective among the first m sites (all if m is None); returns [(i, j, value)] * 4."""
    out = []
    for q in range(4):
        W = V[q] if m is None else V[q, :m, :m]
        k = int(torch.argmax(W.reshape(-1)).item())
        i, j = divmod(k, W.shape[1])
        out.append((i, j, float(W[i, j].item())))
    return out


def process_map(b, ctx):
    ev, args, ps = ctx['ev'], ctx['args'], ctx['ps']
    dev = ctx['device']
    img_256, img_150 = ev.load_building_image(args.buildings_dir, b)
    bm = img_150 > 0.5
    outdoor = ~bm
    out_idx = np.flatnonzero(outdoor.ravel())
    ex = ExactScorer(ev, ctx['radionet'], dev, img_256, bm)
    S = len(ctx['set_names'])
    res = {'flags': 0, 'n_out': int(out_idx.size), 'n_union': 0, 't_fields': np.nan,
           'n_sites': np.zeros(S, np.int32), 't_pairs': np.full(S, np.nan, np.float32),
           'sel_coords': np.full((S, 4, 2, 2), -1, np.int16), 'sel_gpu': np.full((S, 4), np.nan),
           'sel_exact': np.full((S, 4, 4), np.nan), 'v2_gpu': np.full((S, 4 + N_TEST_PAIRS, 4), np.nan),
           'v2_np': np.full((S, 4 + N_TEST_PAIRS, 4), np.nan), 'v3_field': np.nan,
           'ref_coords': np.full((4, 2, 2), -1, np.int16), 'ref_raw': np.full((4, 4), np.nan),
           'ref_clip': np.full((4, 4), np.nan), 'ref_stored': np.full((4, 4), np.nan)}

    # ---- reference pairs of the release (256 x 256 frame in the table, crop frame here)
    release = ctx['release']
    if not all(release.has_reference_pair(b, rk) for rk in REF_KEYS):
        res['flags'] |= FLAGS['no_gt']
    else:
        for r, rk in enumerate(REF_KEYS):
            t1, t2 = release.reference_pair(b, rk)
            s = [[int(round(float(t1[0]))) - OFF, int(round(float(t1[1]))) - OFF],
                 [int(round(float(t2[0]))) - OFF, int(round(float(t2[1]))) - OFF]]
            res['ref_coords'][r] = s
            res['ref_stored'][r, r] = float(release.reference_row(b, rk)['score_search'])
            if not all(0 <= y < CS and 0 <= x < CS for y, x in s):
                res['flags'] |= FLAGS['ref_outside']
                continue
            if bm[s[0][0], s[0][1]] or bm[s[1][0], s[1][1]]:
                res['flags'] |= FLAGS['ref_indoor']
            if s[0] == s[1]:
                res['flags'] |= FLAGS['ref_coincident']
                continue
            res['ref_raw'][r] = ex.metrics(s[0], s[1], clipped=False)
            res['ref_clip'][r] = ex.metrics(s[0], s[1], clipped=True)

    # ---- candidate sets
    sets = []                                      # (name, sites)
    for s in ctx['strides']:
        sets.append(('grid%d' % s, grid_sites(outdoor, s)))
    if out_idx.size >= 2:
        rs, prefix = random_sites(out_idx, max(ctx['budgets']), args.seed, int(b), set(ctx['budgets']))
    else:
        rs, prefix = [], dict((N, 0) for N in ctx['budgets'])
    union, pos = [], {}
    for _, sl in sets + [('random', rs)]:
        for site in sl:
            if site not in pos:
                pos[site] = len(union)
                union.append(site)
    res['n_union'] = len(union)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    F = ps.fields(img_256, union) if union else None
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    res['t_fields'] = time.time() - t0
    rec = torch.from_numpy(out_idx).to(dev)
    rng = np.random.default_rng([int(args.seed), int(b), 14])
    v3 = 0.0

    def handle(si, sl, V, m):
        """Select, rescore and check the best pairs of set si (first m sites of sl)."""
        nonlocal v3
        nm = len(sl) if m is None else m
        res['n_sites'][si] = nm
        if nm < 2:
            res['flags'] |= FLAGS['few_sites']
            return
        bp = best_pairs(V, m)
        test = [(i, j) for i, j, _ in bp]
        while len(test) < 4 + N_TEST_PAIRS:
            i, j = sorted(rng.choice(nm, size=2, replace=False).tolist())
            test.append((i, j))
        for t, (i, j) in enumerate(test):
            res['v2_gpu'][si, t] = V[:, i, j].double().cpu().numpy()
            fi = F[pos[sl[i]]].reshape(CS, CS).cpu().numpy()
            fj = F[pos[sl[j]]].reshape(CS, CS).cpu().numpy()
            mm = ev.compute_2tx_metrics(fi, fj, building_mask=bm)
            res['v2_np'][si, t] = [float(mm[k]) for k in EVAL_KEYS]
        for q, (i, j, val) in enumerate(bp):
            res['sel_coords'][si, q] = [sl[i], sl[j]]
            res['sel_gpu'][si, q] = val
            res['sel_exact'][si, q] = ex.metrics(sl[i], sl[j], clipped=True)
            for site in (sl[i], sl[j]):
                d = np.abs(F[pos[site]].reshape(CS, CS).cpu().numpy() - ex.clip[site]).max()
                v3 = max(v3, float(d))

    for si, (name, sl) in enumerate(sets):
        if len(sl) < 2:
            res['n_sites'][si] = len(sl)
            res['flags'] |= FLAGS['few_sites']
            continue
        idx = torch.tensor([pos[x] for x in sl], dtype=torch.long, device=dev)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.time()
        V = ps.pair_values(F[idx], rec)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        res['t_pairs'][si] = time.time() - t1
        handle(si, sl, V, None)
        del V
    k0 = len(sets)
    if len(rs) >= 2:
        idx = torch.tensor([pos[x] for x in rs], dtype=torch.long, device=dev)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.time()
        V = ps.pair_values(F[idx], rec)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        res['t_pairs'][k0 + len(ctx['budgets']) - 1] = time.time() - t1     # all sites of the largest budget
        for bi, N in enumerate(ctx['budgets']):
            handle(k0 + bi, rs, V, prefix[N])
        del V
    else:
        res['flags'] |= FLAGS['few_sites']
    res['v3_field'] = v3
    if not (np.isfinite(res['ref_clip']).all()):
        res['flags'] |= FLAGS['nonfinite']
    ok = res['n_sites'] >= 2
    if not np.isfinite(res['sel_exact'][ok]).all():
        res['flags'] |= FLAGS['nonfinite']
    del F
    return res


def stats(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else float('nan'), int(x.size)


def report(out):
    files = sorted(glob.glob(os.path.join(out, 'grid_joint_*.npz')))
    if not files:
        sys.exit('no grid_joint_*.npz in %s' % out)
    Z = [np.load(f) for f in files]
    names = [str(s) for s in Z[0]['set_names']]
    A = {k: np.concatenate([z[k] for z in Z]) for k in ('city_ids', 'flags', 'n_sites', 'sel_exact', 'ref_clip')}
    if len(set(A['city_ids'].tolist())) != len(A['city_ids']):
        sys.exit('a map occurs in two files')
    den = np.stack([A['ref_clip'][:, q, q] for q in range(4)], axis=1)
    diag = np.stack([100.0 * A['sel_exact'][:, :, q, q] / den[:, None, q] for q in range(4)], axis=2)    # (C, S, 4)
    rows, lines = {}, ['Joint-2Tx search on %d maps (flagged maps: %d): mean +- std of the per-map ratios'
                       % (len(A['city_ids']), int((A['flags'] != 0).sum()))]
    lines.append('%-9s %6s' % ('set', 'sites') + ''.join('%17s' % s for s in SHORT) + '%8s' % 'Avg.')
    for si, nm in enumerate(names):
        cols = [stats(diag[:, si, q]) for q in range(4)]
        rows[nm] = dict(sites=float(A['n_sites'][:, si].mean()),
                        columns={SHORT[q]: dict(mean=c[0], std=c[1], n=c[2]) for q, c in enumerate(cols)},
                        average=float(np.mean([c[0] for c in cols])))
        lines.append('%-9s %6.0f' % (nm, rows[nm]['sites']) + ''.join('%9.2f +- %5.2f' % c[:2] for c in cols)
                     + '%8.2f' % rows[nm]['average'])
    print('\n'.join(lines))
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(dict(maps=len(A['city_ids']), files=files, rows=rows), f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root')
    ap.add_argument('--buildings_dir')
    ap.add_argument('--radionet_path', default='./checkpoints/saipp_net.pt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--city_start', type=int, default=0)
    ap.add_argument('--city_end', type=int, default=None)
    ap.add_argument('--strides', default='5,7,9,11,13,15,17,21,25,31')
    ap.add_argument('--budgets', default='1,50', help='random-site sets: sites of the first N random pairs')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--batch', type=int, default=64, help='sites per SAIPP-Net batch')
    ap.add_argument('--block', type=int, default=64, help='sites per block of the pair scoring')
    ap.add_argument('--report', action='store_true', help='merge the files of --out and print the table')
    args = ap.parse_args()
    if args.report:
        return report(args.out)
    if not (args.data_root and args.buildings_dir):
        ap.error('--data_root and --buildings_dir are required')
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    strides = [int(v) for v in args.strides.split(',')]
    budgets = [int(v) for v in args.budgets.split(',')]
    if budgets != sorted(budgets) or len(set(budgets)) != len(budgets):
        raise SystemExit('budgets must be increasing')
    set_names = ['grid%d' % s for s in strides] + ['sites%d' % N for N in budgets]
    release = Release(args.data_root, args.buildings_dir)
    all_maps = sorted(release.split_ids('sorted')[2], key=int)
    i1 = len(all_maps) if args.city_end is None else min(args.city_end, len(all_maps))
    maps = all_maps[args.city_start:i1]
    log('Maps %d..%d of %d (%d in this task); sets %s; seed %d; batch %d, block %d'
        % (args.city_start, i1, len(all_maps), len(maps), ' '.join(set_names), args.seed, args.batch, args.block))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        # TF32 off: identical arithmetic on all GPU types (Turing has no TF32), and batched and single-site
        # fields then agree to float32 rounding (check V3).
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    radionet = ev.load_radionet(args.radionet_path, device)
    ps = PairSearch(ev, radionet, device, args.batch, args.block)
    ctx = {'ev': ev, 'args': args, 'release': release, 'radionet': radionet, 'device': device, 'ps': ps,
           'strides': strides, 'budgets': budgets, 'set_names': set_names}
    C, S = len(maps), len(set_names)
    A = {'city_ids': np.array([int(b) for b in maps], np.int64), 'flags': np.zeros(C, np.int32),
         'n_out': np.zeros(C, np.int32), 'n_union': np.zeros(C, np.int32), 't_fields': np.zeros(C, np.float32),
         't_map': np.zeros(C, np.float32), 'n_sites': np.zeros((C, S), np.int32),
         't_pairs': np.full((C, S), np.nan, np.float32), 'sel_coords': np.full((C, S, 4, 2, 2), -1, np.int16),
         'sel_gpu': np.full((C, S, 4), np.nan), 'sel_exact': np.full((C, S, 4, 4), np.nan),
         'v2_gpu': np.full((C, S, 4 + N_TEST_PAIRS, 4), np.nan), 'v2_np': np.full((C, S, 4 + N_TEST_PAIRS, 4), np.nan),
         'v3_field': np.full(C, np.nan), 'ref_coords': np.full((C, 4, 2, 2), -1, np.int16),
         'ref_raw': np.full((C, 4, 4), np.nan), 'ref_clip': np.full((C, 4, 4), np.nan),
         'ref_stored': np.full((C, 4, 4), np.nan)}
    t1 = time.time()
    for ci, b in enumerate(maps):
        tm = time.time()
        res = process_map(b, ctx)
        for k in ('flags', 'n_out', 'n_union', 't_fields', 'n_sites', 't_pairs', 'sel_coords', 'sel_gpu',
                  'sel_exact', 'v2_gpu', 'v2_np', 'v3_field', 'ref_coords', 'ref_raw', 'ref_clip', 'ref_stored'):
            A[k][ci] = res[k]
        A['t_map'][ci] = time.time() - tm
        if (ci + 1) % 25 == 0 or ci == 0:
            el = time.time() - t1
            log('  %5d/%d maps  %.2f s/map  ETA %.0f s' % (ci + 1, C, el / (ci + 1), el / (ci + 1) * (C - ci - 1)))
    flagged = int((A['flags'] != 0).sum())
    log('Checks: maps %d, flagged %d (must be 0) %s; wall %.0f s' % (C, flagged, dict(
        (k, int(((A['flags'] & v) != 0).sum())) for k, v in FLAGS.items()), time.time() - t0))
    tag = 'grid_joint_%d_%d' % (args.city_start, i1)
    np.savez_compressed(os.path.join(args.out, tag + '.npz'), eval_keys=np.array(EVAL_KEYS),
                        ref_keys=np.array(REF_KEYS), set_names=np.array(set_names), strides=np.array(strides),
                        budgets=np.array(budgets), seed=np.int64(args.seed), **A)
    log('Saved %s.npz in %s' % (tag, args.out))
    sys.exit(0 if flagged == 0 else 2)


if __name__ == '__main__':
    main()
