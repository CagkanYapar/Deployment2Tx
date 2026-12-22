"""The timed requests of the placement methods, built from the modules of this repository.

Every request starts from the decoded and normalized city map (256 x 256, float32) in CPU memory; Fixed-1Tx requests
also receive the Tx1 site and its full FP32 radio map, and ValueField receives the 8-bit city map, which its pipeline
decodes. A request ends when the coordinates are on the CPU. Placements are returned in the 150 x 150 crop frame:
[y, x] for the Tx2 site of Fixed-1Tx, [[y1, x1], [y2, x2]] for Joint-2Tx.

What each request does (the steps of the evaluation scripts, plus the SAIPP-Net ranking where a method needs one):
  heatmap          model forward pass; its coordinate (hard argmax over the outdoor pixels)
  scoremap K       model forward pass; the K highest-scoring outdoor sites; K > 1: their SAIPP-Net radio maps and the
                   objective of each with the Tx1 radio map, the first best returned (K = 1: the top site)
  fixed_diffusion  N samples in one batch (50 DDIM steps, the noise of sample s of map b seeded with 1000 b + s), each
                   decoded by its outdoor argmax; N > 1: the distinct sites ranked as for the score map
  grid_fixed s     one site per s x s cell, all ranked as for the score map
  random_fixed n   n distinct random outdoor sites (seed 2026 and the map id); n = 1 is a draw without SAIPP-Net
  twinfield        forward pass, outdoor argmax of each channel with the collision rule
  sumfield         forward pass, 8-bit encoding, HDBSCAN extraction with the model's setting
  objfield         as sumfield
  twindiff N       N pairs from 50-step DDIM sampling (batches of 64, the fixed noise bank of seed 2026), decoded with
                   the collision rule; N > 1: radio maps of the distinct sites and the best pair under the objective
  valuefield k, K  evaluation/value_pipeline.py Deployment.request (value network, anchors, partner model, ranking)
  grid_joint s     one site per s x s cell; all pairs of the sites scored on the GPU, the first best pair returned
  random_joint     pairsN: N uniformly random pairs, each scored (N = 1: a draw only); sitesN: all pairs among the
                   sites of the first N random pairs (seed 2026 and the map id)
SAIPP-Net is called with the input path of the dataset generator (value_pipeline.GeneratorRadio), FP32, in batches of
at most 64 sites; its outputs are clipped to [0, 1]. Objectives use the generator's definitions (P_Tx = 23 dBm,
tau = 0.2: received power 10^((80 f - 104) / 10) mW; noise -84 dBm; joint SNR-Cov: f > 0.2 at either transmitter;
Fixed-1Tx SNR-Cov: power above -84 dBm at either transmitter) on the outdoor pixels of the crop.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from data.release import FIXED, JOINT, fixed_metric, joint_metric
from timing import protocol as T

OFF, CS, CROP = T.OFF, T.CS, T.CROP
SITE_BATCH = 64
SAMPLE_BATCH = 64                      # TwinDiff samples per forward pass
NOISE = 10.0 ** (-84.0 / 10.0)
SEED_RANDOM = 2026
JOINT_METRICS = [m for _, m in JOINT]
FIXED_METRICS = [m for _, m in FIXED]
FIXED_NAME = {m: n for n, m in FIXED}
JOINT_NAME = {m: n for n, m in JOINT}


# --------------------------------------------------------------------------------------------- SAIPP-Net and scoring

class Radio:
    """SAIPP-Net as the dataset generator calls it (FP32, the stacked city map and one-hot transmitter channel through
    torchvision's ToTensor), with a recorder of the batch size of every call."""

    def __init__(self, path, device):
        from evaluation import value_pipeline as VP
        VP.torch = torch                                   # the pipeline module imports torch lazily
        self.VP = VP
        self.g = VP.GeneratorRadio(path, device)
        T.require(all(p.dtype == torch.float32 for p in self.g.model.parameters()), 'SAIPP-Net is not FP32')
        self.device = device
        self.tc = VP.compute_tau_constants(0.2)
        self.calls = []
        self.g.model.register_forward_pre_hook(lambda m, inp: self.calls.append(int(inp[0].shape[0])))

    def set_map(self, building):
        self.g.building_tensor = torch.from_numpy(building).to(self.device)

    def forward(self, sites):
        """radio maps (n, 256, 256) of at most 64 sites (256 x 256 frame) on the device, not clipped"""
        with torch.no_grad():
            return self.g.model(self.VP.model_input(self.g, sites))[:, 0]

    def samples(self, building, sites, receivers):
        """values at the receivers (n, q), clipped to [0, 1], on the device; sites in the crop frame"""
        self.set_map(building)
        ry, rx = receivers
        out = []
        for o in range(0, len(sites), SITE_BATCH):
            full = self.forward([(int(y) + OFF, int(x) + OFF) for y, x in sites[o:o + SITE_BATCH]])
            out.append(full[:, ry, rx].clamp(0., 1.))
            del full
        return torch.cat(out) if len(out) > 1 else out[0]

    def power(self, s):
        """received power (mW) of clipped radio-map values"""
        return torch.pow(10., (self.tc['range_eff'] * s + self.tc['p_rx_offset']) / 10.)

    def tx1_field(self, building, tx1):
        """the full FP32 radio map of Tx1 (256 x 256, clipped to [0, 1], CPU), as the dataset generator computes it;
        one warm-up call, then a timed one (the time is recorded; it is not part of a Fixed-1Tx request)"""
        import time
        self.set_map(building)
        self.forward([tuple(tx1)])
        T.sync(torch)
        t0 = time.perf_counter()
        f = self.forward([tuple(tx1)])[0].float().cpu().numpy()
        T.sync(torch)
        dt = time.perf_counter() - t0
        return np.clip(f, 0.0, 1.0).astype(np.float32), dt


def receivers_of(center, device):
    """outdoor pixels of the crop (city map < 0.5), 256 x 256 frame, as index tensors on the device"""
    ys, xs = np.nonzero(center < .5)
    return (torch.as_tensor(ys + OFF, device=device, dtype=torch.long),
            torch.as_tensor(xs + OFF, device=device, dtype=torch.long))


def fixed_values(metric, p1, p2):
    """Fixed-1Tx objective of each candidate Tx2 (rows of p2: received powers at the receivers) with Tx1 (p1)"""
    a = p1[None, :]
    if metric.startswith('constr_cov'):
        return ((a > NOISE) | (p2 > NOISE)).sum(1).double()
    if metric.startswith('cap_constr'):
        return torch.log2(1. + (a + p2) / NOISE).sum(1, dtype=torch.float64)
    g = torch.maximum(a / (p2 + NOISE), p2 / (a + NOISE))
    if metric.startswith('sinr_cov'):
        gamma = 10. ** (float(metric.rsplit('_G', 1)[1]) / 10.)
        return (g >= gamma).sum(1).double()
    if metric.startswith('sinr_sum'):
        return g.sum(1, dtype=torch.float64)
    if metric.startswith('cap_sinr'):
        return torch.log2(1. + g).sum(1, dtype=torch.float64)
    raise ValueError(metric)


def fixed_site_values(radio, metric, building, f1, sites):
    """Fixed-1Tx objective of candidate Tx2 sites (crop frame) with the Tx1 radio map f1 (float64, on the device)"""
    center = building[CROP, CROP]
    rec = receivers_of(center, radio.device)
    p1 = radio.power(torch.from_numpy(np.ascontiguousarray(f1[CROP, CROP][center < .5])).to(radio.device))
    return fixed_values(metric, p1, radio.power(radio.samples(building, sites, rec)))


def rank_fixed(radio, metric, building, f1, sites):
    """index of the first best of the candidate Tx2 sites"""
    return int(torch.argmax(fixed_site_values(radio, metric, building, f1, sites)).item())


def pair_values(radio, metric, s, ia, ib):
    """joint objective of the pairs (ia[k], ib[k]) of rows of s (clipped values at the receivers)"""
    q = JOINT_METRICS.index(metric)
    return radio.VP.scores_for_pairs(s > .2, radio.power(s), ia, ib, q)[:, q]


def best_pair_all(radio, metric, s, rows=16, cols=128):
    """(i, j) of the first best pair over all pairs i < j of the rows of s, in row-major order; float32 expressions
    of the grid-search evaluation (baselines/grid_joint.py PairSearch)"""
    n = s.shape[0]
    T.require(n >= 2, 'fewer than two sites')
    q = JOINT_METRICS.index(metric)
    dev = s.device
    col = torch.arange(n, device=dev)
    if q == 0:
        a = (s > .2).float()
        cnt = a.sum(1)
        v = cnt[:, None] + cnt[None, :] - a @ a.t()             # coverage counts, exact in float32
        v = v.masked_fill(col[None, :] <= col[:, None], float('-inf'))
        k = int(torch.argmax(v.reshape(-1)).item())
        return divmod(k, n)
    p = radio.power(s)
    pn = p + NOISE
    best_v, best = None, None
    for i0 in range(0, n - 1, rows):
        i1 = min(i0 + rows, n)
        block = torch.full((i1 - i0, n), float('-inf'), device=dev)
        for j0 in range((i0 // cols) * cols, n, cols):
            j1 = min(j0 + cols, n)
            g = torch.maximum(p[i0:i1, None, :] / pn[None, j0:j1, :], p[None, j0:j1, :] / pn[i0:i1, None, :])
            if q == 1:
                block[:, j0:j1] = (g >= 1.).sum(-1).float()
            elif q == 2:
                block[:, j0:j1] = g.sum(-1)
            else:
                block[:, j0:j1] = torch.log2(g.add_(1.)).sum(-1)
            del g
        block = block.masked_fill(col[None, :] <= torch.arange(i0, i1, device=dev)[:, None], float('-inf'))
        k = torch.argmax(block.reshape(-1))
        v = block.reshape(-1)[k]
        if best_v is None or bool(v > best_v):                 # strictly larger: the first maximum is kept
            best_v, best = v, (i0 + int(k.item()) // n, int(k.item()) % n)
    return best


def random_outdoor_sites(center, n, map_id):
    """n distinct uniformly random outdoor sites of the crop (seed 2026 and the map id), in row-major order"""
    out = np.flatnonzero((~(center > .5)).ravel())
    rng = np.random.default_rng([SEED_RANDOM, int(map_id)])
    pick = np.sort(rng.choice(out.size, size=min(n, out.size), replace=False))
    return [divmod(int(out[i]), CS) for i in pick]


# --------------------------------------------------------------------------------------------- methods

def _resolve(path):
    p = os.path.abspath(os.path.expanduser(str(path)))
    T.require(os.path.isfile(p), 'missing checkpoint %s' % p)
    return p


class Method:
    """name, setting, objectives (generator metrics), budgets; load() before timing; request(case, inp)"""
    setting = 'Joint2Tx'
    needs_radio = False

    def __init__(self, ctx, spec, objectives, budgets=None):
        self.ctx, self.device, self.radio = ctx, ctx.device, ctx.radio
        self.objectives = list(objectives)
        self.budgets = list(budgets) if budgets is not None else list(self.default_budgets)
        self.checkpoints = {}
        self.models = {}
        self.load(spec)

    default_budgets = ('-',)

    def budget_label(self, b):
        return str(b)

    def load(self, spec):
        pass

    def clear_calls(self):
        if self.radio is not None:
            self.radio.calls.clear()

    def calls(self):
        """batch sizes of the SAIPP-Net calls of the last request"""
        return list(self.radio.calls) if self.radio is not None else []

    def cases(self, maps):
        name = FIXED_NAME if self.setting == 'Fixed1Tx' else JOINT_NAME
        return [dict(key='%s|%s|%s|%d' % (self.name, name[m], self.budget_label(b), mid), method=self.name,
                     label=self.label, setting=self.setting, metric=m, objective=name[m], budget=b,
                     budget_label=self.budget_label(b), map=mid)
                for m in self.objectives for b in self.budgets for mid in maps]


def _specs(spec, objectives, metric_of):
    """{generator metric: checkpoint} of the requested objectives from {name: path}"""
    T.require(isinstance(spec, dict), 'the entry must map objectives to checkpoints')
    by_metric = {}
    for k, v in spec.items():
        try:
            by_metric[metric_of(k)] = v
        except ValueError as e:
            raise T.Stop(str(e))
    out = {}
    for m in objectives:
        if m in by_metric:
            out[m] = _resolve(by_metric[m])
    return out


class Heatmap(Method):
    name, label, setting = 'heatmap', 'Fixed-1Tx heatmap', 'Fixed1Tx'
    target = 'tx2_PL'

    def load(self, spec):
        from evaluation.eval_fixed_discriminative import load_model
        paths = _specs(spec, self.objectives, fixed_metric)
        self.objectives = [m for m in self.objectives if m in paths]
        for m, p in paths.items():
            self.models[m], epoch = load_model(p, self.target, self.device)
            self.checkpoints[m] = dict(path=p, epoch=str(epoch))

    def forward(self, m, inp):
        center = inp['building'][CROP, CROP]
        x = np.stack((center, T.encode_pl(inp['f1'][CROP, CROP])))[None]
        with torch.no_grad():
            return self.models[m](torch.from_numpy(np.ascontiguousarray(x)).to(self.device)), center

    def request(self, c, inp):
        (logits, coords), center = self.forward(c['metric'], inp)
        q = np.rint(coords[0].float().cpu().numpy()).astype(int)
        ok = 0 <= q[0] < CS and 0 <= q[1] < CS and not center[q[0], q[1]] > .5
        return {'placement': [int(q[0]), int(q[1])] if ok else None}


class Scoremap(Heatmap):
    name, label, target = 'scoremap', 'Fixed-1Tx score map shortlist', 'scoremap'
    default_budgets = (1, 5, 10, 50, 200)
    needs_radio = True

    def budget_label(self, b):
        return 'K=%d' % b

    def request(self, c, inp):
        from evaluation.eval_fixed_discriminative import extract_topk
        (logits, _), center = self.forward(c['metric'], inp)
        tk, sc = extract_topk(logits[0, 0].float().cpu().numpy(), c['budget'], center > .5)
        T.require(np.isfinite(sc).all(), 'fewer than K outdoor sites')
        j = 0 if c['budget'] == 1 else rank_fixed(self.radio, c['metric'], inp['building'], inp['f1'], tk.tolist())
        return {'placement': [int(tk[j][0]), int(tk[j][1])]}


class FixedDiffusion(Method):
    name, label, setting = 'fixed_diffusion', 'Fixed-1Tx diffusion', 'Fixed1Tx'
    default_budgets = (1, 5, 10, 20, 50, 100)
    needs_radio = True

    def budget_label(self, b):
        return 'N=%d' % b

    def load(self, spec):
        from evaluation.eval_fixed_diffusion import Sampler
        self.S = Sampler(self.ctx.diffusion_steps, max(self.budgets), device=torch.device(self.device))
        paths = _specs(spec, self.objectives, fixed_metric)
        self.objectives = [m for m in self.objectives if m in paths]
        for m, p in paths.items():
            self.models[m], epoch = self.S.load(p)
            self.checkpoints[m] = dict(path=p, epoch=epoch)

    def request(self, c, inp):
        from evaluation.eval_fixed_diffusion import decode
        center = inp['building'][CROP, CROP]
        n = c['budget']
        cond = torch.from_numpy(np.ascontiguousarray(np.stack((center, T.encode_pl(inp['f1'][CROP, CROP])))[None]))
        maps = self.S.sample(self.models[c['metric']], cond.to(self.device).repeat(n, 1, 1, 1),
                             [1000 * int(c['map']) + s for s in range(n)])
        outdoor = ~(center > .5)
        sites = [decode(maps[s], outdoor) for s in range(n)]
        if n == 1:
            return {'placement': list(sites[0]), 'info': {'proposals': sites}}
        distinct = sorted(set(sites))
        T.require(all(s[0] >= 0 for s in distinct), 'a sample has no outdoor pixel')
        v = fixed_site_values(self.radio, c['metric'], inp['building'], inp['f1'], distinct)
        value = dict(zip(distinct, v.cpu().numpy().tolist()))
        best = max(value.values())
        site = next(s for s in sites if value[s] == best)                 # the first sample with the best value
        return {'placement': list(site), 'info': {'proposals': sites}}


class GridFixed(Method):
    name, label, setting = 'grid_fixed', 'Fixed-1Tx grid search', 'Fixed1Tx'
    default_budgets = (3, 5, 7, 9, 11, 13, 15, 17, 21, 25, 31)
    needs_radio = True

    def budget_label(self, b):
        return 's=%d' % b

    def request(self, c, inp):
        from baselines.grid_fixed import grid_sites
        center = inp['building'][CROP, CROP]
        ys, xs = grid_sites(~(center > .5), c['budget'])
        sites = list(zip(ys.tolist(), xs.tolist()))
        j = rank_fixed(self.radio, c['metric'], inp['building'], inp['f1'], sites)
        return {'placement': [int(sites[j][0]), int(sites[j][1])], 'info': {'sites': len(sites)}}


class RandomFixed(Method):
    name, label, setting = 'random_fixed', 'Fixed-1Tx random sites', 'Fixed1Tx'
    default_budgets = (1, 100)
    needs_radio = True

    def budget_label(self, b):
        return 'n=%d' % b

    def request(self, c, inp):
        center = inp['building'][CROP, CROP]
        sites = random_outdoor_sites(center, c['budget'], c['map'])
        j = 0 if len(sites) == 1 else rank_fixed(self.radio, c['metric'], inp['building'], inp['f1'], sites)
        return {'placement': [int(sites[j][0]), int(sites[j][1])]}


class TwinField(Method):
    name, label = 'twinfield_l2', 'TwinField (L2 loss)'

    def load(self, spec):
        from evaluation import joint_eval_utils as ev
        paths = _specs(spec, self.objectives, joint_metric)
        self.objectives = [m for m in self.objectives if m in paths]
        for m, p in paths.items():
            self.models[m] = ev.load_model_i(os.path.dirname(p), self.device, os.path.basename(p)).eval()
            self.checkpoints[m] = dict(path=p)

    def request(self, c, inp):
        from evaluation.eval_utils import tf_forward, decode_outdoor_distinct
        center = np.ascontiguousarray(inp['building'][CROP, CROP])
        ch = tf_forward(self.models[c['metric']], center, self.device)
        s, rep = decode_outdoor_distinct(ch[0], ch[1], center <= 0.5)
        return {'placement': [[int(v) for v in s[0]], [int(v) for v in s[1]]], 'info': {'repaired': bool(rep)}}


class TwinFieldS2(TwinField):
    name, label = 'twinfield_s2', 'TwinField (Stage-2 loss)'


class SumField(Method):
    name, label, method = 'sumfield', 'SumField + HDBSCAN', 'SumField'

    def load(self, spec):
        from evaluation import sumobj_lib as L
        from evaluation.eval_sumobj import load_model
        self.L = L
        _, self.hd = L.modules()
        self.objectives = [m for m in self.objectives if (self.method, m) in L.PAPER_SETTINGS]
        paths = _specs(spec, self.objectives, joint_metric)
        self.objectives = [m for m in self.objectives if m in paths]
        self.params = {}
        for m, p in paths.items():
            self.models[m] = load_model(p, self.device)
            self.params[m] = L.hdb_params(*L.PAPER_SETTINGS[(self.method, m)])
            self.checkpoints[m] = dict(path=p, hdbscan=self.params[m])

    def request(self, c, inp):
        center = np.ascontiguousarray(inp['building'][CROP, CROP])
        x = torch.from_numpy(center).unsqueeze(0).unsqueeze(0).to(self.device)
        u8 = self.L.predict_u8(self.models[c['metric']], x, torch, F)[0]
        sites, n_clusters = self.L.decode(self.hd, u8, center <= 0.5, self.params[c['metric']])
        return {'placement': sites, 'info': {'clusters': n_clusters}}


class ObjField(SumField):
    name, label, method = 'objfield', 'ObjField + HDBSCAN', 'ObjField'


class TwinDiff(Method):
    name, label, prediction_type = 'twindiff_x0', 'TwinDiff (x0)', 'x0'
    default_budgets = (1, 5, 10, 25, 50, 100)
    needs_radio = True

    def budget_label(self, b):
        return 'N=%d' % b

    def load(self, spec):
        from training import twindiff_common as common
        from models.diffusion_2tx import create_diffusion_2tx_model
        self.common = common
        paths = _specs(spec, self.objectives, joint_metric)
        self.objectives = [m for m in self.objectives if m in paths]
        self.diffusion = {}
        for m, p in paths.items():
            ck = common.load_checkpoint(p, 'cpu')
            cfg = ck.get('config', ck.get('args', {}))
            T.require(ck.get('prediction_type', cfg.get('prediction_type')) == self.prediction_type,
                      '%s: prediction type %s, expected %s' % (p, cfg.get('prediction_type'), self.prediction_type))
            T.require(cfg.get('metric_name') == m, '%s was trained for %s, not %s' % (p, cfg.get('metric_name'), m))
            steps = int(cfg.get('diffusion_steps', cfg.get('num_diffusion_steps', 1000)))
            model = create_diffusion_2tx_model(img_size=150).to(self.device)
            model.load_state_dict(ck['model_state_dict'], strict=True)
            self.models[m] = model.eval()
            self.diffusion[m] = common.Diffusion(steps, torch.device(self.device))
            self.checkpoints[m] = dict(path=p, epoch=ck.get('epoch'), diffusion_steps=steps)
            del ck

    def request(self, c, inp):
        m, k, common = c['metric'], c['budget'], self.common
        center = np.ascontiguousarray(inp['building'][CROP, CROP])
        b = torch.from_numpy(center).unsqueeze(0).unsqueeze(0).to(self.device)
        pairs = []
        with torch.no_grad():
            for offset in range(0, k, SAMPLE_BATCH):
                n = min(SAMPLE_BATCH, k - offset)
                noise = torch.cat([common.fixed_noise([str(c['map'])], j, SEED_RANDOM, self.device)
                                   for j in range(offset, offset + n)], dim=0)
                building = b.expand(n, -1, -1, -1)
                fields = common.sample_fields(self.models[m], building, m, self.diffusion[m], self.prediction_type,
                                              noise, self.ctx.inference_steps, True)
                coords, _ = common.decode_pairs(fields, building)
                pairs.extend(coords.cpu().numpy().tolist())
                del fields, noise, coords
        if k == 1:
            return {'placement': pairs[0], 'info': {'proposals': pairs}}
        sites = sorted({tuple(p) for pair in pairs for p in pair})
        index = {s: i for i, s in enumerate(sites)}
        s = self.radio.samples(inp['building'], sites, receivers_of(center, self.device))
        ia = torch.as_tensor([index[tuple(p[0])] for p in pairs], device=self.device)
        ib = torch.as_tensor([index[tuple(p[1])] for p in pairs], device=self.device)
        j = int(torch.argmax(pair_values(self.radio, m, s, ia, ib)).item())
        return {'placement': pairs[j], 'info': {'proposals': pairs}}


class TwinDiffEps(TwinDiff):
    name, label, prediction_type = 'twindiff_eps', 'TwinDiff (eps)', 'epsilon'


class ValueField(Method):
    name, label = 'valuefield', 'ValueField'
    default_budgets = tuple((kind, k, K) for kind in ('single', 'four-head')
                            for k, K in ((1, 1), (2, 2), (3, 5), (5, 10), (10, 20)))

    def budget_label(self, b):
        return '%s k=%d K=%d' % b

    def load(self, spec):
        from evaluation import value_pipeline as VP
        T.require(isinstance(spec, dict) and 'value_run' in spec and 'partners' in spec,
                  'valuefield needs "value_run" and "partners" (four checkpoints)')
        self.VP = VP
        kinds = sorted({b[0] for b in self.budgets})
        names = sorted({VP.network_for(kind, JOINT_METRICS.index(m))[0] for kind in kinds for m in self.objectives})
        value = {n: _resolve(os.path.join(spec['value_run'], 'networks', n, 'best_select.pt')) for n in names}
        partners = [_resolve(p) for p in spec['partners']]
        self.vm = VP.Models(self.ctx.radionet_path, value, partners, self.device)
        self.dep = VP.Deployment(self.vm, timed=True)
        self.value_calls = []
        self.vm.radio.model.register_forward_pre_hook(lambda mod, inp: self.value_calls.append(int(inp[0].shape[0])))
        self.checkpoints = dict(value=self.vm.value_records, partners=self.vm.partner_records)

    def clear_calls(self):
        self.value_calls.clear()

    def calls(self):
        return list(self.value_calls)

    def request(self, c, inp):
        kind, k, K = c['budget']
        q = JOINT_METRICS.index(c['metric'])
        network, head = self.VP.network_for(kind, q)
        r = self.dep.request(inp['u8'], network, head, q, k, K)
        pair = [[int(v) - OFF for v in s] for s in r['yx']]
        return {'placement': pair, 'info': {'fields': int(r['fields']), 'pairs': int(r['pairs']),
                                            'request_s': float(r['total_s'])}}


class GridJoint(Method):
    name, label = 'grid_joint', 'Joint-2Tx grid search'
    default_budgets = (5, 7, 9, 11, 13, 15, 17, 21, 25, 31)
    needs_radio = True

    def budget_label(self, b):
        return 's=%d' % b

    def sites(self, c, center):
        from baselines.grid_joint import grid_sites
        return grid_sites(~(center > .5), c['budget'])

    def request(self, c, inp):
        center = np.ascontiguousarray(inp['building'][CROP, CROP])
        sites = self.sites(c, center)
        s = self.radio.samples(inp['building'], sites, receivers_of(center, self.device))
        i, j = best_pair_all(self.radio, c['metric'], s)
        return {'placement': [list(sites[i]), list(sites[j])], 'info': {'sites': len(sites)}}


class RandomJoint(GridJoint):
    name, label = 'random_joint', 'Joint-2Tx random search'
    default_budgets = ('pairs1', 'pairs10', 'pairs100', 'sites50', 'sites100')

    def budget_label(self, b):
        return b

    def request(self, c, inp):
        from baselines.grid_joint import random_pairs, random_sites
        center = np.ascontiguousarray(inp['building'][CROP, CROP])
        out = np.flatnonzero((~(center > .5)).ravel())
        b = c['budget']
        if b.startswith('sites'):
            n = int(b[5:])
            order, prefix = random_sites(out, n, SEED_RANDOM, c['map'], {n})
            sites = order[:prefix[n]]
            s = self.radio.samples(inp['building'], sites, receivers_of(center, self.device))
            i, j = best_pair_all(self.radio, c['metric'], s)
            return {'placement': [list(sites[i]), list(sites[j])], 'info': {'sites': len(sites)}}
        n = int(b[5:])
        ia, ib = random_pairs(out.size, n, SEED_RANDOM, c['map'])
        pairs = [[list(divmod(int(out[i]), CS)), list(divmod(int(out[j]), CS))] for i, j in zip(ia, ib)]
        if n == 1:
            return {'placement': pairs[0]}
        sites = sorted({tuple(p) for pair in pairs for p in pair})
        index = {s: i for i, s in enumerate(sites)}
        s = self.radio.samples(inp['building'], sites, receivers_of(center, self.device))
        ja = torch.as_tensor([index[tuple(p[0])] for p in pairs], device=self.device)
        jb = torch.as_tensor([index[tuple(p[1])] for p in pairs], device=self.device)
        j = int(torch.argmax(pair_values(self.radio, c['metric'], s, ja, jb)).item())
        return {'placement': pairs[j], 'info': {'sites': len(sites)}}


METHODS = {cls.name: cls for cls in (Heatmap, Scoremap, FixedDiffusion, GridFixed, RandomFixed, TwinField,
                                     TwinFieldS2, SumField, ObjField, TwinDiff, TwinDiffEps, ValueField, GridJoint,
                                     RandomJoint)}
NO_CHECKPOINT = ('grid_fixed', 'random_fixed', 'grid_joint', 'random_joint')
