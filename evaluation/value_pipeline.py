"""ValueField: one deployment request (Section 6.5 of the paper), as the paper's evaluation and timing run it.

A request for one map, objective m, value network and budget (k, K):
  1. value network on the 150 x 150 building crop: predicted V/Q* (the four-head network: head m);
  2. anchors: the k outdoor sites ranked highest by it, each more than 5 pixels (Chebyshev) from the
     anchors before it (nms_order);
  3. SAIPP-Net fields of the k anchors, one batch, through the value-map generator's input path;
  4. partner: the objective's Fixed-1Tx score-map model, one batch of k inputs. Each input is the building
     crop and the anchor's field encoded as the Fixed-1Tx dataset stores Tx1 (clip(255 f) as uint8);
  5. each anchor's K highest-scoring outdoor sites other than itself in its partner map;
  6. SAIPP-Net fields of those sites not computed in step 3, in ascending site order, batches of 64;
  7. the objective of every (anchor, partner) pair with the value-map generator's paired expressions;
     the first maximum in (anchor rank, partner rank) order is returned.
With k = K = 1 there is one candidate pair and nothing to rank: steps 6 and 7 are skipped (score NaN).
Steps 3 and 6 are the only propagation-model evaluations; their number is the request's field count.

The definitions below are those of the paper's evaluation, verbatim; Models loads the networks from given files.
"""
from pathlib import Path
import time

import numpy as np

JOINT = ['SNR-Cov', 'SINR-Cov', 'SINR-Sum', 'SINR-Cap']
JOINT_METRIC = ['constr_cov_gc0.2', 'sinr_cov_N-84.0_G0.0', 'sinr_sum_N-84.0', 'cap_sinr_N-84.0']
PARTNER_METRIC = ['constr_cov_gc-88.0', 'sinr_cov_N-84.0_G0.0', 'sinr_sum_N-84.0', 'cap_sinr_N-84.0']
NETWORKS = {'SNR-Cov': [0], 'SINR-Cov': [1], 'SINR-Sum': [2], 'SINR-Cap': [3], 'all': [0, 1, 2, 3]}
KINDS = ['single', 'four-head']            # the objective's own network / the four-head network
BUDGETS = [(1, 1), (2, 2), (3, 5), (5, 10), (10, 20)]
NOISE = 10. ** (-84. / 10.)
OFF, CS = 53, 150
torch = None                               # imported by Models (keeps --help and the merge CPU-only)
P_TX_DBM = 23.0


class Stop(Exception):
    """A failed check; the scripts print it as one error line."""


def require(ok, message):
    if not ok:
        raise Stop(message)


def network_for(kind, m):
    """(network name, output channel) that serves objective m."""
    return (JOINT[m], 0) if kind == 'single' else ('all', m)


def read_image(buildings, city):
    from PIL import Image
    with Image.open(Path(buildings) / ('%d.png' % city)) as im:
        image = np.array(im.convert('L'))
    require(image.shape == (256, 256) and image.dtype == np.uint8, 'Unexpected building image: %d' % city)
    return image


def candidates(image):
    """Outdoor sites of the 150 x 150 centre in row-major order: transmitter candidates and receivers,
    as in the value-map generator (building / 255 < 0.5)."""
    building = image.astype(np.float32) / 255.
    return building, np.argwhere(building[OFF:OFF + CS, OFF:OFF + CS] < .5) + OFF


def ranking(values):
    return np.lexsort((np.arange(len(values)), -values.astype(np.float64)))


def nms_order(values, cand, limit):
    chosen = []
    c = cand.astype(np.int32)
    for a in ranking(values):
        if not chosen or np.all(np.max(np.abs(c[chosen] - c[a]), axis=1) > 5):
            chosen.append(int(a))
            if len(chosen) == limit:
                break
    return np.asarray(chosen, np.int32)


def scores_for_pairs(masks, powers, a, b, metric=None):
    """Paired FP32 expressions; SS accumulation is FP64 as accepted in Stage 1."""
    result = torch.zeros((len(a), 4), dtype=torch.float32, device=powers.device)
    if metric is None or metric == 0:
        result[:, 0] = (masks[a] | masks[b]).sum(-1).float()
    if metric is None or metric > 0:
        p, q = powers[a], powers[b]
        g = torch.maximum(p / (q + NOISE), q / (p + NOISE))
        if metric is None or metric == 1:
            result[:, 1] = (g >= 1.).sum(-1).float()
        if metric is None or metric == 2:
            result[:, 2] = g.sum(-1, dtype=torch.float64).float()
        if metric is None or metric == 3:
            result[:, 3] = torch.log2(1. + g).sum(-1)
    return result


def model_input(obj, sites):
    # Match the original predict_radio_map_batch input layout and FP32 dtype.
    building = obj.building_tensor.cpu().numpy()
    if building.max() > 1:
        building = building.astype(np.float32) / 255.0
    batch = []
    for y, x in sites:
        onehot = np.zeros((256, 256), np.float32)
        onehot[y, x] = 1.
        batch.append(obj.transform(np.stack((building, onehot), axis=2)))
    return torch.stack(batch).to(obj.device).float()


def compute_tau_constants(tau):
    """Compute tau-dependent conversion constants."""
    range_eff = 100.0 * (1.0 - tau)
    pl_trnc_eff = 100.0 * tau - 147.0
    p_rx_offset = pl_trnc_eff + P_TX_DBM
    p_max_lin = 10.0 ** ((range_eff * 1.0 + p_rx_offset) / 10.0)
    p_min_lin = 10.0 ** ((range_eff * 0.0 + p_rx_offset) / 10.0)
    f_comb_max = (range_eff + 10.0 * np.log10(2.0)) / range_eff
    return {
        'range_eff': range_eff,
        'pl_trnc_eff': pl_trnc_eff,
        'p_rx_offset': p_rx_offset,
        'p_max_lin': p_max_lin,
        'p_min_lin': p_min_lin,
        'f_comb_max': f_comb_max,
    }


def to_tensor_levels():
    """torchvision's ToTensor of the grey levels 0-255 (float32 x / 255, divided on the CPU), the values
    FixedTx1Dataset gives the 8-bit building and Tx1 images."""
    import torch
    from PIL import Image
    from torchvision import transforms
    image = Image.fromarray(np.arange(256, dtype=np.uint8)[None])
    require(image.mode == 'L', 'Unexpected PIL mode %s for the grey levels.' % image.mode)
    levels = transforms.ToTensor()(image)
    require(tuple(levels.shape) == (1, 1, 256) and levels.dtype == torch.float32, 'Unexpected ToTensor output.')
    return levels.reshape(256)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class GeneratorRadio:
    """SAIPP-Net as the value-map generator calls it: FP32, input ToTensor of the stacked city map / 255 and a
    one-hot transmitter channel (model_input), tau constants of the generator (P_Tx = 23 dBm, tau = 0.2)."""
    def __init__(self, model_path, device, tau=.2):
        from torchvision import transforms
        from models.saipp_net import RadioNet
        self.device = device
        self.tau = tau
        self.tc = compute_tau_constants(tau)
        self.model = RadioNet(inputs=2).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        self.model.eval()
        self.transform = transforms.ToTensor()
        self.building_tensor = None


class Models:
    """SAIPP-Net (the generator's input path), the value networks and the four partners, loaded once and kept
    resident. value: {network name: best_select.pt of training/train_value.py}; partners: four checkpoints in the
    order of PARTNER_METRIC (the -88 dBm SNR-Cov partner, then the Fixed-1Tx score map models of SINR-Cov, SINR-Sum
    and SINR-Cap)."""
    def __init__(self, radionet_path, value, partners, device):
        global torch
        import torch as torch_module
        torch = torch_module
        from models.discriminative import ValueDCNet, create_model_deep
        from models.fixed_tx1_model_utils import patch_discriminative
        self.device = device
        self.radio = GeneratorRadio(radionet_path, device)
        require(all(p.dtype == torch.float32 for p in self.radio.model.parameters()), 'SAIPP-Net is not FP32.')
        self.value, self.value_records = {}, {}
        for name, path in value.items():
            state = torch.load(str(path), map_location=device, weights_only=False)
            require(state.get('network') == name and list(state.get('channels', [])) == NETWORKS[name],
                    'Checkpoint %s belongs to another network.' % path)
            net = ValueDCNet(len(NETWORKS[name]))
            net.load_state_dict(state['model'])
            self.value[name] = net.to(device).eval()
            self.value_records[name] = dict(path=str(path), epoch=int(state.get('epoch', -1)))
        require(len(partners) == 4, 'four partner checkpoints are needed')
        self.partner, self.partner_records = {}, {}
        for m, path in enumerate(partners):                      # as eval_fixed_tx1_discriminative.py
            net = create_model_deep(arch='dcnet_150', coord_method='hard_argmax', temperature=0.01,
                                    use_masking=True, img_size=150)
            patch_discriminative(net, in_channels=2)
            state = torch.load(str(path), map_location=device, weights_only=False)
            net.load_state_dict(state['model_state_dict'])
            self.partner[m] = net.to(device).eval()
            self.partner_records[m] = dict(path=str(path), epoch=state.get('epoch'))


class Deployment:
    def __init__(self, models, timed=False):
        self.models = models
        self.radio = models.radio
        self.device = models.device
        self.tc = models.radio.tc
        self.clock = (sync if str(self.device).startswith('cuda') else time.perf_counter) if timed else (lambda: 0.)
        # The partner input looks up ToTensor's 256 quotients instead of dividing on the device: on the GPU,
        # PyTorch divides by a CPU scalar as x * (1/255), which differs from x / 255 by one float32 ulp for 126
        # of the 256 levels, so the input would not be bit-identical to FixedTx1Dataset's.
        self.levels = to_tensor_levels().to(self.device)

    def predict(self, building, network):
        """Step 1: the value network's output (channels x 150 x 150) on the building crop."""
        x = torch.from_numpy(np.ascontiguousarray(building[OFF:OFF + CS, OFF:OFF + CS])[None, None]).to(self.device)
        with torch.no_grad():
            return self.models.value[network](x)[0].cpu().numpy()

    def set_map(self, building, cand):
        """Map state shared by the SAIPP-Net calls of a request: building tensor and receivers."""
        self.radio.building_tensor = torch.from_numpy(building).to(self.device)
        self.ry, self.rx = (torch.as_tensor(cand[:, d], device=self.device, dtype=torch.long) for d in (0, 1))

    def fields(self, yx, keep_crop=False):
        """SAIPP-Net output at the given sites (256-frame y, x; one batch of at most 64): the receiver
        values clamped to [0, 1] and, if asked, the clamped 150 x 150 crop of each field."""
        require(len(yx) <= 64, 'More than 64 sites in one SAIPP-Net batch.')
        with torch.no_grad():
            full = self.radio.model(model_input(self.radio, yx))[:, 0]
        samples = full[:, self.ry, self.rx].clamp(0., 1.)
        crop = full[:, OFF:OFF + CS, OFF:OFF + CS].clamp(0., 1.) if keep_crop else None
        return samples, crop

    @staticmethod
    def encode(crops):
        """Tx1 field as the Fixed-1Tx dataset stores it: clip(255 f) as uint8 (truncated like numpy's astype)."""
        return (crops * 255.).clamp(0., 255.).to(torch.uint8)

    def partner_input(self, image, pl):
        """FixedTx1Dataset input (use_center, Tx1 'PL'): ToTensor of the 8-bit building crop and of the
        8-bit Tx1 crops pl (n x 150 x 150 uint8), bit-identical (ToTensor's values looked up, see __init__)."""
        b = self.levels[torch.from_numpy(np.ascontiguousarray(image[OFF:OFF + CS, OFF:OFF + CS])).to(self.device).long()]
        return torch.cat([b[None, None].expand(len(pl), 1, CS, CS), self.levels[pl.long()][:, None]], dim=1)

    def request(self, image, network, head, m, k, K, pred=None):
        """One deployment request (steps 1-7 of the module docstring)."""
        t = [self.clock()]
        building, cand = candidates(image)
        require(len(cand) >= 2, 'Fewer than two outdoor sites.')
        local = cand - OFF
        if pred is None:
            pred = self.predict(building, network)
        values = pred[head][local[:, 0], local[:, 1]]
        require(np.isfinite(values).all(), 'Non-finite value-network output.')
        t.append(self.clock())
        anchors = nms_order(values, cand, k)
        self.set_map(building, cand)
        t.append(self.clock())
        a_samples, crops = self.fields(cand[anchors], keep_crop=True)
        t.append(self.clock())
        with torch.no_grad():
            logits, _ = self.models.partner[m](self.partner_input(image, self.encode(crops)))
        score_maps = logits[:, 0].float().cpu().numpy()
        lists = []
        for r, a in enumerate(anchors):
            s = score_maps[r][local[:, 0], local[:, 1]].astype(np.float64)
            s[a] = -np.inf
            o = np.argsort(-s, kind='stable')
            lists.append(o[o != a][:K])
        t.append(self.clock())
        pairs = [(int(a), int(b)) for r, a in enumerate(anchors) for b in lists[r]]
        names = ('value_network_s', 'anchors_s', 'anchor_fields_s', 'partner_s', 'partner_fields_s', 'scoring_s')
        if len(pairs) == 1:
            # One candidate (k = K = 1): nothing to rank, so no further SAIPP-Net call (as for TwinDiff with
            # N = 1 and the Fixed-1Tx score map with K = 1); the anchor's field was needed for the partner input.
            a, b = pairs[0]
            t += [t[-1], t[-1]]
            return dict(pair=[a, b], yx=[cand[a].tolist(), cand[b].tolist()], score=float('nan'), fields=len(anchors),
                        pairs=1, anchors=anchors, partners=lists, pair_scores=np.full(1, np.nan),
                        total_s=t[-1] - t[0], **{n: t[i + 1] - t[i] for i, n in enumerate(names)})
        new = np.setdiff1d(np.unique(np.concatenate(lists)), anchors)
        parts = [a_samples]
        for o in range(0, len(new), 64):
            parts.append(self.fields(cand[new[o:o + 64]])[0])
        t.append(self.clock())
        samples = torch.cat(parts) if len(parts) > 1 else a_samples
        masks = samples > .2
        powers = torch.pow(10., (self.tc['range_eff'] * samples + self.tc['p_rx_offset']) / 10.)
        sites = np.concatenate([anchors, new])
        position = {int(s): i for i, s in enumerate(sites)}
        ai = torch.as_tensor([position[a] for a, _ in pairs], device=self.device)
        bi = torch.as_tensor([position[b] for _, b in pairs], device=self.device)
        with torch.no_grad():
            scores = scores_for_pairs(masks, powers, ai, bi, m)[:, m].cpu().numpy()
        best = int(np.argmax(scores))
        a, b = pairs[best]
        t.append(self.clock())
        return dict(pair=[a, b], yx=[cand[a].tolist(), cand[b].tolist()], score=float(scores[best]),
                    fields=len(sites), pairs=len(pairs), anchors=anchors, partners=lists, pair_scores=scores,
                    total_s=t[-1] - t[0], **{n: t[i + 1] - t[i] for i, n in enumerate(names)})
