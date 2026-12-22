"""
Shared parts of the evaluation scripts: the release, the TwinField forward pass and decoder, the Joint-2Tx scoring
of a placement against the four reference pairs, and the paper's estimator.

Joint-2Tx scoring (Section 7 of the paper): a placement and the reference pair of each objective are scored alike,
with SAIPP-Net radio maps clipped to [0, 1] (sumobj_lib.Scorer) and compute_2tx_metrics of joint_eval_utils
(SNR-Cov at -88 dBm). The per-map ratio is 100 * J(placement) / J(reference pair of the evaluated objective), and
the tables give the mean and the standard deviation (ddof 1) of these ratios over the test maps.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, JOINT, FIXED  # noqa: E402
from evaluation import sumobj_lib as L  # noqa: E402

OFF, CS = 53, 150
JOINT_METRICS = [m for _, m in JOINT]
assert JOINT_METRICS == L.REF_KEYS                     # the scorer's first four values follow this order
PAPER_NAME = {m: n for n, m in JOINT}


def add_data_args(p, radionet=True):
    p.add_argument('--data_root', required=True, help='release root (RadioMapSeerDeployment2Tx)')
    p.add_argument('--buildings_dir', required=True, help='city maps (buildings.zip of the DataPort page)')
    if radionet:
        p.add_argument('--radionet_path', default='./checkpoints/saipp_net.pt', help='SAIPP-Net checkpoint')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--max_maps', type=int, default=0, help='first N maps only (0: all)')


def split_maps(release, split, max_maps=0, ordering='sorted'):
    train, val, test = release.split_ids(ordering)
    ids = {'val': val, 'test': test}[split]
    return ids[:max_maps] if max_maps else ids


def ref_sites(release, city, metric):
    """Reference pair of an objective in the 150x150 crop frame (integers)."""
    t1, t2 = release.reference_pair(city, metric)
    return [[int(round(float(t1[0]))) - OFF, int(round(float(t1[1]))) - OFF],
            [int(round(float(t2[0]))) - OFF, int(round(float(t2[1]))) - OFF]]


class JointScoring:
    """Scores placements of one map against the reference pairs of the four Joint-2Tx objectives."""

    def __init__(self, release, radionet_path, device):
        self.ev, self.hd = L.modules()
        self.release = release
        self.radionet = self.ev.load_radionet(radionet_path, device)
        self.scorer = L.Scorer(self.ev, self.radionet, device)
        self.city = None

    def new_map(self, city):
        """Loads the city map; returns (img_256, img_150); computes the reference values of the four objectives."""
        self.city = str(city)
        img_256, img_150 = self.ev.load_building_image(self.release.buildings_dir, self.city)
        self.scorer.new_map(img_256, img_150)
        self.ref = np.array([self.scorer.pair(ref_sites(self.release, self.city, m))[k]
                             for k, m in enumerate(JOINT_METRICS)])          # reference value of each objective
        return img_256, img_150

    def values(self, sites):
        """All metrics of a placement (order sumobj_lib.ALL_KEYS)."""
        return self.scorer.pair(sites)

    def ratios(self, sites):
        """Per-objective ratio (%) of a placement: four values, order JOINT_METRICS."""
        v = self.values(sites)[:4]
        with np.errstate(divide='ignore', invalid='ignore'):
            return 100.0 * v / self.ref


def stats(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return dict(mean=float(x.mean()) if x.size else float('nan'),
                std=float(x.std(ddof=1)) if x.size > 1 else float('nan'), n=int(x.size))


def tf_forward(model, img_150, device):
    """TwinField forward pass exactly as the paper's evaluator; returns (2, 150, 150)."""
    import torch
    inp = torch.from_numpy(img_150).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(inp)
    if isinstance(output, (tuple, list)):
        output = output[0]
    if output.shape[1] < 2:
        raise RuntimeError('model output has %d channels' % output.shape[1])
    return np.stack([output[0, 0].cpu().numpy(), output[0, 1].cpu().numpy()])


def decode_outdoor_distinct(c1, c2, outdoor):
    """TwinDiff rule: argmax over outdoor pixels per channel; on a collision one transmitter moves to
    the next-best outdoor pixel of its channel, whichever choice gives the larger summed field value
    (ties: Tx1 stays). Non-finite channel values are treated as -inf. Returns (sites, repaired)."""
    o = outdoor.ravel()
    if int(o.sum()) < 2:
        raise ValueError('fewer than two outdoor pixels')
    a1 = np.where(o & np.isfinite(c1.ravel()), c1.ravel(), -np.inf)
    a2 = np.where(o & np.isfinite(c2.ravel()), c2.ravel(), -np.inf)
    p1, p2 = int(np.argmax(a1)), int(np.argmax(a2))
    repaired = False
    if p1 == p2:
        b1 = a1.copy()
        b1[p1] = -np.inf
        b2 = a2.copy()
        b2[p2] = -np.inf
        q1, q2 = int(np.argmax(b1)), int(np.argmax(b2))
        keep1 = float(a1[p1]) + float(a2[q2])     # Tx1 stays, Tx2 moves to q2
        keep2 = float(a1[q1]) + float(a2[p2])     # Tx2 stays, Tx1 moves to q1
        if keep1 >= keep2:
            p2 = q2
        else:
            p1 = q1
        repaired = True
    return [list(divmod(p1, CS)), list(divmod(p2, CS))], repaired


def write_results(out, summary, **arrays):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out + '.npz', **arrays)
    with open(out + '.json', 'w') as f:
        json.dump(summary, f, indent=1)
    print('written %s.npz and %s.json' % (out, out), flush=True)


def print_row(label, summary, keys):
    cells = ['%.2f +- %.2f' % (summary[k]['mean'], summary[k]['std']) for k in keys]
    print('%-28s %s' % (label, '  '.join(cells)), flush=True)


# ---------------------------------------------------------------- Fixed-1Tx: scoring with the stored score maps
FIXED_METRICS = [m for _, m in FIXED]
FIXED_NAME = {m: n for n, m in FIXED}


def outdoor_crop(release, city):
    """Outdoor pixels of the 150x150 crop (city map / 255 <= 0.5), as the paper's Fixed-1Tx scoring."""
    from PIL import Image
    with Image.open(release.building_path(city)) as im:
        b = np.asarray(im.convert('L'), dtype=np.float64) / 255.0
    return ~(b[OFF:OFF + CS, OFF:OFF + CS] > 0.5)


def fixed_scores(release, city, metric):
    """Decoded score map of an objective on the crop (value of every Tx2 site) and the reference value. A
    placement's ratio is 100 * value / reference (Section 7 of the paper: Fixed-1Tx scoring)."""
    values, best = release.landscape_values(city, metric)
    return values[OFF:OFF + CS, OFF:OFF + CS], best
