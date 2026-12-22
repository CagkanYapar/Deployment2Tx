"""
SumField / ObjField + HDBSCAN: model construction, 8-bit encoding of the prediction, extraction and scoring,
as in the paper's selection, test evaluation and timing.

  - model construction and output encoding: create_model_deep('deepxl_150', coord_method='hard_argmax',
    temperature=0.01, use_masking=False, img_size=150); output channel 0, clamp to [0, 1], times 255, cast to
    uint8 (truncation); the extraction reads these 8-bit images as float32 values in [0, 255];
  - extraction: evaluation.hdbscan_extract.extract_tx_hdbscan with the model's (threshold, min cluster size);
  - scoring: SAIPP-Net radio maps clipped to [0, 1] and compute_2tx_metrics of evaluation.joint_eval_utils.

The functions are those of the paper's runs (they receive the scoring and extraction modules as arguments).
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore', message='The default value of `copy`')     # scikit-learn HDBSCAN notice

OFF, CS = 53, 150
MODELS = [                                   # (method, training objective, field target): array task 0-6
    ('SumField', 'constr_cov_gc0.2', 'combined_PL'),
    ('SumField', 'sinr_cov_N-84.0_G0.0', 'combined_PL'),
    ('SumField', 'sinr_sum_N-84.0', 'combined_PL'),
    ('SumField', 'cap_sinr_N-84.0', 'combined_PL'),
    ('ObjField', 'sinr_cov_N-84.0_G0.0', 'sinr'),
    ('ObjField', 'sinr_sum_N-84.0', 'sinr'),
    ('ObjField', 'cap_sinr_N-84.0', 'capacity'),
]
REF_KEYS = ['constr_cov_gc0.2', 'sinr_cov_N-84.0_G0.0', 'sinr_sum_N-84.0', 'cap_sinr_N-84.0']
EVAL_KEYS = ['constr_cov', 'sinr_cov_G0.0', 'sinr_sum', 'cap_sinr']
ALL_KEYS = EVAL_KEYS + ['sinr_cov_G5.0', 'sinr_cov_G10.0', 'cap_constr']      # order of the paper's evaluation
OPT_TO_EVAL = dict(zip(REF_KEYS, EVAL_KEYS))
HDB_PARAMS = {'threshold_pct': 90.0, 'min_cluster_size': 5, 'min_samples': None}
TIMING_MAPS = ('34584', '5808', '9569')      # the paper's three timing maps
FIG_MAP = '26788'                            # the paper's example map

# the paper's settings (threshold percentile, min cluster size) per model, chosen on the validation maps by the rule
# of Section 6.3 (evaluation/select_hdbscan.py); min_samples is None (HDBSCAN's default)
PAPER_SETTINGS = {
    ('SumField', 'constr_cov_gc0.2'): (90, 5), ('SumField', 'sinr_cov_N-84.0_G0.0'): (90, 5),
    ('SumField', 'sinr_sum_N-84.0'): (80, 5), ('SumField', 'cap_sinr_N-84.0'): (80, 5),
    ('ObjField', 'sinr_cov_N-84.0_G0.0'): (85, 5), ('ObjField', 'sinr_sum_N-84.0'): (75, 5),
    ('ObjField', 'cap_sinr_N-84.0'): (70, 5),
}


class Stop(Exception):
    pass


def require(ok, msg):
    if not ok:
        raise Stop(msg)


def hdb_params(threshold_pct, min_cluster_size):
    return {'threshold_pct': float(threshold_pct), 'min_cluster_size': int(min_cluster_size), 'min_samples': None}


def modules():
    """The scoring and extraction modules (ev, hd) that the functions below receive."""
    from evaluation import joint_eval_utils as ev, hdbscan_extract as hd
    return ev, hd


def build_model(create_model_deep, state, device):
    """Model construction of generate_predicted_fields.py (strict loading)."""
    model = create_model_deep(arch='deepxl_150', coord_method='hard_argmax', temperature=0.01,
                              use_masking=False, img_size=CS)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()

def predict_u8(model, inputs, torch, F, keep_float=False):
    """Forward pass and 8-bit encoding exactly as generate_predicted_fields.py. inputs: (B, 1, 150, 150) on the
    device. Returns uint8 (B, 150, 150) [and the float32 output before clamping]."""
    with torch.inference_mode():
        field_output, _ = model(inputs)
        if field_output.size(2) != CS:
            field_output = F.interpolate(field_output, size=(CS, CS), mode='bilinear', align_corners=False)
        u8 = (field_output[:, 0].cpu().clamp(0, 1) * 255).to(torch.uint8).numpy()
        if keep_float:
            return u8, field_output[:, 0].float().cpu().numpy()
    return u8

def decode(hd, field_u8, outdoor, params):
    """HDBSCAN extraction of the evaluated pipeline: the 8-bit field as float32 in [0, 255] (as
    load_predicted_field returns it), the outdoor mask img_150 <= 0.5. Returns ([[y1, x1], [y2, x2]] int, n_clusters)."""
    coords, n_clusters, _ = hd.extract_tx_hdbscan(field_u8.astype(np.float32), outdoor,
                                                   threshold_pct=params['threshold_pct'],
                                                   min_cluster_size=params['min_cluster_size'],
                                                   min_samples=params['min_samples'])
    sites = [[int(round(float(v))) for v in coords[0]], [int(round(float(v))) for v in coords[1]]]
    return sites, int(n_clusters)

def cluster_image(hd, field_u8, outdoor, params):
    """Per-pixel HDBSCAN labels for a figure (-2: not above the threshold, -1: noise, >= 0: cluster), computed
    with the same threshold and clusterer as extract_tx_hdbscan."""
    field = field_u8.astype(np.float32)
    lab = np.full(field.shape, -2, np.int16)
    vals = field[outdoor]
    if vals.size < 2:
        return lab
    thr = np.percentile(vals, params['threshold_pct'])
    ys, xs = np.where((field >= thr) & outdoor)
    if len(ys) < 2:
        return lab
    kw = dict(min_cluster_size=params['min_cluster_size'])
    if params['min_samples'] is not None:
        kw['min_samples'] = params['min_samples']
    lab[ys, xs] = hd.HDBSCAN(**kw).fit_predict(np.column_stack([ys, xs]))
    return lab

class Scorer:
    """SAIPP-Net fields (the evaluator's call, batch size 1), clipped to [0, 1] and cropped, cached per map;
    metrics with the evaluator's compute_2tx_metrics, in the order ALL_KEYS."""

    def __init__(self, ev, radionet, device):
        self.ev, self.radionet, self.device = ev, radionet, device
        self.calls = 0
        self.cache, self.img_256, self.bm = {}, None, None

    def new_map(self, img_256, img_150):
        self.cache = {}
        self.img_256 = img_256
        self.bm = img_150 > 0.5

    def field(self, s):
        key = (int(s[0]), int(s[1]))
        if key not in self.cache:
            require(0 <= key[0] < CS and 0 <= key[1] < CS, 'site %s outside the crop' % (key,))
            f = self.ev.run_radionet_for_location(self.radionet, self.img_256,
                                                  np.array(key, dtype=np.float32), self.device)
            self.cache[key] = np.clip(f[OFF:OFF + CS, OFF:OFF + CS], 0.0, 1.0)
            self.calls += 1
        return self.cache[key]

    def pair(self, s):
        m = self.ev.compute_2tx_metrics(self.field(s[0]), self.field(s[1]), building_mask=self.bm)
        return np.array([float(m[k]) if (m and m.get(k) is not None) else np.nan for k in ALL_KEYS])
