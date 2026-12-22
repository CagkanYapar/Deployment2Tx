"""
Joint-2Tx scoring of the paper's evaluations: objectives of a pair (SNR-Cov at -88 dBm, i.e. f > 0.2), the
SAIPP-Net call for one site of the 150x150 crop, the city map and the SAIPP-Net checkpoint.

The definitions are those of the paper's Joint-2Tx evaluator, unchanged. The tables score with SAIPP-Net radio
maps clipped to [0, 1] (see evaluation/sumobj_lib.py, Scorer).
"""

import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# System parameters (tau = 0.2)
# =============================================================================
TAU = 0.2
P_TX1_DBM = 23.0
P_TX2_DBM = 23.0
N_PRIME_DBM = -84.0
CONSTR_GC_FHAT = 0.2
CONSTR_THR_DBM = (100.0 * (1.0 - TAU) * CONSTR_GC_FHAT
                  + 100.0 * TAU - 147.0 + P_TX1_DBM)  # -88.0 dBm
SINR_THRESHOLDS_DB = [0.0, 5.0, 10.0]
CENTER_CROP_OFFSET = 53   # (256 - 150) // 2
OPT_TO_EVAL = {
    'constr_cov_gc0.2':      'constr_cov',
    'sinr_cov_N-84.0_G0.0':  'sinr_cov_G0.0',
    'sinr_sum_N-84.0':       'sinr_sum',
    'cap_sinr_N-84.0':       'cap_sinr',
}
ALL_OPT_METRICS = list(OPT_TO_EVAL.keys())
EVAL_KEYS = list(OPT_TO_EVAL.values())  # Only these 4 in cross-metric tables
EVAL_TO_OPT = {v: k for k, v in OPT_TO_EVAL.items()}  # reverse: eval key -> opt metric


def f_to_prx_lin(f, p_tx, tau):
    """Convert normalized field f in [0,1] to received power (linear watts)."""
    range_eff = 100.0 * (1.0 - tau)
    pl_trnc_eff = 100.0 * tau - 147.0
    return np.power(10.0, (range_eff * f + pl_trnc_eff + p_tx) / 10.0)

def compute_2tx_metrics(f1, f2, p_tx1=P_TX1_DBM, p_tx2=P_TX2_DBM,
                        tau=TAU, n_prime_dBm=N_PRIME_DBM,
                        building_mask=None, constr_thr_dBm=CONSTR_THR_DBM,
                        sinr_thresholds_dB=None):
    """Compute all 2-Tx radio metrics from two f_hat maps [H,W] (typically 150x150 center crop).

    Returns dict with keys:
      constr_cov, sinr_sum, sinr_cov_G0.0, sinr_cov_G5.0, sinr_cov_G10.0,
      cap_constr, cap_sinr
    """
    if sinr_thresholds_dB is None:
        sinr_thresholds_dB = SINR_THRESHOLDS_DB

    N_lin = 10.0 ** (n_prime_dBm / 10.0)
    gc_lin = 10.0 ** (constr_thr_dBm / 10.0)
    P1 = f_to_prx_lin(f1, p_tx1, tau)
    P2 = f_to_prx_lin(f2, p_tx2, tau)

    free_mask = ~building_mask
    if free_mask.sum() == 0:
        return {}

    metrics = {}

    # Constructive coverage: either Tx covers the pixel
    cov_constr = ((P1 > gc_lin) | (P2 > gc_lin)) & free_mask
    metrics['constr_cov'] = float(cov_constr.sum())

    # SINR: each Tx treats the other as interference
    sinr1 = P1 / (P2 + N_lin)
    sinr2 = P2 / (P1 + N_lin)
    sinr_max = np.maximum(sinr1, sinr2)
    metrics['sinr_sum'] = float(sinr_max[free_mask].sum())

    for g_dB in sinr_thresholds_dB:
        g_lin = 10.0 ** (g_dB / 10.0)
        sinr_cov = (sinr_max >= g_lin) & free_mask
        metrics[f'sinr_cov_G{g_dB}'] = float(sinr_cov.sum())

    # Capacity
    P_comb = P1 + P2
    metrics['cap_constr'] = float(
        np.log2(1.0 + P_comb / N_lin)[free_mask].sum())
    metrics['cap_sinr'] = float(
        np.log2(1.0 + sinr_max)[free_mask].sum())

    return metrics

def symmetric_coord_error(pred, gt):
    """Min-over-permutations L2 error for 2-Tx coordinates.

    Args:
        pred, gt: [2, 2] arrays -- each row is (y, x) for one Tx.
    Returns:
        (min_total_error, best_permutation_index)
    """
    d_11 = np.sqrt(((pred[0] - gt[0]) ** 2).sum())
    d_22 = np.sqrt(((pred[1] - gt[1]) ** 2).sum())
    perm1 = d_11 + d_22

    d_12 = np.sqrt(((pred[0] - gt[1]) ** 2).sum())
    d_21 = np.sqrt(((pred[1] - gt[0]) ** 2).sum())
    perm2 = d_12 + d_21

    if perm1 <= perm2:
        return perm1, 0
    else:
        return perm2, 1

def run_radionet_for_location(radionet_model, building_img_256, coords_150,
                              device):
    """Run RadioNet at a single Tx location.

    Args:
        radionet_model: Loaded RadioNet model.
        building_img_256: [256, 256] float32 building image in [0,1].
        coords_150: (y, x) in 150x150 crop space.
        device: torch device.

    Returns:
        f_hat: [256, 256] numpy array (normalized PL field).
    """
    tx_img = np.zeros((256, 256), dtype=np.float32)
    y = int(round(coords_150[0])) + CENTER_CROP_OFFSET
    x = int(round(coords_150[1])) + CENTER_CROP_OFFSET
    y = np.clip(y, 0, 255)
    x = np.clip(x, 0, 255)
    tx_img[y, x] = 1.0

    bt = torch.from_numpy(building_img_256).unsqueeze(0).unsqueeze(0)
    tt = torch.from_numpy(tx_img).unsqueeze(0).unsqueeze(0)
    inp = torch.cat([bt, tt], dim=1).to(device)

    with torch.no_grad():
        f_hat = radionet_model(inp)[0, 0].cpu().numpy()
    return f_hat

def load_building_image(buildings_dir, building_id):
    """Load building image as float32 arrays.

    Returns:
        img_256: [256, 256] full image in [0, 1]
        img_150: [150, 150] center crop in [0, 1]
    """
    path = os.path.join(buildings_dir, f'{building_id}.png')
    img_256 = np.array(
        Image.open(path).convert('L')).astype(np.float32) / 255.0
    img_150 = img_256[CENTER_CROP_OFFSET:CENTER_CROP_OFFSET + 150,
                      CENTER_CROP_OFFSET:CENTER_CROP_OFFSET + 150]
    return img_256, img_150

def load_radionet(radionet_path, device):
    """Load pretrained RadioNet model (instantiate architecture + load state dict).

    Always creates the RadioNet architecture first and loads the state_dict,
    which is robust against both full-model and state_dict .pt saves, and
    works regardless of PyTorch's weights_only default.
    """
    print(f"Loading RadioNet from {radionet_path}")

    from models.saipp_net import RadioNet

    radionet = RadioNet(inputs=2).to(device)

    # weights_only=False to handle pickled full-model saves too
    try:
        ckpt = torch.load(radionet_path, map_location=device, weights_only=False)
    except TypeError:
        # weights_only kwarg not supported in older PyTorch
        ckpt = torch.load(radionet_path, map_location=device)

    # If a full model was loaded instead of a state_dict, extract state_dict
    if hasattr(ckpt, 'state_dict') and callable(ckpt.state_dict):
        ckpt = ckpt.state_dict()

    radionet.load_state_dict(ckpt)
    radionet.eval()
    print(f"  RadioNet loaded ({sum(p.numel() for p in radionet.parameters()):,} params)")
    return radionet

def load_model_i(model_dir, device, checkpoint_name='best_metric_model.pth'):
    """Load Model I (2-ch UNet) from checkpoint.

    Handles both full-model saves and state_dict saves.
    For state_dict saves, tries multiple parameter names for n_outputs
    since the exact create_model_deep() API for 2-channel output is
    cluster-only and unverified in this workspace.
    """
    ckpt_path = os.path.join(model_dir, checkpoint_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"Loading Model I from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Case 1: checkpoint IS the full model
    if not isinstance(checkpoint, dict):
        print("  Checkpoint is full model object")
        checkpoint = checkpoint.to(device)
        checkpoint.eval()
        return checkpoint

    # Case 2: dict -- extract state_dict
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print(f"  Loaded state_dict from 'model_state_dict' key "
              f"(epoch={checkpoint.get('epoch', '?')})")
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print(f"  Loaded state_dict from 'state_dict' key")
    else:
        # Assume the dict IS the state_dict
        state_dict = checkpoint
        print(f"  Treating checkpoint dict as state_dict")

    # Detect output channels from final layer weight directly
    if 'final.weight' in state_dict:
        n_out_detected = state_dict['final.weight'].shape[0]
        print(f"  Detected {n_out_detected} output channels "
              f"from final.weight {list(state_dict['final.weight'].shape)}")
    else:
        n_out_detected = 2
        print(f"  No 'final.weight' in state_dict, assuming {n_out_detected} outputs")

    if n_out_detected != 2:
        print(f"  WARNING: Expected 2 output channels, detected {n_out_detected}")

    # Try creating model with different kwarg names
    from models.discriminative import create_model_deep

    param_attempts = [
        {'n_outputs': n_out_detected},
        {'out_channels': n_out_detected},
        {'num_outputs': n_out_detected},
        {'n_out': n_out_detected},
        {},  # default (might work if model architecture matches)
    ]

    model = None
    for kwargs in param_attempts:
        try:
            m = create_model_deep(
                arch='deepxl_150',
                coord_method='hard_argmax',
                temperature=0.01,
                use_masking=False,
                img_size=150,
                **kwargs
            )
            m.load_state_dict(state_dict, strict=True)
            model = m
            kw_str = str(kwargs) if kwargs else '{} (default)'
            print(f"  Model created with {kw_str}")
            break
        except TypeError:
            continue
        except RuntimeError as e:
            if 'Missing key' in str(e) or 'Unexpected key' in str(e) or 'size mismatch' in str(e):
                continue
            raise

    if model is None:
        # Fallback: create with default params, then replace final layer
        # to match checkpoint output channels.  strict=False does NOT
        # handle size mismatches, so we must fix the layer first.
        import torch.nn as nn
        print(f"  Replacing final layer to match {n_out_detected} output channels")
        try:
            m = create_model_deep(
                arch='deepxl_150',
                coord_method='hard_argmax',
                temperature=0.01,
                use_masking=False,
                img_size=150,
            )
            if hasattr(m, 'final') and isinstance(m.final, nn.Conv2d):
                cur_out = m.final.weight.shape[0]
                if cur_out != n_out_detected:
                    in_ch = m.final.in_channels
                    ks = m.final.kernel_size
                    pad = m.final.padding
                    has_bias = m.final.bias is not None
                    m.final = nn.Conv2d(in_ch, n_out_detected,
                                        kernel_size=ks, padding=pad,
                                        bias=has_bias)
                    print(f"    final: Conv2d({in_ch}, {cur_out}) -> "
                          f"Conv2d({in_ch}, {n_out_detected})")
            m.load_state_dict(state_dict, strict=True)
            model = m
            print(f"  Model loaded successfully after final-layer replacement")
        except Exception as e:
            raise RuntimeError(
                f"Could not load Model I from {ckpt_path}.\n"
                f"Last error: {e}\n"
                f"State dict keys ({len(state_dict)}): "
                f"{list(state_dict.keys())[:10]}..."
            )

    model = model.to(device)
    model.eval()
    return model
