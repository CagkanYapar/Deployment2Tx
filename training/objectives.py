"""
Objectives of two transmitters and the SAIPP-Net call for one transmitter site.

compute_2tx_metrics() evaluates every objective of the paper from the two radio maps f1, f2 (SAIPP-Net outputs
in [0, 1], 150x150 centre) over the free pixels; it is the function of the paper's Fixed-1Tx and TwinField runs.
The Joint-2Tx SNR-Cov objective uses constr_thr_dBm = -88 (f > 0.2), the Fixed-1Tx one -84.

f_to_prx_lin() converts a radio-map value f to received power: with tau = 0.2, P = 80 f - 127 + p_tx in dBm,
i.e. 80 f - 104 dBm at the transmit power of 23 dBm.
"""

import os

import numpy as np
import torch
from PIL import Image


def get_hardware_info():
    """Capture hardware information for timing context."""
    info = {'device_type': 'cpu', 'gpu_name': None, 'gpu_memory_gb': None,
            'cuda_version': None}
    try:
        if torch.cuda.is_available():
            info['device_type'] = 'cuda'
            info['gpu_name'] = torch.cuda.get_device_name(0)
            info['gpu_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            info['cuda_version'] = torch.version.cuda
    except:
        pass
    return info


def f_to_prx_lin(f, p_tx, tau):
    """Convert SAIPP-Net output f_hat [0,1] to linear received power (mW)."""
    range_eff = 100.0 * (1.0 - tau)
    pl_trnc_eff = 100.0 * tau - 147.0
    return np.power(10.0, (range_eff * f + pl_trnc_eff + p_tx) / 10.0)


def compute_2tx_metrics(f1, f2, p_tx1, p_tx2, tau, n_prime_dBm,
                        building_mask, constr_thr_dBm=-84.0,
                        sinr_thresholds_dB=[0.0, 5.0, 10.0]):
    """
    Compute all joint 2-Tx metrics from two path loss maps.
    MUST match fixed_tx1_analyzer_v3.py exactly.

    Metrics use SUM over free pixels (not mean), and linear SINR (not dB).
    %GT comparison cancels the sum/count, but the metric VALUES must match
    the dataset generation to ensure the GT optimum is correct.

    Args:
        f1, f2:           SAIPP-Net outputs [H, W] in [0, 1]
        p_tx1, p_tx2:     Transmit powers [dBm]
        tau:              SAIPP-Net threshold
        n_prime_dBm:      Noise floor [dBm]
        building_mask:    Boolean mask [H, W] (True = building pixel)
        constr_thr_dBm:   Constructive coverage threshold [dBm]
        sinr_thresholds_dB: SINR coverage thresholds [dB]

    Returns:
        dict with all metrics (matching dataset generation conventions)
    """
    N_lin = 10.0 ** (n_prime_dBm / 10.0)
    gc_lin = 10.0 ** (constr_thr_dBm / 10.0)

    P1 = f_to_prx_lin(f1, p_tx1, tau)
    P2 = f_to_prx_lin(f2, p_tx2, tau)

    free_mask = ~building_mask
    n_free = free_mask.sum()
    if n_free == 0:
        return {}

    metrics = {}

    # Constructive coverage: count of pixels where P1 > gamma OR P2 > gamma
    # Dataset: (P > threshold).sum(axis=1) → count
    cov_constr = ((P1 > gc_lin) | (P2 > gc_lin)) & free_mask
    metrics['constr_cov'] = float(cov_constr.sum())

    # SINR (linear, not dB — matching dataset)
    sinr1 = P1 / (P2 + N_lin)
    sinr2 = P2 / (P1 + N_lin)
    sinr_max = np.maximum(sinr1, sinr2)

    # SINR sum: sum of linear max-SINR over free pixels
    # Dataset: sinr_eff.sum(axis=1) — linear, not dB
    metrics['sinr_sum'] = float(sinr_max[free_mask].sum())

    # SINR coverage at each threshold: count of pixels above threshold
    for g_dB in sinr_thresholds_dB:
        g_lin = 10.0 ** (g_dB / 10.0)
        sinr_cov = (sinr_max >= g_lin) & free_mask
        metrics[f'sinr_cov_G{g_dB}'] = float(sinr_cov.sum())

    # Capacity (constructive / CoMP): sum of log2(1 + (P1+P2)/N)
    # Dataset: np.log2(1.0 + P_comb / N_lin).sum(axis=1)
    P_comb = P1 + P2
    cap_constr = np.log2(1.0 + P_comb / N_lin)
    metrics['cap_constr'] = float(cap_constr[free_mask].sum())

    # Capacity (SINR-based): sum of log2(1 + max(SINR1, SINR2))
    # Dataset: np.log2(1.0 + sinr_eff).sum(axis=1)
    cap_sinr = np.log2(1.0 + sinr_max)
    metrics['cap_sinr'] = float(cap_sinr[free_mask].sum())

    return metrics


def run_radionet_for_location(radionet_model, building_id, pred_coords,
                              buildings_dir, device, use_center=True):
    """
    Run RadioNet (SAIPP-Net) for a predicted Tx location.

    Args:
        radionet_model: RadioNet model
        building_id:    Building ID string
        pred_coords:    [y, x] in 150x150 crop space (if use_center)
        buildings_dir:  Building map directory
        device:         torch device
        use_center:     Whether coords are in crop space

    Returns:
        f_hat: SAIPP-Net output [256, 256] numpy array in [0, 1]
        None if failed
    """
    building_path = os.path.join(buildings_dir, f'{building_id}.png')
    if not os.path.exists(building_path):
        return None

    building_img = np.array(Image.open(building_path).convert('L')).astype(np.float32) / 255.0

    # Create Tx location image (256x256)
    tx_img = np.zeros((256, 256), dtype=np.float32)
    y, x = int(round(pred_coords[0])), int(round(pred_coords[1]))
    if use_center:
        y += 53
        x += 53
    y = np.clip(y, 0, 255)
    x = np.clip(x, 0, 255)
    tx_img[y, x] = 1.0

    # Stack and run RadioNet
    building_tensor = torch.from_numpy(building_img).unsqueeze(0).unsqueeze(0)
    tx_tensor = torch.from_numpy(tx_img).unsqueeze(0).unsqueeze(0)
    inputs = torch.cat([building_tensor, tx_tensor], dim=1).to(device)

    with torch.no_grad():
        f_hat = radionet_model(inputs)[0, 0].cpu().numpy()

    return f_hat
