"""
TwinField training: DeepXL U-Net with two output channels, the radio maps of the two transmitters of the
reference pair, loss minimized over both channel assignments (Section 6.2 of the paper).

Loss (the two variants of the paper):
  L2 loss:      --loss_l2_weight 1e7
  Stage-2 loss: --loss_l2_weight 0 --loss_ms_ssim_weight 8.4e6 --loss_tv_weight 1e3 --loss_focal_weight 1e7

Validation every 5 epochs on the 6,000 validation maps: the two decoded sites are scored with SAIPP-Net radio
maps clipped to [0, 1] under the training objective; best_metric_model.pth keeps the checkpoint with the highest
mean of the per-map ratios (the paper's checkpoint). SNR-Cov is counted at -88 dBm (f > 0.2), as in the data.
The run can be resumed (full_state.pth every 10 epochs, training/hooks.py); history_live.json keeps every
validation.

Usage (the settings of the paper; 800 epochs for L2 on SINR-Cap):
  python -m training.train_twinfield --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \
      --metric_name SINR-Sum --loss_l2_weight 1e7 --save_dir runs/twinfield_L2_SINR-Sum
"""

import warnings
warnings.filterwarnings("ignore")
import os
import sys
import gc
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import json
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.discriminative import create_model_deep
from data.release import Release, joint_metric
from data.dataset_joint import JointTxDataset, get_joint_tx_splits
from training.objectives import (  # noqa: F401
    compute_2tx_metrics, run_radionet_for_location, f_to_prx_lin,
    get_hardware_info
)

from models.saipp_net import RadioNet
from training.losses import compute_multi_loss
from training import hooks as r4hooks  # [paper runs] resume state, selection, final weights
_R4_GT_CACHE = {}  # [paper runs] reference-pair metrics of each validation map, computed once
# [thr88] SNR-Cov threshold of the radio validation: that of the joint 2-Tx data and of the paper's evaluator
# (evaluate_joint_tx_test_set.py, CONSTR_GC_FHAT = 0.2 and CONSTR_THR_DBM): f_hat > 0.2, i.e.
# 100*(1-tau)*0.2 + 100*tau - 147 + P_tx = -88 dBm for tau 0.2 and P_tx 23 dBm. compute_2tx_metrics of
# train_fixed_tx1_discriminative.py defaults to -84 dBm (the Fixed-1Tx threshold); the paper's runs used that default.
_THR88_GC_FHAT = 0.2


def _thr88_dBm(tau, p_tx):
    return 100.0 * (1.0 - tau) * _THR88_GC_FHAT + 100.0 * tau - 147.0 + p_tx


def _log_mem(tag):
    if torch.cuda.is_available():
        print(f"    [mem] {tag}: "
              f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
              f"{torch.cuda.memory_reserved() / 1e9:.2f} GB reserved", flush=True)

# ============================================================================
# MODEL MODIFICATION: 2-channel output
# ============================================================================

def patch_model_2output(model):
    """Change final conv from Conv2d(64, 1, 1) to Conv2d(64, 2, 1).
    Overrides forward to handle 2-channel argmax."""
    old_final = model.final
    in_ch = old_final.in_channels
    model.final = nn.Conv2d(in_ch, 2, 1)

    with torch.no_grad():
        fan_in = model.final.weight.shape[1]
        std = 10.0 / np.sqrt(fan_in)
        model.final.weight.normal_(0, std)
        model.final.bias.uniform_(-5.0, 5.0)

    def new_forward(self, x):
        """Forward pass producing 2-channel logits + per-channel argmax coords."""
        input_h, input_w = x.size(2), x.size(3)
        from models.discriminative import center_crop_to_match

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        e5 = self.enc5(self.pool4(e4))
        e6 = self.enc6(self.pool5(e5))
        b = self.bottleneck(self.pool6(e6))

        d6 = self.up6(b)
        e6 = center_crop_to_match(e6, d6.shape[2:])
        d6 = self.dec6(torch.cat([d6, e6], dim=1))

        d5 = self.up5(d6)
        e5 = center_crop_to_match(e5, d5.shape[2:])
        d5 = self.dec5(torch.cat([d5, e5], dim=1))

        d4 = self.up4(d5)
        e4 = center_crop_to_match(e4, d4.shape[2:])
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        e3 = center_crop_to_match(e3, d3.shape[2:])
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        e2 = center_crop_to_match(e2, d2.shape[2:])
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        e1 = center_crop_to_match(e1, d1.shape[2:])
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        logits = self.final(d1)
        if logits.size(2) != input_h or logits.size(3) != input_w:
            logits = F.interpolate(logits, size=(input_h, input_w),
                                    mode='bilinear', align_corners=False)

        with torch.no_grad():
            building_mask = (x[:, :1] > 0.1) if self.use_masking else None
            coords = extract_two_coords(logits.detach(), building_mask)

        return logits, coords

    import types
    model.forward = types.MethodType(new_forward, model)

    print(f"[patch] final: {in_ch}->1 changed to {in_ch}->2 output channels", flush=True)
    print(f"[patch] forward overridden for 2-channel output", flush=True)
    print(f"[patch] coords computation now detached (no_grad)", flush=True)
    return model

# ============================================================================
# SYMMETRIC LOSS
# ============================================================================

def symmetric_heatmap_loss(pred, target, loss_weights):
    B = pred.size(0)
    losses_a = []
    losses_b = []

    for i in range(B):
        loss_a1, _ = compute_multi_loss(pred[i:i + 1, 0:1], target[i:i + 1, 0:1], loss_weights)
        loss_a2, _ = compute_multi_loss(pred[i:i + 1, 1:2], target[i:i + 1, 1:2], loss_weights)
        losses_a.append(loss_a1 + loss_a2)

        loss_b1, _ = compute_multi_loss(pred[i:i + 1, 0:1], target[i:i + 1, 1:2], loss_weights)
        loss_b2, _ = compute_multi_loss(pred[i:i + 1, 1:2], target[i:i + 1, 0:1], loss_weights)
        losses_b.append(loss_b1 + loss_b2)

    losses_a = torch.stack(losses_a)
    losses_b = torch.stack(losses_b)
    loss_min, assignment = torch.min(torch.stack([losses_a, losses_b], dim=1), dim=1)

    return loss_min.mean(), assignment

# ============================================================================
# COORDINATE EXTRACTION
# ============================================================================

def extract_two_coords(logits, building_mask=None):
    B, _, H, W = logits.shape
    coords = torch.zeros(B, 2, 2, device=logits.device)

    for ch in range(2):
        ch_logits = logits[:, ch:ch + 1, :, :]

        if building_mask is not None:
            ch_logits = ch_logits.clone()
            ch_logits[building_mask] = ch_logits.min()

        flat = ch_logits.view(B, -1)
        max_idx = flat.argmax(dim=1)
        coords[:, ch, 0] = (max_idx // W).float()
        coords[:, ch, 1] = (max_idx % W).float()

    return coords

def symmetric_coord_error(pred_coords, gt_coords):
    d_a0 = torch.sqrt(((pred_coords[:, 0] - gt_coords[:, 0]) ** 2).sum(dim=1))
    d_a1 = torch.sqrt(((pred_coords[:, 1] - gt_coords[:, 1]) ** 2).sum(dim=1))
    err_a = d_a0 + d_a1

    d_b0 = torch.sqrt(((pred_coords[:, 0] - gt_coords[:, 1]) ** 2).sum(dim=1))
    d_b1 = torch.sqrt(((pred_coords[:, 1] - gt_coords[:, 0]) ** 2).sum(dim=1))
    err_b = d_b0 + d_b1

    err_min, assignments = torch.min(torch.stack([err_a, err_b], dim=1), dim=1)
    return err_min, assignments

# ============================================================================
# TRAINING
# ============================================================================

def train_one_epoch(model, train_loader, optimizer, device, loss_weights,
                     mem_log_interval=0):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch_idx, (inputs, gt_coords, target, building_ids) in enumerate(train_loader):
        inputs = inputs.to(device)
        target = target.to(device)

        logits, _ = model(inputs)

        loss, _ = symmetric_heatmap_loss(logits, target, loss_weights)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if mem_log_interval and (batch_idx + 1) % mem_log_interval == 0:
            _log_mem(f"train batch {batch_idx + 1}/{len(train_loader)}")

    return total_loss / max(n_batches, 1)

def validate_one_epoch(model, val_loader, device, loss_weights,
                        mem_log_interval=0):
    model.eval()
    total_loss = 0
    coord_errors = []
    n_batches = 0

    with torch.no_grad():
        for batch_idx, (inputs, gt_coords, target, building_ids) in enumerate(val_loader):
            inputs = inputs.to(device)
            target = target.to(device)
            gt_coords = gt_coords.to(device)

            logits, _ = model(inputs)

            loss, _ = symmetric_heatmap_loss(logits, target, loss_weights)
            total_loss += loss.item()
            n_batches += 1

            building_mask = (inputs[:, :1] > 0.1) if model.use_masking else None
            pred_coords = extract_two_coords(logits, building_mask)
            errs, _ = symmetric_coord_error(pred_coords, gt_coords)
            coord_errors.extend(errs.cpu().numpy().tolist())

            if mem_log_interval and (batch_idx + 1) % mem_log_interval == 0:
                _log_mem(f"val_one_epoch batch {batch_idx + 1}/{len(val_loader)}")

    return {
        'val_loss': total_loss / max(n_batches, 1),
        'coord_l2_mean': float(np.mean(coord_errors)) if coord_errors else 0,
        'coord_l2_median': float(np.median(coord_errors)) if coord_errors else 0,
    }

def validate_with_radio(model, val_loader, device, radionet_model,
                         buildings_dir, metric_name,
                         p_tx1=23.0, p_tx2=23.0, tau=0.2, n_prime_dBm=-84.0,
                         use_center=True, max_buildings=1000,
                         cleanup_every=50, log_memory=True):
    model.eval()
    all_pred_metrics = defaultdict(list)
    all_gt_metrics = defaultdict(list)
    all_map_ratios = defaultdict(list)  # [paper runs] per-map ratios (the paper's estimator)
    n_evaluated = 0

    if log_memory:
        _log_mem("before validate_with_radio")

    with torch.inference_mode():
        for inputs, gt_coords, target, building_ids in val_loader:
            if n_evaluated >= max_buildings:
                break

            inputs = inputs.to(device)
            logits, _ = model(inputs)

            building_mask_model = (inputs[:, :1] > 0.1) if model.use_masking else None
            pred_coords = extract_two_coords(logits, building_mask_model)
            pred_coords_cpu = pred_coords.cpu().numpy()

            del inputs, logits, building_mask_model, pred_coords

            for i in range(pred_coords_cpu.shape[0]):
                if n_evaluated >= max_buildings:
                    break

                building_id = building_ids[i]
                pc = pred_coords_cpu[i]

                f1_pred = run_radionet_for_location(
                    radionet_model, building_id,
                    np.array([pc[0, 0], pc[0, 1]], dtype=np.float32),
                    buildings_dir, device, use_center)
                f2_pred = run_radionet_for_location(
                    radionet_model, building_id,
                    np.array([pc[1, 0], pc[1, 1]], dtype=np.float32),
                    buildings_dir, device, use_center)

                if f1_pred is None or f2_pred is None:
                    del f1_pred, f2_pred
                    continue

                # [paper runs] SAIPP-Net fields clipped to [0, 1], as in the scorer of the paper's tables
                f1_pred = np.clip(f1_pred[53:203, 53:203], 0.0, 1.0)
                f2_pred = np.clip(f2_pred[53:203, 53:203], 0.0, 1.0)

                building_path = os.path.join(buildings_dir, f"{building_id}.png")
                bmap = np.array(Image.open(building_path).convert('L')).astype(np.float32) / 255.0
                building_mask = bmap[53:203, 53:203] > 0.5

                m_pred = compute_2tx_metrics(
                    f1_pred, f2_pred, p_tx1, p_tx2, tau, n_prime_dBm, building_mask,
                    constr_thr_dBm=_thr88_dBm(tau, p_tx1))  # [thr88]
                for k, v in m_pred.items():
                    all_pred_metrics[k].append(v)

                # [paper runs] the reference pair's values do not depend on the model: computed once per
                # map (fields clipped as for the prediction) and reused at the later validations
                gc_coords = gt_coords[i].numpy()
                gt_key = (str(building_id), tuple(float(v) for v in gc_coords.reshape(-1)))
                if gt_key not in _R4_GT_CACHE:
                    f1_gt = run_radionet_for_location(
                        radionet_model, building_id,
                        np.array([gc_coords[0, 0], gc_coords[0, 1]], dtype=np.float32),
                        buildings_dir, device, use_center)
                    f2_gt = run_radionet_for_location(
                        radionet_model, building_id,
                        np.array([gc_coords[1, 0], gc_coords[1, 1]], dtype=np.float32),
                        buildings_dir, device, use_center)
                    _R4_GT_CACHE[gt_key] = None
                    if f1_gt is not None and f2_gt is not None:
                        _R4_GT_CACHE[gt_key] = compute_2tx_metrics(
                            np.clip(f1_gt[53:203, 53:203], 0.0, 1.0), np.clip(f2_gt[53:203, 53:203], 0.0, 1.0),
                            p_tx1, p_tx2, tau, n_prime_dBm, building_mask,
                            constr_thr_dBm=_thr88_dBm(tau, p_tx1))  # [thr88]
                    del f1_gt, f2_gt
                m_gt = _R4_GT_CACHE[gt_key]

                if m_gt is not None:
                    for k, v in m_gt.items():
                        all_gt_metrics[k].append(v)
                    for k, v in m_pred.items():                       # [paper runs] per-map ratios
                        if m_gt.get(k, 0) > 0:
                            all_map_ratios[k].append(100.0 * v / m_gt[k])

                del f1_pred, f2_pred, bmap, building_mask

                n_evaluated += 1

                if n_evaluated % cleanup_every == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if log_memory:
                        _log_mem(f"after {n_evaluated} buildings")

    gc.collect()
    torch.cuda.empty_cache()
    if log_memory:
        _log_mem("after validate_with_radio")

    results = {'n_evaluated': n_evaluated}
    for k in all_pred_metrics:
        results[f'pred_{k}_mean'] = float(np.mean(all_pred_metrics[k]))
        if k in all_gt_metrics:
            gt_mean = float(np.mean(all_gt_metrics[k]))
            results[f'gt_{k}_mean'] = gt_mean
            if gt_mean != 0:
                results[f'pct_{k}'] = float(np.mean(all_pred_metrics[k])) / gt_mean * 100.0
    # [paper runs] the paper's estimator: mean of the per-map ratios (maps with a positive reference value)
    for k, ratios in all_map_ratios.items():
        results[f'pct_map_{k}'] = float(np.mean(ratios))
        results[f'n_map_{k}'] = len(ratios)
    results['constr_thr_dBm'] = _thr88_dBm(tau, p_tx1)  # [thr88] threshold of this radio validation
    print(f"    [thr88] SNR-Cov counted at {results['constr_thr_dBm']:.1f} dBm", flush=True)

    return results

# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def train_model(model, train_loader, val_loader, optimizer, scheduler,
                 num_epochs, device, save_dir, loss_weights,
                 val_interval_full=5, primary_pct_key=None,
                 mem_log_interval=0, **val_kwargs):
    os.makedirs(save_dir, exist_ok=True)

    best_coord = float('inf')
    best_val_loss = float('inf')
    best_primary_pct = 0.0
    history = []

    has_radio = val_kwargs.get('radionet_model') is not None

    # [paper runs] continue from the last resume state, if any
    first_epoch, saved_best, saved_history = r4hooks.start(save_dir, model, optimizer, scheduler, device)
    if saved_best is not None:
        best_coord = saved_best['best_coord']
        best_val_loss = saved_best['best_val_loss']
        best_primary_pct = saved_best['best_primary_pct']
        history = saved_history

    for epoch in range(first_epoch, num_epochs + 1):
        t0 = time.time()

        if epoch <= 2:
            _log_mem(f"start of epoch {epoch}")

        train_loss = train_one_epoch(model, train_loader, optimizer, device,
                                      loss_weights, mem_log_interval=mem_log_interval)

        if epoch <= 2:
            _log_mem(f"after train_one_epoch, epoch {epoch}")

        val_metrics = validate_one_epoch(model, val_loader, device, loss_weights,
                                          mem_log_interval=mem_log_interval)

        if epoch <= 2:
            _log_mem(f"after validate_one_epoch, epoch {epoch}")

        val_loss = val_metrics['val_loss']
        coord_err = val_metrics['coord_l2_mean']

        scheduler.step()
        elapsed = time.time() - t0

        hm_loss_divisor = max(sum(loss_weights.values()), 1)
        hm_loss = train_loss / hm_loss_divisor

        print(f"Epoch {epoch:3d}/{num_epochs} | "
              f"Train: {train_loss:.1f} (HM: {hm_loss:.4f}) | "
              f"Val: {val_loss:.1f} | "
              f"Err: {coord_err:.2f}px | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
              f"{elapsed:.1f}s", flush=True)

        # Best coord error -- model weights only (no optimizer state).
        # You said you don't rely on resuming from this checkpoint.
        if coord_err < best_coord:
            best_coord = coord_err
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'coord_error': best_coord,
            }, os.path.join(save_dir, 'best_coord_model.pth'))
            print(f"  \u2605 New best coord error: {best_coord:.2f}px", flush=True)

        # Best val loss -- model weights only (unchanged).
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
            }, os.path.join(save_dir, 'best_val_loss_model.pth'))
            print(f"  \u2605 New best val loss: {best_val_loss:.1f}", flush=True)

        if has_radio and (epoch % val_interval_full == 0 or epoch == 1):
            print(f"  [Full validation with RadioNet...]", flush=True)
            radio_results = validate_with_radio(
                model, val_loader, device, **val_kwargs)

            for k, v in sorted(radio_results.items()):
                if k.startswith('pct_') or k.startswith('pred_') or k == 'n_evaluated':
                    print(f"    {k}: {v:.2f}" if isinstance(v, float) else f"    {k}: {v}",
                          flush=True)

            # Best primary radio metric -- THIS is the checkpoint you care
            # about, so it now also carries optimizer state for resuming.
            if primary_pct_key and primary_pct_key in radio_results:
                current_pct = radio_results[primary_pct_key]
                if current_pct > best_primary_pct:
                    best_primary_pct = current_pct
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'primary_pct': best_primary_pct,
                        'primary_metric': primary_pct_key,
                        'constr_thr_dBm': radio_results['constr_thr_dBm'],  # [thr88]
                    }, os.path.join(save_dir, 'best_metric_model.pth'))
                    print(f"  \u2605 New best {primary_pct_key}: {best_primary_pct:.2f}%",
                          flush=True)

        gc.collect()
        torch.cuda.empty_cache()
        if epoch <= 2:
            _log_mem(f"end of epoch {epoch} (after cleanup)")

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'coord_l2_mean': coord_err,
            'hm_loss': hm_loss,
        })

        # [paper runs] live history with this epoch's radio validation, final weights, resume state
        radio_this_epoch = radio_results if has_radio and (epoch % val_interval_full == 0 or epoch == 1) else None
        r4hooks.end_epoch(save_dir, epoch, num_epochs, model, optimizer, scheduler, history,
                          dict(best_coord=best_coord, best_val_loss=best_val_loss,
                               best_primary_pct=best_primary_pct),
                          extra=radio_this_epoch)

    return model, history

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='2-Tx Joint Placement Training')
    parser.add_argument('--arch', type=str, default='deepxl_150',
                         choices=['deepxl_150'])
    parser.add_argument('--data_root', type=str, required=True,
                         help='release root (RadioMapSeerDeployment2Tx)')
    parser.add_argument('--buildings_dir', type=str, required=True,
                         help='city maps (buildings.zip of the DataPort page)')
    parser.add_argument('--metric_name', type=str, required=True,
                         help='objective: SNR-Cov, SINR-Cov, SINR-Sum, SINR-Cap (or the generator name)')
    parser.add_argument('--max_building_id', type=int, default=59999)

    parser.add_argument('--num_epochs', type=int, default=400)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--loss_l2_weight', type=float, default=1e7)
    parser.add_argument('--loss_l1_weight', type=float, default=0.0)
    parser.add_argument('--loss_ms_ssim_weight', type=float, default=0.0)
    parser.add_argument('--loss_tv_weight', type=float, default=0.0)
    parser.add_argument('--loss_focal_weight', type=float, default=0.0)
    parser.add_argument('--loss_gdl_weight', type=float, default=0.0)
    parser.add_argument('--loss_ms_gsim_weight', type=float, default=0.0)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--augment', action='store_true', default=True)
    parser.add_argument('--use_center', action='store_true', default=True)

    parser.add_argument('--val_interval_full', type=int, default=5)
    parser.add_argument('--max_val_buildings', type=int, default=6000)
    parser.add_argument('--val_cleanup_every', type=int, default=50)
    parser.add_argument('--mem_log_interval', type=int, default=1000)

    parser.add_argument('--radionet_path', type=str, default='./checkpoints/saipp_net.pt',
                         help='SAIPP-Net checkpoint (validation of the placements)')
    parser.add_argument('--tau', type=float, default=0.2)
    parser.add_argument('--p_tx1_dBm', type=float, default=23.0)
    parser.add_argument('--p_tx2_dBm', type=float, default=23.0)
    parser.add_argument('--n_prime_dBm', type=float, default=-84.0)

    parser.add_argument('--save_dir', type=str, required=True)
    args = parser.parse_args()
    args.metric_name = joint_metric(args.metric_name)
    release = Release(args.data_root, args.buildings_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"{'=' * 70}", flush=True)
    print(f"TWINFIELD TRAINING", flush=True)
    print(f"{'=' * 70}", flush=True)
    print(f"Architecture: {args.arch} (2-channel output)", flush=True)
    print(f"Metric: {args.metric_name}", flush=True)
    print(f"Dataset: {args.data_root}", flush=True)
    print(f"Buildings: 0-{args.max_building_id}", flush=True)
    print(f"Batch size: {args.batch_size}", flush=True)
    print(f"{'=' * 70}\n", flush=True)

    train_ids, val_ids, test_ids = get_joint_tx_splits(release, args.metric_name, args.max_building_id)

    train_dataset = JointTxDataset(
        train_ids, release, metric_name=args.metric_name,
        augment=args.augment, use_center=args.use_center)

    val_dataset = JointTxDataset(
        val_ids, release, metric_name=args.metric_name,
        augment=False, use_center=args.use_center)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                               shuffle=True, num_workers=args.num_workers,
                               pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers,
                             pin_memory=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}", flush=True)

    model = create_model_deep(
        arch=args.arch, coord_method='hard_argmax',
        temperature=0.01, use_masking=True, img_size=150)

    model = patch_model_2output(model)
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.arch} | Params: {n_params:,} (trainable: {n_trainable:,})", flush=True)
    _log_mem("after model creation")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)

    radionet_model = RadioNet(inputs=2).to(device)
    radionet_model.load_state_dict(
        torch.load(args.radionet_path, map_location=device, weights_only=False))
    radionet_model.eval()
    print(f"RadioNet loaded from {args.radionet_path}", flush=True)
    _log_mem("after RadioNet loaded")

    loss_weights = {
        'l2': args.loss_l2_weight,
        'l1': args.loss_l1_weight,
        'ms_ssim': args.loss_ms_ssim_weight,
        'tv': args.loss_tv_weight,
        'focal': args.loss_focal_weight,
        'gdl': args.loss_gdl_weight,
        'ms_gsim': args.loss_ms_gsim_weight,
    }
    active_losses = {k: v for k, v in loss_weights.items() if v > 0}
    print(f"Loss weights: {active_losses}", flush=True)

    primary_pct_map = {
        'constr_cov_gc0.2': 'pct_constr_cov',
        'sinr_cov_N-84.0_G0.0': 'pct_sinr_cov_G0.0',
        'sinr_sum_N-84.0': 'pct_sinr_sum',
        'cap_sinr_N-84.0': 'pct_cap_sinr',
    }
    primary_pct_key = primary_pct_map.get(args.metric_name, None)
    # [paper runs] best_metric_model.pth by the paper's estimator, the mean of the per-map ratios (pct_map_*)
    primary_pct_key = primary_pct_key.replace('pct_', 'pct_map_', 1)
    # [thr88] the radio validation counts SNR-Cov at the threshold of the joint data and of the paper's evaluator
    _thr = _thr88_dBm(args.tau, args.p_tx1_dBm)
    if abs(_thr + 88.0) > 1e-9 or args.p_tx2_dBm != args.p_tx1_dBm:
        raise SystemExit('[thr88] ERROR: SNR-Cov threshold %.4f dBm (tau %s, P_tx %s and %s dBm); '
                         'this trainer is for -88 dBm' % (_thr, args.tau, args.p_tx1_dBm, args.p_tx2_dBm))
    print("[thr88] radio validation: SNR-Cov threshold %.1f dBm (f_hat > %.1f), as in the paper's evaluator"
          % (_thr, _THR88_GC_FHAT), flush=True)

    model, history = train_model(
        model, train_loader, val_loader, optimizer, scheduler,
        args.num_epochs, device, args.save_dir, loss_weights,
        val_interval_full=args.val_interval_full,
        primary_pct_key=primary_pct_key,
        mem_log_interval=args.mem_log_interval,
        radionet_model=radionet_model,
        buildings_dir=args.buildings_dir,
        metric_name=args.metric_name,
        p_tx1=args.p_tx1_dBm,
        p_tx2=args.p_tx2_dBm,
        tau=args.tau,
        n_prime_dBm=args.n_prime_dBm,
        use_center=args.use_center,
        max_buildings=args.max_val_buildings,
        cleanup_every=args.val_cleanup_every,
    )

    import csv
    csv_path = os.path.join(args.save_dir, 'training_log.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)
    print(f"\nTraining log saved to {csv_path}", flush=True)


if __name__ == '__main__':
    main()
