"""
Fixed-1Tx discriminative training: heatmap and score map models, and the -88 dBm SNR-Cov partner of ValueField.

Predicts the Tx2 site from the city map and the Tx1 radio map (2-channel input, DC-Net).
  --target_type tx2_PL     heatmap model: the radio map of the reference Tx2 site
  --target_type scoremap   score map model: the stored Tx2 score map
  --metric_name SNR-Cov-88 (constr_cov_gc-88.0): the -88 dBm partner, trained on value-map row 0
                           (Tx1 = row anchor, score map = the row); use checkpoint_epoch200.pth

Checkpoints: best_metric_model.pth (validation objective, the paper's checkpoint), best_coord_model.pth,
best_loss_model.pth, checkpoint_epoch<N>.pth every 50 epochs.

Usage (the settings of the paper):
  python -m training.train_fixed --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \
      --metric_name SINR-Sum --target_type scoremap --save_dir runs/fixed_scoremap_SINR-Sum
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io.image")
import os
import sys
import time
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from collections import defaultdict
import copy
from PIL import Image
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.discriminative import create_model_deep
from training.losses import compute_multi_loss
from data.release import Release, fixed_metric, PARTNER_METRIC
from data.dataset_fixed import FixedTx1Dataset, get_fixed_tx1_splits
from models.fixed_tx1_model_utils import patch_discriminative, get_param_count
from models.saipp_net import RadioNet
from training.objectives import (get_hardware_info, f_to_prx_lin, compute_2tx_metrics,  # noqa: F401
                                 run_radionet_for_location)


# ============================================================================
# COORDINATE EXTRACTION
# ============================================================================

def soft_argmax(logits, temperature=1.0):
    """Extract (y, x) coordinates from heatmap logits via soft-argmax."""
    b, c, h, w = logits.shape
    softmax = F.softmax(logits.view(b, -1) / temperature, dim=1).view(b, c, h, w)
    yy = torch.arange(h, dtype=logits.dtype, device=logits.device).view(1, 1, h, 1)
    xx = torch.arange(w, dtype=logits.dtype, device=logits.device).view(1, 1, 1, w)
    pred_y = (softmax * yy).sum(dim=[2, 3])
    pred_x = (softmax * xx).sum(dim=[2, 3])
    return torch.cat([pred_y, pred_x], dim=1)


def hard_argmax(logits):
    """Extract (y, x) coordinates from heatmap logits via hard argmax."""
    b, c, h, w = logits.shape
    flat = logits.view(b, -1)
    max_idx = flat.argmax(dim=1)
    pred_y = (max_idx // w).float()
    pred_x = (max_idx % w).float()
    return torch.stack([pred_y, pred_x], dim=1)


# ============================================================================
# 2-TX RADIO METRIC COMPUTATION (objectives: training/objectives.py)
# ============================================================================


def validate_with_radio(model, val_loader, device, radionet_model,
                        buildings_dir, release, metric_name,
                        p_tx1, p_tx2, tau, n_prime_dBm,
                        constr_thr_dBm, sinr_thresholds_dB,
                        use_center=True, max_buildings=1000):
    """
    Full validation with RadioNet: compute all 2-Tx metrics.

    Runs RadioNet for each predicted Tx2 location, loads Tx1 PL map,
    computes joint metrics, compares against GT.
    """
    model.eval()

    all_metrics_pred = defaultdict(list)
    all_metrics_gt = defaultdict(list)
    coord_errors = []
    n_evaluated = 0

    with torch.no_grad():
        for batch_idx, (inputs, gt_coords, target_heatmap, building_ids) in enumerate(val_loader):
            if n_evaluated >= max_buildings:
                break

            inputs = inputs.to(device)
            logits, pred_coords_batch = model(inputs)

            for i in range(pred_coords_batch.size(0)):
                if n_evaluated >= max_buildings:
                    break

                building_id = building_ids[i]
                pred_coords = pred_coords_batch[i].cpu().numpy()
                gt_coords_i = gt_coords[i].numpy()

                # Coord error
                l2_err = np.sqrt(np.sum((pred_coords - gt_coords_i) ** 2))
                coord_errors.append(l2_err)

                # Run RadioNet for predicted Tx2
                f2_pred = run_radionet_for_location(
                    radionet_model, building_id, pred_coords,
                    buildings_dir, device, use_center)
                if f2_pred is None:
                    continue

                # Load Tx1 PL map (the Tx1 input of the dataset; the anchor field for the partner)
                tx1_pl_path = (release.anchor_field_path(building_id, 0) if metric_name == PARTNER_METRIC
                               else release.fixed_tx1_path(building_id))
                if not os.path.exists(tx1_pl_path):
                    continue
                f1 = np.array(Image.open(tx1_pl_path).convert('L')).astype(np.float32) / 255.0

                # Building mask
                building_path = os.path.join(buildings_dir, f"{building_id}.png")
                building_map = np.array(Image.open(building_path).convert('L')).astype(np.float32) / 255.0
                building_mask = building_map > 0.5

                # Center crop everything to 150x150 (matching dataset generation)
                f1 = f1[53:203, 53:203]
                f2_pred = f2_pred[53:203, 53:203]
                building_mask = building_mask[53:203, 53:203]

                # Compute predicted metrics
                m_pred = compute_2tx_metrics(
                    f1, f2_pred, p_tx1, p_tx2, tau, n_prime_dBm,
                    building_mask, constr_thr_dBm, sinr_thresholds_dB)

                for k, v in m_pred.items():
                    all_metrics_pred[k].append(v)

                # GT metrics: run RadioNet at GT Tx2 location
                f2_gt = run_radionet_for_location(
                    radionet_model, building_id, gt_coords_i,
                    buildings_dir, device, use_center)
                if f2_gt is not None:
                    f2_gt = f2_gt[53:203, 53:203]
                    m_gt = compute_2tx_metrics(
                        f1, f2_gt, p_tx1, p_tx2, tau, n_prime_dBm,
                        building_mask, constr_thr_dBm, sinr_thresholds_dB)
                    for k, v in m_gt.items():
                        all_metrics_gt[k].append(v)

                n_evaluated += 1

    # Aggregate
    results = {
        'n_evaluated': n_evaluated,
        'coord_l2_mean': float(np.mean(coord_errors)) if coord_errors else 0,
        'coord_l2_median': float(np.median(coord_errors)) if coord_errors else 0,
    }

    for k in all_metrics_pred:
        pred_vals = all_metrics_pred[k]
        results[f'pred_{k}_mean'] = float(np.mean(pred_vals))
        results[f'pred_{k}_std'] = float(np.std(pred_vals))

        if k in all_metrics_gt:
            gt_vals = all_metrics_gt[k]
            results[f'gt_{k}_mean'] = float(np.mean(gt_vals))
            # Percentage of GT achieved
            gt_mean = np.mean(gt_vals)
            if gt_mean > 0:
                results[f'pct_{k}'] = float(np.mean(pred_vals) / gt_mean * 100.0)

    return results


# ============================================================================
# TRAINING
# ============================================================================

def train_one_epoch(model, train_loader, optimizer, device, loss_weights,
                    coord_weight, img_size):
    model.train()
    running_loss = 0.0
    running_heatmap_loss = 0.0
    running_coord_error = 0.0
    num_batches = 0

    for batch_idx, (inputs, gt_coords, target_heatmap, building_ids) in enumerate(train_loader):
        inputs = inputs.to(device)           # [B, 2, H, W]
        gt_coords = gt_coords.to(device)     # [B, 2]
        target_heatmap = target_heatmap.to(device)  # [B, 1, H, W]

        optimizer.zero_grad()

        logits, pred_coords = model(inputs)

        # Heatmap loss
        output_size = logits.size(2)
        if output_size != target_heatmap.size(2):
            target_heatmap = F.interpolate(
                target_heatmap, size=(output_size, output_size),
                mode='bilinear', align_corners=False)

        heatmap_loss_total, heatmap_loss_dict = compute_multi_loss(
            logits, target_heatmap, loss_weights)

        # Coordinate loss (L1)
        coord_loss = torch.mean(torch.abs(pred_coords - gt_coords))

        # Combined loss
        loss = heatmap_loss_total + coord_weight * coord_loss

        loss.backward()
        optimizer.step()

        heatmap_loss = heatmap_loss_dict.get('l2', 0.0)
        running_loss += loss.item()
        running_heatmap_loss += heatmap_loss
        running_coord_error += coord_loss.item()
        num_batches += 1

    return {
        'loss': running_loss / num_batches,
        'heatmap_loss': running_heatmap_loss / num_batches,
        'coord_error': running_coord_error / num_batches,
    }


def validate_one_epoch(model, val_loader, device, loss_weights,
                       coord_weight, img_size,
                       radionet_model=None, buildings_dir=None,
                       dataset_dir=None, metric_name=None,
                       tx1_input_type=None, use_center=True):
    model.eval()
    running_loss = 0.0
    running_heatmap_loss = 0.0
    running_coord_error = 0.0
    coord_errors_l2 = []
    num_batches = 0

    # Collect per-building radio metrics if RadioNet available
    radio_metrics_list = []

    with torch.no_grad():
        for batch_idx, (inputs, gt_coords, target_heatmap, building_ids) in enumerate(val_loader):
            inputs = inputs.to(device)
            gt_coords = gt_coords.to(device)
            target_heatmap = target_heatmap.to(device)

            logits, pred_coords = model(inputs)

            output_size = logits.size(2)
            if output_size != target_heatmap.size(2):
                target_heatmap = F.interpolate(
                    target_heatmap, size=(output_size, output_size),
                    mode='bilinear', align_corners=False)

            heatmap_loss_total, heatmap_loss_dict = compute_multi_loss(
                logits, target_heatmap, loss_weights)
            coord_loss = torch.mean(torch.abs(pred_coords - gt_coords))
            loss = heatmap_loss_total + coord_weight * coord_loss

            heatmap_loss = heatmap_loss_dict.get('l2', 0.0)
            running_loss += loss.item()
            running_heatmap_loss += heatmap_loss
            running_coord_error += coord_loss.item()
            num_batches += 1

            # Per-sample L2 coordinate error
            for i in range(pred_coords.size(0)):
                pred = pred_coords[i].cpu().numpy()
                gt = gt_coords[i].cpu().numpy()
                l2 = np.sqrt(np.sum((pred - gt) ** 2))
                coord_errors_l2.append(l2)

    results = {
        'loss': running_loss / num_batches,
        'heatmap_loss': running_heatmap_loss / num_batches,
        'coord_error': running_coord_error / num_batches,
        'coord_l2_mean': np.mean(coord_errors_l2) if coord_errors_l2 else 0,
        'coord_l2_median': np.median(coord_errors_l2) if coord_errors_l2 else 0,
    }

    return results


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def train_model(model, train_loader, val_loader, optimizer, scheduler,
                num_epochs, device, save_dir, loss_weights,
                coord_weight, img_size,
                val_interval_full=5, **val_kwargs):
    """Full training loop with checkpointing."""
    os.makedirs(save_dir, exist_ok=True)

    best_coord = float('inf')
    best_val_loss = float('inf')
    best_primary_pct = 0.0
    history = []
    history_radio = {}

    # Check if full radio validation is possible
    has_radio = val_kwargs.get('radionet_model') is not None

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, loss_weights,
            coord_weight, img_size)

        # Light validation
        val_metrics = validate_one_epoch(
            model, val_loader, device, loss_weights,
            coord_weight, img_size)

        # Full radio validation periodically
        if has_radio and (epoch % val_interval_full == 0 or epoch == 1):
            print(f"  [Full validation with RadioNet...]", flush=True)
            radio_results = validate_with_radio(
                model, val_loader, device,
                radionet_model=val_kwargs['radionet_model'],
                buildings_dir=val_kwargs['buildings_dir'],
                release=val_kwargs['release'],
                metric_name=val_kwargs['metric_name'],
                p_tx1=val_kwargs['p_tx1'],
                p_tx2=val_kwargs['p_tx2'],
                tau=val_kwargs['tau'],
                n_prime_dBm=val_kwargs['n_prime_dBm'],
                constr_thr_dBm=val_kwargs.get('constr_thr_dBm', -84.0),
                sinr_thresholds_dB=val_kwargs.get('sinr_thresholds_dB', [0.0, 5.0, 10.0]),
                use_center=val_kwargs.get('use_center', True),
                max_buildings=val_kwargs.get('max_val_buildings', 1000),
            )
            history_radio[epoch] = {k: float(v) for k, v in radio_results.items()}
            # Print key metrics
            for k, v in sorted(radio_results.items()):
                if k.startswith('pct_') or k.startswith('pred_') or k == 'n_evaluated':
                    print(f"    {k}: {v:.2f}" if isinstance(v, float) else f"    {k}: {v}",
                          flush=True)

            # Save best by primary radio metric %GT
            primary_pct_key = val_kwargs.get('primary_pct_key')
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
                    }, os.path.join(save_dir, 'best_metric_model.pth'))
                    print(f"  ★ New best {primary_pct_key}: {best_primary_pct:.2f}%",
                          flush=True)

        # LR step
        if scheduler is not None:
            scheduler.step()

        epoch_time = time.time() - t0
        lr_current = optimizer.param_groups[0]['lr']

        # Log
        print(f"Epoch {epoch:>3d}/{num_epochs} | "
              f"Train: {train_metrics['loss']:.4f} (HM: {train_metrics['heatmap_loss']:.4f}) | "
              f"Val: {val_metrics['loss']:.4f} | "
              f"Err: {val_metrics['coord_l2_mean']:.2f}px "
              f"(med: {val_metrics['coord_l2_median']:.2f}px) | "
              f"LR: {lr_current:.2e} | {epoch_time:.1f}s",
              flush=True)

        # Save best by coordinate error
        if val_metrics['coord_l2_mean'] < best_coord:
            best_coord = val_metrics['coord_l2_mean']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'coord_error': best_coord,
            }, os.path.join(save_dir, 'best_coord_model.pth'))
            print(f"  ★ New best coord error: {best_coord:.2f}px", flush=True)

        # Save best by validation loss
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, os.path.join(save_dir, 'best_loss_model.pth'))
            print(f"  ★ New best val loss: {best_val_loss:.4f}", flush=True)

        # Save history
        history.append({
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            'train_hm_loss': train_metrics['heatmap_loss'],
            'train_coord_err': train_metrics['coord_error'],
            'val_loss': val_metrics['loss'],
            'val_coord_l2': val_metrics['coord_l2_mean'],
            'val_coord_l2_med': val_metrics['coord_l2_median'],
            'lr': lr_current,
            'time': epoch_time,
            'radio': history_radio.get(epoch),
        })

        # Periodic checkpoint
        if epoch % 50 == 0 or epoch == num_epochs:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(save_dir, f'checkpoint_epoch{epoch}.pth'))

    # Save history
    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2, default=float)

    print(f"\nTraining complete. Best coord: {best_coord:.2f}px, "
          f"Best loss: {best_val_loss:.4f}", flush=True)

    return model, history


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Fixed-Tx1 Discriminative Training')

    # Architecture
    parser.add_argument('--arch', type=str, default='dcnet_150', choices=['dcnet_150'])
    parser.add_argument('--coord_method', type=str, default='hard_argmax')
    parser.add_argument('--temperature', type=float, default=0.01)

    # Dataset
    parser.add_argument('--data_root', type=str, required=True,
                        help='release root (RadioMapSeerDeployment2Tx)')
    parser.add_argument('--buildings_dir', type=str, required=True,
                        help='city maps (buildings.zip of the DataPort page)')
    parser.add_argument('--metric_name', type=str, required=True,
                        help='objective: paper name (e.g. SINR-Sum, SNR-Cov-88) or generator name (sinr_sum_N-84.0)')
    parser.add_argument('--target_type', type=str, required=True,
                        choices=['scoremap', 'tx2_PL'],
                        help='scoremap (score map model) or tx2_PL (heatmap model)')
    parser.add_argument('--max_building_id', type=int, default=59999,
                        help='Maximum building ID to include')

    # Training
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_center', action='store_true', default=True)
    parser.add_argument('--augment', action='store_true', default=True)

    # Loss weights — match paper configurations exactly
    # L2 Only (default): loss_weights = {'l2': 1e7}
    # DA-cGAN Stage 2:   loss_weights = {'ms_ssim': 8.4e6, 'tv': 1e3, 'focal': 1e7}
    # No heatmap_weight multiplier — weights are applied inside compute_multi_loss
    parser.add_argument('--coord_weight', type=float, default=0.0,
                        help='Coordinate loss weight (0 = disabled, as per 1-Tx findings)')
    parser.add_argument('--loss_l2', type=float, default=10000000.0)
    parser.add_argument('--loss_msssim', type=float, default=0.0)
    parser.add_argument('--loss_tv', type=float, default=0.0)
    parser.add_argument('--loss_focal', type=float, default=0.0)

    # Output
    parser.add_argument('--save_dir', type=str, required=True)

    # RadioNet / system parameters (for full validation)
    parser.add_argument('--radionet_path', type=str, default='./checkpoints/saipp_net.pt',
                        help='SAIPP-Net checkpoint (validation of the placements)')
    parser.add_argument('--tau', type=float, default=0.2,
                        help='RadioNet training threshold (0.2 for IPP0)')
    parser.add_argument('--p_tx1_dBm', type=float, default=23.0)
    parser.add_argument('--p_tx2_dBm', type=float, default=23.0)
    parser.add_argument('--n_prime_dBm', type=float, default=-84.0)
    parser.add_argument('--constr_thr_dBm', type=float, default=None,
                        help='SNR-Cov threshold of the validation: -84 (Fixed-1Tx), -88 for the partner (default)')
    parser.add_argument('--val_interval_full', type=int, default=5,
                        help='Run full radio validation every N epochs')
    parser.add_argument('--max_val_buildings', type=int, default=1000,
                        help='Max buildings for full radio validation')

    args = parser.parse_args()
    args.metric_name = fixed_metric(args.metric_name)
    if args.constr_thr_dBm is None:
        args.constr_thr_dBm = -88.0 if args.metric_name == PARTNER_METRIC else -84.0
    release = Release(args.data_root, args.buildings_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    # ── Configuration summary ──
    print(f"\n{'='*70}", flush=True)
    print(f"FIXED-TX1 DISCRIMINATIVE TRAINING", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"Architecture:     {args.arch}", flush=True)
    print(f"Metric:           {args.metric_name}", flush=True)
    print(f"Target:           {args.target_type}", flush=True)
    print(f"Dataset:          {args.data_root}", flush=True)
    print(f"Buildings:        0-{args.max_building_id}", flush=True)
    print(f"Epochs:           {args.num_epochs}", flush=True)
    print(f"Batch size:       {args.batch_size}", flush=True)
    print(f"LR:               {args.lr}", flush=True)
    print(f"Save dir:         {args.save_dir}", flush=True)
    print(f"{'='*70}\n", flush=True)

    # ── Data splits ──
    train_ids, val_ids, test_ids = get_fixed_tx1_splits(release, max_building_id=args.max_building_id)

    # ── Datasets ──
    dataset_kwargs = dict(
        release=release,
        metric_name=args.metric_name,
        target_type=args.target_type,
        use_center=args.use_center,
    )

    train_dataset = FixedTx1Dataset(train_ids, augment=args.augment, **dataset_kwargs)
    val_dataset = FixedTx1Dataset(val_ids, augment=False, **dataset_kwargs)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}", flush=True)

    # ── Model ──
    img_size = 150 if args.use_center else 256
    model = create_model_deep(
        arch=args.arch,
        coord_method=args.coord_method,
        temperature=args.temperature,
        use_masking=True,
        img_size=img_size,
    )
    patch_discriminative(model, in_channels=2)
    model = model.to(device)

    total_params, trainable_params = get_param_count(model)
    print(f"Model: {args.arch} | Params: {total_params:,} "
          f"(trainable: {trainable_params:,})", flush=True)

    # ── Optimizer & Scheduler ──
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs,
                                                eta_min=1e-6)

    # ── Loss weights ──
    loss_weights = {
        'l2': args.loss_l2,
        'ms_ssim': args.loss_msssim,
        'tv': args.loss_tv,
        'focal': args.loss_focal,
    }
    print(f"Loss weights: {loss_weights}", flush=True)

    # ── RadioNet for validation ──
    radionet_model = None
    if os.path.exists(args.radionet_path):
        radionet_model = RadioNet(inputs=2).to(device)
        checkpoint = torch.load(args.radionet_path, map_location=device, weights_only=False)
        radionet_model.load_state_dict(checkpoint)
        radionet_model.eval()
        print(f"RadioNet loaded from {args.radionet_path}", flush=True)
    else:
        print(f"WARNING: RadioNet not found at {args.radionet_path}, "
              f"full validation disabled", flush=True)

    # ── Map metric to its primary pct key ──
    primary_pct_map = {
        'constr_cov_gc-84.0': 'pct_constr_cov',
        'sinr_cov_N-84.0_G0.0': 'pct_sinr_cov_G0.0',
        'sinr_cov_N-84.0_G5.0': 'pct_sinr_cov_G5.0',
        'sinr_cov_N-84.0_G10.0': 'pct_sinr_cov_G10.0',
        'sinr_sum_N-84.0': 'pct_sinr_sum',
        'cap_constr_N-84.0': 'pct_cap_constr',
        'cap_sinr_N-84.0': 'pct_cap_sinr',
    }
    primary_pct_key = primary_pct_map.get(args.metric_name, None)

    # ── Train ──
    model, history = train_model(
        model, train_loader, val_loader, optimizer, scheduler,
        args.num_epochs, device, args.save_dir, loss_weights,
        args.coord_weight, img_size,
        val_interval_full=args.val_interval_full,
        radionet_model=radionet_model,
        buildings_dir=args.buildings_dir,
        release=release,
        metric_name=args.metric_name,
        p_tx1=args.p_tx1_dBm,
        p_tx2=args.p_tx2_dBm,
        tau=args.tau,
        n_prime_dBm=args.n_prime_dBm,
        constr_thr_dBm=args.constr_thr_dBm,
        sinr_thresholds_dB=[0.0, 5.0, 10.0],
        use_center=args.use_center,
        max_val_buildings=args.max_val_buildings,
        primary_pct_key=primary_pct_key,
    )

    print(f"\nAll saved to {args.save_dir}/", flush=True)


if __name__ == '__main__':
    main()
