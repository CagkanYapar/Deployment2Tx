"""
SumField / ObjField training (Section 6.3 of the paper)

DeepXL U-Net that predicts a single map from the city map; the two sites are extracted by HDBSCAN
(evaluation/hdbscan_extract.py).

SumField: DeepXL_150 -> combined_PL  (4 configs, one per objective)
ObjField: DeepXL_150 -> SINR or capacity  (3 configs)

Loss: Outdoor-masked MSE — only free-space pixels contribute to gradient.
      Building pixels (building_map ≥ 0.5) are excluded.

The paper's 7 training configurations:
  # | Metric                  | Field Target   | Model
  0 | constr_cov_gc0.2        | combined_PL    | S
  1 | sinr_cov_N-84.0_G0.0   | combined_PL    | S
  2 | sinr_sum_N-84.0         | combined_PL    | S
  3 | cap_sinr_N-84.0         | combined_PL    | S
  4 | sinr_cov_N-84.0_G0.0   | sinr           | O
  5 | sinr_sum_N-84.0         | sinr           | O
  6 | cap_sinr_N-84.0         | capacity       | O

Architecture:
    Input [B, 1, 150, 150] building map
        → DeepXL_150 encoder-decoder
        → [B, 1, H_out, W_out] predicted field

    No LocAutoencoder wrapper. Raw backbone with 1-channel I/O.
    ~53M parameters (DeepXL_150).

Checkpoints:
    best_select_model.pth   — best placement quality on the 6,000 validation maps (HDBSCAN 90/5, every
                              10 epochs; the paper's checkpoint, training/select_sumobj.py)
    best_loss_model.pth     — best validation field loss
    weights/epoch_NNN.pth   — final weights
    history_live.json       — epoch-by-epoch metrics with the placement evaluations
    config.json             — training configuration

Usage (the settings of the paper):
  python -m training.train_field --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \
      --metric_name SINR-Sum --field_target combined_PL --save_dir runs/sumfield_SINR-Sum
  (ObjField: --field_target sinr for SINR-Cov and SINR-Sum, capacity for SINR-Cap)
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.io.image")

import os
import sys
import gc
import time
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Project imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import hooks as r4hooks  # [paper runs] resume state, selection, final weights
from training import select_sumobj  # [paper runs] placement quality on the validation maps
from models.discriminative import create_model_deep
from data.release import Release, joint_metric
from data.dataset_joint import (
    FieldDataset,
    get_field_splits,
)


# ============================================================================
# OUTDOOR-MASKED MSE LOSS
# ============================================================================

def outdoor_masked_mse(pred, target, building_input, threshold=0.5):
    """
    MSE loss computed only over outdoor (free-space) pixels.

    Building pixels (where building_input ≥ threshold) are excluded from the
    loss to focus learning on the outdoor field where radio metrics are
    evaluated.  The field inside buildings is physically meaningless (no
    propagation through buildings in the simplified model).

    Args:
        pred:           [B, 1, H_out, W_out]  model output
        target:         [B, 1, H_out, W_out]  GT field (already resized)
        building_input: [B, 1, H_in, W_in]    building map (original res)
        threshold:      building pixel threshold (≥ = building, < = outdoor)

    Returns:
        loss: scalar — mean squared error over outdoor pixels only
    """
    out_h, out_w = pred.shape[2], pred.shape[3]

    # Outdoor mask: 1 for free-space, 0 for building
    outdoor_mask = (building_input < threshold).float()  # [B, 1, H_in, W_in]

    # Resize mask to match output resolution if needed
    if outdoor_mask.shape[2] != out_h or outdoor_mask.shape[3] != out_w:
        outdoor_mask = F.interpolate(
            outdoor_mask, size=(out_h, out_w), mode='nearest')

    # Masked MSE
    sq_diff = (pred - target) ** 2
    masked_sum = (sq_diff * outdoor_mask).sum()
    n_outdoor = outdoor_mask.sum().clamp(min=1.0)

    return masked_sum / n_outdoor


def outdoor_masked_psnr(pred, target, building_input, threshold=0.5,
                        max_val=1.0):
    """
    PSNR computed over outdoor pixels only.

    Args:
        pred, target:   [B, 1, H, W]
        building_input: [B, 1, H_in, W_in]
        max_val:        maximum pixel value (1.0 for normalised images)

    Returns:
        psnr: scalar (dB)
    """
    mse = outdoor_masked_mse(pred, target, building_input, threshold)
    if mse.item() < 1e-10:
        return torch.tensor(100.0, device=pred.device)
    return 10.0 * torch.log10(max_val ** 2 / mse)


# ============================================================================
# TRAINING
# ============================================================================

def train_one_epoch(model, train_loader, optimizer, device, log_interval=100):
    """One training epoch with outdoor-masked MSE."""
    model.train()
    running_loss = 0.0
    n = 0
    n_batches = len(train_loader)
    t_epoch = time.time()

    for batch_idx, (inputs, _, field_target, _) in enumerate(train_loader):
        inputs = inputs.to(device)
        field_target = field_target.to(device)

        optimizer.zero_grad()

        field_output, _ = model(inputs)  # backbone returns (field, coords)

        # Resize target if output resolution differs from target
        out_sz = field_output.size(2)
        if out_sz != field_target.size(2):
            field_target_r = F.interpolate(
                field_target, size=(out_sz, out_sz),
                mode='bilinear', align_corners=False)
        else:
            field_target_r = field_target

        loss = outdoor_masked_mse(field_output, field_target_r, inputs)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n += 1

        if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == n_batches:
            avg = running_loss / n
            elapsed = time.time() - t_epoch
            eta = elapsed / (batch_idx + 1) * (n_batches - batch_idx - 1)
            print(f"    batch {batch_idx+1:>5d}/{n_batches}  "
                  f"loss {avg:.6f}  "
                  f"[{elapsed:.0f}s elapsed, ~{eta:.0f}s left]", flush=True)

    return {'field_loss': running_loss / max(n, 1)}


def validate_one_epoch(model, val_loader, device):
    """Validation: outdoor-masked MSE and PSNR over the validation set."""
    model.eval()
    running_loss = 0.0
    running_psnr = 0.0
    n = 0

    with torch.no_grad():
        for inputs, _, field_target, _ in val_loader:
            inputs = inputs.to(device)
            field_target = field_target.to(device)

            field_output, _ = model(inputs)

            out_sz = field_output.size(2)
            if out_sz != field_target.size(2):
                field_target_r = F.interpolate(
                    field_target, size=(out_sz, out_sz),
                    mode='bilinear', align_corners=False)
            else:
                field_target_r = field_target

            loss = outdoor_masked_mse(field_output, field_target_r, inputs)
            psnr = outdoor_masked_psnr(field_output, field_target_r, inputs)

            running_loss += loss.item()
            running_psnr += psnr.item()
            n += 1

    return {
        'field_loss': running_loss / max(n, 1),
        'field_psnr': running_psnr / max(n, 1),
    }


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def run_training(model, train_loader, val_loader, device, args, release):
    """
    Training loop with CosineAnnealing schedule.

    Single-stage training from scratch (no warmup or staged fine-tuning).
    Saves best model by validation field loss.
    """
    os.makedirs(args.save_dir, exist_ok=True)

    best_val_loss = float('inf')
    history = []

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr,
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs, eta_min=1e-6)

    # [paper runs] continue from the last resume state, if any; the placement evaluation for the selection
    first_epoch, saved_best, saved_history = r4hooks.start(args.save_dir, model, optimizer, scheduler, device)
    if saved_best is not None:
        best_val_loss = saved_best['best_val_loss']
        history = saved_history
    evaluator = select_sumobj.Evaluator(args, device, release)

    for epoch in range(first_epoch, args.num_epochs + 1):
        t0 = time.time()

        train_m = train_one_epoch(
            model, train_loader, optimizer, device,
            log_interval=args.log_interval)

        val_m = validate_one_epoch(model, val_loader, device)

        scheduler.step()
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]['lr']

        print(
            f"Ep {epoch:>3d}/{args.num_epochs} | "
            f"Train loss: {train_m['field_loss']:.6f} | "
            f"Val loss: {val_m['field_loss']:.6f} | "
            f"Val PSNR: {val_m['field_psnr']:.2f} dB | "
            f"lr {cur_lr:.2e} | {elapsed:.1f}s", flush=True)

        # ---- checkpoints ----
        # Best validation loss → primary checkpoint
        if val_m['field_loss'] < best_val_loss:
            best_val_loss = val_m['field_loss']
            _save(model, optimizer, args.save_dir,
                  'best_loss_model.pth', epoch,
                  val_loss=best_val_loss,
                  val_psnr=val_m['field_psnr'],
                  args=args)
            print(f"  ★ New best val loss: {best_val_loss:.6f}  "
                  f"(PSNR {val_m['field_psnr']:.2f} dB)", flush=True)

        # [paper runs] no periodic checkpoint_epoch{N}.pth (every 50 epochs, with optimizer state): the
        # selected checkpoint, the final weights and the resume state of r4hooks.end_epoch replace them

        history.append({
            'epoch':      epoch,
            'train_loss': train_m['field_loss'],
            'val_loss':   val_m['field_loss'],
            'val_psnr':   val_m['field_psnr'],
            'lr':         cur_lr,
            'time':       elapsed,
        })

        # [paper runs] every R4_EVAL_EVERY epochs the placement quality on the validation maps (only the best
        # checkpoint is kept: best_select_model.pth); live history, final weights, resume state
        r4hooks.end_epoch(args.save_dir, epoch, args.num_epochs, model, optimizer, scheduler, history,
                          dict(best_val_loss=best_val_loss), evaluate=evaluator)

        gc.collect()
        torch.cuda.empty_cache()

    # ---- save history ----
    with open(os.path.join(args.save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete.  Best val loss: {best_val_loss:.6f}",
          flush=True)


def _save(model, optimizer, save_dir, filename, epoch, **extras):
    """Save checkpoint."""
    ckpt = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'model_type': 'field_predictor',
    }
    if optimizer is not None:
        ckpt['optimizer_state_dict'] = optimizer.state_dict()
    ckpt.update(extras)
    if 'args' in ckpt:
        ckpt['args'] = vars(ckpt['args'])
    torch.save(ckpt, os.path.join(save_dir, filename))


def _log_mem(tag):
    if torch.cuda.is_available():
        print(f"    [mem] {tag}: "
              f"{torch.cuda.memory_allocated() / 1e9:.2f} GB allocated, "
              f"{torch.cuda.memory_reserved() / 1e9:.2f} GB reserved",
              flush=True)


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='2-Tx Field Predictor Training (Models S and O)')

    # Architecture
    parser.add_argument('--arch', type=str, default='deepxl_150',
                        choices=['deepxl_150'])

    # Dataset
    parser.add_argument('--data_root', type=str, required=True,
                        help='release root (RadioMapSeerDeployment2Tx)')
    parser.add_argument('--buildings_dir', type=str, required=True,
                        help='city maps (buildings.zip of the DataPort page)')
    parser.add_argument('--metric_name', type=str, required=True,
                        help='objective: SNR-Cov, SINR-Cov, SINR-Sum, SINR-Cap (or the generator name)')
    parser.add_argument('--radionet_path', type=str, default='./checkpoints/saipp_net.pt',
                        help='SAIPP-Net checkpoint (placement quality for the checkpoint selection)')
    parser.add_argument('--field_target', type=str, required=True,
                        choices=['combined_PL', 'sinr', 'capacity'],
                        help='Field supervision target type')
    parser.add_argument('--max_building_id', type=int, default=59999)
    parser.add_argument('--use_center', action='store_true', default=True)
    parser.add_argument('--augment', action='store_true', default=True)

    # Training hyperparameters
    parser.add_argument('--num_epochs', type=int, default=400)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate for Adam')
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--log_interval', type=int, default=200,
                        help='Training log interval (batches)')

    # Output
    parser.add_argument('--save_dir', type=str, required=True)

    args = parser.parse_args()
    args.metric_name = joint_metric(args.metric_name)
    release = Release(args.data_root, args.buildings_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", flush=True)

    # Enable cuDNN autotuner
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"SUMFIELD / OBJFIELD TRAINING")
    print(f"{'='*70}")
    print(f"  Architecture:  {args.arch}")
    print(f"  Metric:        {args.metric_name}")
    print(f"  Field target:  {args.field_target}")
    print(f"  Epochs:        {args.num_epochs}")
    print(f"  Batch size:    {args.batch_size}")
    print(f"  LR:            {args.lr}")
    print(f"  Loss:          outdoor-masked MSE")
    print(f"  Save dir:      {args.save_dir}")
    model_label = 'SumField' if args.field_target == 'combined_PL' else 'ObjField'
    print(f"  Model:         {model_label}")
    print(f"{'='*70}\n", flush=True)

    # ── Data splits (listdir-based, ~1s) ──
    train_ids, val_ids, test_ids = get_field_splits(
        release, args.metric_name, field_target=args.field_target,
        max_building_id=args.max_building_id)

    # ── Datasets (gt_coords are not used in training) ──
    ds_kwargs = dict(
        release=release,
        metric_name=args.metric_name,
        field_target=args.field_target,
        use_center=args.use_center)

    train_dataset = FieldDataset(train_ids, augment=args.augment,
                                 **ds_kwargs)
    val_dataset = FieldDataset(val_ids, augment=False, **ds_kwargs)

    pw = args.num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers,
                              pin_memory=True, drop_last=True,
                              persistent_workers=pw, prefetch_factor=4 if pw else None)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True,
                            persistent_workers=pw, prefetch_factor=4 if pw else None)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}", flush=True)

    # ── Model ──
    img_size = 150 if args.use_center else 256

    model = create_model_deep(
        arch=args.arch, coord_method='hard_argmax',
        temperature=0.01, use_masking=False,
        img_size=img_size)
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,} total, {n_trainable:,} trainable",
          flush=True)
    _log_mem("after model creation")

    # ── Train ──
    run_training(model, train_loader, val_loader, device, args, release)

    # ── Save config ──
    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    print(f"\nAll saved to {args.save_dir}/", flush=True)


if __name__ == '__main__':
    main()
