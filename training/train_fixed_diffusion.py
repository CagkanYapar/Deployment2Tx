"""
Fixed-Tx1 Diffusion Training Script

Predicts optimal Tx2 location given building map + Tx1 radio map.
Based on trainTxLocationDiffusion_AvgMaps_v2.py (score map) and
trainTxLocationDiffusion_OPTIMIZED.py (heatmap).

Input to diffusion model: 3 channels = (building + Tx1 radio map) + noisy target.
The 2-channel conditioning (building + Tx1) is passed as the 'building' arg;
the model concatenates it with noisy_heatmap internally.

The paper's models: target tx2_PL, epsilon-prediction, 1,000 noise levels, 50 DDIM steps; validation every
5 epochs on the first 1,000 validation maps with one sample per map (best_metric_model.pth); 400 and 800 epochs
were trained and the four candidates (best and final weights of each run) compared on all 6,000 validation
maps (evaluation/eval_fixed_diffusion.py --mode select).

Usage (the settings of the paper):
  python -m training.train_fixed_diffusion --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \
      --metric_name SINR-Sum --num_epochs 800 --save_dir runs/fixed_diffusion_SINR-Sum_e800
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import json

# Existing modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training import hooks as r4hooks  # [paper runs] resume state, selection, final weights
from models.diffusion import create_diffusion_model
from data.release import Release, fixed_metric
from data.dataset_fixed import FixedTx1Dataset, get_fixed_tx1_splits
from models.fixed_tx1_model_utils import patch_diffusion, get_param_count

from models.saipp_net import RadioNet

# Import radio metric computation from discriminative training script
from training.objectives import (  # noqa: F401
    compute_2tx_metrics, run_radionet_for_location, f_to_prx_lin
)


# ============================================================================
# DIFFUSION SCHEDULERS (from trainTxLocationDiffusion_AvgMaps_v2.py)
# ============================================================================

class DDPMScheduler:
    def __init__(self, num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.num_train_timesteps = num_train_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, original_samples, noise, timesteps):
        sqrt_alpha_prod = self.alphas_cumprod[timesteps.cpu()] ** 0.5
        sqrt_one_minus_alpha_prod = (1 - self.alphas_cumprod[timesteps.cpu()]) ** 0.5
        while sqrt_alpha_prod.dim() < original_samples.dim():
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        device = original_samples.device
        return sqrt_alpha_prod.to(device) * original_samples + sqrt_one_minus_alpha_prod.to(device) * noise


class DDIMScheduler:
    def __init__(self, num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.num_train_timesteps = num_train_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, original_samples, noise, timesteps):
        sqrt_alpha_prod = self.alphas_cumprod[timesteps.cpu()] ** 0.5
        sqrt_one_minus_alpha_prod = (1 - self.alphas_cumprod[timesteps.cpu()]) ** 0.5
        while sqrt_alpha_prod.dim() < original_samples.dim():
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        device = original_samples.device
        return sqrt_alpha_prod.to(device) * original_samples + sqrt_one_minus_alpha_prod.to(device) * noise

    def step(self, model_output, timestep, sample, eta=0.0):
        device = sample.device
        alpha_cumprod_t = self.alphas_cumprod.to(device)[timestep]
        prev_timestep = timestep - (self.num_train_timesteps // 50)
        if prev_timestep < 0:
            prev_timestep = torch.tensor(0, device=device)
        alpha_cumprod_prev = self.alphas_cumprod.to(device)[prev_timestep]

        sqrt_alpha_t = alpha_cumprod_t ** 0.5
        sqrt_one_minus_alpha_t = (1 - alpha_cumprod_t) ** 0.5
        pred_original_sample = (sample - sqrt_one_minus_alpha_t * model_output) / sqrt_alpha_t
        pred_original_sample = torch.clamp(pred_original_sample, -1, 1)

        sqrt_alpha_prev = alpha_cumprod_prev ** 0.5
        sqrt_one_minus_alpha_prev = (1 - alpha_cumprod_prev) ** 0.5
        pred_prev_sample = sqrt_alpha_prev * pred_original_sample + sqrt_one_minus_alpha_prev * model_output
        return pred_prev_sample


# ============================================================================
# DIFFUSION SAMPLING
# ============================================================================

def sample_diffusion(model, conditioning, device, scheduler,
                     num_inference_steps=50, optimize_for='power'):
    """
    Generate clean target by iterative denoising.

    Args:
        model:             Diffusion model
        conditioning:      [B, 2, H, W] building + Tx1 radio map
        device:            torch device
        scheduler:         DDIMScheduler
        num_inference_steps: DDIM steps
        optimize_for:      'power' or 'coverage' (for criterion embedding)

    Returns:
        clean target [B, 1, H, W]
    """
    batch_size = conditioning.size(0)
    h, w = conditioning.size(2), conditioning.size(3)

    heatmap = torch.randn(batch_size, 1, h, w, device=device)

    step_size = scheduler.num_train_timesteps // num_inference_steps
    timesteps = list(range(scheduler.num_train_timesteps - 1, 0, -step_size))

    optimize_for_list = [optimize_for] * batch_size

    model.eval()
    with torch.no_grad():
        for t in timesteps:
            timestep_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            pred_noise = model(conditioning, heatmap, timestep_batch, optimize_for_list)
            heatmap = scheduler.step(pred_noise, t, heatmap)

    return heatmap


# ============================================================================
# TRAINING
# ============================================================================

def train_one_epoch(model, train_loader, optimizer, device, noise_scheduler,
                    num_train_timesteps):
    model.train()
    running_loss = 0.0
    num_batches = 0

    for inputs, gt_coords, target, building_ids in train_loader:
        # inputs: [B, 2, H, W] = building + Tx1
        # target: [B, 1, H, W] = heatmap or score map
        inputs = inputs.to(device)
        target = target.to(device)

        # Add noise to target
        noise = torch.randn_like(target)
        timesteps = torch.randint(0, num_train_timesteps, (inputs.size(0),),
                                  device=device, dtype=torch.long)
        noisy_target = noise_scheduler.add_noise(target, noise, timesteps)

        # Forward: model(conditioning, noisy_target, timesteps, optimize_for)
        # conditioning = inputs [B, 2, H, W] passed as 'building' arg
        optimizer.zero_grad()
        optimize_for_batch = ['power'] * inputs.size(0)  # placeholder
        pred_noise = model(inputs, noisy_target, timesteps, optimize_for_batch)

        loss = F.mse_loss(pred_noise, noise)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    return {'loss': running_loss / num_batches}


def validate_one_epoch(model, val_loader, device, scheduler,
                       num_inference_steps=50, max_val_samples=1000,
                       radionet_model=None, buildings_dir=None,
                       release=None, metric_name=None,
                       p_tx1=23.0, p_tx2=23.0, tau=0.2, n_prime_dBm=-84.0,
                       use_center=True):
    """Validate: generate clean targets, compute coord error and radio metrics."""
    model.eval()
    coord_errors = []
    n_evaluated = 0
    from collections import defaultdict
    all_metrics_pred = defaultdict(list)
    all_metrics_gt = defaultdict(list)

    with torch.no_grad():
        for inputs, gt_coords, target, building_ids in val_loader:
            if n_evaluated >= max_val_samples:
                break

            inputs = inputs.to(device)
            batch_size = inputs.size(0)

            # Generate clean target via diffusion sampling
            pred_target = sample_diffusion(
                model, inputs, device, scheduler,
                num_inference_steps=num_inference_steps)

            # Extract predicted coords via argmax on generated target
            for i in range(batch_size):
                if n_evaluated >= max_val_samples:
                    break

                pred_map = pred_target[i, 0].cpu().numpy()
                pred_y, pred_x = np.unravel_index(pred_map.argmax(), pred_map.shape)
                gt = gt_coords[i].numpy()
                l2_err = np.sqrt((pred_y - gt[0])**2 + (pred_x - gt[1])**2)
                coord_errors.append(l2_err)

                # Radio metrics if RadioNet available
                if radionet_model is not None and buildings_dir is not None:
                    building_id = building_ids[i]
                    pred_coords_np = np.array([pred_y, pred_x], dtype=np.float32)

                    f2_pred = run_radionet_for_location(
                        radionet_model, building_id, pred_coords_np,
                        buildings_dir, device, use_center)

                    if f2_pred is not None and release is not None:
                        tx1_path = release.fixed_tx1_path(building_id)
                        if os.path.exists(tx1_path):
                            from PIL import Image
                            f1 = np.array(Image.open(tx1_path).convert('L')).astype(np.float32) / 255.0
                            building_path = os.path.join(buildings_dir, f"{building_id}.png")
                            bmap = np.array(Image.open(building_path).convert('L')).astype(np.float32) / 255.0

                            # Center crop to 150x150 (matching dataset generation)
                            f1 = f1[53:203, 53:203]
                            f2_pred = f2_pred[53:203, 53:203]
                            building_mask = bmap[53:203, 53:203] > 0.5

                            m_pred = compute_2tx_metrics(
                                f1, f2_pred, p_tx1, p_tx2, tau, n_prime_dBm,
                                building_mask)
                            for k, v in m_pred.items():
                                all_metrics_pred[k].append(v)

                            # GT metrics: run RadioNet at GT Tx2 location
                            gt_i = gt_coords[i].numpy()
                            f2_gt = run_radionet_for_location(
                                radionet_model, building_id,
                                np.array([gt_i[0], gt_i[1]], dtype=np.float32),
                                buildings_dir, device, use_center)
                            if f2_gt is not None:
                                f2_gt = f2_gt[53:203, 53:203]
                                m_gt = compute_2tx_metrics(
                                    f1, f2_gt, p_tx1, p_tx2, tau, n_prime_dBm,
                                    building_mask)
                                for k, v in m_gt.items():
                                    all_metrics_gt[k].append(v)

                n_evaluated += 1

    results = {
        'coord_l2_mean': float(np.mean(coord_errors)) if coord_errors else 0,
        'coord_l2_median': float(np.median(coord_errors)) if coord_errors else 0,
        'n_evaluated': n_evaluated,
    }
    for k in all_metrics_pred:
        pred_vals = all_metrics_pred[k]
        results[f'pred_{k}_mean'] = float(np.mean(pred_vals))
        if k in all_metrics_gt:
            gt_vals = all_metrics_gt[k]
            results[f'gt_{k}_mean'] = float(np.mean(gt_vals))
            gt_mean = np.mean(gt_vals)
            if gt_mean > 0:
                results[f'pct_{k}'] = float(np.mean(pred_vals) / gt_mean * 100.0)

    return results


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def train_model(model, train_loader, val_loader, optimizer, scheduler_opt,
                noise_scheduler, ddim_scheduler, num_epochs, device, save_dir,
                num_train_timesteps, num_inference_steps=50,
                val_interval=5, **val_kwargs):
    os.makedirs(save_dir, exist_ok=True)
    best_coord = float('inf')
    best_primary_pct = 0.0
    history = []

    # Extract primary_pct_key — not passed to validate_one_epoch
    primary_pct_key = val_kwargs.pop('primary_pct_key', None)

    # [paper runs] continue from the last resume state, if any
    first_epoch, saved_best, saved_history = r4hooks.start(save_dir, model, optimizer, scheduler_opt, device)
    if saved_best is not None:
        best_coord = saved_best['best_coord']
        best_primary_pct = saved_best['best_primary_pct']
        history = saved_history

    for epoch in range(first_epoch, num_epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device,
            noise_scheduler, num_train_timesteps)

        # Validate periodically
        val_metrics = {}
        if epoch % val_interval == 0 or epoch == 1:
            val_metrics = validate_one_epoch(
                model, val_loader, device, ddim_scheduler,
                num_inference_steps=num_inference_steps,
                **val_kwargs)

            coord_err = val_metrics.get('coord_l2_mean', float('inf'))
            if coord_err < best_coord:
                best_coord = coord_err
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'coord_error': best_coord,
                }, os.path.join(save_dir, 'best_coord_model.pth'))
                print(f"  ★ New best coord: {best_coord:.2f}px", flush=True)

            # Save best by primary radio metric %GT

            if primary_pct_key and primary_pct_key in val_metrics:
                current_pct = val_metrics[primary_pct_key]
                if current_pct > best_primary_pct:
                    best_primary_pct = current_pct
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'primary_pct': best_primary_pct,
                        'primary_metric': primary_pct_key,
                    }, os.path.join(save_dir, 'best_metric_model.pth'))
                    print(f"  ★ New best {primary_pct_key}: {best_primary_pct:.2f}%",
                          flush=True)

        if scheduler_opt is not None:
            scheduler_opt.step()

        epoch_time = time.time() - t0
        lr_current = optimizer.param_groups[0]['lr']

        val_str = ""
        if val_metrics:
            val_str = (f" | ValErr: {val_metrics.get('coord_l2_mean', 0):.2f}px "
                       f"(med: {val_metrics.get('coord_l2_median', 0):.2f}px)")
            # Print radio metrics
            for k, v in sorted(val_metrics.items()):
                if k.startswith('pred_'):
                    print(f"    {k}: {v:.2f}", flush=True)

        print(f"Epoch {epoch:>3d}/{num_epochs} | "
              f"Loss: {train_metrics['loss']:.6f}{val_str} | "
              f"LR: {lr_current:.2e} | {epoch_time:.0f}s", flush=True)

        history.append({
            'epoch': epoch,
            'train_loss': train_metrics['loss'],
            **val_metrics,
            'lr': lr_current,
        })

        # [paper runs] checkpoint_epoch{N}.pth only after the last epoch (was: every 50 epochs); the
        # selection in training (best_metric_model.pth) is unchanged
        if epoch == num_epochs:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
            }, os.path.join(save_dir, f'checkpoint_epoch{epoch}.pth'))

        # [paper runs] live history, resume state (the final weights are checkpoint_epoch{N}.pth)
        r4hooks.end_epoch(save_dir, epoch, num_epochs, model, optimizer, scheduler_opt, history,
                          dict(best_coord=best_coord, best_primary_pct=best_primary_pct))

    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    return model, history


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Fixed-Tx1 Diffusion Training')

    # Dataset
    parser.add_argument('--data_root', type=str, required=True,
                        help='release root (RadioMapSeerDeployment2Tx)')
    parser.add_argument('--buildings_dir', type=str, required=True,
                        help='city maps (buildings.zip of the DataPort page)')
    parser.add_argument('--metric_name', type=str, required=True,
                        help='objective: paper name (e.g. SINR-Sum) or generator name')
    parser.add_argument('--target_type', type=str, default='tx2_PL', choices=['tx2_PL'])
    parser.add_argument('--max_building_id', type=int, default=59999)

    # Diffusion
    parser.add_argument('--conditioning', type=str, default='concat')
    parser.add_argument('--num_diffusion_steps', type=int, default=1000)
    parser.add_argument('--num_inference_steps', type=int, default=50)
    parser.add_argument('--use_ddim', action='store_true', default=True)

    # Training
    parser.add_argument('--num_epochs', type=int, default=400)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_center', action='store_true', default=True)
    parser.add_argument('--augment', action='store_true', default=True)
    parser.add_argument('--val_interval', type=int, default=5)
    parser.add_argument('--max_val_samples', type=int, default=1000)

    # RadioNet / system params
    parser.add_argument('--radionet_path', type=str, default='./checkpoints/saipp_net.pt',
                        help='SAIPP-Net checkpoint (validation of the placements)')
    parser.add_argument('--tau', type=float, default=0.2)
    parser.add_argument('--p_tx1_dBm', type=float, default=23.0)
    parser.add_argument('--p_tx2_dBm', type=float, default=23.0)
    parser.add_argument('--n_prime_dBm', type=float, default=-84.0)

    # Output
    parser.add_argument('--save_dir', type=str, required=True)

    args = parser.parse_args()
    args.metric_name = fixed_metric(args.metric_name)
    release = Release(args.data_root, args.buildings_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*70}", flush=True)
    print(f"FIXED-TX1 DIFFUSION TRAINING", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"Metric:      {args.metric_name}", flush=True)
    print(f"Target:      {args.target_type}", flush=True)
    print(f"Diffusion:   T={args.num_diffusion_steps}, "
          f"inf={args.num_inference_steps}, DDIM={args.use_ddim}", flush=True)
    print(f"Save dir:    {args.save_dir}", flush=True)
    print(f"{'='*70}\n", flush=True)

    # ── Data ──
    train_ids, val_ids, test_ids = get_fixed_tx1_splits(release, args.max_building_id)

    dataset_kwargs = dict(
        release=release, metric_name=args.metric_name,
        target_type=args.target_type, use_center=args.use_center)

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
    model = create_diffusion_model(
        conditioning=args.conditioning,
        img_size=150 if args.use_center else 256)
    patch_diffusion(model, in_channels=3)  # building + Tx1 + noisy target
    model = model.to(device)

    total, trainable = get_param_count(model)
    print(f"Model: Diffusion UNet | Params: {total:,} (trainable: {trainable:,})",
          flush=True)

    # ── Schedulers ──
    noise_scheduler = DDPMScheduler(num_train_timesteps=args.num_diffusion_steps)
    ddim_scheduler = DDIMScheduler(num_train_timesteps=args.num_diffusion_steps)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scheduler_opt = lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs, eta_min=1e-6)

    # ── RadioNet ──
    radionet_model = None
    if os.path.exists(args.radionet_path):
        radionet_model = RadioNet(inputs=2).to(device)
        radionet_model.load_state_dict(torch.load(args.radionet_path, map_location=device, weights_only=False))
        radionet_model.eval()
        print(f"RadioNet loaded from {args.radionet_path}", flush=True)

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
        model, train_loader, val_loader, optimizer, scheduler_opt,
        noise_scheduler, ddim_scheduler, args.num_epochs, device,
        args.save_dir, args.num_diffusion_steps, args.num_inference_steps,
        val_interval=args.val_interval,
        radionet_model=radionet_model,
        buildings_dir=args.buildings_dir,
        release=release,
        metric_name=args.metric_name,
        p_tx1=args.p_tx1_dBm, p_tx2=args.p_tx2_dBm,
        tau=args.tau, n_prime_dBm=args.n_prime_dBm,
        use_center=args.use_center,
        max_val_samples=args.max_val_samples,
        primary_pct_key=primary_pct_key,
    )

    print(f"\nAll saved to {args.save_dir}/", flush=True)


if __name__ == '__main__':
    main()
