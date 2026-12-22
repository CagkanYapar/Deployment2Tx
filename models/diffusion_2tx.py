"""
TwinDiff denoiser: the diffusion U-Net with two radio-map channels (direct two-field diffusion, version 1).
Architecture and state-dict keys preserved from the uploaded diffusion model.
The trainer interprets the two output channels as epsilon or x0.

Based on txLocationModelDiffusion_FIXED_pool6.py (Concat model only).
Adapted for 2-Tx joint placement:
  - Input:  3 channels (1 building + 2 noisy PL channels)
  - Output: 2 channels (prediction on tx1_PL and tx2_PL; interpreted by prediction_type)
  - CriterionEmbedding: 4 categories (the 4 optimization metrics)
  - Image size: 150x150 center crop

UNet architecture: 64 -> 128 -> 256 -> 384 -> 512 -> 640 -> 768 bottleneck
Same channel progression as the Fixed-1Tx production model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================================
# TIMESTEP EMBEDDING
# ============================================================================

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for timesteps."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps):
        device = timesteps.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        return embeddings


class TimestepEmbedding(nn.Module):
    """Convert timestep to embedding vector."""
    def __init__(self, dim=512):
        super().__init__()
        self.dim = dim
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(dim // 4),
            nn.Linear(dim // 4, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    def forward(self, timesteps):
        return self.time_embed(timesteps)


# ============================================================================
# CRITERION EMBEDDING — 4 optimization metrics
# ============================================================================

# Canonical ordering (index → metric name)
METRIC_NAMES = [
    'constr_cov_gc0.2',        # 0
    'sinr_cov_N-84.0_G0.0',   # 1
    'sinr_sum_N-84.0',         # 2
    'cap_sinr_N-84.0',         # 3
]

METRIC_TO_IDX = {name: idx for idx, name in enumerate(METRIC_NAMES)}


class CriterionEmbedding(nn.Module):
    """
    Learnable embeddings for 4 optimization metrics.

    Uses nn.Embedding for GPU-parallel batched lookup.
    """
    def __init__(self, embed_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(len(METRIC_NAMES), embed_dim)
        nn.init.normal_(self.embedding.weight, mean=0, std=1)

    def forward(self, metric_names):
        """
        Args:
            metric_names: List of B strings from METRIC_NAMES.
        Returns:
            embeddings: (B, embed_dim)
        """
        indices = torch.tensor(
            [METRIC_TO_IDX[m] for m in metric_names],
            dtype=torch.long
        )
        indices = indices.to(self.embedding.weight.device)
        return self.embedding(indices)


# ============================================================================
# BUILDING BLOCKS
# ============================================================================

def conv_block(in_ch, out_ch):
    """Standard conv block matching existing DeepXL code."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True)
    )


class ResBlock(nn.Module):
    """Residual block with timestep injection."""
    def __init__(self, channels, time_emb_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, channels),
            nn.GELU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x, time_emb):
        h = self.conv1(x)
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        h = self.conv2(h)
        return x + h


# ============================================================================
# 2-TX DIFFUSION UNET (Concat conditioning)
# ============================================================================

class DiffusionUNet_2Tx_Concat(nn.Module):
    """
    2-Tx Diffusion UNet with concatenation conditioning.

    Changes from Fixed-1Tx (DiffusionUNet_DeepXL_Concat):
      1. Input:  3 channels (building + 2-ch noisy PL)  [was 2]
      2. Output: 2 channels (predicted noise per PL field) [was 1]
      3. CriterionEmbedding: 4 categories (4 metrics) [was 2]
      4. Image size: 150x150
    """
    def __init__(self, img_size=150):
        super().__init__()
        self.img_size = img_size

        # Timestep embedding
        self.time_embed = TimestepEmbedding(512)

        # Criterion embedding (4 metrics)
        self.criterion_embed = CriterionEmbedding(128)

        # Combined embedding dim: 512 + 128 = 640
        emb_dim = 512 + 128

        # Encoder (input: building + 2-ch noisy PL = 3 channels)
        self.conv1 = conv_block(3, 64)
        self.pool1 = nn.AvgPool2d(2)
        self.res1 = ResBlock(64, emb_dim)

        self.conv2 = conv_block(64, 128)
        self.pool2 = nn.AvgPool2d(2)
        self.res2 = ResBlock(128, emb_dim)

        self.conv3 = conv_block(128, 256)
        self.pool3 = nn.AvgPool2d(2)
        self.res3 = ResBlock(256, emb_dim)

        self.conv4 = conv_block(256, 384)
        self.pool4 = nn.AvgPool2d(2)
        self.res4 = ResBlock(384, emb_dim)

        self.conv5 = conv_block(384, 512)
        self.pool5 = nn.AvgPool2d(2)
        self.res5 = ResBlock(512, emb_dim)

        self.conv6 = conv_block(512, 640)
        self.pool6 = nn.AvgPool2d(2)  # Match discriminative bottleneck

        # Bottleneck
        self.bottleneck = conv_block(640, 768)

        # Decoder
        self.up6 = nn.ConvTranspose2d(768, 640, 2, stride=2)
        self.dec6 = conv_block(640 + 640, 640)

        self.up5 = nn.ConvTranspose2d(640, 512, 2, stride=2)
        self.dec5 = conv_block(512 + 512, 512)

        self.up4 = nn.ConvTranspose2d(512, 384, 2, stride=2)
        self.dec4 = conv_block(384 + 384, 384)

        self.up3 = nn.ConvTranspose2d(384, 256, 2, stride=2)
        self.dec3 = conv_block(256 + 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = conv_block(128 + 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = conv_block(64 + 64, 64)

        # Final output: 2 channels (predicted noise on tx1_PL and tx2_PL)
        self.final = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 2, 1)
        )

    def forward(self, building, noisy_heatmap, timesteps, metric_names):
        """
        Args:
            building:       (B, 1, H, W) building layout
            noisy_heatmap:  (B, 2, H, W) noisy 2-ch PL maps
            timesteps:      (B,) timestep indices
            metric_names:   List of B strings from METRIC_NAMES

        Returns:
            pred_noise:     (B, 2, H, W) predicted noise
        """
        # Get embeddings
        t_emb = self.time_embed(timesteps)           # (B, 512)
        c_emb = self.criterion_embed(metric_names)   # (B, 128)
        combined_emb = torch.cat([t_emb, c_emb], dim=1)  # (B, 640)

        # Concatenate inputs: building (1ch) + noisy PL (2ch) = 3ch
        x = torch.cat([building, noisy_heatmap], dim=1)  # (B, 3, H, W)

        # Encoder with skip connections
        e1 = self.conv1(x)
        e1 = self.res1(e1, combined_emb)
        x = self.pool1(e1)

        e2 = self.conv2(x)
        e2 = self.res2(e2, combined_emb)
        x = self.pool2(e2)

        e3 = self.conv3(x)
        e3 = self.res3(e3, combined_emb)
        x = self.pool3(e3)

        e4 = self.conv4(x)
        e4 = self.res4(e4, combined_emb)
        x = self.pool4(e4)

        e5 = self.conv5(x)
        e5 = self.res5(e5, combined_emb)
        x = self.pool5(e5)

        e6 = self.conv6(x)

        # Bottleneck (with pool6)
        x = self.bottleneck(self.pool6(e6))

        # Decoder with skip connections + size alignment
        x = self.up6(x)
        if x.shape[2:] != e6.shape[2:]:
            x = F.interpolate(x, size=e6.shape[2:], mode='bilinear',
                              align_corners=False)
        x = torch.cat([x, e6], dim=1)
        x = self.dec6(x)

        x = self.up5(x)
        if x.shape[2:] != e5.shape[2:]:
            x = F.interpolate(x, size=e5.shape[2:], mode='bilinear',
                              align_corners=False)
        x = torch.cat([x, e5], dim=1)
        x = self.dec5(x)

        x = self.up4(x)
        if x.shape[2:] != e4.shape[2:]:
            x = F.interpolate(x, size=e4.shape[2:], mode='bilinear',
                              align_corners=False)
        x = torch.cat([x, e4], dim=1)
        x = self.dec4(x)

        x = self.up3(x)
        if x.shape[2:] != e3.shape[2:]:
            x = F.interpolate(x, size=e3.shape[2:], mode='bilinear',
                              align_corners=False)
        x = torch.cat([x, e3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        if x.shape[2:] != e2.shape[2:]:
            x = F.interpolate(x, size=e2.shape[2:], mode='bilinear',
                              align_corners=False)
        x = torch.cat([x, e2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        if x.shape[2:] != e1.shape[2:]:
            x = F.interpolate(x, size=e1.shape[2:], mode='bilinear',
                              align_corners=False)
        x = torch.cat([x, e1], dim=1)
        x = self.dec1(x)

        # Predict 2-channel noise
        pred_noise = self.final(x)

        return pred_noise


# ============================================================================
# MODEL FACTORY
# ============================================================================

def create_diffusion_2tx_model(img_size=150):
    """
    Create 2-Tx diffusion model (concat conditioning only).

    Args:
        img_size: Image size (150 for the center maps)

    Returns:
        model: DiffusionUNet_2Tx_Concat
    """
    model = DiffusionUNet_2Tx_Concat(img_size=img_size)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[2-Tx Diffusion Model] Created (concat conditioning):")
    print(f"  Parameters: {n_params:,}")
    print(f"  Image size: {img_size}x{img_size}")
    print(f"  Input:  3 channels (building + 2-ch noisy PL)")
    print(f"  Output: 2 channels (epsilon or clean PL, as selected by the trainer)")
    print(f"  Metrics: {len(METRIC_NAMES)} categories")

    return model
