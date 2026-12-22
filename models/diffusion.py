"""
Diffusion U-Net with concatenation conditioning (the denoiser of the Fixed-1Tx diffusion models).

The network of the single-transmitter study (Yapar, Computer Communications 257, 2026, 108621), unchanged.
For Fixed-1Tx, models.fixed_tx1_model_utils.patch_diffusion(model, 3) widens the first block to three input
channels (city map, Tx1 radio map, noisy Tx2 radio map). The criterion embedding is the network's own
conditioning input; the Fixed-1Tx models always pass the same value ('power').
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for timesteps"""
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
    """Convert timestep to embedding vector"""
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

class CriterionEmbedding(nn.Module):
    """Learnable embeddings for 'power' vs 'coverage' optimization"""
    def __init__(self, embed_dim=128):
        super().__init__()
        self.power_embed = nn.Parameter(torch.randn(embed_dim))
        self.coverage_embed = nn.Parameter(torch.randn(embed_dim))
    
    def forward(self, optimize_for_list):
        """
        Args:
            optimize_for_list: List of strings ["power", "coverage", ...]
        Returns:
            embeddings: (B, embed_dim)
        """
        batch_size = len(optimize_for_list)
        embeds = []
        for criterion in optimize_for_list:
            if criterion == "power":
                embeds.append(self.power_embed)
            else:
                embeds.append(self.coverage_embed)
        return torch.stack(embeds)

def conv_block(in_ch, out_ch):
    """Standard conv block matching existing code"""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True)
    )

class ResBlock(nn.Module):
    """Residual block with timestep injection"""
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
        
        # Inject timestep
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        
        h = self.conv2(h)
        return x + h

class DiffusionUNet_DeepXL_Concat(nn.Module):
    """
    Phase 1: Concatenation conditioning
    Wraps DeepXL architecture for diffusion training
    """
    def __init__(self, img_size=150):
        super().__init__()
        self.img_size = img_size
        
        # Timestep embedding
        self.time_embed = TimestepEmbedding(512)
        
        # Criterion embedding
        self.criterion_embed = CriterionEmbedding(128)
        
        # Encoder (input: building + noisy_heatmap = 2 channels)
        self.conv1 = conv_block(2, 64)  # Changed from 1 to 2 channels
        self.pool1 = nn.AvgPool2d(2)
        self.res1 = ResBlock(64, 512 + 128)
        
        self.conv2 = conv_block(64, 128)
        self.pool2 = nn.AvgPool2d(2)
        self.res2 = ResBlock(128, 512 + 128)
        
        self.conv3 = conv_block(128, 256)
        self.pool3 = nn.AvgPool2d(2)
        self.res3 = ResBlock(256, 512 + 128)
        
        self.conv4 = conv_block(256, 384)
        self.pool4 = nn.AvgPool2d(2)
        self.res4 = ResBlock(384, 512 + 128)
        
        self.conv5 = conv_block(384, 512)
        self.pool5 = nn.AvgPool2d(2)
        self.res5 = ResBlock(512, 512 + 128)
        
        self.conv6 = conv_block(512, 640)
        self.pool6 = nn.AvgPool2d(2)  # Match discriminative bottleneck (2x2)
        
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
        
        # Final output (predicts noise)
        self.final = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 1, 1)
        )
    
    def forward(self, building, noisy_heatmap, timesteps, optimize_for):
        """
        Args:
            building: (B, 1, H, W) building layout
            noisy_heatmap: (B, 1, H, W) noisy PL map
            timesteps: (B,) timestep indices
            optimize_for: List of B strings ["power" or "coverage"]
        
        Returns:
            pred_noise: (B, 1, H, W) predicted noise
        """
        # Get embeddings
        t_emb = self.time_embed(timesteps)  # (B, 512)
        c_emb = self.criterion_embed(optimize_for)  # (B, 128)
        combined_emb = torch.cat([t_emb, c_emb], dim=1)  # (B, 640)
        
        # Concatenate inputs
        x = torch.cat([building, noisy_heatmap], dim=1)  # (B, 2, H, W)
        
        # Encoder with skip connections
        e1 = self.conv1(x)  # 150x150
        e1 = self.res1(e1, combined_emb)
        x = self.pool1(e1)  # 75x75
        
        e2 = self.conv2(x)
        e2 = self.res2(e2, combined_emb)
        x = self.pool2(e2)  # 37x37 -> 36x36 after pool
        
        e3 = self.conv3(x)
        e3 = self.res3(e3, combined_emb)
        x = self.pool3(e3)  # 18x18
        
        e4 = self.conv4(x)
        e4 = self.res4(e4, combined_emb)
        x = self.pool4(e4)  # 9x9
        
        e5 = self.conv5(x)
        e5 = self.res5(e5, combined_emb)
        x = self.pool5(e5)  # 4x4
        
        e6 = self.conv6(x)  # 4x4
        
        # Bottleneck
        x = self.bottleneck(self.pool6(e6))  # 2x2, matching discriminative
        
        # Decoder with skip connections
        x = self.up6(x)  # 8x8
        if x.shape[2:] != e6.shape[2:]:
            x = F.interpolate(x, size=e6.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, e6], dim=1)
        x = self.dec6(x)
        
        x = self.up5(x)  # 16x16 -> need 9x9
        if x.shape[2:] != e5.shape[2:]:
            x = F.interpolate(x, size=e5.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, e5], dim=1)
        x = self.dec5(x)
        
        x = self.up4(x)  # 18x18
        if x.shape[2:] != e4.shape[2:]:
            x = F.interpolate(x, size=e4.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, e4], dim=1)
        x = self.dec4(x)
        
        x = self.up3(x)  # 36x36
        if x.shape[2:] != e3.shape[2:]:
            x = F.interpolate(x, size=e3.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, e3], dim=1)
        x = self.dec3(x)
        
        x = self.up2(x)  # 72x72 -> need 75x75
        if x.shape[2:] != e2.shape[2:]:
            x = F.interpolate(x, size=e2.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, e2], dim=1)
        x = self.dec2(x)
        
        x = self.up1(x)  # 150x150
        if x.shape[2:] != e1.shape[2:]:
            x = F.interpolate(x, size=e1.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, e1], dim=1)
        x = self.dec1(x)
        
        # Predict noise
        pred_noise = self.final(x)
        
        return pred_noise


def create_diffusion_model(conditioning='concat', img_size=150):
    """
    Factory function to create diffusion models
    
    Args:
        conditioning: 'concat' (the only conditioning used in the paper)
        img_size: Image size (150 for center crop)
    
    Returns:
        model: Diffusion UNet model
    """
    models = {
        'concat': DiffusionUNet_DeepXL_Concat,
    }
    
    if conditioning not in models:
        raise ValueError(f"Unknown conditioning: {conditioning}. Choose from {list(models.keys())}")
    
    model = models[conditioning](img_size=img_size)
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Diffusion Model] Created with {conditioning} conditioning:")
    print(f"  Parameters: {n_params:,}")
    print(f"  Image size: {img_size}x{img_size}")
    
    return model
