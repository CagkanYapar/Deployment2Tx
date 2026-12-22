"""
Fixed-Tx1 Model Utilities

Patches existing model architectures for 2-channel input (building + Tx1 radio map)
without modifying the original model files.

Discriminative: conv_block(1, 64) → conv_block(2, 64) in enc1
Diffusion:      conv_block(2, 64) → conv_block(3, 64) in conv1
                (3 channels = building + Tx1 radio map + noisy heatmap)

Usage:
    from models.discriminative import create_model_deep
    from models.fixed_tx1_model_utils import patch_discriminative, patch_diffusion

    # Discriminative
    model = create_model_deep(arch='dcnet_150', ...)
    patch_discriminative(model)

    # Diffusion
    from models.diffusion import create_diffusion_model
    model = create_diffusion_model(conditioning='concat', ...)
    patch_diffusion(model)

The replicated blocks below are those of the paper's runs (note: this conv_block uses ReLU).
"""

import torch.nn as nn


def conv_block(in_ch, out_ch):
    """Replicate conv_block from DeepXL/PMNet/SIP2Net models."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def convrelu_DCsingle(in_channels, out_channels, kernel=3, padding=1):
    """Replicate convrelu_DCsingle from DCNet models."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def patch_discriminative(model, in_channels=2):
    """
    Replace the first encoder conv block for multi-channel input.

    Handles both naming conventions:
      - enc1 (DeepXL, PMNet, SIP2Net): uses conv_block (Conv-BN-ReLU × 2)
      - conv0 (DCNet): uses convrelu_DCsingle (Conv-BN-ReLU × 1)

    Args:
        model:       Model instance from create_model_deep()
        in_channels: Number of input channels (2 for fixed-1Tx)
    """
    if hasattr(model, 'enc1'):
        out_ch = model.enc1[0].out_channels
        old_in_ch = model.enc1[0].in_channels
        if old_in_ch == in_channels:
            print(f"[patch] enc1 already has {in_channels} input channels, skipping")
            return
        model.enc1 = conv_block(in_channels, out_ch)
        print(f"[patch] enc1: {old_in_ch} → {in_channels} input channels "
              f"(out_ch={out_ch})")
    elif hasattr(model, 'conv0'):
        out_ch = model.conv0[0].out_channels
        old_in_ch = model.conv0[0].in_channels
        if old_in_ch == in_channels:
            print(f"[patch] conv0 already has {in_channels} input channels, skipping")
            return
        model.conv0 = convrelu_DCsingle(in_channels, out_ch)
        print(f"[patch] conv0 (DCNet): {old_in_ch} → {in_channels} input channels "
              f"(out_ch={out_ch})")
    else:
        raise AttributeError(
            "Model has neither 'enc1' nor 'conv0' — cannot patch input channels. "
            f"Available attributes: {[n for n, _ in model.named_children()][:10]}"
        )


def patch_diffusion(model, in_channels=3):
    """
    Replace the first conv block in the diffusion UNet for multi-channel input.

    Original diffusion takes 2 channels (building + noisy heatmap).
    Fixed-1Tx needs 3 channels (building + Tx1 radio map + noisy heatmap).

    Args:
        model:       Diffusion model instance from create_diffusion_model()
        in_channels: Number of input channels (3 for fixed-1Tx)
    """
    if not hasattr(model, 'conv1'):
        raise AttributeError("Model has no 'conv1' — cannot patch input channels")

    out_ch = model.conv1[0].out_channels
    old_in_ch = model.conv1[0].in_channels

    if old_in_ch == in_channels:
        print(f"[patch] conv1 already has {in_channels} input channels, skipping")
        return

    model.conv1 = conv_block(in_channels, out_ch)
    print(f"[patch] conv1: {old_in_ch} → {in_channels} input channels "
          f"(out_ch={out_ch})")


def get_param_count(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
