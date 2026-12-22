"""
Discriminative networks of the paper: the DeepXL U-Net and DC-Net, with their coordinate extraction.

  'deepxl_150'  DeepXL U-Net (TwinField with two output channels, SumField and ObjField with one)
  'dcnet_150'   DC-Net (Fixed-1Tx heatmap and score map models with a 2-channel input,
                value networks with a sigmoid output, see ValueDCNet)

The classes are those of the paper's runs, unchanged; architectures that the paper does not use were removed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def center_crop_to_match(x, target_size):
    """Center crop x to match target spatial dimensions"""
    _, _, h, w = x.shape
    th, tw = target_size
    if h == th and w == tw:
        return x
    dh, dw = h - th, w - tw
    h_start = dh // 2
    w_start = dw // 2
    return x[:, :, h_start:h_start+th, w_start:w_start+tw]

def soft_argmax(logits, building_mask=None, temperature=1.0, img_size=256):
    """
    Differentiable coordinate extraction via soft-argmax.
    
    CHANGE: Works with raw logits (can be negative), no sigmoid applied first!
    """
    batch_size = logits.size(0)
    device = logits.device
    h, w = logits.shape[2], logits.shape[3]
    
    # FIX: Resize mask if shape mismatch
    if building_mask is not None:
        if building_mask.shape[2:] != logits.shape[2:]:
            building_mask = F.interpolate(building_mask.float(), size=(h, w), mode='nearest').bool()
        
        logits_masked = logits.clone()
        logits_masked[building_mask] = -1e9
    else:
        logits_masked = logits
    
    # Apply temperature and softmax
    logits_temp = logits_masked / temperature
    flat_logits = logits_temp.view(batch_size, -1)
    probs = F.softmax(flat_logits, dim=1)
    probs = probs.view_as(logits)
    
    # Create coordinate grids
    x_coords = torch.arange(w, device=device).float().view(1, 1, 1, w)
    y_coords = torch.arange(h, device=device).float().view(1, 1, h, 1)
    
    # Scale to image size
    if h != img_size or w != img_size:
        scale_x = img_size / w
        scale_y = img_size / h
        x_coords = x_coords * scale_x
        y_coords = y_coords * scale_y
    
    # Compute expected coordinates
    x_mean = (probs * x_coords).sum(dim=[1, 2, 3])
    y_mean = (probs * y_coords).sum(dim=[1, 2, 3])
    
    return y_mean, x_mean

def center_of_mass(output, building_mask=None, img_size=256):
    """
    Center of mass coordinate extraction - LocUNet style!
    
    CRITICAL CHANGE: Works directly with raw network output (LeakyReLU),
    NO sigmoid applied! This matches LocUNet's get_centers_of_mass().
    """
    batch_size = output.size(0)
    device = output.device
    h, w = output.shape[2], output.shape[3]
    
    # FIX: Resize mask if shape mismatch
    if building_mask is not None:
        if building_mask.shape[2:] != output.shape[2:]:
            building_mask = F.interpolate(building_mask.float(), size=(h, w), mode='nearest').bool()
        
        output_masked = output.clone()
        output_masked[building_mask] = 0  # Zero out building pixels
    else:
        output_masked = output
    
    # Normalize directly (like LocUNet) - no sigmoid!
    # Add small epsilon to avoid division by zero
    mass = output_masked.sum(dim=[2, 3], keepdim=True)
    mass = torch.clamp(mass, min=1e-7)
    probs = output_masked / mass
    
    # Create coordinate grids
    x_coords = torch.arange(w, device=device).float().view(1, 1, 1, w)
    y_coords = torch.arange(h, device=device).float().view(1, 1, h, 1)
    
    # Scale to image size
    if h != img_size or w != img_size:
        scale_x = img_size / w
        scale_y = img_size / h
        x_coords = x_coords * scale_x
        y_coords = y_coords * scale_y
    
    # Compute center of mass
    x_mean = (probs * x_coords).sum(dim=[2, 3])
    y_mean = (probs * y_coords).sum(dim=[2, 3])
    
    # Squeeze channel dimension
    x_mean = x_mean.squeeze(1)
    y_mean = y_mean.squeeze(1)
    
    return y_mean, x_mean

def hard_argmax(logits, building_mask=None, img_size=256):
    """
    Hard argmax coordinate extraction - finds pixel with maximum value.
    Non-differentiable but exact.
    
    Args:
        logits: (B, 1, H, W) heatmap
        building_mask: (B, 1, H, W) boolean mask (True = building pixel to mask out)
        img_size: Target image size for coordinate scaling
    
    Returns:
        y_coords: (B,) y coordinates
        x_coords: (B,) x coordinates
    """
    batch_size = logits.size(0)
    device = logits.device
    h, w = logits.shape[2], logits.shape[3]
    
    # Apply building mask if provided
    if building_mask is not None:
        if building_mask.shape[2] != logits.shape[2]:
            building_mask = F.interpolate(building_mask.float(), size=(h, w), mode='nearest').bool()
        logits_masked = logits.clone()
        logits_masked[building_mask] = -1e9  # Set building pixels to very negative
    else:
        logits_masked = logits
    
    # Flatten spatial dimensions
    flat_logits = logits_masked.view(batch_size, -1)  # (B, H*W)
    
    # Find argmax indices
    max_indices = torch.argmax(flat_logits, dim=1)  # (B,)
    
    # Convert flat indices to 2D coordinates
    y_indices = max_indices // w  # Row index
    x_indices = max_indices % w   # Column index
    
    # Scale to image size if needed
    if h != img_size or w != img_size:
        scale_x = img_size / w
        scale_y = img_size / h
        x_coords = x_indices.float() * scale_x
        y_coords = y_indices.float() * scale_y
    else:
        x_coords = x_indices.float()
        y_coords = y_indices.float()
    
    return y_coords, x_coords

def conv_block(in_ch, out_ch):
    """
    Standard conv block with LocUNet-style improvements:
    - Uses LeakyReLU instead of ReLU
    - Conv3x3 -> BN -> LeakyReLU -> Conv3x3 -> BN -> LeakyReLU
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),  # Changed from ReLU to LeakyReLU!
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True)   # Changed from ReLU to LeakyReLU!
    )

class TxLocatorDeepXL_150(nn.Module):
    """
    DeepXL for 160×160: 6 levels, 2×2 bottleneck, ~50M params
    160→80→40→20→10→5→2 (spatial)
    64→128→256→384→512→640→768 (channels)
    """
    def __init__(self, coord_method='soft_argmax', temperature=1.0, 
                 use_masking=True, img_size=150):
        super().__init__()
        self.coord_method = coord_method
        self.temperature = temperature
        self.use_masking = use_masking
        self.img_size = img_size
        
        # Encoder (6 levels)
        self.enc1 = conv_block(1, 64)
        self.pool1 = nn.AvgPool2d(2)
        self.enc2 = conv_block(64, 128)
        self.pool2 = nn.AvgPool2d(2)
        self.enc3 = conv_block(128, 256)
        self.pool3 = nn.AvgPool2d(2)
        self.enc4 = conv_block(256, 384)
        self.pool4 = nn.AvgPool2d(2)
        self.enc5 = conv_block(384, 512)
        self.pool5 = nn.AvgPool2d(2)
        self.enc6 = conv_block(512, 640)
        self.pool6 = nn.AvgPool2d(2)
        
        # Bottleneck
        self.bottleneck = conv_block(640, 768)
        
        # Decoder (6 levels)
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
        
        self.final = nn.Conv2d(64, 1, 1)

        with torch.no_grad():
            fan_in = self.final.weight.shape[1]  # No [0] needed!
            std = 10.0 / np.sqrt(fan_in)
            self.final.weight.normal_(0, std)
            self.final.bias.uniform_(-5.0, 5.0)

#         self.final = nn.Sequential(nn.Conv2d(64, 1, 1), nn.LeakyReLU(0.2, inplace=True))
    
#         with torch.no_grad():
#             fan_in = self.final[0].weight.shape[1]
#             std = 1.0 / np.sqrt(fan_in)  # Proper scaling
#             self.final[0].weight.normal_(0, std)
#             self.final[0].bias.uniform_(-1.0, 1.0)  # Random, not constant!
    
    def forward(self, x):
        input_h, input_w = x.size(2), x.size(3)
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        e5 = self.enc5(self.pool4(e4))
        e6 = self.enc6(self.pool5(e5))
        b = self.bottleneck(self.pool6(e6))
        
        # Decoder with skip connections
        d6 = self.up6(b)
        if d6.shape[2:] != e6.shape[2:]:
            e6 = center_crop_to_match(e6, d6.shape[2:])
        d6 = self.dec6(torch.cat([d6, e6], dim=1))
        
        d5 = self.up5(d6)
        if d5.shape[2:] != e5.shape[2:]:
            e5 = center_crop_to_match(e5, d5.shape[2:])
        d5 = self.dec5(torch.cat([d5, e5], dim=1))
        
        d4 = self.up4(d5)
        if d4.shape[2:] != e4.shape[2:]:
            e4 = center_crop_to_match(e4, d4.shape[2:])
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        
        d3 = self.up3(d4)
        if d3.shape[2:] != e3.shape[2:]:
            e3 = center_crop_to_match(e3, d3.shape[2:])
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        
        d2 = self.up2(d3)
        if d2.shape[2:] != e2.shape[2:]:
            e2 = center_crop_to_match(e2, d2.shape[2:])
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        
        d1 = self.up1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            e1 = center_crop_to_match(e1, d1.shape[2:])
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        
        logits = self.final(d1)
        if logits.size(2) != input_h or logits.size(3) != input_w:
            logits = F.interpolate(logits, size=(input_h, input_w), 
                             mode='bilinear', align_corners=False)
        building_mask = (x[:, :1] > 0.1) if self.use_masking else None
        
        if self.coord_method == 'soft_argmax':
            y, x_coord = soft_argmax(logits, building_mask, self.temperature, self.img_size)
        elif self.coord_method == 'hard_argmax':
            y, x_coord = hard_argmax(logits, building_mask, self.img_size)
        else:  # center_of_mass
            y, x_coord = center_of_mass(logits, building_mask, self.img_size)
        coords = torch.stack([y, x_coord], dim=1)
        

        return logits, coords

def convrelu_DCsingle(in_channels, out_channels, kernel=3, padding=1):
    """Conv + BatchNorm + ReLU"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

def convreluT_DCsingle(in_channels, out_channels, output_padding=0):
    """ConvTranspose + BatchNorm + ReLU"""
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2,
                          padding=0, output_padding=output_padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class AOTBlock_DCsingle(nn.Module):
    """AOT Block with enhanced dilations and BatchNorm"""
    def __init__(self, dim, rates=[2, 4, 8, 16]):
        super(AOTBlock_DCsingle, self).__init__()
        self.rates = rates

        self.blocks = nn.ModuleList()
        for i, rate in enumerate(rates):
            self.blocks.append(nn.Sequential(
                nn.ReflectionPad2d(rate),
                nn.Conv2d(dim, dim // 4, kernel_size=3, padding=0, dilation=rate),
                nn.BatchNorm2d(dim // 4),
                nn.ReLU(inplace=True)
            ))

        self.fuse = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )

        self.gate = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, padding=0),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        outs = [block(x) for block in self.blocks]
        feat = torch.cat(outs, dim=1)
        feat = self.fuse(feat)
        gate = self.gate(feat)
        feat = feat * gate
        return x + feat

class TxLocator_DCNet_Single_150(nn.Module):
    """Single UNet DCNet for 150×150 - FULLY FIXED"""
    def __init__(self, coord_method='soft_argmax', temperature=1.0,
                 use_masking=True, img_size=150):
        super().__init__()
        self.coord_method = coord_method
        self.temperature = temperature
        self.use_masking = use_masking
        self.img_size = img_size

        # Encoder: 1 → 64 → 128 → 256 → 512
        self.conv0 = convrelu_DCsingle(1, 64)
        self.aot0 = AOTBlock_DCsingle(64, rates=[2, 4, 8, 16])
        self.pool0 = nn.MaxPool2d(2, stride=2)

        self.conv1 = convrelu_DCsingle(64, 128)
        self.aot1 = AOTBlock_DCsingle(128, rates=[2, 4, 8, 16])
        self.pool1 = nn.MaxPool2d(2, stride=2)

        self.conv2 = convrelu_DCsingle(128, 256)
        self.aot2 = AOTBlock_DCsingle(256, rates=[2, 4, 8, 16])
        self.pool2 = nn.MaxPool2d(2, stride=2)

        self.conv3 = convrelu_DCsingle(256, 512)
        self.aot3 = AOTBlock_DCsingle(512, rates=[2, 4, 8, 16])
        self.pool3 = nn.MaxPool2d(2, stride=2)

        # Decoder - FIXED channel counts!
        # Level 0: 9→18, concat with e3(512)
        self.up_conv0 = convreluT_DCsingle(512, 256, output_padding=0)
        self.dec0 = convrelu_DCsingle(256 + 512, 256)  # FIXED: 768 → 256

        # Level 1: 18→37, concat with e2(256)
        self.up_conv1 = convreluT_DCsingle(256, 128, output_padding=1)
        self.dec1 = convrelu_DCsingle(128 + 256, 128)  # FIXED: 384 → 128

        # Level 2: 37→75, concat with e1(128)
        self.up_conv2 = convreluT_DCsingle(128, 64, output_padding=1)
        self.dec2 = convrelu_DCsingle(64 + 128, 64)  # FIXED: 192 → 64

        # Level 3: 75→150, concat with e0(64)
        self.up_conv3 = convreluT_DCsingle(64, 64, output_padding=0)
        self.dec3 = convrelu_DCsingle(64 + 64, 64)  # FIXED: 128 → 64

        self.final = nn.Conv2d(64, 1, kernel_size=1)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Encoder
        e0 = self.conv0(x)
        e0 = self.aot0(e0)
        e0_pooled = self.pool0(e0)  # 150→75

        e1 = self.conv1(e0_pooled)
        e1 = self.aot1(e1)
        e1_pooled = self.pool1(e1)  # 75→37

        e2 = self.conv2(e1_pooled)
        e2 = self.aot2(e2)
        e2_pooled = self.pool2(e2)  # 37→18

        e3 = self.conv3(e2_pooled)
        e3 = self.aot3(e3)
        e3_pooled = self.pool3(e3)  # 18→9

        # Decoder with skip connections
        d0 = self.up_conv0(e3_pooled)  # 9→18, 512→256
        d0 = torch.cat([d0, e3], dim=1)  # 256 + 512 = 768
        d0 = self.dec0(d0)  # 768→256

        d1 = self.up_conv1(d0)  # 18→37, 256→128
        d1 = torch.cat([d1, e2], dim=1)  # 128 + 256 = 384
        d1 = self.dec1(d1)  # 384→128

        d2 = self.up_conv2(d1)  # 37→75, 128→64
        d2 = torch.cat([d2, e1], dim=1)  # 64 + 128 = 192
        d2 = self.dec2(d2)  # 192→64

        d3 = self.up_conv3(d2)  # 75→150, 64→64
        d3 = torch.cat([d3, e0], dim=1)  # 64 + 64 = 128
        d3 = self.dec3(d3)  # 128→64

        heatmap = self.final(d3)

        # Coordinate extraction
        building_mask = (x[:, :1] > 0.1) if self.use_masking else None
        if self.coord_method == 'soft_argmax':
            y, x_coord = soft_argmax(heatmap, building_mask, self.temperature, self.img_size)
        elif self.coord_method == 'hard_argmax':
            y, x_coord = hard_argmax(heatmap, building_mask, self.img_size)
        else:
            y, x_coord = center_of_mass(heatmap, building_mask, self.img_size)
        coords = torch.stack([y, x_coord], dim=1)

        return heatmap, coords


def create_model_deep(arch='deepxl_150', coord_method='soft_argmax', 
                      temperature=1.0, use_masking=True, img_size=256):
    """
    Factory function to create deep models.
    
    Args:
        arch: Model architecture name
        coord_method: 'soft_argmax' or 'center_of_mass'
        temperature: Temperature for soft-argmax
        use_masking: Mask building pixels
        img_size: Image size (150 for the center crop)
    
    Returns:
        model: PyTorch model
    """
    arch = arch.lower()
    
    models = {
        'deepxl_150': TxLocatorDeepXL_150,          # TwinField, SumField, ObjField
        'dcnet_150': TxLocator_DCNet_Single_150,    # Fixed-1Tx heatmap and score map models, value networks
    }
    
    if arch not in models:
        raise ValueError(f"Unknown architecture: {arch}. Choose from {list(models.keys())}")
    
    model = models[arch](
        coord_method=coord_method,
        temperature=temperature,
        use_masking=use_masking,
        img_size=img_size
    )
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] {arch.upper()} created (img_size={img_size}):")
    print(f"  Parameters: {n_params:,}")
    print(f"  Method: {coord_method}")
    print(f"  Masking: {use_masking}")
    print(f"  Temperature: {temperature}")
    
    return model


class ValueDCNet(TxLocator_DCNet_Single_150):
    """Value network of ValueField: DC-Net with the city map as input and a sigmoid output
    (outputs=1: one objective; outputs=4: one channel per Joint-2Tx objective)."""
    def __init__(self, outputs=4):
        super().__init__()
        self.final = nn.Conv2d(64, outputs, kernel_size=1)
        nn.init.kaiming_normal_(self.final.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.final.bias)

    def forward(self, x):
        e0 = self.conv0(x)
        e0 = self.aot0(e0)
        e0_pooled = self.pool0(e0)
        e1 = self.conv1(e0_pooled)
        e1 = self.aot1(e1)
        e1_pooled = self.pool1(e1)
        e2 = self.conv2(e1_pooled)
        e2 = self.aot2(e2)
        e2_pooled = self.pool2(e2)
        e3 = self.conv3(e2_pooled)
        e3 = self.aot3(e3)
        e3_pooled = self.pool3(e3)
        d0 = self.up_conv0(e3_pooled)
        d0 = torch.cat([d0, e3], dim=1)
        d0 = self.dec0(d0)
        d1 = self.up_conv1(d0)
        d1 = torch.cat([d1, e2], dim=1)
        d1 = self.dec1(d1)
        d2 = self.up_conv2(d1)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2)
        d3 = self.up_conv3(d2)
        d3 = torch.cat([d3, e0], dim=1)
        d3 = self.dec3(d3)
        heatmap = self.final(d3)
        return torch.sigmoid(heatmap)
