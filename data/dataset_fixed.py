"""
Fixed-1Tx dataset: place Tx2 given the city map and the radio map of Tx1.

Input:  2 channels, city map and Tx1 radio map
Target: Tx2 radio map (heatmap models) or Tx2 score map (score map models)

The same class serves the -88 dBm SNR-Cov partner model of ValueField (metric_name 'constr_cov_gc-88.0'):
its Tx1 is the anchor of value-map row 0, its Tx1 radio map the anchor field, and its score map the row.

Usage:
    from data.release import Release
    rel = Release('RadioMapSeerDeployment2Tx', 'buildings')
    train_ids, val_ids, test_ids = rel.split_ids('shuffled')
    dataset = FixedTx1Dataset(train_ids, rel, metric_name='sinr_sum_N-84.0', target_type='scoremap', augment=True)
"""
import os
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from data.release import PARTNER_METRIC


class FixedTx1Dataset(Dataset):
    """
    Returns:
        input_tensor:  [2, H, W]  - ch0: city map, ch1: Tx1 radio map
        tx2_coords:    [2]        - reference Tx2 site (y, x) in crop space
        target_tensor: [1, H, W]  - Tx2 radio map or score map
        building_id:   str
    """

    def __init__(self, building_ids, release, metric_name="constr_cov_gc-84.0",
                 target_type="scoremap", augment=False, use_center=True):
        """
        Args:
            building_ids: list of map ids (ints or strings)
            release:      data.release.Release
            metric_name:  objective (generator name), e.g. 'constr_cov_gc-84.0', 'sinr_sum_N-84.0',
                          or 'constr_cov_gc-88.0' for the -88 dBm partner data
            target_type:  'scoremap' - 16-bit score map, rescaled to [0, 1] and stored with 8 bits
                          'tx2_PL'   - 8-bit radio map of the reference Tx2 site
            augment:      the eight symmetries of the square (rotations and a flip)
            use_center:   crop to the central 150x150 region
        """
        self.release = release
        self.metric_name = metric_name
        self.target_type = target_type
        self.augment = augment
        self.use_center = use_center
        self.crop_offset = 53 if use_center else 0
        self.img_size = 150 if use_center else 256
        self.partner = metric_name == PARTNER_METRIC
        if target_type not in ('scoremap', 'tx2_PL'):
            raise ValueError(f"Unknown target_type: {target_type}")
        if self.partner and target_type != 'scoremap':
            raise ValueError("the partner data have score maps only")

        # Maps with every file. The partner data have no score map for a constant row.
        self.valid_ids = []
        missing_count = 0
        for bld_id in building_ids:
            bld_id_str = str(bld_id)
            ok = os.path.exists(self.release.building_path(bld_id_str)) and os.path.exists(self._tx1_path(bld_id_str))
            if ok and self.partner:
                ok = not self.release.partner_constant(bld_id_str)
            elif ok:
                ok = os.path.exists(self._target_path(bld_id_str))
            if ok:
                self.valid_ids.append(bld_id_str)
            else:
                missing_count += 1
        print(f"[FixedTx1Dataset] {len(self.valid_ids)} maps ({missing_count} without all files"
              f"{' or with a constant row' if self.partner else ''})", flush=True)
        print(f"[FixedTx1Dataset] Metric: {metric_name}", flush=True)
        print(f"[FixedTx1Dataset] Target: {target_type}", flush=True)
        print(f"[FixedTx1Dataset] Mode: {'Center 150x150 crop' if use_center else 'Full 256x256'}",
              flush=True)
        if self.augment:
            print(f"[FixedTx1Dataset] Augmentation: ENABLED (8x D4 group)", flush=True)

    def _tx1_path(self, building_id):
        if self.partner:
            return self.release.anchor_field_path(building_id, 0)
        return self.release.fixed_tx1_path(building_id)

    def _target_path(self, building_id):
        suffix = '_scoremap.png' if self.target_type == 'scoremap' else '_tx2_PL.png'
        return os.path.join(self.release.fixed_dir(self.metric_name), f"{building_id}{suffix}")

    def _apply_augmentation(self, *images_and_coords):
        """
        Apply D4 augmentation consistently to all images and one coordinate pair.

        Args:
            *images_and_coords: PIL images followed by a single np.array coords [y, x]
                                Last argument is always coords.

        Returns:
            Augmented images (as PIL) and coords (as np.array).
        """
        images = list(images_and_coords[:-1])
        coords = images_and_coords[-1].copy()
        max_coord = self.img_size - 1

        angle = random.choice([0, 90, 180, 270])
        if angle == 90:
            images = [TF.rotate(img, 90) for img in images]
            coords = np.array([coords[1], max_coord - coords[0]], dtype=np.float32)
        elif angle == 180:
            images = [TF.rotate(img, 180) for img in images]
            coords = np.array([max_coord - coords[0], max_coord - coords[1]], dtype=np.float32)
        elif angle == 270:
            images = [TF.rotate(img, 270) for img in images]
            coords = np.array([max_coord - coords[1], coords[0]], dtype=np.float32)

        if random.random() > 0.5:
            images = [TF.hflip(img) for img in images]
            coords = np.array([coords[0], max_coord - coords[1]], dtype=np.float32)

        return (*images, coords)

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        building_id = self.valid_ids[idx]

        # -- City map (256x256, 8-bit) --
        building_img = Image.open(self.release.building_path(building_id)).convert('L')

        # -- Tx1 radio map (256x256, 8-bit) --
        tx1_img = Image.open(self._tx1_path(building_id)).convert('L')

        # -- Reference Tx2 site and score-map range (the search's meta file, as a table row) --
        meta = self.release.landscape_meta(building_id, self.metric_name)
        # Coordinates are in 256x256 space (full image, within 150x150 center)
        tx2_coords = np.array([meta['best_tx2_y'], meta['best_tx2_x']], dtype=np.float32)

        # -- Target --
        if self.target_type == 'scoremap':
            # 16-bit codes -> [0, 1] float, then rescale using meta
            target_arr = self.release.landscape(building_id, self.metric_name).astype(np.float32) / 65535.0
            score_min = meta['score_min']
            score_max = meta['score_max']
            # Denormalize: pixel [0,1] -> original score range
            target_arr = target_arr * (score_max - score_min) + score_min
            # Re-normalize to [0, 1] using global range
            if score_max > score_min:
                target_arr = (target_arr - score_min) / (score_max - score_min)
            # Round-trip through uint8 (as the single-transmitter score maps)
            target_img = Image.fromarray((target_arr * 255).astype(np.uint8), mode='L')
        else:
            # 8-bit PNG (tx2_PL)
            target_img = Image.open(self._target_path(building_id)).convert('L')

        # -- Center crop all maps (256x256 -> 150x150) --
        if self.use_center:
            building_img = building_img.crop((53, 53, 203, 203))
            tx1_img = tx1_img.crop((53, 53, 203, 203))
            target_img = target_img.crop((53, 53, 203, 203))
            tx2_coords = tx2_coords - self.crop_offset

        # -- D4 augmentation (applied consistently to all 3 images + coords) --
        if self.augment:
            building_img, tx1_img, target_img, tx2_coords = self._apply_augmentation(
                building_img, tx1_img, target_img, tx2_coords)

        # -- Convert to tensors --
        to_tensor = transforms.ToTensor()
        building_tensor = to_tensor(building_img)    # [1, H, W], float32 [0,1]
        tx1_tensor = to_tensor(tx1_img)              # [1, H, W], float32 [0,1]
        target_tensor = to_tensor(target_img)        # [1, H, W], float32 [0,1]

        # Stack city map + Tx1 as 2-channel input
        input_tensor = torch.cat([building_tensor, tx1_tensor], dim=0)  # [2, H, W]
        tx2_coords_tensor = torch.from_numpy(tx2_coords)

        return input_tensor, tx2_coords_tensor, target_tensor, building_id


def get_fixed_tx1_splits(release, max_building_id=59999):
    """Training, validation and test ids in the order of the paper's Fixed-1Tx runs (seed-42 permutation)."""
    train_ids, val_ids, test_ids = release.split_ids('shuffled', max_building_id=max_building_id)
    print(f"[Splits] Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}", flush=True)
    return train_ids, val_ids, test_ids
