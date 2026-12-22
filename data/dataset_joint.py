"""
Joint-2Tx datasets: the city map as input and the reference pair of one objective as the target.

JointTxDataset (TwinField): the two radio maps of the reference pair, [tx1_PL, tx2_PL].
FieldDataset (SumField, ObjField): one map of the reference pair - the combined pathloss image (SumField) or
the SINR or capacity image (ObjField).

Files of the release (data/release.py):
  Joint2Tx/<objective>/<id>_tx1_PL.png, <id>_tx2_PL.png   radio maps of the reference pair (uint8 = f * 255)
  Joint2Tx/<objective>/<id>_combined_PL.png               combined pathloss image
  Joint2Tx/SINR-Cov|SINR-Sum/<id>_sinr.png, SINR-Cap/<id>_capacity.png
  Joint2Tx/reference_pairs.csv                             the reference pair (rank 0 of the search)
"""
import os
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor


def _augment_two_sites(img_size, *images_and_coords_pair):
    """
    Apply D4 augmentation consistently to all images and TWO coordinate pairs.

    Args:
        *images_and_coords_pair: PIL images followed by two np.array coords [y, x].
                                 Last two arguments are coords1 and coords2.

    Returns:
        Augmented images (as PIL) and both coords (as np.arrays).
    """
    images = list(images_and_coords_pair[:-2])
    coords1 = images_and_coords_pair[-2].copy()
    coords2 = images_and_coords_pair[-1].copy()
    max_coord = img_size - 1

    def rotate_coords(c, angle):
        if angle == 90:
            return np.array([c[1], max_coord - c[0]], dtype=np.float32)
        elif angle == 180:
            return np.array([max_coord - c[0], max_coord - c[1]], dtype=np.float32)
        elif angle == 270:
            return np.array([max_coord - c[1], c[0]], dtype=np.float32)
        return c

    def hflip_coords(c):
        return np.array([c[0], max_coord - c[1]], dtype=np.float32)

    angle = random.choice([0, 90, 180, 270])
    if angle != 0:
        images = [TF.rotate(img, angle) for img in images]
        coords1 = rotate_coords(coords1, angle)
        coords2 = rotate_coords(coords2, angle)

    if random.random() > 0.5:
        images = [TF.hflip(img) for img in images]
        coords1 = hflip_coords(coords1)
        coords2 = hflip_coords(coords2)

    return (*images, coords1, coords2)


class JointTxDataset(Dataset):
    """
    Dataset for joint 2-Tx placement from city maps (TwinField).

    Returns:
        input_tensor:   [1, H, W] - city map
        gt_coords:      [2, 2] - [[tx1_y, tx1_x], [tx2_y, tx2_x]] in crop space
        target_tensor:  [2, H, W] - [tx1_PL, tx2_PL]
        building_id:    str
    """

    def __init__(self, building_ids, release, metric_name='constr_cov_gc0.2', augment=True, use_center=True):
        self.release = release
        self.metric_name = metric_name
        self.metric_dir = release.joint_dir(metric_name)
        self.augment = augment
        self.use_center = use_center
        self.img_size = 150 if use_center else 256
        self.crop_offset = 53 if use_center else 0
        self.to_tensor = ToTensor()

        self.valid_ids = []
        for bld_id in building_ids:
            bld_str = str(bld_id)
            if (os.path.exists(release.building_path(bld_str))
                    and os.path.exists(os.path.join(self.metric_dir, f"{bld_str}_tx1_PL.png"))
                    and os.path.exists(os.path.join(self.metric_dir, f"{bld_str}_tx2_PL.png"))
                    and release.has_reference_pair(bld_str, metric_name)):
                self.valid_ids.append(bld_str)

        print(f"[JointTxDataset] Loaded {len(self.valid_ids)} valid buildings", flush=True)
        print(f"[JointTxDataset] Metric: {metric_name}", flush=True)
        print(f"[JointTxDataset] Mode: {'Center 150x150 crop' if use_center else 'Full 256x256'}",
              flush=True)
        print(f"[JointTxDataset] Augmentation: {'ENABLED' if augment else 'disabled'}", flush=True)

    def _apply_augmentation(self, *images_and_coords_pair):
        return _augment_two_sites(self.img_size, *images_and_coords_pair)

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        building_id = self.valid_ids[idx]

        # -- City map (256x256, 8-bit) --
        building_img = Image.open(self.release.building_path(building_id)).convert('L')

        # -- Target radio maps (256x256, uint8 = f_hat * 255) --
        tx1_img = Image.open(os.path.join(self.metric_dir, f"{building_id}_tx1_PL.png")).convert('L')
        tx2_img = Image.open(os.path.join(self.metric_dir, f"{building_id}_tx2_PL.png")).convert('L')

        # -- Reference pair (256x256 space) --
        tx1_coords, tx2_coords = self.release.reference_pair(building_id, self.metric_name)

        # -- Center crop --
        if self.use_center:
            building_img = building_img.crop((53, 53, 203, 203))
            tx1_img = tx1_img.crop((53, 53, 203, 203))
            tx2_img = tx2_img.crop((53, 53, 203, 203))
            tx1_coords = tx1_coords - self.crop_offset
            tx2_coords = tx2_coords - self.crop_offset

        # -- D4 augmentation --
        if self.augment:
            building_img, tx1_img, tx2_img, tx1_coords, tx2_coords = \
                self._apply_augmentation(building_img, tx1_img, tx2_img, tx1_coords, tx2_coords)

        # -- To tensors --
        input_tensor = self.to_tensor(building_img)       # [1, H, W]
        tx1_tensor = self.to_tensor(tx1_img)              # [1, H, W]
        tx2_tensor = self.to_tensor(tx2_img)              # [1, H, W]
        target_tensor = torch.cat([tx1_tensor, tx2_tensor], dim=0)  # [2, H, W]

        gt_coords = torch.stack([
            torch.from_numpy(tx1_coords),
            torch.from_numpy(tx2_coords),
        ])  # [2, 2]

        return input_tensor, gt_coords, target_tensor, building_id


# Valid field_target x metric combinations (SumField: combined_PL; ObjField: sinr, capacity)
VALID_FIELD_TARGETS = {
    'combined_PL': [
        'constr_cov_gc0.2',
        'sinr_cov_N-84.0_G0.0',
        'sinr_sum_N-84.0',
        'cap_sinr_N-84.0',
    ],
    'sinr': [
        'sinr_cov_N-84.0_G0.0',
        'sinr_sum_N-84.0',
    ],
    'capacity': [
        'cap_sinr_N-84.0',
    ],
}

FIELD_TARGET_FILES = {
    'combined_PL': '{id}_combined_PL.png',
    'sinr':        '{id}_sinr.png',
    'capacity':    '{id}_capacity.png',
}


class FieldDataset(Dataset):
    """
    Dataset for SumField (field_target 'combined_PL') and ObjField ('sinr', 'capacity').

    Returns:
        input_tensor:   [1, H, W] - city map
        gt_coords:      [2, 2] - [[tx1_y, tx1_x], [tx2_y, tx2_x]] in crop space
        field_target:   [1, H, W] - combined_PL / sinr / capacity image of the reference pair
        building_id:    str
    """

    def __init__(self, building_ids, release, metric_name='constr_cov_gc0.2', field_target='combined_PL',
                 augment=True, use_center=True):
        self.release = release
        self.metric_name = metric_name
        self.field_target = field_target
        self.metric_dir = release.joint_dir(metric_name)
        self.augment = augment
        self.use_center = use_center
        self.img_size = 150 if use_center else 256
        self.crop_offset = 53 if use_center else 0
        self.to_tensor = ToTensor()

        if field_target not in VALID_FIELD_TARGETS:
            raise ValueError(
                f"Unknown field_target '{field_target}'. "
                f"Valid: {list(VALID_FIELD_TARGETS.keys())}")
        if metric_name not in VALID_FIELD_TARGETS[field_target]:
            raise ValueError(
                f"field_target '{field_target}' not available for metric "
                f"'{metric_name}'. Valid metrics for '{field_target}': "
                f"{VALID_FIELD_TARGETS[field_target]}")
        self.field_filename_template = FIELD_TARGET_FILES[field_target]

        # building_ids come from get_field_splits(), which checks the files
        self.valid_ids = [str(bld_id) for bld_id in building_ids]

        print(f"[FieldDataset] {len(self.valid_ids)} buildings", flush=True)
        print(f"[FieldDataset] Metric: {metric_name}", flush=True)
        print(f"[FieldDataset] Field target: {field_target} ({self.field_filename_template})", flush=True)
        print(f"[FieldDataset] Mode: {'Center 150x150 crop' if use_center else 'Full 256x256'}", flush=True)
        print(f"[FieldDataset] Augmentation: {'ENABLED' if augment else 'disabled'}", flush=True)

    def _apply_augmentation(self, *images_and_coords_pair):
        return _augment_two_sites(self.img_size, *images_and_coords_pair)

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self, idx):
        building_id = self.valid_ids[idx]

        building_img = Image.open(self.release.building_path(building_id)).convert('L')
        field_path = os.path.join(self.metric_dir, self.field_filename_template.format(id=building_id))
        field_img = Image.open(field_path).convert('L')
        tx1_coords, tx2_coords = self.release.reference_pair(building_id, self.metric_name)

        # Center crop
        if self.use_center:
            building_img = building_img.crop((53, 53, 203, 203))
            field_img = field_img.crop((53, 53, 203, 203))
            tx1_coords = tx1_coords - self.crop_offset
            tx2_coords = tx2_coords - self.crop_offset

        # D4 augmentation
        if self.augment:
            building_img, field_img, tx1_coords, tx2_coords = \
                self._apply_augmentation(building_img, field_img, tx1_coords, tx2_coords)

        # To tensors
        input_tensor = self.to_tensor(building_img)
        field_tensor = self.to_tensor(field_img)
        gt_coords = torch.stack([
            torch.from_numpy(tx1_coords),
            torch.from_numpy(tx2_coords),
        ])

        return input_tensor, gt_coords, field_tensor, building_id


def get_joint_tx_splits(release, metric_name, max_building_id=59999):
    """Training, validation and test ids (sorted) of the maps with complete data."""
    d = release.joint_dir(metric_name)
    parts = release.split_ids('sorted', max_building_id=max_building_id)
    out = []
    for part in parts:
        out.append([c for c in part if os.path.exists(release.building_path(c))
                    and os.path.exists(os.path.join(d, f"{c}_tx1_PL.png"))
                    and release.has_reference_pair(c, metric_name)])
    print(f"[Splits] Train: {len(out[0])}, Val: {len(out[1])}, Test: {len(out[2])}", flush=True)
    return tuple(out)


def get_field_splits(release, metric_name, field_target='combined_PL', max_building_id=59999):
    """As get_joint_tx_splits, for the files of FieldDataset."""
    if field_target not in FIELD_TARGET_FILES:
        raise ValueError(f"Unknown field_target '{field_target}'. Valid: {list(FIELD_TARGET_FILES.keys())}")
    d = release.joint_dir(metric_name)
    template = FIELD_TARGET_FILES[field_target]
    parts = release.split_ids('sorted', max_building_id=max_building_id)
    out = []
    for part in parts:
        out.append([c for c in part if os.path.exists(release.building_path(c))
                    and release.has_reference_pair(c, metric_name)
                    and os.path.exists(os.path.join(d, template.format(id=c)))])
    print(f"[Splits] Train: {len(out[0])}, Val: {len(out[1])}, Test: {len(out[2])}", flush=True)
    return tuple(out)
