"""Value networks of ValueField: cached city maps and value-map targets V/J* (Section 6.5 of the paper).

dense_targets, augment and CachedMaps are those of the paper's runs; read_building reads the city map of the
release, and prepare_cache() writes the cache of the paper's runs from the release value maps.
"""
import json
import os

import numpy as np
from PIL import Image


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with open(path) as f:
        return json.load(f)


def read_building(release, city):
    path = release.building_path(city)
    with Image.open(path) as image:
        pixels = np.asarray(image)
    require(pixels.shape == (256, 256) and pixels.dtype == np.uint8,
            'Expected original 256x256 uint8 building map: ' + str(path))
    return pixels


def dense_targets(pixels, labels):
    crop = pixels[53:203, 53:203]
    mask = crop.astype(np.float32) / 255. < .5
    cand = np.argwhere(mask) + 53
    require(np.array_equal(cand, labels['cand_yx']), 'Building mask/candidate order mismatch.')
    v = labels['V'].astype(np.float32)
    q = labels['ref_score'].astype(np.float32)
    require(v.shape == (4, len(cand)) and q.shape == (4,), 'Unexpected V/Q* shape.')
    require(np.isfinite(v).all() and np.isfinite(q).all() and (v >= 0).all() and (q >= 0).all(),
            'Invalid V or Q*.')
    require((v <= q[:, None] + 1e-6 * np.abs(q[:, None])).all(), 'V exceeds Q*.')
    p = labels['P']
    require(p.shape == v.shape and ((p >= 0) & (p < len(cand))).all(), 'Invalid partner indices.')
    require((p != np.arange(len(cand))[None]).all(), 'Self partner in labels.')
    targets = np.zeros((4, 150, 150), np.float32)
    for m in range(4):
        if q[m] == 0:
            require((v[m] == 0).all(), 'Zero Q* with nonzero V.')
            normalized = v[m]  # explicit all-zero regression target
        else:
            normalized = v[m] / q[m]  # no clipping of stored values
        targets[m, mask] = normalized
    return crop, targets, int((q == 0).sum())


def augment(x, y, mask, rotation, flip):
    x, y, mask = [np.rot90(a, rotation, axes=(-2, -1)) for a in (x, y, mask)]
    if flip:
        x, y, mask = [np.flip(a, axis=-1) for a in (x, y, mask)]
    return tuple(np.ascontiguousarray(a) for a in (x, y, mask))


class CachedMaps:
    """The pilot's CachedMaps, with a choice of target channels (all four objectives or one)."""
    def __init__(self, run, split, channels, training=False):
        self.ids = read(os.path.join(run, 'ids.json'))[split]
        self.images = np.load(os.path.join(run, 'cache', split + '_images.npy'), mmap_mode='r')
        self.targets = np.load(os.path.join(run, 'cache', split + '_targets.npy'), mmap_mode='r')
        self.channels = list(channels)
        self.training = training

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        import torch
        x = np.array(self.images[index], dtype=np.float32)[None] / 255.
        y = np.array(self.targets[index, self.channels])
        mask = x < .5
        if self.training:
            x, y, mask = augment(x, y, mask, int(np.random.randint(4)), bool(np.random.randint(2)))
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)


def prepare_cache(release, run):
    """The training and validation cache of the paper's value networks: per map the 150x150 crop of the city map
    (uint8) and the four targets V/J* (float32), maps in increasing id order (about 21 GB)."""
    train, val, _ = release.split_ids('sorted')
    ids = dict(train=sorted(int(c) for c in train), val=sorted(int(c) for c in val))
    os.makedirs(os.path.join(run, 'cache'), exist_ok=False)
    with open(os.path.join(run, 'ids.json'), 'w') as f:
        json.dump(ids, f)
    zero_maps = 0
    for split, cities in ids.items():
        n = len(cities)
        images = np.lib.format.open_memmap(os.path.join(run, 'cache', split + '_images.npy'), mode='w+',
                                           dtype=np.uint8, shape=(n, 150, 150))
        targets = np.lib.format.open_memmap(os.path.join(run, 'cache', split + '_targets.npy'), mode='w+',
                                            dtype=np.float32, shape=(n, 4, 150, 150))
        for i, city in enumerate(cities):
            labels = release.value_map(city)
            crop, target, zeros = dense_targets(read_building(release, city), labels)
            images[i] = crop
            targets[i] = target
            zero_maps += zeros
            if (i + 1) % 2000 == 0:
                print('%s: %d/%d maps' % (split, i + 1, n), flush=True)
        images.flush(); targets.flush()
        del images, targets
    return ids, zero_maps
