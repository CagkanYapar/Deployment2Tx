"""TwinDiff: shared data, noising, sampling, decoding and scoring of direct two-field diffusion (Section 6.4).

Clean fields are the two individual uint8 PL images of the reference pair divided by 255.
All placement inputs, fields and coordinates use the 150x150 center crop.
Data come from the release (data/release.py).
"""
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRICS = ('constr_cov_gc0.2', 'sinr_cov_N-84.0_G0.0',
           'sinr_sum_N-84.0', 'cap_sinr_N-84.0')
RADIONET = Path('checkpoints/saipp_net.pt')
CROP = slice(53, 203)
SIZE = 150


def log(message):
    print(message, flush=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def seed_for(seed, city, sample, purpose='sample'):
    value = '{}|{}|{}|{}'.format(seed, city, sample, purpose).encode('utf-8')
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'little') % (2 ** 63 - 1)


def fixed_noise(city_ids, sample_index, seed, device):
    # CPU generators make the initial noise independent of GPU/batch chunking.
    tensors = []
    for city in city_ids:
        generator = torch.Generator().manual_seed(seed_for(seed, city, sample_index))
        tensors.append(torch.randn(2, SIZE, SIZE, generator=generator))
    return torch.stack(tensors).to(device)


def read_gray(path):
    with Image.open(path) as image:
        data = np.asarray(image.convert('L'), dtype=np.float32) / 255.0
    if data.shape != (256, 256):
        raise ValueError('{}: expected 256x256, got {}'.format(path, data.shape))
    return data


def augment_d4(building, fields, coords, rotations, flip):
    """Counterclockwise quarter turns then horizontal flip; coordinates are y,x."""
    building = np.rot90(building, rotations, axes=(-2, -1))
    fields = np.rot90(fields, rotations, axes=(-2, -1))
    coords = coords.copy()
    for _ in range(rotations):
        y, x = coords[:, 0].copy(), coords[:, 1].copy()
        coords[:, 0], coords[:, 1] = SIZE - 1 - x, y
    if flip:
        building = np.flip(building, axis=-1)
        fields = np.flip(fields, axis=-1)
        coords[:, 1] = SIZE - 1 - coords[:, 1]
    return building.copy(), fields.copy(), coords.copy()


def make_splits(release, metric, max_id=59999, seed=42):
    """The paper's split (seed-42 permutation of the map ids, 80/10/10, each part sorted as strings), restricted to
    the maps whose files are present."""
    if seed != 42:
        raise ValueError('the release split has seed 42')
    from data.dataset_joint import get_joint_tx_splits
    train, val, test = get_joint_tx_splits(release, metric, max_id)
    result = {'train': train, 'val': val, 'test': test}
    log('train/val/test = {}/{}/{}'.format(*(len(result[k]) for k in ('train', 'val', 'test'))))
    return result


class PairDataset(Dataset):
    def __init__(self, ids, release, metric, augment=False):
        self.ids = list(ids)
        self.release = release
        self.metric_dir = Path(release.joint_dir(metric))
        self.metric, self.augment = metric, augment
        self.coords_cache = {}

    def __len__(self):
        return len(self.ids)

    def coordinates(self, city):
        if city not in self.coords_cache:
            path = city                                    # for the messages below
            tx1, tx2 = self.release.reference_pair(city, self.metric)      # rank 0 of the search
            coords = np.asarray([[float(tx1[0]), float(tx1[1])],
                                 [float(tx2[0]), float(tx2[1])]], dtype=np.float32) - 53
            if not np.isfinite(coords).all() or not ((coords >= 0) & (coords < SIZE)).all():
                raise ValueError('{}: coordinates outside center crop: {}'.format(city, coords))
            if not np.array_equal(coords, np.rint(coords)):
                raise ValueError('{}: expected pixel coordinates'.format(city))
            if np.array_equal(coords[0], coords[1]):
                raise ValueError('{}: GT transmitters are coincident'.format(city))
            self.coords_cache[city] = coords
        return self.coords_cache[city].copy()

    def __getitem__(self, index):
        city = self.ids[index]
        building = read_gray(self.release.building_path(city))[CROP, CROP]
        fields = np.stack([read_gray(self.metric_dir / '{}_tx{}_PL.png'.format(city, tx))[CROP, CROP]
                           for tx in (1, 2)])
        coords = self.coordinates(city)
        if self.augment:
            building, fields, coords = augment_d4(
                building, fields, coords, random.randrange(4), random.random() < 0.5)
            if random.random() < 0.5:
                fields, coords = fields[::-1].copy(), coords[::-1].copy()
        return (torch.from_numpy(building.copy()).unsqueeze(0),
                torch.from_numpy(coords.copy()), torch.from_numpy(fields.copy()), city)


class Diffusion:
    def __init__(self, steps=1000, device='cpu'):
        if steps < 2:
            raise ValueError('Training diffusion steps must be at least 2.')
        self.steps = steps
        betas = torch.linspace(1e-4, 0.02, steps, dtype=torch.float64)
        self.alpha_bar = (1.0 - betas).cumprod(0).float().to(device)

    def coefficients(self, t):
        values = self.alpha_bar[t].reshape(-1, 1, 1, 1)
        return values.sqrt(), (1.0 - values).sqrt()

    def add_noise(self, clean, noise, t):
        a, s = self.coefficients(t)
        return a * clean + s * noise

    def loss(self, prediction, clean, noise, t, prediction_type, weighting='uniform', gamma=5.0):
        if prediction_type not in ('epsilon', 'x0'):
            raise ValueError('Unknown prediction type: {}'.format(prediction_type))
        target = noise if prediction_type == 'epsilon' else clean
        per_sample = (prediction - target).square().flatten(1).mean(1)
        ab = self.alpha_bar[t]
        snr = ab / (1.0 - ab)
        if weighting == 'uniform':
            weight = torch.ones_like(snr)
        elif weighting == 'equivalent-epsilon':
            weight = torch.ones_like(snr) if prediction_type == 'epsilon' else snr
        elif weighting == 'min-snr':
            weight = snr.clamp(max=gamma)
            if prediction_type == 'epsilon':
                weight = weight / snr
        else:
            raise ValueError('Unknown loss weighting: {}'.format(weighting))
        return (weight * per_sample).mean()

    def inference_times(self, count):
        if not 1 <= count <= self.steps:
            raise ValueError('Inference steps must be in [1, training steps].')
        return torch.linspace(self.steps - 1, 0, count).round().long().tolist()

    def ddim_step(self, prediction, t, next_t, sample, prediction_type, clip_clean=True):
        ab = self.alpha_bar[t]
        a, s = ab.sqrt(), (1.0 - ab).sqrt()
        clean = (sample - s * prediction) / a if prediction_type == 'epsilon' else prediction
        if clip_clean:
            clean = clean.clamp(0.0, 1.0)
        # The endpoint is CLEAN, not alpha_bar[0].
        if next_t == -1:
            return clean
        if not 0 <= next_t < t:
            raise ValueError('Reverse schedule must strictly decrease.')
        # Consistent epsilon after any clean-field clipping.
        eps = (sample - a * clean) / s
        ab_next = self.alpha_bar[next_t]
        return ab_next.sqrt() * clean + (1.0 - ab_next).sqrt() * eps


@torch.no_grad()
def sample_fields(model, building, metric, diffusion, prediction_type, noise,
                  inference_steps=50, clip_clean=True):
    model.eval()
    fields = noise.clone()
    times = diffusion.inference_times(inference_steps)
    for index, t in enumerate(times):
        next_t = times[index + 1] if index + 1 < len(times) else -1
        ts = torch.full((len(building),), t, dtype=torch.long, device=building.device)
        prediction = model(building, fields, ts, [metric] * len(building))
        fields = diffusion.ddim_step(prediction, t, next_t, fields, prediction_type, clip_clean)
    if not torch.isfinite(fields).all():
        raise FloatingPointError('Non-finite generated fields.')
    return fields


def decode_pairs(fields, building):
    """Maximize F1(p1)+F2(p2) over two distinct free pixels.

    Independent maxima are unchanged unless they coincide. On collision,
    compare the two possible second-best alternatives. No distance heuristic.
    """
    free = building[:, 0] < 0.5
    if (free.flatten(1).sum(1) < 2).any():
        raise ValueError('Each city must contain at least two free pixels.')
    masked = fields.masked_fill(~free[:, None], -torch.inf).flatten(2)
    values, indices = masked.topk(2, dim=2)
    chosen = indices[:, :, 0].clone()
    collision = chosen[:, 0] == chosen[:, 1]
    keep_first = values[:, 0, 0] + values[:, 1, 1] >= values[:, 0, 1] + values[:, 1, 0]
    chosen[collision & keep_first, 1] = indices[collision & keep_first, 1, 1]
    chosen[collision & ~keep_first, 0] = indices[collision & ~keep_first, 0, 1]
    coords = torch.stack([chosen // fields.shape[-1], chosen % fields.shape[-1]], dim=-1)
    return coords, collision


def pair_key(coords):
    return tuple(sorted(tuple(int(v) for v in c) for c in coords))


def coord_error(pred, target):
    pred, target = np.asarray(pred), np.asarray(target)
    return float(min(np.linalg.norm(pred - target, axis=1).sum(),
                     np.linalg.norm(pred - target[::-1], axis=1).sum()))


def metric_value(f1, f2, free, metric):
    # These constants match the four supplied 2-Tx scenarios: tau=.2,
    # equal 23 dBm Tx powers, N=-84 dBm, constructive f threshold .2.
    p1 = np.power(10.0, (80.0 * f1 - 104.0) / 10.0)
    p2 = np.power(10.0, (80.0 * f2 - 104.0) / 10.0)
    noise = 10.0 ** (-84.0 / 10.0)
    if metric == METRICS[0]:
        return float((((f1 > 0.2) | (f2 > 0.2)) & free).sum())
    sinr = np.maximum(p1 / (p2 + noise), p2 / (p1 + noise))
    if metric == METRICS[1]:
        return float(((sinr >= 1.0) & free).sum())
    if metric == METRICS[2]:
        return float(sinr[free].sum())
    if metric == METRICS[3]:
        return float(np.log2(1.0 + sinr[free]).sum())
    raise ValueError(metric)


def load_checkpoint(path, device):
    # Only load checkpoints from your own trusted runs.
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


class RadioScorer:
    def __init__(self, checkpoint, buildings, device, batch_size=4):
        from models.saipp_net import RadioNet
        self.model = RadioNet(inputs=2).to(device)
        self.model.load_state_dict(load_checkpoint(checkpoint, device))
        self.model.eval()
        self.buildings, self.device = Path(buildings), device
        self.batch_size = batch_size
        self.clipped_pixels = 0
        self.total_pixels = 0

    @torch.no_grad()
    def score(self, city, pairs, gt, metric):
        building = read_gray(self.buildings / '{}.png'.format(city))
        free = building[CROP, CROP] < 0.5
        # Evaluate each distinct location only once per city, including GT.
        all_pairs = list(pairs) + [gt]
        locations = sorted(set(tuple(int(x) for x in point)
                               for pair in all_pairs for point in pair))
        for y, x in locations:
            if not (0 <= y < SIZE and 0 <= x < SIZE and free[y, x]):
                raise ValueError('{}: inadmissible Tx {}'.format(city, (y, x)))
        maps = {}
        for start in range(0, len(locations), self.batch_size):
            batch_locs = locations[start:start + self.batch_size]
            inputs = np.zeros((len(batch_locs), 2, 256, 256), dtype=np.float32)
            inputs[:, 0] = building
            for i, (y, x) in enumerate(batch_locs):
                inputs[i, 1, y + 53, x + 53] = 1.0
            outputs = self.model(torch.from_numpy(inputs).to(self.device))[:, 0].float().cpu().numpy()
            if not np.isfinite(outputs).all():
                raise FloatingPointError('{}: non-finite RadioNet outputs'.format(city))
            self.clipped_pixels += int(((outputs < 0) | (outputs > 1)).sum())
            self.total_pixels += outputs.size
            outputs = np.clip(outputs, 0.0, 1.0)
            for loc, out in zip(batch_locs, outputs):
                maps[loc] = out[CROP, CROP]
        scores = [metric_value(maps[tuple(map(int, p[0]))], maps[tuple(map(int, p[1]))], free, metric)
                  for p in all_pairs]
        return scores[:-1], scores[-1], len(locations)


def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_candidates(model, dataset, ids, metric, diffusion, prediction_type,
                        scorer, device, k_values=(1,), inference_steps=50,
                        seed=2026, sample_batch=4, clip_clean=True, progress_every=20,
                        report_dir=None, save_examples=0):
    """Evaluation only: nested candidate prefixes; selection uses RadioNet J.

    Neither GT field similarity nor GT coordinate distance selects candidates.
    GT is used only for reporting after selection. No field averaging.
    """
    ks = sorted(set(int(k) for k in k_values))
    if not ks or ks[0] < 1 or sample_batch < 1:
        raise ValueError('Positive K and sample batch are required.')
    max_k = max(ks)
    if list(ids) != dataset.ids:
        raise ValueError('Evaluation dataset and city IDs must match.')
    rows, details = [], []
    sampling_s, radio_s = 0.0, 0.0
    report_dir = Path(report_dir) if report_dir is not None else None
    for i, city in enumerate(ids):
        b, gt, target, _ = dataset[i]
        pairs, collisions, field_mses, saved_fields = [], [], [], []
        bdev = b.unsqueeze(0).to(device)
        sync(device)
        start_time = time.perf_counter()
        for offset in range(0, max_k, sample_batch):
            count = min(sample_batch, max_k - offset)
            noisy = torch.cat([fixed_noise([city], j, seed, device)
                               for j in range(offset, offset + count)], dim=0)
            generated = sample_fields(model, bdev.expand(count, -1, -1, -1), metric,
                                      diffusion, prediction_type, noisy, inference_steps, clip_clean)
            coords, collided = decode_pairs(generated, bdev.expand(count, -1, -1, -1))
            pairs.extend(coords.cpu().numpy().tolist())
            collisions.extend(collided.cpu().tolist())
            target_dev = target.unsqueeze(0).to(device)
            mse_a = (generated - target_dev).square().flatten(1).mean(1)
            mse_b = (generated - target_dev.flip(1)).square().flatten(1).mean(1)
            field_mses.extend(torch.minimum(mse_a, mse_b).cpu().tolist())
            if report_dir is not None and i < save_examples:
                saved_fields.append(generated.cpu().numpy().astype(np.float16))
        sync(device)
        sampling_s += time.perf_counter() - start_time
        start_time = time.perf_counter()
        scores, gt_score, n_locations = scorer.score(city, pairs, gt.numpy(), metric)
        sync(device)
        radio_s += time.perf_counter() - start_time
        if not np.isfinite(scores).all() or not np.isfinite(gt_score):
            raise FloatingPointError('{}: non-finite objective'.format(city))
        for k in ks:
            selected = int(np.argmax(scores[:k]))
            value = float(scores[selected])
            rows.append({'city_id': city, 'k': k, 'gt_score': float(gt_score),
                         'first_score': float(scores[0]), 'selected_score': value,
                         'pct_gt': 100.0 * value / gt_score if gt_score > 0 else None,
                         'selected_index': selected, 'unique_pairs': len(set(pair_key(p) for p in pairs[:k])),
                         'collisions_before_repair': int(sum(collisions[:k])),
                         'selected_coord_error_sum': coord_error(pairs[selected], gt.numpy()),
                         'selected_field_set_mse': field_mses[selected],
                         'tx1_y': pairs[selected][0][0], 'tx1_x': pairs[selected][0][1],
                         'tx2_y': pairs[selected][1][0], 'tx2_x': pairs[selected][1][1]})
        if report_dir is not None:
            details.append({'city_id': city, 'gt_coords': gt.tolist(), 'gt_score': gt_score,
                            'pairs': pairs, 'scores': scores, 'field_set_mse': field_mses,
                            'collisions_before_repair': collisions,
                            'unique_radionet_locations': n_locations})
            if saved_fields:
                path = report_dir / '{}_samples.npz'.format(city)
                with path.open('xb') as stream:
                    np.savez_compressed(stream, fields=np.concatenate(saved_fields),
                                        building=b.numpy(), gt_fields=target.numpy(),
                                        coords=np.asarray(pairs), scores=np.asarray(scores))
        if (i + 1) % progress_every == 0 or i + 1 == len(ids):
            log('Evaluated {}/{} cities, {} samples/city'.format(i + 1, len(ids), max_k))
    summary = {'cities': len(ids), 'k_values': ks, 'seed': seed,
               'sampling_seconds': sampling_s, 'radio_seconds': radio_s,
               'radionet_clipped_pixel_fraction': scorer.clipped_pixels / max(scorer.total_pixels, 1),
               'by_k': {}}
    for k in ks:
        records = [r for r in rows if r['k'] == k]
        gt_mean = float(np.mean([r['gt_score'] for r in records]))
        pred_mean = float(np.mean([r['selected_score'] for r in records]))
        ratios = [r['pct_gt'] for r in records if r['pct_gt'] is not None]
        summary['by_k'][str(k)] = {
            'mean_objective': pred_mean, 'mean_gt_objective': gt_mean,
            'ratio_of_means_pct_gt': 100 * pred_mean / gt_mean if gt_mean > 0 else None,
            'mean_per_city_pct_gt': float(np.mean(ratios)) if ratios else None,
            'zero_gt_cities': len(records) - len(ratios),
            'mean_unique_pairs': float(np.mean([r['unique_pairs'] for r in records])),
            'raw_collision_fraction': sum(r['collisions_before_repair'] for r in records) / (len(records) * k),
            'mean_selected_coord_error_sum': float(np.mean([r['selected_coord_error_sum'] for r in records])),
            'mean_selected_field_set_mse': float(np.mean([r['selected_field_set_mse'] for r in records]))}
    if report_dir is not None:
        write_json(report_dir / 'summary.json', summary)
        with (report_dir / 'per_city.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (report_dir / 'candidates.jsonl').open('x') as stream:
            for item in details:
                stream.write(json.dumps(item) + '\n')
    return summary


def write_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def save_checkpoint(path, checkpoint):
    # Replacement is confined to checkpoints created inside the new run directory.
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp.{}'.format(os.getpid()))
    try:
        torch.save(checkpoint, str(tmp))
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()
