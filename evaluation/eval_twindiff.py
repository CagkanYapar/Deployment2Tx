#!/usr/bin/env python3
"""TwinDiff test evaluation (Tables 10 and 11 of the paper).

Per test map: N candidate pairs from 50-step DDIM sampling with the paper's fixed noise bank (seed 2026; sample j of
map b draws its own noise), decoded by the outdoor argmax of each channel with the collision rule; for N > 1 the
candidates are scored with batched SAIPP-Net fields clipped to [0, 1] and the best one under the training objective
is returned. The candidates of the largest N serve all smaller N (their first N samples), as in the paper's runs.
Each candidate and the reference pair of each objective are scored with the same fields and expressions
(twindiff_reporting.metric_value); ratio = 100 * score / score of the reference pair of the evaluated objective.

  python -m evaluation.eval_twindiff --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings \\
      --checkpoint runs/twindiff_x0_SINR-Sum/best_metric.pt --metric_name SINR-Sum --prediction_type x0 \\
      --chunk 0 --num_chunks 4 --out results/twindiff_x0_SINR-Sum
  python -m evaluation.eval_twindiff --report --metric_name SINR-Sum --out results/twindiff_x0_SINR-Sum
"""
import argparse
import csv
import glob
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release, joint_metric  # noqa: E402
from evaluation.twindiff_reporting import (METRICS, selected_ids, metric_value, cross_rows,  # noqa: E402
                                           summarize_cross)

KS = (1, 5, 10, 25, 50, 100)
NAME = dict(zip(METRICS, ('SNR-Cov', 'SINR-Cov', 'SINR-Sum', 'SINR-Cap')))


def log(message):
    print(message, flush=True)


class Engine:
    """The deployment path ends with ONE selected coordinate pair on the CPU."""
    def __init__(self, args, checkpoint_path, trained_metric, prediction_type):
        import torch
        from training import twindiff_common as common
        from models.diffusion_2tx import create_diffusion_2tx_model
        self.torch, self.common, self.args = torch, common, args
        torch.set_num_threads(args.cpu_threads)
        common.seed_everything(args.seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device(args.device)
        checkpoint = common.load_checkpoint(checkpoint_path, 'cpu')
        config = checkpoint.get('config', checkpoint.get('args', {}))
        recorded_type = checkpoint.get('prediction_type', config.get('prediction_type'))
        if recorded_type != prediction_type or config.get('metric_name') != trained_metric:
            raise ValueError('Checkpoint metadata disagrees with selected model: {}'.format(checkpoint_path))
        steps = int(config.get('diffusion_steps', config.get('num_diffusion_steps', 1000)))
        if not 1 <= args.inference_steps <= steps:
            raise ValueError('Invalid inference-steps for saved training schedule.')
        self.checkpoint_config = config
        self.diffusion = common.Diffusion(steps, self.device)
        self.metric, self.prediction_type = trained_metric, prediction_type
        self.model = create_diffusion_2tx_model(img_size=150).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.model.eval()
        del checkpoint
        self.radio = common.RadioScorer(args.radionet_path, args.buildings_dir,
                                        self.device, args.radio_batch_size).model

    def sync(self):
        self.common.sync(self.device)

    def populate(self, full_building, pairs, cache):
        free = full_building[53:203, 53:203] < .5
        locations = sorted(set(tuple(map(int, point)) for pair in pairs for point in pair) - set(cache))
        for y, x in locations:
            if not (0 <= y < 150 and 0 <= x < 150 and free[y, x]):
                raise ValueError('Inadmissible Tx: {}'.format((y, x)))
        with self.torch.no_grad():
            for start in range(0, len(locations), self.args.radio_batch_size):
                locs = locations[start:start + self.args.radio_batch_size]
                inputs = np.zeros((len(locs), 2, 256, 256), dtype=np.float32)
                inputs[:, 0] = full_building
                for j, (y, x) in enumerate(locs):
                    inputs[j, 1, y + 53, x + 53] = 1.
                pred = self.radio(self.torch.from_numpy(inputs).to(self.device))[:, 0].float().cpu().numpy()
                if not np.isfinite(pred).all():
                    raise FloatingPointError('Non-finite RadioNet output')
                pred = np.clip(pred, 0., 1.)
                for loc, field in zip(locs, pred):
                    cache[loc] = field[53:203, 53:203].copy()

    @staticmethod
    def scores(pairs, cache, free, metric):
        values = [metric_value(cache[tuple(p[0])], cache[tuple(p[1])], free, metric) for p in pairs]
        if not np.isfinite(values).all():
            raise FloatingPointError('Non-finite objective')
        return values

    def infer(self, city, k):
        """Contains zero GT reads, GT comparisons, cross-metric scores or file writes."""
        self.sync()
        t0 = time.perf_counter()
        full = self.common.read_gray(self.args.buildings_dir / '{}.png'.format(city))
        cropped = full[53:203, 53:203].copy()
        free = cropped < .5
        # CPU tensor conversion belongs to input preparation, before ready-input timing.
        bcpu = self.torch.from_numpy(cropped).unsqueeze(0).unsqueeze(0)
        t1 = time.perf_counter()
        b = bcpu.to(self.device)
        self.sync()
        t2 = time.perf_counter()
        pairs, collisions = [], []
        with self.torch.no_grad():
            for offset in range(0, k, self.args.sample_batch_size):
                n = min(self.args.sample_batch_size, k - offset)
                noise = self.torch.cat([self.common.fixed_noise([city], j, self.args.seed, self.device)
                                        for j in range(offset, offset + n)], dim=0)
                building = b.expand(n, -1, -1, -1)
                fields = self.common.sample_fields(self.model, building, self.metric, self.diffusion,
                                                   self.prediction_type, noise, self.args.inference_steps, True)
                coords, collided = self.common.decode_pairs(fields, building)
                pairs.extend(coords.cpu().numpy().tolist())
                collisions.extend(collided.cpu().tolist())
                del fields, noise, coords, collided
        self.sync()
        t3 = time.perf_counter()
        cache = {}
        if k > 1:
            self.populate(full, pairs, cache)
            primary_scores = self.scores(pairs, cache, free, self.metric)
            chosen_index = int(np.argmax(primary_scores))
        else:
            # Exactly one prediction: there is nothing to rank. No RadioNet in deployment.
            primary_scores, chosen_index = None, 0
        chosen = [list(point) for point in pairs[chosen_index]]
        self.sync()
        t4 = time.perf_counter()
        timing = {'city_id': city, 'k': k, 'input_ms': (t1 - t0) * 1000,
                  'transfer_ms': (t2 - t1) * 1000, 'sampling_decode_ms': (t3 - t2) * 1000,
                  'selection_ms': (t4 - t3) * 1000, 'ready_input_to_pair_ms': (t4 - t1) * 1000,
                  'file_to_pair_ms': (t4 - t0) * 1000,
                  'selected_index': chosen_index, 'selected_pair': chosen,
                  'candidate_radio_locations': len(cache)}
        return {'pairs': pairs, 'collisions': collisions, 'primary_scores': primary_scores,
                'full_building': full, 'free': free, 'cache': cache, 'timing': timing}


def reference_pair(release, city, metric, free):
    """The map's reference pair of an objective in the crop frame and the search's stored score (rank 0 of the
    search), with the checks of the paper's evaluation."""
    row = release.reference_row(city, metric)
    values = np.asarray([[float(row['tx1_y']), float(row['tx1_x'])],
                         [float(row['tx2_y']), float(row['tx2_x'])]], dtype=np.float64) - 53
    if not np.isfinite(values).all() or not np.array_equal(values, np.rint(values)):
        raise ValueError('{} / {}: non-integer/invalid coordinates'.format(city, metric))
    pair = values.astype(np.int64).tolist()
    if pair[0] == pair[1]:
        raise ValueError('{} / {}: coincident reference Tx'.format(city, metric))
    for y, x in pair:
        if not (0 <= y < 150 and 0 <= x < 150 and free[y, x]):
            raise ValueError('{} / {}: inadmissible reference coordinate'.format(city, metric))
    score = float(row['score_search'])
    if not np.isfinite(score) or score < 0:
        raise ValueError('{} / {}: invalid stored reference score'.format(city, metric))
    return pair, score


def report(out, metric):
    rows = []
    files = sorted(glob.glob(os.path.join(out, 'per_city_chunk*.csv')))
    if not files:
        sys.exit('no per_city_chunk*.csv in %s' % out)
    for f in files:
        with open(f, newline='') as stream:
            for r in csv.DictReader(stream):
                if r['trained_metric'] != metric:
                    sys.exit('%s belongs to another objective' % f)
                for key in ('k', 'selected_index', 'unique_pairs', 'tx1_y', 'tx1_x', 'tx2_y', 'tx2_x'):
                    r[key] = int(r[key])
                for key in ('selected_score', 'reference_score', 'stored_reference_score', 'reference_recompute_delta',
                            'coord_error_sum_pixels'):
                    r[key] = float(r[key])
                r['pct_reference'] = float(r['pct_reference']) if r['pct_reference'] not in ('', 'None') else None
                rows.append(r)
    cities = {r['city_id'] for r in rows}
    summary = summarize_cross(rows)
    diag = [s for s in summary if s['protocol'] == 'fixed_train_metric_selection' and s['evaluated_metric'] == metric]
    pct = {}
    for k in sorted({r['k'] for r in rows}):
        x = np.array([r['pct_reference'] for r in rows if r['k'] == k and r['protocol'] == 'fixed_train_metric_selection'
                      and r['evaluated_metric'] == metric and r['pct_reference'] is not None], np.float64)
        pct[k] = (float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else float('nan'), int(x.size))
        log('TwinDiff %s N=%-3d %.2f +- %.2f  (%d maps)' % (NAME[metric], k, pct[k][0], pct[k][1], pct[k][2]))
    with open(os.path.join(out, 'summary.json'), 'w') as stream:
        json.dump({'split': 'test', 'cities': len(cities), 'files': files, 'by_protocol_k_metric': summary,
                   'training_objective': {str(k): dict(mean=v[0], std=v[1], n=v[2]) for k, v in pct.items()}},
                  stream, indent=2)
    return diag


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_root')
    p.add_argument('--buildings_dir', type=Path)
    p.add_argument('--radionet_path', type=Path, default=Path('checkpoints/saipp_net.pt'))
    p.add_argument('--checkpoint', type=Path, help='best_metric.pt of train_twindiff.py')
    p.add_argument('--metric_name', required=True)
    p.add_argument('--prediction_type', choices=('x0', 'epsilon'))
    p.add_argument('--ks', type=int, nargs='+', default=list(KS), help='budgets N; the largest is sampled')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--inference_steps', type=int, default=50)
    p.add_argument('--sample_batch_size', type=int, choices=(1, 5), default=5)
    p.add_argument('--radio_batch_size', type=int, default=4)
    p.add_argument('--cpu_threads', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--city_limit', type=int, default=0, help='first maps of the evaluation order only (0: all)')
    p.add_argument('--chunk', type=int, default=0)
    p.add_argument('--num_chunks', type=int, default=1)
    p.add_argument('--report', action='store_true', help='merge the chunk files of --out and print the table rows')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    metric = joint_metric(args.metric_name)
    if args.report:
        report(args.out, metric)
        return
    if not (args.data_root and args.buildings_dir and args.checkpoint and args.prediction_type):
        p.error('--data_root, --buildings_dir, --checkpoint and --prediction_type are required')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    release = Release(args.data_root, str(args.buildings_dir))
    test = release.split_ids('sorted')[2]
    ids = selected_ids({'test': sorted(str(c) for c in test)}, args.seed, args.city_limit)
    ids = ids[args.chunk::args.num_chunks]
    ks = sorted(set(args.ks))
    engine = Engine(args, args.checkpoint, metric, args.prediction_type)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'per_city_chunk%02d_of_%02d.csv' % (args.chunk, args.num_chunks))
    if os.path.exists(path):
        sys.exit('%s exists' % path)
    t0 = time.time()
    with open(path, 'x', newline='') as csv_stream, \
            open(path[:-4] + '_candidates.jsonl', 'x') as stream:
        writer = None
        for i, city in enumerate(ids):
            result = engine.infer(city, max(ks))
            pairs, cache, free = result['pairs'], result['cache'], result['free']
            engine.populate(result['full_building'], pairs, cache)
            scores = {m: (result['primary_scores'] if m == metric and result['primary_scores'] is not None
                          else engine.scores(pairs, cache, free, m)) for m in METRICS}
            references = {}
            for m in METRICS:
                pair, stored = reference_pair(release, city, m, free)
                references[m] = {'pair': pair, 'stored_score': stored}
            engine.populate(result['full_building'], [r['pair'] for r in references.values()], cache)
            for m, ref in references.items():
                ref['recomputed_score'] = engine.scores([ref['pair']], cache, free, m)[0]
            rows = cross_rows(city, pairs, scores, references, ks, metric)
            if writer is None:
                writer = csv.DictWriter(csv_stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.write(json.dumps({'city_id': city, 'pairs': pairs, 'scores': scores, 'references': references,
                                     'collisions': result['collisions']}, allow_nan=False) + '\n')
            if (i + 1) % 10 == 0 or i + 1 == len(ids):
                csv_stream.flush()
                stream.flush()
                log('{}/{} maps, N={}, {:.0f} s'.format(i + 1, len(ids), max(ks), time.time() - t0))
    log('wrote %s' % path)


if __name__ == '__main__':
    main()
