"""Placement quality of a SumField/ObjField model during its training: the checkpoint selection of the paper.

training/train_field.py passes Evaluator(args, device) to hooks.end_epoch, which calls it every R4_EVAL_EVERY
(10) epochs and at the last epoch and keeps the weights with the highest value (best_select_model.pth). One
evaluation, on every validation map of the model's split (6,000 maps):
  1. the model's field as an 8-bit image (sumobj_lib.predict_u8);
  2. the HDBSCAN placement (sumobj_lib.decode: threshold 90th percentile, min_cluster_size 5, min_samples None);
  3. its value of the training objective with SAIPP-Net fields clipped to [0, 1] (sumobj_lib.Scorer), divided by
     the value of the map's reference pair scored the same way.
The value is the mean of these per-map ratios in % (the paper's estimator). Reference values do not depend on
the model and are computed once. hooks restores the random states after each evaluation.
R4_EVAL_MAPS=n evaluates only the first n validation maps (smoke tests).
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

BATCH = 16


def ref_pair(release, bid, metric):
    """The reference pair (rank 0 of the search) in the 150 x 150 crop frame."""
    from evaluation import sumobj_lib as L
    c = release.reference_pair(bid, metric)                  # 256 frame
    return [[int(round(float(c[0][0]))) - L.OFF, int(round(float(c[0][1]))) - L.OFF],
            [int(round(float(c[1][0]))) - L.OFF, int(round(float(c[1][1]))) - L.OFF]]


class Evaluator:
    def __init__(self, args, device, release):
        self.args, self.device, self.release, self.ready = args, device, release, False

    def setup(self):
        from evaluation import sumobj_lib as L
        from data.dataset_joint import get_field_splits
        self.ev, self.hd = L.modules()
        radionet = self.ev.load_radionet(self.args.radionet_path, self.device)
        a = self.args
        _, val_ids, _ = get_field_splits(self.release, a.metric_name, field_target=a.field_target,
                                         max_building_id=a.max_building_id)
        n = int(os.environ.get('R4_EVAL_MAPS', '0'))
        self.ids = [str(b) for b in val_ids][:n] if n > 0 else [str(b) for b in val_ids]
        self.L, self.scorer = L, L.Scorer(self.ev, radionet, self.device)
        self.q = L.ALL_KEYS.index(L.OPT_TO_EVAL[a.metric_name])
        self.ref = {}
        self.ready = True
        print('[paper runs] placement evaluation on %d validation maps (objective %s, key %s, HDBSCAN %s)'
              % (len(self.ids), a.metric_name, L.ALL_KEYS[self.q], L.HDB_PARAMS), flush=True)

    def __call__(self, model):
        if not self.ready:
            self.setup()
        L, ev, hd = self.L, self.ev, self.hd
        t0, calls0 = time.time(), self.scorer.calls
        was_training = model.training
        model.eval()
        ratios, coincident, clusters, new_refs = [], 0, [], 0
        try:
            for i in range(0, len(self.ids), BATCH):
                chunk = self.ids[i:i + BATCH]
                images = [ev.load_building_image(self.args.buildings_dir, b) for b in chunk]
                x = torch.from_numpy(np.stack([im150 for _, im150 in images]).astype(np.float32)[:, None])
                fields = L.predict_u8(model, x.to(self.device), torch, F)
                for b, (img_256, img_150), field in zip(chunk, images, fields):
                    self.scorer.new_map(img_256, img_150)
                    if b not in self.ref:
                        self.ref[b] = float(self.scorer.pair(ref_pair(self.release, b, self.args.metric_name))[self.q])
                        new_refs += 1
                    sites, n_clusters = L.decode(hd, field, img_150 <= 0.5, L.HDB_PARAMS)
                    value = float(self.scorer.pair(sites)[self.q])
                    with np.errstate(divide='ignore', invalid='ignore'):
                        ratios.append(100.0 * np.float64(value) / np.float64(self.ref[b]))
                    coincident += int(sites[0] == sites[1])
                    clusters.append(n_clusters)
        finally:
            model.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        r = np.asarray(ratios, np.float64)
        ok = np.isfinite(r)
        return dict(value=float(r[ok].mean()) if ok.any() else float('nan'), maps=int(ok.sum()),
                    not_finite=int((~ok).sum()), coincident_pairs=coincident, mean_clusters=round(float(np.mean(clusters)), 3),
                    new_reference_values=new_refs, saipp_fields=self.scorer.calls - calls0,
                    seconds=round(time.time() - t0, 1))
