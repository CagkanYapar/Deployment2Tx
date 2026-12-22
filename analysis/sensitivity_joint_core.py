"""Joint two-Tx local sensitivity; no torch import or filesystem scanning.
Verbatim from the paper's sensitivity study.

All coordinates are full-image (row, column). Only [53:203,53:203]
outdoor receiver and transmitter pixels are eligible. Python >=3.8.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

VERSION = "joint_2tx_sensitivity_v1.0"
START, STOP = 53, 203
METRICS = ("constr_cov_gc0.2", "sinr_cov_N-84.0_G0.0",
           "sinr_sum_N-84.0", "cap_sinr_N-84.0")
LABELS = ("CC", "SC0", "SS", "CapS")
RADII = (0, 1, 2, 3, 5, 10, 15, 20)
CONVENTIONS = ("clipped", "raw")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_ids(path, limit=200, seed=20261029):
    obj = json.loads(Path(path).read_text())
    ids = [str(i) for i in obj["city_ids"]]
    if not ids or len(set(ids)) != len(ids) or any(
            not i.isdigit() or str(int(i)) != i for i in ids):
        raise ValueError("Cohort must contain unique canonical numeric city IDs")
    if limit < 0 or limit > len(ids):
        raise ValueError("--limit must be 0 (all) or <= {}".format(len(ids)))
    ordered = sorted(ids, key=lambda s: (
        hashlib.sha256((str(seed) + ":" + s).encode("ascii")).digest(), int(s)))
    return ordered[:limit] if limit else ordered


def shard_ids(ids, task_id, num_tasks):
    if num_tasks < 1 or not 0 <= task_id < num_tasks:
        raise ValueError("Require 0 <= task-id < num-tasks")
    return ids[task_id::num_tasks]


def validate_config(config):
    """Refuse to silently apply this pilot to a differently calibrated dataset."""
    expected = {"tau": .2, "precision": "fp32"}
    for k, v in expected.items():
        if config.get(k) != v:
            raise ValueError("Dataset config {} must be {!r}, got {!r}".format(k, v, config.get(k)))
    for k, v in (("constr_thresholds", .2), ("noise_levels_dBm", -84.),
                 ("sinr_thresholds_dB", 0.)):
        if v not in config.get(k, []):
            raise ValueError("Dataset config {} does not contain {}".format(k, v))
    dc = config.get("dataset_constants", {})
    for k, v in (("P_Tx_dBm", 23.), ("range_eff_dB", 80.),
                 ("P_rx_offset_dBm", -104.)):
        if k not in dc or abs(float(dc[k]) - v) > 1e-8:
            raise ValueError("Unexpected dataset calibration: {}".format(k))


def ring_offsets(radius):
    if radius < 0 or radius != int(radius):
        raise ValueError("Radius must be a nonnegative integer")
    if radius == 0:
        return np.array([[0, 0]], dtype=np.int16)
    k = int(math.ceil(radius + .5))
    y, x = np.mgrid[-k:k + 1, -k:k + 1]
    d = np.hypot(y, x)
    keep = (d >= radius - .5) & (d < radius + .5)
    return np.stack((y[keep], x[keep]), axis=1).astype(np.int16)


def destinations(outdoor, moving, fixed, radius):
    offsets = ring_offsets(radius)
    q = offsets + np.asarray(moving)
    inside = np.all((q >= START) & (q < STOP), axis=1)
    qi = q[inside]
    free = outdoor[qi[:, 0], qi[:, 1]]
    collision = np.all(qi == np.asarray(fixed), axis=1) & free
    keep = free & ~collision
    valid = qi[keep]
    dist = np.linalg.norm(offsets[inside][keep], axis=1)
    n = len(valid)
    stats = {
        "n_lattice": len(offsets), "n_outside_crop": int((~inside).sum()),
        "n_building": int((~free).sum()), "n_collision": int(collision.sum()),
        "n_feasible": n, "feasible_fraction": n / len(offsets),
        "mean_actual_distance_px": float(dist.mean()) if n else None,
        "min_actual_distance_px": float(dist.min()) if n else None,
        "max_actual_distance_px": float(dist.max()) if n else None,
    }
    assert sum(stats[k] for k in ("n_outside_crop", "n_building", "n_collision", "n_feasible")) == len(offsets)
    return valid, stats


def plan_city(outdoor, references, radii=RADII):
    if outdoor.shape != (256, 256) or outdoor.dtype != np.bool_:
        raise ValueError("Expected full-resolution boolean outdoor mask")
    if tuple(references) != METRICS:
        raise ValueError("Reference order must match the four joint metrics")
    groups, unique = [], set()
    for mi, metric in enumerate(METRICS):
        pair = references[metric]["pair"]
        if len(pair) != 2 or tuple(pair[0]) == tuple(pair[1]):
            raise ValueError("Reference must contain two distinct transmitters")
        for loc in pair:
            if len(loc) != 2 or any(int(v) != v or not START <= v < STOP for v in loc):
                raise ValueError("Reference outside the integer 150x150 center")
            if not outdoor[int(loc[0]), int(loc[1])]:
                raise ValueError("Reference transmitter is inside a building")
            unique.add(tuple(loc))
        for role in (0, 1):
            for radius in radii:
                locs, stats = destinations(outdoor, pair[role], pair[1 - role], radius)
                unique.update(map(tuple, locs.tolist()))
                groups.append(dict(metric_index=mi, metric=metric, moved_tx=role + 1,
                                   radius_px=radius, locations=locs, **stats))
    unique = sorted(unique)
    return {"groups": groups, "locations": unique, "references": references,
            "radii": list(radii)}


def score_fields(f1, f2, metric, clipped=True):
    """Same objective definitions as the generator; inputs only contain receivers.

    Pointwise arithmetic is float32; reduce sums in float64 for numerical stability.
    NumPy and CUDA reductions are not expected to be bitwise identical.
    """
    a, b = np.asarray(f1, dtype=np.float32), np.asarray(f2, dtype=np.float32)
    if clipped:
        a, b = np.clip(a, 0., 1.), np.clip(b, 0., 1.)
    if metric == METRICS[0]:
        return np.sum((a > np.float32(.2)) | (b > np.float32(.2)), axis=-1, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        p1 = np.power(np.float32(10.), (np.float32(80.) * a - np.float32(104.)) / np.float32(10.))
        p2 = np.power(np.float32(10.), (np.float32(80.) * b - np.float32(104.)) / np.float32(10.))
        noise = np.float32(10. ** (-8.4))
        s = np.maximum(p1 / (p2 + noise), p2 / (p1 + noise))
        if metric == METRICS[1]:
            return np.sum(s >= np.float32(1.), axis=-1, dtype=np.float64)
        if metric == METRICS[2]:
            return np.sum(s, axis=-1, dtype=np.float64)
        if metric == METRICS[3]:
            return np.sum(np.log2(np.float32(1.) + s), axis=-1, dtype=np.float64)
    raise ValueError("Unknown objective: {}".format(metric))


def stats_from_values(values, reference):
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Nonfinite or negative objective")
    result = {"mean_objective": float(v.mean()) if len(v) else None,
              "retention_mean_pct": None, "retention_min_pct": None,
              "retention_max_pct": None, "retention_p10_pct": None,
              "retention_p90_pct": None, "n_above_reference_100p1": None}
    if len(v) and reference > 0:
        p = 100. * v / reference
        result.update(retention_mean_pct=float(p.mean()), retention_min_pct=float(p.min()),
                      retention_max_pct=float(p.max()), retention_p10_pct=float(np.percentile(p, 10)),
                      retention_p90_pct=float(np.percentile(p, 90)),
                      n_above_reference_100p1=int((p > 100.1).sum()))
    return result


def evaluate_plan(plan, fields, score_batch=64):
    """fields[i] is the RAW RadioNet field of plan.locations[i] at outdoor receivers.

    Return both scorer conventions, one per-destination NPZ table, and role statistics.
    No image quantization and no extra inference for the raw diagnostic.
    """
    if score_batch < 1 or fields.ndim != 2 or len(fields) != len(plan["locations"]):
        raise ValueError("Malformed prediction cache or score batch")
    if not np.isfinite(fields).all() or fields.shape[1] == 0:
        raise ValueError("Nonfinite fields or empty receiver domain")
    index = {tuple(q): i for i, q in enumerate(plan["locations"])}
    references = {}
    for metric, ref in plan["references"].items():
        p = ref["pair"]
        values = {c: float(score_fields(fields[index[tuple(p[0])]],
                                       fields[index[tuple(p[1])]], metric, c == "clipped"))
                  for c in CONVENTIONS}
        stored = float(ref["stored_score"])
        drift = 100. * (values["clipped"] - stored) / stored if stored > 0 else None
        references[metric] = dict(ref, **values, clipped_minus_stored_pct=drift)
    arrays = {k: [] for k in ("metric_index", "moved_tx", "radius_px", "y", "x", "clipped", "raw")}
    rows = []
    for group in plan["groups"]:
        metric, role = group["metric"], group["moved_tx"]
        fixed = references[metric]["pair"][2 - role]
        f2 = fields[index[tuple(fixed)]]
        locs = group["locations"]
        pred_indices = [index[tuple(q)] for q in locs]
        scores = {c: [] for c in CONVENTIONS}
        for start in range(0, len(locs), score_batch):
            f1 = fields[pred_indices[start:start + score_batch]]
            for c in CONVENTIONS:
                scores[c].extend(np.atleast_1d(score_fields(f1, f2, metric, c == "clipped")).tolist())
        row = {k: v for k, v in group.items() if k != "locations"}
        for c in CONVENTIONS:
            row[c] = stats_from_values(scores[c], references[metric][c])
            arrays[c].extend(scores[c])
        for k in ("metric_index", "moved_tx", "radius_px"):
            arrays[k].extend([group[k]] * len(locs))
        arrays["y"].extend(locs[:, 0].tolist())
        arrays["x"].extend(locs[:, 1].tolist())
        rows.append(row)
    arrays = {k: np.asarray(v, dtype=np.float64 if k in CONVENTIONS else np.uint8)
              for k, v in arrays.items()}
    return references, rows, arrays


def city_rows(city_id, references, role_rows):
    """Equal role weights. A city/radius is invalid if either role has no destination."""
    grouped = {}
    for row in role_rows:
        key = row["metric"], row["radius_px"]
        grouped.setdefault(key, {})[row["moved_tx"]] = row
    result = []
    for (metric, radius), roles in grouped.items():
        if set(roles) != {1, 2}:
            raise ValueError("Missing Tx role in result")
        for c in CONVENTIONS:
            a, b = roles[1], roles[2]
            values = [a[c]["retention_mean_pct"], b[c]["retention_mean_pct"]]
            valid = all(v is not None for v in values)
            result.append({
                "city_id": city_id, "metric": metric, "radius_px": radius, "convention": c,
                "reference_score": references[metric][c],
                "retention_mean_pct": float(np.mean(values)) if valid else None,
                "tx1_retention_mean_pct": values[0], "tx2_retention_mean_pct": values[1],
                "n_feasible_tx1": a["n_feasible"], "n_feasible_tx2": b["n_feasible"],
                "mean_actual_distance_px": .5 * (a["mean_actual_distance_px"] + b["mean_actual_distance_px"]) if valid else None,
                "mean_feasible_fraction": .5 * (a["feasible_fraction"] + b["feasible_fraction"]),
                "regret_mean_pp": 100. - float(np.mean(values)) if valid else None,
            })
    return result


def summarize(rows, ids, radii=RADII):
    """Primary common cohort is identical across both scoring conventions too."""
    groups = {(c, m, r): [] for c in CONVENTIONS for m in METRICS for r in radii}
    seen = set()
    for row in rows:
        key = row["convention"], row["metric"], row["radius_px"]
        identity = (row["city_id"],) + key
        if identity in seen or row["city_id"] not in ids:
            raise ValueError("Duplicate or unrequested city/result row")
        seen.add(identity)
        groups[key].append(row)
    common = set(ids)
    for group in groups.values():
        if {row["city_id"] for row in group} != set(ids):
            raise ValueError("Missing city/objective/radius/convention records")
        common &= {row["city_id"] for row in group if row["retention_mean_pct"] is not None}
    summary = []
    for cohort in ("common_all_metrics_radii_conventions", "all_available"):
        for (c, m, r), group in groups.items():
            eligible = [x for x in group if cohort == "all_available" or x["city_id"] in common]
            valid = [x for x in eligible if x["retention_mean_pct"] is not None]
            values = np.array([x["retention_mean_pct"] for x in valid])
            n = len(values)
            summary.append({
                "cohort": cohort, "convention": c, "metric": m, "radius_px": r,
                "n_requested_cities": len(ids), "n_eligible_cities": len(eligible), "n_cities": n,
                "n_zero_reference": sum(x["reference_score"] <= 0 for x in eligible),
                "n_missing_either_role": sum(min(x["n_feasible_tx1"], x["n_feasible_tx2"]) == 0 for x in eligible),
                "retention_mean_pct": float(values.mean()) if n else None,
                "retention_median_pct": float(np.median(values)) if n else None,
                "retention_p10_city_means_pct": float(np.percentile(values, 10)) if n else None,
                "retention_p90_city_means_pct": float(np.percentile(values, 90)) if n else None,
                "retention_std_city_means_pp": float(values.std(ddof=1)) if n > 1 else None,
                "mean_actual_distance_px": float(np.mean([x["mean_actual_distance_px"] for x in valid])) if n else None,
                "regret_mean_pp": 100. - float(values.mean()) if n else None,
            })
    return summary, sorted(common, key=int)
