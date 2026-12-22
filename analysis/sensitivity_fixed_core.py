"""Fixed-1Tx sensitivity to the Tx2 location (Section 4.4 of the paper), verbatim from the paper's study,
with the score maps read from the published release (read_landscape_release)."""
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image

VERSION = "fixed_tx1_sensitivity_v1.0"
START, STOP, SIZE = 53, 203, 150
METRICS = (
    "constr_cov_gc-84.0", "sinr_cov_N-84.0_G0.0",
    "sinr_cov_N-84.0_G5.0", "sinr_cov_N-84.0_G10.0",
    "sinr_sum_N-84.0", "cap_constr_N-84.0", "cap_sinr_N-84.0",
)
LABELS = {
    METRICS[0]: "Constructive coverage", METRICS[1]: "SINR coverage (0 dB)",
    METRICS[2]: "SINR coverage (5 dB)", METRICS[3]: "SINR coverage (10 dB)",
    METRICS[4]: "Sum SINR", METRICS[5]: "Constructive capacity",
    METRICS[6]: "Best-server capacity",
}
RADII = (0, 1, 2, 3, 5, 10, 15, 20)


def png_gray(path, allowed_bits=(8, 16)):
    """Read actual PNG bit depth (Pillow may expose 16-bit PNGs as int32)."""
    with open(path, "rb") as f:
        header = f.read(33)
    if (len(header) != 33 or header[:8] != b"\x89PNG\r\n\x1a\n"
            or header[12:16] != b"IHDR"):
        raise ValueError("Not a PNG with a valid IHDR: {}".format(path))
    w, h, bits, color = struct.unpack(">IIBB", header[16:26])
    if (w, h) != (256, 256) or bits not in allowed_bits or color != 0:
        raise ValueError("Expected 256x256 grayscale PNG, bits {}; got {}x{}, bits {}, color {}: {}".format(
            allowed_bits, w, h, bits, color, path))
    with Image.open(path) as im:
        a = np.asarray(im).copy()
    if a.shape != (256, 256) or a.min() < 0 or a.max() > (2 ** bits - 1):
        raise ValueError("Invalid decoded PNG values: {}".format(path))
    return a, bits


def read_outdoor(path):
    building, _ = png_gray(path, (8,))
    # EXACT original generator threshold: uint8 / 255 < 0.5.
    return building[START:STOP, START:STOP] < 127.5


def read_landscape_release(release, city_id, metric, outdoor):
    """read_landscape of the paper's study, with the score map and its range from the release
    (Fixed1Tx/<objective>/<id>_scoremap.png, landscapes.csv; score_max is the reference value)."""
    meta = release.landscape_meta(city_id, metric)
    smin, smax = float(meta['score_min']), float(meta['score_max'])
    best = smax
    if not all(math.isfinite(v) for v in (smin, smax, best)) or not 0 <= smin <= smax:
        raise ValueError("Invalid nonnegative objective bounds: {} {}".format(city_id, metric))
    tol = 1e-7 * max(abs(smax), 1.0)
    y, x = int(meta['best_tx2_y']) - START, int(meta['best_tx2_x']) - START
    if not (0 <= y < SIZE and 0 <= x < SIZE) or not outdoor[y, x]:
        raise ValueError("Reference Tx2 is outside the outdoor center domain: {} {}".format(city_id, metric))
    bits = 16
    q = np.asarray(release.landscape(city_id, metric))[START:STOP, START:STOP].astype(np.float64)
    levels = 2 ** bits - 1
    step = (smax - smin) / levels
    # Generator's flat-map branch stores RAW values, not normalized values.
    # Metadata completely determines a flat landscape, irrespective of PNG wrapping.
    score = np.full((SIZE, SIZE), smin) if smax == smin else smin + q * step
    decoded_best = float(score[y, x])
    if abs(decoded_best - best) > step + tol:
        raise ValueError("PNG does not reproduce metadata optimum within quantization tolerance: {} {}".format(city_id, metric))
    if float(score[outdoor].max()) > best + tol:
        raise ValueError("Decoded landscape exceeds metadata optimum: {} {}".format(city_id, metric))
    # Use stored float reference at the known reference point, including radius zero.
    score[y, x] = best
    score[~outdoor] = np.nan
    return score, {
        "city_id": str(city_id), "metric": metric, "gt_y_crop": y, "gt_x_crop": x,
        "gt_y_full": y + START, "gt_x_full": x + START,
        "best_score": best, "score_min": smin, "score_max": smax,
        "png_bits": bits, "quantization_step": step,
        "retention_quantization_bound_pp": 100.0 * step / best if best > 0 else None,
        "decoded_reference_before_correction": decoded_best,
        "flat_landscape": smin == smax,
        "ratio_defined": best > 0,
        "n_outdoor_candidates": int(outdoor.sum()),
    }


def ring_offsets(radius):
    if radius == 0:
        return np.array([[0, 0]], dtype=int)
    if radius < 0 or int(radius) != radius:
        raise ValueError("Radii must be nonnegative integers")
    k = int(math.ceil(radius + 0.5))
    dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
    d = np.hypot(dy, dx)
    return np.stack((dy[(d >= radius - 0.5) & (d < radius + 0.5)],
                     dx[(d >= radius - 0.5) & (d < radius + 0.5)]), axis=1)


def ring_stats(score, outdoor, info, radius, offsets=None):
    offsets = ring_offsets(radius) if offsets is None else offsets
    destinations = offsets + [info["gt_y_crop"], info["gt_x_crop"]]
    inside = np.all((destinations >= 0) & (destinations < SIZE), axis=1)
    dest_in = destinations[inside]
    free = outdoor[dest_in[:, 0], dest_in[:, 1]]
    valid = dest_in[free]
    distances = np.linalg.norm(offsets[inside][free], axis=1)
    values = score[valid[:, 0], valid[:, 1]]
    n = len(values)
    row = {k: info[k] for k in ("city_id", "metric", "best_score", "png_bits",
                                "retention_quantization_bound_pp")}
    row.update({
        "radius_px": radius, "annulus_lower_px": max(0, radius - 0.5),
        "annulus_upper_exclusive_px": radius + 0.5,
        "n_lattice_destinations": len(offsets), "n_inside_crop": int(inside.sum()),
        "n_outside_crop": int((~inside).sum()), "n_building": int((~free).sum()),
        "n_feasible": n, "feasible_fraction": n / len(offsets),
        "mean_actual_distance_px": float(distances.mean()) if n else None,
        "min_actual_distance_px": float(distances.min()) if n else None,
        "max_actual_distance_px": float(distances.max()) if n else None,
        "mean_objective": float(values.mean()) if n else None,
        "retention_mean_pct": None, "retention_median_pct": None,
        "retention_p10_pct": None, "retention_p90_pct": None,
        "retention_min_pct": None, "retention_max_pct": None,
        "regret_mean_pp": None,
    })
    if n and info["best_score"] > 0:
        retention = 100.0 * values / info["best_score"]
        row.update({
            "retention_mean_pct": float(retention.mean()),
            "retention_median_pct": float(np.median(retention)),
            "retention_p10_pct": float(np.percentile(retention, 10)),
            "retention_p90_pct": float(np.percentile(retention, 90)),
            "retention_min_pct": float(retention.min()),
            "retention_max_pct": float(retention.max()),
            "regret_mean_pp": float(100.0 - retention.mean()),
        })
    return row


def landscape_stats(score, outdoor, info):
    row = dict(info)
    yy, xx = np.indices(outdoor.shape)
    dist = np.hypot(yy - info["gt_y_crop"], xx - info["gt_x_crop"])
    for level in (95, 99):
        near = outdoor & (100.0 * score >= level * info["best_score"])
        row["near_{}_fraction".format(level)] = float(near.sum() / outdoor.sum()) if info["best_score"] > 0 else None
        row["near_{}_max_distance_px".format(level)] = float(dist[near].max()) if info["best_score"] > 0 else None
    return row


def summarize(rows, metrics, radii, requested_ids):
    """Cities are equally weighted after averaging feasible positions within each city."""
    groups = {(m, r): [] for m in metrics for r in radii}
    for row in rows:
        groups[(row["metric"], row["radius_px"])].append(row)
    common = set(requested_ids)
    for entries in groups.values():
        common &= {e["city_id"] for e in entries if e["retention_mean_pct"] is not None}
    result = []
    for cohort in ("all_available", "common_all_metrics_radii"):
        for (metric, radius), entries in groups.items():
            eligible = [e for e in entries if cohort == "all_available" or e["city_id"] in common]
            valid = [e for e in eligible if e["retention_mean_pct"] is not None]
            values = np.array([e["retention_mean_pct"] for e in valid], dtype=float)
            n = len(values)
            result.append({
                "cohort": cohort, "metric": metric, "radius_px": radius,
                "n_requested_cities": len(requested_ids), "n_eligible_cities": len(eligible),
                "n_cities": n,
                "n_cities_no_feasible_destination": sum(e["n_feasible"] == 0 for e in eligible),
                "n_cities_zero_reference": sum(e["best_score"] == 0 for e in eligible),
                "retention_mean_pct": float(values.mean()) if n else None,
                "retention_median_pct": float(np.median(values)) if n else None,
                "retention_p10_city_means_pct": float(np.percentile(values, 10)) if n else None,
                "retention_p90_city_means_pct": float(np.percentile(values, 90)) if n else None,
                "retention_std_city_means_pp": float(values.std(ddof=1)) if n > 1 else None,
                "regret_mean_pp": float(100.0 - values.mean()) if n else None,
                "mean_actual_distance_px": float(np.mean([e["mean_actual_distance_px"] for e in valid])) if n else None,
                "mean_n_feasible": float(np.mean([e["n_feasible"] for e in eligible])) if eligible else None,
                "mean_feasible_fraction": float(np.mean([e["feasible_fraction"] for e in eligible])) if eligible else None,
            })
    return result, sorted(common, key=int)
