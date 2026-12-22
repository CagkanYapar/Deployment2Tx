"""
HDBSCAN extraction of SumField and ObjField: threshold the predicted map at a percentile of its outdoor values,
cluster the remaining outdoor pixels by their coordinates, and take the maximum in each of the two clusters with
the largest summed value (Section 6.3 of the paper). The function is the paper's, unchanged.
"""

import sys

import numpy as np

# HDBSCAN import -- sklearn >= 1.3 or standalone hdbscan package
try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    try:
        import hdbscan as _hdbscan
        HDBSCAN = _hdbscan.HDBSCAN
    except ImportError:
        print("ERROR: HDBSCAN not available. Need scikit-learn >= 1.3 "
              "or 'pip install hdbscan'.")
        sys.exit(1)

IMG_SIZE = 150


def extract_tx_hdbscan(field, outdoor_mask, threshold_pct=90,
                       min_cluster_size=5, min_samples=None):
    """Extract 2 Tx positions from combined-power field via HDBSCAN.

    Algorithm:
      1. Select outdoor pixels above the percentile threshold
      2. Run HDBSCAN clustering on (y, x) coordinates of those pixels
      3. Find argmax (pixel with highest intensity) within each cluster
      4. Return top-2 clusters by total intensity

    Args:
        field: (H, W) float32, combined power values (higher = stronger)
        outdoor_mask: (H, W) bool, True for outdoor pixels
        threshold_pct: percentile threshold on outdoor pixel values
        min_cluster_size: HDBSCAN min_cluster_size parameter
        min_samples: HDBSCAN min_samples (None -> defaults to min_cluster_size)

    Returns:
        coords: (2, 2) float array [[y1, x1], [y2, x2]] in crop space
        n_clusters: int, clusters found by HDBSCAN
        success: bool, True if exactly 2 clusters found
    """
    fallback = np.array([[IMG_SIZE / 2, IMG_SIZE / 2],
                         [IMG_SIZE / 2, IMG_SIZE / 2]], dtype=np.float32)

    # Get outdoor pixel values
    outdoor_values = field[outdoor_mask]
    if outdoor_values.size < 2:
        return fallback, 0, False

    # Percentile threshold
    thresh = np.percentile(outdoor_values, threshold_pct)
    candidate_mask = (field >= thresh) & outdoor_mask
    ys, xs = np.where(candidate_mask)

    if len(ys) < 2:
        return fallback, 0, False

    intensities = field[ys, xs].astype(np.float64)
    coords_array = np.column_stack([ys, xs])

    # Run HDBSCAN
    hdbscan_kwargs = dict(min_cluster_size=min_cluster_size)
    if min_samples is not None:
        hdbscan_kwargs['min_samples'] = min_samples
    clusterer = HDBSCAN(**hdbscan_kwargs)
    labels = clusterer.fit_predict(coords_array)

    # Count clusters (excluding noise label -1)
    unique_labels = sorted(set(labels) - {-1})
    n_clusters = len(unique_labels)

    if n_clusters == 0:
        # All points labelled noise -- argmax of all candidate pixels
        best_idx = np.argmax(intensities)
        py, px = float(ys[best_idx]), float(xs[best_idx])
        return np.array([[py, px], [py, px]], dtype=np.float32), 0, False

    # Argmax within each cluster (pixel with highest intensity)
    peak_coords = []
    cluster_total_intensity = []
    for lab in unique_labels:
        mask = labels == lab
        c_ys = ys[mask]
        c_xs = xs[mask]
        c_int = intensities[mask]
        best_idx = np.argmax(c_int)
        peak_coords.append([float(c_ys[best_idx]), float(c_xs[best_idx])])
        cluster_total_intensity.append(float(c_int.sum()))

    if n_clusters == 1:
        # Single cluster -- duplicate peak (merged peaks)
        return np.array([peak_coords[0], peak_coords[0]],
                        dtype=np.float32), 1, False

    if n_clusters == 2:
        return np.array(peak_coords, dtype=np.float32), 2, True

    # >2 clusters -- take top 2 by total intensity
    sorted_idx = np.argsort(cluster_total_intensity)[::-1]
    top2 = [peak_coords[sorted_idx[0]], peak_coords[sorted_idx[1]]]
    return np.array(top2, dtype=np.float32), n_clusters, False
