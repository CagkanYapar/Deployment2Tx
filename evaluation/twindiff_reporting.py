"""Scoring and reporting of the TwinDiff test evaluation (Table 11 of the paper), verbatim from the paper's
evaluation: the four Joint-2Tx objectives of a pair of clipped SAIPP-Net fields (metric_value), the selection of the
best of the first N candidates under the training objective ('fixed_train_metric_selection', the protocol of the
paper's tables) or under the evaluated objective ('retargeted_selection'), and the per-map ratios.
"""
import numpy as np

METRICS = ('constr_cov_gc0.2', 'sinr_cov_N-84.0_G0.0',
           'sinr_sum_N-84.0', 'cap_sinr_N-84.0')


def selected_ids(splits, seed, limit=0):
    if limit < 0:
        raise ValueError('limit must be >= 0')
    ids = np.random.RandomState(seed).permutation(splits['test']).tolist()
    return ids[:limit] if limit else ids


def pair_key(pair):
    return tuple(sorted(tuple(map(int, p)) for p in pair))


def coord_error(pair, target):
    p, t = np.asarray(pair), np.asarray(target)
    return float(min(np.linalg.norm(p - t, axis=1).sum(),
                     np.linalg.norm(p - t[::-1], axis=1).sum()))


def metric_value(f1, f2, free, metric):
    # Same float32 formulas and SUM conventions as common_v1 / the generator.
    if metric == METRICS[0]:
        return float((((f1 > .2) | (f2 > .2)) & free).sum())
    p1 = np.power(10.0, (80.0 * f1 - 104.0) / 10.0)
    p2 = np.power(10.0, (80.0 * f2 - 104.0) / 10.0)
    noise = 10.0 ** (-84.0 / 10.0)
    sinr = np.maximum(p1 / (p2 + noise), p2 / (p1 + noise))
    if metric == METRICS[1]:
        return float(((sinr >= 1.0) & free).sum())
    if metric == METRICS[2]:
        return float(sinr[free].sum())
    if metric == METRICS[3]:
        return float(np.log2(1.0 + sinr[free]).sum())
    raise ValueError(metric)


def cross_rows(city, pairs, scores, references, ks, trained_metric):
    """Primary: train-metric selection held FIXED across evaluated metrics.

    Secondary: reselect from the same pool under the evaluated metric.
    Neither protocol uses GT similarity for selecting a prediction.
    """
    out = []
    for k in ks:
        fixed = int(np.argmax(scores[trained_metric][:k]))
        for protocol in ('fixed_train_metric_selection', 'retargeted_selection'):
            for metric in METRICS:
                idx = fixed if protocol.startswith('fixed') else int(np.argmax(scores[metric][:k]))
                ref = references[metric]
                score = float(scores[metric][idx])
                denom = ref['recomputed_score']
                pair = pairs[idx]
                out.append({'city_id': str(city), 'k': k, 'protocol': protocol,
                            'trained_metric': trained_metric, 'evaluated_metric': metric,
                            'selection_metric': trained_metric if protocol.startswith('fixed') else metric,
                            'selected_index': idx, 'selected_score': score,
                            'reference_score': denom, 'stored_reference_score': ref['stored_score'],
                            'reference_recompute_delta': denom - ref['stored_score'],
                            'pct_reference': 100 * score / denom if denom > 0 else None,
                            'unique_pairs': len(set(pair_key(p) for p in pairs[:k])),
                            'coord_error_sum_pixels': coord_error(pair, ref['pair']),
                            'tx1_y': pair[0][0], 'tx1_x': pair[0][1],
                            'tx2_y': pair[1][0], 'tx2_x': pair[1][1]})
    return out


def summarize_cross(rows):
    out = []
    groups = sorted(set((r['protocol'], r['k'], r['evaluated_metric']) for r in rows))
    for protocol, k, metric in groups:
        data = [r for r in rows if (r['protocol'], r['k'], r['evaluated_metric']) == (protocol, k, metric)]
        mean_p = float(np.mean([r['selected_score'] for r in data]))
        mean_g = float(np.mean([r['reference_score'] for r in data]))
        ratios = [r['pct_reference'] for r in data if r['pct_reference'] is not None]
        out.append({'protocol': protocol, 'k': k, 'evaluated_metric': metric,
                    'cities': len(data), 'mean_objective': mean_p, 'mean_reference': mean_g,
                    'ratio_of_means_pct_reference': 100 * mean_p / mean_g if mean_g > 0 else None,
                    'mean_per_city_pct_reference': float(np.mean(ratios)) if ratios else None,
                    'zero_reference_cities': len(data) - len(ratios),
                    'mean_unique_pairs': float(np.mean([r['unique_pairs'] for r in data])),
                    'mean_coord_error_sum_pixels': float(np.mean([r['coord_error_sum_pixels'] for r in data])),
                    'mean_abs_reference_recompute_delta': float(np.mean([abs(r['reference_recompute_delta']) for r in data]))})
    return out
