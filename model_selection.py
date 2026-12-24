"""Validation-only objectives and reproducible, vessel-balanced subsampling."""
from __future__ import annotations

import numpy as np


GROUPS = {
    'position': ('lon_mae', 'lon_rmse', 'lat_mae', 'lat_rmse', 'hav_mae_m', 'hav_rmse_m'),
    'land': ('lfr',),
    'speed': ('sog_mae_kn', 'sog_rmse_kn'),
    'heading': ('cog_mae_deg', 'cog_rmse_deg'),
    'kinematics': ('kin_mae_m', 'kin_rmse_m'),
}
METRICS = tuple(k for group in GROUPS.values() for k in group)


def balanced_indices(windows, ids, limit: int, seed: int) -> list[int]:
    """Round-robin vessels after seeded shuffling; never take first N files."""
    ids = list(ids)
    if limit <= 0 or limit >= len(ids):
        return ids
    rng = np.random.default_rng(seed)
    by_vessel = {}
    for i in ids:
        by_vessel.setdefault(windows[i].mmsi, []).append(i)
    groups = list(by_vessel.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    out = []
    while len(out) < limit:
        for group in groups:
            if group:
                out.append(group.pop())
                if len(out) == limit:
                    break
    return sorted(out)


def metric_score(by_ratio: dict, references: dict, weights='0.60,0.25,0.05,0.05,0.05',
                 ratio_weights=None) -> float:
    """All errors lower is better; CSI normalization is fixed per validation set.

    Floors prevent near-perfect CSI (especially zero LFR) from causing division
    by zero. Position and land-fall dominate, but other metrics still count.
    Ratios have equal weight unless ratio_weights (aligned with the sorted ratio
    keys, e.g. 0.2/0.3/0.5 to emphasize heavy missing) is given. The raw
    metrics and Pareto set must also be kept.
    """
    w = np.asarray([float(x) for x in str(weights).split(',')])
    if w.shape != (5,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError('metric_weights requires five finite nonnegative weights with positive sum')
    if ratio_weights is not None:
        ratios = sorted(by_ratio)
        if len(ratio_weights) != len(ratios) or not np.isfinite(ratio_weights).all() \
                or (np.asarray(ratio_weights) < 0).any() or sum(ratio_weights) <= 0:
            raise ValueError('ratio_weights must match the number of eval ratios, '
                             'be finite and nonnegative, with positive sum')
    values = {}
    for ratio, metrics in by_ratio.items():
        reference = references[ratio]
        groups = []
        for group in GROUPS.values():
            normalized = []
            for key in group:
                floor = (1e-5 if key.startswith(('lon_', 'lat_')) else
                         0.01 if key == 'lfr' else 0.1 if key.startswith('sog_') else 1.0)
                value = metrics[key]
                if not np.isfinite(value) or value < 0:
                    return float('inf')
                normalized.append(value / max(reference[key], floor))
            groups.append(np.mean(normalized))
        values[ratio] = float(np.dot(w / w.sum(), groups))
    if not values:
        raise ValueError('No validation metrics')
    if ratio_weights is None:
        return float(np.mean(list(values.values())))
    rw = {ratio: weight for ratio, weight in zip(sorted(values), ratio_weights)}
    total = sum(rw.values())
    return float(sum(values[ratio] * rw[ratio] for ratio in values) / total)


def pareto_indices(rows: list[dict]) -> list[int]:
    """Non-dominated rows across every metric AND every missing ratio."""
    if not rows:
        return []
    ratios = sorted(rows[0]['metrics'])
    matrix = np.array([[row['metrics'][r][k] for r in ratios for k in METRICS] for row in rows])
    return [i for i, v in enumerate(matrix) if np.isfinite(v).all() and not any(
        np.all(other <= v) and np.any(other < v) for j, other in enumerate(matrix) if j != i)]
