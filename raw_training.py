"""Recover original AIS points within existing training windows only.

Validation/test windows remain unchanged. Unequal lengths are microbatched
without padding, so GroupNorm never sees artificial observations.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, default_collate

from ais_dataset import AISDataset, Window, load_window_csv, haversine_m


def timestamp_seconds(values):
    # Explicit ns conversion also works with pandas' us-resolution datetimes.
    return pd.to_datetime(values, format='mixed').to_numpy(dtype='datetime64[ns]').astype(np.int64) / 1e9


def clean_raw_points(frame, max_sog_kn=60., max_implied_kn=80.):
    """Conservative physical checks; no smoothing or interpolation of labels.

    Drop isolated jumps when the two neighbours form a plausible bridge, then
    remove remaining points unreachable from the previous accepted point.
    Short-interval positional jitter gets a 100 m displacement allowance.
    """
    if max_sog_kn <= 0 or max_implied_kn <= 0:
        raise ValueError('Raw speed limits must be positive')
    size = len(frame)
    cols = ['t_s', 'lon', 'lat', 'sog', 'cog']
    values = frame[cols].to_numpy(np.float64)
    valid = (np.isfinite(values).all(1) & (np.abs(values[:, 1]) <= 180)
             & (np.abs(values[:, 2]) <= 90) & (values[:, 3] >= 0)
             & (values[:, 3] <= max_sog_kn) & (values[:, 4] >= 0) & (values[:, 4] < 360))
    clean = frame.loc[valid, cols].drop_duplicates('t_s', keep='first').sort_values('t_s')
    arr = clean.to_numpy(np.float64)
    limit_ms = max_implied_kn * .5144

    def reachable(a, b):
        return haversine_m(a[1], a[2], b[1], b[2]) <= limit_ms * (b[0]-a[0]) + 100.

    # Revisit neighbours after a removal; handles consecutive isolated spikes.
    keep = []
    for row in arr:
        keep.append(row)
        while len(keep) >= 3 and not reachable(keep[-3], keep[-2]) \
                and not reachable(keep[-2], keep[-1]) and reachable(keep[-3], keep[-1]):
            keep.pop(-2)
    accepted = []
    for row in keep:
        if not accepted or reachable(accepted[-1], row):
            accepted.append(row)
    result = pd.DataFrame(accepted, columns=cols)
    return result, size-len(result)


def recover_raw_windows(data, raw_dir, excluded_dir=None, ids=None,
                        max_sog_kn=60., max_implied_kn=80.):
    """Join raw parquet to train-only MMSI/time scopes; retain sampled anchors.

    Existing sampled timestamps take precedence over float32 raw duplicates.
    A window with no additional valid raw points is excluded, never silently
    substituted with a sampled window. Skip any training window overlapping a
    held-out time interval of the same vessel, even if its sampled rows differ.
    """
    import duckdb

    ids = list(data.train_ids if ids is None else ids)
    if not set(ids).issubset(data.train_ids):
        raise ValueError('Raw recovery may only use training-subset ids')
    files = sorted(str(p.resolve()) for p in Path(raw_dir).glob('*.parquet'))
    if not files:
        raise FileNotFoundError(f'No raw parquet files under {raw_dir}')
    anchors, scopes = {}, []
    for i in ids:
        w = data.train_windows[i]
        frame = load_window_csv(w.source_path)
        times = timestamp_seconds(frame.time)
        anchors[i] = (frame, times)
        scopes.append((i, int(w.mmsi), times[0], times[-1]))
    excluded = defaultdict(list)
    wanted_mmsi = {str(row[1]) for row in scopes}
    # Only metadata (MMSI/time) is read from the held-out files, never labels.
    if excluded_dir:
        for path in sorted(Path(excluded_dir).glob('*.csv')):
            mmsi = path.stem.split('_')[0]
            if mmsi in wanted_mmsi:
                ts = timestamp_seconds(pd.read_csv(path, usecols=['time']).time)
                excluded[mmsi].append((ts[0], ts[-1]))
    safe = [s for s in scopes if not any(
        s[2] <= end and s[3] >= start for start, end in excluded[str(s[1])])]
    stats = dict(requested_windows=len(ids), excluded_overlap=len(scopes)-len(safe),
                 recovered_windows=0, no_extra_raw=[], raw_dir=str(Path(raw_dir).resolve()),
                 excluded_dir=str(excluded_dir) if excluded_dir else None,
                 removed_points=0, rejected_endpoints=[], max_sog_kn=max_sog_kn,
                 max_implied_kn=max_implied_kn)
    if not safe:
        return {}, stats
    scope_frame = pd.DataFrame(safe, columns=['window_index', 'mmsi', 'start_s', 'end_s'])
    with duckdb.connect() as con:
        con.execute('SET threads=4')
        con.register('scopes', scope_frame)
        rows = con.execute('''
            SELECT s.window_index, r.t_s, r.LON AS lon, r.LAT AS lat,
                   r.SOG AS sog, r.COG AS cog
            FROM read_parquet(?) r JOIN scopes s
              ON r.MMSI = s.mmsi AND r.t_s BETWEEN s.start_s AND s.end_s
            WHERE isfinite(r.LON) AND isfinite(r.LAT)
              AND isfinite(r.SOG) AND isfinite(r.COG)
              AND abs(r.LON) <= 180 AND abs(r.LAT) <= 90
              AND r.SOG >= 0 AND r.COG >= 0 AND r.COG < 360
            ORDER BY s.window_index, r.t_s, r.LON, r.LAT, r.SOG, r.COG
        ''', [files]).df()
    groups = {int(i): g for i, g in rows.groupby('window_index')}
    recovered = {}
    for i, _, _, _ in safe:
        frame, times = anchors[i]
        raw = groups.get(i, pd.DataFrame(columns=['t_s', 'lon', 'lat', 'sog', 'cog']))
        # Preserve original anchors, add only original points BETWEEN them.
        base = frame[['lon', 'lat', 'sog', 'cog']].copy()
        base['t_s'] = times
        merged = (pd.concat([base, raw.drop(columns=['window_index'], errors='ignore')], ignore_index=True)
                  if len(raw) else base)
        merged = merged.drop_duplicates('t_s', keep='first').sort_values('t_s')
        merged, removed = clean_raw_points(merged, max_sog_kn, max_implied_kn)
        stats['removed_points'] += removed
        # A changed endpoint would alter the physical duration of the experiment.
        if len(merged) < 5 or merged.t_s.iloc[0] != times[0] or merged.t_s.iloc[-1] != times[-1]:
            stats['rejected_endpoints'].append(data.train_windows[i].window_id)
            continue
        if len(merged) <= len(frame) or not (~merged.t_s.isin(times)).any():
            stats['no_extra_raw'].append(data.train_windows[i].window_id)
            continue
        ts = merged.t_s.to_numpy(np.float64)
        w = data.train_windows[i]
        recovered[i] = Window(lon=merged.lon.to_numpy(np.float64), lat=merged.lat.to_numpy(np.float64),
                              sog=merged.sog.to_numpy(np.float64), cog=merged.cog.to_numpy(np.float64),
                              dt_s=float(np.diff(ts).mean()), mmsi=w.mmsi, window_id=w.window_id,
                              source_path=w.source_path, time_s=ts)
    lengths = [len(w.lon) for w in recovered.values()]
    stats.update(recovered_windows=len(recovered), total_points=sum(lengths),
                 length_min=min(lengths, default=0), length_max=max(lengths, default=0),
                 length_median=float(np.median(lengths)) if lengths else 0,
                 window_ids=[data.train_windows[i].window_id for i in recovered])
    return recovered, stats


class RawGapWindowDataset(Dataset):
    def __init__(self, windows, data, ratio_min=.2, ratio_max=.8, jitter=2, seed=42):
        self.X = [data.encode(w) for w in windows]
        self.times = [w.time_s for w in windows]
        if any(t is None or len(t) < 5 or not np.all(np.diff(t) > 0) for t in self.times):
            raise ValueError('Raw windows need at least five strictly increasing timestamps')
        self.ratio_min, self.ratio_max = ratio_min, ratio_max
        self.jitter, self.seed, self.epoch = jitter, seed, 0
        self.reference_length = data.window

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, times = self.X[i], self.times[i]
        rng = random.Random((self.seed * 1_000_003 + self.epoch * 1009 + i) % (2**31))
        ratio = rng.uniform(self.ratio_min, self.ratio_max)
        head, count = AISDataset.centered_gap(self.reference_length, ratio, self.jitter, rng)
        # Same physical-time gap as the sampled reference, bounded halfway
        # between visible and missing timestamps on its uniform time grid.
        step = (times[-1] - times[0]) / (self.reference_length - 1)
        left = times[0] + (head - .5) * step
        right = times[0] + (head + count - .5) * step
        start = max(2, min(int(np.searchsorted(times, left)), len(times)-3))
        stop = max(start+1, min(int(np.searchsorted(times, right)), len(times)-2))
        y = x.copy()
        y[start:stop] = 0
        m = np.ones(len(x), np.float32)
        m[start:stop] = 0
        return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m),
                start-1, stop, torch.from_numpy(np.diff(times).astype(np.float32)))


def collate_by_length(samples):
    groups = defaultdict(list)
    for sample in samples:
        groups[len(sample[0])].append(sample)
    return [default_collate(group) for group in groups.values()]


def microbatches(batch):
    return [batch] if torch.is_tensor(batch[0]) else batch
