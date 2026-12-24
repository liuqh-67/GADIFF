"""Final point projection and per-window evaluation records (no segment checks)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ais_dataset import haversine_m


def project_final_missing(pred, miss, geo, tau_m, enabled=True):
    """Project only final missing positions; keep inputs and observations intact."""
    result = {key: np.asarray(value).copy() for key, value in pred.items()}
    miss = np.asarray(miss, dtype=bool)
    changed = 0
    if enabled and miss.any():
        lon, lat, changed = geo.project_positions(
            result['lon'][miss], result['lat'][miss], tau_m)
        result['lon'][miss], result['lat'][miss] = lon, lat
        if not np.all(geo.is_water_cell(result['lon'][miss], result['lat'][miss])):
            raise RuntimeError('Final raw-output projection left missing points outside water')
    return result, int(changed)


class CompletionWriter:
    """One JSON line per trajectory, published atomically per sampling repeat.

    Only evaluate() creates writers: training/validation never dump trajectories.
    Filenames use the existing evaluation tag and a numeric ratio/repeat; source
    window IDs are data, never filesystem paths.
    """

    def __init__(self, args, sampler, protocol, ratio, repeat):
        self.path = (Path(args.out_dir) / f'completions_d{args.dataset_type}_{args.tag}'
                     / protocol / f'r{ratio}_rep{repeat:03d}.jsonl')
        self.relative_path = self.path.relative_to(Path(args.out_dir)).as_posix()
        self.temp_path = self.path.with_suffix('.jsonl.tmp')
        ensemble = int(getattr(args, 'infer_ensemble', 0) or 0)
        actual_seed = 1000 + int(repeat) * (ensemble if protocol == 'raw' and ensemble > 0 else 1)
        self.metadata = {
            'schema_version': 1, 'dataset_type': int(args.dataset_type),
            'tag': args.tag, 'protocol': protocol, 'missing_ratio': float(ratio),
            'repeat': int(repeat), 'repeat_seed': 1000 + int(repeat),
            'sampling_seed': actual_seed,
            'model_path': os.path.abspath(args.model_path),
            'land_mask_path': os.path.abspath(args.land_mask_path),
            'map_grid': int(args.map_grid), 'tau_m': float(sampler.tau_m),
            'map_mode': getattr(args, 'map_mode', 'single'),
            'map_local_grid': int(getattr(args, 'map_local_grid', 128)),
            'map_local_km': float(getattr(args, 'map_local_km', 25.6)),
            'use_proj': bool(sampler.use_proj),
            'sampler': getattr(args, 'sampler', 'ddpm'),
            'eval_batch': int(args.eval_batch),
            'sampling_steps': (int(args.T) if getattr(args, 'sampler', 'ddpm') == 'ddpm'
                               else int(args.sampling_steps)),
            'repaint_loops': int(getattr(args, 'repaint_loops', 0)),
            'repaint_jump': int(getattr(args, 'repaint_jump', 25)),
            'final_raw_projection': protocol == 'raw' and bool(sampler.use_proj),
        }
        self.count = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.temp_path.open('w', encoding='utf-8')
        return self

    def write(self, index, window, pred, true, miss, metrics, geo,
              before_projection=None, projected_count=0):
        miss = np.asarray(miss, dtype=bool)
        length = len(miss)
        if window.time_s is None:
            time_s = np.arange(length, dtype=np.float64) * window.dt_s
            time_basis = 'relative_seconds'
        else:
            time_s = (np.asarray(window.time_s, dtype=np.float64)
                      if self.metadata['protocol'] == 'raw' else
                      np.linspace(window.time_s[0], window.time_s[-1], length))
            time_basis = 'source_timestamp_seconds_since_epoch'
        before = pred if before_projection is None else before_projection
        record = {
            **self.metadata, 'window_index': int(index),
            'window_id': str(window.window_id), 'mmsi': str(window.mmsi),
            'source_path': str(window.source_path), 'time_basis': time_basis,
            'time_s': time_s.tolist(), 'point_index': list(range(length)),
            'missing_mask': miss.tolist(),
            'true': {key: np.asarray(value).tolist() for key, value in true.items()},
            'pred': {key: np.asarray(value).tolist() for key, value in pred.items()},
            'metrics': metrics,
            'point_haversine_error_m': haversine_m(
                pred['lon'], pred['lat'], true['lon'], true['lat']).tolist(),
            'point_on_land': (~geo.is_water_cell(pred['lon'], pred['lat'])).tolist(),
            'final_projection_applied': self.metadata['final_raw_projection'],
            'final_projection_count': int(projected_count),
        }
        if before_projection is not None:
            record.update(
                before_final_projection={key: np.asarray(before[key]).tolist()
                                         for key in ('lon', 'lat')},
                point_on_land_before_final_projection=(
                    ~geo.is_water_cell(before['lon'], before['lat'])).tolist(),
                final_projection_distance_m=haversine_m(
                    before['lon'], before['lat'], pred['lon'], pred['lat']).tolist())
        self.file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self.count += 1

    def __exit__(self, exc_type, exc_value, traceback):
        self.file.close()
        if exc_type is None:
            os.replace(self.temp_path, self.path)
        else:
            self.temp_path.unlink(missing_ok=True)
        return False
