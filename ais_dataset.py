"""AIS window loading, encoding and gap construction (paper Sec. 2.1 / 3.1).

Pipeline per window CSV (time,lon,lat,sog,cog; 60 irregular rows):
  1. uniform temporal resampling onto 60 equispaced timestamps
     ("时间重采样" of Sec. 3.1; dt = span/59 per window, known at train and
     inference time), linear for lon/lat/sog and unwrap-interpolate-wrap for
     COG;
  2. state encoding x_i = [lam, phi, sin(psi), cos(psi), v] with v = SOG in
     knots (reported unit; converted to m/s inside the kinematic loss);
  3. MinMax normalisation fitted on the training split.

Gaps (Sec. 2.1): a single centered continuous block G = {a+1..b-1}; training
draws the ratio from U[0.2, 0.8] with a small center jitter, evaluation uses
exactly centered gaps at the paper ratios 0.2 / 0.5 / 0.8.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

REQUIRED_COLUMNS = ["time", "lon", "lat", "sog", "cog"]
MS_PER_KNOT = 0.5144
M_PER_DEG_LAT = 111_320.0


def isotropic_factors(lon_span_deg: float, lat_span_deg: float,
                      lat_mid_deg: float) -> np.ndarray:
    """Per-channel rescaling that equalises metre-per-normalized-unit.

    Global per-channel MinMax maps lon and lat onto [0, 1] over the TRAINING
    region. When the region spans far more east-west than north-south (D1:
    lon ~16.9 deg vs lat ~6.1 deg, ~2x in metres), identical normalized noise
    turns into ~2x larger metre error in lon -- the measured lon/lat MAE
    imbalance (1.73x on D1 r0.8). Multiplying both scale_ and min_ of a
    channel by the same factor f rescales its normalized values to [0, f];
    choosing f so every position channel covers the geometric-mean span makes
    metre-per-unit identical for lon and lat. Returns (5,) factors
    [f_lon, f_lat, 1, 1, 1].
    """
    m_lon = M_PER_DEG_LAT * float(np.cos(np.radians(float(lat_mid_deg))))
    spans_m = np.array([float(lon_span_deg) * m_lon, float(lat_span_deg) * M_PER_DEG_LAT])
    if (spans_m <= 0).any():
        raise ValueError("training lon/lat spans must be positive")
    common = float(np.sqrt(spans_m[0] * spans_m[1]))
    factors = np.ones(5, dtype=np.float64)
    factors[:2] = spans_m / common
    return factors


@dataclass
class Window:
    """One resampled trajectory window in physical units."""
    lon: np.ndarray            # (L,) degrees
    lat: np.ndarray            # (L,) degrees
    sog: np.ndarray            # (L,) knots
    cog: np.ndarray            # (L,) degrees [0, 360)
    dt_s: float                # uniform grid step, seconds
    mmsi: str
    window_id: str = ""
    source_path: str = ""
    time_s: np.ndarray | None = None          # raw message times, seconds
    raw_lon: np.ndarray | None = None         # raw message values (L,)
    raw_lat: np.ndarray | None = None
    raw_sog: np.ndarray | None = None
    raw_cog: np.ndarray | None = None


def load_window_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    # Superset OK: processed2 NOAA windows append static-attribute columns
    # (vessel_type, length, width, draft, heading) for MGFormer; only the
    # five columns below are consumed anywhere in GADiff.
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{path}: missing columns {missing_cols}, got {list(df.columns)}")
    vals = df[["lon", "lat", "sog", "cog"]].to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError(f"{path}: non-finite values")
    if (np.abs(df.lon) > 180).any() or (np.abs(df.lat) > 90).any():
        raise ValueError(f"{path}: lon/lat out of range")
    if (df.sog < 0).any() or (df.cog < 0).any() or (df.cog >= 360).any():
        raise ValueError(f"{path}: sog/cog out of range")
    t = pd.to_datetime(df.time, format="mixed")
    if t.isna().any() or (np.diff(t.astype("int64")) <= 0).any():
        raise ValueError(f"{path}: timestamps not strictly increasing")
    return df


def resample_uniform(df: pd.DataFrame, n_points: int = 60) -> tuple[np.ndarray, ...]:
    """Interpolate onto a uniform time grid; returns (lon, lat, sog, cog, dt_s)."""
    t = pd.to_datetime(df.time, format="mixed").astype("int64").to_numpy(dtype=np.float64) / 1e9
    t0, t1 = float(t[0]), float(t[-1])
    span = t1 - t0
    if span <= 0:
        raise ValueError("window has zero time span")
    grid = np.linspace(t0, t1, n_points)
    lon = np.interp(grid, t, df.lon.to_numpy(np.float64))
    lat = np.interp(grid, t, df.lat.to_numpy(np.float64))
    sog = np.interp(grid, t, df.sog.to_numpy(np.float64))
    cog = np.degrees(np.interp(grid, t, np.unwrap(np.radians(df.cog.to_numpy(np.float64))))) % 360.0
    return lon, lat, sog, cog, span / (n_points - 1)


def haversine_m(lon1, lat1, lon2, lat2) -> np.ndarray:
    """Great-circle distance in metres (vectorised, degrees in)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class AISDataset:
    """Loads a train/test pair of window folders and encodes states."""

    def __init__(self, train_dir: str, test_dir: str | None, window: int = 60,
                 val_frac: float = 0.1, norm_mode: str = "minmax"):
        self.window = window
        self.train_windows = self._load_dir(train_dir, window)
        self.test_windows = self._load_dir(test_dir, window) if test_dir else []
        if not self.train_windows:
            raise FileNotFoundError(f"no valid CSVs under {train_dir}")
        if test_dir and not self.test_windows:
            raise FileNotFoundError(f"no valid CSVs under {test_dir}")

        # Vessel-level deterministic split (no MMSI spans train and val)
        val_set = {i for i, w in enumerate(self.train_windows)
                   if self._mmsi_is_val(w.mmsi, val_frac)}
        if not 0 < val_frac < 1:
            raise ValueError('val_frac must be in (0, 1)')
        # Resolve tiny-data hash edge cases BEFORE fitting normalization.
        vessels = sorted({w.mmsi for w in self.train_windows},
                         key=lambda s: hashlib.md5(s.encode()).hexdigest())
        if len(vessels) < 2:
            raise ValueError('Need at least two vessels for a disjoint train/validation split')
        if not val_set or len(val_set) == len(self.train_windows):
            n_val = max(1, min(len(vessels) - 1, round(len(vessels) * val_frac)))
            held_out = set(vessels[:n_val])
            val_set = {i for i, w in enumerate(self.train_windows) if w.mmsi in held_out}
        self.val_ids = sorted(val_set)
        self.train_ids = [i for i in range(len(self.train_windows)) if i not in val_set]

        self.scaler = MinMaxScaler()
        self.scaler.fit(np.concatenate(
            [self._phys_matrix(self.train_windows[i]) for i in self.train_ids]))
        # Normalized-space width of each channel ([0,1] for plain MinMax;
        # [0, f_c] after isotropic rescaling). Consumed by observed_clip.
        self.channel_span_ = np.ones(5, dtype=np.float64)
        if norm_mode == "iso":
            self._apply_isotropic_norm()
        elif norm_mode != "minmax":
            raise ValueError(f"unknown norm_mode {norm_mode!r}")

    def _apply_isotropic_norm(self) -> None:
        """Rescale lon/lat channels so metre-per-normalized-unit is equal.

        Pure affine change of scale_/min_ (both multiplied by the channel
        factor), so transform/inverse_transform and every downstream
        consumer of the scaler are unaffected apart from the (intended)
        change of per-channel spread.
        """
        ranges = np.asarray(self.scaler.data_range_, dtype=np.float64)
        lats = np.concatenate([self.train_windows[i].lat for i in self.train_ids])
        factors = isotropic_factors(ranges[0], ranges[1], float(np.mean(lats)))
        self.scaler.min_ = np.asarray(self.scaler.min_, dtype=np.float64) * factors
        self.scaler.scale_ = np.asarray(self.scaler.scale_, dtype=np.float64) * factors
        self.channel_span_ = factors.copy()

    @classmethod
    def from_prepared_raw(cls, train_dir, test_dir, window=60, val_frac=.1,
                          norm_mode="minmax"):
        """Read materialized variable-length training CSVs, retaining the original
        reference normalization and vessel-level validation split.

        No raw parquet scan or second cleaning pass is performed at training time.
        Validation references still come from the unchanged sampled dataset.
        """
        folder = Path(train_dir).resolve()
        marker = folder.parent/'dataset_manifest.json'
        if not marker.exists():
            raise FileNotFoundError(f'{marker} missing; run prepare_raw_dataset.py first')
        metadata = json.loads(marker.read_text(encoding='utf-8'))
        if metadata.get('format') != 'ceaj_clean_raw_v1' or not metadata.get('complete'):
            raise ValueError('Prepared raw dataset is incomplete or has an unsupported format')
        sid = folder.name.removeprefix('train')
        manifest = json.loads((folder.parent/f'manifest_{sid}.json').read_text(encoding='utf-8'))
        reference = (folder.parent/manifest['reference_train_dir']).resolve()
        if not reference.is_dir():
            reference = Path(manifest['source_train'])
        data = cls(str(reference), test_dir, window=window, val_frac=val_frac,
                   norm_mode=norm_mode)
        expected = {r['file']: r for r in manifest['windows'] if r['output_points'] > 0}
        actual = {p.name for p in folder.glob('*.csv')}
        if actual != set(expected):
            raise ValueError('Prepared training files differ from the generation manifest')
        raw = {}
        for i in data.train_ids:
            w = data.train_windows[i]
            name = w.window_id+'.csv'
            if name not in expected:
                continue
            path = folder/name
            frame = load_window_csv(str(path))
            ts = pd.to_datetime(frame.time, format='mixed').to_numpy(dtype='datetime64[ns]').astype(np.int64)/1e9
            record = expected[name]
            if (len(frame) < 5 or len(frame) != record['output_points'] or
                    ts[0] != record['start_s'] or ts[-1] != record['end_s'] or
                    'mmsi' not in frame or not (frame.mmsi.astype(str) == w.mmsi).all()):
                raise ValueError(f'Prepared window does not match its MMSI/time scope: {path}')
            raw[i] = Window(lon=frame.lon.to_numpy(np.float64), lat=frame.lat.to_numpy(np.float64),
                            sog=frame.sog.to_numpy(np.float64), cog=frame.cog.to_numpy(np.float64),
                            dt_s=float(np.diff(ts).mean()), mmsi=w.mmsi, window_id=w.window_id,
                            source_path=str(path), time_s=ts)
        if not raw:
            raise ValueError('No prepared raw windows in the optimization split')
        data.raw_train_windows = raw
        data.raw_training_stats = dict(source='prepared_csv', directory=str(folder),
            available_windows=len(raw), reference_train_windows=len(data.train_ids),
            validation_windows=len(data.val_ids), generation_status_counts=manifest['status_counts'],
            missing_policy=metadata['missing_policy'])
        return data

    # ------------------------------------------------------------- loading
    @staticmethod
    def _load_dir(folder: str, window: int = 60) -> list[Window]:
        out = []
        for path in sorted(Path(folder).glob("*.csv")):
            try:
                df = load_window_csv(str(path))
                if len(df) < 3:
                    raise ValueError("fewer than 3 rows")
                t_raw = pd.to_datetime(df.time, format="mixed").astype(
                    "int64").to_numpy(np.float64) / 1e9
                lon, lat, sog, cog, dt = resample_uniform(df, window)
                out.append(Window(lon=lon, lat=lat, sog=sog, cog=cog, dt_s=dt,
                                  mmsi=path.stem.split("_")[0], window_id=path.stem,
                                  source_path=str(path.resolve()), time_s=t_raw,
                                  raw_lon=df.lon.to_numpy(np.float64),
                                  raw_lat=df.lat.to_numpy(np.float64),
                                  raw_sog=df.sog.to_numpy(np.float64),
                                  raw_cog=df.cog.to_numpy(np.float64)))
            except Exception as exc:  # noqa: BLE001 - a bad file must not kill the run
                print(f"[data] skipping {path.name}: {exc}")
        return out

    @staticmethod
    def _mmsi_is_val(mmsi: str, val_frac: float) -> bool:
        h = int(hashlib.md5(mmsi.encode("utf-8")).hexdigest()[:8], 16) % 100
        return h < int(round(val_frac * 100))

    # ------------------------------------------------------------ encoding
    @staticmethod
    def _phys_matrix(w: Window) -> np.ndarray:
        """(L, 5) physical-state matrix [lon, lat, sin, cos, sog_knots]."""
        cog_rad = np.radians(w.cog)
        return np.column_stack([w.lon, w.lat, np.sin(cog_rad), np.cos(cog_rad), w.sog])

    def encode(self, w: Window) -> np.ndarray:
        return self.scaler.transform(self._phys_matrix(w)).astype(np.float32)

    def decode(self, X: np.ndarray) -> dict:
        """(N, L, 5) normalized -> physical dict (cog recovered via atan2)."""
        was_2d = X.ndim == 2
        X = X[None, ...] if was_2d else X
        Z = self.scaler.inverse_transform(
            np.asarray(X, dtype=np.float64).reshape(-1, 5)).reshape(X.shape)
        cog = np.degrees(np.arctan2(Z[..., 2], Z[..., 3])) % 360.0
        out = {"lon": Z[..., 0], "lat": Z[..., 1],
               "sog": np.clip(Z[..., 4], 0.0, None), "cog": cog}
        if was_2d:
            return {k: v[0] for k, v in out.items()}
        return out

    # -------------------------------------------------------- gap creation
    @staticmethod
    def centered_gap(L: int, ratio: float, jitter: int = 0, rng: random.Random | None = None):
        """0-indexed centered continuous gap.

        Returns (head, K): gap = [head, head+K), endpoints a = head-1,
        b = head+K.  At least 2 observed points remain on each side.
        """
        K = int(round(ratio * L))
        K = max(1, min(K, L - 4))
        head = (L - K) // 2
        if jitter and rng is not None:
            head += rng.randint(-jitter, jitter)
        head = max(2, min(head, L - K - 2))
        return head, K

    def compute_loc_window_m(self, ratio: float = 0.8, factor: float = 1.5) -> float:
        """Auto length l of the local map window (paper Sec. 2.2).

        l = factor * p99(|p_b - p_a| at ``ratio`` over the train split),
        rounded up to the next 10 km -- sized to cover the reachable range of
        the largest training gap.
        """
        spans = []
        for i in self.train_ids:
            w = self.train_windows[i]
            head, K = self.centered_gap(len(w.lon), ratio)
            a, b = head - 1, head + K
            spans.append(haversine_m(w.lon[a], w.lat[a], w.lon[b], w.lat[b]))
        p99 = float(np.percentile(spans, 99))
        return max(10_000.0, float(np.ceil(p99 * factor / 10_000.0) * 10_000.0))
