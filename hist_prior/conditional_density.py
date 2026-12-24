"""Conditional route density rho(p|C) from observed-context retrieval.

Implements GPT proposal steps 1-2 (2026-10-01): retrieve historical
train-corpus segments matching the OBSERVED gap context (both anchors'
position/heading/speed + gap duration), then build a KDE over the matched
sub-segments:

    rho(p|C) = sum_k w_k / N_k * sum_j K_h(p - p_kj),   sum_k w_k = 1

Library invariants (leakage protocol):
  - corpus = train-split segments only (test MMSIs absent by construction);
  - condition C consumes observed points only, never hidden truth;
  - no match -> caller falls back to "no prior" for the window.

Pre-screen evidence (kept final-method completions, grid truth points):
  truth coverage at rho>=0.3: D1 88.1% vs 5.8% (global field),
  p2 91.0% vs 28.5%; cold-point rescue (global<0.05 -> rho_C>=0.3):
  D1 65%, p2 82%.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

M_PER_DEG_LAT = 111320.0
NEAR_CAP = 8            # nearest corpus points per anchor region
MIN_SEG_PTS = 8         # usable sub-segment length in corpus points
RESAMPLE_M = 250.0      # arclength resampling of matched sub-segments


def m_per_deg_lon(lat: float) -> float:
    return 111320.0 * float(np.cos(np.radians(lat)))


def unit(ax, ay):
    n = np.hypot(ax, ay)
    return (ax / max(n, 1e-9), ay / max(n, 1e-9))


class ConditionalDensityPrior:
    """Retrieval + KDE over the train-split segment corpus."""

    CELL_DEG = 0.03      # ~3 km spatial-hash cells

    def __init__(self, corpus_path: str, radius_m: float = 3000.0,
                 top_k: int = 12, tau: float = 0.5,
                 cell_m: float = 200.0, sigma_m: float = 1200.0):
        d = np.load(corpus_path)
        lon = d['points_lon'].astype(np.float64)
        lat = d['points_lat'].astype(np.float64)
        off = d['traj_offsets']
        self.segments = []
        for s, e in zip(off[:-1], off[1:]):
            if e - s >= MIN_SEG_PTS:
                self.segments.append({
                    'lon': lon[s:e], 'lat': lat[s:e],
                    'sog': d['points_sog'][s:e].astype(np.float64),
                    'sin': d['sin_cog'][s:e].astype(np.float64),
                    'cos': d['cos_cog'][s:e].astype(np.float64)})
        self.radius_m = float(radius_m)
        self.top_k = int(top_k)
        self.tau = float(tau)
        self.cell_m = float(cell_m)
        self.sigma_m = float(sigma_m)
        self.hash: dict = {}
        for si, seg in enumerate(self.segments):
            for c in set(zip(*self._cell(seg['lon'], seg['lat']))):
                self.hash.setdefault(c, []).append(si)

    # ------------------------------------------------------------- index
    def _cell(self, lon, lat):
        return (np.floor(np.asarray(lon) / self.CELL_DEG).astype(int),
                np.floor(np.asarray(lat) / self.CELL_DEG).astype(int))

    def _near(self, lon, lat):
        """seg_id -> nearest point indices within radius of the anchor."""
        rc = int(self.radius_m / M_PER_DEG_LAT / self.CELL_DEG) + 1
        ci, cj = self._cell([lon], [lat])
        out = {}
        for di in range(-rc, rc + 1):
            for dj in range(-rc, rc + 1):
                for si in self.hash.get((int(ci[0] + di), int(cj[0] + dj)), ()):
                    seg = self.segments[si]
                    mlon = m_per_deg_lon(lat)
                    d2 = ((seg['lon'] - lon) * mlon) ** 2 + \
                         ((seg['lat'] - lat) * M_PER_DEG_LAT) ** 2
                    idx = np.nonzero(d2 <= self.radius_m ** 2)[0]
                    if idx.size:
                        out[si] = idx[np.argsort(d2[idx])[:NEAR_CAP]]
        return out

    def _heading(self, seg, i):
        i0, i1 = max(0, i - 1), min(len(seg['lon']) - 1, i + 1)
        mlon = m_per_deg_lon(seg['lat'][i])
        return unit((seg['lon'][i1] - seg['lon'][i0]) * mlon,
                    (seg['lat'][i1] - seg['lat'][i0]) * M_PER_DEG_LAT)

    # ---------------------------------------------------------- retrieval
    def retrieve(self, head: dict, tail: dict, dt_s: float):
        """Top-K (seg_id, span, weight) matching the observed context.

        head/tail: {'lon','lat','ux','uy','sog'} — observed anchor dicts;
        dt_s: gap duration in seconds. Criteria (GPT step 1): pass near
        both anchors in time order, entry/exit direction match, speed
        match, implied travel time consistent with the gap duration."""
        cand_h = self._near(head['lon'], head['lat'])
        if not cand_h:
            return []
        cand_t = self._near(tail['lon'], tail['lat'])
        best = {}
        for si, idx_h in cand_h.items():
            idx_t = cand_t.get(si)
            if idx_t is None:
                continue
            seg = self.segments[si]
            best_cost, best_span = 1e9, None
            for i in idx_h:
                hs = self._heading(seg, int(i))
                c_dir_h = 1.0 - 0.5 * (hs[0] * head['ux'] + hs[1] * head['uy'])
                for j in idx_t:
                    if j <= i + 4:
                        continue
                    span = slice(int(i), int(j) + 1)
                    mlat_v = m_per_deg_lon(float(seg['lat'][span].mean()))
                    d_arc = float(np.hypot(
                        np.diff(seg['lon'][span]) * mlat_v,
                        np.diff(seg['lat'][span]) * M_PER_DEG_LAT).sum())
                    v = max(float(seg['sog'][span].mean()) * 0.5144, 1.0)
                    c_dur = abs(d_arc / v - dt_s) / max(dt_s, 1.0)
                    c_sog = abs(float(seg['sog'][span].mean())
                                - head['sog']) / max(head['sog'], 1.0)
                    ht = self._heading(seg, int(j))
                    c_dir_t = 1.0 - 0.5 * (ht[0] * tail['ux'] + ht[1] * tail['uy'])
                    cost = (0.35 * (c_dir_h + c_dir_t) + 0.2 * min(c_sog, 2.0)
                            + 0.45 * min(c_dur, 2.0))
                    if cost < best_cost:
                        best_cost, best_span = cost, span
            if best_span is not None:
                best[si] = (best_cost, best_span)
        ranked = sorted(best.items(), key=lambda kv: kv[1][0])[:self.top_k]
        if not ranked:
            return []
        costs = np.array([c for _, (c, _) in ranked])
        w = np.exp(-(costs - costs.min()) / self.tau)
        w /= w.sum()
        return [(si, span, float(wk)) for (si, (_, span)), wk in zip(ranked, w)]

    # ---------------------------------------------------------------- kde
    def build(self, head: dict, tail: dict, dt_s: float,
              context_lon, context_lat, margin_deg: float = 3.0 / 111.0):
        """(grid, lon_c, lat_c) of rho(p|C) over the matched spans + context
        bbox, q99-normalized; None when retrieval finds nothing."""
        matched = self.retrieve(head, tail, dt_s)
        if not matched:
            return None
        seg_lon = np.concatenate([self.segments[si]['lon'][span]
                                  for si, span, _ in matched])
        seg_lat = np.concatenate([self.segments[si]['lat'][span]
                                  for si, span, _ in matched])
        lo0 = min(float(seg_lon.min()), float(np.min(context_lon))) - margin_deg
        lo1 = max(float(seg_lon.max()), float(np.max(context_lon))) + margin_deg
        la0 = min(float(seg_lat.min()), float(np.min(context_lat))) - margin_deg
        la1 = max(float(seg_lat.max()), float(np.max(context_lat))) + margin_deg
        mlon = m_per_deg_lon(0.5 * (la0 + la1))
        nx = max(int((lo1 - lo0) * mlon / self.cell_m) + 1, 2)
        ny = max(int((la1 - la0) * M_PER_DEG_LAT / self.cell_m) + 1, 2)
        grid = np.zeros((ny, nx))
        for si, span, wk in matched:
            seg = self.segments[si]
            x = (seg['lon'][span] - lo0) * mlon
            y = (seg['lat'][span] - la0) * M_PER_DEG_LAT
            cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x),
                                                            np.diff(y)))])
            n = max(int(cum[-1] / RESAMPLE_M), 2)
            t = np.linspace(0, cum[-1], n)
            xi = np.interp(t, cum, x) / self.cell_m
            yi = np.interp(t, cum, y) / self.cell_m
            np.add.at(grid, (yi.astype(int).clip(0, ny - 1),
                             xi.astype(int).clip(0, nx - 1)), wk / n)
        grid = gaussian_filter(grid, sigma=self.sigma_m / self.cell_m,
                               mode='constant')
        q99 = float(np.quantile(grid, 0.99))
        lon_c = lo0 + np.arange(nx) * self.cell_m / mlon
        lat_c = la0 + np.arange(ny) * self.cell_m / M_PER_DEG_LAT
        return grid / max(q99, 1e-9), lon_c, lat_c

    @staticmethod
    def query(built, lon, lat):
        """Nearest-cell rho values (200 m cells under 1.2 km smoothing)."""
        if built is None:
            return np.zeros(np.broadcast(np.asarray(lon), np.asarray(lat)).shape)
        grid, lon_c, lat_c = built
        fi = np.clip(((np.asarray(lat) - lat_c[0]) / (lat_c[1] - lat_c[0])).round(),
                     0, grid.shape[0] - 1).astype(int)
        fj = np.clip(((np.asarray(lon) - lon_c[0]) / (lon_c[1] - lon_c[0])).round(),
                     0, grid.shape[1] - 1).astype(int)
        return grid[fi, fj]
