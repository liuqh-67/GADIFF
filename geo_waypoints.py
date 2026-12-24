"""Topology-level rerouting for trajectory completion: geodesic waypoints.

The in-loop chord constraint (sampler) pushes each violating position toward
its NEAREST water; in concave coastal geometry neighbouring pushes conflict
and the iteration stalls — the residual is a routing problem, not a depth
problem. This module solves the routing part discretely: between the legal
endpoints of a violating stretch it computes the shortest WATER path on the
land mask and injects a few interior path positions as pseudo-observed grid
states. The diffusion sampler then harmonizes a smooth trajectory through
them (RePaint already reconciles pseudo-observations), so the reroute is
realized by the network, not drawn by the search.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from land_mask_utils import M_PER_DEG_LAT, m_per_deg_lon

_SQRT2 = float(np.sqrt(2.0))


@dataclass(frozen=True)
class Waypoint:
    """One pseudo-observation: grid row k receives this physical state."""
    k: int
    lon: float
    lat: float
    sog_kn: float
    cog_deg: float


def _cells(sdf, lon, lat):
    j = np.clip(np.round((lon - sdf.lon_min) / (sdf.lon_max - sdf.lon_min)
                         * (sdf.W - 1)), 0, sdf.W - 1).astype(np.int64)
    i = np.clip(np.round((lat - sdf.lat_min) / (sdf.lat_max - sdf.lat_min)
                         * (sdf.H - 1)), 0, sdf.H - 1).astype(np.int64)
    return i, j


def water_path(sdf, lon_a, lat_a, lon_b, lat_b, pad_m=4000.0, max_cells=400):
    """Shortest water path A->B on the mask (8-connected A*, downsampled).

    Returns (path_lon, path_lat) ordered A..B, or None when either endpoint
    sits on land or no water route exists inside the padded bounding box."""
    land = sdf.land_mask
    ia, ja = _cells(sdf, lon_a, lat_a)
    ib, jb = _cells(sdf, lon_b, lat_b)
    if land[ia, ja] or land[ib, jb]:
        return None
    lat_mid = 0.5 * (lat_a + lat_b)
    mlon = m_per_deg_lon(lat_mid)
    dlon = (sdf.lon_max - sdf.lon_min) / (sdf.W - 1)
    dlat = (sdf.lat_max - sdf.lat_min) / (sdf.H - 1)
    i0, i1 = sorted((int(ia), int(ib)))
    j0, j1 = sorted((int(ja), int(jb)))
    pi = int(np.ceil(pad_m / (dlat * M_PER_DEG_LAT)))
    pj = int(np.ceil(pad_m / (dlon * mlon)))
    i0, i1 = max(0, i0 - pi), min(land.shape[0] - 1, i1 + pi)
    j0, j1 = max(0, j0 - pj), min(land.shape[1] - 1, j1 + pj)
    stride = max(1, int(np.ceil(max(i1 - i0, j1 - j0) / max_cells)))
    sub = land[i0:i1 + 1:stride, j0:j1 + 1:stride]
    sub_i = (ia - i0) // stride
    sub_j = (ja - j0) // stride
    sub_ib = (ib - i0) // stride
    sub_jb = (jb - j0) // stride
    H, W = sub.shape
    if sub[sub_i, sub_j] or sub[sub_ib, sub_jb]:
        return None
    cell_m = 0.5 * (stride * dlat * M_PER_DEG_LAT + stride * dlon * mlon)

    def h(i, j):
        di, dj = abs(i - sub_ib), abs(j - sub_jb)
        return cell_m * (di + dj + (_SQRT2 - 2.0) * min(di, dj))

    start, goal = (sub_i, sub_j), (sub_ib, sub_jb)
    came: dict = {}
    g = {start: 0.0}
    open_heap = [(h(*start), 0.0, start)]
    closed = np.zeros_like(sub, dtype=bool)
    found = False
    while open_heap:
        _, _, cur = heapq.heappop(open_heap)
        if cur == goal:
            found = True
            break
        if closed[cur]:
            continue
        closed[cur] = True
        ci, cj = cur
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < H and 0 <= nj < W) or sub[ni, nj] or closed[ni, nj]:
                    continue
                step = cell_m * (_SQRT2 if di and dj else 1.0)
                ng = g[cur] + step
                if ng < g.get((ni, nj), float('inf')):
                    g[(ni, nj)] = ng
                    came[(ni, nj)] = cur
                    heapq.heappush(open_heap, (ng + h(ni, nj), ng, (ni, nj)))
    if not found:
        return None
    cells = [goal]
    while cells[-1] != start:
        cells.append(came[cells[-1]])
    cells.reverse()
    ii = np.array([c[0] for c in cells], dtype=np.float64)
    jj = np.array([c[1] for c in cells], dtype=np.float64)
    plon = sdf.lon_min + (j0 + jj * stride) * dlon
    plat = sdf.lat_min + (i0 + ii * stride) * dlat
    return plon, plat


def waypoints_from_path(plon, plat, n_wp=3):
    """Interior path positions by arc-length fraction (skipping the tiny
    head/tail of the polyline so waypoints sit INSIDE the detour)."""
    seg = np.hypot((np.diff(plon) * m_per_deg_lon(np.mean(plat))),
                   np.diff(plat) * M_PER_DEG_LAT)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 0.0:
        return []
    fracs = np.linspace(0.2, 0.8, n_wp)
    return [(float(np.interp(f * total, s, plon)),
             float(np.interp(f * total, s, plat))) for f in fracs]


def _stretches(flag: np.ndarray):
    """Maximal True stretches of a 1-D boolean array as (start, end) pairs
    with end exclusive."""
    padded = np.concatenate([[False], flag, [False]]).astype(np.int8)
    diff = np.diff(padded)
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def augment_with_waypoints(conds, windows, probes, geo, n_wp=3,
                           max_stretches=2, sog_kn_range=(1.0, 25.0)):
    """Inject geodesic waypoints as pseudo-observed grid states (in place).

    probes[i] is a pass-A member prediction (physical lon/lat/sog/cog on the
    uniform grid) for window i. For every maximal violating stretch of the
    hidden raw positions (capped at the max_stretches widest ones), a water
    path is searched between the nearest legal raw neighbours — or the
    observed head/tail anchor when the stretch touches the gap edge — and
    n_wp interior path positions are written into cond rows at the grid
    times matching their arc-fraction. Speed/heading channels come from the
    path geometry so the pseudo-observations are kinematically consistent.
    Returns (n_windows_touched, n_waypoints_injected).
    """
    touched = injected = 0
    for i, w in enumerate(windows):
        c = conds[i]
        probe = probes[i]
        L = len(w.lon)
        s, e = c["s"], c["e"]
        tau = np.linspace(w.time_s[0], w.time_s[-1], L)
        tt = np.asarray(w.time_s[s:e], dtype=np.float64)
        rlo = np.interp(tt, tau, np.asarray(probe["lon"]))
        rla = np.interp(tt, tau, np.asarray(probe["lat"]))
        land = ~geo.is_water_cell(rlo, rla)
        if not land.any():
            continue
        pieces = sorted(_stretches(land), key=lambda ab: ab[1] - ab[0],
                        reverse=True)[:max_stretches]
        # legal anchor positions for stretches touching the gap edge
        plo = np.asarray(probe["lon"])
        pla = np.asarray(probe["lat"])
        rows = {}
        for p, q in pieces:
            t_a = tt[p - 1] if p > 0 else tau[c["a"]]
            lon_a = rlo[p - 1] if p > 0 else plo[c["a"]]
            lat_a = rla[p - 1] if p > 0 else pla[c["a"]]
            t_b = tt[q] if q < len(tt) else tau[c["b"]]
            lon_b = rlo[q] if q < len(tt) else plo[c["b"]]
            lat_b = rla[q] if q < len(tt) else pla[c["b"]]
            path = water_path(geo.sdf, lon_a, lat_a, lon_b, lat_b)
            if path is None:
                continue
            plon, plat = path
            span_s = max(1.0, float(t_b - t_a))
            arc = np.concatenate([[0.0], np.cumsum(np.hypot(
                np.diff(plon) * m_per_deg_lon(float(np.mean(plat))),
                np.diff(plat) * M_PER_DEG_LAT))])
            total = float(arc[-1])
            if total <= 0.0:
                continue
            sog = float(np.clip(1.94384 * total / span_s, *sog_kn_range))
            dt = float(t_b - t_a)
            for frac in np.linspace(0.25, 0.75, n_wp):
                t_wp = t_a + float(frac) * dt
                k = int(np.clip(np.round((t_wp - tau[0])
                                         / (tau[-1] - tau[0]) * (L - 1)), 0, L - 1))
                if c["m"][k] > 0.5 or k in rows:
                    continue
                wlon = float(np.interp(frac * total, arc, plon))
                wlat = float(np.interp(frac * total, arc, plat))
                # local bearing from the path tangent at this arc position
                i0 = int(np.searchsorted(arc, frac * total))
                i1 = min(i0 + 1, len(plon) - 1)
                i0 = max(i0 - 1, 0)
                cog = float(np.degrees(np.arctan2(
                    (plon[i1] - plon[i0]) * m_per_deg_lon(wlat),
                    (plat[i1] - plat[i0]) * M_PER_DEG_LAT)) % 360.0)
                rows[k] = Waypoint(k, wlon, wlat, sog, cog)
        if not rows:
            continue
        for k, wp in rows.items():
            c["y"][k, 0] = wp.lon
            c["y"][k, 1] = wp.lat
            c["y"][k, 2] = float(np.sin(np.radians(wp.cog_deg)))
            c["y"][k, 3] = float(np.cos(np.radians(wp.cog_deg)))
            c["y"][k, 4] = wp.sog_kn
            c["m"][k] = 1.0
        touched += 1
        injected += len(rows)
    return touched, injected
