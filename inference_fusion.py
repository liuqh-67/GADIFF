"""Inference-time fusion for the raw-message protocol (GADiff v3-lite).

Three post-sampling steps, all consuming ONLY observed inputs (never hidden
ground truth, never external support data such as density priors):

  ensemble  pointwise mean of K sampled trajectories — the posterior-mean
            estimate of the conditional diffusion, which minimizes the
            sampling-noise component of the error
  taper     cosine-weighted correction of the anchor mismatch: the fused curve
            is forced to connect continuously with the observed prefix/suffix
  hermmix   adaptive fusion with a cubic-Hermite kinematic baseline built
            from the two gap anchors' positions, SOG and COG (dead-reckoning
            tangents); the fusion weight per missing ratio is fitted on
            VALIDATION windows only, never on test windows

Short gaps are dominated by local kinematics (interpolation is near-optimal),
long gaps by the learned route prior; w(ratio) captures exactly that tradeoff.
"""
import math

import numpy as np

KN2MS = 0.5144
M_PER_DEG_LAT = 110574.0
M_PER_DEG_LON_EQ = 111320.0


def anchors_raw(miss_raw: np.ndarray):
    """(missing indices, last observed index, first observed index) or None."""
    idx = np.where(miss_raw)[0]
    if idx.size == 0 or idx[0] == 0 or idx[-1] == len(miss_raw) - 1:
        return None
    return idx, int(idx[0]) - 1, int(idx[-1]) + 1


def hermite_gap(t, lon, lat, sog, cog, miss, a, b):
    """Cubic Hermite on [t_a, t_b]; tangents from anchor SOG/COG (observed).

    Returns {"lon", "lat"} evaluated at the missing times, or None when the
    anchor times degenerate.
    """
    ta, tb = t[a], t[b]
    h = tb - ta
    if h <= 0:
        return None
    s = (t[miss] - ta) / h
    h00 = 2 * s ** 3 - 3 * s ** 2 + 1
    h10 = s ** 3 - 2 * s ** 2 + s
    h01 = -2 * s ** 3 + 3 * s ** 2
    h11 = s ** 3 - s ** 2
    out = {}
    for key in ("lon", "lat"):
        if key == "lon":
            d = []
            for i in (a, b):
                v = sog[i] * KN2MS * math.sin(math.radians(cog[i]))
                d.append(v / (M_PER_DEG_LON_EQ * math.cos(math.radians(lat[i]))))
        else:
            d = [sog[i] * KN2MS * math.cos(math.radians(cog[i])) / M_PER_DEG_LAT
                 for i in (a, b)]
        src = lon if key == "lon" else lat
        ya, yb = src[a], src[b]
        out[key] = h00 * ya + h10 * h * d[0] + h01 * yb + h11 * h * d[1]
    return out


def taper_correct(t, gap_t, gap_lon, gap_lat, obs_lon, obs_lat, a, b):
    """Cosine-tapered anchor-mismatch correction (validated offline).

    The model curve's edge values (linear extrapolation of its first/last
    hidden points to the anchor times) are compared with the observed anchor
    positions; the mismatch is blended out with a cosine window that is 1 at
    the gap edges and 0 in the middle. Only observed anchors enter here.
    """
    ya_mod = np.interp(t[a], gap_t, gap_lon)
    yb_mod = np.interp(t[b], gap_t, gap_lon)
    xa_mod = np.interp(t[a], gap_t, gap_lat)
    xb_mod = np.interp(t[b], gap_t, gap_lat)
    s = (gap_t - t[a]) / (t[b] - t[a])
    w = 0.5 * (1.0 + np.cos(np.pi * s))
    clon = ((obs_lon[a] + (obs_lon[b] - obs_lon[a]) * s)
            - (ya_mod + (yb_mod - ya_mod) * s))
    clat = ((obs_lat[a] + (obs_lat[b] - obs_lat[a]) * s)
            - (xa_mod + (xb_mod - xa_mod) * s))
    return gap_lon + w * clon, gap_lat + w * clat


def _channel_weight(w_herm, key):
    """Accept a scalar weight or a {"lon","lat"} pair; return per-channel."""
    if isinstance(w_herm, dict):
        return float(w_herm.get(key, 0.0))
    return float(w_herm)


def fuse_window(w, cond, pred_full, w_herm=0.0, use_taper=True, geo=None):
    """Apply taper (+ optional per-channel Hermite blend) to one raw prediction.

    w_herm may be a scalar or {"lon": w_lon, "lat": w_lat}: the two position
    channels get independently fitted fusion weights (validation-side),
    because the interpolant and the learned prior dominate different
    channels at different ratios. Returns a copy; the input is not mutated.

    geo (optional) enables the do-no-harm water gate: the taper and Hermite
    mix pull the gap edges toward the anchor chord, which crosses concave
    coastlines even when both the ensemble route and the anchors are in
    water; wherever the fusion result falls on land while the pre-fusion
    ensemble position was in water, the point reverts to the ensemble value.
    """
    miss_raw = cond["miss_raw"]
    anc = anchors_raw(miss_raw)
    if anc is None:
        return pred_full
    idx, a, b = anc
    t = np.asarray(w.time_s)
    gap_t = t[idx]
    glon = np.asarray(pred_full["lon"], dtype=np.float64)[idx].copy()
    glat = np.asarray(pred_full["lat"], dtype=np.float64)[idx].copy()
    pre_lon, pre_lat = glon.copy(), glat.copy()
    if use_taper:
        glon, glat = taper_correct(t, gap_t, glon, glat,
                                   np.asarray(w.raw_lon), np.asarray(w.raw_lat),
                                   a, b)
    wl = _channel_weight(w_herm, "lon")
    wt = _channel_weight(w_herm, "lat")
    if wl > 0.0 or wt > 0.0:
        hg = hermite_gap(t, np.asarray(w.raw_lon), np.asarray(w.raw_lat),
                         np.asarray(w.raw_sog), np.asarray(w.raw_cog), idx, a, b)
        if hg is not None:
            if wl > 0.0:
                glon = wl * hg["lon"] + (1.0 - wl) * glon
            if wt > 0.0:
                glat = wt * hg["lat"] + (1.0 - wt) * glat
    if geo is not None:
        pre_water = geo.sdf.query_np(pre_lon, pre_lat) >= 0.0
        post_land = geo.sdf.query_np(glon, glat) < 0.0
        revert = post_land & pre_water
        if revert.any():
            glon = np.where(revert, pre_lon, glon)
            glat = np.where(revert, pre_lat, glat)
    out = dict(pred_full)
    lon = np.array(out["lon"], dtype=np.float64)
    lat = np.array(out["lat"], dtype=np.float64)
    lon[idx] = glon
    lat[idx] = glat
    out["lon"], out["lat"] = lon, lat
    return out


def hav_m(lon1, lat1, lon2, lat2):
    """Vectorized haversine distance in metres (matching the benchmark)."""
    lo1, la1, lo2, la2 = map(np.radians, (lon1, lat1, lon2, lat2))
    dlo, dla = lo2 - lo1, la2 - la1
    q = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(q))
