"""Behavioural geography evidence on the SAME 161 D1 r0.8 test windows.

Question: does the bare network avoid land relative to geography-blind
imputers, and does the avoidance respond to the terrain (E1/E3 of the
geography-internalization audit)?

Rows compared at the hidden raw message times:
  gt        hidden raw truth                      (land-mask noise floor)
  chord     straight line between the gap-end observed raw anchors
  csi       cubic spline through all observed raw rows (the CSI baseline)
  network   bare reverse chain + fusion, projection OFF — read from the
            existing stage-diagnosis JSONs (passes.network_bare_proj_off),
            so every number sits on the exact deployed sampling seed.

Stratification (E3): windows whose CHORD crosses land (concave gaps)
versus open-water windows; avoidance = the method keeps every hidden
point in water in a chord-crossing window.

Run from experiments/CEAJ:
  python ablation_geo_evidence.py --config results/constraint_int/configs/s0_train.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from args import args  # noqa: E402  (parses --config + CLI overrides)
from ais_dataset import AISDataset  # noqa: E402
from land_mask_utils import GeoContext  # noqa: E402
from DiffusionFreeGuidence.TrainCondition import build_raw_condition  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RATIO = 0.8
STRONG_MIN_PTS = 5          # chord has >= 5 hidden points inland: hard concavity

# Network rows: (label, diagnosis dir, pass key) — all bare (projection off).
NETWORK_ROWS = [
    ('bare_deployed', 'results/lfr_stage_diagnosis', 'network_bare_proj_off'),
    ('bare_s0', 'results/lfr_stage_diagnosis/s0', 'network_bare_proj_off'),
    ('bare_sf0', 'results/lfr_stage_diagnosis/sf0', 'network_bare_proj_off'),
    ('bare_sc0', 'results/lfr_stage_diagnosis/sc0', 'network_bare_proj_off'),
    ('bare_c256', 'results/lfr_stage_diagnosis/ci5_c256', 'network_bare_proj_off'),
    ('bare_nogeo', 'results/lfr_stage_diagnosis/ci6_nogeo', 'network_bare_proj_off'),
    ('bare_map1', 'results/lfr_stage_diagnosis/ci6_map1', 'network_bare_proj_off'),
    ('final_combo_pre_proj', 'results/lfr_stage_diagnosis/rawcons_final_t1000',
     'deployed_proj_on'),
]


def land_flags(geo: GeoContext, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    return ~geo.is_water_cell(np.asarray(lon), np.asarray(lat))


def method_stats(geo: GeoContext, preds: dict[str, tuple[np.ndarray, np.ndarray]],
                 crossing_by_id: dict[str, bool],
                 strong_by_id: dict[str, bool] | None = None) -> dict:
    """Aggregate one method's per-window (lon, lat) hidden-point predictions.

    Two strata: windows whose chord touches land at all, and the strong
    sub-stratum (>= STRONG_MIN_PTS chord points inland) where a
    geography-blind imputer is guaranteed to fail hard.
    """
    strong_by_id = strong_by_id or {}
    n_pts = n_land = 0
    depths: list[np.ndarray] = []
    cross_pts = cross_land = 0
    avoid_total = avoid_clean = 0
    strong_total = strong_clean = 0
    strong_land_pts = strong_pts = 0
    for wid, (lon, lat) in preds.items():
        lf = land_flags(geo, lon, lat)
        n_pts += lf.size
        n_land += int(lf.sum())
        if lf.any():
            depths.append(geo.sdf.query_np(lon[lf], lat[lf]))
        if crossing_by_id.get(wid, False):
            cross_pts += lf.size
            cross_land += int(lf.sum())
            avoid_total += 1
            avoid_clean += int(not lf.any())
        if strong_by_id.get(wid, False):
            strong_pts += lf.size
            strong_land_pts += int(lf.sum())
            strong_total += 1
            strong_clean += int(not lf.any())
    all_depth = np.concatenate(depths) if depths else np.array([])
    return {
        'lfr_pct': 100.0 * n_land / max(1, n_pts),
        'n_points': n_pts, 'n_land': n_land,
        'viol_depth_median_m': (float(np.median(all_depth)) if all_depth.size else None),
        'viol_depth_p25_m': (float(np.percentile(all_depth, 25)) if all_depth.size else None),
        'crossing_windows': avoid_total,
        'crossing_lfr_pct': 100.0 * cross_land / max(1, cross_pts),
        'crossing_avoidance_pct': 100.0 * avoid_clean / max(1, avoid_total),
        'strong_windows': strong_total,
        'strong_lfr_pct': 100.0 * strong_land_pts / max(1, strong_pts),
        'strong_avoidance_pct': 100.0 * strong_clean / max(1, strong_total),
    }


def main() -> None:
    data = AISDataset(args.data_path, args.test_data_path, window=args.window_size,
                      val_frac=args.val_frac, norm_mode=getattr(args, 'norm_mode', 'minmax'))
    stem = os.path.splitext(os.path.basename(args.land_mask_path))[0]
    geo = GeoContext(args.land_mask_path, sdf_cache=os.path.join(HERE, 'cache', f'sdf_{stem}.npz'),
                     band_m=args.proj_band_m, interior_stride=args.proj_interior_stride)

    windows = list(data.test_windows)
    gt_preds, chord_preds, csi_preds = {}, {}, {}
    crossing_by_id: dict[str, bool] = {}
    strong_by_id: dict[str, bool] = {}
    chord_land_frac: dict[str, float] = {}
    for w in windows:
        c = build_raw_condition(w, RATIO)
        s, e = c['s'], c['e']
        t = np.asarray(w.time_s, dtype=np.float64)
        tt = t[s:e]                                   # hidden raw message times
        wid = str(w.window_id)

        gt_preds[wid] = (np.asarray(w.raw_lon[s:e]), np.asarray(w.raw_lat[s:e]))

        # chord: straight line between the two gap-end observed raw anchors
        lon_o, lat_o = np.asarray(w.raw_lon), np.asarray(w.raw_lat)
        ia, ib = max(0, s - 1), min(len(t) - 1, e)
        ta, tb = t[ia], t[ib]
        frac = (tt - ta) / max(tb - ta, 1e-9)
        chord_preds[wid] = (lon_o[ia] + frac * (lon_o[ib] - lon_o[ia]),
                            lat_o[ia] + frac * (lat_o[ib] - lat_o[ia]))

        # csi: cubic spline through every observed raw row (>= 4 knots)
        keep = np.ones(len(t), dtype=bool)
        keep[s:e] = False
        if keep.sum() >= 4:
            cs_lon = CubicSpline(t[keep], lon_o[keep])
            cs_lat = CubicSpline(t[keep], lat_o[keep])
            csi_preds[wid] = (cs_lon(tt), cs_lat(tt))
        else:
            csi_preds[wid] = chord_preds[wid]

        lf = land_flags(geo, *chord_preds[wid])
        chord_land_frac[wid] = float(lf.mean())
        crossing_by_id[wid] = bool(lf.any())
        strong_by_id[wid] = bool(lf.sum() >= STRONG_MIN_PTS)

    n_cross = sum(crossing_by_id.values())
    n_strong = sum(strong_by_id.values())
    print(f'[data] windows={len(windows)}  chord-crossing={n_cross} '
          f'({100.0 * n_cross / len(windows):.1f} %)  '
          f'strong-crossing={n_strong} ({100.0 * n_strong / len(windows):.1f} %)')

    report = {'config': {'ratio': RATIO, 'windows': len(windows),
                         'chord_crossing_windows': n_cross,
                         'strong_crossing_windows': n_strong,
                         'strong_min_pts': STRONG_MIN_PTS},
              'methods': {}}
    report['methods']['gt'] = method_stats(geo, gt_preds, crossing_by_id, strong_by_id)
    report['methods']['chord'] = method_stats(geo, chord_preds, crossing_by_id, strong_by_id)
    report['methods']['csi'] = method_stats(geo, csi_preds, crossing_by_id, strong_by_id)

    # network rows from existing stage diagnoses (per-window S4 flags)
    for label, ddir, pass_key in NETWORK_ROWS:
        path = os.path.join(HERE, ddir, 'diagnosis_d1_r0.8.json')
        if not os.path.exists(path):
            print(f'[skip] {label}: {path} missing')
            continue
        with open(path, encoding='utf-8') as fh:
            diag = json.load(fh)
        stats = diag['passes'].get(pass_key)
        if stats is None:
            print(f'[skip] {label}: pass {pass_key} absent')
            continue
        per = {p['window_id']: p for p in stats['per_window']}
        cross_pts = cross_land = 0
        avoid_total = avoid_clean = 0
        strong_pts = strong_land = 0
        strong_total = strong_clean = 0
        for wid, cross in crossing_by_id.items():
            if wid not in per:
                continue
            n_land_w = int(per[wid]['s4_land'])
            n_hidden = gt_preds[wid][0].size
            if cross:
                cross_pts += n_hidden
                cross_land += n_land_w
                avoid_total += 1
                avoid_clean += int(n_land_w == 0)
            if strong_by_id[wid]:
                strong_pts += n_hidden
                strong_land += n_land_w
                strong_total += 1
                strong_clean += int(n_land_w == 0)
        stages = stats['stages_lfr_pct']
        mae = stats.get('mae_km', {})
        entry = {
            'lfr_pct': stages['S4_hermite_pre_projection'],
            's1_member_raw_pct': stages.get('S1_member_raw_interp'),
            's1g_member_grid_pct': stages.get('S1g_member_grid'),
            'mae_km': mae.get('S4_pre_projection'),
            'viol_depth_median_m': stats.get('inland_depth_m', {}).get('s4_median'),
            'crossing_windows': avoid_total,
            'crossing_lfr_pct': 100.0 * cross_land / max(1, cross_pts),
            'crossing_avoidance_pct': 100.0 * avoid_clean / max(1, avoid_total),
            'strong_windows': strong_total,
            'strong_lfr_pct': 100.0 * strong_land / max(1, strong_pts),
            'strong_avoidance_pct': 100.0 * strong_clean / max(1, strong_total),
        }
        report['methods'][label] = entry
        print(f"[row] {label}: S4 {entry['lfr_pct']:.2f} %  "
              f"crossing-LFR {entry['crossing_lfr_pct']:.2f} %  "
              f"avoid {entry['crossing_avoidance_pct']:.1f} %")

    out = os.path.join(HERE, 'results/constraint_int/round6_behavioral.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print('\n===== E1/E3 behavioural table (hidden raw times) =====')
    hdr = (f"{'method':22s} {'LFR %':>7s} {'depth med':>9s} {'crossLFR %':>10s} "
           f"{'avoid %':>8s} {'strLFR %':>9s} {'strAvoid %':>9s}")
    print(hdr)
    for name, st in report['methods'].items():
        dep = st.get('viol_depth_median_m')
        dep_s = f"{dep:.0f} m" if dep is not None else '—'
        print(f"{name:22s} {st['lfr_pct']:7.2f} {dep_s:>9s} "
              f"{st['crossing_lfr_pct']:10.2f} {st['crossing_avoidance_pct']:8.1f} "
              f"{st['strong_lfr_pct']:9.2f} {st['strong_avoidance_pct']:9.1f}")
    print(f"[out] {out}")


if __name__ == '__main__':
    main()
