"""Stage-wise land-fall diagnosis for the deployed raw pipeline (D1 r0.8).

Reproduces one raw-protocol repeat (rep0, sampling seed 1000) of the
pattrs_v4 deployment — K=10 ensemble -> mean -> anchor taper -> Hermite
mix -> final projection — and measures the land-fall rate at every
intermediate stage:

  S1g per-member sampler output on the UNIFORM GRID (no interpolation)
  S1  per-member output interpolated to the hidden raw message times
  S2  ensemble mean
  S3  + anchor taper
  S4  + Hermite mix            (= before_final_projection in the records)
  S5  + final projection       (LFR 0 by construction; trigger stats)

The grid-vs-interpolated split separates land points made by the reverse
chain itself from artifacts of the uniform-grid -> raw-time resampling.
Attribution for S4 land points: "network" when at least one member sat on
land at the same raw time, "fusion" when all members were in water.

Two passes, same windows and seed: the deployed sampler (use_proj=1) and
a projection-free control (use_proj=0) exposing the bare network level.

Run from experiments/CEAJ:
  python diagnose_lfr_stages.py --config results/pattrs_v4/configs/d1_eval.json \
      --out_dir results/lfr_stage_diagnosis --eval_ratios 0.8
"""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from args import args  # noqa: E402  (parses --config + CLI overrides)
from ais_dataset import AISDataset  # noqa: E402
from land_mask_utils import GeoContext  # noqa: E402
from completion_records import project_final_missing  # noqa: E402
from inference_fusion import fuse_window, hav_m  # noqa: E402
from DiffusionFreeGuidence.TrainCondition import (  # noqa: E402
    ensemble_raw_full, load_checkpoint, make_sampler, sample_grid_raw)

RATIO = 0.8
SEED0 = 1000                      # rep0 of the deployed run (raw seed base)
HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOYED_EVAL = os.path.join(HERE, 'results/pattrs_v4/eval_d1_pattrs_v4.json')
DEPLOYED_REP0 = os.path.join(
    HERE, 'results/pattrs_v4/completions_d1_pattrs_v4/raw/r0.8_rep000.jsonl')

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def land_mask_of(geo, pred, miss):
    """~h_A over the hidden raw positions of one stage output."""
    return ~geo.is_water_cell(np.asarray(pred['lon'])[miss],
                              np.asarray(pred['lat'])[miss])


def measure_pass(a, sampler, geo, windows, K, w_herm, reduce_mode):
    """One full sampling pass through the fused pipeline; stage statistics."""
    conds, samples = sample_grid_raw(a, sampler, data_ref[0], windows, RATIO, K, SEED0)
    counts = {'grid_pts': 0, 'grid_land': 0, 'member_pts': 0, 'member_land': 0,
              'gap_pts': 0, 's2_land': 0, 's3_land': 0, 's4_land': 0, 's5_land': 0}
    attrib = {'network': 0, 'fusion': 0}
    triggers, moved_pts = 0, 0
    depth_grid, depth_s4 = [], []
    mae4_sum = mae5_sum = 0.0
    per_window, s4_flags_by_id = [], {}

    for i, w in enumerate(windows):
        c = conds[i]
        miss = c['miss_raw']
        members = [s[i] for s in samples]
        s, e = c['s'], c['e']
        tau = np.linspace(w.time_s[0], w.time_s[-1], len(w.lon))
        tt = w.time_s[s:e]
        grid_gap = np.asarray(c['m']) < 0.5

        # S1g: member grid points WITHOUT time interpolation
        for g in members:
            gf = ~geo.is_water_cell(np.asarray(g['lon'])[grid_gap],
                                    np.asarray(g['lat'])[grid_gap])
            counts['grid_pts'] += gf.size
            counts['grid_land'] += int(gf.sum())
            if gf.any():
                depth_grid.append(geo.sdf.query_np(
                    np.asarray(g['lon'])[grid_gap][gf], np.asarray(g['lat'])[grid_gap][gf]))

        # S1: members interpolated to the hidden raw times
        mlon = np.stack([np.interp(tt, tau, g['lon']) for g in members])   # (K, G)
        mlat = np.stack([np.interp(tt, tau, g['lat']) for g in members])
        member_land = np.stack([~geo.is_water_cell(mlon[k], mlat[k])
                                for k in range(K)])                         # (K, G)
        n_member_land = member_land.sum(axis=0)
        counts['member_pts'] += mlon.size
        counts['member_land'] += int(member_land.sum())

        pred = ensemble_raw_full(w, c, members, reduce=reduce_mode,
                                 geo=(geo if reduce_mode == 'mean_water' else None))
        gate_geo = (geo if int(getattr(args, 'fusion_water_gate', 0) or 0) else None)
        s3 = fuse_window(w, c, pred, w_herm={'lon': 0.0, 'lat': 0.0}, use_taper=True,
                         geo=gate_geo)
        s4 = fuse_window(w, c, pred, w_herm=w_herm, use_taper=True, geo=gate_geo)
        s5, n_changed = project_final_missing(s4, miss, geo, sampler.tau_m,
                                              enabled=sampler.use_proj)
        l2, l3, l4, l5 = (land_mask_of(geo, p, miss) for p in (pred, s3, s4, s5))
        true_lon = np.asarray(w.raw_lon)[miss]
        true_lat = np.asarray(w.raw_lat)[miss]
        mae4_sum += float(hav_m(np.asarray(s4['lon'])[miss], np.asarray(s4['lat'])[miss],
                                true_lon, true_lat).sum())
        mae5_sum += float(hav_m(np.asarray(s5['lon'])[miss], np.asarray(s5['lat'])[miss],
                                true_lon, true_lat).sum())
        counts['gap_pts'] += l2.size
        counts['s2_land'] += int(l2.sum())
        counts['s3_land'] += int(l3.sum())
        counts['s4_land'] += int(l4.sum())
        counts['s5_land'] += int(l5.sum())
        triggers += int(n_changed > 0)
        moved_pts += int(n_changed)
        s4_flags_by_id[str(w.window_id)] = l4
        if l4.any():
            depth_s4.append(geo.sdf.query_np(np.asarray(s4['lon'])[miss][l4],
                                             np.asarray(s4['lat'])[miss][l4]))
            attrib['network'] += int((l4 & (n_member_land > 0)).sum())
            attrib['fusion'] += int((l4 & (n_member_land == 0)).sum())
        per_window.append({'window_index': i, 'window_id': str(w.window_id),
                           'member_land_frac': float(member_land.mean()),
                           's4_land': int(l4.sum()),
                           's4_land_network': int((l4 & (n_member_land > 0)).sum()),
                           's4_land_fusion': int((l4 & (n_member_land == 0)).sum()),
                           'n_changed': int(n_changed)})

    gap = max(1, counts['gap_pts'])
    stats = {
        'stages_lfr_pct': {
            'S1g_member_grid': 100.0 * counts['grid_land'] / max(1, counts['grid_pts']),
            'S1_member_raw_interp': 100.0 * counts['member_land'] / max(1, counts['member_pts']),
            'S2_ensemble_mean': 100.0 * counts['s2_land'] / gap,
            'S3_taper': 100.0 * counts['s3_land'] / gap,
            'S4_hermite_pre_projection': 100.0 * counts['s4_land'] / gap,
            'S5_final_projection': 100.0 * counts['s5_land'] / gap,
        },
        'attribution_s4': attrib,
        'mae_km': {'S4_pre_projection': mae4_sum / max(1, counts['gap_pts']) / 1000.0,
                   'S5_post_projection': mae5_sum / max(1, counts['gap_pts']) / 1000.0},
        'projection': {'windows_triggered': triggers, 'windows_total': len(windows),
                       'points_moved': moved_pts},
        'inland_depth_m': {
            'grid_median': (float(np.median(np.concatenate(depth_grid)))
                            if depth_grid else None),
            's4_median': (float(np.median(np.concatenate(depth_s4)))
                          if depth_s4 else None),
        },
        'per_window': per_window,
    }
    return stats, s4_flags_by_id


data_ref: list = []            # set in main(); keeps measure_pass import-clean


def main() -> None:
    global data_ref
    K = int(getattr(args, 'infer_ensemble', 0) or 0)
    if K <= 0:
        raise SystemExit('infer_ensemble must be > 0 for a fused diagnosis')

    data = AISDataset(args.data_path, args.test_data_path, window=args.window_size,
                      val_frac=args.val_frac, norm_mode=getattr(args, 'norm_mode', 'minmax'))
    data_ref = [data]
    stem = os.path.splitext(os.path.basename(args.land_mask_path))[0]
    sdf_cache = os.path.join(HERE, 'cache', f'sdf_{stem}.npz')
    geo = GeoContext(args.land_mask_path, sdf_cache=sdf_cache,
                     band_m=args.proj_band_m, interior_stride=args.proj_interior_stride)
    print(f'[geo] mask {geo.sdf.H}x{geo.sdf.W} d0={geo.d0_m:.0f} m')

    # Model + sampler bootstrapped exactly like evaluate(): architecture,
    # schedule and normalization come from the checkpoint.
    device = args.device
    model, ckpt = load_checkpoint(args.model_path, device)
    a = SimpleNamespace(**vars(args))
    a.map_mode = model.map_mode
    a.map_local_grid = model.map_local_grid
    a.map_local_km = model.map_local_km
    for key, value in ckpt['cfg'].items():
        if (key == 'abar_proj_threshold' or key == 'tau_m' or key == 'raw_tau_m'
                or key == 'raw_abar_threshold' or key == 'geo_waypoints'
                or (key == 'map_grid' and model.map_mode == 'single')):
            # projection margin / threshold are runtime-controlled (the
            # tau-clearance sweep must not be silently reset by the ckpt)
            continue
        setattr(a, key, value)
    data.scaler.min_ = np.asarray(ckpt['scaler_min'])
    data.scaler.scale_ = np.asarray(ckpt['scaler_scale'])
    data.scaler.channel_span_ = np.asarray(ckpt.get('scaler_span', np.ones(5)))

    with open(DEPLOYED_EVAL, encoding='utf-8') as fh:
        deployed = json.load(fh)
    w_herm = deployed['fusion']['weights'][str(RATIO)]
    reduce_mode = deployed['fusion'].get('reduce', 'mean')
    for tok in sys.argv[1:]:
        if tok.startswith('--reduce='):
            reduce_mode = tok.split('=', 1)[1]

    windows = list(data.test_windows)
    print(f'[data] windows={len(windows)} K={K} w_herm={w_herm} reduce={reduce_mode}')

    report = {'config': {'ratio': RATIO, 'K': K, 'seed0': SEED0, 'w_herm': w_herm,
                         'reduce': reduce_mode, 'model_path': args.model_path,
                         'windows': len(windows)},
              'passes': {}, 'verification': None}

    # screening mode: --passes=bare runs only the projection-free pass
    passes = 'both'
    for tok in sys.argv[1:]:
        if tok.startswith('--passes='):
            passes = tok.split('=', 1)[1]
    plan = (('deployed_proj_on', True), ('network_bare_proj_off', False))
    if passes == 'bare':
        plan = (('network_bare_proj_off', False),)
    elif passes == 'deployed':
        plan = (('deployed_proj_on', True),)

    for name, use_proj in plan:
        a.use_proj = use_proj
        sampler = make_sampler(a, model, data, geo, float(ckpt['loc_window_m'])).eval()
        print(f'[pass] {name} use_proj={use_proj} ...')
        stats, flags = measure_pass(a, sampler, geo, windows, K, w_herm, reduce_mode)
        report['passes'][name] = stats
        if name == 'deployed_proj_on':
            report['verification'] = verify_against_records(flags, windows)

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'diagnosis_d1_r0.8.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    for name, stats in report['passes'].items():
        print(f'\n===== {name} (D1 r0.8, rep0) =====')
        for k, v in stats['stages_lfr_pct'].items():
            print(f'  {k:28s} {v:6.2f} %')
        at = stats['attribution_s4']
        print(f"  attribution S4: network={at['network']} fusion={at['fusion']}")
        mj = stats['mae_km']
        print(f"  MAE: pre-projection {mj['S4_pre_projection']:.3f} km,"
              f" post {mj['S5_post_projection']:.3f} km")
        pj = stats['projection']
        print(f"  projection: {pj['windows_triggered']}/{pj['windows_total']} windows,"
              f" {pj['points_moved']} points moved")
        dp = stats['inland_depth_m']
        print(f"  inland depth (negative=SDF): grid={dp['grid_median']} s4={dp['s4_median']}")
    v = report['verification']
    if v and v['flag_total']:
        agree = 100.0 * v['flag_matches'] / v['flag_total']
        print(f"\nverification vs rep0 records: {v['flag_matches']}/{v['flag_total']}"
              f" point flags agree ({agree:.2f} %) over {v['windows_matched']} windows")
    print(f"[out] {os.path.join(out_dir, 'diagnosis_d1_r0.8.json')}")


def verify_against_records(s4_flags_by_id, windows):
    """Compare reproduced S4 flags with the deployed rep0 completions."""
    if not os.path.exists(DEPLOYED_REP0):
        return None
    rec_by_id = {}
    with open(DEPLOYED_REP0, encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            rec_by_id[r['window_id']] = r
    verify = {'records': len(rec_by_id), 'windows_matched': 0,
              'flag_matches': 0, 'flag_total': 0}
    for wid, mine in s4_flags_by_id.items():
        r = rec_by_id.get(wid)
        if r is None:
            continue
        verify['windows_matched'] += 1
        miss_rec = np.asarray(r['missing_mask'], dtype=bool)
        rec_land = np.asarray(r['point_on_land_before_final_projection'])[miss_rec]
        verify['flag_total'] += rec_land.size
        verify['flag_matches'] += int((rec_land == mine).sum())
    return verify


if __name__ == '__main__':
    main()
