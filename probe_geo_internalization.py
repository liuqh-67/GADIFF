"""Linear-probe audit: is the water-land structure readable inside the
denoiser weights (E2 of the geography-internalization audit)?

Protocol.  The DEPLOYED bare sampler runs once over the 161 test windows
(projection OFF).  A pre-forward hook records the denoiser input u_t at
reverse steps t in {50, 20, 5}, together with the final decoded output.
The RECORDED inputs are then replayed through every arm's network —
deployed / s0 / nogeo / map1 / sf0 / c256 / random-init — with forward
hooks on four feature sites, and a ridge probe decodes the true signed
distance d~ at each gap-grid position (two targets: the ground-truth
position and the network's own final output position).

Same inputs, different weights.  The random-init column is the
architecture control (skip connections carry u_t regardless of training);
the 'input' site probes u_t itself and bounds what any reader could
extract.  A trained column beating both controls means training made the
coastline linearly accessible in that layer — the standard reading of
"the network has internalized the geography".

Run from experiments/CEAJ (after round-6 arms are trained):
  python probe_geo_internalization.py --config results/constraint_int/configs/s0_train.json
"""
from __future__ import annotations

import copy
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
from DiffusionFreeGuidence.DiffusionCondition import (  # noqa: E402
    _ScalerBuffers, map_condition)
from DiffusionFreeGuidence.TrainCondition import (  # noqa: E402
    build_raw_condition, load_checkpoint, make_sampler)
from DiffusionFreeGuidence.Unet1D import UNet1D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RATIO = 0.8
SEED0 = 1000
CAPTURE_STEPS = (50, 20, 5)
DEPTH_CLIP_M = 2000.0

DEPLOYED = 'weights/gadiff_d1_v5_b1_geo.pth'
ARMS = [
    ('deployed', DEPLOYED),
    ('s0', 'weights/gadiff_d1_ci2_s0.pth'),
    ('nogeo', 'weights/gadiff_d1_ci6_nogeo.pth'),
    ('map1', 'weights/gadiff_d1_ci6_map1.pth'),
    ('sf0', 'weights/gadiff_d1_ci3_sf0.pth'),
    ('c256', 'weights/gadiff_d1_ci5_c256.pth'),
    ('random', None),
]

# Feature sites: (probe label, module path or None for the raw input u_t).
SITES = [
    ('input', None),
    ('downs0b', ('downs', 0, 1)),
    ('mid', ('mid_block2',)),
    ('ups2b', ('ups', 2, 1)),
    ('final', ('final_res_block',)),
]


def get_module(model: UNet1D, path: tuple) -> torch.nn.Module:
    """Resolve ('downs', 0, 1) -> model.downs[0][1]."""
    obj: object = model
    for key in path:
        obj = obj[int(key)] if isinstance(key, int) else getattr(obj, key)
    return obj  # type: ignore[return-value]


def record_inputs(a: SimpleNamespace, sampler, data: AISDataset, conds: list,
                  device: torch.device) -> dict:
    """One bare pass of the deployed sampler; capture u_t at chosen steps.

    The pre-forward hook fires once per denoiser call, so with repaint
    harmonization the FIRST occurrence of each step (main reverse loop)
    is kept per batch.
    """
    captured: dict[int, list[torch.Tensor]] = {t: [] for t in CAPTURE_STEPS}
    grab: dict[int, torch.Tensor] = {}

    def pre_hook(_module, inputs):
        u_t, t_tensor = inputs[0], inputs[1]
        t_idx = int(t_tensor[0].item())
        if t_idx in CAPTURE_STEPS and t_idx not in grab:
            grab[t_idx] = u_t.detach().float().cpu()

    y_all = np.stack([np.where(c["m"][:, None] > 0.5,
                               data.scaler.transform(c["y"]), 0.0).astype(np.float32)
                      for c in conds])
    m_all = np.stack([c["m"] for c in conds])
    a_all = np.array([c["a"] for c in conds], dtype=np.int64)
    b_all = np.array([c["b"] for c in conds], dtype=np.int64)
    finals: list[dict] = [None] * len(conds)
    torch.manual_seed(SEED0)
    bs = int(a.eval_batch)
    with torch.no_grad():
        for s0 in range(0, len(conds), bs):
            sl = slice(s0, min(s0 + bs, len(conds)))
            grab.clear()
            handle = sampler.model.register_forward_pre_hook(pre_hook)
            out = sampler(torch.from_numpy(y_all[sl]).to(device),
                          torch.from_numpy(m_all[sl]).to(device),
                          torch.from_numpy(a_all[sl]).to(device),
                          torch.from_numpy(b_all[sl]).to(device))
            handle.remove()
            for t_idx in CAPTURE_STEPS:
                captured[t_idx].append(grab[t_idx])
            dec = data.decode(out.cpu().numpy())
            for j in range(sl.stop - sl.start):
                finals[s0 + j] = {k: np.asarray(v)[j] for k, v in dec.items()}
    return {'u_t': {t: torch.cat(v, dim=0) for t, v in captured.items()},
            'finals': finals,
            'y_all': y_all, 'm_all': m_all, 'a_all': a_all, 'b_all': b_all}


def collect_arm_features(path: str | None, a: SimpleNamespace, data: AISDataset,
                         geo: GeoContext, device: torch.device, rec: dict) -> dict:
    """Replay recorded u_t through one arm's network with site hooks."""
    if path is None:                       # random-init twin of the deployed net
        dep_model, ckpt = load_checkpoint(DEPLOYED, device)
        model = copy.deepcopy(dep_model)
        torch.manual_seed(0)
        for m in model.modules():
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()
    else:
        model, ckpt = load_checkpoint(path, device)
    model.eval()
    arm_min, arm_scale = np.asarray(ckpt['scaler_min']), np.asarray(ckpt['scaler_scale'])
    if not (np.allclose(arm_min, data.scaler.min_)
            and np.allclose(arm_scale, data.scaler.scale_)):
        raise RuntimeError(f'{path}: scaler differs from the deployed frame; '
                           'cross-frame replay needs re-normalization')

    use_map = bool(getattr(model, 'use_map_cond', False))
    amp = bool(ckpt['cfg'].get('amp', 0))
    store: dict[str, torch.Tensor] = {}
    handles = []
    for nm, p in SITES:
        if p is None:
            continue
        handles.append(get_module(model, p).register_forward_hook(
            (lambda name: lambda _m, _i, o: store.__setitem__(
                name, o.detach().float().cpu()))(nm)))

    y_all = torch.from_numpy(rec['y_all']).to(device)
    m_all = torch.from_numpy(rec['m_all']).to(device)
    a_all = torch.from_numpy(rec['a_all']).to(device)
    b_all = torch.from_numpy(rec['b_all']).to(device)
    feats: dict[tuple[int, str], list[np.ndarray]] = {}
    bs = int(a.eval_batch)
    with torch.no_grad():
        for t_idx in CAPTURE_STEPS:
            u_all = rec['u_t'][t_idx].to(device)
            for s0 in range(0, len(rec['y_all']), bs):
                sl = slice(s0, min(s0 + bs, len(rec['y_all'])))
                u = u_all[sl]
                a_loc = None
                if use_map:
                    # map_condition consumes (B, C, L) rows like the sampler's
                    # own forward; its scaler must expose .denorm() and live
                    # on the same device as y (make_sampler does .to(device)).
                    scaler_buf = _ScalerBuffers(data.scaler).to(device)
                    a_loc = map_condition(model, geo, scaler_buf,
                                          y_all[sl].transpose(1, 2), m_all[sl].unsqueeze(1),
                                          a_all[sl], b_all[sl], float(ckpt['loc_window_m']),
                                          int(ckpt['cfg'].get('map_grid', 192)), True)
                t_vec = torch.full((u.shape[0],), t_idx, dtype=torch.long, device=device)
                store.clear()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    if use_map:
                        model(u, t_vec, a_loc)
                    else:
                        model(u, t_vec)
                for nm, _p in SITES:
                    src = u.detach().float().cpu().numpy() if nm == 'input' \
                        else store[nm].numpy()
                    feats.setdefault((t_idx, nm), []).append(src)
    for h in handles:
        h.remove()
    return feats


def site_rows(arr: np.ndarray, gap_idx: np.ndarray, gap_idx_coarse: np.ndarray) -> np.ndarray:
    """(B, C, L) site tensor -> (N_points, C) rows at gap positions."""
    idx = gap_idx if arr.shape[-1] == 60 else gap_idx_coarse
    return arr[:, :, idx].transpose(0, 2, 1).reshape(-1, arr.shape[1])


def ridge_probe(x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Closed-form ridge; lambda chosen on a held-out 20 % split."""
    n = x.shape[0]
    mu, sd = x.mean(axis=0, keepdims=True), x.std(axis=0, keepdims=True) + 1e-6
    xn = np.hstack([(x - mu) / sd, np.ones((n, 1), dtype=np.float32)])
    ymu, ysd = float(y.mean()), float(y.std() + 1e-6)
    yn = (y - ymu) / ysd
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(0.8 * n)
    tr, va = perm[:n_tr], perm[n_tr:]
    best = None
    for lam in (1e-1, 1.0, 10.0, 100.0, 1e3):
        reg = lam * np.eye(xn.shape[1], dtype=np.float32)
        reg[-1, -1] = 0.0
        w = np.linalg.solve(xn[tr].T @ xn[tr] + reg, xn[tr].T @ yn[tr])
        pred_va = xn[va] @ w
        r2 = 1.0 - float(((yn[va] - pred_va) ** 2).sum()
                         / ((yn[va] - yn[va].mean()) ** 2).sum())
        if best is None or r2 > best['r2']:
            best = {'r2': r2, 'w': w}
    pred_raw = (xn[va] @ best['w']) * ysd + ymu
    truth = y[va]
    binary_t = truth >= 0.0
    acc = float(((pred_raw >= 0.0) == binary_t).mean())
    order = np.argsort(pred_raw)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(pred_raw) + 1)
    n_pos = int(binary_t.sum())
    n_neg = int((~binary_t).sum())
    auc = float((ranks[binary_t].sum() - n_pos * (n_pos + 1) / 2.0)
                / max(1, n_pos * n_neg))
    return {'r2': best['r2'], 'binary_acc': acc, 'auc': auc,
            'n_train': n_tr, 'n_val': n - n_tr}


def main() -> None:
    device = torch.device(args.device)
    data = AISDataset(args.data_path, args.test_data_path, window=args.window_size,
                      val_frac=args.val_frac, norm_mode=getattr(args, 'norm_mode', 'minmax'))
    stem = os.path.splitext(os.path.basename(args.land_mask_path))[0]
    geo = GeoContext(args.land_mask_path, sdf_cache=os.path.join(HERE, 'cache', f'sdf_{stem}.npz'),
                     band_m=args.proj_band_m, interior_stride=args.proj_interior_stride)
    windows = list(data.test_windows)
    conds = [build_raw_condition(w, RATIO) for w in windows]
    gap_idx = np.where(np.asarray(conds[0]['m']) < 0.5)[0]
    gap_coarse = (gap_idx // 4).clip(0, 14)

    # ---- recording pass on the deployed bare sampler
    a = SimpleNamespace(**vars(args))
    a.use_proj, a.raw_tau_m, a.fusion_water_gate, a.geo_waypoints = False, 0.0, 0, 0
    model, ckpt = load_checkpoint(DEPLOYED, device)
    for key, value in ckpt['cfg'].items():
        if key in ('abar_proj_threshold', 'tau_m', 'raw_tau_m', 'raw_abar_threshold',
                   'geo_waypoints', 'fusion_water_gate', 'use_proj'):
            continue
        setattr(a, key, value)
    data.scaler.min_ = np.asarray(ckpt['scaler_min'])
    data.scaler.scale_ = np.asarray(ckpt['scaler_scale'])
    data.scaler.channel_span_ = np.asarray(ckpt.get('scaler_span', np.ones(5)))
    sampler = make_sampler(a, model, data, geo, float(ckpt['loc_window_m'])).eval()
    print(f'[record] deployed bare pass over {len(windows)} windows ...')
    rec = record_inputs(a, sampler, data, conds, device)
    for t_idx in CAPTURE_STEPS:
        print(f"  captured u_t at t={t_idx}: {tuple(rec['u_t'][t_idx].shape)}")

    # ---- targets: signed distance at GT grid positions / final output positions
    d_gt, d_out = [], []
    for i, w in enumerate(windows):
        d_gt.append(geo.sdf.query_np(np.asarray(w.lon)[gap_idx],
                                     np.asarray(w.lat)[gap_idx]))
        f = rec['finals'][i]
        d_out.append(geo.sdf.query_np(np.asarray(f['lon'])[gap_idx],
                                      np.asarray(f['lat'])[gap_idx]))
    targets = {'gt': np.clip(np.concatenate(d_gt), -DEPTH_CLIP_M, DEPTH_CLIP_M),
               'out': np.clip(np.concatenate(d_out), -DEPTH_CLIP_M, DEPTH_CLIP_M)}

    report = {'config': {'ratio': RATIO, 'windows': len(windows), 'seed': SEED0,
                         'capture_steps': list(CAPTURE_STEPS),
                         'gap_points_per_window': int(gap_idx.size),
                         'depth_clip_m': DEPTH_CLIP_M},
              'arms': {}}
    for label, path in ARMS:
        if path is not None and not os.path.exists(path):
            print(f'[skip] {label}: {path} missing')
            continue
        print(f'[replay] {label} ...')
        feats = collect_arm_features(path, a, data, geo, device, rec)
        arm_entry: dict = {'sites': {}}
        for t_idx in CAPTURE_STEPS:
            for nm, _p in SITES:
                arr = np.concatenate(feats[(t_idx, nm)], axis=0)   # (B, C, L)
                rows = site_rows(arr, gap_idx, gap_coarse).astype(np.float32)
                cell = {tname: ridge_probe(rows, tval.astype(np.float32))
                        for tname, tval in targets.items()}
                arm_entry['sites'].setdefault(nm, {})[str(t_idx)] = {'targets': cell}
        report['arms'][label] = arm_entry

    # shuffled-target sanity probe on one representative cell
    rng = np.random.default_rng(1)
    feats = collect_arm_features(DEPLOYED, a, data, geo, device, rec)
    arr = np.concatenate(feats[(50, 'downs0b')], axis=0)
    rows = site_rows(arr, gap_idx, gap_coarse)
    report['sanity_shuffled_target'] = ridge_probe(
        rows.astype(np.float32), rng.permutation(targets['gt']).astype(np.float32))

    out = os.path.join(HERE, 'results/constraint_int/round6_probe.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print('\n===== E2 probe: R^2 (target = d~ at GT gap positions) =====')
    for t_idx in CAPTURE_STEPS:
        print(f'--- reverse step t={t_idx}')
        print(f"{'arm':10s}" + ''.join(f'{nm:>10s}' for nm, _ in SITES))
        for label in report['arms']:
            row = f'{label:10s}'
            for nm, _ in SITES:
                cell = report['arms'][label]['sites'][nm][str(t_idx)]['targets']['gt']
                row += f"{cell['r2']:10.3f}"
            print(row)
    print(f"[out] {out}")


if __name__ == '__main__':
    main()
