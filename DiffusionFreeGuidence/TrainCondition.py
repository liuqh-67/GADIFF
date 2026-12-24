"""Training, one-shot weight calibration, sampling and evaluation.

Training schedule (paper Sec. 2.3): the first ``calib_epoch`` epochs optimise
the supervised noise/reconstruction objective (warm-up); afterwards the auxiliary gradient norms are measured
once over ``calib_batches`` batches and

    lambda_k = min{lambda_max, kappa_k * G_miss / (G_k + eps_g)}

is fixed for the remaining training. Checkpoints are selected by held-out
completion metrics (position/land-fall priority), or fixed-noise L_miss.

Evaluation (paper Sec. 3.1): centered gaps at ratios 0.2/0.5/0.8, R
independent sampling repeats, metrics over the missing region only -- lon/lat
MAE+RMSE, Haversine MAE+RMSE, LFR (same mask), SOG MAE [kn], COG MAE [deg,
periodic] -- plus a cubic-spline (CSI) reference on identical gaps.
"""
from __future__ import annotations

import json
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch.utils.data import DataLoader, Dataset

from DiffusionFreeGuidence.DiffusionCondition import (
    GADDiffSampler, GADDiffTrainer, compute_t_proj, make_beta_schedule, KNOT_MS)
from DiffusionFreeGuidence.Unet1D import UNet1D
from ais_dataset import AISDataset, haversine_m
from sdf_utils import M_PER_DEG_LAT, m_per_deg_lon
from model_selection import balanced_indices, metric_score
from training_utils import atomic_save, fixed_torch_seed
from raw_training import microbatches
from completion_records import CompletionWriter, project_final_missing
from inference_fusion import (anchors_raw, fuse_window, hav_m, hermite_gap,
                              taper_correct)


# =====================================================================
# Gap dataset
# =====================================================================
class GapWindowDataset(Dataset):
    """Serves (x0, y, m, a, b, dt); random ratios in train mode."""

    def __init__(self, X: np.ndarray, dt: np.ndarray, mode: str = "train",
                 ratio: float = 0.5, ratio_min: float = 0.2, ratio_max: float = 0.8,
                 jitter: int = 0, seed: int = 42):
        self.X = X                    # (N, L, 5) normalized
        self.dt = dt                  # (N,)
        self.mode = mode
        self.ratio, self.ratio_min, self.ratio_max = ratio, ratio_min, ratio_max
        self.jitter = jitter
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, i: int):
        x0 = self.X[i]
        L = x0.shape[0]
        rng = random.Random((self.seed * 1_000_003 + self.epoch * 1009 + i) % (2 ** 31))
        if self.mode == "train":
            ratio = rng.uniform(self.ratio_min, self.ratio_max)
            head, K = AISDataset.centered_gap(L, ratio, self.jitter, rng)
        else:
            head, K = AISDataset.centered_gap(L, self.ratio)
        y = x0.copy()
        y[head:head + K] = 0.0
        m = np.ones(L, dtype=np.float32)
        m[head:head + K] = 0.0
        return (torch.from_numpy(x0), torch.from_numpy(y), torch.from_numpy(m),
                head - 1, head + K, float(self.dt[i]))


# =====================================================================
# Model / checkpoint helpers
# =====================================================================
def build_model(args, use_map_cond=None, use_mstg=None) -> UNet1D:
    mults = tuple(int(m) for m in str(args.dim_mults).split(","))
    kernels = tuple(int(k) for k in str(args.mstg_kernels).split(","))
    return UNet1D(dim=args.dim, dim_mults=mults, channels=args.input_size,
                  in_channels=(args.input_size * 3
                               + (1 if int(getattr(args, 'use_selfcond', 0) or 0) else 0)),
                  mstg_kernels=kernels,
                  use_mstg=args.use_mstg if use_mstg is None else use_mstg,
                  map_dim=args.map_encoder_dim,
                  map_mode=getattr(args, 'map_mode', 'single'),
                  map_local_grid=getattr(args, 'map_local_grid', 128),
                  map_local_km=getattr(args, 'map_local_km', 25.6),
                  map_sdf_cond=int(getattr(args, 'map_sdf_cond', 0) or 0),
                  use_map_cond=args.use_map_cond if use_map_cond is None else use_map_cond)


def check_map_compatibility(args, recorded, context):
    """Reject cross-architecture resume/init instead of silently dropping weights."""
    defaults = {'map_mode': 'single', 'map_local_grid': 128, 'map_local_km': 25.6}
    for key, default in defaults.items():
        if key != 'map_mode' and recorded.get('map_mode', 'single') == 'single':
            continue
        if getattr(args, key, default) != recorded.get(key, default):
            raise ValueError(f'{context} map configuration changed: {key}; '
                             'global_local requires a separately trained checkpoint')
    if int(getattr(args, 'map_sdf_cond', 0) or 0) != int(recorded.get('map_sdf_cond', 0) or 0):
        raise ValueError(f'{context} map configuration changed: map_sdf_cond')


def _loc_window_m(args, data: AISDataset) -> float:
    if args.loc_window_km > 0:
        return args.loc_window_km * 1000.0
    return data.compute_loc_window_m(ratio=args.train_ratio_max,
                                     factor=args.loc_window_factor)


def save_checkpoint(path: str, model: torch.nn.Module, args, lambdas: dict,
                    scaler, loc_window_m: float, selection=None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    atomic_save({
        "model": model.state_dict(),
        "lambdas": lambdas,
        "scaler_min": np.asarray(scaler.min_), "scaler_scale": np.asarray(scaler.scale_),
        "scaler_span": np.asarray(getattr(scaler, "channel_span_", np.ones(5))),
        "loc_window_m": loc_window_m,
        "selection": selection,
        "training_args": {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(args).items()},
        "cfg": {"dim": args.dim, "dim_mults": args.dim_mults, "mstg_kernels": args.mstg_kernels,
                "map_grid": args.map_grid, "map_encoder_dim": args.map_encoder_dim,
                "map_mode": getattr(model, 'map_mode', 'single'),
                "map_local_grid": getattr(model, 'map_local_grid', 128),
                "map_local_km": getattr(model, 'map_local_km', 25.6),
                "map_sdf_cond": int(getattr(model, 'map_sdf_cond', 0)),
                "T": args.T, "schedule_name": args.schedule_name, "beta_1": args.beta_1,
                "beta_T": args.beta_T, "cosine_s": args.cosine_s,
                "tau_m": args.tau_m, "abar_proj_threshold": args.abar_proj_threshold,
                "use_map_cond": bool(args.use_map_cond), "use_mstg": bool(args.use_mstg),
                "use_selfcond": bool(getattr(args, 'use_selfcond', 0)),
                "input_size": args.input_size},
    }, path)


def load_checkpoint(path: str, device) -> tuple[UNet1D, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]

    class _NS:
        pass
    ns = _NS()
    for k, v in cfg.items():
        setattr(ns, k, v)
    model = build_model(ns)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


# =====================================================================
# One-shot gradient-norm calibration (paper Sec. 2.3)
# =====================================================================
def calibrate_lambdas(trainer: GADDiffTrainer, loader: DataLoader, args,
                      device) -> dict:
    """lambda_k = min{lambda_max, kappa_k * G_miss / (G_k + eps_g)}.

    G_* are means of the global gradient norms over the shared parameters
    (all denoiser + map-encoder weights) across ``calib_batches`` batches;
    the auxiliary statistics keep w_t inside the loss and exclude lambda_k.

    'edge' joins the same regime: lambda_edge acts as its kappa (gradient
    ratio target), because the raw boundary dead-reckoning error is several
    orders of magnitude above the noise-prediction loss early in training
    and a fixed weight would monopolise the clipped update direction.
    """
    trainer.calibrating = True
    acc = {"miss": 0.0, "geo": 0.0, "kin": 0.0, "cog": 0.0, "edge": 0.0, "hist": 0.0,
           "distill": 0.0, "geoseg": 0.0}
    n = 0
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    for batch in loader:
        groups = microbatches(batch)
        count = sum(group[0].shape[0] for group in groups)

        def aux_enabled(key: str) -> bool:
            if key == 'edge':
                return float(getattr(args, 'lambda_edge', 0.0)) > 0
            return bool(getattr(args, f'use_{key}_reg'))

        keys = [k for k in acc if k == 'miss' or aux_enabled(k)]
        sums = {k: [torch.zeros_like(p) for p in params] for k in keys}
        for group in groups:
            tensors = tuple(t.to(device) for t in group)
            out = trainer(*tensors)
            weight = tensors[0].shape[0] / count
            for key in keys:
                trainer.zero_grad(set_to_none=True)
                term = out['main'] if key == 'miss' else out[key]
                if term.requires_grad:
                    (term * weight).backward(retain_graph=True)
                    for target, p in zip(sums[key], params):
                        if p.grad is not None:
                            target.add_(p.grad.detach())
        for key in keys:
            acc[key] += float(torch.sqrt(sum(g.square().sum() for g in sums[key])))
        n += 1
        if n >= args.calib_batches:
            break
    trainer.zero_grad(set_to_none=True)
    trainer.calibrating = False
    g = {k: v / max(n, 1) for k, v in acc.items()}
    lambdas = {}
    for key, kappa in (("geo", args.kappa_geo), ("kin", args.kappa_kin),
                       ("cog", args.kappa_cog),
                       ("hist", float(getattr(args, 'kappa_hist', 0.3))),
                       ("distill", float(getattr(args, 'kappa_distill', 0.3))),
                       ("geoseg", float(getattr(args, 'kappa_geoseg', 0.3))),
                       ("edge", float(getattr(args, 'lambda_edge', 0.0)))):
        lambdas[key] = (min(args.lambda_max, kappa * g["miss"] / (g[key] + args.eps_g))
                        if g[key] > 0 else 0.0)
    lambdas["_gradnorms"] = g
    return lambdas


# =====================================================================
# Auto dead-zone anchor (data-derived kinematic floors)
# =====================================================================
def kin_residual_quantiles(windows, quantile: float = 0.5) -> dict:
    """Quantiles of OBSERVED kinematic residuals over every interval of the
    given (train-split) windows, using the same trapezoidal consistency error
    as L_kin:  e_i = disp_i - dt/2 * (v_i u_i + v_{i+1} u_{i+1}).

    The dead-zone anchor follows the same philosophy as loc_window_factor and
    the GradNorm calibration: scales come from the training data, not from
    hardcoded metre constants. Returns {'along': m, 'cross': m, 'norm': m}.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError('quantile must be in (0, 1)')
    parts = {'along': [], 'cross': [], 'norm': []}
    for w in windows:
        lon = np.asarray(w.lon, dtype=np.float64)
        lat = np.asarray(w.lat, dtype=np.float64)
        sog = np.asarray(w.sog, dtype=np.float64) * KNOT_MS
        psi = np.radians(np.asarray(w.cog, dtype=np.float64))
        u = np.stack([np.sin(psi), np.cos(psi)], axis=-1)          # (east, north)
        mlon = m_per_deg_lon(float(0.5 * (lat[0] + lat[-1])))   # scalar per window
        disp = np.stack([(lon[1:] - lon[:-1]) * mlon,
                         (lat[1:] - lat[:-1]) * M_PER_DEG_LAT], axis=-1)
        vel = w.dt_s * 0.5 * (sog[:-1, None] * u[:-1] + sog[1:, None] * u[1:])
        e = disp - vel                                           # (L-1, 2)
        vdir = vel / np.linalg.norm(vel, axis=-1, keepdims=True).clip(1e-6)
        ea = (e * vdir).sum(-1)
        parts['along'].append(np.abs(ea))
        parts['cross'].append(np.linalg.norm(e - ea[..., None] * vdir, axis=-1))
        parts['norm'].append(np.linalg.norm(e, axis=-1))
    pooled = {k: np.concatenate(v) for k, v in parts.items()}
    return {k: float(np.quantile(v, quantile)) for k, v in pooled.items()}


def resolve_kin_floors(args, quantiles: dict) -> dict:
    """Combine explicit config floors with the auto anchor (pure function).

    alpha > 0 derives the dead zone as alpha x residual quantile in the form
    the explicit keys selected: split if any split floor is positive, else
    fused. alpha = 0 keeps the explicit floors untouched (legacy behaviour).
    """
    alpha = float(getattr(args, 'kin_floor_alpha', 0.0) or 0.0)
    explicit = {'kin_floor_m': float(getattr(args, 'kin_floor_m', 0.0) or 0.0),
                'kin_floor_along_m': float(getattr(args, 'kin_floor_along_m', 0.0) or 0.0),
                'kin_floor_cross_m': float(getattr(args, 'kin_floor_cross_m', 0.0) or 0.0)}
    if alpha <= 0.0:
        return {'mode': 'explicit', 'alpha': 0.0, **explicit}
    if explicit['kin_floor_along_m'] > 0 or explicit['kin_floor_cross_m'] > 0:
        return {'mode': 'auto-split', 'alpha': alpha,
                'kin_floor_m': 0.0,
                'kin_floor_along_m': alpha * quantiles['along'],
                'kin_floor_cross_m': alpha * quantiles['cross']}
    return {'mode': 'auto-fused', 'alpha': alpha,
            'kin_floor_m': alpha * quantiles['norm'],
            'kin_floor_along_m': 0.0, 'kin_floor_cross_m': 0.0}


# =====================================================================
# Training
# =====================================================================
def train(args, data: AISDataset, geo) -> str:
    from training_loop import train_impl
    return train_impl(args, data, geo)


# =====================================================================
# Evaluation
# =====================================================================
def csi_complete(obs_phys: dict, m: np.ndarray) -> dict:
    """Cubic-spline interpolation over observed points (index space)."""
    obs = np.where(m > 0.5)[0]
    miss = np.where(m <= 0.5)[0]
    out = {}
    for key in ("lon", "lat", "sog"):
        cs = CubicSpline(obs, obs_phys[key][obs])
        out[key] = cs(miss)
    cog_unwrapped = np.unwrap(np.radians(obs_phys["cog"][obs]))
    out["cog"] = np.degrees(CubicSpline(obs, cog_unwrapped)(miss)) % 360.0
    return out


# =====================================================================
# Raw-message protocol (benchmark-unified evaluation)
# =====================================================================
def baseline_gap(L: int, ratio: float) -> tuple[int, int]:
    """CSI/baseline mask convention: start = int((1-r)/2*L), K = int(r*L)."""
    K = int(ratio * L)
    return int((1.0 - ratio) / 2.0 * L), K


def build_raw_condition(w, ratio: float) -> dict:
    """Uniform-grid condition built from OBSERVED raw messages only.

    The raw-protocol task hides raw rows [s, s+K) (baseline mask convention).
    The missing TIME interval is [t_s, t_{s+K-1}]; uniform positions inside it
    are unobserved, all others are linear interpolations of observed raw rows
    (no hidden raw value ever enters the condition). Also returns the raw
    ground truth and per-window raw mask for scoring.
    """
    L = len(w.lon)
    if w.time_s is None or w.raw_lon is None:
        raise ValueError("raw-protocol evaluation needs raw values in Window")
    t = w.time_s
    s, K = baseline_gap(L, ratio)
    e = s + K
    tau = np.linspace(t[0], t[-1], L)
    gap_t = (tau >= t[s]) & (tau <= t[e - 1])

    keep = np.ones(L, dtype=bool)
    keep[s:e] = False                       # observed raw rows only
    tk = t[keep]
    cog_un = np.unwrap(np.radians(w.raw_cog[keep]))
    obs = ~gap_t
    y = np.zeros((L, 5), dtype=np.float64)
    if obs.any():
        y[obs, 0] = np.interp(tau[obs], tk, w.raw_lon[keep])
        y[obs, 1] = np.interp(tau[obs], tk, w.raw_lat[keep])
        cog_o = np.degrees(np.interp(tau[obs], tk, cog_un))
        y[obs, 2] = np.sin(np.radians(cog_o))
        y[obs, 3] = np.cos(np.radians(cog_o))
        y[obs, 4] = np.interp(tau[obs], tk, w.raw_sog[keep])

    m = obs.astype(np.float32)
    obs_idx = np.where(obs)[0]
    gap_idx = np.where(~obs)[0]
    a = int(obs_idx[obs_idx < gap_idx[0]].max())
    b = int(obs_idx[obs_idx > gap_idx[-1]].min())
    miss_raw = np.zeros(L, dtype=bool)
    miss_raw[s:e] = True
    return {"y": y, "m": m, "a": a, "b": b, "miss_raw": miss_raw, "s": s, "e": e}


@torch.no_grad()
def run_repeat_raw(args, sampler, data, geo, device, ratio: float,
                   windows, record_writer=None) -> dict:
    """One sampling repeat scored on the raw-message protocol.

    Predictions live on the uniform grid; they are linearly interpolated to
    the hidden raw message times, then projected again on the final missing
    positions when use_proj is enabled. All metrics and saved predictions use
    this final output. Aggregation matches _run_repeat (pooled_rmse_v2).
    """
    conds = [build_raw_condition(w, ratio) for w in windows]
    N = len(conds)
    n_wp = int(getattr(args, 'geo_waypoints', 0) or 0)
    if n_wp > 0:
        from geo_waypoints import augment_with_waypoints
        probes = _probe_members(args, sampler, data, windows, conds)
        touched, injected = augment_with_waypoints(
            conds, windows, probes, sampler.geo, n_wp=n_wp)
        print(f'[waypoints] {touched}/{N} windows rerouted, '
              f'{injected} pseudo-observations', flush=True)
    L = len(windows[0].lon)
    # Normalize first, THEN zero the gap rows (same convention as
    # GapWindowDataset: zeros live in normalized space, not physical space).
    y_all = np.stack([np.where(c["m"][:, None] > 0.5,
                               data.scaler.transform(c["y"]),
                               0.0).astype(np.float32)
                      for c in conds])
    m_all = np.stack([c["m"] for c in conds])
    a_all = np.array([c["a"] for c in conds], dtype=np.int64)
    b_all = np.array([c["b"] for c in conds], dtype=np.int64)

    preds = [None] * N
    bs = args.eval_batch
    for s0 in range(0, N, bs):
        sl = slice(s0, min(s0 + bs, N))
        y = torch.from_numpy(y_all[sl])
        m = torch.from_numpy(m_all[sl])
        a = torch.from_numpy(a_all[sl])
        b = torch.from_numpy(b_all[sl])
        out = sampler(y.to(device), m.to(device), a.to(device),
                      b.to(device),
                      build_raw_chord_ops(conds, windows, sl, 1, device)
                      if getattr(sampler, 'raw_tau_m', 0.0) > 0 else None
                      ).cpu().numpy()          # (B, L, 5) normalized
        dec = data.decode(out)
        for j in range(y.shape[0]):
            preds[s0 + j] = {k: np.asarray(v)[j] for k, v in dec.items()}

    agg: dict = {}
    for i, w in enumerate(windows):
        c = conds[i]
        s, e = c["s"], c["e"]
        tau = np.linspace(w.time_s[0], w.time_s[-1], L)
        tt = w.time_s[s:e]
        p = preds[i]
        pred_full = {"lon": w.raw_lon.copy(), "lat": w.raw_lat.copy(),
                     "sog": w.raw_sog.copy(), "cog": w.raw_cog.copy()}
        pred_full["lon"][s:e] = np.interp(tt, tau, p["lon"])
        pred_full["lat"][s:e] = np.interp(tt, tau, p["lat"])
        pred_full["sog"][s:e] = np.interp(tt, tau, p["sog"])
        pred_full["cog"][s:e] = np.degrees(np.interp(
            tt, tau, np.unwrap(np.radians(p["cog"])))) % 360.0
        before_projection = pred_full
        pred_full, projected_count = project_final_missing(
            pred_full, c["miss_raw"], geo, sampler.tau_m, enabled=sampler.use_proj)
        true_full = {"lon": w.raw_lon, "lat": w.raw_lat,
                     "sog": w.raw_sog, "cog": w.raw_cog}
        dt_raw = float(np.median(np.diff(w.time_s)))
        pm = compute_metrics(pred_full, true_full, c["miss_raw"], geo,
                             dt_s=dt_raw)
        if record_writer is not None:
            record_writer.write(i, w, pred_full, true_full, c["miss_raw"], pm, geo,
                                before_projection=before_projection,
                                projected_count=projected_count)
        for k, v in pm.items():
            agg[k] = agg.get(k, 0.0) + (v * v if 'rmse' in k else v)
    return {k: (float(np.sqrt(v / N)) if 'rmse' in k else
                v if k == 'n_points' else v / N) for k, v in agg.items()}


# =====================================================================
# Inference-time fusion (v3-lite): K-draw ensemble + anchor taper +
# adaptive cubic-Hermite kinematic fusion. Every step consumes observed
# inputs only; the fusion weight is fitted on VALIDATION windows.
# =====================================================================
# Upper bound on rows (windows x members) fed to the sampler per reverse
# pass. The network normalizes with GroupNorm only, so rows are independent
# of their batch neighbours and folding the K ensemble members into the
# batch dimension is distribution-free: every member stays an i.i.d. draw
# from the same reverse-diffusion kernel; only the RNG stream layout
# changes. 640 = the default 64-window batch x the 10-draw ensemble.
ENSEMBLE_ROW_CAP = 640


def build_raw_chord_ops(conds, windows, sl, reps, device):
    """Hidden-raw-message interpolation operator, batched for the sampler.

    Every hidden raw time t lies between uniform grid states k and k+1 with
    weights (1-u, u) — exactly the operator that maps grid predictions onto
    the scored raw positions. Returns (klo, wlo, whi, valid) padded to the
    widest gap in the slice and repeat-interleaved alongside the ensemble
    members, or None when the slice hides no raw rows."""
    ks, us = [], []
    for j in range(sl.start, sl.stop):
        w = windows[j]
        c = conds[j]
        L = len(w.lon)
        tau0, tau1 = float(w.time_s[0]), float(w.time_s[-1])
        dtau = (tau1 - tau0) / (L - 1)
        tt = np.asarray(w.time_s[c["s"]:c["e"]], dtype=np.float64)
        pos = (tt - tau0) / dtau if dtau > 0 else np.zeros_like(tt)
        k = np.floor(pos).astype(np.int64).clip(0, L - 2)
        ks.append(k)
        us.append(np.clip(pos - k, 0.0, 1.0))
    R = max((len(k) for k in ks), default=0)
    if R == 0:
        return None
    B = len(ks)
    klo = np.zeros((B, R), dtype=np.int64)
    wlo = np.zeros((B, R), dtype=np.float32)
    valid = np.zeros((B, R), dtype=bool)
    for i, (k, u) in enumerate(zip(ks, us)):
        klo[i, :len(k)] = k
        wlo[i, :len(u)] = 1.0 - u.astype(np.float32)
        valid[i, :len(k)] = True
    ops = (torch.as_tensor(klo, device=device),
           torch.as_tensor(wlo, device=device),
           1.0 - torch.as_tensor(wlo, device=device),
           torch.as_tensor(valid, device=device))
    if reps > 1:
        ops = tuple(o.repeat_interleave(reps, dim=0) for o in ops)
    return ops


@torch.no_grad()
def _probe_members(args, sampler, data, windows, conds):
    """One unguided member per window, decoded to physical predictions.

    The probe exposes the network's own land-fall pattern; the caller uses
    it to place geodesic waypoints before the constrained sampling pass."""
    y_all = np.stack([np.where(c["m"][:, None] > 0.5,
                               data.scaler.transform(c["y"]),
                               0.0).astype(np.float32)
                      for c in conds])
    m_all = np.stack([c["m"] for c in conds])
    a_all = np.array([c["a"] for c in conds], dtype=np.int64)
    b_all = np.array([c["b"] for c in conds], dtype=np.int64)
    preds = [None] * len(conds)
    bs = args.eval_batch
    for s0 in range(0, len(conds), bs):
        sl = slice(s0, min(s0 + bs, len(conds)))
        out = sampler(torch.from_numpy(y_all[sl]).to(args.device),
                      torch.from_numpy(m_all[sl]).to(args.device),
                      torch.from_numpy(a_all[sl]).to(args.device),
                      torch.from_numpy(b_all[sl]).to(args.device)).cpu().numpy()
        dec = data.decode(out)
        for j in range(sl.stop - sl.start):
            preds[s0 + j] = {k: np.asarray(v)[j] for k, v in dec.items()}
    return preds


@torch.no_grad()
def sample_grid_raw(args, sampler, data, windows, ratio, n_samples, seed0):
    """n_samples independent reverse-diffusion draws per window (grid space).

    Returns (conds, samples): conds from build_raw_condition; samples[k][i]
    is the decoded PHYSICAL prediction dict of draw k for window i.

    Members are folded into the batch dimension (see ENSEMBLE_ROW_CAP) so
    one reverse pass yields several draws instead of n_samples sequential
    sampler calls per window batch. n_samples == 1 keeps the exact call
    sequence of the historic single-draw implementation."""
    conds = [build_raw_condition(w, ratio) for w in windows]
    N = len(conds)
    n_wp = int(getattr(args, 'geo_waypoints', 0) or 0)
    if n_wp > 0:
        from geo_waypoints import augment_with_waypoints
        probes = _probe_members(args, sampler, data, windows, conds)
        touched, injected = augment_with_waypoints(
            conds, windows, probes, sampler.geo, n_wp=n_wp)
        print(f'[waypoints] {touched}/{N} windows rerouted, '
              f'{injected} pseudo-observations', flush=True)
    y_all = np.stack([np.where(c["m"][:, None] > 0.5,
                               data.scaler.transform(c["y"]),
                               0.0).astype(np.float32)
                      for c in conds])
    m_all = np.stack([c["m"] for c in conds])
    a_all = np.array([c["a"] for c in conds], dtype=np.int64)
    b_all = np.array([c["b"] for c in conds], dtype=np.int64)
    samples = [[None] * N for _ in range(n_samples)]
    torch.manual_seed(seed0)
    bs = args.eval_batch
    members_per_pass = max(1, ENSEMBLE_ROW_CAP // max(1, bs))
    for s0 in range(0, N, bs):
        sl = slice(s0, min(s0 + bs, N))
        nb = sl.stop - sl.start
        y = torch.from_numpy(y_all[sl]).to(args.device)
        m = torch.from_numpy(m_all[sl]).to(args.device)
        a = torch.from_numpy(a_all[sl]).to(args.device)
        b = torch.from_numpy(b_all[sl]).to(args.device)
        for k0 in range(0, n_samples, members_per_pass):
            reps = min(k0 + members_per_pass, n_samples) - k0
            if reps == 1:
                yk, mk, ak, bk = y, m, a, b
            else:
                yk = y.repeat_interleave(reps, dim=0)
                mk = m.repeat_interleave(reps, dim=0)
                ak = a.repeat_interleave(reps, dim=0)
                bk = b.repeat_interleave(reps, dim=0)
                raw_ops = (build_raw_chord_ops(conds, windows, sl, reps, args.device)
                       if getattr(sampler, 'raw_tau_m', 0.0) > 0 else None)
            out = sampler(yk, mk, ak, bk, raw_ops).cpu().numpy()
            # window-major layout [w0 k0, w0 k1, ..., w1 k0, ...]: regroup
            # per member, then decode exactly as the single-draw path did.
            out = out.reshape(nb, reps, *out.shape[1:])
            for ki in range(reps):
                dec = data.decode(out[:, ki])
                for j in range(nb):
                    samples[k0 + ki][s0 + j] = {key: np.asarray(v)[j]
                                                for key, v in dec.items()}
    return conds, samples


_HIST_FIELD_CACHE: dict = {}
_COND_PRIOR_CACHE: dict = {}


def cond_prior(args):
    """Cached ConditionalDensityPrior for hist_fusion_mode='cond'.

    Retrieval library = train-split segment corpus (test MMSIs absent by
    construction); the condition consumes observed points only."""
    if str(getattr(args, 'hist_fusion_mode', 'global')) != 'cond':
        return None
    path = str(getattr(args, 'hist_corpus_path', '') or '')
    if not path:
        raise ValueError('hist_fusion_mode=cond requires hist_corpus_path')
    if not os.path.isabs(path):
        path = os.path.normpath(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path))
    if path not in _COND_PRIOR_CACHE:
        from hist_prior.conditional_density import ConditionalDensityPrior
        _COND_PRIOR_CACHE[path] = ConditionalDensityPrior(path)
    return _COND_PRIOR_CACHE[path]


def _cond_anchor_dict(lon, lat, sog, idx3):
    """Observed anchor dict {lon, lat, heading, sog} from ~3 grid indices."""
    from hist_prior.conditional_density import M_PER_DEG_LAT, m_per_deg_lon, unit
    la = float(np.mean(lat[idx3]))
    ux, uy = unit((lon[idx3[-1]] - lon[idx3[0]]) * m_per_deg_lon(la),
                  (lat[idx3[-1]] - lat[idx3[0]]) * M_PER_DEG_LAT)
    return {'lon': float(lon[idx3[-1]]), 'lat': la, 'ux': ux, 'uy': uy,
            'sog': float(np.mean(sog[idx3]))}


def build_cond_prior_window(prior, w, cond):
    """Per-window conditional density rho(p|C), or None on empty retrieval.

    Anchors and gap duration come from the OBSERVED grid points only."""
    m = np.asarray(cond["m"]) > 0.5
    gap = ~m
    if not gap.any():
        return None
    gi = np.nonzero(gap)[0]
    obs = np.nonzero(m)[0]
    head_i = obs[obs < gi.min()][-3:]
    tail_i = obs[obs > gi.max()][:3]
    if len(head_i) < 2 or len(tail_i) < 2:
        return None
    lon = np.asarray(w.lon, dtype=float)
    lat = np.asarray(w.lat, dtype=float)
    sog = (np.asarray(getattr(w, 'sog'), dtype=float)
           if getattr(w, 'sog', None) is not None else np.full(len(lon), 10.0))
    time_s = np.asarray(w.time_s, dtype=float)
    dt_s = float(time_s[gi[-1]] - time_s[gi[0]])
    head = _cond_anchor_dict(lon, lat, sog, head_i)
    tail = _cond_anchor_dict(lon, lat, sog, tail_i)
    return prior.build(head, tail, dt_s, lon, lat)


def hist_fusion_field(args):
    """Cached HistDensityField for corridor-weighted ensemble fusion.

    None unless hist_fusion_beta > 0 and hist_density_path is set (same
    resolution rule as land_mask_path: relative paths are CEAJ-rooted)."""
    from hist_field import HistDensityField
    beta = float(getattr(args, 'hist_fusion_beta', 0.0) or 0.0)
    if beta <= 0:
        return None
    path = str(getattr(args, 'hist_density_path', '') or '')
    if not path:
        raise ValueError('hist_fusion_beta > 0 requires hist_density_path')
    if not os.path.isabs(path):
        path = os.path.normpath(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path))
    if path not in _HIST_FIELD_CACHE:
        _HIST_FIELD_CACHE[path] = HistDensityField(path)
    return _HIST_FIELD_CACHE[path]


def _corridor_weights(w, cond, members, hist, beta: float, anchor_theta: float,
                      prior=None, built=None):
    """Anchor-gated corridor-consistency weights over the ensemble draws.

    Two density sources:
      global (hist field) — gate: mean OBSERVED density >= anchor_theta
        (route persistence 93.5% / 84.8% on D1 / p2);
      conditional (prior + built rho(p|C)) — gate: retrieval succeeded; the
        density concentrates on the route branch compatible with the
        observed anchors (truth coverage 88% / 91% at rho >= 0.3 vs 6% /
        28% for the global field).
    Weight: exp(beta * mean density of the draw's own gap path), normalized
    — draws that excursion off the corridor are downweighted. Consumes
    observed inputs and train-split data only, never hidden truth."""
    if beta <= 0 or len(members) < 2:
        return None
    obs = np.asarray(cond["m"]) > 0.5
    gap = ~obs
    if not gap.any():
        return None
    if prior is not None:
        if built is None:
            return None
        means = np.array([
            float(prior.query(built, np.asarray(g["lon"])[gap],
                              np.asarray(g["lat"])[gap]).mean())
            for g in members])
    else:
        if hist is None:
            return None
        r_anchor = hist.query_torch(
            torch.as_tensor(np.asarray(w.lon)[obs], dtype=torch.float32),
            torch.as_tensor(np.asarray(w.lat)[obs], dtype=torch.float32))
        if float(r_anchor.mean()) < anchor_theta:
            return None
        means = np.array([
            float(hist.query_torch(
                torch.as_tensor(np.asarray(g["lon"])[gap], dtype=torch.float32),
                torch.as_tensor(np.asarray(g["lat"])[gap], dtype=torch.float32)).mean())
            for g in members])
    weights = np.exp(beta * (means - means.max()))
    return weights / weights.sum()


def ensemble_raw_full(w, cond, members, reduce: str = 'mean', hist=None,
                      hist_beta: float = 0.0, hist_anchor_theta: float = 0.05,
                      prior=None, built=None, geo=None, water_tau_m: float = 100.0):
    """Ensemble reduction of the member draws, mapped to the hidden raw times.

    'mean': arithmetic mean (posterior mean — the RMSE-optimal point estimate).
    'median': pointwise median (the MAE-optimal estimate; the headline metric
    is hav MAE and the K-draw spread is heavy-tailed, so the median trims the
    wild draws that pull the mean). 'mean_water': the mean wherever it stays
    in water with margin, otherwise the position of the member closest to the
    mean among the members that are in water there — members individually
    avoid land along DIFFERENT legal routes, and their pointwise average cuts
    straight through the coastline in between, so at topologically multimodal
    positions the aggregation switches to one real member's realization.
    cog uses the circular mean in mean/median modes and the picked member's
    heading in mean_water; observed raw rows keep their observed values (the
    sampler's write-back pins them in every draw).

    With hist_beta > 0 the reduction becomes the corridor-weighted mean in
    anchor-gated windows (see _corridor_weights); ungated windows keep the
    plain reducer."""
    if reduce not in ('mean', 'median', 'mean_water'):
        raise ValueError(f'unknown ensemble reduce mode: {reduce}')
    if reduce == 'mean_water' and geo is None:
        raise ValueError('mean_water reduction requires geo')
    weights = _corridor_weights(w, cond, members, hist, hist_beta,
                                hist_anchor_theta, prior=prior, built=built)
    s, e = cond["s"], cond["e"]
    tau = np.linspace(w.time_s[0], w.time_s[-1], len(w.lon))
    tt = w.time_s[s:e]
    stack = {k: [] for k in ("lon", "lat", "sog")}
    stack_sin, stack_cos = [], []
    sin_acc = np.zeros(e - s)
    cos_acc = np.zeros(e - s)
    member_weights = (weights if weights is not None else np.ones(len(members)))
    for g, w_k in zip(members, member_weights):
        for k in ("lon", "lat", "sog"):
            stack[k].append(np.interp(tt, tau, g[k]))
        psi = np.radians(np.interp(tt, tau, g["cog"]))
        stack_sin.append(np.sin(psi))
        stack_cos.append(np.cos(psi))
        sin_acc += w_k * np.sin(psi)
        cos_acc += w_k * np.cos(psi)
    if weights is not None:
        reducer = (lambda a: np.average(np.stack(a), axis=0, weights=weights))
    else:
        reducer = ((lambda a: np.median(np.stack(a), axis=0)) if reduce == 'median'
                   else (lambda a: np.mean(np.stack(a), axis=0)))
    pred_full = {"lon": w.raw_lon.copy(), "lat": w.raw_lat.copy(),
                 "sog": w.raw_sog.copy(), "cog": w.raw_cog.copy()}
    if reduce == 'mean_water' and weights is None:
        LON = np.stack(stack["lon"])
        LAT = np.stack(stack["lat"])
        SOG = np.stack(stack["sog"])
        SIN = np.stack(stack_sin)
        COS = np.stack(stack_cos)
        mlon, mlat = LON.mean(axis=0), LAT.mean(axis=0)
        d_mean = geo.sdf.query_np(mlon, mlat)
        d_mem = geo.sdf.query_np(LON.ravel(), LAT.ravel()).reshape(LON.shape)
        ok_mean = d_mean >= water_tau_m
        legal = d_mem >= water_tau_m
        has_legal = legal.any(axis=0)
        dev = (LON - mlon) ** 2 + (LAT - mlat) ** 2
        pick = np.where(has_legal,
                        np.argmin(np.where(legal, dev, np.inf), axis=0),
                        np.argmax(d_mem, axis=0)).astype(np.int64)
        gi = np.arange(LON.shape[1])
        pred_full["lon"][s:e] = np.where(ok_mean, mlon, LON[pick, gi])
        pred_full["lat"][s:e] = np.where(ok_mean, mlat, LAT[pick, gi])
        pred_full["sog"][s:e] = np.where(ok_mean, SOG.mean(axis=0), SOG[pick, gi])
        sin_o = np.where(ok_mean, SIN.mean(axis=0), SIN[pick, gi])
        cos_o = np.where(ok_mean, COS.mean(axis=0), COS[pick, gi])
        pred_full["cog"][s:e] = np.degrees(np.arctan2(sin_o, cos_o)) % 360.0
        return pred_full
    for k in ("lon", "lat", "sog"):
        pred_full[k][s:e] = reducer(stack[k])
    pred_full["cog"][s:e] = np.degrees(np.arctan2(sin_acc, cos_acc)) % 360.0
    return pred_full


@torch.no_grad()
def run_repeat_fused(args, sampler, data, geo, device, ratio, windows,
                     w_herm, seed0, record_writer=None, hist_beta: float = 0.0) -> dict:
    """One fused evaluation run: K draws -> ensemble mean -> taper -> Hermite
    mix -> final land projection, scored on the raw-message protocol.
    hist_beta > 0 switches the ensemble mean to the anchor-gated
    corridor-weighted mean (historical prior at inference)."""
    prior = cond_prior(args) if hist_beta > 0 else None
    hist = hist_fusion_field(args) if (hist_beta > 0 and prior is None) else None
    conds, samples = sample_grid_raw(args, sampler, data, windows, ratio,
                                     int(args.infer_ensemble), seed0)
    N = len(windows)
    agg: dict = {}
    for i, w in enumerate(windows):
        c = conds[i]
        built = (build_cond_prior_window(prior, w, c) if prior is not None else None)
        pred_full = ensemble_raw_full(w, c, [s[i] for s in samples],
                                      reduce=str(getattr(args, 'ensemble_reduce', 'mean')),
                                      hist=hist, hist_beta=hist_beta,
                                      hist_anchor_theta=float(getattr(
                                          args, 'hist_fusion_anchor_theta', 0.05)),
                                      prior=prior, built=built,
                                      geo=(geo if str(getattr(
                                          args, 'ensemble_reduce', 'mean')) == 'mean_water' else None))
        fused = fuse_window(w, c, pred_full, w_herm=w_herm,
                            use_taper=bool(int(getattr(args, "infer_taper", 1))),
                            geo=(geo if int(getattr(args, 'fusion_water_gate', 0) or 0)
                                 else None))
        before_projection = fused
        fused, projected_count = project_final_missing(
            fused, c["miss_raw"], geo, sampler.tau_m, enabled=sampler.use_proj)
        true_full = {"lon": w.raw_lon, "lat": w.raw_lat,
                     "sog": w.raw_sog, "cog": w.raw_cog}
        dt_raw = float(np.median(np.diff(w.time_s)))
        pm = compute_metrics(fused, true_full, c["miss_raw"], geo, dt_s=dt_raw)
        if record_writer is not None:
            record_writer.write(i, w, fused, true_full, c["miss_raw"], pm, geo,
                                before_projection=before_projection,
                                projected_count=projected_count)
        for k, v in pm.items():
            agg[k] = agg.get(k, 0.0) + (v * v if 'rmse' in k else v)
    return {k: (float(np.sqrt(v / N)) if 'rmse' in k else
                v if k == 'n_points' else v / N) for k, v in agg.items()}


@torch.no_grad()
def fit_fusion_weights(args, sampler, data, geo, device, ratios):
    """Fit the Hermite-fusion weight (and the corridor-fusion beta when
    hist_fusion_beta > 0) per ratio on VALIDATION windows only.

    The validation split is held out by vessel hash during training; no test
    window or test metric participates. The beta grid always contains 0, so
    validation can also turn the corridor weighting off. The K member draws
    are sampled once per ratio and reused for every candidate. Returns
    ({ratio: w*}, {ratio: beta*}, diagnostics)."""
    cap = int(getattr(args, "fusion_val_max_windows", 96) or 0)
    ids = balanced_indices(data.train_windows, data.val_ids, cap, 4242)
    windows = [data.train_windows[i] for i in ids]
    prior = cond_prior(args)
    hist = hist_fusion_field(args) if prior is None else None
    beta_grid = ([0.0, 2.0, 4.0, 8.0, 16.0]
                 if (hist is not None or prior is not None) else [0.0])
    anchor_theta = float(getattr(args, 'hist_fusion_anchor_theta', 0.05))
    reduce_mode = str(getattr(args, 'ensemble_reduce', 'mean'))
    use_taper = bool(int(getattr(args, "infer_taper", 1)))
    w_table, beta_table, diag = {}, {}, {}
    for ratio in ratios:
        conds, samples = sample_grid_raw(args, sampler, data, windows, ratio,
                                         int(args.infer_ensemble), 9000)
        K = len(samples)
        built_list = ([build_cond_prior_window(prior, windows[i], conds[i])
                       for i in range(len(windows))]
                      if prior is not None else [None] * len(windows))
        n_matched = sum(b is not None for b in built_list)
        ens_cache: dict = {}

        def ens_of(beta: float) -> list:
            if beta not in ens_cache:
                ens_cache[beta] = [
                    ensemble_raw_full(windows[i], conds[i],
                                      [samples[k][i] for k in range(K)],
                                      reduce=reduce_mode, hist=hist,
                                      hist_beta=beta, hist_anchor_theta=anchor_theta,
                                      prior=prior, built=built_list[i])
                    for i in range(len(windows))]
            return ens_cache[beta]

        def sweep_hermite(ens: list):
            """Best per-channel Hermite weight + validation hav for this
            ensemble reduction. Precomputes the tapered curve and the Hermite
            baseline per window; each position channel then gets its own
            weight (its MAE objective)."""
            pre = []
            for i, w in enumerate(windows):
                fused0 = fuse_window(w, conds[i], ens[i], w_herm=0.0,
                                     use_taper=use_taper)
                hg = None
                anc = anchors_raw(conds[i]["miss_raw"])
                if anc is not None:
                    idx, a, b = anc
                    hg = hermite_gap(np.asarray(w.time_s), np.asarray(w.raw_lon),
                                     np.asarray(w.raw_lat), np.asarray(w.raw_sog),
                                     np.asarray(w.raw_cog), idx, a, b)
                pre.append((fused0, hg, np.where(conds[i]["miss_raw"])[0],
                            np.asarray(w.raw_lon), np.asarray(w.raw_lat)))

            def chan_err(key: str, wv: float) -> float:
                """MAE-dominated (MAE + alpha*RMSE) validation error."""
                tot = tot2 = n = 0.0
                for fused0, hg, miss, tlon, tlat in pre:
                    truth = tlon if key == "lon" else tlat
                    cur = np.asarray(fused0[key], dtype=np.float64)[miss]
                    if hg is not None and wv > 0.0:
                        cur = wv * hg[key] + (1.0 - wv) * cur
                    e = cur - truth[miss]
                    tot += float(np.abs(e).sum())
                    tot2 += float((e ** 2).sum())
                    n += miss.size
                n = max(n, 1)
                alpha = float(getattr(args, "fusion_rmse_weight", 0.25))
                return tot / n + alpha * float(np.sqrt(tot2 / n))

            best, sweeps = {}, {}
            for key in ("lon", "lat"):
                best_w, best_err = 0.0, float("inf")
                sw = []
                for wv in np.arange(0.0, 1.0001, 0.05):
                    err = chan_err(key, float(wv))
                    sw.append((round(float(wv), 2), round(err, 6)))
                    if err < best_err:
                        best_err, best_w = err, float(wv)
                best[key] = best_w
                sweeps[key] = sw
            hav_tot = n = 0.0
            for i, w in enumerate(windows):
                fused = fuse_window(w, conds[i], ens[i], w_herm=best,
                                    use_taper=use_taper)
                miss = conds[i]["miss_raw"]
                hav_tot += float(hav_m(np.asarray(fused["lon"])[miss],
                                       np.asarray(fused["lat"])[miss],
                                       np.asarray(w.raw_lon)[miss],
                                       np.asarray(w.raw_lat)[miss]).sum())
                n += int(miss.sum())
            return best, sweeps, hav_tot / max(n, 1)

        best_beta, best_w, best_hav, best_sweeps = 0.0, None, float("inf"), None
        beta_havs = []
        for beta in beta_grid:
            w_best, sweeps, hav = sweep_hermite(ens_of(beta))
            beta_havs.append((beta, round(hav, 1)))
            if best_w is None or hav < best_hav - 1e-9:
                best_beta, best_w, best_hav, best_sweeps = beta, w_best, hav, sweeps
        print(f"[fusion-beta] d{args.dataset_type} ratio={ratio} "
              f"val_hav per beta: {beta_havs}")
        w_table[str(ratio)] = best_w
        beta_table[str(ratio)] = best_beta
        diag[str(ratio)] = {"n_val_windows": len(windows), "best_w": best_w,
                            "best_beta": best_beta, "val_hav_m": best_hav,
                            "cond_match_windows": (n_matched if prior is not None
                                                   else None),
                            "sweep_w_channel_mae": best_sweeps}
        print(f"[fusion] d{args.dataset_type} ratio={ratio}: "
              f"w* lon={best_w['lon']:.2f} lat={best_w['lat']:.2f} "
              f"beta*={best_beta:g} val_hav={best_hav / 1000:.2f}km "
              f"({len(windows)} val windows"
              + (f", {n_matched} cond-matched)" if prior is not None else ")"))
    return w_table, beta_table, diag


def kinematic_residuals_m(pred: dict, miss: np.ndarray, dt_s: float,
                          m_per_deg_l: float) -> np.ndarray:
    """Trapezoidal kinematic residuals ||e_i|| [m] on S = {a..b-1} (paper Sec. 2.3).

    Identical to the training-side L_kin (metres, trapezoidal integration,
    interval set includes both boundary intervals), reported unnormalised:
    e_i = p_{i+1} - p_i - dt/2 (v_i u_i + v_{i+1} u_{i+1}).
    """
    idx = np.where(miss)[0]
    a, b = int(idx[0]) - 1, int(idx[-1]) + 1          # last / first observed point
    lon = np.asarray(pred["lon"], dtype=np.float64)
    lat = np.asarray(pred["lat"], dtype=np.float64)
    sog_ms = np.asarray(pred["sog"], dtype=np.float64) * KNOT_MS
    psi = np.radians(np.asarray(pred["cog"], dtype=np.float64))
    u = np.stack([np.sin(psi), np.cos(psi)], axis=-1)          # (east, north)
    disp = np.stack([(lon[1:] - lon[:-1]) * m_per_deg_l,
                     (lat[1:] - lat[:-1]) * M_PER_DEG_LAT], axis=-1)
    vel = 0.5 * dt_s * (sog_ms[:-1, None] * u[:-1] + sog_ms[1:, None] * u[1:])
    e = disp - vel                                           # (L-1, 2)
    return np.linalg.norm(e[a:b], axis=1)                    # ||e_i||, i in [a, b-1]


def compute_metrics(pred: dict, true: dict, miss: np.ndarray, geo,
                    dt_s: float = 60.0) -> dict:
    """All metrics over the missing region only (paper Sec. 3.1)."""
    lon_e = pred["lon"][miss] - true["lon"][miss]
    lat_e = pred["lat"][miss] - true["lat"][miss]
    hav = haversine_m(pred["lon"][miss], pred["lat"][miss],
                      true["lon"][miss], true["lat"][miss])
    sog_e = pred["sog"][miss] - true["sog"][miss]
    d_cog = np.abs(pred["cog"][miss] - true["cog"][miss]) % 360.0
    cog_e = np.minimum(d_cog, 360.0 - d_cog)
    on_land = ~geo.is_water_cell(pred["lon"][miss], pred["lat"][miss])
    lat_mid = 0.5 * (geo.sdf.lat_min + geo.sdf.lat_max)
    kin = kinematic_residuals_m(pred, miss, dt_s, m_per_deg_lon(lat_mid))
    return {
        "lon_mae": float(np.abs(lon_e).mean()), "lon_rmse": float(np.sqrt((lon_e ** 2).mean())),
        "lat_mae": float(np.abs(lat_e).mean()), "lat_rmse": float(np.sqrt((lat_e ** 2).mean())),
        "hav_mae_m": float(hav.mean()), "hav_rmse_m": float(np.sqrt((hav ** 2).mean())),
        "sog_mae_kn": float(np.abs(sog_e).mean()),
        "sog_rmse_kn": float(np.sqrt((sog_e ** 2).mean())),
        "cog_mae_deg": float(cog_e.mean()),
        "cog_rmse_deg": float(np.sqrt((cog_e ** 2).mean())),
        "kin_mae_m": float(kin.mean()), "kin_rmse_m": float(np.sqrt((kin ** 2).mean())),
        "lfr": float(on_land.mean()), "n_points": int(miss.sum()),
    }


def _run_repeat(args, sampler, loader, data, geo, device, *,
                windows=None, record_writer=None) -> dict:
    if record_writer is not None and (windows is None or len(windows) != len(loader.dataset)):
        raise ValueError('Recording requires windows in the evaluation loader order')
    agg: dict = {}
    n_w = 0
    for x0, y, m, a, b, dt in loader:
        pred_norm = sampler(y.to(device), m.to(device), a.to(device),
                            b.to(device)).cpu().numpy()
        pred = data.decode(pred_norm)
        true = data.decode(x0.numpy())
        miss = (m.numpy() <= 0.5)
        for i in range(x0.shape[0]):
            pm = compute_metrics({k: v[i] for k, v in pred.items()},
                                 {k: v[i] for k, v in true.items()}, miss[i], geo,
                                 dt_s=float(dt[i]))
            if record_writer is not None:
                record_writer.write(n_w + i, windows[n_w + i],
                                    {k: v[i] for k, v in pred.items()},
                                    {k: v[i] for k, v in true.items()}, miss[i], pm, geo)
            for k, v in pm.items():
                agg[k] = agg.get(k, 0.0) + (v * v if 'rmse' in k else v)
        n_w += x0.shape[0]
    if n_w == 0:
        raise ValueError('Empty evaluation split')
    return {k: (float(np.sqrt(v / n_w)) if 'rmse' in k else
                v if k == 'n_points' else v / n_w) for k, v in agg.items()}


def _run_csi(ds, data, geo) -> dict:
    agg: dict = {}
    for i in range(len(ds)):
        x0, y, m, a, b, dt = ds[i]
        phys = data.decode(x0.unsqueeze(0).numpy())
        miss = (m.numpy() <= 0.5)
        comp = csi_complete({k: v[0] for k, v in phys.items()}, m.numpy())
        pred_full = {k: v[0].copy() for k, v in phys.items()}
        for k in ("lon", "lat", "sog", "cog"):
            pred_full[k][miss] = comp[k]
        pm = compute_metrics(pred_full, {k: v[0] for k, v in phys.items()}, miss, geo,
                             dt_s=float(dt))
        for k, v in pm.items():
            agg[k] = agg.get(k, 0.0) + (v * v if 'rmse' in k else v)
    return {k: (float(np.sqrt(v / len(ds))) if 'rmse' in k else
                v if k == 'n_points' else v / len(ds)) for k, v in agg.items()}


def make_sampler(args, model, data, geo, loc_window_m):
    return GADDiffSampler(
        model, geo, data.scaler, T=args.T, schedule_name=args.schedule_name,
        beta_1=args.beta_1, beta_T=args.beta_T, cosine_s=args.cosine_s,
        tau_m=args.tau_m, abar_proj_threshold=args.abar_proj_threshold,
        use_proj=bool(args.use_proj), loc_window_m=loc_window_m,
        raw_tau_m=float(getattr(args, 'raw_tau_m', 0.0) or 0.0),
        raw_abar_threshold=float(getattr(args, 'raw_abar_threshold', 0.5) or 0.5),
        map_grid=args.map_grid, use_map_cond=bool(args.use_map_cond),
        amp=bool(args.amp), use_selfcond=bool(getattr(args, 'use_selfcond', 0) or 0),
        sampler=getattr(args, 'sampler', 'ddpm'),
        sampling_steps=getattr(args, 'sampling_steps', 20),
        ddim_eta=getattr(args, 'ddim_eta', 0.0),
        repaint_loops=getattr(args, 'repaint_loops', 0),
        repaint_jump=getattr(args, 'repaint_jump', 25)).to(args.device)


def validation_loaders(args, data):
    ids = balanced_indices(data.train_windows, data.val_ids, args.val_max_windows, args.val_seed)
    X = np.stack([data.encode(data.train_windows[i]) for i in ids])
    dt = np.array([data.train_windows[i].dt_s for i in ids], dtype=np.float32)
    loaders = {}
    for ratio in (float(r) for r in args.eval_ratios.split(',') if r.strip()):
        ds = GapWindowDataset(X, dt, mode='val', ratio=ratio)
        loaders[str(ratio)] = DataLoader(ds, batch_size=args.eval_batch, shuffle=False)
    return loaders, ids


@torch.no_grad()
def validate_completions(args, model, data, geo, loc_window_m, loaders, references):
    sampler = make_sampler(args, model, data, geo, loc_window_m).eval()
    metrics = {}
    for ratio, loader in loaders.items():
        if ratio not in references:
            references[ratio] = _run_csi(loader.dataset, data, geo)
        repeats = []
        for rep in range(args.val_repeats):
            with fixed_torch_seed(args.val_seed + rep, args.device):
                repeats.append(_run_repeat(args, sampler, loader, data, geo, args.device))
        metrics[ratio] = {k: float(np.mean([r[k] for r in repeats])) for k in repeats[0]}
    # Optional ratio emphasis (e.g. 0.2,0.3,0.5 to prioritize heavy missing);
    # absent or empty keeps the legacy equal-ratio weighting.
    raw = str(getattr(args, 'metric_ratio_weights', '') or '')
    ratio_weights = [float(x) for x in raw.split(',')] if raw.strip() else None
    return metric_score(metrics, references, args.metric_weights, ratio_weights), metrics


def evaluate(args, data: AISDataset, geo) -> dict:
    device = args.device
    model, ckpt = load_checkpoint(args.model_path, device)
    # Architecture, diffusion schedule and normalization belong to the weights.
    # Legacy raster resolution remains runtime-controlled. Global/local scales
    # are part of the new checkpoint's input contract and restored together.
    args = SimpleNamespace(**vars(args))
    args.map_mode = model.map_mode  # pre-multiscale checkpoints imply single
    args.map_local_grid = model.map_local_grid
    args.map_local_km = model.map_local_km
    for key, value in ckpt['cfg'].items():
        if key == 'abar_proj_threshold' or (key == 'map_grid' and model.map_mode == 'single'):
            # Do not silently override the requested inference settings.
            continue
        setattr(args, key, value)
    data.scaler.min_ = np.asarray(ckpt['scaler_min'])
    data.scaler.scale_ = np.asarray(ckpt['scaler_scale'])
    # Isotropic-normalization checkpoints carry their channel span; legacy
    # checkpoints default to the classical [0, 1] MinMax range.
    data.scaler.channel_span_ = np.asarray(ckpt.get('scaler_span', np.ones(5)))
    loc_window_m = float(ckpt["loc_window_m"])
    sampler = make_sampler(args, model, data, geo, loc_window_m).eval()

    X_test = np.stack([data.encode(w) for w in data.test_windows])
    dt_test = np.array([w.dt_s for w in data.test_windows], dtype=np.float32)
    windows_test = list(data.test_windows)
    if args.eval_max_windows > 0:
        ids = balanced_indices(data.test_windows, range(len(data.test_windows)),
                               args.eval_max_windows, args.seed)
        X_test, dt_test = X_test[ids], dt_test[ids]
        windows_test = [windows_test[i] for i in ids]
    ratios = [float(r) for r in str(args.eval_ratios).split(",") if r.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    results = {"dataset_type": args.dataset_type, "tag": args.tag,
               "lambdas": ckpt.get("lambdas", {}), "t_proj": sampler.t_proj,
               "loc_window_km": loc_window_m / 1000.0, "repeats": {},
               "sampler": args.sampler, "sampling_steps": args.T if args.sampler == 'ddpm' else args.sampling_steps,
               "repaint_loops": int(getattr(sampler, "repaint_loops", 0)),
               "repaint_jump": int(getattr(sampler, "repaint_jump", 25)),
               "n_windows": len(X_test), "metric_aggregation": "pooled_rmse_v2",
               "test_windows": [w.window_id for w in windows_test],
               "model_path": os.path.abspath(args.model_path),
               "training_seed": ckpt.get("training_args", {}).get("seed"),
               "sampling_seeds": list(range(1000, 1000 + args.sample_repeats)),
               "grid_sampling_seeds": list(range(1000, 1000 + args.sample_repeats)),
               "raw_sampling_seeds": [1000 + rep * max(1, int(getattr(args, 'infer_ensemble', 0) or 0))
                                      for rep in range(args.sample_repeats)],
               "map_grid": args.map_grid, "checkpoint_map_grid": ckpt['cfg'].get('map_grid'),
               "map_mode": model.map_mode, "map_local_grid": model.map_local_grid,
               "map_local_km": model.map_local_km,
               "use_proj": bool(sampler.use_proj), "tau_m": float(sampler.tau_m),
               "raw_output_version": "final_point_projection_v1",
               "final_raw_projection": bool(sampler.use_proj) and getattr(args, 'eval_protocol', 'grid') == 'raw',
               "completion_record_schema": 1,
               "eval_protocol": str(getattr(args, "eval_protocol", "grid"))}

    # v3-lite fusion: fit the Hermite weight on VALIDATION windows (never the
    # test split), then run each raw-protocol repeat as K-draw ensemble +
    # taper + Hermite mix + final projection.
    w_table, beta_table, fusion_diag = {}, {}, {}
    if (int(getattr(args, "infer_ensemble", 0) or 0) > 0
            and str(getattr(args, "eval_protocol", "grid")) == "raw"):
        if int(getattr(args, "infer_hermite", 1) or 0):
            w_table, beta_table, fusion_diag = fit_fusion_weights(
                args, sampler, data, geo, device, ratios)
        else:
            w_table = {str(r): 0.0 for r in ratios}
        results["fusion"] = {
            "ensemble_k": int(args.infer_ensemble),
            "taper": bool(int(getattr(args, "infer_taper", 1) or 0)),
            "hermite": bool(int(getattr(args, "infer_hermite", 1) or 0)),
            "weights": w_table,
            "hist_beta": beta_table,
            "fit_diagnostics": fusion_diag,
        }

    for ratio in ratios:
        ds = GapWindowDataset(X_test, dt_test, mode="test", ratio=ratio)
        loader = DataLoader(ds, batch_size=args.eval_batch, shuffle=False)
        repeats = []
        trajectory_files = {"grid": [], "raw": []}
        for rep in range(args.sample_repeats):
            torch.manual_seed(1000 + rep)
            with CompletionWriter(args, sampler, 'grid', ratio, rep) as writer:
                met = _run_repeat(args, sampler, loader, data, geo, device,
                                  windows=windows_test, record_writer=writer)
                if writer.count != len(windows_test):
                    raise RuntimeError('Incomplete grid trajectory records')
            trajectory_files['grid'].append(writer.relative_path)
            repeats.append(met)
            print(f"[eval] d{args.dataset_type} ratio={ratio} rep={rep}: "
                  f"hav_mae={met['hav_mae_m']/1000:.2f}km lfr={met['lfr']:.4f} "
                  f"sog_mae={met['sog_mae_kn']:.2f}kn cog_mae={met['cog_mae_deg']:.1f}deg")
        csi = None if args.skip_csi else _run_csi(ds, data, geo)
        arr = {k: [r[k] for r in repeats] for k in repeats[0]}
        summary = {
            "gadiff_mean": {k: float(np.mean(v)) for k, v in arr.items()},
            "gadiff_std": {k: float(np.std(v)) for k, v in arr.items()},
            "trajectory_files": trajectory_files,
        }
        if csi is not None:
            # CSI is deterministic (fixed gaps, no sampling): every metric is
            # reported in the same mean+-std format with std = 0 exactly.
            summary["csi_mean"] = {k: float(v) for k, v in csi.items()}
            summary["csi_std"] = {k: 0.0 for k in csi}
        if str(getattr(args, "eval_protocol", "grid")) == "raw":
            raw_repeats = []
            use_fusion = int(getattr(args, "infer_ensemble", 0) or 0) > 0
            for rep in range(args.sample_repeats):
                if use_fusion:
                    with CompletionWriter(args, sampler, 'raw', ratio, rep) as writer:
                        raw_repeats.append(run_repeat_fused(
                            args, sampler, data, geo, device, ratio,
                            windows_test,
                            w_table.get(str(ratio), 0.0),
                            seed0=1000 + rep * int(args.infer_ensemble),
                            record_writer=writer,
                            hist_beta=float(beta_table.get(str(ratio), 0.0))))
                        if writer.count != len(windows_test):
                            raise RuntimeError('Incomplete raw trajectory records')
                else:
                    torch.manual_seed(1000 + rep)
                    with CompletionWriter(args, sampler, 'raw', ratio, rep) as writer:
                        raw_repeats.append(run_repeat_raw(args, sampler, data, geo,
                                                          device, ratio, windows_test,
                                                          record_writer=writer))
                        if writer.count != len(windows_test):
                            raise RuntimeError('Incomplete raw trajectory records')
                trajectory_files['raw'].append(writer.relative_path)
            rarr = {k: [r[k] for r in raw_repeats] for k in raw_repeats[0]}
            summary["gadiff_raw_mean"] = {k: float(np.mean(v)) for k, v in rarr.items()}
            summary["gadiff_raw_std"] = {k: float(np.std(v)) for k, v in rarr.items()}
            rm = summary["gadiff_raw_mean"]
            print(f"[eval][raw] d{args.dataset_type} ratio={ratio}: "
                  f"hav_mae={rm['hav_mae_m']/1000:.2f}km lfr={rm['lfr']:.4f} "
                  f"sog_mae={rm['sog_mae_kn']:.2f}kn cog_mae={rm['cog_mae_deg']:.1f}deg")

        def _print_block(label: str, mean_d: dict, std_d: dict, r: int) -> None:
            print(f"[eval] d{args.dataset_type} ratio={ratio} {label} mean+-std "
                  f"over R={r} repeats:")
            for k in ("lon_mae", "lon_rmse", "lat_mae", "lat_rmse",
                      "hav_mae_m", "hav_rmse_m", "sog_mae_kn", "sog_rmse_kn",
                      "cog_mae_deg", "cog_rmse_deg", "kin_mae_m", "kin_rmse_m", "lfr"):
                print(f"    {k:12s} = {mean_d[k]:12.6f} +- {std_d[k]:.6f}")

        _print_block("GADiff", summary["gadiff_mean"], summary["gadiff_std"],
                     args.sample_repeats)
        if csi is not None:
            _print_block("CSI", summary["csi_mean"], summary["csi_std"], 1)
        results["repeats"][f"{ratio}"] = summary
        out_path = os.path.join(args.out_dir,
                                f"eval_d{args.dataset_type}_{args.tag}_r{ratio}.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[eval] wrote {out_path}")

    tot_path = os.path.join(args.out_dir, f"eval_d{args.dataset_type}_{args.tag}.json")
    with open(tot_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results
