"""GADiff conditional diffusion: trainer and sampler (paper Sec. 2.2-2.4).

Trainer:
  Z_t     = R o (sqrt(ab_t) X0 + sqrt(1-ab_t) eps)          (noise on gap only)
  U_t     = Concat(Y, M, Z_t)
  L_miss  = ||R o (eps - eps_theta)||_F^2 / (5K)
  X0_hat  = Y + R o (Z_t - sqrt(1-ab_t) eps_theta) / sqrt(ab_t)
  L_geo   = E[ w_t/K  sum_{i in G} ([tau - d~(p_i)]_+ / d0)^2 ]
  L_kin   = E[ w_t/(|S| d0^2) sum_{i in S} ||e_i||^2 ]   (trapezoidal)
  L_cog   = E[ w_t/|S| sum_{i in S} ||u_{i+1} - u_i||^2 ]
  w_t = ab_t;  all auxiliary terms act on the decoded (physical) X0_hat.

Sampler (DDPM posterior in X0-form with projection):
  X~_0(t) = P_tau(X0_hat(t))   if t <= t_proj  else X0_hat(t)
  Z_{t-1} = R o [ c_x0(t) X~_0 + c_z(t) Z_t + sigma_t xi_t ],
  c_x0 = sqrt(ab_{t-1}) b_t/(1-ab_t),  c_z = sqrt(a_t)(1-ab_{t-1})/(1-ab_t),
  sigma_t^2 = b_t (1-ab_{t-1})/(1-ab_t);  at t=1: Z_0 = R o X~_0(1).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from land_mask_utils import GeoContext
from sdf_utils import M_PER_DEG_LAT, m_per_deg_lon
from hist_field import HistDensityField

KNOT_MS = 0.5144


def use_bf16(amp: bool, device) -> bool:
    return bool(amp and torch.device(device).type == 'cuda'
                and torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def make_beta_schedule(T: int, name: str = "cosine", beta_1: float = 1e-4,
                       beta_T: float = 0.028, cosine_s: float = 0.008) -> torch.Tensor:
    if name == "linear":
        betas = torch.linspace(beta_1, beta_T, T).double()
    elif name == "cosine":
        steps = T + 1
        x = torch.linspace(0, T, steps, dtype=torch.float64)
        ab = torch.cos(((x / T) + cosine_s) / (1 + cosine_s) * math.pi * 0.5) ** 2
        ab = ab / ab[0]
        betas = 1.0 - (ab[1:] / ab[:-1])
    else:
        raise ValueError(f"unknown schedule {name}")
    return torch.clip(betas, 1e-6, 0.999)


def extract(v: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    out = torch.gather(v, 0, t).float()
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


def compute_t_proj(betas: torch.Tensor, abar_threshold: float) -> int:
    """t_proj = max{t in 1..T : alpha_bar_t >= threshold} (paper: schedule-derived)."""
    ab = torch.cumprod(1.0 - betas.double(), dim=0)
    ok = torch.nonzero(ab >= abar_threshold, as_tuple=False).flatten()
    return int(ok[-1].item()) + 1 if ok.numel() > 0 else 0


class _ScalerBuffers(nn.Module):
    """MinMaxScaler statistics as buffers: x_norm = x*scale_ + min_.

    span_ is the normalized-space width of each channel ([0,1] per channel
    for plain MinMax; [0, f_c] after isotropic rescaling). observed_clip
    needs it so clipping uses the channel's real range, not a hardcoded [0,1].
    """

    def __init__(self, scaler):
        super().__init__()
        self.register_buffer("min_", torch.as_tensor(np.asarray(scaler.min_), dtype=torch.float32))
        self.register_buffer("scale_", torch.as_tensor(np.asarray(scaler.scale_), dtype=torch.float32))
        span = np.asarray(getattr(scaler, "channel_span_", np.ones(5)), dtype=np.float64)
        if span.shape != (5,) or not (span > 0).all():
            raise ValueError("scaler.channel_span_ must hold 5 positive values")
        self.register_buffer("span_", torch.as_tensor(span, dtype=torch.float32))

    def denorm(self, x_norm: torch.Tensor) -> torch.Tensor:
        """(B,5,L) normalized -> physical; broadcasting over batch and length."""
        return (x_norm - self.min_.view(1, -1, 1)) / self.scale_.view(1, -1, 1)

    def norm(self, x_phys: torch.Tensor) -> torch.Tensor:
        return x_phys * self.scale_.view(1, -1, 1) + self.min_.view(1, -1, 1)


def decode_physical(x0_hat_norm: torch.Tensor, scaler: _ScalerBuffers) -> dict:
    """(B, 5, L) normalized -> physical channels (lon[deg], lat[deg], sin, cos, sog[kn])."""
    z = scaler.denorm(x0_hat_norm)
    return {"lon": z[:, 0], "lat": z[:, 1], "sin": z[:, 2], "cos": z[:, 3],
            "sog_kn": z[:, 4]}


def unit_heading(sin_c: torch.Tensor, cos_c: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """l2-normalised heading unit vectors u = (sin, cos) -> (east, north), (B,L,2)."""
    norm = torch.sqrt(torch.clamp(sin_c ** 2 + cos_c ** 2, min=eps))
    return torch.stack([sin_c / norm, cos_c / norm], dim=-1)


def trapezoidal_displacement(v_ms, heading, dt_s):
    """Integrate velocity using scalar-per-window or real per-interval seconds."""
    if dt_s.ndim == 1:
        dt = dt_s[:, None, None]
    elif dt_s.ndim == 2 and dt_s.shape == (v_ms.shape[0], v_ms.shape[1]-1):
        dt = dt_s[:, :, None]
    else:
        raise ValueError('dt_s must have shape (B,) or (B,L-1)')
    return .5 * dt.to(v_ms) * (v_ms[:, :-1, None] * heading[:, :-1]
                               + v_ms[:, 1:, None] * heading[:, 1:])


def gap_center_lonlat(scaler: _ScalerBuffers, y: torch.Tensor, a_idx: torch.Tensor,
                      b_idx: torch.Tensor) -> torch.Tensor:
    """(p_a + p_b)/2 in (lon, lat); y is (B,5,L) normalized, idx are (B,)."""
    phys = scaler.denorm(y)
    i = torch.stack([a_idx, b_idx], dim=1)          # (B, 2) long
    lon = phys[:, 0].gather(1, i).mean(dim=1)       # (B,)
    lat = phys[:, 1].gather(1, i).mean(dim=1)
    return torch.stack([lon, lat], dim=-1)


def map_condition(model, geo, scaler, y, m, a_idx, b_idx, side_m, grid,
                  use_map_cond=True):
    """Identical train/sample map construction, independent of hidden truth/noise.

    The coarse map covers the training-defined reachable region. Fine maps are
    fixed north-up crops at the last/first observed anchors around the gap, so
    they are cacheable throughout DDPM, DDIM and RePaint. They are not centered
    on teacher-forced hidden positions or an assumed straight-line route.
    """
    if not use_map_cond:
        return None
    center = gap_center_lonlat(scaler, y, a_idx, b_idx)
    coarse = geo.sample_local_window(center[:, 0], center[:, 1], side_m, grid)
    if getattr(model, 'map_sdf_cond', 0):
        # SDF distance-field channel: same window, continuous coast signal
        # instead of an aliased binary raster at multi-km pixels.
        if getattr(model, 'map_mode', 'single') != 'single':
            raise ValueError('map_sdf_cond is implemented for map_mode=single')
        sdf_win = geo.sample_local_sdf_window(center[:, 0], center[:, 1], side_m, grid)
        coarse = torch.cat([coarse, sdf_win], dim=1)
    if getattr(model, 'map_mode', 'single') == 'single':
        return coarse
    idx = torch.stack([a_idx, b_idx], dim=1)
    if not torch.all(m[:, 0].gather(1, idx) > .5):
        raise ValueError('Fine map centers must be observed gap anchors')
    # Gather only anchor coordinates; hidden values never enter fine crops.
    phys = scaler.denorm(y)
    anchors = phys[:, :2].gather(2, idx[:, None].expand(-1, 2, -1)).transpose(1, 2)
    fine = geo.sample_local_window(anchors[..., 0].reshape(-1),
                                  anchors[..., 1].reshape(-1),
                                  model.map_local_km * 1000, model.map_local_grid)
    lat_mid = .5 * (geo.sdf.lat_min + geo.sdf.lat_max)
    scales = anchors.new_tensor([m_per_deg_lon(lat_mid), M_PER_DEG_LAT])
    offsets = (anchors - center[:, None]) * scales / (float(side_m) / 2)
    return {'global': coarse, 'anchors': fine.reshape(y.shape[0], 2, 1,
                                                     model.map_local_grid, model.map_local_grid),
            'anchor_offsets': offsets}


def observed_clip(clean: torch.Tensor, y: torch.Tensor, m: torch.Tensor,
                  span: torch.Tensor | None = None) -> torch.Tensor:
    """Clip gap estimates, extending position bounds to observed held-out routes.

    MinMax bounds describe the training support, not physical coordinate limits.
    Observed points remain exact, including values outside that support.
    span (5,) is the per-channel normalized width ([0, f_c] under isotropic
    rescaling); None keeps the classical [0, 1] MinMax range.
    """
    observed = m.bool().expand_as(y)
    ref_hi = (torch.ones_like(y[:, :, :1]) if span is None
              else span.view(1, -1, 1).to(dtype=y.dtype, device=y.device))
    lo = torch.minimum(y.masked_fill(~observed, float('inf')).amin(-1, keepdim=True),
                       torch.zeros_like(y[:, :, :1]))
    hi = torch.maximum(y.masked_fill(~observed, -float('inf')).amax(-1, keepdim=True),
                       ref_hi)
    lo[:, 2:], hi[:, 2:] = 0.0, 1.0
    clipped = torch.maximum(torch.minimum(clean, hi), lo)
    return torch.where(observed, y, clipped)


def boundary_dr_error(phys: dict, a_idx: torch.Tensor, b_idx: torch.Tensor,
                      dt_s: torch.Tensor, m_per_deg_lon: float) -> torch.Tensor:
    """Dead-reckoning carry-over error at the two gap boundaries. (B, 2, 2).

    For the head interval [a, a+1] and the tail interval [b-1, b] the
    predicted position displacement is compared against the OBSERVED anchor
    speed/heading integrated over the interval (v * u * dt). Without this
    supervision the reverse process damps the first hidden point onto the
    anchor (measured head move-ratio ~0.20 vs tail ~0.96 on D1 r0.8).

    phys holds decoded physical channels lon/lat (B, L), sog_kn (B, L) and
    sin/cos (B, L); a_idx/b_idx are the observed anchors (B,).
    """
    if dt_s.ndim == 1:
        dt = dt_s.view(-1, 1).expand(-1, 2)
    elif dt_s.ndim == 2 and dt_s.shape == (phys["lon"].shape[0], phys["lon"].shape[1] - 1):
        dt = torch.stack([dt_s.gather(1, a_idx.view(-1, 1)).squeeze(1),
                          dt_s.gather(1, (b_idx - 1).view(-1, 1)).squeeze(1)], dim=1)
    else:
        raise ValueError('dt_s must have shape (B,) or (B,L-1)')
    idx = torch.stack([a_idx, b_idx], dim=1)                          # (B, 2)
    v_ms = phys["sog_kn"].clamp_min(0.0).gather(1, idx) * KNOT_MS     # (B, 2)
    u = unit_heading(phys["sin"].gather(1, idx), phys["cos"].gather(1, idx))
    # keep (B,2) per-boundary scalars on their own trailing axis before the
    # elementwise product with u (B,2,2); a flat (B,2)*(B,2,2) broadcast
    # silently mixes rows whenever B happens to divide into the shape
    dr = (v_ms * dt).unsqueeze(-1) * u                                # (B, 2, 2) metres
    d_lon = (phys["lon"][:, 1:] - phys["lon"][:, :-1]) * m_per_deg_lon
    d_lat = (phys["lat"][:, 1:] - phys["lat"][:, :-1]) * M_PER_DEG_LAT
    head_int = d_lon.gather(1, a_idx.view(-1, 1))
    head_lat = d_lat.gather(1, a_idx.view(-1, 1))
    tail_int = d_lon.gather(1, (b_idx - 1).view(-1, 1))
    tail_lat = d_lat.gather(1, (b_idx - 1).view(-1, 1))
    disp = torch.stack([torch.cat([head_int, tail_int], dim=1),
                        torch.cat([head_lat, tail_lat], dim=1)], dim=-1)
    return disp - dr


def curvature_position_weights(sin_ch: torch.Tensor, cos_ch: torch.Tensor,
                               weight: float) -> torch.Tensor:
    """Per-position miss-loss weights from ground-truth turning. (B, L).

    Each interval's heading change |u_{i+1} - u_i| in [0, 2] maps to a turn
    score in [0, 1]; the bonus (weight * score) is split half/half between
    the interval's endpoints. Straight segments keep weight 1 (paper
    objective); with weight=1 a full 180-deg turn doubles the local weight.
    """
    u = unit_heading(sin_ch, cos_ch)                                  # (B, L, 2)
    turn = ((u[:, 1:, :] - u[:, :-1, :]).norm(dim=-1) / 2.0).clamp(0.0, 1.0)
    w = sin_ch.new_ones(sin_ch.shape[0], sin_ch.shape[1])
    w[:, :-1] = w[:, :-1] + 0.5 * weight * turn
    w[:, 1:] = w[:, 1:] + 0.5 * weight * turn
    return w


def sdf_channel(lon: torch.Tensor, lat: torch.Tensor, geo,
                clip_m: float = 2000.0) -> torch.Tensor:
    """Per-position normalized SDF d~ as a (B, 1, L) conditioning channel.

    clamp(d~, -clip_m, clip_m) mapped onto [0, 1]: deep water ~1, coast 0.5,
    inland ~0. Observed rows use the true position's d~; missing rows use
    d~ of the current clean estimate (navigability self-conditioning).
    """
    d = geo.sdf.query_torch(lon, lat)
    return ((d.clamp(-clip_m, clip_m) + clip_m) / (2.0 * clip_m)).unsqueeze(1)


def soft_project_positions(lon: torch.Tensor, lat: torch.Tensor, sdf,
                           tau_m: float, iters: int = 5):
    """Gradient-flow relaxation of the P_tau projection (teacher operator).

    p <- p + relu(tau_m - d~(p)) * grad d~(p) / |grad d~(p)|, iterated. The
    SDF gradient has (near-)unit norm, so one step of size relu(tau - d~)
    lands on the tau-isoline wherever d~ is locally linear; iteration
    handles curvature. The gradient is estimated by cell-scale central
    differences of the bilinear field (exact autograd through grid_sample
    on the full-resolution raster segfaults in torch 2.11 CPU builds);
    a stop-gradient teacher needs the ascent direction, not exact
    derivatives. Inputs are detached inside; the outputs carry no graph.
    """
    p_lon = lon.detach().clone()
    p_lat = lat.detach().clone()
    ddx = (sdf.lon_max - sdf.lon_min) / (sdf.W - 1)          # one cell [deg]
    ddy = (sdf.lat_max - sdf.lat_min) / (sdf.H - 1)
    lat_mid = 0.5 * (sdf.lat_min + sdf.lat_max)
    mlon = m_per_deg_lon(lat_mid)
    with torch.no_grad():
        for _ in range(int(iters)):
            d = sdf.query_torch(p_lon, p_lat)
            deficit = F.relu(float(tau_m) - d)                # metres
            if not bool(deficit.any()):
                break
            # central differences -> metric-space gradient [m per m]
            gx = (sdf.query_torch(p_lon + ddx, p_lat)
                  - sdf.query_torch(p_lon - ddx, p_lat)) / (2.0 * ddx * mlon)
            gy = (sdf.query_torch(p_lon, p_lat + ddy)
                  - sdf.query_torch(p_lon, p_lat - ddy)) / (2.0 * ddy * M_PER_DEG_LAT)
            gn = torch.sqrt(gx * gx + gy * gy).clamp_min(1e-9)
            p_lon = p_lon + deficit * gx / gn / mlon          # m -> deg
            p_lat = p_lat + deficit * gy / gn / M_PER_DEG_LAT
    return p_lon, p_lat


# =====================================================================
# Trainer
# =====================================================================
class GADDiffTrainer(nn.Module):
    calibrating = False   # when True every auxiliary loss is computed raw

    def __init__(self, model: nn.Module, geo: GeoContext, scaler, T: int = 100,
                 schedule_name: str = "cosine", beta_1: float = 1e-4, beta_T: float = 0.028,
                 cosine_s: float = 0.008, tau_m: float = 200.0,
                 loc_window_m: float = 5e5, map_grid: int = 192,
                 lambda_geo: float = 0.0, lambda_kin: float = 0.0, lambda_cog: float = 0.0,
                 lambda_distill: float = 0.0, lambda_geoseg: float = 0.0,
                 distill_iters: int = 5, barrier_s: float = 100.0,
                 use_selfcond: bool = False,
                 lambda_edge: float = 0.0, curve_weight: float = 0.0,
                 hist: HistDensityField | None = None, lambda_hist: float = 0.0,
                 hist_theta: float = 0.05, hist_gate_truth: bool = True,
                 hist_weight: float = 0.0,
                 kin_floor_m: float = 0.0, cog_floor_deg: float = 0.0,
                 kin_floor_along_m: float = 0.0, kin_floor_cross_m: float = 0.0,
                 use_kin_along: bool = True, use_kin_cross: bool = True,
                 use_map_cond: bool = True, amp: bool = False, position_weight: float = 1.0,
                 reconstruction_weight: float = 0.0):
        super().__init__()
        self.model = model
        self.geo = geo
        self.T = T
        self.amp = bool(amp)
        self.tau_m = float(tau_m)
        self.loc_window_m = float(loc_window_m)
        self.map_grid = int(map_grid)
        self.lambda_geo = float(lambda_geo)
        self.lambda_kin = float(lambda_kin)
        self.lambda_cog = float(lambda_cog)
        # Projection-teacher distillation (L_distill) and the segment
        # barrier (L_geoseg): see forward(). Both join the GradNorm-calibrated
        # auxiliary family (training_loop sets the lambdas).
        self.lambda_distill = float(lambda_distill)
        self.lambda_geoseg = float(lambda_geoseg)
        self.distill_iters = int(distill_iters)
        if not math.isfinite(barrier_s) or barrier_s <= 0:
            raise ValueError('barrier_s must be finite and positive')
        self.barrier_s = float(barrier_s)
        # Historical-density prior L_hist (train-only): hinge on the decoded
        # X0_hat positions, same w_t = ab_t weighting as the other aux terms.
        self.hist = hist
        self.lambda_hist = float(lambda_hist)
        self.hist_theta = float(hist_theta)
        self.hist_gate_truth = bool(hist_gate_truth)
        # Weight mode of L_hist: >0 replaces the hinge penalty with
        # density-weighted missing-loss supervision (see forward()).
        if not math.isfinite(hist_weight) or hist_weight < 0:
            raise ValueError('hist_weight must be finite and nonnegative')
        self.hist_weight = float(hist_weight)
        if not math.isfinite(lambda_edge) or lambda_edge < 0:
            raise ValueError('lambda_edge must be finite and nonnegative')
        self.lambda_edge = float(lambda_edge)
        if not math.isfinite(curve_weight) or curve_weight < 0:
            raise ValueError('curve_weight must be finite and nonnegative')
        self.curve_weight = float(curve_weight)
        # Dead-zone floors: inconsistencies inside the AIS measurement-noise
        # band (kin: metres per interval; cog: heading change in degrees) are
        # noise, not model error. Floor 0 reproduces the legacy squared
        # penalty exactly; the cog floor is stored in squared-unit-vector
        # units (||u1-u2||^2 = 2 - 2 cos(theta)) to keep the penalty scale.
        if not math.isfinite(kin_floor_m) or kin_floor_m < 0:
            raise ValueError('kin_floor_m must be finite and nonnegative')
        if not math.isfinite(cog_floor_deg) or cog_floor_deg < 0:
            raise ValueError('cog_floor_deg must be finite and nonnegative')
        self.kin_floor_m = float(kin_floor_m)
        self.cog_floor_du = 2.0 - 2.0 * math.cos(math.radians(float(cog_floor_deg)))
        # Split dead zones: the kinematic inconsistency decomposes into an
        # along-track component (speed error: distance run along the course)
        # and a cross-track component (heading error: lateral drift), each
        # with its own data-anchored floor (observed-residual medians ~38 m /
        # ~55 m on D1). Both split floors 0 keeps the fused legacy penalty;
        # by Pythagoras the unfloored split equals the fused form exactly.
        for _nm, _val in (('kin_floor_along_m', kin_floor_along_m),
                          ('kin_floor_cross_m', kin_floor_cross_m)):
            if not math.isfinite(_val) or _val < 0:
                raise ValueError(f'{_nm} must be finite and nonnegative')
        self.kin_floor_along_m = float(kin_floor_along_m)
        self.kin_floor_cross_m = float(kin_floor_cross_m)
        self.use_kin_along = bool(use_kin_along)
        self.use_kin_cross = bool(use_kin_cross)
        self.use_map_cond = use_map_cond
        self.use_selfcond = bool(use_selfcond)
        if not math.isfinite(reconstruction_weight) or reconstruction_weight < 0:
            raise ValueError('reconstruction_weight must be finite and nonnegative')
        self.reconstruction_weight = float(reconstruction_weight)
        if not math.isfinite(position_weight) or position_weight <= 0:
            raise ValueError('position_weight must be finite and positive')
        self.register_buffer('channel_weights', torch.tensor(
            [position_weight, position_weight, 1., 1., 1.]).view(1, 5, 1))
        self.scaler = _ScalerBuffers(scaler)

        betas = make_beta_schedule(T, schedule_name, beta_1, beta_T, cosine_s)
        self.register_buffer("betas", betas)
        ab = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("alphas_bar", ab)
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(ab))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - ab))
        self.lat_mid = 0.5 * (geo.sdf.lat_min + geo.sdf.lat_max)
        self.m_per_deg_lon = m_per_deg_lon(self.lat_mid)
        # Convert normalized coordinate errors to metres / a common train-only
        # length scale. This avoids unequal physical weights from per-axis MinMax.
        spans_m = torch.tensor([self.m_per_deg_lon, M_PER_DEG_LAT]) / self.scaler.scale_[:2]
        self.register_buffer('position_scales',
                             (spans_m / spans_m.square().mean().sqrt()).view(1, 2, 1))

    # ---------------------------------------------------------------- train
    def _denoise(self, u_t, t, a_loc, z_t, sa, sm, y, m, device):
        """One denoiser call; navigability self-conditioning adds a first
        pass whose clean estimate fills the per-position SDF channel."""
        def call(u):
            if use_bf16(self.amp, device):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return self.model(u, t, a_loc).float()
            return self.model(u, t, a_loc)
        if not self.use_selfcond:
            return call(u_t)
        with torch.no_grad():
            eps0 = call(torch.cat([u_t, torch.zeros_like(u_t[:, :1])], dim=1))
            x00 = observed_clip((z_t - sm * eps0) / sa.clamp_min(1e-8), y, m,
                                span=self.scaler.span_)
            p0 = decode_physical(x00, self.scaler)
            py = decode_physical(y, self.scaler)
            dch = (m * sdf_channel(py["lon"], py["lat"], self.geo)
                   + (1.0 - m) * sdf_channel(p0["lon"], p0["lat"], self.geo))
        return call(torch.cat([u_t, dch], dim=1))

    def forward(self, x0_norm, y_norm, m_time, a_idx, b_idx, dt_s,
                compute_aux=True):
        """All tensors already on the model device.

        x0_norm, y_norm: (B, L, 5) normalized full / observed trajectories;
        m_time: (B, L) float, 1 = observed;  a_idx/b_idx: (B,) 0-indexed gap
        endpoints; dt_s: (B,) uniform or (B,L-1) actual interval seconds.
        Returns a dict of scalar losses; 'loss' applies the current lambdas,
        the individual entries stay raw (lambda-free, w_t included).
        """
        x0 = x0_norm.transpose(1, 2)                  # (B,5,L)
        y = y_norm.transpose(1, 2)
        m = m_time.unsqueeze(1)                       # (B,1,L)
        r = 1.0 - m
        b = x0.shape[0]
        t = torch.randint(self.T, size=(b,), device=x0.device)

        noise = torch.randn_like(x0)
        sa = extract(self.sqrt_alphas_bar, t, x0.shape)
        sm = extract(self.sqrt_one_minus_alphas_bar, t, x0.shape)
        z_t = r * (sa * x0 + sm * noise)

        a_loc = map_condition(self.model, self.geo, self.scaler, y, m, a_idx, b_idx,
                              self.loc_window_m, self.map_grid, self.use_map_cond)
        u_t = torch.cat([y, m.expand_as(y), z_t], dim=1)             # U_t = Concat(Y, M, Z_t)
        eps_hat = self._denoise(u_t, t, a_loc, z_t, sa, sm, y, m, x0.device)

        # ---- L_miss: optional coordinate weighting; w=1 is paper 1/(5K).
        # Optional per-position weights: curvature (fix for corner-cutting:
        # turning segments of the GROUND TRUTH get up to (1 + curve_weight)
        # times the base weight) and/or the weight mode of L_hist
        # (1 + hist_weight * rho_truth: the historical prior emphasizes
        # supervision on corridor positions instead of pulling predictions
        # toward lane centres — it never acts against the target). Both
        # renormalize the denominator so the overall loss scale is unchanged.
        k_cnt = r.sum(dim=(1, 2)).clamp_min(1.0)                     # (B,) K
        w_pos = None
        if self.curve_weight > 0:
            w_pos = curvature_position_weights(x0[:, 2, :], x0[:, 3, :], self.curve_weight)
        if self.hist is not None and self.hist_weight > 0:
            with torch.no_grad():
                phys_true = decode_physical(x0, self.scaler)
                rho_true = self.hist.query_torch(phys_true["lon"], phys_true["lat"])
            w_hist = 1.0 + self.hist_weight * rho_true.clamp(0.0, 1.0)
            w_pos = w_hist if w_pos is None else w_pos * w_hist
        if w_pos is not None:
            sq = ((eps_hat - noise) ** 2 * r * self.channel_weights
                  * w_pos.unsqueeze(1)).sum(dim=(1, 2))
            wden = (r.squeeze(1) * w_pos).sum(dim=1).clamp_min(1.0)
            loss_miss = (sq / (self.channel_weights.sum() * wden)).mean()
        else:
            sq = ((eps_hat - noise) ** 2 * r * self.channel_weights).sum(dim=(1, 2))
            loss_miss = (sq / (self.channel_weights.sum() * k_cnt)).mean()

        # Raw reconstruction retains useful gradients even outside clip bounds.
        ab_t = extract(self.alphas_bar, t, x0.shape)                 # (B,1,1); w_t = ab_t
        clean = (z_t - sm * eps_hat) / sa.clamp_min(1e-8)
        x0_hat = observed_clip(clean, y, m, span=self.scaler.span_)

        out = {"miss": loss_miss, "geo": x0.new_zeros(()),
               "kin": x0.new_zeros(()), "cog": x0.new_zeros(()),
               "edge": x0.new_zeros(()), "hist": x0.new_zeros(()),
               "distill": x0.new_zeros(()), "geoseg": x0.new_zeros(()),
               "reconstruction": x0.new_zeros(())}
        if self.reconstruction_weight > 0:
            error = (clean[:, :2] - x0[:, :2]) * self.position_scales
            per = ((error.abs() + error.square()) * r).sum((1, 2)) / (2 * k_cnt)
            # alpha_bar bounds high-noise gradients: for the squared term the
            # effective epsilon-error weight is proportional to 1-alpha_bar.
            out['reconstruction'] = (ab_t.flatten() * per).mean()
        out['main'] = out['miss'] + self.reconstruction_weight * out['reconstruction']

        need_geo = compute_aux and (self.lambda_geo > 0 or self.calibrating)
        need_kin = compute_aux and (self.lambda_kin > 0 or self.calibrating)
        need_cog = compute_aux and (self.lambda_cog > 0 or self.calibrating)
        need_distill = compute_aux and (self.lambda_distill > 0 or self.calibrating)
        need_geoseg = compute_aux and (self.lambda_geoseg > 0 or self.calibrating)
        need_hist = (compute_aux and self.hist is not None and self.hist_weight <= 0
                     and (self.lambda_hist > 0 or self.calibrating))
        # raw edge magnitudes are huge early (garbage clean estimates at high
        # noise), so lambda_edge is GradNorm-calibrated like geo/kin/cog; the
        # calibrating flag must therefore compute it even from lambda 0
        need_edge = compute_aux and (self.lambda_edge > 0 or self.calibrating)
        if (need_geo or need_kin or need_cog or need_edge or need_hist
                or need_distill or need_geoseg):
            phys = decode_physical(x0_hat, self.scaler)
            w_t = ab_t.squeeze(1).squeeze(1)                         # (B,)
            gap_mask = (r[:, 0, :] > 0.5)                            # (B, L)
            if need_kin or need_cog or need_geoseg:
                # S = intervals [a, b-1] (0-indexed): every interval touching the gap
                ar = torch.arange(x0.shape[-1] - 1, device=x0.device).view(1, -1)
                s_mask = ((ar >= a_idx.view(-1, 1)) & (ar < b_idx.view(-1, 1))).float()
                s_cnt = s_mask.sum(dim=1).clamp_min(1.0)             # |S| = K+1

            if need_geo:
                viol = F.relu(self.tau_m - self.geo.sdf.query_torch(phys["lon"], phys["lat"]))
                viol = (viol / self.geo.d0_m) ** 2
                per = (viol * gap_mask).sum(dim=1) / k_cnt
                out["geo"] = (w_t * per).mean()

            if need_distill:
                # Projection-teacher distillation: align the clean estimate
                # with its own soft-projected version (stop-grad teacher = the
                # gradient-flow relaxation of the deployment operator P_tau).
                # Same w_t weighting and d0 normalization as the geo hinge.
                t_lon, t_lat = soft_project_positions(
                    phys["lon"], phys["lat"], self.geo.sdf, self.tau_m,
                    self.distill_iters)
                d_m2 = (((phys["lon"] - t_lon) * self.m_per_deg_lon) ** 2
                        + ((phys["lat"] - t_lat) * M_PER_DEG_LAT) ** 2)
                per = (d_m2 * gap_mask).sum(dim=1) / k_cnt
                out["distill"] = (w_t * per / self.geo.d0_m ** 2).mean()

            if need_geoseg:
                # Segment barrier: exp(-d~/s) at the midpoint of every
                # interval touching the gap. Catches chords crossing land
                # with both endpoints in water (blind spot of the point
                # hinge). Exponent capped for stability while x0_hat is
                # still garbage at high noise; kappa sets the weight.
                mid_lon = .5 * (phys["lon"][:, 1:] + phys["lon"][:, :-1])
                mid_lat = .5 * (phys["lat"][:, 1:] + phys["lat"][:, :-1])
                d_mid = self.geo.sdf.query_torch(mid_lon, mid_lat)
                barrier = torch.exp(torch.clamp(-d_mid / self.barrier_s, max=8.0))
                per = (barrier * s_mask).sum(dim=1) / s_cnt
                out["geoseg"] = (w_t * per).mean()

            if need_hist:
                # L_hist = mean over missing points of [theta_rho - rho]+:
                # linear hinge on the normalized density (q99-at-historical
                # points == 1.0), so rho >= theta_rho (inside the historical
                # corridor) carries no gradient. With hist_gate_truth the
                # hinge is restricted to positions whose GROUND-TRUTH point
                # lies in the corridor: measured on D1/p2, 41-48% of true
                # points sit in cold water (routes the archive/train traffic
                # barely visits), and the ungated hinge would spend half its
                # pressure fighting them; the gate removes that conflict by
                # construction (training losses may see ground truth).
                rho = self.hist.query_torch(phys["lon"], phys["lat"])
                viol = F.relu(self.hist_theta - rho)
                if self.hist_gate_truth:
                    with torch.no_grad():
                        phys_true = decode_physical(x0, self.scaler)
                        rho_true = self.hist.query_torch(
                            phys_true["lon"], phys_true["lat"])
                        gate = (rho_true >= self.hist_theta).float()
                    denom = (gate * gap_mask).sum(dim=1).clamp_min(1.0)
                    per = (viol * gate * gap_mask).sum(dim=1) / denom
                else:
                    per = (viol * gap_mask).sum(dim=1) / k_cnt
                out["hist"] = (w_t * per).mean()

            if need_kin or need_cog:
                u = unit_heading(phys["sin"], phys["cos"])           # (B,L,2)
                v_ms = phys["sog_kn"].clamp_min(0.0) * KNOT_MS
                d_lon_m = (phys["lon"][:, 1:] - phys["lon"][:, :-1]) * self.m_per_deg_lon
                d_lat_m = (phys["lat"][:, 1:] - phys["lat"][:, :-1]) * M_PER_DEG_LAT
                disp = torch.stack([d_lon_m, d_lat_m], dim=-1)       # (B,L-1,2)
                vel_int = trapezoidal_displacement(v_ms, u, dt_s)
                e_i = disp - vel_int                                 # (B,L-1,2)
                if need_kin:
                    if self.kin_floor_along_m > 0 or self.kin_floor_cross_m > 0:
                        # Split form: project the inconsistency onto the
                        # velocity-implied course of each interval (reference
                        # independent of the position channels it penalizes).
                        # e_along = speed-channel error, e_cross = heading-channel
                        # error; a stationary interval (|vel_int|~0) has no
                        # defined course and falls entirely into e_cross.
                        v_dir = vel_int / vel_int.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        e_along = (e_i * v_dir).sum(dim=-1).abs()
                        e_cross = (e_i - (e_i * v_dir).sum(dim=-1, keepdim=True) * v_dir).norm(dim=-1)
                        if self.kin_floor_along_m > 0:
                            e_along = F.relu(e_along - self.kin_floor_along_m)
                        if self.kin_floor_cross_m > 0:
                            e_cross = F.relu(e_cross - self.kin_floor_cross_m)
                        e2 = (self.use_kin_along * e_along ** 2
                              + self.use_kin_cross * e_cross ** 2)
                    else:
                        e_norm = e_i.norm(dim=-1)
                        if self.kin_floor_m > 0:
                            e_norm = F.relu(e_norm - self.kin_floor_m)
                        e2 = e_norm ** 2
                    per = (e2 * s_mask).sum(dim=1) / (s_cnt * self.geo.d0_m ** 2)
                    out["kin"] = (w_t * per).mean()
                if need_cog:
                    du = ((u[:, 1:] - u[:, :-1]) ** 2).sum(dim=-1)
                    if self.cog_floor_du > 0:
                        du = F.relu(du - self.cog_floor_du)
                    per = (du * s_mask).sum(dim=1) / s_cnt
                    out["cog"] = (w_t * per).mean()

            if need_edge:
                e_edge = boundary_dr_error(phys, a_idx, b_idx, dt_s, self.m_per_deg_lon)
                per = e_edge.square().sum(dim=(1, 2)) / (4 * self.geo.d0_m ** 2)
                # ab_t^2 (not ab_t): at high noise the clean estimate is
                # garbage on the metre scale of a full channel span, and
                # pushing DR-consistency there makes the denoiser learn an
                # exaggerated boundary extrapolation that the reverse chain
                # then applies (measured head move-ratio 2.3-3.2 vs target
                # ~1.0). Squaring keeps the supervision where x0_hat is
                # meaningful; calibration re-scales the total strength.
                out["edge"] = (w_t.square() * per).mean()

        out["loss"] = (out["main"] + self.lambda_geo * out["geo"]
                       + self.lambda_kin * out["kin"] + self.lambda_cog * out["cog"]
                       + self.lambda_edge * out["edge"]
                       + self.lambda_hist * out["hist"]
                       + self.lambda_distill * out["distill"]
                       + self.lambda_geoseg * out["geoseg"])
        return out


# =====================================================================
# Sampler
# =====================================================================
class GADDiffSampler(nn.Module):
    def __init__(self, model: nn.Module, geo: GeoContext, scaler, T: int = 100,
                 schedule_name: str = "cosine", beta_1: float = 1e-4, beta_T: float = 0.028,
                 cosine_s: float = 0.008, tau_m: float = 200.0,
                 abar_proj_threshold: float = 0.5, use_proj: bool = True,
                 raw_tau_m: float = 0.0, raw_abar_threshold: float = 0.5,
                 loc_window_m: float = 5e5, map_grid: int = 192,
                 use_map_cond: bool = True, amp: bool = False,
                 use_selfcond: bool = False,
                 sampler: str = 'ddpm', sampling_steps: int = 20, ddim_eta: float = 0.0,
                 repaint_loops: int = 0, repaint_jump: int = 25):
        super().__init__()
        self.model = model
        self.geo = geo
        self.T = T
        self.amp = bool(amp)
        if sampler not in ('ddpm', 'ddim'):
            raise ValueError(f'Unknown sampler: {sampler}')
        if sampling_steps < 2 or not 0 <= ddim_eta <= 1:
            raise ValueError('sampling_steps >= 2 and 0 <= ddim_eta <= 1 required')
        self.sampler = sampler
        self.sampling_steps = min(int(sampling_steps), T)
        self.ddim_eta = float(ddim_eta)
        if repaint_loops < 0:
            raise ValueError('repaint_loops must be >= 0')
        if repaint_loops > 0 and not 1 <= repaint_jump <= T:
            # jump is only consumed when harmonization is on; tiny-T test
            # configs run loops=0 with the default jump and must stay valid
            raise ValueError('1 <= repaint_jump <= T required when repaint_loops > 0')
        if repaint_loops > 0 and sampler != 'ddpm':
            raise ValueError('repaint harmonization is implemented for the ddpm sampler')
        self.repaint_loops = int(repaint_loops)
        self.repaint_jump = int(repaint_jump)
        self.tau_m = float(tau_m)
        self.use_proj = bool(use_proj)
        # In-loop raw-basis chord constraint (raw_tau_m > 0 switches it on):
        # independent of use_proj so the mechanism can be ablated alone. Its
        # own activation threshold controls how early in the reverse process
        # the constraint starts shaping the trajectory (a lower threshold
        # means more re-denoising rounds after each enforcement, letting the
        # network reroute coherently instead of being patched at the end).
        self.raw_tau_m = float(raw_tau_m)
        self.loc_window_m = float(loc_window_m)
        self.map_grid = int(map_grid)
        self.use_map_cond = use_map_cond
        self.use_selfcond = bool(use_selfcond)
        self.scaler = _ScalerBuffers(scaler)
        self.last_projection_count = 0
        self.last_raw_projection_count = 0

        betas = make_beta_schedule(T, schedule_name, beta_1, beta_T, cosine_s)
        self.register_buffer("betas", betas)
        ab = torch.cumprod(1.0 - betas, dim=0)                    # ab[t_idx] = ab_{t_idx+1}
        self.register_buffer("alphas_bar", ab)
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(ab))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - ab))
        ab_prev = torch.cat([torch.ones(1, dtype=ab.dtype), ab[:-1]])   # ab_{t-1}; ab_0 = 1
        self.register_buffer("alphas_bar_prev", ab_prev)
        alphas = 1.0 - betas
        one_m_ab = (1.0 - ab).clamp_min(1e-8)
        self.register_buffer("coef_x0", torch.sqrt(ab_prev) * betas / one_m_ab)
        self.register_buffer("coef_zt", torch.sqrt(alphas) * (1.0 - ab_prev) / one_m_ab)
        self.register_buffer("posterior_var", betas * (1.0 - ab_prev) / one_m_ab)

        self.t_proj = compute_t_proj(betas, abar_proj_threshold)  # 1-indexed
        self.raw_t_proj = (compute_t_proj(betas, raw_abar_threshold)
                           if self.raw_tau_m > 0 else 0)

    # ------------------------------------------------------------- helpers
    def project_x0(self, x0_hat: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """P_tau on the position channels of the clean estimate (gap only).

        Keeps p when h_A(p)=1 and d~(p) >= tau, else moves p to the nearest
        qualified grid centre; speed/heading channels and observed states are
        untouched (paper Sec. 2.4).
        """
        if not self.use_proj:
            return x0_hat
        miss = (r[:, 0, :] > 0.5)                                   # (B,L)
        # Copy only the position channels. Never round-trip observed positions
        # through physical units, or alias/mutate the caller's CPU tensor.
        x0_np = x0_hat[:, :2].detach().cpu().numpy().copy()
        miss_np = miss.detach().cpu().numpy()
        min_ = self.scaler.min_.detach().cpu().numpy()
        scale_ = self.scaler.scale_.detach().cpu().numpy()
        lon = (x0_np[:, 0, :] - min_[0]) / scale_[0]
        lat = (x0_np[:, 1, :] - min_[1]) / scale_[1]
        new_lo, new_la, changed = self.geo.project_positions(
            lon[miss_np], lat[miss_np], self.tau_m)
        lon[miss_np], lat[miss_np] = new_lo, new_la
        x0_np[:, 0, :][miss_np] = (lon * scale_[0] + min_[0])[miss_np]
        x0_np[:, 1, :][miss_np] = (lat * scale_[1] + min_[1])[miss_np]
        self.last_projection_count = int(changed)
        projected = x0_hat.clone()
        projected[:, :2] = torch.as_tensor(x0_np, dtype=x0_hat.dtype, device=x0_hat.device)
        return projected

    def _raw_chord_project(self, x0, raw_ops, r):
        """Water constraint on the hidden raw-message basis, inside the loop.

        The scored raw positions are linear interpolations of adjacent grid
        states (the same operator the evaluation applies), so legality at raw
        times cannot be bought at the grid level alone: chords across coastal
        concavities fall back on land after interpolation. Here the chord
        points themselves are pushed into water by SDF gradient flow and each
        correction is scattered back onto its two bracketing grid states with
        the interpolation weights. The corrected estimate re-enters the
        reverse process, so the denoiser re-smooths the correction into a
        coherent reroute instead of being edited after the fact.
        """
        klo, wlo, whi, valid = raw_ops
        miss = r[:, 0, :]                                        # (B, L) 0/1
        min_ = self.scaler.min_
        scale_ = self.scaler.scale_
        lon = (x0[:, 0, :] - min_[0]) / scale_[0]                # degrees
        lat = (x0[:, 1, :] - min_[1]) / scale_[1]
        # Corrections land only on gap grid states; observed anchors keep
        # their identity. One scatter round realizes only
        # ((1-u)^2 + u^2) * delta of each raw correction at its own raw
        # time (half of it at mid-interval), so the gather -> project ->
        # scatter cycle repeats on the updated grid until the remaining
        # deficit is a small fraction of the margin.
        wlo_m = wlo * miss.gather(1, klo)
        whi_m = whi * miss.gather(1, klo + 1)
        zero = torch.zeros_like(wlo)
        moved = 0
        for _ in range(8):
            rlo = lon.gather(1, klo) * wlo + lon.gather(1, klo + 1) * whi
            rla = lat.gather(1, klo) * wlo + lat.gather(1, klo + 1) * whi
            nlo, nla = soft_project_positions(rlo, rla, self.geo.sdf,
                                              self.raw_tau_m, iters=5)
            dlo = torch.where(valid, nlo - rlo, zero)
            dla = torch.where(valid, nla - rla, zero)
            moved = int(((dlo != 0) | (dla != 0)).sum())
            if moved == 0:
                break
            lon.scatter_add_(1, klo, wlo_m * dlo)
            lon.scatter_add_(1, klo + 1, whi_m * dlo)
            lat.scatter_add_(1, klo, wlo_m * dla)
            lat.scatter_add_(1, klo + 1, whi_m * dla)
        out = x0.clone()
        out[:, 0, :] = lon * scale_[0] + min_[0]
        out[:, 1, :] = lat * scale_[1] + min_[1]
        self.last_raw_projection_count = moved
        return out

    # --------------------------------------------------------------- sample
    def _eps_hat(self, u_t, t, a_loc, map_embedding, z, sa, sm, y, m):
        """One denoiser call; navigability self-conditioning adds a first
        pass whose clean estimate fills the per-position SDF channel."""
        def call(u):
            with torch.autocast(y.device.type, dtype=torch.bfloat16,
                                enabled=use_bf16(self.amp, y.device)):
                return (self.model(u, t, map_embedding=map_embedding)
                        if map_embedding is not None
                        else self.model(u, t, a_loc)).float()
        if not self.use_selfcond:
            return call(u_t)
        eps0 = call(torch.cat([u_t, torch.zeros_like(u_t[:, :1])], dim=1))
        x00 = observed_clip((z - sm * eps0) / sa.clamp_min(1e-8), y, m,
                            span=self.scaler.span_)
        p0 = decode_physical(x00, self.scaler)
        py = decode_physical(y, self.scaler)
        dch = (m * sdf_channel(py["lon"], py["lat"], self.geo)
               + (1.0 - m) * sdf_channel(p0["lon"], p0["lat"], self.geo))
        return call(torch.cat([u_t, dch], dim=1))

    @torch.no_grad()
    def forward(self, y_norm, m_time, a_idx, b_idx, raw_ops=None):
        """y_norm: (B,L,5); m_time: (B,L); a_idx/b_idx: (B,) 0-indexed endpoints.

        raw_ops (optional) carries the per-row hidden-raw-message interpolation
        operator for the in-loop chord constraint (see _raw_chord_project)."""
        y = y_norm.transpose(1, 2).float()
        m = m_time.unsqueeze(1)
        r = 1.0 - m
        b = y.shape[0]

        a_loc = map_condition(self.model, self.geo, self.scaler, y, m, a_idx, b_idx,
                              self.loc_window_m, self.map_grid, self.use_map_cond)

        amp_enabled = use_bf16(self.amp, y.device)
        # MapEncoder has no dropout or running statistics: exactly the same
        # embedding is shared across all reverse steps of this batch.
        map_embedding = None
        if self.use_map_cond and getattr(self.model, 'supports_cached_map', False):
            with torch.autocast(y.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                map_embedding = self.model.map_encoder(a_loc)

        z = r * torch.randn_like(y)                                 # Z_T = R o eps
        steps = (list(range(self.T - 1, -1, -1)) if self.sampler == 'ddpm' else
                 np.linspace(0, self.T - 1, self.sampling_steps).round().astype(int)[::-1].tolist())
        for step, t_idx in enumerate(steps):
            t = z.new_full((b,), t_idx, dtype=torch.long)
            sa = self.sqrt_alphas_bar[t_idx]
            sm = self.sqrt_one_minus_alphas_bar[t_idx]
            u_t = torch.cat([y, m.expand_as(y), z], dim=1)
            eps_hat = self._eps_hat(u_t, t, a_loc, map_embedding, z, sa, sm, y, m)
            x0_hat = observed_clip((z - sm * eps_hat) / sa.clamp_min(1e-8), y, m,
                                   span=self.scaler.span_)
            x_tilde = (self.project_x0(x0_hat, r)
                       if (t_idx + 1 <= self.t_proj and self.use_proj) else x0_hat)
            if raw_ops is not None and self.raw_tau_m > 0 and t_idx + 1 <= self.raw_t_proj:
                x_tilde = self._raw_chord_project(x_tilde, raw_ops, r)
            if self.sampler == 'ddim':
                prev = steps[step + 1] if step + 1 < len(steps) else -1
                ab_prev = self.alphas_bar[prev] if prev >= 0 else z.new_tensor(1.0)
                ab = self.alphas_bar[t_idx]
                sigma = self.ddim_eta * torch.sqrt(((1 - ab_prev) / (1 - ab)
                                                   * (1 - ab / ab_prev)).clamp_min(0))
                # Recompute epsilon from the clipped/projected x0 estimate.
                eps_consistent = (z - sa * x_tilde) / sm.clamp_min(1e-8)
                z = r * (ab_prev.sqrt() * x_tilde
                         + (1 - ab_prev - sigma.square()).clamp_min(0).sqrt() * eps_consistent)
                if self.ddim_eta > 0 and prev >= 0:
                    z = z + r * sigma * torch.randn_like(z)
            else:
                mean = self.coef_x0[t_idx] * x_tilde + self.coef_zt[t_idx] * z
                z = r * (mean + torch.sqrt(self.posterior_var[t_idx]) * torch.randn_like(z)
                         if t_idx > 0 else mean)

        # Optional RePaint-style harmonization (RePaint, CVPR 2022): re-noise
        # the final gap estimate to level repaint_jump and re-denoise it to
        # zero, refining the gap jointly against the observed anchors.
        for _ in range(self.repaint_loops):
            j = self.repaint_jump - 1                        # buffer index
            z = r * (self.sqrt_alphas_bar[j] * x_tilde
                     + self.sqrt_one_minus_alphas_bar[j] * torch.randn_like(z))
            for t_idx in range(j, -1, -1):
                t = z.new_full((b,), t_idx, dtype=torch.long)
                sa = self.sqrt_alphas_bar[t_idx]
                sm = self.sqrt_one_minus_alphas_bar[t_idx]
                u_t = torch.cat([y, m.expand_as(y), z], dim=1)
                eps_hat = self._eps_hat(u_t, t, a_loc, map_embedding, z, sa, sm, y, m)
                x0_hat = observed_clip((z - sm * eps_hat) / sa.clamp_min(1e-8), y, m,
                                       span=self.scaler.span_)
                x_tilde = (self.project_x0(x0_hat, r)
                           if (t_idx + 1 <= self.t_proj and self.use_proj) else x0_hat)
                if raw_ops is not None and self.raw_tau_m > 0 and t_idx + 1 <= self.raw_t_proj:
                    x_tilde = self._raw_chord_project(x_tilde, raw_ops, r)
                mean = self.coef_x0[t_idx] * x_tilde + self.coef_zt[t_idx] * z
                z = r * (mean + torch.sqrt(self.posterior_var[t_idx]) * torch.randn_like(z)
                         if t_idx > 0 else mean)

        x0 = y + z                                                 # observations kept
        # Final projection can legitimately lie outside training MinMax bounds.
        # Clamping after it moves valid points back onto land.
        return x0.transpose(1, 2)
