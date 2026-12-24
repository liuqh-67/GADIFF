"""Denoising network epsilon_theta(U_t, t, A_loc) (paper Sec. 2.2).

Structure:
  * input  U_t = Concat(Y, M, Z_t)  -- 3C channels (C = 5);
  * 1-D U-Net with a sinusoidal diffusion-step embedding;
  * local map A_loc -> 2-D conv encoder E_phi -> condition vector g, merged
    with the step embedding and injected (FiLM) into every residual block;
    global_local mode adds two fine observed-anchor crops with ordered spatial
    features and a small learned residual gate; single preserves legacy keys;
  * bottleneck multi-scale temporal gating module:
        B_n = Conv1D_{k_n}(F),  n = 1..3,  k_1 < k_2 < k_3
        G   = Sigmoid(Conv1x1(Concat(B_1, B_2, B_3)))
        F'  = F + G * Conv1x1_v(Concat(B_1, B_2, B_3))

No classifier-free guidance: the paper conditions only on (Y, M, A_loc).
Downsampling geometry: dim_mults (1,2,4) halves the length twice, so the
bottleneck length is L/4 = 15 for L = 60 (kernel triple 3/5/9 then covers
local maneuver, short-term fluctuation and near-global route trend).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from einops import reduce, rearrange
from torch import nn


# --------------------------------------------------------------- blocks
class WeightStandardizedConv1d(nn.Conv1d):
    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        weight = self.weight                                   # (out, in, k)
        mean = reduce(weight, "o ... -> o 1 1", "mean")        # per-out-channel mean
        var = weight.var(dim=(1, 2), keepdim=True, unbiased=False)  # (out,1,1)
        normalized = (weight - mean) * (var + eps).rsqrt()
        return F.conv1d(x, normalized, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv1d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    """Residual block whose FiLM parameters come from the merged
    (diffusion-step + local-map) condition embedding."""

    def __init__(self, dim, dim_out, cond_dim, groups=8):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim_out * 2))
        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, cond_emb):
        cond = self.mlp(cond_emb)
        cond = rearrange(cond, "b c -> b c 1")
        scale_shift = cond.chunk(2, dim=1)
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=x.device) * -emb)
        emb = x[:, None].float() * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


# ------------------------------------------------- multi-scale temporal gating
class MultiScaleTemporalGate(nn.Module):
    """Bottleneck gating module (paper Sec. 2.2, formula F' = F + G o Conv_v)."""

    def __init__(self, channels, kernels=(3, 5, 9)):
        super().__init__()
        kernels = tuple(kernels)
        if (len(kernels) != 3 or not kernels[0] < kernels[1] < kernels[2]
                or any(k <= 0 or k % 2 == 0 for k in kernels)):
            raise ValueError(f"kernels must be positive odd numbers with k1<k2<k3, got {kernels}")
        self.branches = nn.ModuleList(
            nn.Conv1d(channels, channels, k, padding=k // 2) for k in kernels)
        in_fuse = channels * len(kernels)
        self.fuse_v = nn.Conv1d(in_fuse, channels, 1)
        self.gate = nn.Sequential(nn.Conv1d(in_fuse, channels, 1), nn.Sigmoid())

    def forward(self, f):
        cat = torch.cat([conv(f) for conv in self.branches], dim=1)
        return f + self.gate(cat) * self.fuse_v(cat)


# ------------------------------------------------------------- map encoder
class MapEncoder(nn.Module):
    """E_phi: A_loc in {0,1}^{B x in_ch x h x w} -> condition vector g (B, out_dim).

    in_ch=2 carries the SDF distance-field channel alongside the binary
    mask (map_sdf_cond); in_ch=1 keeps the legacy binary-only input.
    """

    def __init__(self, out_dim, pool_size=1, in_ch=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d(pool_size), nn.Flatten(),
            nn.Linear(64 * pool_size * pool_size, out_dim), nn.SiLU(),
        )

    def forward(self, a_loc):
        return self.net(a_loc)


class GlobalLocalMapEncoder(nn.Module):
    """Global context + ordered start/end shoreline context, observed inputs only.

    Fine crops share a CNN but retain a 4x4 spatial layout before flattening.
    The two anchor vectors are concatenated in temporal order, not averaged.
    Anchor offsets locate the crops in the coarse map, in normalized east/north
    coordinates. A small learned residual gate avoids a strong initial fine-map
    perturbation while permitting gradients into both fine branches immediately.
    """

    def __init__(self, out_dim):
        super().__init__()
        self.global_encoder = MapEncoder(out_dim)
        self.local_encoder = MapEncoder(out_dim, pool_size=4)
        self.local_fuse = nn.Sequential(nn.Linear(2 * out_dim + 4, out_dim),
                                        nn.SiLU(), nn.Linear(out_dim, out_dim))
        self.local_gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, maps):
        coarse = self.global_encoder(maps['global'])
        fine = maps['anchors']                   # (B,2,1,H,W), start then end
        local = self.local_encoder(fine.flatten(0, 1)).reshape(fine.shape[0], -1)
        offsets = maps['anchor_offsets'].reshape(fine.shape[0], 4).to(local)
        residual = self.local_fuse(torch.cat([local, offsets], dim=-1))
        return coarse + self.local_gate.tanh() * residual


def _Upsample1D(dim, dim_out=None):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                         nn.Conv1d(dim, dim_out if dim_out is not None else dim, 3, padding=1))


# ------------------------------------------------------------------ U-Net
class UNet1D(nn.Module):
    supports_cached_map = True

    def __init__(self, dim, dim_mults=(1, 2, 4), channels=5, in_channels=None,
                 mstg_kernels=(3, 5, 9), use_mstg=True,
                 map_dim=64, use_map_cond=True, resnet_block_groups=8,
                 map_mode='single', map_local_grid=128, map_local_km=25.6,
                 map_sdf_cond=0):
        super().__init__()
        self.channels = channels
        self.use_map_cond = use_map_cond
        self.map_sdf_cond = int(map_sdf_cond)
        if self.map_sdf_cond not in (0, 1):
            raise ValueError('map_sdf_cond must be 0 or 1')
        if self.map_sdf_cond and map_mode != 'single':
            raise ValueError('map_sdf_cond is implemented for map_mode=single')
        if map_mode not in ('single', 'global_local'):
            raise ValueError('map_mode must be single or global_local')
        if int(map_local_grid) != map_local_grid or map_local_grid < 32:
            raise ValueError('map_local_grid must be an integer >= 32')
        if not math.isfinite(map_local_km) or map_local_km <= 0:
            raise ValueError('map_local_km must be finite and positive')
        self.map_mode = map_mode
        self.map_local_grid = int(map_local_grid)
        self.map_local_km = float(map_local_km)
        input_channels = in_channels if in_channels is not None else 3 * channels

        self.init_conv = nn.Conv1d(input_channels, dim, 7, padding=3)
        dims = [dim, *(dim * m for m in dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim), nn.Linear(dim, time_dim),
            nn.GELU(), nn.Linear(time_dim, time_dim))
        fuse_in = time_dim + (map_dim if use_map_cond else 0)
        self.cond_dim = time_dim
        self.cond_fuse = nn.Sequential(nn.Linear(fuse_in, time_dim), nn.GELU(),
                                       nn.Linear(time_dim, time_dim))
        if use_map_cond:
            self.map_encoder = (GlobalLocalMapEncoder(map_dim) if map_mode == 'global_local'
                                else MapEncoder(map_dim, in_ch=2 if self.map_sdf_cond else 1))

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind == len(in_out) - 1
            self.downs.append(nn.ModuleList([
                ResnetBlock(dim_in, dim_in, self.cond_dim, groups=resnet_block_groups),
                ResnetBlock(dim_in, dim_in, self.cond_dim, groups=resnet_block_groups),
                nn.Conv1d(dim_in, dim_out, 4, 2, 1) if not is_last
                else nn.Conv1d(dim_in, dim_out, 3, padding=1),
            ]))

        mid_dim = dims[-1]
        self.mid_block1 = ResnetBlock(mid_dim, mid_dim, self.cond_dim, groups=resnet_block_groups)
        self.mid_mstg = MultiScaleTemporalGate(mid_dim, mstg_kernels) if use_mstg else nn.Identity()
        self.mid_block2 = ResnetBlock(mid_dim, mid_dim, self.cond_dim, groups=resnet_block_groups)

        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == len(in_out) - 1
            self.ups.append(nn.ModuleList([
                ResnetBlock(dim_out + dim_in, dim_out, self.cond_dim, groups=resnet_block_groups),
                ResnetBlock(dim_out + dim_in, dim_out, self.cond_dim, groups=resnet_block_groups),
                _Upsample1D(dim_out, dim_in) if not is_last
                else nn.Conv1d(dim_out, dim_in, 3, padding=1),
            ]))

        self.final_res_block = ResnetBlock(dim * 2, dim, self.cond_dim, groups=resnet_block_groups)
        self.final_conv = nn.Conv1d(dim, channels, 1)

    def forward(self, x, time, a_loc=None, map_embedding=None):
        """a_loc is a raster (single) or global/anchors/offsets dict (global_local)."""
        t = self.time_mlp(time)
        if self.use_map_cond:
            if a_loc is None and map_embedding is None:
                raise ValueError("model built with use_map_cond=True needs a_loc")
            g = self.map_encoder(a_loc) if map_embedding is None else map_embedding
            cond = self.cond_fuse(torch.cat([t, g], dim=-1))
        else:
            cond = self.cond_fuse(t)

        x = self.init_conv(x)
        r = x.clone()
        hs = []
        for block1, block2, downsample in self.downs:
            x = block1(x, cond)
            hs.append(x)
            x = block2(x, cond)
            hs.append(x)
            x = downsample(x)

        x = self.mid_block1(x, cond)
        x = self.mid_mstg(x)
        x = self.mid_block2(x, cond)

        for block1, block2, upsample in self.ups:
            if x.shape[-1] != hs[-1].shape[-1]:
                x = F.interpolate(x, size=hs[-1].shape[-1], mode='nearest')
            x = torch.cat((x, hs.pop()), dim=1)
            x = block1(x, cond)
            x = torch.cat((x, hs.pop()), dim=1)
            x = block2(x, cond)
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, cond)
        return self.final_conv(x)
