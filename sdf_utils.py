"""Signed distance field over the water/land mask (paper Sec. 2.3).

d(p) = +dist(p, Gamma)  if p in Omega (water)
       -dist(p, Gamma)  if p in D \\ Omega (land)

The raster is computed with a Euclidean distance transform sampled in METRES
(the mask cells are non-square in physical units: ~211m x 138m on D1,
~138m x 107m on D2), then queried with bilinear interpolation, giving the
almost-everywhere differentiable d~ of the paper.  Positions outside the map
domain D follow the paper's extension: value at the nearest in-domain point
minus the distance to D.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

# Metres per degree at the equator-style local approximation used everywhere
# in this codebase (consistent with trajdiff-improved).
M_PER_DEG_LAT = 110540.0


def m_per_deg_lon(lat_deg: float) -> float:
    return 111320.0 * float(np.cos(np.radians(lat_deg)))


class SDFField:
    """SDF in metres over a rectangular lon/lat mask grid."""

    def __init__(self, land_mask: np.ndarray, lon_grid: np.ndarray, lat_grid: np.ndarray,
                 cache_path: Optional[str] = None):
        land_mask = np.asarray(land_mask)
        if land_mask.ndim != 2:
            raise ValueError(f"land_mask must be 2-D, got {land_mask.shape}")
        self.land_mask = (land_mask != 0)          # True = land
        self.lon_grid = np.asarray(lon_grid, dtype=np.float64)  # (W,)
        self.lat_grid = np.asarray(lat_grid, dtype=np.float64)  # (H,)
        if self.lon_grid.ndim != 1 or self.lat_grid.ndim != 1:
            raise ValueError("lon_grid/lat_grid must be 1-D coordinate axes")
        # Normalise axis order to strictly increasing (the shipped masks store
        # rows north-to-south); flip mask rows/columns to match.
        if self.lat_grid[0] > self.lat_grid[-1]:
            self.lat_grid = self.lat_grid[::-1]
            self.land_mask = self.land_mask[::-1, :]
        if self.lon_grid[0] > self.lon_grid[-1]:
            self.lon_grid = self.lon_grid[::-1]
            self.land_mask = self.land_mask[:, ::-1]
        if self.lat_grid.size != self.land_mask.shape[0] or self.lon_grid.size != self.land_mask.shape[1]:
            raise ValueError("grid axes do not match mask shape")
        if np.any(np.diff(self.lon_grid) <= 0) or np.any(np.diff(self.lat_grid) <= 0):
            raise ValueError("grid axes must be strictly increasing")

        self.H, self.W = self.land_mask.shape
        self.lat_min, self.lat_max = float(self.lat_grid[0]), float(self.lat_grid[-1])
        self.lon_min, self.lon_max = float(self.lon_grid[0]), float(self.lon_grid[-1])

        # Physical cell size (metres); rows index lat, columns index lon.
        lat_mid = 0.5 * (self.lat_min + self.lat_max)
        self.cell_lon_m = (self.lon_max - self.lon_min) / (self.W - 1) * m_per_deg_lon(lat_mid)
        self.cell_lat_m = (self.lat_max - self.lat_min) / (self.H - 1) * M_PER_DEG_LAT
        # d0 of the paper: reference length = grid edge length.  With slightly
        # non-square cells the geometric mean is the natural scalar choice.
        self.d0_m = float(np.sqrt(self.cell_lon_m * self.cell_lat_m))

        if cache_path is not None and os.path.exists(cache_path):
            self._load(cache_path)
        else:
            self._build()
            if cache_path is not None:
                self._save(cache_path)

        self._torch_cache: dict = {}

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        """Distance transform sampled in metres -> signed field, water positive."""
        dist_from_land = distance_transform_edt(
            ~self.land_mask, sampling=(self.cell_lat_m, self.cell_lon_m))
        dist_from_water = distance_transform_edt(
            self.land_mask, sampling=(self.cell_lat_m, self.cell_lon_m))
        sdf = np.where(self.land_mask, -dist_from_water, dist_from_land)
        self.sdf = np.ascontiguousarray(sdf, dtype=np.float32)

    def _save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.savez_compressed(path, sdf=self.sdf, lon_grid=self.lon_grid, lat_grid=self.lat_grid,
                            d0_m=np.array([self.d0_m]))

    def _load(self, path: str) -> None:
        data = np.load(path)
        self.sdf = np.ascontiguousarray(data["sdf"], dtype=np.float32)
        if self.sdf.shape != (self.H, self.W):
            raise ValueError(f"cached SDF shape {self.sdf.shape} != mask {(self.H, self.W)}")

    @classmethod
    def from_land_mask_npz(cls, npz_path: str, cache_path: Optional[str] = None) -> "SDFField":
        data = np.load(npz_path)
        return cls(data["land_mask"], data["lon_grid"], data["lat_grid"], cache_path=cache_path)

    # ----------------------------------------------------------------- numpy
    def query_np(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Bilinear d~ in metres with the outside-domain extension (numpy)."""
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        lon_c = np.clip(lon, self.lon_min, self.lon_max)
        lat_c = np.clip(lat, self.lat_min, self.lat_max)
        fx = (lon_c - self.lon_min) / (self.lon_max - self.lon_min) * (self.W - 1)
        fy = (lat_c - self.lat_min) / (self.lat_max - self.lat_min) * (self.H - 1)
        j0 = np.clip(np.floor(fx).astype(np.int64), 0, self.W - 2)
        i0 = np.clip(np.floor(fy).astype(np.int64), 0, self.H - 2)
        tx = np.clip(fx - j0, 0.0, 1.0)
        ty = np.clip(fy - i0, 0.0, 1.0)
        s = self.sdf
        v = (s[i0, j0] * (1 - tx) * (1 - ty) + s[i0, j0 + 1] * tx * (1 - ty)
             + s[i0 + 1, j0] * (1 - tx) * ty + s[i0 + 1, j0 + 1] * tx * ty)
        outside = np.hypot((lon - lon_c) * m_per_deg_lon(np.asarray(lat_c).mean()),
                           (lat - lat_c) * M_PER_DEG_LAT)
        return v - outside

    def is_water_cell(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """h_A(p): nearest-cell water test (mask is cell-centred)."""
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        inside = ((lon >= self.lon_min) & (lon <= self.lon_max)
                  & (lat >= self.lat_min) & (lat <= self.lat_max))
        j = np.clip(np.round((lon - self.lon_min) / (self.lon_max - self.lon_min) * (self.W - 1)),
                    0, self.W - 1).astype(np.int64)
        i = np.clip(np.round((lat - self.lat_min) / (self.lat_max - self.lat_min) * (self.H - 1)),
                    0, self.H - 1).astype(np.int64)
        water = ~self.land_mask[i, j]
        return np.where(inside, water, False)

    # ----------------------------------------------------------------- torch
    def _raster(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        if key not in self._torch_cache:
            self._torch_cache[key] = torch.as_tensor(
                self.sdf, dtype=dtype, device=device).reshape(1, 1, self.H, self.W)
        return self._torch_cache[key]

    def query_torch(self, lon: torch.Tensor, lat: torch.Tensor) -> torch.Tensor:
        """Differentiable d~ in metres; bilinear grid_sample + paper's outside extension."""
        lon_c = lon.clamp(self.lon_min, self.lon_max)
        lat_c = lat.clamp(self.lat_min, self.lat_max)
        xn = 2.0 * (lon_c - self.lon_min) / (self.lon_max - self.lon_min) - 1.0
        yn = 2.0 * (lat_c - self.lat_min) / (self.lat_max - self.lat_min) - 1.0
        grid = torch.stack([xn, yn], dim=-1).reshape(1, -1, 1, 2)
        raster = self._raster(lon.device, grid.dtype)
        inside = F.grid_sample(raster, grid, mode="bilinear",
                               padding_mode="border", align_corners=True)
        inside = inside.reshape(lon.shape)
        lat_mid = 0.5 * (self.lat_min + self.lat_max)
        dx_m = (lon - lon_c) * m_per_deg_lon(lat_mid)
        dy_m = (lat - lat_c) * M_PER_DEG_LAT
        return inside - torch.sqrt(dx_m ** 2 + dy_m ** 2 + 1e-12)
