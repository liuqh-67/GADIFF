"""Historical-trajectory density field (train-only prior, paper L_hist).

rho(p) in [0, 2]: Gaussian-smoothed historical AIS traffic density built by
hist_prior/build_history_data.py from the raw archive with every TEST vessel
removed at the source-trajectory level (leakage protocol). The field is
normalized so the 99th percentile of the density sampled AT historical
points equals 1.0, so rho ~ 1 means "typical corridor", rho ~ 0 means
"never historically traveled".

Queried with bilinear interpolation (grid_sample, border padding). The
build script pads the domain by a 0.2 deg margin where the density decays
to ~0, so out-of-domain clamping still yields ~0 (= maximum hinge penalty).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class HistDensityField:
    """Density raster over a rectangular lon/lat grid, differentiable query."""

    def __init__(self, npz_path: str):
        data = np.load(npz_path)
        density = np.asarray(data["density"], dtype=np.float32)
        lon_grid = np.asarray(data["lon_grid"], dtype=np.float64)
        lat_grid = np.asarray(data["lat_grid"], dtype=np.float64)
        if density.ndim != 2 or lon_grid.ndim != 1 or lat_grid.ndim != 1:
            raise ValueError("density must be 2-D with 1-D lon/lat axes")
        # Normalise axis order to strictly increasing (rows index lat).
        if lat_grid[0] > lat_grid[-1]:
            lat_grid = lat_grid[::-1]
            density = density[::-1, :]
        if lon_grid[0] > lon_grid[-1]:
            lon_grid = lon_grid[::-1]
            density = density[:, ::-1]
        if density.shape != (lat_grid.size, lon_grid.size):
            # build_history_data.py stores CELL EDGES (histogram2d bins):
            # density rows/cols are cell centres, one fewer per axis.
            if density.shape == (lat_grid.size - 1, lon_grid.size - 1):
                lon_grid = 0.5 * (lon_grid[:-1] + lon_grid[1:])
                lat_grid = 0.5 * (lat_grid[:-1] + lat_grid[1:])
            else:
                raise ValueError("grid axes do not match density shape")
        self.density = np.ascontiguousarray(density, dtype=np.float32)
        self.lon_grid, self.lat_grid = lon_grid, lat_grid
        self.H, self.W = self.density.shape
        self.lat_min, self.lat_max = float(lat_grid[0]), float(lat_grid[-1])
        self.lon_min, self.lon_max = float(lon_grid[0]), float(lon_grid[-1])
        self._torch_cache: dict = {}

    # ----------------------------------------------------------------- torch
    def _raster(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        if key not in self._torch_cache:
            self._torch_cache[key] = torch.as_tensor(
                self.density, dtype=dtype, device=device).reshape(1, 1, self.H, self.W)
        return self._torch_cache[key]

    def query_torch(self, lon: torch.Tensor, lat: torch.Tensor) -> torch.Tensor:
        """Differentiable bilinear rho in [0, 2]; same shape as the inputs."""
        lon_c = lon.clamp(self.lon_min, self.lon_max)
        lat_c = lat.clamp(self.lat_min, self.lat_max)
        xn = 2.0 * (lon_c - self.lon_min) / (self.lon_max - self.lon_min) - 1.0
        yn = 2.0 * (lat_c - self.lat_min) / (self.lat_max - self.lat_min) - 1.0
        grid = torch.stack([xn, yn], dim=-1).reshape(1, -1, 1, 2)
        raster = self._raster(lon.device, grid.dtype)
        inside = F.grid_sample(raster, grid, mode="bilinear",
                               padding_mode="border", align_corners=True)
        return inside.reshape(lon.shape)
