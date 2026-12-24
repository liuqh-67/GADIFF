"""Geographic context shared by training, sampling and evaluation.

Wraps one water/land mask (paper Sec. 2.1: A in {0,1}^{HxW}, 1 = land) and
provides the three roles the paper assigns to it:

* local window A_loc  -- fixed physical side length l centred on the gap
  midpoint (p_a + p_b)/2, rasterised at a fixed h x w grid (Sec. 2.2);
* candidate set Q_tau -- grid centres with A = 0 (water) and d(q) >= tau,
  powering the projection operator P_tau (Sec. 2.4);
* water predicate h_A -- land-fall-rate evaluation (Sec. 3.1).

Q_tau engineering note: the masks are 7200x7200 with 9M-44M water cells, so
the nearest-neighbour index keeps every qualified cell within ``band_m`` of
the coast plus a strided subsample of the deep interior.  For any query the
returned candidate is at most ~stride/2 cells farther than the exact argmin,
which stays at grid-cell granularity by construction (Q_tau members are grid
centres).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from sdf_utils import SDFField, M_PER_DEG_LAT, m_per_deg_lon


class GeoContext:
    """Water/land mask + SDF + local windows + projection candidates."""

    def __init__(self, land_mask_npz: str, sdf_cache: str | None = None,
                 band_m: float = 2000.0, interior_stride: int = 6):
        self.sdf = SDFField.from_land_mask_npz(land_mask_npz, cache_path=sdf_cache)
        self.band_m = float(band_m)
        self.interior_stride = int(interior_stride)
        if self.interior_stride < 1:
            raise ValueError('interior_stride must be positive')
        self._mask_tensor: dict = {}
        self._sdf_tensor: dict = {}
        self._tree = None
        self._tree_tau = None

    # -------------------------------------------------------------- basics
    @property
    def d0_m(self) -> float:
        return self.sdf.d0_m

    def is_water_cell(self, lon, lat) -> np.ndarray:
        return self.sdf.is_water_cell(lon, lat)

    def _mask_raster(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        if key not in self._mask_tensor:
            t = torch.as_tensor(self.sdf.land_mask.astype(np.float32))
            self._mask_tensor[key] = t.to(device=device, dtype=dtype).reshape(
                1, 1, self.sdf.H, self.sdf.W)
        return self._mask_tensor[key]

    def _sdf_raster(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        if key not in self._sdf_tensor:
            t = torch.as_tensor(self.sdf.sdf)
            self._sdf_tensor[key] = t.to(device=device, dtype=dtype).reshape(
                1, 1, self.sdf.H, self.sdf.W)
        return self._sdf_tensor[key]

    # ---------------------------------------------------- local window A_loc
    def _window_grid(self, center_lon: torch.Tensor, center_lat: torch.Tensor,
                     side_m: float, grid: int) -> torch.Tensor:
        """Normalized sampling grid (1, grid*grid, 1, 2) for one physical window.

        Pixel (row i, col j) maps to the physical offset
        (dx, dy) = ((j - (grid-1)/2) * s, ((grid-1)/2 - i) * s),  s = side/grid,
        i.e. a square window of physical side ``side_m`` in metres, north up.
        """
        s = float(side_m) / grid
        k = torch.arange(grid, device=center_lon.device, dtype=torch.float32)
        dlon = ((k - (grid - 1) / 2.0) * s / m_per_deg_lon(0.5 * (self.sdf.lat_min + self.sdf.lat_max)))
        dlat = (((grid - 1) / 2.0 - k) * s / M_PER_DEG_LAT)          # north up
        lon_px = (center_lon.view(-1, 1, 1) + dlon.view(1, 1, grid)).expand(-1, grid, grid)
        lat_px = (center_lat.view(-1, 1, 1) + dlat.view(1, grid, 1)).expand(-1, grid, grid)
        xn = 2.0 * (lon_px - self.sdf.lon_min) / (self.sdf.lon_max - self.sdf.lon_min) - 1.0
        yn = 2.0 * (lat_px - self.sdf.lat_min) / (self.sdf.lat_max - self.sdf.lat_min) - 1.0
        return torch.stack([xn, yn], dim=-1).reshape(1, -1, 1, 2)

    def sample_local_window(self, center_lon: torch.Tensor, center_lat: torch.Tensor,
                            side_m: float, grid: int) -> torch.Tensor:
        """A_loc in {0,1}^{B x 1 x grid x grid}, water = 0, land = 1.

        Bilinearly sampled off the mask raster (consistent resolution
        across samples).
        """
        g = self._window_grid(center_lon, center_lat, side_m, grid)
        raster = self._mask_raster(center_lon.device, g.dtype)
        out = F.grid_sample(raster, g, mode="bilinear",
                            padding_mode="border", align_corners=True)
        return out.reshape(center_lon.shape[0], 1, grid, grid)

    def sample_local_sdf_window(self, center_lon: torch.Tensor, center_lat: torch.Tensor,
                                side_m: float, grid: int,
                                clip_m: float = 5000.0) -> torch.Tensor:
        """SDF values of the SAME physical window, normalised to [0, 1].

        clamp(d~, -clip_m, clip_m) mapped linearly onto [0, 1] (water near
        1, land near 0). Geometry identical to sample_local_window, so the
        binary and SDF channels of one condition align pixel-for-pixel.
        """
        g = self._window_grid(center_lon, center_lat, side_m, grid)
        raster = self._sdf_raster(center_lon.device, g.dtype)
        out = F.grid_sample(raster, g, mode="bilinear",
                            padding_mode="border", align_corners=True)
        out = (out.clamp(-clip_m, clip_m) + clip_m) / (2.0 * clip_m)
        return out.reshape(center_lon.shape[0], 1, grid, grid)

    # ------------------------------------------------- projection P_tau (Sec. 2.4)
    def _build_q_tau(self, tau_m: float = 0.0) -> None:
        """Build lazily for the requested margin, so each query needs k=1.

        Keep the previous candidate subsampling; filtering before indexing
        is equivalent to searching for the first qualified neighbour.
        Only one tree is retained when tau changes to bound memory use.
        """
        water = ~self.sdf.land_mask
        deep = water & (self.sdf.sdf > self.band_m)
        ii_deep, jj_deep = np.where(deep)
        ii_deep = ii_deep[::self.interior_stride]
        jj_deep = jj_deep[::self.interior_stride]
        band = water & (self.sdf.sdf <= self.band_m)
        ii_band, jj_band = np.where(band)
        ii = np.concatenate([ii_band, ii_deep])
        jj = np.concatenate([jj_band, jj_deep])
        qualified = self.sdf.sdf[ii, jj] >= tau_m
        ii, jj = ii[qualified], jj[qualified]
        self._q_lon = self.sdf.lon_grid[jj].astype(np.float64)
        self._q_lat = self.sdf.lat_grid[ii].astype(np.float64)
        self._q_d = self.sdf.sdf[ii, jj].astype(np.float32)
        if self._q_lon.size == 0:
            raise ValueError(f"Q_tau empty at tau={tau_m}: no qualified water cells")
        self._tree_lon_scale = m_per_deg_lon(0.5 * (self.sdf.lat_min + self.sdf.lat_max))
        self._tree = cKDTree(np.column_stack([
            (self._q_lon - self.sdf.lon_min) * self._tree_lon_scale,
            (self._q_lat - self.sdf.lat_min) * M_PER_DEG_LAT]))
        self._tree_tau = float(tau_m)

    def project_positions(self, lon: np.ndarray, lat: np.ndarray, tau_m: float,
                          batch_chunk: int = 200_000):
        """P_tau operator (paper Sec. 2.4).

        Keeps p when h_A(p) = 1 and d~(p) >= tau; otherwise replaces p by the
        nearest qualified grid centre argmin_{q in Q_tau} ||p - q||_2.
        Returns (new_lon, new_lat, n_changed).
        """
        lon = np.asarray(lon, dtype=np.float64).ravel().copy()
        lat = np.asarray(lat, dtype=np.float64).ravel().copy()
        if lon.size == 0:
            return lon, lat, 0
        n_changed = 0
        for s in range(0, lon.size, batch_chunk):
            e = min(s + batch_chunk, lon.size)
            lo, la = lon[s:e], lat[s:e]
            water = self.sdf.is_water_cell(lo, la)
            d_tilde = self.sdf.query_np(lo, la)
            need = ~(water & (d_tilde >= tau_m))
            if need.any():
                if self._tree is None or self._tree_tau != float(tau_m):
                    self._build_q_tau(tau_m)
                lo_v, la_v = lo[need], la[need]
                _, chosen = self._tree.query(np.column_stack([
                    (lo_v - self.sdf.lon_min) * self._tree_lon_scale,
                    (la_v - self.sdf.lat_min) * M_PER_DEG_LAT]), k=1)
                lon[s:e][need] = self._q_lon[chosen]
                lat[s:e][need] = self._q_lat[chosen]
                n_changed += int(need.sum())
        return lon, lat, n_changed
