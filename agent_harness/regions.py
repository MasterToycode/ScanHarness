"""Spatial region grids for the M3-1 belief map.

A :class:`RegionGrid` is frozen exactly once, from the bounding box of the
surface points the agent has actually observed (never from ground truth and
never from the map's configured bounds), and is read-only afterwards.  Region
ids are deterministic for a frozen grid, so a snapshot can rebuild the same
ids from the stored bounding box.

Profiles
--------
``fuselage`` (default)
    Longitudinal X bands x azimuth sectors around the X axis: 6 x 8 = 48
    regions.  A fuselage is a long body with a roughly circular cross-section,
    so "which slice along the body" (X) and "which side" (azimuth in the Y-Z
    plane) are the two axes a scanner planner cares about.  Six X bands split a
    ~1 m fuselage into ~17 cm slices (2-8 voxels at the 0.02-0.04 m map
    resolution), and eight 45 degree sectors separate top / bottom / left /
    right plus the four diagonals - the coarsest split that still tells a
    "view from above" from a "view from the side".  Sector boundaries sit at
    22.5 + k*45 degrees, so every sector is centred on an axis-aligned
    direction (+Y, +Z, -Y, -Z).
``generic``
    Uniform 3D grid with a nominal 0.15 m cell, at most 8 bins per axis.  Used
    when the object shape is unknown; the cap keeps the region count sane
    (<= 512) for a VLM-friendly region list.

Both profiles clip points that fall outside the frozen bounding box to the
nearest region instead of raising: the grid is frozen from the surface observed
so far, and later observations may legitimately land slightly outside it.

This module imports only the standard library and NumPy.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

#: Number of longitudinal bands of the ``fuselage`` profile.
X_BANDS = 6
#: Number of azimuth sectors of the ``fuselage`` profile.
AZIMUTH_SECTORS = 8
#: Nominal cell edge of the ``generic`` profile, in metres.
GENERIC_CELL_M = 0.15
#: Upper bound for bins per axis of the ``generic`` profile.
GENERIC_MAX_BINS = 8

_SECTOR_LABELS = (
    "yp",      # +Y
    "yp_zp",   # +Y +Z
    "zp",      # +Z
    "yn_zp",   # -Y +Z
    "yn",      # -Y
    "yn_zn",   # -Y -Z
    "zn",      # -Z
    "yp_zn",   # +Y -Z
)

_EPS = 1e-12


def _as_bounds(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Validate a bounding box given as two length-3 vectors of metres."""
    lo_arr = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi_arr = np.asarray(hi, dtype=np.float64).reshape(-1)
    if lo_arr.shape != (3,) or hi_arr.shape != (3,):
        raise ValueError("bounds must be two length-3 vectors (lo, hi)")
    if not np.all(np.isfinite(lo_arr)) or not np.all(np.isfinite(hi_arr)):
        raise ValueError("bounds must be finite")
    if np.any(hi_arr <= lo_arr):
        raise ValueError("bounds hi must be greater than lo on every axis")
    return lo_arr, hi_arr


class RegionGrid(ABC):
    """Abstract spatial partition: freeze once, then read-only.

    Subclasses implement :meth:`_build` (called once by :meth:`freeze`) and
    :meth:`_assign_indices` (called for every query).
    """

    profile: str = ""

    def __init__(self) -> None:
        self._frozen = False
        self._lo = np.zeros(3, dtype=np.float64)
        self._hi = np.zeros(3, dtype=np.float64)
        self._region_ids: tuple[str, ...] = ()
        self._region_bounds: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = ()

    # ----------------------------------------------------------------- state
    @property
    def frozen(self) -> bool:
        """Whether the grid has been frozen (and is therefore read-only)."""
        return self._frozen

    @property
    def lo(self) -> np.ndarray:
        """Lower corner of the frozen bounding box (metres)."""
        return self._lo.copy()

    @property
    def hi(self) -> np.ndarray:
        """Upper corner of the frozen bounding box (metres)."""
        return self._hi.copy()

    # ---------------------------------------------------------------- freeze
    def freeze(self, lo, hi) -> None:
        """Fix the grid geometry from an observed-surface bounding box.

        Freezing the same box twice is a no-op so a snapshot can be restored
        into an already-frozen region grid; freezing a different box raises
        ``ValueError`` because region ids would change under existing memory.
        """
        lo_arr, hi_arr = _as_bounds(lo, hi)
        if self._frozen:
            if np.array_equal(self._lo, lo_arr) and np.array_equal(self._hi, hi_arr):
                return
            raise ValueError("region grid is already frozen with different bounds")
        self._lo = lo_arr
        self._hi = hi_arr
        self._region_ids, self._region_bounds = self._build()
        if not self._region_ids:
            raise ValueError("region grid built no regions")
        self._frozen = True

    def region_ids(self) -> tuple[str, ...]:
        """Stable region ids in index order; empty while the grid is unfrozen."""
        return self._region_ids

    def bounds(self, index: int) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Axis-aligned ``(lo, hi)`` extent of one region, in metres.

        For the azimuth sectors these bounds are the extent of the sector
        intersected with the frozen bounding box; adjacent sectors overlap in
        their bounding boxes even though their angular ranges do not.
        """
        self._require_frozen("bounds")
        i = int(index)
        if i < 0 or i >= len(self._region_bounds):
            raise IndexError(f"region index {index!r} out of range [0, {len(self._region_bounds)})")
        return self._region_bounds[i]

    def assign(self, points_xyz: np.ndarray) -> np.ndarray:
        """Region index for every point, shape ``points_xyz.shape[:-1]``."""
        self._require_frozen("assign")
        pts = np.asarray(points_xyz, dtype=np.float64)
        if pts.shape[-1:] != (3,):
            raise ValueError("points must have a trailing dimension of 3")
        flat = pts.reshape(-1, 3)
        if not np.all(np.isfinite(flat)):
            raise ValueError("points must be finite")
        if flat.size == 0:
            return np.empty(pts.shape[:-1], dtype=np.int64)
        index = self._assign_indices(flat)
        np.clip(index, 0, len(self._region_ids) - 1, out=index)
        return index.reshape(pts.shape[:-1])

    def __len__(self) -> int:
        return len(self._region_ids)

    # ---------------------------------------------------------------- export
    def to_dict(self) -> dict:
        """JSON-safe description used by the belief snapshot."""
        return {
            "profile": self.profile,
            "frozen": bool(self._frozen),
            "lo": [float(x) for x in self._lo] if self._frozen else None,
            "hi": [float(x) for x in self._hi] if self._frozen else None,
            "region_ids": list(self._region_ids),
        }

    # -------------------------------------------------------------- internal
    def _require_frozen(self, what: str) -> None:
        if not self._frozen:
            raise RuntimeError(f"region grid must be frozen before {what}()")

    def _centre_yz(self) -> tuple[float, float]:
        return (0.5 * (float(self._lo[1]) + float(self._hi[1])),
                0.5 * (float(self._lo[2]) + float(self._hi[2])))

    @abstractmethod
    def _build(self) -> tuple[tuple[str, ...], tuple]:
        """Return ``(region_ids, region_bounds)`` for the frozen bounding box."""

    @abstractmethod
    def _assign_indices(self, points: np.ndarray) -> np.ndarray:
        """Map ``(N, 3)`` finite points to ``(N,)`` int64 region indices."""


class FuselageRegionGrid(RegionGrid):
    """Longitudinal X bands x azimuth sectors around the X axis."""

    profile = "fuselage"

    def _build(self) -> tuple[tuple[str, ...], tuple]:
        x_edges = np.linspace(float(self._lo[0]), float(self._hi[0]), X_BANDS + 1)
        cy, cz = self._centre_yz()
        y_lo, y_hi = float(self._lo[1]), float(self._hi[1])
        z_lo, z_hi = float(self._lo[2]), float(self._hi[2])
        sector = 2.0 * math.pi / AZIMUTH_SECTORS
        half = 0.5 * sector

        ids: list[str] = []
        bounds: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        for xi in range(X_BANDS):
            for j in range(AZIMUTH_SECTORS):
                theta0 = -half + j * sector
                (sector_y_lo, sector_y_hi), (sector_z_lo, sector_z_hi) = _sector_rect_bounds(
                    cy, cz, y_lo, y_hi, z_lo, z_hi, theta0, theta0 + sector
                )
                ids.append(f"fus_x{xi}_{_SECTOR_LABELS[j]}")
                bounds.append(
                    (
                        (float(x_edges[xi]), sector_y_lo, sector_z_lo),
                        (float(x_edges[xi + 1]), sector_y_hi, sector_z_hi),
                    )
                )
        return tuple(ids), tuple(bounds)

    def _assign_indices(self, points: np.ndarray) -> np.ndarray:
        band_width = (float(self._hi[0]) - float(self._lo[0])) / X_BANDS
        xi = np.floor((points[:, 0] - float(self._lo[0])) / band_width).astype(np.int64)
        np.clip(xi, 0, X_BANDS - 1, out=xi)

        cy, cz = self._centre_yz()
        theta = np.arctan2(points[:, 2] - cz, points[:, 1] - cy)
        sector = 2.0 * math.pi / AZIMUTH_SECTORS
        j = np.floor((theta + 0.5 * sector) / sector).astype(np.int64) % AZIMUTH_SECTORS
        return xi * AZIMUTH_SECTORS + j


class GenericRegionGrid(RegionGrid):
    """Uniform 3D grid with ~0.15 m cells (at most 8 bins per axis)."""

    profile = "generic"

    def __init__(self) -> None:
        super().__init__()
        self._bins = np.ones(3, dtype=np.int64)
        self._edges: list[np.ndarray] = []

    def _build(self) -> tuple[tuple[str, ...], tuple]:
        extent = self._hi - self._lo
        self._bins = np.clip(
            np.ceil(extent / GENERIC_CELL_M).astype(np.int64), 1, GENERIC_MAX_BINS
        )
        # One edge vector per axis: the bin counts differ, so they cannot stack.
        self._edges = [
            np.linspace(float(self._lo[axis]), float(self._hi[axis]), int(self._bins[axis]) + 1)
            for axis in range(3)
        ]
        nx, ny, nz = (int(v) for v in self._bins)
        ids: list[str] = []
        bounds: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    ids.append(f"gen_x{ix}_y{iy}_z{iz}")
                    bounds.append(
                        (
                            (
                                float(self._edges[0][ix]),
                                float(self._edges[1][iy]),
                                float(self._edges[2][iz]),
                            ),
                            (
                                float(self._edges[0][ix + 1]),
                                float(self._edges[1][iy + 1]),
                                float(self._edges[2][iz + 1]),
                            ),
                        )
                    )
        return tuple(ids), tuple(bounds)

    def _assign_indices(self, points: np.ndarray) -> np.ndarray:
        idx = np.empty((points.shape[0], 3), dtype=np.int64)
        for axis in range(3):
            width = float(self._hi[axis]) - float(self._lo[axis])
            bin_width = width / float(self._bins[axis])
            idx[:, axis] = np.floor((points[:, axis] - float(self._lo[axis])) / bin_width).astype(np.int64)
            np.clip(idx[:, axis], 0, int(self._bins[axis]) - 1, out=idx[:, axis])
        nx, ny, nz = (int(v) for v in self._bins)
        return idx[:, 0] * (ny * nz) + idx[:, 1] * nz + idx[:, 2]


def region_grid_for_profile(name: str) -> RegionGrid:
    """Return a fresh (unfrozen) grid for ``name`` (``fuselage`` by default)."""
    key = "fuselage" if name is None else str(name).strip().lower()
    if key in ("fuselage", "default"):
        return FuselageRegionGrid()
    if key == "generic":
        return GenericRegionGrid()
    raise ValueError(f"unknown region profile {name!r}; expected 'fuselage' or 'generic'")


# ---------------------------------------------------------------- geometry aid
def _ray_rect_exit(
    origin_y: float,
    origin_z: float,
    dir_y: float,
    dir_z: float,
    y_lo: float,
    y_hi: float,
    z_lo: float,
    z_hi: float,
) -> float:
    """Largest ``t >= 0`` for which ``origin + t*dir`` stays inside the rectangle."""
    t = math.inf
    for origin, direction, lo_, hi_ in (
        (origin_y, dir_y, y_lo, y_hi),
        (origin_z, dir_z, z_lo, z_hi),
    ):
        if abs(direction) <= _EPS:
            if origin < lo_ - _EPS or origin > hi_ + _EPS:
                return 0.0
            continue
        t_lo = (lo_ - origin) / direction
        t_hi = (hi_ - origin) / direction
        t = min(t, max(t_lo, t_hi))
    return t


def _sector_rect_bounds(
    centre_y: float,
    centre_z: float,
    y_lo: float,
    y_hi: float,
    z_lo: float,
    z_hi: float,
    theta0: float,
    theta1: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Axis-aligned extent of one angular sector clipped to a Y-Z rectangle.

    The sector is the convex wedge ``theta0 <= atan2(z-cz, y-cy) <= theta1``
    with ``theta1 - theta0 < pi``; its intersection with the rectangle is a
    convex polygon whose vertices are the centre, the two boundary rays clipped
    to the rectangle edges, and the rectangle corners that fall inside the
    sector.  The bounding box of those vertices is therefore exact.
    """
    ys = [float(centre_y)]
    zs = [float(centre_z)]
    for theta in (theta0, theta1):
        dir_y, dir_z = math.cos(theta), math.sin(theta)
        t = _ray_rect_exit(centre_y, centre_z, dir_y, dir_z, y_lo, y_hi, z_lo, z_hi)
        if math.isfinite(t) and t > 0.0:
            ys.append(float(np.clip(centre_y + t * dir_y, y_lo, y_hi)))
            zs.append(float(np.clip(centre_z + t * dir_z, z_lo, z_hi)))

    span = theta1 - theta0
    for y in (y_lo, y_hi):
        for z in (z_lo, z_hi):
            angle = math.atan2(z - centre_z, y - centre_y)
            rel = (angle - theta0) % (2.0 * math.pi)
            if rel <= span + 1e-9:
                ys.append(float(y))
                zs.append(float(z))
    return (min(ys), max(ys)), (min(zs), max(zs))
