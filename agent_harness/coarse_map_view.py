"""Read-only coarse map view aggregated from the fine three-state VoxelMap.

The fine map remains the single source of truth.  This module never mutates it
and never invents surfaces: the coarse view spans the bounding box of the
observed fine voxels, and inside it a coarse cell is SURFACE only if at least one
fine cell inside it is SURFACE; FREE only when *every* fine cell inside it is
FREE; UNKNOWN otherwise (an UNKNOWN fine cell dominates FREE).  UNKNOWN is
therefore never collapsed into FREE.  ``observed_fraction`` counts genuinely
observed fine voxels of that span, so one FREE voxel inside an otherwise
unobserved block does not read as a fully observed cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from m2b.mapping.voxel_map import FREE, SURFACE, UNKNOWN

COARSE_VIEW_VERSION = "m5.coarse_view.1"
DEFAULT_COARSE_RES_M = 0.08

#: Coarse-cell state codes.  The numeric order IS the aggregation priority
#: (``np.maximum.at`` keeps the largest code), so UNKNOWN must outrank FREE.
_COARSE_SURFACE = 3
_COARSE_UNKNOWN = 2
_COARSE_FREE = 1


@dataclass(frozen=True)
class CoarseMapView:
    version: str
    coarse_res_m: float
    lo_m: tuple[float, float, float]
    dims: tuple[int, int, int]
    surface_cells: int
    free_cells: int
    unknown_cells: int
    coarse_surface_ratio: float
    observed_fraction: float
    fine_surface_voxels: int
    fine_done_surface_voxels: int
    fine_done_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "coarse_res_m": self.coarse_res_m,
            "lo_m": list(self.lo_m),
            "dims": list(self.dims),
            "surface_cells": self.surface_cells,
            "free_cells": self.free_cells,
            "unknown_cells": self.unknown_cells,
            "coarse_surface_ratio": self.coarse_surface_ratio,
            "observed_fraction": self.observed_fraction,
            "fine_surface_voxels": self.fine_surface_voxels,
            "fine_done_surface_voxels": self.fine_done_surface_voxels,
            "fine_done_ratio": self.fine_done_ratio,
        }


def aggregate_coarse_map(
    target_map: Any,
    *,
    coarse_res_m: float = DEFAULT_COARSE_RES_M,
) -> CoarseMapView:
    """Aggregate ``target_map`` (VoxelMap-like) into a coarse read-only view."""

    state = np.asarray(getattr(target_map, "state"))
    done = np.asarray(getattr(target_map, "done"))
    lo = np.asarray(getattr(target_map, "lo"), dtype=float)
    res = float(getattr(target_map, "res"))
    dims = getattr(target_map, "dims", None)
    return coarse_map_from_arrays(
        state, done, lo, res, dims=dims, coarse_res_m=coarse_res_m
    )


def coarse_map_from_arrays(
    state: np.ndarray,
    done: np.ndarray,
    lo_m: np.ndarray,
    res_m: float,
    *,
    dims: Any | None = None,
    coarse_res_m: float = DEFAULT_COARSE_RES_M,
) -> CoarseMapView:
    if not np.isfinite(coarse_res_m) or coarse_res_m <= 0.0:
        raise ValueError("coarse_res_m must be positive and finite")
    if float(res_m) <= 0.0:
        raise ValueError("res_m must be positive")
    state = np.asarray(state)
    done = np.asarray(done)
    if state.ndim == 1:
        if dims is None:
            raise ValueError("dims is required for a flat VoxelMap state")
        shape = tuple(int(value) for value in np.asarray(dims).reshape(3))
        state = state.reshape(shape)
        done = done.reshape(shape)
    if state.shape != done.shape:
        raise ValueError("state and done must have identical shapes")
    if state.ndim != 3:
        raise ValueError("state must be three-dimensional")
    if not np.any(state != UNKNOWN):
        return CoarseMapView(
            version=COARSE_VIEW_VERSION,
            coarse_res_m=float(coarse_res_m),
            lo_m=(0.0, 0.0, 0.0),
            dims=(0, 0, 0),
            surface_cells=0,
            free_cells=0,
            unknown_cells=0,
            coarse_surface_ratio=0.0,
            observed_fraction=0.0,
            fine_surface_voxels=0,
            fine_done_surface_voxels=0,
            fine_done_ratio=0.0,
        )

    lo_m = np.asarray(lo_m, dtype=float).reshape(3)
    coarse_lo = np.floor(lo_m / coarse_res_m) * coarse_res_m
    # The coarse view spans the bounding box of the observed fine voxels, not the
    # whole allocated fine map: untouched space outside the scanned extent is not
    # part of the view.  Inside that span every fine voxel counts, so an UNKNOWN
    # fine voxel still keeps its block UNKNOWN.
    known = np.argwhere(state != UNKNOWN)
    known_coarse = np.floor(
        (lo_m + (known + 0.5) * float(res_m) - coarse_lo) / coarse_res_m
    ).astype(np.int64)
    coarse_dims = tuple(
        max(1, int(known_coarse[:, axis].max()) + 1) for axis in range(3)
    )

    # Fine voxels inside the covered coarse span form a contiguous per-axis index
    # prefix (both grids are axis aligned and uniform), so the aggregation never
    # visits the unobserved tail of the allocated map.
    axis_coarse: list[np.ndarray] = []
    axis_stop: list[int] = []
    for axis in range(3):
        n_axis = int(state.shape[axis])
        centers = lo_m[axis] + (np.arange(n_axis) + 0.5) * float(res_m)
        limit = coarse_lo[axis] + coarse_dims[axis] * coarse_res_m
        stop = max(1, int(np.count_nonzero(centers < limit)))
        cell = np.floor((centers[:stop] - coarse_lo[axis]) / coarse_res_m)
        axis_coarse.append(np.clip(cell.astype(np.int64), 0, coarse_dims[axis] - 1))
        axis_stop.append(stop)
    block = state[: axis_stop[0], : axis_stop[1], : axis_stop[2]]

    cx, cy, cz = axis_coarse
    flat_dims = (coarse_dims[1] * coarse_dims[2], coarse_dims[2], 1)
    flat = (
        cx[:, None, None] * flat_dims[0]
        + cy[None, :, None] * flat_dims[1]
        + cz[None, None, :]
    ).ravel()

    # Priority: SURFACE > UNKNOWN > FREE.  A block that contains both an
    # UNKNOWN and a FREE voxel is not fully known, so FREE must be the lowest
    # code or ``np.maximum.at`` would let it swallow UNKNOWN.
    block_state = np.ravel(block)
    mapped = np.where(
        block_state == SURFACE,
        _COARSE_SURFACE,
        np.where(block_state == FREE, _COARSE_FREE, _COARSE_UNKNOWN),
    )
    code = np.zeros(int(np.prod(coarse_dims)), dtype=np.int8)
    np.maximum.at(code, flat, mapped.astype(np.int8))
    surface_cells = int(np.count_nonzero(code == _COARSE_SURFACE))
    free_cells = int(np.count_nonzero(code == _COARSE_FREE))
    unknown_cells = int(
        np.count_nonzero((code == 0) | (code == _COARSE_UNKNOWN))
    )

    fine_surface = state == SURFACE
    fine_surface_voxels = int(np.count_nonzero(fine_surface))
    fine_done_surface_voxels = int(np.count_nonzero(fine_surface & (done > 0)))
    # Genuinely observed share of the coarse view range: FREE counts as observed,
    # UNKNOWN does not, so a coarse cell holding one FREE voxel and 63 UNKNOWN
    # voxels reports 1/64 rather than a cell-level "1.0".
    n_observed_fine = int(np.count_nonzero(block != UNKNOWN))
    n_fine = int(block.size)
    total_cells = surface_cells + free_cells + unknown_cells
    return CoarseMapView(
        version=COARSE_VIEW_VERSION,
        coarse_res_m=float(coarse_res_m),
        lo_m=tuple(float(value) for value in coarse_lo),
        dims=coarse_dims,
        surface_cells=surface_cells,
        free_cells=free_cells,
        unknown_cells=unknown_cells,
        coarse_surface_ratio=(surface_cells / total_cells) if total_cells else 0.0,
        observed_fraction=(n_observed_fine / n_fine) if n_fine else 0.0,
        fine_surface_voxels=fine_surface_voxels,
        fine_done_surface_voxels=fine_done_surface_voxels,
        fine_done_ratio=(
            fine_done_surface_voxels / fine_surface_voxels
            if fine_surface_voxels
            else 0.0
        ),
    )


__all__ = [
    "COARSE_VIEW_VERSION",
    "DEFAULT_COARSE_RES_M",
    "CoarseMapView",
    "aggregate_coarse_map",
    "coarse_map_from_arrays",
]


