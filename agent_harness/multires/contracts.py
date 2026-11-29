"""Frozen data contracts for the M4-2.2C multi-resolution map.

The map itself is organised in two world-aligned voxel layers: a *coarse* layer
that records every accepted observation (the authoritative global map) and a
*fine* layer that only grows inside regions the adaptive allocator selected.
This module only carries the values those layers exchange; it deliberately
imports no NumPy, no Isaac and no ``m2b`` code so the payloads can be written
to JSON sidecars unchanged.

Design rules baked into the types
---------------------------------
* allocation is a **three-valued decision** -- ``none`` / ``coarse_only`` /
  ``fine`` -- never a probability, so a serialised snapshot states exactly
  which resolution a region is kept at;
* a coarse region reports its voxel *state* counts, not point counts: one
  occupancy vote per voxel, so duplicate returns cannot inflate a count;
* every payload has ``as_dict()`` and contains no absolute paths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

MULTIRES_SCHEMA_VERSION = "m4-2.2c.multires.1"

ALLOCATION_NONE = "none"
ALLOCATION_COARSE_ONLY = "coarse_only"
ALLOCATION_FINE = "fine"
ALLOCATIONS = (ALLOCATION_NONE, ALLOCATION_COARSE_ONLY, ALLOCATION_FINE)

WorldBounds = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
]


def _bounds_payload(bounds: WorldBounds) -> list[list[float]]:
    return [
        [float(bounds[0][0]), float(bounds[0][1]), float(bounds[0][2])],
        [float(bounds[1][0]), float(bounds[1][1]), float(bounds[1][2])],
    ]


def _normalise_bounds(bounds: Any) -> WorldBounds:
    try:
        lo, hi = bounds
        lo_values = tuple(float(value) for value in lo)
        hi_values = tuple(float(value) for value in hi)
    except (TypeError, ValueError) as exc:
        raise ValueError("bounds_world_m must be a pair of length-3 vectors") from exc
    if len(lo_values) != 3 or len(hi_values) != 3:
        raise ValueError("bounds_world_m must be a pair of length-3 vectors")
    if not all(math.isfinite(value) for value in (*lo_values, *hi_values)):
        raise ValueError("bounds_world_m must be finite")
    if any(high <= low for low, high in zip(lo_values, hi_values)):
        raise ValueError("bounds_world_m hi must be greater than lo on every axis")
    return (lo_values, hi_values)  # type: ignore[return-value]


def _optional_float(value: float | None) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class CoarseRegion:
    """One coarse voxel (or an aggregate over a world-space box).

    ``surface_count`` / ``free_count`` / ``unknown_count`` count **coarse
    voxels in each state** inside the region, not depth returns.  With the
    default one-cell region they are therefore 0/1; a bounds query aggregates
    them over every intersected cell and reports the total in ``n_cells``.
    ``observed_fraction`` is ``(surface_count + free_count) / n_cells``.
    """

    ix: int
    iy: int
    iz: int
    bounds_world_m: WorldBounds
    surface_count: int
    free_count: int
    unknown_count: int
    observed_fraction: float
    allocation: str = ALLOCATION_NONE
    reason: str = ""
    n_cells: int = 1
    score: float | None = None

    def __post_init__(self) -> None:
        if self.allocation not in ALLOCATIONS:
            raise ValueError(
                f"allocation must be one of {ALLOCATIONS}, got {self.allocation!r}"
            )
        for name in ("surface_count", "free_count", "unknown_count", "n_cells"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")
        fraction = float(self.observed_fraction)
        if not math.isfinite(fraction) or not (0.0 <= fraction <= 1.0):
            raise ValueError("observed_fraction must be finite and lie in [0, 1]")
        object.__setattr__(self, "bounds_world_m", _normalise_bounds(self.bounds_world_m))

    @property
    def key(self) -> tuple[int, int, int]:
        return (int(self.ix), int(self.iy), int(self.iz))

    def as_dict(self) -> dict[str, Any]:
        return {
            "ix": int(self.ix),
            "iy": int(self.iy),
            "iz": int(self.iz),
            "bounds_world_m": _bounds_payload(self.bounds_world_m),
            "surface_count": int(self.surface_count),
            "free_count": int(self.free_count),
            "unknown_count": int(self.unknown_count),
            "observed_fraction": float(self.observed_fraction),
            "allocation": self.allocation,
            "reason": self.reason,
            "n_cells": int(self.n_cells),
            "score": _optional_float(self.score),
        }


@dataclass(frozen=True)
class RegionAllocation:
    """The allocator's decision for one coarse region (and why).

    ``components`` stores the three unweighted inputs of the score in ``[0, 1]``
    so a consumer can see which term drove the decision.  ``reliability`` is
    deliberately absent from the score; when a reliability snapshot was passed
    to the allocator, ``reason`` says it was annotation-only.
    """

    ix: int
    iy: int
    iz: int
    bounds_world_m: WorldBounds
    allocation: str
    score: float
    reason: str = ""
    components: Mapping[str, float] = field(default_factory=dict)
    patch_id: str | None = None

    def __post_init__(self) -> None:
        if self.allocation not in ALLOCATIONS:
            raise ValueError(
                f"allocation must be one of {ALLOCATIONS}, got {self.allocation!r}"
            )
        if not math.isfinite(float(self.score)):
            raise ValueError("score must be finite")
        for name, value in self.components.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"component {name!r} must be finite")
        object.__setattr__(self, "bounds_world_m", _normalise_bounds(self.bounds_world_m))
        object.__setattr__(
            self,
            "components",
            {str(name): float(value) for name, value in self.components.items()},
        )

    @property
    def key(self) -> tuple[int, int, int]:
        return (int(self.ix), int(self.iy), int(self.iz))

    def as_dict(self) -> dict[str, Any]:
        return {
            "ix": int(self.ix),
            "iy": int(self.iy),
            "iz": int(self.iz),
            "bounds_world_m": _bounds_payload(self.bounds_world_m),
            "allocation": self.allocation,
            "score": float(self.score),
            "reason": self.reason,
            "components": {str(k): float(v) for k, v in self.components.items()},
            "patch_id": self.patch_id,
        }


@dataclass(frozen=True)
class MultiResSummary:
    """Roll-up of both layers; the only object a sidecar needs for a snapshot.

    ``coarse_cells`` / ``fine_cells`` count **observed** voxels (state is
    ``FREE`` or ``SURFACE``), not the allocated grid size: unobserved cells stay
    ``UNKNOWN`` and are not "map content".  ``surface_count`` /
    ``free_count`` / ``unknown_count`` are the coarse-layer state totals, i.e.
    one vote per voxel; ``fine_surface_count`` reports the fine layer
    separately because the same surface is represented at two resolutions.
    """

    episode_id: str
    coarse_res_m: float
    fine_res_m: float
    coarse_cells: int
    fine_cells: int
    allocated_regions: int
    surface_count: int
    free_count: int
    unknown_count: int
    memory_bytes: int
    versions: Mapping[str, int]
    n_observations: int = 0
    fine_surface_count: int = 0
    bounds_world_m: WorldBounds | None = None
    schema_version: str = MULTIRES_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("coarse_res_m", "fine_res_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
        for name in (
            "coarse_cells",
            "fine_cells",
            "allocated_regions",
            "surface_count",
            "free_count",
            "unknown_count",
            "memory_bytes",
            "n_observations",
            "fine_surface_count",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.bounds_world_m is not None:
            object.__setattr__(
                self, "bounds_world_m", _normalise_bounds(self.bounds_world_m)
            )
        object.__setattr__(
            self,
            "versions",
            {str(name): int(value) for name, value in self.versions.items()},
        )

    @property
    def n_surface(self) -> int:
        """Alias kept for ``VoxelMap.summary()`` readers."""
        return int(self.surface_count)

    @property
    def n_free(self) -> int:
        return int(self.free_count)

    @property
    def n_unknown(self) -> int:
        return int(self.unknown_count)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "coarse_res_m": float(self.coarse_res_m),
            "fine_res_m": float(self.fine_res_m),
            "coarse_cells": int(self.coarse_cells),
            "fine_cells": int(self.fine_cells),
            "allocated_regions": int(self.allocated_regions),
            "surface_count": int(self.surface_count),
            "free_count": int(self.free_count),
            "unknown_count": int(self.unknown_count),
            "fine_surface_count": int(self.fine_surface_count),
            "memory_bytes": int(self.memory_bytes),
            "versions": {str(k): int(v) for k, v in self.versions.items()},
            "n_observations": int(self.n_observations),
            "bounds_world_m": (
                None if self.bounds_world_m is None else _bounds_payload(self.bounds_world_m)
            ),
        }


__all__ = [
    "MULTIRES_SCHEMA_VERSION",
    "ALLOCATION_NONE",
    "ALLOCATION_COARSE_ONLY",
    "ALLOCATION_FINE",
    "ALLOCATIONS",
    "WorldBounds",
    "CoarseRegion",
    "RegionAllocation",
    "MultiResSummary",
]
