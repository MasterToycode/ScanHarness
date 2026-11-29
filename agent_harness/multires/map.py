"""Two-layer multi-resolution occupancy map for M4-2.2C.

Layers
------
* **coarse** (``coarse_res_m``, default 8 cm): the authoritative global map.
  Every accepted observation votes here once per voxel, exactly like
  :class:`m2b.mapping.VoxelMap`; state is ``UNKNOWN`` / ``FREE`` / ``SURFACE``.
* **fine** (``fine_res_m``, default 2 cm): written only for points the caller
  allows (``fine_allowed``), normally the coarse regions the adaptive allocator
  marked ``fine``.  Same tri-state, same world frame.

Rules that are easy to get wrong
--------------------------------
* ``UNKNOWN`` is not ``FREE``.  An observation can promote a voxel to
  ``SURFACE``; ``FREE`` requires an explicit :meth:`MultiResolutionMap.mark_free`
  (there is no ray origin in a world-point observation, so deriving free space
  from returns would be a guess).
* The fine layer never overwrites the coarse layer: there is no downsampling
  fusion step.  A coarse voxel covers many fine voxels and both keep their own
  state.
* One observation is integrated once: points are deduplicated per flat cell,
  and re-integrating the same ``map_version`` is a no-op.  Repeated points
  therefore never inflate the voxel-state counts (the per-voxel sample counter
  ``count`` does grow, but it is diagnostic only).
* ``depth_min_m`` / ``depth_max_m`` gate the **world-point distance from
  ``range_origin_m``** (default: world origin).  They are not camera depth: the
  map receives points, not images.  Use a tight ``range_origin_m`` for a scene
  far from the origin, or widen the window.

Memory accounting
-----------------
:meth:`MultiResolutionMap.memory_bytes` sums ``nbytes`` of the dense arrays
(two states, two sample counters, one allocation mask).  The Python dicts of
allocation reasons are not counted; they are O(candidates), not O(map).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from m2b.mapping import FREE, SURFACE, UNKNOWN
from m2b.mapping.voxel_map import DEFAULT_BOUNDS

from .adaptive import rank_region_scores, score_region
from .contracts import (
    ALLOCATION_COARSE_ONLY,
    ALLOCATION_FINE,
    ALLOCATION_NONE,
    MULTIRES_SCHEMA_VERSION,
    CoarseRegion,
    MultiResSummary,
    RegionAllocation,
)
from .grid import WorldGrid

_EPS = 1e-9
_UINT16_MAX = int(np.iinfo(np.uint16).max)

_ALLOCATION_CODE = {
    ALLOCATION_NONE: 0,
    ALLOCATION_COARSE_ONLY: 1,
    ALLOCATION_FINE: 2,
}
_ALLOCATIONS_BY_CODE = {code: name for name, code in _ALLOCATION_CODE.items()}

#: Prior names accepted from a per-region stats mapping/object.
_COMPLEXITY_KEYS = ("complexity", "curvature", "normal_variance")
_BOUNDARY_KEYS = ("boundary_fraction", "boundary")


def _coerce_bounds(bounds) -> np.ndarray:
    """``(2,3)`` or ``(3,2)`` bounds -> validated ``(2,3)`` float64 array."""
    array = np.asarray(bounds, dtype=np.float64)
    if array.shape == (3, 2):
        array = array.T
    if array.shape != (2, 3):
        raise ValueError("bounds must be [lo, hi] with shape (2,3), or (3,2)")
    if not np.all(np.isfinite(array)):
        raise ValueError("bounds must be finite")
    if np.any(array[1] <= array[0]):
        raise ValueError("bounds hi must be greater than lo on every axis")
    return array


class _Layer:
    """Dense occupancy state plus a diagnostic per-voxel sample counter."""

    __slots__ = ("grid", "state", "count", "version")

    def __init__(self, grid: WorldGrid) -> None:
        self.grid = grid
        self.state = np.zeros(grid.n, dtype=np.uint8)
        self.count = np.zeros(grid.n, dtype=np.uint16)
        self.version = 0


class MultiResolutionMap:
    """Coarse + adaptively allocated fine occupancy map (pure NumPy)."""

    def __init__(
        self,
        *,
        episode_id: str = "",
        coarse_res_m: float = 0.08,
        fine_res_m: float = 0.02,
        adaptive: bool = True,
        max_fine_patches: int = 64,
        depth_min_m: float = 0.05,
        depth_max_m: float = 20.0,
        bounds=None,
        range_origin_m=None,
        reliability=None,
    ) -> None:
        coarse_res = float(coarse_res_m)
        fine_res = float(fine_res_m)
        for name, value in (("coarse_res_m", coarse_res), ("fine_res_m", fine_res)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {value!r}")
        if fine_res >= coarse_res:
            raise ValueError("fine_res_m must be smaller than coarse_res_m")
        depth_min = float(depth_min_m)
        depth_max = float(depth_max_m)
        if not math.isfinite(depth_min) or depth_min <= 0.0:
            raise ValueError("depth_min_m must be finite and > 0")
        if not math.isfinite(depth_max) or depth_max <= depth_min:
            raise ValueError("depth_max_m must be finite and > depth_min_m")
        max_patches = int(max_fine_patches)
        if max_patches < 0:
            raise ValueError("max_fine_patches must be >= 0")

        box = _coerce_bounds(DEFAULT_BOUNDS if bounds is None else bounds)
        if range_origin_m is None:
            origin = np.zeros(3, dtype=np.float64)
        else:
            origin = np.asarray(range_origin_m, dtype=np.float64).reshape(-1)
            if origin.shape != (3,) or not np.all(np.isfinite(origin)):
                raise ValueError("range_origin_m must be a finite length-3 vector")

        self._episode_id = str(episode_id)
        self._coarse_res_m = coarse_res
        self._fine_res_m = fine_res
        self._adaptive = bool(adaptive)
        self._max_fine_patches = max_patches
        self._depth_min_m = depth_min
        self._depth_max_m = depth_max
        self._range_origin = origin.astype(np.float64)
        self._bounds = (box[0].copy(), box[1].copy())
        self._coarse = _Layer(WorldGrid.from_bounds(box[0], box[1], coarse_res))
        self._fine = _Layer(WorldGrid.from_bounds(box[0], box[1], fine_res))
        self._coarse_alloc_code = np.zeros(self._coarse.grid.n, dtype=np.uint8)
        self._allocations: dict[tuple[int, int, int], RegionAllocation] = {}
        self._cell_patch: dict[int, str] = {}
        self._seen_versions: set[int] = set()
        self._versions = {"map": 0, "coarse": 0, "fine": 0}
        self._n_observations = 0
        self._reliability = reliability

    # ------------------------------------------------------------- properties
    @property
    def episode_id(self) -> str:
        return self._episode_id

    @property
    def coarse_res_m(self) -> float:
        return self._coarse_res_m

    @property
    def fine_res_m(self) -> float:
        return self._fine_res_m

    @property
    def adaptive(self) -> bool:
        return self._adaptive

    @property
    def max_fine_patches(self) -> int:
        return self._max_fine_patches

    @property
    def coarse_grid(self) -> WorldGrid:
        return self._coarse.grid

    @property
    def fine_grid(self) -> WorldGrid:
        return self._fine.grid

    @property
    def bounds_world_m(self):
        return (tuple(float(v) for v in self._bounds[0]), tuple(float(v) for v in self._bounds[1]))

    @property
    def versions(self) -> dict[str, int]:
        return dict(self._versions)

    @property
    def n_observations(self) -> int:
        return int(self._n_observations)

    def coarse_state(self) -> np.ndarray:
        """Read-only view of the coarse tri-state array."""
        view = self._coarse.state.view()
        view.setflags(write=False)
        return view

    def fine_state(self) -> np.ndarray:
        view = self._fine.state.view()
        view.setflags(write=False)
        return view

    def coarse_count(self) -> np.ndarray:
        view = self._coarse.count.view()
        view.setflags(write=False)
        return view

    def fine_count(self) -> np.ndarray:
        view = self._fine.count.view()
        view.setflags(write=False)
        return view

    def __repr__(self) -> str:
        return (
            f"MultiResolutionMap(episode_id={self._episode_id!r}, "
            f"coarse={self._coarse_res_m:g}, fine={self._fine_res_m:g}, "
            f"observations={self._n_observations})"
        )

    # ------------------------------------------------------------- integration
    def integrate_observation(
        self,
        points_world,
        *,
        map_version: int,
        valid: bool = True,
        patch_ids=None,
        fine_allowed=None,
    ) -> dict:
        """Merge one world-point observation into both layers.

        ``fine_allowed is None`` means every accepted point also votes in the
        fine layer (uniform fine coverage); pass a boolean array (for example
        from :meth:`fine_allowed_mask`) to restrict it to allocated regions.
        ``patch_ids`` is an optional per-point string array used to remember
        which surface patch first claimed a coarse cell; it never affects
        occupancy.
        """
        version = int(map_version)
        if version < 0:
            raise ValueError("map_version must be >= 0")
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_world must have shape (N, 3)")
        n_points = int(points.shape[0])

        delta = {
            "map_version": version,
            "valid": bool(valid),
            "n_points": n_points,
            "n_invalid": 0,
            "n_range_rejected": 0,
            "n_outside": 0,
            "coarse_new": 0,
            "fine_new": 0,
            "skipped_duplicate": 0,
            "fine_skipped_duplicate": 0,
            "fine_skipped_not_allowed": 0,
            "fine_outside": 0,
            "skipped_version": False,
        }
        self._versions["map"] = version
        if not valid:
            return delta
        if version in self._seen_versions:
            delta["skipped_version"] = True
            return delta
        self._seen_versions.add(version)
        self._n_observations += 1

        if patch_ids is not None:
            ids = np.asarray(patch_ids, dtype=str).reshape(-1)
            if ids.shape != (n_points,):
                raise ValueError("patch_ids must have one entry per point")
        else:
            ids = None

        finite = np.all(np.isfinite(points), axis=-1)
        delta["n_invalid"] = int(n_points - np.count_nonzero(finite))
        keep_range = np.zeros(n_points, dtype=bool)
        if np.any(finite):
            distances = np.linalg.norm(points[finite] - self._range_origin, axis=1)
            keep_range[finite] = (distances >= self._depth_min_m) & (
                distances <= self._depth_max_m
            )
        delta["n_range_rejected"] = int(np.count_nonzero(finite) - np.count_nonzero(keep_range))
        accepted = points[keep_range]

        # ---- coarse layer: every accepted point votes exactly once per cell
        ijk_c, ok_c = self._coarse.grid.index_of(accepted)
        delta["n_outside"] = int(accepted.shape[0] - np.count_nonzero(ok_c))
        if np.any(ok_c):
            flat_c = self._coarse.grid.flat(ijk_c[ok_c])
            uniq_c, counts_c = np.unique(flat_c, return_counts=True)
            was_surface = self._coarse.state[uniq_c] == SURFACE
            newly = uniq_c[~was_surface]
            if newly.size:
                self._coarse.state[newly] = SURFACE
                delta["coarse_new"] = int(newly.size)
            delta["skipped_duplicate"] = int(flat_c.size - delta["coarse_new"])
            self._bump_counts(self._coarse, uniq_c, counts_c)
            self._coarse.version += 1
            self._versions["coarse"] = self._coarse.version
            if ids is not None:
                selected_ids = ids[keep_range][ok_c]
                _uniq_check, first = np.unique(flat_c, return_index=True)
                for flat, index in zip(_uniq_check.tolist(), first.tolist()):
                    patch_id = str(selected_ids[index])
                    if patch_id:
                        self._cell_patch.setdefault(int(flat), patch_id)

        # ---- fine layer: only points the caller allows
        if fine_allowed is None:
            fine_keep = keep_range.copy()
        else:
            mask = np.asarray(fine_allowed, dtype=bool).reshape(-1)
            if mask.shape != (n_points,):
                raise ValueError("fine_allowed must have one entry per point")
            fine_keep = keep_range & mask
        delta["fine_skipped_not_allowed"] = int(
            np.count_nonzero(keep_range) - np.count_nonzero(fine_keep)
        )
        fine_points = points[fine_keep]
        ijk_f, ok_f = self._fine.grid.index_of(fine_points)
        delta["fine_outside"] = int(fine_points.shape[0] - np.count_nonzero(ok_f))
        if np.any(ok_f):
            flat_f = self._fine.grid.flat(ijk_f[ok_f])
            uniq_f, counts_f = np.unique(flat_f, return_counts=True)
            was_surface = self._fine.state[uniq_f] == SURFACE
            newly = uniq_f[~was_surface]
            if newly.size:
                self._fine.state[newly] = SURFACE
                delta["fine_new"] = int(newly.size)
            delta["fine_skipped_duplicate"] = int(flat_f.size - delta["fine_new"])
            self._bump_counts(self._fine, uniq_f, counts_f)
            self._fine.version += 1
            self._versions["fine"] = self._fine.version

        return delta

    @staticmethod
    def _bump_counts(layer: _Layer, uniq: np.ndarray, counts: np.ndarray) -> None:
        """Saturating per-voxel sample counter (diagnostic, never a state vote)."""
        room = _UINT16_MAX - layer.count[uniq].astype(np.int64)
        increment = np.minimum(counts.astype(np.int64), room).astype(np.uint16)
        if np.any(increment > 0):
            layer.count[uniq] += increment

    def mark_free(
        self,
        points_world,
        *,
        map_version: int | None = None,
        fine_allowed=None,
    ) -> dict:
        """Promote ``UNKNOWN`` voxels to ``FREE`` from free-space sample points.

        Never demotes ``SURFACE``.  The coarse layer always receives the
        samples; the fine layer only where ``fine_allowed`` (``None`` = all
        in-range samples) says so.  This is the only writer of ``FREE``.
        """
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_world must have shape (N, 3)")
        n_points = int(points.shape[0])
        delta = {
            "n_points": n_points,
            "n_invalid": 0,
            "n_outside": 0,
            "coarse_free_new": 0,
            "fine_free_new": 0,
            "fine_skipped_not_allowed": 0,
        }
        if map_version is not None:
            version = int(map_version)
            if version < 0:
                raise ValueError("map_version must be >= 0")
            self._versions["map"] = version

        finite = np.all(np.isfinite(points), axis=-1)
        delta["n_invalid"] = int(n_points - np.count_nonzero(finite))
        accepted = points[finite]
        ijk_c, ok_c = self._coarse.grid.index_of(accepted)
        delta["n_outside"] = int(accepted.shape[0] - np.count_nonzero(ok_c))
        if np.any(ok_c):
            flat_c = self._coarse.grid.flat(ijk_c[ok_c])
            uniq_c, counts_c = np.unique(flat_c, return_counts=True)
            newly = uniq_c[self._coarse.state[uniq_c] == UNKNOWN]
            if newly.size:
                self._coarse.state[newly] = FREE
                delta["coarse_free_new"] = int(newly.size)
            self._bump_counts(self._coarse, uniq_c, counts_c)
            self._coarse.version += 1
            self._versions["coarse"] = self._coarse.version

        if fine_allowed is None:
            fine_keep = finite.copy()
        else:
            mask = np.asarray(fine_allowed, dtype=bool).reshape(-1)
            if mask.shape != (n_points,):
                raise ValueError("fine_allowed must have one entry per point")
            fine_keep = finite & mask
        delta["fine_skipped_not_allowed"] = int(
            np.count_nonzero(finite) - np.count_nonzero(fine_keep)
        )
        fine_points = points[fine_keep]
        ijk_f, ok_f = self._fine.grid.index_of(fine_points)
        if np.any(ok_f):
            flat_f = self._fine.grid.flat(ijk_f[ok_f])
            uniq_f, counts_f = np.unique(flat_f, return_counts=True)
            newly = uniq_f[self._fine.state[uniq_f] == UNKNOWN]
            if newly.size:
                self._fine.state[newly] = FREE
                delta["fine_free_new"] = int(newly.size)
            self._bump_counts(self._fine, uniq_f, counts_f)
            self._fine.version += 1
            self._versions["fine"] = self._fine.version
        return delta

    # -------------------------------------------------------------- allocation
    def allocate_fine_regions(
        self,
        coarse_cells=None,
        *,
        complexity=None,
        boundary_fraction=None,
        reliability=None,
        limit: int | None = None,
    ) -> tuple[RegionAllocation, ...]:
        """Rank coarse regions and record the fine-resolution decision.

        ``coarse_cells`` is ``None`` (all current surface cells), an iterable of
        region keys, or a mapping ``{key/patch_id: stats}`` where ``stats`` is a
        mapping/object carrying optional ``complexity``/``curvature``/
        ``normal_variance`` and ``boundary_fraction`` priors.  The explicit
        ``complexity`` / ``boundary_fraction`` arguments accept a mapping keyed
        by region key / patch id / flat index, or one scalar for all regions.

        ``reliability`` is accepted for annotation only and never enters the
        score (see :mod:`agent_harness.multires.adaptive` for the -0.18
        Spearman evidence).  ``limit`` defaults to ``max_fine_patches`` and is
        clamped to it; non-adaptive maps return ``()`` and change nothing.
        """
        if not self._adaptive:
            return ()
        cap = self._max_fine_patches if limit is None else int(limit)
        if cap < 0:
            raise ValueError("limit must be >= 0")
        cap = min(cap, self._max_fine_patches)

        entries = self._region_entries(coarse_cells)
        keys = sorted(entries)
        if not keys:
            return ()
        ijk = np.asarray(keys, dtype=np.int64).reshape(-1, 3)
        flats = self._coarse.grid.flat(ijk)
        has_surface = self._coarse.state[flats] == SURFACE
        unknown_fraction, free_fraction = self._neighbour_fractions(ijk)

        scores = []
        for index, key in enumerate(keys):
            patch_id, stats = entries[key]
            flat = int(flats[index])
            complexity_value = self._resolve_prior(complexity, key, patch_id, flat)
            if complexity_value is None:
                complexity_value = self._stat_prior(stats, _COMPLEXITY_KEYS)
            boundary_value = self._resolve_prior(
                boundary_fraction, key, patch_id, flat
            )
            if boundary_value is None:
                boundary_value = self._stat_prior(stats, _BOUNDARY_KEYS)
            if boundary_value is None:
                boundary_value = float(free_fraction[index])
            scores.append(
                score_region(
                    key,
                    bounds_world_m=self._region_bounds(key),
                    has_surface=bool(has_surface[index]),
                    complexity=complexity_value,
                    boundary_fraction=boundary_value,
                    unknown_fraction=float(unknown_fraction[index]),
                    patch_id=patch_id,
                    reliability=reliability,
                )
            )
        allocations = rank_region_scores(scores, limit=cap)
        for allocation in allocations:
            flat = int(self._coarse.grid.flat(np.asarray(allocation.key)))
            self._coarse_alloc_code[flat] = _ALLOCATION_CODE[allocation.allocation]
            self._allocations[allocation.key] = allocation
        return allocations

    def fine_allowed_mask(self, points_world) -> np.ndarray:
        """Boolean mask of points landing in currently ``fine``-allocated cells."""
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_world must have shape (N, 3)")
        ijk, ok = self._coarse.grid.index_of(points)
        flat = self._coarse.grid.flat(ijk)
        return ok & (self._coarse_alloc_code[flat] == _ALLOCATION_CODE[ALLOCATION_FINE])

    # ----------------------------------------------------------------- queries
    def query_global_region(self, region) -> CoarseRegion:
        """Coarse-region query by cell key or by world-space ``[lo, hi]`` box.

        A key returns exactly one region.  A box aggregates every intersected
        coarse cell: counts are voxel counts, ``observed_fraction`` is
        ``(surface+free)/n_cells`` and ``allocation`` is ``fine`` when at least
        one intersected cell is fine-allocated, else ``coarse_only`` when any
        surface exists, else ``none``.  The returned ``key`` is the box's
        lower cell (the aggregate anchor).
        """
        array = np.asarray(region)
        if array.shape == (3,):
            return self._cell_region(self._parse_region_key(region))
        box = _coerce_bounds(region)
        slices = self._slice_for_bounds(self._coarse.grid, box)
        dims = tuple(int(value) for value in self._coarse.grid.dims)
        if slices is None:
            anchor = np.clip(
                np.floor((box[0] - self._coarse.grid.lo) / self._coarse.grid.res).astype(np.int64),
                0,
                np.asarray(dims) - 1,
            )
            return CoarseRegion(
                ix=int(anchor[0]),
                iy=int(anchor[1]),
                iz=int(anchor[2]),
                bounds_world_m=self._region_bounds(tuple(int(v) for v in anchor)),
                surface_count=0,
                free_count=0,
                unknown_count=0,
                observed_fraction=0.0,
                allocation=ALLOCATION_NONE,
                reason="empty_query",
                n_cells=0,
            )
        start, stop = slices
        state3 = self._coarse.state.reshape(dims)
        alloc3 = self._coarse_alloc_code.reshape(dims)
        window = tuple(slice(int(lo), int(hi)) for lo, hi in zip(start, stop))
        state_slice = state3[window]
        surface = int(np.count_nonzero(state_slice == SURFACE))
        free = int(np.count_nonzero(state_slice == FREE))
        n_cells = int(np.prod(stop - start))
        unknown = int(n_cells - surface - free)
        n_fine = int(
            np.count_nonzero(alloc3[window] == _ALLOCATION_CODE[ALLOCATION_FINE])
        )
        if n_fine:
            allocation = ALLOCATION_FINE
        elif surface:
            allocation = ALLOCATION_COARSE_ONLY
        else:
            allocation = ALLOCATION_NONE
        clipped_lo = np.maximum(box[0], self._coarse.grid.lo)
        clipped_hi = np.minimum(box[1], self._coarse.grid.hi)
        return CoarseRegion(
            ix=int(start[0]),
            iy=int(start[1]),
            iz=int(start[2]),
            bounds_world_m=(
                tuple(float(v) for v in clipped_lo),
                tuple(float(v) for v in clipped_hi),
            ),
            surface_count=surface,
            free_count=free,
            unknown_count=unknown,
            observed_fraction=float(surface + free) / float(max(n_cells, 1)),
            allocation=allocation,
            reason=f"aggregate of {n_cells} coarse cells; fine_regions={n_fine}",
            n_cells=n_cells,
        )

    def query_local_surface(self, bounds, max_points: int) -> np.ndarray:
        """Fine-layer surface centres inside ``bounds`` (deterministic cap)."""
        cap = int(max_points)
        if cap < 0:
            raise ValueError("max_points must be >= 0")
        if cap == 0:
            return np.zeros((0, 3), dtype=np.float64)
        box = _coerce_bounds(bounds)
        slices = self._slice_for_bounds(self._fine.grid, box)
        if slices is None:
            return np.zeros((0, 3), dtype=np.float64)
        start, stop = slices
        dims = tuple(int(value) for value in self._fine.grid.dims)
        window = tuple(slice(int(lo), int(hi)) for lo, hi in zip(start, stop))
        index = np.argwhere(self._fine.state.reshape(dims)[window] == SURFACE)
        if index.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        index = index[:cap] + start
        return self._fine.grid.centres(index)

    def query_unknown_frontiers(self, limit: int = 64) -> np.ndarray:
        """Centres of ``FREE`` coarse cells with at least one ``UNKNOWN`` 6-neighbour.

        Only in-grid neighbours count; cells whose only unobserved side is
        outside the grid are not frontiers.  Result is ordered by flat index
        and capped at ``limit``.
        """
        cap = int(limit)
        if cap < 0:
            raise ValueError("limit must be >= 0")
        if cap == 0:
            return np.zeros((0, 3), dtype=np.float64)
        dims = tuple(int(value) for value in self._coarse.grid.dims)
        state3 = self._coarse.state.reshape(dims)
        unknown = state3 == UNKNOWN
        near = np.zeros_like(unknown)
        if dims[0] > 1:
            near[1:, :, :] |= unknown[:-1, :, :]
            near[:-1, :, :] |= unknown[1:, :, :]
        if dims[1] > 1:
            near[:, 1:, :] |= unknown[:, :-1, :]
            near[:, :-1, :] |= unknown[:, 1:, :]
        if dims[2] > 1:
            near[:, :, 1:] |= unknown[:, :, :-1]
            near[:, :, :-1] |= unknown[:, :, 1:]
        flat = np.flatnonzero((state3 == FREE) & near).reshape(-1)[:cap]
        return self._coarse.grid.centres(self._coarse.grid.ijk_of_flat(flat))

    def query_reliability(self, patch_id: str | None = None):
        """Forward to an attached reliability memory; ``None`` when unavailable.

        Passing a snapshot object without a ``query`` method returns the
        snapshot itself for ``patch_id=None`` (duck typing over
        :class:`agent_harness.quality.reliability.ReliabilityMemory`).
        """
        memory = self._reliability
        if memory is None:
            return None
        if patch_id is None:
            snapshot = getattr(memory, "snapshot", None)
            if callable(snapshot):
                return snapshot()
            return memory
        query = getattr(memory, "query", None)
        if callable(query):
            return query(str(patch_id))
        patches = getattr(memory, "patches", None)
        if patches is not None:
            for patch in patches:
                if str(getattr(patch, "patch_id", "")) == str(patch_id):
                    return patch
        return None

    def attach_reliability(self, reliability) -> None:
        """Attach a reliability memory for :meth:`query_reliability` (read-only)."""
        self._reliability = reliability

    # ---------------------------------------------------------------- summary
    def summary(self) -> MultiResSummary:
        coarse_state = self._coarse.state
        surface = int(np.count_nonzero(coarse_state == SURFACE))
        free = int(np.count_nonzero(coarse_state == FREE))
        unknown = int(self._coarse.grid.n - surface - free)
        fine_surface = int(np.count_nonzero(self._fine.state == SURFACE))
        return MultiResSummary(
            episode_id=self._episode_id,
            coarse_res_m=self._coarse_res_m,
            fine_res_m=self._fine_res_m,
            coarse_cells=int(surface + free),
            fine_cells=int(np.count_nonzero(self._fine.state != UNKNOWN)),
            allocated_regions=int(
                np.count_nonzero(
                    self._coarse_alloc_code == _ALLOCATION_CODE[ALLOCATION_FINE]
                )
            ),
            surface_count=surface,
            free_count=free,
            unknown_count=unknown,
            memory_bytes=self.memory_bytes(),
            versions=dict(self._versions),
            n_observations=self._n_observations,
            fine_surface_count=fine_surface,
            bounds_world_m=self.bounds_world_m,
        )

    def memory_bytes(self) -> int:
        """Sum of ``nbytes`` over the dense arrays (see the module docstring)."""
        arrays = (
            self._coarse.state,
            self._coarse.count,
            self._fine.state,
            self._fine.count,
            self._coarse_alloc_code,
        )
        return int(sum(array.nbytes for array in arrays))

    # ---------------------------------------------------------- serialisation
    def serialize(self) -> dict[str, Any]:
        """JSON-safe full state (integer lists, no point cloud, no path)."""

        def layer_payload(layer: _Layer) -> dict[str, Any]:
            flat = np.flatnonzero(layer.state != UNKNOWN)
            return {
                "flat": [int(value) for value in flat],
                "state": [int(value) for value in layer.state[flat]],
                "count": [int(value) for value in layer.count[flat]],
            }

        return {
            "schema": MULTIRES_SCHEMA_VERSION,
            "episode_id": self._episode_id,
            "config": self._config_payload(),
            "versions": {str(k): int(v) for k, v in self._versions.items()},
            "seen_versions": sorted(int(value) for value in self._seen_versions),
            "n_observations": int(self._n_observations),
            "coarse": layer_payload(self._coarse),
            "fine": layer_payload(self._fine),
            "allocations": [
                self._allocations[key].as_dict()
                for key in sorted(self._allocations)
            ],
            "cell_patch": [
                [int(flat), str(patch_id)]
                for flat, patch_id in sorted(self._cell_patch.items())
            ],
        }

    @classmethod
    def restore(cls, payload: Mapping[str, Any]) -> "MultiResolutionMap":
        """Rebuild a map from :meth:`serialize` (schema and range validated)."""
        if not isinstance(payload, Mapping):
            raise TypeError("multires payload must be a mapping")
        schema = payload.get("schema")
        if schema != MULTIRES_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported multires schema {schema!r}; expected {MULTIRES_SCHEMA_VERSION!r}"
            )
        config = payload.get("config")
        if not isinstance(config, Mapping):
            raise ValueError("multires payload is missing its config")
        bounds = config.get("bounds_world_m")
        if bounds is None:
            raise ValueError("multires config is missing bounds_world_m")
        restored = cls(
            episode_id=str(payload.get("episode_id", config.get("episode_id", ""))),
            coarse_res_m=float(config.get("coarse_res_m", 0.08)),
            fine_res_m=float(config.get("fine_res_m", 0.02)),
            adaptive=bool(config.get("adaptive", True)),
            max_fine_patches=int(config.get("max_fine_patches", 64)),
            depth_min_m=float(config.get("depth_min_m", 0.05)),
            depth_max_m=float(config.get("depth_max_m", 20.0)),
            bounds=bounds,
            range_origin_m=config.get("range_origin_m"),
            reliability=None,
        )
        for name, layer in (("coarse", restored._coarse), ("fine", restored._fine)):
            data = payload.get(name) or {}
            flats = np.asarray(data.get("flat") or (), dtype=np.int64).reshape(-1)
            states = np.asarray(data.get("state") or (), dtype=np.int64).reshape(-1)
            counts = np.asarray(data.get("count") or (), dtype=np.int64).reshape(-1)
            if not (flats.size == states.size == counts.size):
                raise ValueError(f"multires {name} layer lists have inconsistent lengths")
            if flats.size:
                if np.any(flats < 0) or np.any(flats >= layer.grid.n):
                    raise ValueError(f"multires {name} layer has flat indices outside the grid")
                if np.any((states != FREE) & (states != SURFACE)):
                    raise ValueError(f"multires {name} layer has invalid states")
                if np.any(counts < 0) or np.any(counts > _UINT16_MAX):
                    raise ValueError(f"multires {name} layer has invalid counts")
                layer.state[flats] = states.astype(np.uint8)
                layer.count[flats] = counts.astype(np.uint16)
        for item in payload.get("allocations") or ():
            key = (
                int(item["ix"]),
                int(item["iy"]),
                int(item["iz"]),
            )
            allocation = str(item["allocation"])
            if allocation not in _ALLOCATION_CODE:
                raise ValueError(f"unknown allocation {allocation!r}")
            record = RegionAllocation(
                ix=key[0],
                iy=key[1],
                iz=key[2],
                bounds_world_m=item.get("bounds_world_m") or restored._region_bounds(key),
                allocation=allocation,
                score=float(item.get("score", 0.0)),
                reason=str(item.get("reason", "")),
                components={
                    str(name): float(value)
                    for name, value in (item.get("components") or {}).items()
                },
                patch_id=item.get("patch_id"),
            )
            flat = int(restored._coarse.grid.flat(np.asarray(key)))
            restored._coarse_alloc_code[flat] = _ALLOCATION_CODE[allocation]
            restored._allocations[key] = record
        for pair in payload.get("cell_patch") or ():
            flat, patch_id = int(pair[0]), str(pair[1])
            if flat < 0 or flat >= restored._coarse.grid.n:
                raise ValueError("cell_patch flat index outside the coarse grid")
            restored._cell_patch[flat] = patch_id
        versions = payload.get("versions") or {}
        restored._versions = {
            "map": int(versions.get("map", 0)),
            "coarse": int(versions.get("coarse", 0)),
            "fine": int(versions.get("fine", 0)),
        }
        restored._seen_versions = {
            int(value) for value in (payload.get("seen_versions") or ())
        }
        restored._n_observations = int(payload.get("n_observations", 0))
        return restored

    def to_npz(self, path) -> str:
        """Write the observed cells as arrays (atomic ``tmp`` + ``replace``)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        try:
            with open(temporary, "wb") as handle:
                np.savez(
                    handle,
                    schema=np.asarray(MULTIRES_SCHEMA_VERSION),
                    episode_id=np.asarray(self._episode_id),
                    config_json=np.asarray(json.dumps(self._config_payload())),
                    versions_json=np.asarray(json.dumps(self._versions)),
                    seen_versions=np.asarray(sorted(self._seen_versions), dtype=np.int64),
                    n_observations=np.asarray(self._n_observations, dtype=np.int64),
                    allocations_json=np.asarray(
                        json.dumps(
                            [self._allocations[key].as_dict() for key in sorted(self._allocations)]
                        )
                    ),
                    cell_patch_keys=np.asarray(
                        sorted(self._cell_patch), dtype=np.int64
                    ),
                    cell_patch_ids=np.asarray(
                        [self._cell_patch[flat] for flat in sorted(self._cell_patch)],
                        dtype=str,
                    ),
                    **self._npz_layer_arrays("coarse", self._coarse),
                    **self._npz_layer_arrays("fine", self._fine),
                )
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        return str(target)

    @staticmethod
    def _npz_layer_arrays(prefix: str, layer: _Layer) -> dict[str, np.ndarray]:
        flat = np.flatnonzero(layer.state != UNKNOWN).astype(np.int64)
        return {
            f"{prefix}_keys": flat,
            f"{prefix}_ijk": layer.grid.ijk_of_flat(flat),
            f"{prefix}_state": layer.state[flat].astype(np.uint8),
            f"{prefix}_counts": layer.count[flat].astype(np.uint16),
        }

    @classmethod
    def from_npz(cls, path) -> "MultiResolutionMap":
        """Load :meth:`to_npz` output; the stored ijk must match the keys."""
        target = Path(path)
        with np.load(target, allow_pickle=False) as data:
            schema = str(data["schema"].item())
            if schema != MULTIRES_SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported npz schema {schema!r}; expected {MULTIRES_SCHEMA_VERSION!r}"
                )
            config = json.loads(str(data["config_json"].item()))
            versions = json.loads(str(data["versions_json"].item()))
            allocations = json.loads(str(data["allocations_json"].item()))
            payload = {
                "schema": schema,
                "episode_id": str(data["episode_id"].item()),
                "config": config,
                "versions": versions,
                "seen_versions": [
                    int(value) for value in np.asarray(data["seen_versions"]).reshape(-1)
                ],
                "n_observations": int(data["n_observations"]),
                "allocations": allocations,
                "cell_patch": [
                    [int(flat), str(patch_id)]
                    for flat, patch_id in zip(
                        np.asarray(data["cell_patch_keys"]).reshape(-1),
                        np.asarray(data["cell_patch_ids"]).reshape(-1),
                    )
                ],
            }
            stored_ijk = {
                name: np.asarray(data[f"{name}_ijk"], dtype=np.int64)
                for name in ("coarse", "fine")
            }
            for name in ("coarse", "fine"):
                payload[name] = {
                    "flat": [
                        int(value)
                        for value in np.asarray(data[f"{name}_keys"]).reshape(-1)
                    ],
                    "state": [
                        int(value)
                        for value in np.asarray(data[f"{name}_state"]).reshape(-1)
                    ],
                    "count": [
                        int(value)
                        for value in np.asarray(data[f"{name}_counts"]).reshape(-1)
                    ],
                }
        restored = cls.restore(payload)
        for name, layer in (("coarse", restored._coarse), ("fine", restored._fine)):
            keys = np.flatnonzero(layer.state != UNKNOWN).astype(np.int64)
            derived = layer.grid.ijk_of_flat(keys)
            if stored_ijk[name].shape != derived.shape or not np.array_equal(
                stored_ijk[name], derived
            ):
                raise ValueError(f"npz {name} ijk does not match its flat keys")
        return restored

    # ----------------------------------------------------------- housekeeping
    def _config_payload(self) -> dict[str, Any]:
        return {
            "coarse_res_m": float(self._coarse_res_m),
            "fine_res_m": float(self._fine_res_m),
            "adaptive": bool(self._adaptive),
            "max_fine_patches": int(self._max_fine_patches),
            "depth_min_m": float(self._depth_min_m),
            "depth_max_m": float(self._depth_max_m),
            "bounds_world_m": [
                [float(value) for value in self._bounds[0]],
                [float(value) for value in self._bounds[1]],
            ],
            "range_origin_m": [float(value) for value in self._range_origin],
        }

    def _region_bounds(self, key) -> tuple:
        ijk = np.asarray(key, dtype=np.int64).reshape(-1)
        low = self._coarse.grid.lo + ijk.astype(np.float64) * self._coarse.grid.res
        high = low + self._coarse.grid.res
        return (
            tuple(float(value) for value in low),
            tuple(float(value) for value in high),
        )

    def _cell_region(self, key) -> CoarseRegion:
        flat = int(self._coarse.grid.flat(np.asarray(key)))
        state = int(self._coarse.state[flat])
        if int(self._coarse_alloc_code[flat]) == _ALLOCATION_CODE[ALLOCATION_FINE]:
            allocation = ALLOCATION_FINE
        elif state == SURFACE:
            allocation = ALLOCATION_COARSE_ONLY
        else:
            allocation = ALLOCATION_NONE
        record = self._allocations.get(tuple(int(v) for v in key))
        return CoarseRegion(
            ix=int(key[0]),
            iy=int(key[1]),
            iz=int(key[2]),
            bounds_world_m=self._region_bounds(key),
            surface_count=int(state == SURFACE),
            free_count=int(state == FREE),
            unknown_count=int(state == UNKNOWN),
            observed_fraction=float(state != UNKNOWN),
            allocation=allocation,
            reason="" if record is None else record.reason,
            n_cells=1,
            score=None if record is None else record.score,
        )

    @staticmethod
    def _slice_for_bounds(grid: WorldGrid, box: np.ndarray):
        """Half-open cell range intersected by ``box``; ``None`` when empty."""
        lo, hi = box[0], box[1]
        if np.any(hi <= grid.lo) or np.any(lo >= grid.hi):
            return None
        q0 = (lo - grid.lo) / grid.res
        q1 = (hi - grid.lo) / grid.res
        start = np.floor(q0 + _EPS).astype(np.int64)
        stop = np.ceil(q1 - _EPS).astype(np.int64)
        start = np.clip(start, 0, grid.dims)
        stop = np.clip(stop, 0, grid.dims)
        if np.any(stop <= start):
            return None
        return start, stop

    def _neighbour_fractions(self, ijk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-region unknown / free fractions over the in-grid 6-neighbours."""
        array = np.asarray(ijk, dtype=np.int64).reshape(-1, 3)
        dims = tuple(int(value) for value in self._coarse.grid.dims)
        state3 = self._coarse.state.reshape(dims)
        count = array.shape[0]
        free = np.zeros(count, dtype=np.float64)
        unknown = np.zeros(count, dtype=np.float64)
        total = np.zeros(count, dtype=np.float64)
        for axis in range(3):
            for step in (-1, 1):
                query = array.copy()
                query[:, axis] += step
                inside = np.all((query >= 0) & (query < np.asarray(dims)), axis=1)
                clipped = np.clip(query, 0, np.asarray(dims) - 1)
                states = state3[clipped[:, 0], clipped[:, 1], clipped[:, 2]]
                total += inside.astype(np.float64)
                free += (inside & (states == FREE)).astype(np.float64)
                unknown += (inside & (states == UNKNOWN)).astype(np.float64)
        denominator = np.maximum(total, 1.0)
        return unknown / denominator, free / denominator

    # ------------------------------------------------------------- candidates
    def _region_entries(self, coarse_cells):
        """Normalise candidate input to ``{key: (patch_id, stats)}``."""
        entries: dict[tuple[int, int, int], tuple[str | None, Any]] = {}
        if coarse_cells is None:
            flats = np.flatnonzero(self._coarse.state == SURFACE)
            for flat in flats.reshape(-1).tolist():
                key = tuple(
                    int(value) for value in self._coarse.grid.ijk_of_flat(int(flat))
                )
                entries[key] = (self._cell_patch.get(int(flat)), None)
            return entries
        if isinstance(coarse_cells, Mapping):
            items: Iterable = coarse_cells.items()
            for raw_key, stats in items:
                key = self._parse_region_key(raw_key)
                patch_id = raw_key if isinstance(raw_key, str) else self._cell_patch.get(
                    int(self._coarse.grid.flat(np.asarray(key)))
                )
                entries[key] = (patch_id, stats)
            return entries
        for raw in coarse_cells:
            key = self._parse_region_key(raw)
            patch_id = raw if isinstance(raw, str) else self._cell_patch.get(
                int(self._coarse.grid.flat(np.asarray(key)))
            )
            entries[key] = (patch_id, None)
        return entries

    def _parse_region_key(self, value) -> tuple[int, int, int]:
        """Parse ``(ix, iy, iz)``, ``"p_ix_iy_iz"``, ``"ix_iy_iz"`` or flat index."""
        dims = np.asarray(self._coarse.grid.dims)
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            key = tuple(
                int(component)
                for component in self._coarse.grid.ijk_of_flat(int(value))
            )
        elif isinstance(value, str):
            text = value[2:] if value.startswith("p_") else value
            parts = text.split("_")
            if len(parts) != 3:
                raise ValueError(f"cannot parse a coarse region key from {value!r}")
            try:
                key = tuple(int(part) for part in parts)
            except ValueError as exc:
                raise ValueError(
                    f"cannot parse a coarse region key from {value!r}"
                ) from exc
        else:
            numeric = np.asarray(value, dtype=np.float64).reshape(-1)
            if numeric.shape != (3,):
                raise ValueError("a region key must have three components")
            if not np.all(np.isfinite(numeric)):
                raise ValueError("region key components must be finite")
            rounded = np.round(numeric)
            if not np.array_equal(numeric, rounded):
                raise ValueError("region key components must be integers")
            key = tuple(int(component) for component in rounded)
        if len(key) != 3 or any(
            component < 0 or component >= int(dims[axis])
            for axis, component in enumerate(key)
        ):
            raise ValueError(f"region key {key!r} is outside the coarse grid")
        return key  # type: ignore[return-value]

    def _resolve_prior(self, value, key, patch_id, flat: int):
        """Resolve a scalar or per-region prior mapping for one region."""
        if value is None:
            return None
        if isinstance(value, Mapping):
            candidates = (
                key,
                patch_id,
                int(flat),
                f"p_{key[0]}_{key[1]}_{key[2]}",
            )
            for candidate in candidates:
                if candidate is None:
                    continue
                try:
                    if candidate in value:
                        item = value[candidate]
                        return None if item is None else float(item)
                except TypeError:
                    continue
            return None
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "complexity/boundary_fraction must be a number or a mapping"
            ) from exc

    @staticmethod
    def _stat_prior(stats, names: Sequence[str]):
        """Extract the first present prior from a mapping/object stats record."""
        if stats is None:
            return None
        if isinstance(stats, Mapping):
            for name in names:
                item = stats.get(name)
                if item is not None:
                    try:
                        return float(item)
                    except (TypeError, ValueError):
                        continue
            return None
        for name in names:
            item = getattr(stats, name, None)
            if item is not None:
                try:
                    return float(item)
                except (TypeError, ValueError):
                    continue
        return None


__all__ = ["MultiResolutionMap"]
