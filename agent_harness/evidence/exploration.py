"""Exploration evidence: surface frontiers, free/unknown frontiers and view directions.

Purpose
-------
Given the current three-state map (``UNKNOWN`` / ``FREE`` / ``SURFACE``) and the
world-aligned surface patch index, this module answers three questions for the
Global Viewpoint layer and the VLM context:

1. **Which known surface is still not done?**  Per-patch ``undone_fraction`` and
   the maps' undone ``SURFACE`` voxels, clustered into world-aligned frontier
   bins.
2. **Where is the boundary of free space against unknown space?**  ``FREE``
   voxels with at least ``min_free_neighbours`` 6-neighbour ``UNKNOWN`` voxels,
   clustered the same way.
3. **Which of the 26 recording directions has never seen a surface voxel?**
   ``26 - popcount(OR of the patch's dirs bits)`` per patch and a 26-entry
   direction histogram over the whole map.

Two non-negotiable rules are enforced here:

* **Unknown space is not object surface.**  ``UNKNOWN`` voxels never enter
  ``surface_frontiers``, ``surface_voxels`` or the surface-gain prediction.  A
  free/unknown boundary is reported separately, with ``kind="free_unknown"``.
* **Surface gain is not re-scored here.**  The predicted surface gain of a
  candidate camera is the existing M2-B function
  :func:`m2b.nbv.scoring.score_views`, called read-only.  Its documented meaning
  is "number of currently frontier ``SURFACE`` voxels that would become done"
  (frustum + depth window + direction completion + incidence + map occlusion).
  No new scoring algorithm is introduced in this module.

Patch-index interface
---------------------
``patch_index`` is duck-typed against
:class:`agent_harness.evidence.patches.SurfacePatchIndex`:

* ``records() -> tuple[PatchRecord, ...]`` sorted by patch id;
* ``patch_ids`` -> sorted tuple of ids (ordinals index into it);
* ``voxel_patch_ordinals() -> int32[n]`` (``-1`` = not indexed);
* ``patch_size_m`` / ``origin_world_m`` (used only for a fallback when a voxel
  joined the map after the last index update).

The index is monotone: surfacing voxels are never removed.  This module
therefore always re-filters membership against the live ``state == SURFACE``
mask, and a ``SURFACE`` voxel that the index does not know is simply left
unassigned (it still counts in map-level aggregates but cannot join a patch).

Aggregate/bin consistency
-------------------------
``max_frontiers`` caps only the **reported** bin list: clusters are ranked by
``(count desc, frontier_id asc)`` and the largest ``max_frontiers`` are returned.
Aggregates such as ``surface_frontier_voxels`` always count every voxel in the
map, so the sum of reported bin counts can be smaller than the aggregate.  This
is deliberate: caps must never change a measured total, and the aggregate is the
quantity a report should quote.  ``free_unknown_frontier_voxels`` follows the
same rule.

Availability
------------
An honest "cannot measure" is a ``MetricValue`` with ``availability=UNAVAILABLE``
and a reason (``no_surface_voxels``, ``direction_mask_unavailable``,
``patch_index_unavailable``); it is never a zero that looks like a measurement.
Candidate gains that cannot be computed become ``CandidatePotential(available=False)``
entries, never silent zeros.

Read-only: this module never writes to the map, never reads ground truth, and
never imports Isaac Sim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from m2b.mapping.voxel_map import DIR26, FREE, SURFACE, UNKNOWN

from .contracts import (
    Availability,
    CandidatePotential,
    DirectionBin,
    FrontierBin,
    MetricValue,
    PROVENANCE,
    UNIT_COUNT,
    UNIT_RATIO,
    count_metric,
    ratio_metric,
)

#: Weight of a predicted free/unknown boundary voxel relative to one predicted
#: surface voxel.  Surface completion is the primary scanning objective; reducing
#: unknown space is a secondary objective that should break ties but never
#: outvote a surface-completion gain.  Weighting one boundary voxel at 0.5 means
#: two new boundary voxels are worth one newly-completed surface voxel.  This is
#: a fixed contract constant, not a tunable -- a caller who wants another policy
#: should read the two fields and combine them itself.
FREE_UNKNOWN_GAIN_WEIGHT = 0.5

#: At most this many patch ids are attached to one direction bin / candidate.
_PATCH_LIMIT = 8

#: Free/unknown bins are annotated with surface patches within this many
#: frontier-bin cells (Chebyshev distance) of the bin centre.
_PATCH_NEIGHBOURHOOD_CELLS = 2

#: 16-bit popcount table for the 26-bit direction masks (same layout as
#: ``m2b.mapping.voxel_map``'s uint32 masks; kept local to avoid importing a
#: private helper).
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


# ---------------------------------------------------------------------------
# contracts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics with an explicit image size.

    ``fy`` is the vertical focal length in pixels; ``fov_deg`` is the vertical
    field of view derived from it, which is exactly the parameter
    :func:`m2b.nbv.scoring.score_views` accepts.  Pixel coordinates are integer
    centres (``cx=(width-1)/2`` for a centred principal point), the convention
    used by :class:`rgbd_recon.types.CameraIntrinsics`.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        for name in ("fx", "fy", "cx", "cy"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("fx and fy must be positive")
        for name in ("width", "height"):
            value = getattr(self, name)
            if int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))

    @property
    def fov_deg(self) -> float:
        """Vertical field of view in degrees: ``2 * atan(height / (2 * fy))``."""
        return float(math.degrees(2.0 * math.atan(self.height / (2.0 * self.fy))))

    @property
    def K(self) -> np.ndarray:
        """The ``3x3`` pinhole matrix ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class ExplorationConfig:
    """Bounded-output knobs; every length is in metres / cells / items.

    ``frontier_bin_size_m`` is the edge of the world-aligned frontier cell.
    ``max_frontiers`` caps the reported bins, not the aggregates (see the module
    docstring).  ``candidate_max_cells`` bounds both the existing NBV scorer's
    occlusion sampling and this module's deterministic free-boundary subsample.
    ``direction_top_k`` caps the reported direction histogram (at most 26).
    ``min_free_neighbours`` is the number of 6-neighbour ``UNKNOWN`` voxels a
    ``FREE`` voxel needs to be a free/unknown boundary; ``0`` means every
    ``FREE`` voxel qualifies.
    """

    frontier_bin_size_m: float = 0.30
    max_frontiers: int = 64
    candidate_max_cells: int = 4096
    direction_top_k: int = 26
    min_free_neighbours: int = 1

    def __post_init__(self) -> None:
        size = float(self.frontier_bin_size_m)
        if not math.isfinite(size) or size <= 0.0:
            raise ValueError("frontier_bin_size_m must be finite and > 0")
        if int(self.max_frontiers) < 0:
            raise ValueError("max_frontiers must be >= 0")
        if int(self.candidate_max_cells) < 1:
            raise ValueError("candidate_max_cells must be >= 1")
        if not 0 <= int(self.direction_top_k) <= 26:
            raise ValueError("direction_top_k must lie in [0, 26]")
        if not 0 <= int(self.min_free_neighbours) <= 6:
            raise ValueError("min_free_neighbours must lie in [0, 6]")
        object.__setattr__(self, "frontier_bin_size_m", size)
        object.__setattr__(self, "max_frontiers", int(self.max_frontiers))
        object.__setattr__(self, "candidate_max_cells", int(self.candidate_max_cells))
        object.__setattr__(self, "direction_top_k", int(self.direction_top_k))
        object.__setattr__(self, "min_free_neighbours", int(self.min_free_neighbours))


@dataclass
class ExplorationResult:
    """Exploration evidence for exactly one map version (read-only inputs).

    ``patches`` keys are patch ids; each value holds the three per-patch
    metrics with the exact names ``undone_fraction``,
    ``surface_frontier_voxels`` and ``unexplored_directions``.  ``unavailable``
    lists the aggregate metric names that could not be computed, sorted.
    """

    patches: dict[str, dict[str, MetricValue]]
    aggregates: dict[str, MetricValue]
    surface_frontiers: tuple[FrontierBin, ...]
    unknown_frontiers: tuple[FrontierBin, ...]
    unexplored_view_directions: tuple[DirectionBin, ...]
    candidate_potentials: tuple[CandidatePotential, ...]
    unavailable: tuple[str, ...]


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------
def _popcount_u32(bits: np.ndarray) -> np.ndarray:
    """Number of set bits in each ``uint32`` mask."""
    b = np.asarray(bits, dtype=np.uint32)
    return (
        _POP16[b & np.uint32(0xFFFF)].astype(np.uint16)
        + _POP16[(b >> np.uint32(16)) & np.uint32(0xFFFF)].astype(np.uint16)
    ).astype(np.int64)


def _flat_to_ijk(flat: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Flat voxel indices -> integer voxel coordinates (map raster order)."""
    flat = np.asarray(flat, dtype=np.int64)
    ny, nz = int(dims[1]), int(dims[2])
    iz = flat % nz
    rem = flat // nz
    return np.stack((rem // ny, rem % ny, iz), axis=-1)


def _bounded_count_metric(
    name: str,
    value: float | None,
    provenance: str,
    *,
    maximum: float,
    sample_count: int = 0,
    inputs: Sequence[str] = (),
    reason: str = "not_computed",
) -> MetricValue:
    """A count metric with an inclusive upper bound (e.g. 0..26 directions)."""
    if value is None:
        return MetricValue(
            name=name,
            value=None,
            unit=UNIT_COUNT,
            valid_range=(0.0, float(maximum)),
            availability=Availability.UNAVAILABLE,
            provenance=provenance,
            unavailable_reason=reason,
            sample_count=sample_count,
            inputs=tuple(inputs),
        )
    return MetricValue(
        name=name,
        value=float(value),
        unit=UNIT_COUNT,
        valid_range=(0.0, float(maximum)),
        availability=Availability.AVAILABLE,
        provenance=provenance,
        sample_count=sample_count,
        inputs=tuple(inputs),
    )


def _free_unknown_boundary(
    state: np.ndarray, dims: np.ndarray, min_free_neighbours: int
) -> tuple[np.ndarray, int]:
    """Flat indices of ``FREE`` voxels touching >= N ``UNKNOWN`` 6-neighbours.

    Vectorised reshape + slicing; no ``scipy.ndimage`` dependency.  Only
    ``FREE`` voxels qualify -- an ``UNKNOWN`` voxel is not a frontier and an
    isolated ``SURFACE`` voxel with ``UNKNOWN`` neighbours is not one either.
    """
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    grid = np.asarray(state, dtype=np.uint8).reshape(nx, ny, nz)
    unknown = (grid == UNKNOWN).astype(np.uint8)
    free = grid == FREE
    counts = np.zeros((nx, ny, nz), dtype=np.uint8)
    if nx > 1:
        counts[1:, :, :] += unknown[:-1, :, :]
        counts[:-1, :, :] += unknown[1:, :, :]
    if ny > 1:
        counts[:, 1:, :] += unknown[:, :-1, :]
        counts[:, :-1, :] += unknown[:, 1:, :]
    if nz > 1:
        counts[:, :, 1:] += unknown[:, :, :-1]
        counts[:, :, :-1] += unknown[:, :, 1:]
    qualifying = free & (counts >= np.uint8(int(min_free_neighbours)))
    return np.flatnonzero(qualifying.reshape(-1)), int(np.count_nonzero(qualifying))


def _cluster_bins(
    centres: np.ndarray, bin_size_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """World-aligned clustering of voxel centres.

    Returns ``(unique_ijk, inverse, counts, centroids)`` with ``unique_ijk``
    sorted lexicographically (deterministic).  A bin is a cube with edges on the
    world-origin-aligned grid ``floor(p / bin_size_m)``.
    """
    ijk = np.floor(np.asarray(centres, dtype=np.float64) / float(bin_size_m)).astype(np.int64)
    uniq, inverse = np.unique(ijk, axis=0, return_inverse=True)
    inverse = np.asarray(inverse, dtype=np.int64).reshape(-1)
    counts = np.bincount(inverse, minlength=uniq.shape[0]).astype(np.int64)
    sums = np.stack(
        [np.bincount(inverse, weights=centres[:, axis], minlength=uniq.shape[0]) for axis in range(3)],
        axis=1,
    )
    centroids = sums / np.maximum(counts[:, None], 1)
    return uniq, inverse, counts, centroids


def _unique_pairs(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Unique ``(first, second)`` rows, sorted lexicographically."""
    first = np.asarray(first, dtype=np.int64).reshape(-1)
    second = np.asarray(second, dtype=np.int64).reshape(-1)
    if first.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.stack((first, second), axis=1), axis=0)


def _slice_pairs(pairs: np.ndarray, key: int) -> np.ndarray:
    """Second-column values whose first column equals ``key`` (pairs sorted)."""
    if pairs.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    lo = int(np.searchsorted(pairs[:, 0], key, side="left"))
    hi = int(np.searchsorted(pairs[:, 0], key, side="right"))
    return pairs[lo:hi, 1]


def _bin_id(prefix: str, row: np.ndarray) -> str:
    return f"{prefix}_{int(row[0])}_{int(row[1])}_{int(row[2])}"


# ---------------------------------------------------------------------------
# patch membership
# ---------------------------------------------------------------------------
def _patch_records(patch_index) -> tuple[Any, ...]:
    """Fetch patch records from the index (method, attribute or plain sequence)."""
    if patch_index is None:
        return ()
    records = getattr(patch_index, "records", None)
    if callable(records):
        return tuple(records())
    if records is not None:
        return tuple(records)
    if isinstance(patch_index, (tuple, list)):
        return tuple(patch_index)
    return ()


def _patch_codes(
    target_map,
    patch_index,
    surface_flat: np.ndarray,
    dims: np.ndarray,
) -> tuple[tuple[Any, ...], tuple[str, ...], np.ndarray]:
    """Per-surface-voxel patch code (position in ``records``) or ``-1``.

    The primary path is the index's vectorised ``voxel_patch_ordinals()``.
    A voxel that the (monotone) index does not know -- because it joined the map
    after the last ``update()`` -- is left unassigned; the cell fallback recovers
    it when its patch cell already exists in the index, which also keeps
    hand-edited test maps honest.
    """
    records = _patch_records(patch_index)
    record_ids = tuple(str(getattr(record, "patch_id", record)) for record in records)
    if patch_index is None or not record_ids:
        return records, record_ids, np.full(surface_flat.size, -1, dtype=np.int64)
    id_to_code = {patch_id: code for code, patch_id in enumerate(record_ids)}
    codes = np.full(surface_flat.size, -1, dtype=np.int64)

    ordinals_fn = getattr(patch_index, "voxel_patch_ordinals", None)
    patch_ids_attr = getattr(patch_index, "patch_ids", None)
    if callable(ordinals_fn) and patch_ids_attr is not None:
        ordinals = np.asarray(ordinals_fn())
        if ordinals.shape == (int(target_map.n),):
            selected = ordinals[surface_flat].astype(np.int64)
            valid = selected >= 0
            patch_id_order = tuple(str(item) for item in patch_ids_attr)
            if patch_id_order:
                ordinal_to_code = np.array(
                    [id_to_code.get(patch_id, -1) for patch_id in patch_id_order], dtype=np.int64
                )
                if valid.any():
                    ordinal_values = selected[valid]
                    in_range = ordinal_values < ordinal_to_code.size
                    mapped = np.full(ordinal_values.size, -1, dtype=np.int64)
                    if in_range.any():
                        mapped[in_range] = ordinal_to_code[ordinal_values[in_range]]
                    codes[valid] = mapped

    missing_index = np.flatnonzero(codes < 0)
    if missing_index.size:
        size = getattr(patch_index, "patch_size_m", None)
        origin = getattr(patch_index, "origin_world_m", None)
        if size is not None and origin is not None and float(size) > 0.0:
            cell_to_code: dict[tuple[int, int, int], int] = {}
            for code, record in enumerate(records):
                cell = getattr(record, "cell", None)
                if cell is not None and len(cell) == 3:
                    cell_to_code[(int(cell[0]), int(cell[1]), int(cell[2]))] = code
            if cell_to_code:
                points = np.asarray(target_map._centres(surface_flat[missing_index]), dtype=np.float64)
                cells = np.floor(
                    (points - np.asarray(origin, dtype=np.float64)) / float(size)
                ).astype(np.int64)
                for offset, cell in enumerate(cells):
                    codes[missing_index[offset]] = cell_to_code.get(
                        (int(cell[0]), int(cell[1]), int(cell[2])), -1
                    )
    return records, record_ids, codes


# ---------------------------------------------------------------------------
# per-patch and aggregate metrics
# ---------------------------------------------------------------------------
def _patch_metrics(
    records: tuple[Any, ...],
    record_ids: tuple[str, ...],
    codes: np.ndarray,
    surface_flat: np.ndarray,
    undone: np.ndarray,
    dirs: np.ndarray | None,
) -> tuple[dict[str, dict[str, MetricValue]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-patch metrics plus reusable per-record arrays.

    Returns ``(patches, surface_counts, undone_counts, undone_values,
    unexplored_values)`` where ``undone_values`` / ``unexplored_values`` are
    ``NaN`` for patches without surface voxels.
    """
    n_records = len(records)
    patches: dict[str, dict[str, MetricValue]] = {}
    if n_records == 0:
        empty = np.zeros(0, dtype=np.int64)
        return patches, empty, empty, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    valid_members = codes >= 0
    surface_counts = np.bincount(codes[valid_members], minlength=n_records).astype(np.int64)
    undone_counts = np.bincount(codes[valid_members & undone], minlength=n_records).astype(np.int64)
    undone_values = np.full(n_records, np.nan, dtype=np.float64)
    unexplored_values = np.full(n_records, np.nan, dtype=np.float64)

    or_bits = np.zeros(n_records, dtype=np.uint32)
    if dirs is not None and surface_flat.size:
        bits = np.asarray(dirs[surface_flat], dtype=np.uint32)
        present = surface_counts > 0
        if present.any():
            order = np.argsort(codes[valid_members], kind="stable")
            codes_sorted = codes[valid_members][order]
            bits_sorted = bits[valid_members][order]
            starts = np.searchsorted(codes_sorted, np.flatnonzero(present), side="left")
            or_bits[present] = np.bitwise_or.reduceat(bits_sorted, starts)

    for code, record in enumerate(records):
        patch_id = record_ids[code]
        count = int(surface_counts[code])
        undone_count = int(undone_counts[code])
        metrics: dict[str, MetricValue] = {}
        if count == 0:
            metrics["undone_fraction"] = ratio_metric(
                "undone_fraction",
                None,
                PROVENANCE["undone_fraction"],
                reason="no_surface_voxels",
                inputs=(f"patch:{patch_id}",),
            )
            metrics["surface_frontier_voxels"] = count_metric(
                "surface_frontier_voxels",
                0.0,
                PROVENANCE["surface_frontier"],
                sample_count=0,
                inputs=(f"patch:{patch_id}",),
            )
            metrics["unexplored_directions"] = _bounded_count_metric(
                "unexplored_directions",
                None,
                PROVENANCE["unexplored_directions"],
                maximum=26,
                reason="direction_mask_unavailable" if dirs is None else "no_surface_voxels",
                inputs=(f"patch:{patch_id}",),
            )
        else:
            fraction = float(undone_count) / float(count)
            undone_values[code] = fraction
            metrics["undone_fraction"] = ratio_metric(
                "undone_fraction",
                fraction,
                PROVENANCE["undone_fraction"],
                sample_count=count,
                inputs=(f"patch:{patch_id}", "voxel_map.done"),
            )
            metrics["surface_frontier_voxels"] = count_metric(
                "surface_frontier_voxels",
                float(undone_count),
                PROVENANCE["surface_frontier"],
                sample_count=count,
                inputs=(f"patch:{patch_id}", "voxel_map.done"),
            )
            if dirs is None:
                metrics["unexplored_directions"] = _bounded_count_metric(
                    "unexplored_directions",
                    None,
                    PROVENANCE["unexplored_directions"],
                    maximum=26,
                    reason="direction_mask_unavailable",
                    sample_count=count,
                    inputs=(f"patch:{patch_id}",),
                )
            else:
                unexplored = 26 - int(or_bits[code]).bit_count()
                unexplored_values[code] = float(unexplored)
                metrics["unexplored_directions"] = _bounded_count_metric(
                    "unexplored_directions",
                    float(unexplored),
                    PROVENANCE["unexplored_directions"],
                    maximum=26,
                    sample_count=count,
                    inputs=(f"patch:{patch_id}", "voxel_map.dirs"),
                )
        patches[patch_id] = metrics
    return patches, surface_counts, undone_counts, undone_values, unexplored_values


def _aggregate_metrics(
    *,
    state: np.ndarray,
    surface_flat: np.ndarray,
    undone: np.ndarray,
    dirs: np.ndarray | None,
    free_unknown_count: int,
    surface_counts: np.ndarray,
    undone_counts: np.ndarray,
    unexplored_values: np.ndarray,
) -> dict[str, MetricValue]:
    """Scene-level aggregates; ratios that need absent input are UNAVAILABLE."""
    n_surface = int(surface_flat.size)
    undone_total = int(np.count_nonzero(undone))
    n_free = int(np.count_nonzero(state == FREE))
    aggregates: dict[str, MetricValue] = {}

    aggregates["surface_frontier_voxels"] = count_metric(
        "surface_frontier_voxels",
        float(undone_total),
        PROVENANCE["surface_frontier"],
        sample_count=n_surface,
        inputs=("voxel_map.state", "voxel_map.done"),
    )
    aggregates["free_unknown_frontier_voxels"] = count_metric(
        "free_unknown_frontier_voxels",
        float(free_unknown_count),
        PROVENANCE["free_unknown_frontier"],
        sample_count=n_free,
        inputs=("voxel_map.state",),
    )
    aggregates["undone_surface_fraction"] = ratio_metric(
        "undone_surface_fraction",
        (float(undone_total) / float(n_surface)) if n_surface else None,
        PROVENANCE["undone_fraction"],
        sample_count=n_surface,
        inputs=("voxel_map.state", "voxel_map.done"),
        reason="no_surface_voxels",
    )

    if dirs is None:
        aggregates["unexplored_direction_fraction"] = ratio_metric(
            "unexplored_direction_fraction",
            None,
            PROVENANCE["unexplored_directions"],
            sample_count=n_surface,
            reason="direction_mask_unavailable",
            inputs=("voxel_map.dirs",),
        )
    elif n_surface == 0:
        aggregates["unexplored_direction_fraction"] = ratio_metric(
            "unexplored_direction_fraction",
            None,
            PROVENANCE["unexplored_directions"],
            sample_count=0,
            reason="no_surface_voxels",
            inputs=("voxel_map.dirs",),
        )
    else:
        uncovered = 26 - _popcount_u32(dirs[surface_flat])
        value = float(np.mean(uncovered / 26.0))
        aggregates["unexplored_direction_fraction"] = ratio_metric(
            "unexplored_direction_fraction",
            value,
            PROVENANCE["unexplored_directions"],
            sample_count=n_surface,
            inputs=("voxel_map.dirs",),
        )

    present = surface_counts > 0
    if dirs is None:
        aggregates["fully_explored_patch_fraction"] = ratio_metric(
            "fully_explored_patch_fraction",
            None,
            PROVENANCE["aggregate"],
            reason="direction_mask_unavailable",
            inputs=("map.dirs",),
        )
    elif n_surface == 0:
        aggregates["fully_explored_patch_fraction"] = ratio_metric(
            "fully_explored_patch_fraction",
            None,
            PROVENANCE["aggregate"],
            reason="no_surface_voxels",
            inputs=("patch.undone_fraction", "patch.unexplored_directions"),
        )
    elif not bool(present.any()):
        aggregates["fully_explored_patch_fraction"] = ratio_metric(
            "fully_explored_patch_fraction",
            None,
            PROVENANCE["aggregate"],
            reason="patch_index_unavailable",
            inputs=("patch.undone_fraction", "patch.unexplored_directions"),
        )
    else:
        denominator = int(np.count_nonzero(present))
        fully = int(
            np.count_nonzero(present & (undone_counts == 0) & (unexplored_values == 0.0))
        )
        aggregates["fully_explored_patch_fraction"] = ratio_metric(
            "fully_explored_patch_fraction",
            float(fully) / float(denominator),
            PROVENANCE["aggregate"],
            sample_count=denominator,
            inputs=("patch.undone_fraction", "patch.unexplored_directions"),
        )

    aggregates["free_voxels"] = count_metric(
        "free_voxels",
        float(n_free),
        PROVENANCE["aggregate"],
        sample_count=int(state.size),
        inputs=("voxel_map.state",),
    )
    aggregates["surface_voxels"] = count_metric(
        "surface_voxels",
        float(n_surface),
        PROVENANCE["aggregate"],
        sample_count=int(state.size),
        inputs=("voxel_map.state",),
    )
    return aggregates


# ---------------------------------------------------------------------------
# frontier bins
# ---------------------------------------------------------------------------
def _surface_frontiers(
    *,
    target_map,
    undone_flat: np.ndarray,
    codes: np.ndarray,
    undone: np.ndarray,
    undone_values: np.ndarray,
    record_ids: tuple[str, ...],
    config: ExplorationConfig,
) -> tuple[FrontierBin, ...]:
    """Cluster undone ``SURFACE`` voxels; annotate only the reported bins."""
    total = int(undone_flat.size)
    if total == 0:
        return ()
    centres = np.asarray(target_map._centres(undone_flat), dtype=np.float64)
    uniq, inverse, counts, centroids = _cluster_bins(centres, config.frontier_bin_size_m)
    codes_undone = codes[undone]
    valid = codes_undone >= 0
    pairs = _unique_pairs(inverse[valid], codes_undone[valid])

    def _identifier(bin_index: int) -> str:
        return _bin_id("sf", uniq[bin_index])

    ranked = sorted(range(uniq.shape[0]), key=lambda b: (-int(counts[b]), _identifier(b)))
    kept = ranked[: config.max_frontiers]
    bins: list[FrontierBin] = []
    for bin_index in kept:
        bin_codes = _slice_pairs(pairs, bin_index)
        patch_ids = tuple(record_ids[int(code)] for code in bin_codes)
        if bin_codes.size:
            mean_fraction = float(np.mean(undone_values[bin_codes]))
        else:
            mean_fraction = None
        bins.append(
            FrontierBin(
                frontier_id=_identifier(bin_index),
                kind="surface",
                centroid_world_m=tuple(float(v) for v in centroids[bin_index]),
                count=int(counts[bin_index]),
                patch_ids=patch_ids,
                mean_undone_fraction=mean_fraction,
            )
        )
    return tuple(bins)


def _free_unknown_frontiers(
    *,
    target_map,
    free_unknown_flat: np.ndarray,
    surface_flat: np.ndarray,
    codes: np.ndarray,
    record_ids: tuple[str, ...],
    config: ExplorationConfig,
) -> tuple[FrontierBin, ...]:
    """Cluster free/unknown boundary voxels and attach nearby surface patches."""
    if free_unknown_flat.size == 0:
        return ()
    centres = np.asarray(target_map._centres(free_unknown_flat), dtype=np.float64)
    uniq, _inverse, counts, centroids = _cluster_bins(centres, config.frontier_bin_size_m)

    # Spatial hash: surface frontier-bin cell -> patch codes that have a surface
    # voxel in that cell.  Lookups below use Chebyshev distance <= 2 cells.
    lookup: dict[tuple[int, int, int], list[int]] = {}
    if surface_flat.size:
        surface_centres = np.asarray(target_map._centres(surface_flat), dtype=np.float64)
        surface_cells = np.floor(surface_centres / config.frontier_bin_size_m).astype(np.int64)
        unique_cells, cell_inverse = np.unique(surface_cells, axis=0, return_inverse=True)
        cell_inverse = np.asarray(cell_inverse, dtype=np.int64).reshape(-1)
        valid = codes >= 0
        pairs = _unique_pairs(cell_inverse[valid], codes[valid])
        starts = np.flatnonzero(np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]) if pairs.size else np.zeros(0, dtype=np.int64)
        stops = np.r_[starts[1:], pairs.shape[0]] if pairs.size else np.zeros(0, dtype=np.int64)
        for start, stop in zip(starts, stops):
            cell = unique_cells[int(pairs[int(start), 0])]
            lookup[(int(cell[0]), int(cell[1]), int(cell[2]))] = [
                int(code) for code in pairs[int(start) : int(stop), 1]
            ]

    def _identifier(bin_index: int) -> str:
        return _bin_id("fu", uniq[bin_index])

    ranked = sorted(range(uniq.shape[0]), key=lambda b: (-int(counts[b]), _identifier(b)))
    kept = ranked[: config.max_frontiers]
    bins: list[FrontierBin] = []
    radius = int(_PATCH_NEIGHBOURHOOD_CELLS)
    for bin_index in kept:
        base = uniq[bin_index]
        found: set[int] = set()
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    nearby = lookup.get((int(base[0]) + dx, int(base[1]) + dy, int(base[2]) + dz))
                    if nearby:
                        found.update(nearby)
        patch_ids = tuple(record_ids[code] for code in sorted(found))
        bins.append(
            FrontierBin(
                frontier_id=_identifier(bin_index),
                kind="free_unknown",
                centroid_world_m=tuple(float(v) for v in centroids[bin_index]),
                count=int(counts[bin_index]),
                patch_ids=patch_ids,
                mean_undone_fraction=None,
            )
        )
    return tuple(bins)


def _direction_bins(
    *,
    surface_flat: np.ndarray,
    codes: np.ndarray,
    dirs: np.ndarray | None,
    record_ids: tuple[str, ...],
    config: ExplorationConfig,
) -> tuple[DirectionBin, ...]:
    """One ``DirectionBin`` per recording direction (count desc, index asc)."""
    if dirs is None or surface_flat.size == 0:
        return ()
    bits = np.asarray(dirs[surface_flat], dtype=np.uint32)
    valid = codes >= 0
    n_records = len(record_ids)
    bins: list[DirectionBin] = []
    for direction_index in range(26):
        bit_unset = ((bits >> np.uint32(direction_index)) & np.uint32(1)) == 0
        uncovered = int(np.count_nonzero(bit_unset))
        if n_records and valid.any():
            per_patch = np.bincount(
                codes[valid & bit_unset], minlength=n_records
            ).astype(np.int64)
        else:
            per_patch = np.zeros(n_records, dtype=np.int64)
        order = sorted(
            (code for code in np.flatnonzero(per_patch) if per_patch[code] > 0),
            key=lambda code: (-int(per_patch[code]), record_ids[int(code)]),
        )
        patch_ids = tuple(record_ids[int(code)] for code in order[: _PATCH_LIMIT])
        bins.append(
            DirectionBin(
                direction_index=direction_index,
                direction=tuple(float(v) for v in DIR26[direction_index]),
                surface_voxels_uncovered=uncovered,
                patch_ids=patch_ids,
            )
        )
    bins.sort(key=lambda item: (-item.surface_voxels_uncovered, item.direction_index))
    return tuple(bins[: config.direction_top_k])


# ---------------------------------------------------------------------------
# candidate potentials
# ---------------------------------------------------------------------------
def _as_candidate_poses(value) -> np.ndarray:
    poses = np.asarray(value, dtype=np.float64)
    if poses.ndim == 2:
        poses = poses[None, ...]
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("candidate_poses_world_optical must be (K, 4, 4) or (4, 4)")
    if poses.shape[0] and not np.all(np.isfinite(poses)):
        raise ValueError("candidate_poses_world_optical contains non-finite values")
    return poses


def _frustum_mask(points: np.ndarray, pose: np.ndarray, intrinsics: Intrinsics) -> np.ndarray:
    """Geometric frustum test: positive optical depth + image bounds.

    No occlusion or incidence test is applied here: this is a *visibility*
    count for free/unknown boundary voxels, not the NBV surface score.  It
    therefore over-counts voxels behind already mapped surfaces; that limitation
    is part of the contract of ``predicted_free_unknown_gain``.
    """
    rotation = pose[:3, :3]
    eye = pose[:3, 3]
    camera = (np.asarray(points, dtype=np.float64) - eye) @ rotation
    z = camera[:, 2]
    positive = z > 0.0
    safe_z = np.where(positive, z, 1.0)
    u = intrinsics.fx * camera[:, 0] / safe_z + intrinsics.cx
    v = intrinsics.fy * camera[:, 1] / safe_z + intrinsics.cy
    return (
        positive
        & (u >= 0.0)
        & (u < float(intrinsics.width))
        & (v >= 0.0)
        & (v < float(intrinsics.height))
    )


def _candidate_potentials(
    *,
    target_map,
    poses: np.ndarray,
    intrinsics: Intrinsics,
    config: ExplorationConfig,
    surface_frontiers: tuple[FrontierBin, ...],
    undone_flat: np.ndarray,
    codes: np.ndarray,
    undone: np.ndarray,
    record_ids: tuple[str, ...],
    free_unknown_flat: np.ndarray,
) -> tuple[CandidatePotential, ...]:
    """Predicted gains per candidate; reuses :func:`m2b.nbv.scoring.score_views`."""
    if poses.shape[0] == 0:
        return ()
    pose_tuples = tuple(tuple(tuple(float(v) for v in row) for row in pose) for pose in poses)

    # Surface gain: the existing M2-B scorer, imported lazily so a plain
    # evidence-only deployment never imports the NBV package.
    try:
        from m2b.nbv.scoring import score_views

        surface_gains = np.asarray(
            score_views(
                target_map,
                poses,
                intrinsics.fov_deg,
                intrinsics.width,
                intrinsics.height,
                max_cells=config.candidate_max_cells,
            ),
            dtype=np.float64,
        )
    except Exception as exc:  # noqa: BLE001 - contract: degrade, do not crash
        reason = f"score_views_failed:{type(exc).__name__}:{str(exc)[:160]}"
        return tuple(
            CandidatePotential(
                candidate_id=f"cand_{index:03d}",
                camera_pose_world_optical=pose_tuples[index],
                predicted_surface_gain=0,
                predicted_free_unknown_gain=0,
                predicted_total_gain=0.0,
                available=False,
                unavailable_reason=reason,
            )
            for index in range(poses.shape[0])
        )
    if surface_gains.shape != (poses.shape[0],):
        raise ValueError("score_views returned a score array of unexpected shape")

    # Free/unknown gain: deterministic subsample of the boundary voxels, then a
    # frustum-only visibility count (documented limitation: no occlusion test).
    if free_unknown_flat.size:
        free_centres = np.asarray(target_map._centres(free_unknown_flat), dtype=np.float64)
    else:
        free_centres = np.zeros((0, 3), dtype=np.float64)
    if free_centres.shape[0] > config.candidate_max_cells:
        keep = np.unique(
            np.round(np.linspace(0, free_centres.shape[0] - 1, config.candidate_max_cells)).astype(np.int64)
        )
        free_centres = free_centres[keep]

    # Visible-frontier bookkeeping (patch ids by frontier count in the frustum).
    if undone_flat.size:
        frontier_centres = np.asarray(target_map._centres(undone_flat), dtype=np.float64)
        frontier_codes = codes[undone]
    else:
        frontier_centres = np.zeros((0, 3), dtype=np.float64)
        frontier_codes = np.zeros(0, dtype=np.int64)
    frontier_bin_centres = (
        np.asarray([bin_.centroid_world_m for bin_ in surface_frontiers], dtype=np.float64)
        if surface_frontiers
        else np.zeros((0, 3), dtype=np.float64)
    )
    frontier_bin_ids = tuple(bin_.frontier_id for bin_ in surface_frontiers)

    potentials: list[CandidatePotential] = []
    for index, pose in enumerate(poses):
        visible = _frustum_mask(free_centres, pose, intrinsics) if free_centres.size else np.zeros(0, dtype=bool)
        free_gain = int(np.count_nonzero(visible))

        if frontier_centres.size:
            frontier_visible = _frustum_mask(frontier_centres, pose, intrinsics)
            usable = frontier_visible & (frontier_codes >= 0)
            per_patch = np.bincount(
                frontier_codes[usable], minlength=len(record_ids)
            ).astype(np.int64)
            order = sorted(
                (code for code in np.flatnonzero(per_patch) if per_patch[code] > 0),
                key=lambda code: (-int(per_patch[code]), record_ids[int(code)]),
            )
            candidate_patch_ids = tuple(record_ids[int(code)] for code in order[: _PATCH_LIMIT])
        else:
            candidate_patch_ids = ()

        visible_bins = ()
        if frontier_bin_centres.size:
            inside = _frustum_mask(frontier_bin_centres, pose, intrinsics)
            visible_bins = tuple(bin_id for bin_id, hit in zip(frontier_bin_ids, inside) if hit)

        surface_gain = int(surface_gains[index])
        potentials.append(
            CandidatePotential(
                candidate_id=f"cand_{index:03d}",
                camera_pose_world_optical=pose_tuples[index],
                predicted_surface_gain=surface_gain,
                predicted_free_unknown_gain=free_gain,
                predicted_total_gain=float(surface_gain) + FREE_UNKNOWN_GAIN_WEIGHT * float(free_gain),
                frontier_ids=visible_bins,
                patch_ids=candidate_patch_ids,
            )
        )
    return tuple(potentials)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def compute(
    *,
    target_map,
    patch_index,
    candidate_poses_world_optical: np.ndarray | None = None,
    intrinsics: Intrinsics | None = None,
    config: ExplorationConfig | None = None,
) -> ExplorationResult:
    """Compute exploration evidence for the current map, read-only.

    Parameters
    ----------
    target_map:
        A :class:`m2b.mapping.VoxelMap`-like object exposing ``state``
        (``UNKNOWN``/``FREE``/``SURFACE``), ``dirs`` (uint32 26-bit masks;
        ``None`` means "direction masks unavailable"), ``done``, ``n``,
        ``dims``, ``res``, ``lo`` and ``_centres``.
    patch_index:
        :class:`agent_harness.evidence.patches.SurfacePatchIndex` (or a
        duck-typed object with the same subset; ``None`` means patch metrics and
        patch annotations are unavailable).
    candidate_poses_world_optical:
        Optional ``(K, 4, 4)`` (or one ``4x4``) camera-optical-to-world poses.
        Absent -> no candidate potentials.
    intrinsics:
        Required for candidate potentials; absent -> none are produced.
    config:
        Bounds; defaults are deterministic.

    Returns
    -------
    ExplorationResult
        Per-patch metrics, aggregates, capped surface/free-unknown frontier
        bins, the capped direction histogram and candidate potentials.  Every
        value that could not be measured is ``UNAVAILABLE`` with a reason.

    Notes
    -----
    The surface-gain prediction is the *existing* NBV function; it counts
    frontier voxels that the candidate would make ``done`` (with the map's
    ``min_dirs`` / ``min_angle_deg`` rules).  It derives its own pinhole matrix
    from the vertical FOV with square pixels, so pass intrinsics whose
    ``fx == fy`` and centred principal point if the free/unknown count should
    use the same image model; this module's own projection uses the given
    intrinsics exactly.
    """
    cfg = config if config is not None else ExplorationConfig()
    if not isinstance(cfg, ExplorationConfig):
        raise TypeError("config must be an ExplorationConfig")

    state = np.asarray(target_map.state, dtype=np.uint8)
    n = int(target_map.n)
    if state.shape != (n,):
        raise ValueError(f"target_map.state must have shape ({n},), got {state.shape}")
    dims = np.asarray(target_map.dims, dtype=np.int64).reshape(-1)
    if dims.shape != (3,):
        raise ValueError("target_map.dims must be a length-3 vector")
    done_attr = getattr(target_map, "done", None)
    if done_attr is None:
        raise TypeError("target_map must expose done")
    done = np.asarray(done_attr, dtype=np.uint8)
    if done.shape != (n,):
        raise ValueError(f"target_map.done must have shape ({n},), got {done.shape}")
    dirs_attr = getattr(target_map, "dirs", None)
    if dirs_attr is None:
        dirs = None
    else:
        dirs = np.asarray(dirs_attr, dtype=np.uint32)
        if dirs.shape != (n,):
            raise ValueError(f"target_map.dirs must have shape ({n},), got {dirs.shape}")

    surface_flat = np.flatnonzero(state == SURFACE)
    undone = done[surface_flat] == 0
    undone_flat = surface_flat[undone]
    records, record_ids, codes = _patch_codes(target_map, patch_index, surface_flat, dims)

    free_unknown_flat, free_unknown_count = _free_unknown_boundary(
        state, dims, cfg.min_free_neighbours
    )

    patches, surface_counts, undone_counts, undone_values, unexplored_values = _patch_metrics(
        records, record_ids, codes, surface_flat, undone, dirs
    )
    aggregates = _aggregate_metrics(
        state=state,
        surface_flat=surface_flat,
        undone=undone,
        dirs=dirs,
        free_unknown_count=free_unknown_count,
        surface_counts=surface_counts,
        undone_counts=undone_counts,
        unexplored_values=unexplored_values,
    )

    surface_frontiers = _surface_frontiers(
        target_map=target_map,
        undone_flat=undone_flat,
        codes=codes,
        undone=undone,
        undone_values=undone_values,
        record_ids=record_ids,
        config=cfg,
    )
    unknown_frontiers = _free_unknown_frontiers(
        target_map=target_map,
        free_unknown_flat=free_unknown_flat,
        surface_flat=surface_flat,
        codes=codes,
        record_ids=record_ids,
        config=cfg,
    )
    directions = _direction_bins(
        surface_flat=surface_flat,
        codes=codes,
        dirs=dirs,
        record_ids=record_ids,
        config=cfg,
    )

    candidate_potentials: tuple[CandidatePotential, ...] = ()
    if candidate_poses_world_optical is not None and intrinsics is not None:
        poses = _as_candidate_poses(candidate_poses_world_optical)
        candidate_potentials = _candidate_potentials(
            target_map=target_map,
            poses=poses,
            intrinsics=intrinsics,
            config=cfg,
            surface_frontiers=surface_frontiers,
            undone_flat=undone_flat,
            codes=codes,
            undone=undone,
            record_ids=record_ids,
            free_unknown_flat=free_unknown_flat,
        )

    unavailable = tuple(
        sorted(
            name
            for name, metric in aggregates.items()
            if metric.availability is Availability.UNAVAILABLE
        )
    )
    return ExplorationResult(
        patches=patches,
        aggregates=aggregates,
        surface_frontiers=surface_frontiers,
        unknown_frontiers=unknown_frontiers,
        unexplored_view_directions=directions,
        candidate_potentials=candidate_potentials,
        unavailable=unavailable,
    )


__all__ = [
    "FREE_UNKNOWN_GAIN_WEIGHT",
    "Intrinsics",
    "ExplorationConfig",
    "ExplorationResult",
    "compute",
]
