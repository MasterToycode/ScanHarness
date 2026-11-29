"""Multi-resolution occupancy map for M4-2.2C (optional layer, pure NumPy).

Public surface:

* :class:`WorldGrid` -- world-aligned voxel grid shared by both layers;
* :class:`MultiResolutionMap` -- coarse global map + adaptively allocated fine
  map, with serialisation (``serialize``/``restore``, ``to_npz``/``from_npz``);
* frozen contracts (:mod:`agent_harness.multires.contracts`) and the adaptive
  allocator (:mod:`agent_harness.multires.adaptive`).

Nothing here imports Isaac Sim, Open3D, or reads ground truth.
"""

from __future__ import annotations

from .adaptive import (
    BOUNDARY_WEIGHT,
    COMPLEXITY_WEIGHT,
    DEFAULT_WEIGHTS,
    RELIABILITY_EVIDENCE,
    RELIABILITY_WEIGHT,
    UNKNOWN_WEIGHT,
    RegionScore,
    rank_region_scores,
    score_region,
)
from .contracts import (
    ALLOCATION_COARSE_ONLY,
    ALLOCATION_FINE,
    ALLOCATION_NONE,
    ALLOCATIONS,
    MULTIRES_SCHEMA_VERSION,
    CoarseRegion,
    MultiResSummary,
    RegionAllocation,
)
from .grid import WorldGrid
from .map import MultiResolutionMap

__all__ = [
    "ALLOCATION_COARSE_ONLY",
    "ALLOCATION_FINE",
    "ALLOCATION_NONE",
    "ALLOCATIONS",
    "BOUNDARY_WEIGHT",
    "COMPLEXITY_WEIGHT",
    "DEFAULT_WEIGHTS",
    "MULTIRES_SCHEMA_VERSION",
    "RELIABILITY_EVIDENCE",
    "RELIABILITY_WEIGHT",
    "UNKNOWN_WEIGHT",
    "CoarseRegion",
    "MultiResSummary",
    "MultiResolutionMap",
    "RegionAllocation",
    "RegionScore",
    "WorldGrid",
    "rank_region_scores",
    "score_region",
]
