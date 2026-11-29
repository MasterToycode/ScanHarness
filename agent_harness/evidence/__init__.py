"""M3-2 reconstruction-evidence foundation.

Submodules (import lazily to keep the package cheap):

* ``contracts``     -- frozen metric/snapshot dataclasses (stdlib only)
* ``patches``       -- world-aligned surface patch index over ``VoxelMap``
* ``completeness``  -- support / direction coverage / sampling adequacy / boundary
* ``reliability``   -- cross-view depth residual / point-to-plane / validity / incidence
* ``exploration``   -- surface & free-unknown frontiers / unexplored directions / candidate potential
* ``sidecar``       -- per-``map_version`` evidence storage, queries, history
* ``builder``       -- orchestrates the three families into one snapshot
"""

from .contracts import (  # noqa: F401
    DEFAULT_PATCH_SIZE_M,
    EVIDENCE_SCHEMA_VERSION,
    PATCH_SCHEMA_VERSION,
    Availability,
    CandidatePotential,
    DirectionBin,
    FrontierBin,
    MetricValue,
    PatchEvidence,
    PatchRecord,
    PatchStatus,
    ReconstructionEvidenceSnapshot,
    collect_unavailable,
    count_metric,
    metre_metric,
    ratio_metric,
)

__all__ = [
    "DEFAULT_PATCH_SIZE_M",
    "EVIDENCE_SCHEMA_VERSION",
    "PATCH_SCHEMA_VERSION",
    "Availability",
    "CandidatePotential",
    "DirectionBin",
    "FrontierBin",
    "MetricValue",
    "PatchEvidence",
    "PatchRecord",
    "PatchStatus",
    "ReconstructionEvidenceSnapshot",
    "collect_unavailable",
    "count_metric",
    "metre_metric",
    "ratio_metric",
]
