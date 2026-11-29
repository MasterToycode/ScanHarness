"""Layer 1 of the unified world model: the target reconstruction map.

This module is a *view*, not a second map.  It reads the existing ``BeliefMap``
(which owns the map version, the per-voxel observation history and the region
grid) plus the current evidence snapshot (which owns patches and frontier bins)
and produces a summary that is safe to serialize and hand to a policy.

Nothing here copies voxel arrays, and nothing here reads ground truth.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .types import (
    LAYER_TARGET,
    STATUS_AVAILABLE,
    STATUS_DEGRADED,
    FrontierSummary,
    LayerMeta,
    PatchSummary,
    TargetLayerSnapshot,
)

_PATCH_PRIORITY = {
    "unreliable": 0,
    "under_sampled": 1,
    "unexplored": 2,
    "mixed": 3,
    "well_observed": 4,
}


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _region_dict(region: Any) -> dict[str, Any]:
    status = getattr(region, "status", None)
    status_value = getattr(status, "value", status)
    observed = int(getattr(region, "observed_surface_count", 0) or 0)
    done = int(getattr(region, "done_surface_count", 0) or 0)
    frontier = int(getattr(region, "frontier_voxel_count", 0) or 0)
    coverage = None if observed <= 0 else round(done / float(observed), 4)
    # Priority is derived from measured quantities only: an unresolved region with
    # many frontier voxels ranks above a resolved one; coverage breaks ties. It is
    # a planning heuristic, not a completion probability.
    if status_value == "UNRESOLVED":
        priority = 2
    elif status_value == "UNKNOWN":
        priority = 1
    else:
        priority = 0
    return {
        "region_id": str(getattr(region, "region_id", "")),
        "status": None if status_value is None else str(status_value),
        "observed_surface_count": observed,
        "observation_count": int(getattr(region, "observation_count", 0) or 0),
        "first_observed_step": getattr(region, "first_observed_step", None),
        "last_observed_step": getattr(region, "last_observed_step", None),
        "angular_diversity": getattr(region, "angular_diversity", None),
        "frontier_voxel_count": frontier,
        "done_surface_count": done,
        "bounds_lo_m": list(getattr(region, "bounds_lo", ()) or ()),
        "bounds_hi_m": list(getattr(region, "bounds_hi", ()) or ()),
        "coverage": coverage,
        "priority": priority,
        "priority_basis": "frontier_unresolved>unknown>resolved (planning heuristic)",
    }


def _metric_value(evidence_patch: Any, family: str, name: str) -> float | None:
    mapping = getattr(evidence_patch, family, None)
    if not isinstance(mapping, Mapping):
        return None
    metric = mapping.get(name)
    if metric is None:
        return None
    value = getattr(metric, "value", None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _patch_severity(patch: Any) -> int:
    status = getattr(patch, "status", "")
    status = getattr(status, "value", status)
    return _PATCH_PRIORITY.get(str(status).lower(), 5)


def _patches_from_evidence(
    evidence: Any,
    *,
    max_patches: int,
) -> tuple[tuple[PatchSummary, ...], int, bool]:
    patches: Iterable[Any] = tuple(getattr(evidence, "patches", ()) or ())
    total = len(tuple(patches))
    ordered = sorted(
        patches,
        key=lambda p: (
            _patch_severity(p),
            str(getattr(p, "patch_id", "")),
        ),
    )
    selected = ordered[: max(0, int(max_patches))]
    summaries = []
    for patch in selected:
        centroid = getattr(patch, "centroid_world_m", None)
        if centroid is None:
            record = getattr(patch, "record", None)
            centroid = getattr(record, "centroid_world_m", (0.0, 0.0, 0.0))
        status = getattr(patch, "status", "unknown")
        status_value = str(getattr(status, "value", status))
        summaries.append(
            PatchSummary(
                patch_id=str(getattr(patch, "patch_id", "")),
                centroid_world_m=tuple(float(v) for v in centroid) if centroid is not None else (0.0, 0.0, 0.0),
                voxel_count=int(getattr(patch, "voxel_count", getattr(getattr(patch, "record", None), "voxel_count", 0)) or 0),
                status=status_value,
                completeness_score=_metric_value(patch, "completeness", "completeness_score"),
                reliability_score=_metric_value(patch, "reliability", "reliability_score"),
                undone_fraction=_metric_value(patch, "exploration", "undone_fraction"),
                support_observations=_metric_value(patch, "completeness", "support_observations"),
            )
        )
    return tuple(summaries), total, total > len(summaries)


def _frontier_bins(evidence: Any, *, max_frontiers: int) -> tuple[FrontierSummary, ...]:
    bins: list[Any] = []
    for attr in ("surface_frontiers", "unknown_frontiers"):
        bins.extend(tuple(getattr(evidence, attr, ()) or ()))
    bins.sort(key=lambda b: (-int(getattr(b, "count", 0) or 0), str(getattr(b, "frontier_id", ""))))
    out = []
    for item in bins[: max(0, int(max_frontiers))]:
        centroid = getattr(item, "centroid_world_m", (0.0, 0.0, 0.0))
        out.append(
            FrontierSummary(
                frontier_id=str(getattr(item, "frontier_id", "")),
                kind=str(getattr(item, "kind", "surface")),
                count=int(getattr(item, "count", 0) or 0),
                centroid_world_m=tuple(float(v) for v in centroid),
                mean_undone_fraction=getattr(item, "mean_undone_fraction", None),
            )
        )
    return tuple(out)


def build_target_layer(
    belief: Any,
    *,
    evidence: Any | None = None,
    pointcloud_ref: str | None = None,
    accumulated_points: int = 0,
    max_regions: int = 12,
    max_frontiers: int = 24,
    max_patches: int = 24,
    status: str | None = None,
    notes: tuple[str, ...] = (),
) -> TargetLayerSnapshot:
    """Summarize the target map; never writes to it."""

    summary = belief.get_map_summary()
    regions = tuple(belief.get_region_summaries())
    unknown = tuple(belief.get_unknown_regions())
    unresolved = tuple(belief.get_unresolved_regions())

    if evidence is not None:
        patches, patch_total, truncated = _patches_from_evidence(evidence, max_patches=max_patches)
        frontier_bins = _frontier_bins(evidence, max_frontiers=max_frontiers)
        unavailable = tuple(getattr(evidence, "unavailable_metrics", ()) or ())
        evidence_version = int(getattr(evidence, "map_version", summary.map_version))
        evidence_note = f"evidence map_version={evidence_version}"
    else:
        patches, patch_total, truncated = (), 0, False
        frontier_bins = ()
        unavailable = ()
        evidence_note = "evidence unavailable at this step"

    notes_list = list(notes)
    notes_list.append(evidence_note)
    layer_status = status or (STATUS_AVAILABLE if summary.n_surface > 0 else STATUS_DEGRADED)
    if evidence is None:
        layer_status = STATUS_DEGRADED

    uncertainty = {
        "per_voxel_confidence": None,
        "confidence_basis": "not modelled: VoxelMap has no per-voxel confidence field",
        "unavailable_metrics": list(unavailable[:16]),
        "unknown_surface_voxels": int(summary.n_frontier),
    }

    meta = LayerMeta(
        layer=LAYER_TARGET,
        version=int(summary.map_version),
        status=layer_status,
        source="agent_harness.belief.BeliefMap + evidence snapshot",
        updated_utc=_utc_now(),
        unavailable=tuple(unavailable[:16]),
        notes=tuple(notes_list),
    )
    return TargetLayerSnapshot(
        meta=meta,
        res_m=float(summary.res_m),
        bounds_lo_m=tuple(float(v) for v in summary.bounds_lo),
        bounds_hi_m=tuple(float(v) for v in summary.bounds_hi),
        dims=tuple(int(v) for v in summary.dims),
        surface_voxels=int(summary.n_surface),
        done_voxels=int(summary.n_done),
        free_voxels=int(summary.n_free),
        frontier_voxels=int(summary.n_frontier),
        est_coverage=float(summary.est_coverage),
        pointcloud_ref=pointcloud_ref,
        accumulated_points=int(accumulated_points),
        region_count=int(summary.region_count or len(regions)),
        observed_regions=tuple(_region_dict(r) for r in regions[: max_regions]),
        unknown_regions=tuple(_region_dict(r) for r in (unknown or unresolved)[: max_regions]),
        frontier_bins=frontier_bins,
        patches=patches,
        patch_count=int(patch_total),
        patches_truncated=bool(truncated),
        uncertainty=uncertainty,
        notes=tuple(notes_list),
    )


__all__ = ["build_target_layer"]
