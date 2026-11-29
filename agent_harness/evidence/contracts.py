"""Frozen data contracts for M3-2 reconstruction-evidence foundation.

This module is deliberately dependency-free (stdlib only) so that every other
module -- and any future VLM adapter -- can import it without pulling in NumPy,
Isaac Sim or the M2-B stack.  Units, valid ranges and provenance strings are
part of the contract: consumers may rely on them.

Two rules are encoded in the types themselves:

* A metric that cannot be computed honestly is ``UNAVAILABLE`` with a reason;
  it is never silently replaced by a made-up confidence.
* Every number carries the formula id (``provenance``) and the inputs it was
  derived from, so a report can be traced back to the code and the map version.

Versioning: ``EVIDENCE_SCHEMA_VERSION`` changes only when a field is removed or
its meaning/unit changes.  Additive fields keep the same version.
"""

from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

EVIDENCE_SCHEMA_VERSION = "m3-2.1"
PATCH_SCHEMA_VERSION = "patch-1"

#: Default patch cell size in metres.  Patches are world-aligned cubes; see
#: :mod:`agent_harness.evidence.patches` for why a grid (and not connectivity)
#: is used: ids must be stable across map versions so quality history works.
DEFAULT_PATCH_SIZE_M = 0.15


class Availability(str, enum.Enum):
    """Whether a metric could be computed from the data actually available."""

    AVAILABLE = "available"
    DEGRADED = "degraded"        # computed, but with a documented caveat
    UNAVAILABLE = "unavailable"  # not computable; ``unavailable_reason`` explains


class PatchStatus(str, enum.Enum):
    """Coarse, mutually exclusive label derived from the metric bundle."""

    WELL_OBSERVED = "well_observed"
    UNDER_SAMPLED = "under_sampled"
    UNRELIABLE = "unreliable"
    UNEXPLORED = "unexplored"
    MIXED = "mixed"


#: Metric units used by this package.  ``ratio`` is dimensionless 0..1,
#: ``count`` is an integer count, ``m`` metres, ``deg`` degrees,
#: ``m_per_m2`` samples per square metre, ``ratio_per_m`` metres of error per
#: metre of distance (dimensionless but kept separate for clarity).
UNIT_RATIO = "ratio"
UNIT_COUNT = "count"
UNIT_METRE = "m"
UNIT_DEGREE = "deg"
UNIT_DENSITY = "m_per_m2"
UNIT_S_PER_FRAME = "s_per_frame"
UNIT_MB = "MB"

#: Stable formula ids.  Reports and the VLM contract quote these ids.
PROVENANCE: Mapping[str, str] = {
    # completeness
    "support_observations": "completeness.support_observations.v1",
    "direction_coverage": "completeness.direction_coverage.v1",
    "sampling_adequacy": "completeness.sampling_adequacy.v1",
    "sample_density": "completeness.sample_density.v1",
    "boundary_fraction": "completeness.boundary_fraction.v1",
    "completeness_score": "completeness.score.v1",
    # reliability
    "cross_view_residual": "reliability.cross_view_depth_residual.v1",
    "point_to_plane": "reliability.point_to_plane_residual.v1",
    "depth_valid_ratio": "reliability.depth_valid_ratio.v1",
    "incidence": "reliability.incidence_deg.v1",
    "distance": "reliability.camera_distance_m.v1",
    "plane_stability": "reliability.local_plane_stability.v1",
    "reliability_score": "reliability.score.v1",
    # exploration
    "undone_fraction": "exploration.undone_fraction.v1",
    "surface_frontier": "exploration.surface_frontier.v1",
    "free_unknown_frontier": "exploration.free_unknown_frontier.v1",
    "unexplored_directions": "exploration.unexplored_directions.v1",
    "candidate_potential": "exploration.candidate_potential.v1",
    # meta
    "aggregate": "aggregate.weighted.v1",
}


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return float(round(float(value), digits))


@dataclass(frozen=True)
class MetricValue:
    """One measured quantity with unit, range, availability and provenance.

    ``value`` is ``None`` exactly when ``availability`` is ``UNAVAILABLE``.
    ``valid_range`` is inclusive; ``(0.0, 1.0)`` for ratios, ``(0.0, None)``
    when only a lower bound is meaningful.
    """

    name: str
    value: float | None
    unit: str
    valid_range: tuple[float | None, float | None]
    availability: Availability
    provenance: str
    unavailable_reason: str | None = None
    sample_count: int = 0
    inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.availability is Availability.UNAVAILABLE:
            if self.value is not None:
                raise ValueError(f"metric {self.name!r}: UNAVAILABLE must not carry a value")
            if not self.unavailable_reason:
                raise ValueError(f"metric {self.name!r}: UNAVAILABLE needs a reason")
        elif self.value is None:
            raise ValueError(f"metric {self.name!r}: available metric needs a value")
        if self.value is not None:
            lo, hi = self.valid_range
            if lo is not None and self.value < lo - 1e-12:
                raise ValueError(f"metric {self.name!r}: {self.value} below valid range {self.valid_range}")
            if hi is not None and self.value > hi + 1e-12:
                raise ValueError(f"metric {self.name!r}: {self.value} above valid range {self.valid_range}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": _round(self.value),
            "unit": self.unit,
            "valid_range": [self.valid_range[0], self.valid_range[1]],
            "availability": self.availability.value,
            "provenance": self.provenance,
            "unavailable_reason": self.unavailable_reason,
            "sample_count": int(self.sample_count),
            "inputs": list(self.inputs),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MetricValue":
        lo_hi = payload.get("valid_range") or [None, None]
        return cls(
            name=str(payload["name"]),
            value=payload.get("value"),
            unit=str(payload["unit"]),
            valid_range=(lo_hi[0], lo_hi[1]),
            availability=Availability(payload.get("availability", "available")),
            provenance=str(payload.get("provenance", "")),
            unavailable_reason=payload.get("unavailable_reason"),
            sample_count=int(payload.get("sample_count", 0) or 0),
            inputs=tuple(payload.get("inputs") or ()),
        )


def ratio_metric(
    name: str,
    value: float | None,
    provenance: str,
    *,
    sample_count: int = 0,
    inputs: Sequence[str] = (),
    reason: str = "not_computed",
    degraded: bool = False,
) -> MetricValue:
    """Build a 0..1 ratio metric, or an UNAVAILABLE one when ``value is None``."""

    if value is None:
        return MetricValue(
            name=name, value=None, unit=UNIT_RATIO, valid_range=(0.0, 1.0),
            availability=Availability.UNAVAILABLE, provenance=provenance,
            unavailable_reason=reason, sample_count=sample_count, inputs=tuple(inputs),
        )
    return MetricValue(
        name=name,
        value=min(max(float(value), 0.0), 1.0),
        unit=UNIT_RATIO,
        valid_range=(0.0, 1.0),
        availability=Availability.DEGRADED if degraded else Availability.AVAILABLE,
        provenance=provenance,
        sample_count=sample_count,
        inputs=tuple(inputs),
    )


def count_metric(
    name: str,
    value: float | None,
    provenance: str,
    *,
    sample_count: int = 0,
    inputs: Sequence[str] = (),
    reason: str = "not_computed",
) -> MetricValue:
    if value is None:
        return MetricValue(
            name=name, value=None, unit=UNIT_COUNT, valid_range=(0.0, None),
            availability=Availability.UNAVAILABLE, provenance=provenance,
            unavailable_reason=reason, sample_count=sample_count, inputs=tuple(inputs),
        )
    return MetricValue(
        name=name, value=float(value), unit=UNIT_COUNT, valid_range=(0.0, None),
        availability=Availability.AVAILABLE, provenance=provenance,
        sample_count=sample_count, inputs=tuple(inputs),
    )


def metre_metric(
    name: str,
    value: float | None,
    provenance: str,
    *,
    sample_count: int = 0,
    inputs: Sequence[str] = (),
    reason: str = "not_computed",
    degraded: bool = False,
) -> MetricValue:
    if value is None:
        return MetricValue(
            name=name, value=None, unit=UNIT_METRE, valid_range=(0.0, None),
            availability=Availability.UNAVAILABLE, provenance=provenance,
            unavailable_reason=reason, sample_count=sample_count, inputs=tuple(inputs),
        )
    return MetricValue(
        name=name, value=float(value), unit=UNIT_METRE, valid_range=(0.0, None),
        availability=Availability.DEGRADED if degraded else Availability.AVAILABLE,
        provenance=provenance, sample_count=sample_count, inputs=tuple(inputs),
    )


@dataclass(frozen=True)
class PatchRecord:
    """Geometry of one surface patch (world-aligned cell)."""

    patch_id: str
    cell: tuple[int, int, int]
    centroid_world_m: tuple[float, float, float]
    voxel_count: int
    area_estimate_m2: float
    normal_world: tuple[float, float, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "cell": list(self.cell),
            "centroid_world_m": [_round(v) for v in self.centroid_world_m],
            "voxel_count": int(self.voxel_count),
            "area_estimate_m2": _round(self.area_estimate_m2),
            "normal_world": None if self.normal_world is None else [_round(v) for v in self.normal_world],
        }


@dataclass
class PatchEvidence:
    """All evidence for one patch, grouped by the three families."""

    patch_id: str
    completeness: dict[str, MetricValue] = field(default_factory=dict)
    reliability: dict[str, MetricValue] = field(default_factory=dict)
    exploration: dict[str, MetricValue] = field(default_factory=dict)
    status: PatchStatus = PatchStatus.MIXED
    notes: tuple[str, ...] = ()
    #: Optional geometry carried from the patch index so downstream layers do
    #: not have to re-open the voxel map.  ``None``/0 means "not attached".
    centroid_world_m: tuple[float, float, float] | None = None
    voxel_count: int = 0
    area_estimate_m2: float | None = None
    normal_world: tuple[float, float, float] | None = None

    # convenience accessors -------------------------------------------------
    def metric(self, family: str, name: str) -> MetricValue | None:
        return getattr(self, family, {}).get(name)

    def value(self, family: str, name: str) -> float | None:
        metric = self.metric(family, name)
        return None if metric is None else metric.value

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "status": self.status.value,
            "completeness": {k: v.as_dict() for k, v in self.completeness.items()},
            "reliability": {k: v.as_dict() for k, v in self.reliability.items()},
            "exploration": {k: v.as_dict() for k, v in self.exploration.items()},
            "notes": list(self.notes),
            "centroid_world_m": (
                None if self.centroid_world_m is None else list(self.centroid_world_m)
            ),
            "voxel_count": int(self.voxel_count),
            "area_estimate_m2": self.area_estimate_m2,
            "normal_world": None if self.normal_world is None else list(self.normal_world),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PatchEvidence":
        def _family(key: str) -> dict[str, MetricValue]:
            return {str(k): MetricValue.from_dict(v) for k, v in (payload.get(key) or {}).items()}

        centroid = payload.get("centroid_world_m")
        normal = payload.get("normal_world")
        return cls(
            patch_id=str(payload["patch_id"]),
            completeness=_family("completeness"),
            reliability=_family("reliability"),
            exploration=_family("exploration"),
            status=PatchStatus(payload.get("status", "mixed")),
            notes=tuple(payload.get("notes") or ()),
            centroid_world_m=None if centroid is None else tuple(float(v) for v in centroid),
            voxel_count=int(payload.get("voxel_count", 0) or 0),
            area_estimate_m2=(
                None
                if payload.get("area_estimate_m2") is None
                else float(payload["area_estimate_m2"])
            ),
            normal_world=None if normal is None else tuple(float(v) for v in normal),
        )


@dataclass(frozen=True)
class FrontierBin:
    """A frontier cluster reported to the planner/VLM (never a completion claim)."""

    frontier_id: str
    kind: str                       # "surface" | "free_unknown"
    centroid_world_m: tuple[float, float, float]
    count: int
    patch_ids: tuple[str, ...] = ()
    mean_undone_fraction: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "frontier_id": self.frontier_id,
            "kind": self.kind,
            "centroid_world_m": [_round(v) for v in self.centroid_world_m],
            "count": int(self.count),
            "patch_ids": list(self.patch_ids),
            "mean_undone_fraction": _round(self.mean_undone_fraction),
        }


@dataclass(frozen=True)
class DirectionBin:
    """One of the 26 voxel-observation directions, with how much is uncovered."""

    direction_index: int
    #: Unit direction, normalised form of the 26-neighbourhood offset (so it is
    #: ``(0, ±1, 0)`` for an axis bin but ``(±0.577..)`` for a diagonal one).
    direction: tuple[float, float, float]
    surface_voxels_uncovered: int
    patch_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "direction_index": int(self.direction_index),
            "direction": list(self.direction),
            "surface_voxels_uncovered": int(self.surface_voxels_uncovered),
            "patch_ids": list(self.patch_ids),
        }


@dataclass(frozen=True)
class CandidatePotential:
    """Predicted gain of one candidate camera pose, computed on the current map.

    ``predicted_surface_gain`` reuses the **existing** M2-B NBV scoring function
    (frontier voxels that would become done); it is not a new scoring algorithm.
    ``predicted_free_unknown_gain`` counts FREE/UNKNOWN boundary voxels that the
    candidate frustum can see.  Both are map-only predictions.
    """

    candidate_id: str
    camera_pose_world_optical: tuple[tuple[float, ...], ...]
    predicted_surface_gain: int
    predicted_free_unknown_gain: int
    predicted_total_gain: float
    frontier_ids: tuple[str, ...] = ()
    patch_ids: tuple[str, ...] = ()
    available: bool = True
    unavailable_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "camera_pose_world_optical": [[_round(v) for v in row] for row in self.camera_pose_world_optical],
            "predicted_surface_gain": int(self.predicted_surface_gain),
            "predicted_free_unknown_gain": int(self.predicted_free_unknown_gain),
            "predicted_total_gain": _round(self.predicted_total_gain),
            "frontier_ids": list(self.frontier_ids),
            "patch_ids": list(self.patch_ids),
            "available": bool(self.available),
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass
class ReconstructionEvidenceSnapshot:
    """Versioned evidence for exactly one ``map_version``.

    ``aggregates`` holds scene-level metrics with the same ``MetricValue``
    discipline; ``patches`` holds per-patch detail (bounded by the caller).
    ``unavailable_metrics`` is a flat list of ``family.metric`` ids for a quick
    audit of what the system could *not* measure this frame.
    """

    schema_version: str
    map_version: int
    observation_id: str | None
    decision_step: int
    episode_id: str
    run_id: str
    created_utc: str
    patch_count: int
    patch_size_m: float
    patches: tuple[PatchEvidence, ...]
    aggregates: dict[str, MetricValue]
    surface_frontiers: tuple[FrontierBin, ...]
    unknown_frontiers: tuple[FrontierBin, ...]
    unexplored_view_directions: tuple[DirectionBin, ...]
    candidate_potentials: tuple[CandidatePotential, ...]
    unavailable_metrics: tuple[str, ...]
    metric_provenance: dict[str, str]
    computation_time_s: float
    computation_cost: dict[str, float]
    frame_fingerprint: str = ""
    notes: tuple[str, ...] = ()

    # ---- aggregate helpers -------------------------------------------------
    def aggregate(self, name: str) -> MetricValue | None:
        return self.aggregates.get(name)

    def patch(self, patch_id: str) -> PatchEvidence | None:
        for item in self.patches:
            if item.patch_id == patch_id:
                return item
        return None

    def worst_patches(self, family: str, metric: str, limit: int = 8) -> tuple[PatchEvidence, ...]:
        """Patches with the lowest metric value (unavailable metrics sort last)."""

        def key(item: PatchEvidence) -> tuple[int, float]:
            value = item.value(family, metric)
            return (1, 0.0) if value is None else (0, float(value))

        return tuple(sorted((p for p in self.patches if p.metric(family, metric) is not None), key=key)[: int(limit)])

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "map_version": int(self.map_version),
            "observation_id": self.observation_id,
            "decision_step": int(self.decision_step),
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "created_utc": self.created_utc,
            "patch_count": int(self.patch_count),
            "patch_size_m": float(self.patch_size_m),
            "patches": [p.as_dict() for p in self.patches],
            "aggregates": {k: v.as_dict() for k, v in self.aggregates.items()},
            "surface_frontiers": [f.as_dict() for f in self.surface_frontiers],
            "unknown_frontiers": [f.as_dict() for f in self.unknown_frontiers],
            "unexplored_view_directions": [d.as_dict() for d in self.unexplored_view_directions],
            "candidate_potentials": [c.as_dict() for c in self.candidate_potentials],
            "unavailable_metrics": list(self.unavailable_metrics),
            "metric_provenance": dict(self.metric_provenance),
            "computation_time_s": _round(self.computation_time_s),
            "computation_cost": {k: _round(v) for k, v in self.computation_cost.items()},
            "frame_fingerprint": self.frame_fingerprint,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReconstructionEvidenceSnapshot":
        return cls(
            schema_version=str(payload["schema_version"]),
            map_version=int(payload["map_version"]),
            observation_id=payload.get("observation_id"),
            decision_step=int(payload.get("decision_step", 0)),
            episode_id=str(payload.get("episode_id", "")),
            run_id=str(payload.get("run_id", "")),
            created_utc=str(payload.get("created_utc", "")),
            patch_count=int(payload.get("patch_count", 0)),
            patch_size_m=float(payload.get("patch_size_m", DEFAULT_PATCH_SIZE_M)),
            patches=tuple(PatchEvidence.from_dict(p) for p in payload.get("patches") or ()),
            aggregates={str(k): MetricValue.from_dict(v) for k, v in (payload.get("aggregates") or {}).items()},
            surface_frontiers=tuple(
                FrontierBin(
                    frontier_id=str(f["frontier_id"]), kind=str(f.get("kind", "surface")),
                    centroid_world_m=tuple(float(v) for v in f["centroid_world_m"]),
                    count=int(f["count"]), patch_ids=tuple(f.get("patch_ids") or ()),
                    mean_undone_fraction=f.get("mean_undone_fraction"),
                )
                for f in payload.get("surface_frontiers") or ()
            ),
            unknown_frontiers=tuple(
                FrontierBin(
                    frontier_id=str(f["frontier_id"]), kind=str(f.get("kind", "free_unknown")),
                    centroid_world_m=tuple(float(v) for v in f["centroid_world_m"]),
                    count=int(f["count"]), patch_ids=tuple(f.get("patch_ids") or ()),
                    mean_undone_fraction=f.get("mean_undone_fraction"),
                )
                for f in payload.get("unknown_frontiers") or ()
            ),
            unexplored_view_directions=tuple(
                DirectionBin(
                    direction_index=int(d["direction_index"]),
                    direction=tuple(float(v) for v in d["direction"]),
                    surface_voxels_uncovered=int(d["surface_voxels_uncovered"]),
                    patch_ids=tuple(d.get("patch_ids") or ()),
                )
                for d in payload.get("unexplored_view_directions") or ()
            ),
            candidate_potentials=tuple(
                CandidatePotential(
                    candidate_id=str(c["candidate_id"]),
                    camera_pose_world_optical=tuple(tuple(float(v) for v in row) for row in c["camera_pose_world_optical"]),
                    predicted_surface_gain=int(c.get("predicted_surface_gain", 0)),
                    predicted_free_unknown_gain=int(c.get("predicted_free_unknown_gain", 0)),
                    predicted_total_gain=float(c.get("predicted_total_gain", 0.0)),
                    frontier_ids=tuple(c.get("frontier_ids") or ()),
                    patch_ids=tuple(c.get("patch_ids") or ()),
                    available=bool(c.get("available", True)),
                    unavailable_reason=c.get("unavailable_reason"),
                )
                for c in payload.get("candidate_potentials") or ()
            ),
            unavailable_metrics=tuple(payload.get("unavailable_metrics") or ()),
            metric_provenance={str(k): str(v) for k, v in (payload.get("metric_provenance") or {}).items()},
            computation_time_s=float(payload.get("computation_time_s", 0.0)),
            computation_cost={str(k): float(v) for k, v in (payload.get("computation_cost") or {}).items()},
            frame_fingerprint=str(payload.get("frame_fingerprint", "")),
            notes=tuple(payload.get("notes") or ()),
        )


def collect_unavailable(*families: Mapping[str, MetricValue], family_names: Iterable[str] | None = None) -> tuple[str, ...]:
    """Flatten uncomputable metrics from patch-level families, ``family.metric``."""

    names = list(family_names) if family_names is not None else ["completeness", "reliability", "exploration"]
    out: list[str] = []
    for family_name, family in zip(names, families):
        for key, metric in family.items():
            if metric.availability is Availability.UNAVAILABLE:
                out.append(f"{family_name}.{key}")
    return tuple(sorted(set(out)))


__all__ = [
    "EVIDENCE_SCHEMA_VERSION",
    "PATCH_SCHEMA_VERSION",
    "DEFAULT_PATCH_SIZE_M",
    "Availability",
    "PatchStatus",
    "UNIT_RATIO",
    "UNIT_COUNT",
    "UNIT_METRE",
    "UNIT_DEGREE",
    "UNIT_DENSITY",
    "UNIT_S_PER_FRAME",
    "UNIT_MB",
    "PROVENANCE",
    "MetricValue",
    "ratio_metric",
    "count_metric",
    "metre_metric",
    "PatchRecord",
    "PatchEvidence",
    "FrontierBin",
    "DirectionBin",
    "CandidatePotential",
    "ReconstructionEvidenceSnapshot",
    "collect_unavailable",
]
