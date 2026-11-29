"""Frozen data contracts for the M4-2.2B observation-quality layer.

Nothing here imports Isaac, ``m2b`` or ``open3d``: the estimator is a pure
NumPy consumer of a recorded/online RGB-D frame plus the current belief map.

Design rules baked into the types:

* every unavailable quantity is ``None`` **and** listed in ``unavailable`` —
  never silently zero;
* sensor / geometric / cross-view evidence stay **separate**; no single
  opaque "quality score" drives decisions in this stage;
* reliability states are explicit and configurable, not inferred from a
  single residual.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

QUALITY_SCHEMA_VERSION = "m4-2.2b.quality.1"

AVAILABLE = "available"
DEGRADED = "degraded"
UNAVAILABLE = "unavailable"

STATUS_OK = "ok"
STATUS_DEGRADED = "degraded"
STATUS_UNUSABLE = "unusable"

RELIABILITY_UNKNOWN = "UNKNOWN"
RELIABILITY_PROVISIONAL = "PROVISIONAL"
RELIABILITY_SUPPORTED = "SUPPORTED"
RELIABILITY_INCONSISTENT = "INCONSISTENT"
RELIABILITY_STALE = "STALE"

RELIABILITY_STATES = (
    RELIABILITY_UNKNOWN,
    RELIABILITY_PROVISIONAL,
    RELIABILITY_SUPPORTED,
    RELIABILITY_INCONSISTENT,
    RELIABILITY_STALE,
)


def _f(value: float | None) -> float | None:
    return None if value is None else float(value)


def _as_list(values: Sequence[str] | None) -> list[str]:
    return [] if values is None else [str(value) for value in values]


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds are engineering priors; reported as such, not as truth."""

    sample_stride: int = 4
    max_points: int = 6000
    k_neighbors: int = 16
    density_radius_m: float = 0.05
    cross_view_max_points: int = 1500
    cross_view_max_distance_m: float = 0.10
    residual_outlier_m: float = 0.05
    min_points_geometric: int = 200
    min_points_cross_view: int = 100
    max_incidence_deg: float = 85.0
    stale_after_steps: int = 20
    supported_min_observations: int = 2
    supported_min_independent_views: int = 2
    # Calibrated on the M4-2.2B shadow replay (runs/m4_2_2b/quality): with a
    # 2 cm voxel map the cross-view p90 noise floor is ~4-5 cm, so a tighter
    # threshold labels almost every patch INCONSISTENT without tracking GT
    # error.  These are engineering priors, not calibrated probabilities.
    inconsistent_residual_p90_m: float = 0.06
    inconsistent_normal_deg: float = 45.0
    provisional_min_observations: int = 1
    score_weights: tuple[float, float, float] = (0.4, 0.3, 0.3)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_stride": int(self.sample_stride),
            "max_points": int(self.max_points),
            "k_neighbors": int(self.k_neighbors),
            "density_radius_m": float(self.density_radius_m),
            "cross_view_max_points": int(self.cross_view_max_points),
            "cross_view_max_distance_m": float(self.cross_view_max_distance_m),
            "residual_outlier_m": float(self.residual_outlier_m),
            "min_points_geometric": int(self.min_points_geometric),
            "min_points_cross_view": int(self.min_points_cross_view),
            "max_incidence_deg": float(self.max_incidence_deg),
            "stale_after_steps": int(self.stale_after_steps),
            "supported_min_observations": int(self.supported_min_observations),
            "supported_min_independent_views": int(self.supported_min_independent_views),
            "inconsistent_residual_p90_m": float(self.inconsistent_residual_p90_m),
            "inconsistent_normal_deg": float(self.inconsistent_normal_deg),
            "provisional_min_observations": int(self.provisional_min_observations),
            "score_weights": [float(v) for v in self.score_weights],
        }


@dataclass(frozen=True)
class SensorQualityReport:
    target_pixel_count: int
    valid_target_pixel_count: int
    counts: Mapping[str, int]
    ratios: Mapping[str, float | None]
    depth_stats_m: Mapping[str, float | None]
    mask_status: str
    status: str
    failure_reasons: tuple[str, ...] = ()
    unavailable: tuple[str, ...] = ()
    depth_stats_scope: str = "image"

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_pixel_count": int(self.target_pixel_count),
            "valid_target_pixel_count": int(self.valid_target_pixel_count),
            "counts": {str(k): int(v) for k, v in self.counts.items()},
            "ratios": {str(k): _f(v) for k, v in self.ratios.items()},
            "depth_stats_m": {str(k): _f(v) for k, v in self.depth_stats_m.items()},
            "mask_status": self.mask_status,
            "depth_stats_scope": self.depth_stats_scope,
            "status": self.status,
            "failure_reasons": _as_list(self.failure_reasons),
            "unavailable": _as_list(self.unavailable),
        }


@dataclass(frozen=True)
class GeometricQualityReport:
    sample_count: int
    density_per_m2: float | None
    mean_spacing_m: float | None
    incidence_deg_median: float | None
    incidence_deg_p10: float | None
    plane_residual_rms_m: float | None
    curvature: float | None
    outlier_ratio: float | None
    status: str
    unavailable: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_count": int(self.sample_count),
            "density_per_m2": _f(self.density_per_m2),
            "mean_spacing_m": _f(self.mean_spacing_m),
            "incidence_deg_median": _f(self.incidence_deg_median),
            "incidence_deg_p10": _f(self.incidence_deg_p10),
            "plane_residual_rms_m": _f(self.plane_residual_rms_m),
            "curvature": _f(self.curvature),
            "outlier_ratio": _f(self.outlier_ratio),
            "status": self.status,
            "unavailable": _as_list(self.unavailable),
        }


@dataclass(frozen=True)
class CrossViewReport:
    correspondence_count: int
    p2p_median_m: float | None
    p2p_p90_m: float | None
    p2p_max_m: float | None
    plane_median_m: float | None
    plane_p90_m: float | None
    normal_angle_median_deg: float | None
    normal_angle_p90_deg: float | None
    independent_views: int
    status: str
    unavailable: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "correspondence_count": int(self.correspondence_count),
            "p2p_median_m": _f(self.p2p_median_m),
            "p2p_p90_m": _f(self.p2p_p90_m),
            "p2p_max_m": _f(self.p2p_max_m),
            "plane_median_m": _f(self.plane_median_m),
            "plane_p90_m": _f(self.plane_p90_m),
            "normal_angle_median_deg": _f(self.normal_angle_median_deg),
            "normal_angle_p90_deg": _f(self.normal_angle_p90_deg),
            "independent_views": int(self.independent_views),
            "status": self.status,
            "unavailable": _as_list(self.unavailable),
        }


@dataclass(frozen=True)
class PatchQualityStats:
    """Per-patch roll-up of one frame; the unit ReliabilityMemory consumes."""

    patch_id: str
    sample_count: int
    valid_depth_ratio: float | None
    incidence_deg_median: float | None
    density_per_m2: float | None
    residual_median_m: float | None
    normal_consistency: float | None
    centroid_world_m: tuple[float, float, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "sample_count": int(self.sample_count),
            "valid_depth_ratio": _f(self.valid_depth_ratio),
            "incidence_deg_median": _f(self.incidence_deg_median),
            "density_per_m2": _f(self.density_per_m2),
            "residual_median_m": _f(self.residual_median_m),
            "normal_consistency": _f(self.normal_consistency),
            "centroid_world_m": (
                None
                if self.centroid_world_m is None
                else [float(v) for v in self.centroid_world_m]
            ),
        }


@dataclass(frozen=True)
class ObservationQualityReport:
    observation_id: str
    frame_id: str
    decision_step: int
    map_version: int
    sensor: SensorQualityReport
    geometric: GeometricQualityReport | None
    cross_view: CrossViewReport | None
    patch_stats: tuple[PatchQualityStats, ...] = ()
    status: str = STATUS_OK
    cost_ms: float | None = None
    unavailable: tuple[str, ...] = ()
    schema_version: str = QUALITY_SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "observation_id": self.observation_id,
            "frame_id": self.frame_id,
            "decision_step": int(self.decision_step),
            "map_version": int(self.map_version),
            "sensor": self.sensor.as_dict(),
            "geometric": None if self.geometric is None else self.geometric.as_dict(),
            "cross_view": None if self.cross_view is None else self.cross_view.as_dict(),
            "patch_stats": [item.as_dict() for item in self.patch_stats],
            "status": self.status,
            "cost_ms": _f(self.cost_ms),
            "unavailable": _as_list(self.unavailable),
        }


@dataclass(frozen=True)
class PatchReliability:
    patch_id: str
    observation_count: int = 0
    valid_observation_count: int = 0
    invalid_observation_count: int = 0
    independent_view_count: int = 0
    last_step: int | None = None
    valid_depth_ratio: float | None = None
    incidence_deg: float | None = None
    density_per_m2: float | None = None
    cross_view_median_m: float | None = None
    cross_view_p90_m: float | None = None
    normal_consistency: float | None = None
    state: str = RELIABILITY_UNKNOWN
    score: float | None = None
    evidence_version: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "observation_count": int(self.observation_count),
            "valid_observation_count": int(self.valid_observation_count),
            "invalid_observation_count": int(self.invalid_observation_count),
            "independent_view_count": int(self.independent_view_count),
            "last_step": None if self.last_step is None else int(self.last_step),
            "valid_depth_ratio": _f(self.valid_depth_ratio),
            "incidence_deg": _f(self.incidence_deg),
            "density_per_m2": _f(self.density_per_m2),
            "cross_view_median_m": _f(self.cross_view_median_m),
            "cross_view_p90_m": _f(self.cross_view_p90_m),
            "normal_consistency": _f(self.normal_consistency),
            "state": self.state,
            "score": _f(self.score),
            "evidence_version": (
                None if self.evidence_version is None else int(self.evidence_version)
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PatchReliability":
        def maybe_float(key: str) -> float | None:
            value = payload.get(key)
            return None if value is None else float(value)

        def maybe_int(key: str) -> int | None:
            value = payload.get(key)
            return None if value is None else int(value)

        return cls(
            patch_id=str(payload["patch_id"]),
            observation_count=int(payload.get("observation_count", 0)),
            valid_observation_count=int(payload.get("valid_observation_count", 0)),
            invalid_observation_count=int(payload.get("invalid_observation_count", 0)),
            independent_view_count=int(payload.get("independent_view_count", 0)),
            last_step=maybe_int("last_step"),
            valid_depth_ratio=maybe_float("valid_depth_ratio"),
            incidence_deg=maybe_float("incidence_deg"),
            density_per_m2=maybe_float("density_per_m2"),
            cross_view_median_m=maybe_float("cross_view_median_m"),
            cross_view_p90_m=maybe_float("cross_view_p90_m"),
            normal_consistency=maybe_float("normal_consistency"),
            state=str(payload.get("state", RELIABILITY_UNKNOWN)),
            score=maybe_float("score"),
            evidence_version=maybe_int("evidence_version"),
        )


@dataclass(frozen=True)
class ReliabilitySnapshot:
    episode_id: str
    updated_step: int
    map_version: int
    evidence_version: int
    patches: tuple[PatchReliability, ...]
    summary: Mapping[str, int] = field(default_factory=dict)
    schema_version: str = QUALITY_SCHEMA_VERSION

    def by_state(self) -> dict[str, int]:
        counts = {state: 0 for state in RELIABILITY_STATES}
        for patch in self.patches:
            counts[patch.state] = counts.get(patch.state, 0) + 1
        return counts

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "updated_step": int(self.updated_step),
            "map_version": int(self.map_version),
            "evidence_version": int(self.evidence_version),
            "patches": [patch.as_dict() for patch in self.patches],
            "summary": {str(k): int(v) for k, v in (self.summary or self.by_state()).items()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReliabilitySnapshot":
        patches = tuple(
            PatchReliability.from_dict(item) for item in (payload.get("patches") or [])
        )
        return cls(
            episode_id=str(payload.get("episode_id", "")),
            updated_step=int(payload.get("updated_step", 0)),
            map_version=int(payload.get("map_version", 0)),
            evidence_version=int(payload.get("evidence_version", 0)),
            patches=patches,
            summary={str(k): int(v) for k, v in (payload.get("summary") or {}).items()},
            schema_version=str(payload.get("schema_version", QUALITY_SCHEMA_VERSION)),
        )


@dataclass(frozen=True)
class PredictedQuality:
    candidate_id: str
    predicted_valid_depth_ratio: float | None
    predicted_working_distance_m: float | None
    predicted_incidence_quality: float | None
    predicted_visible_known_surface_m2: float | None
    predicted_sampling_density: float | None
    unknown_visible_fraction: float | None
    quality_vector: Mapping[str, float | None]
    prediction_confidence: float
    supporting_evidence: tuple[str, ...] = ()
    unavailable: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "predicted_valid_depth_ratio": _f(self.predicted_valid_depth_ratio),
            "predicted_working_distance_m": _f(self.predicted_working_distance_m),
            "predicted_incidence_quality": _f(self.predicted_incidence_quality),
            "predicted_visible_known_surface_m2": _f(
                self.predicted_visible_known_surface_m2
            ),
            "predicted_sampling_density": _f(self.predicted_sampling_density),
            "unknown_visible_fraction": _f(self.unknown_visible_fraction),
            "quality_vector": {str(k): _f(v) for k, v in self.quality_vector.items()},
            "prediction_confidence": float(self.prediction_confidence),
            "supporting_evidence": _as_list(self.supporting_evidence),
            "unavailable": _as_list(self.unavailable),
        }


__all__ = [
    "QUALITY_SCHEMA_VERSION",
    "AVAILABLE",
    "DEGRADED",
    "UNAVAILABLE",
    "STATUS_OK",
    "STATUS_DEGRADED",
    "STATUS_UNUSABLE",
    "RELIABILITY_UNKNOWN",
    "RELIABILITY_PROVISIONAL",
    "RELIABILITY_SUPPORTED",
    "RELIABILITY_INCONSISTENT",
    "RELIABILITY_STALE",
    "RELIABILITY_STATES",
    "QualityConfig",
    "SensorQualityReport",
    "GeometricQualityReport",
    "CrossViewReport",
    "PatchQualityStats",
    "ObservationQualityReport",
    "PatchReliability",
    "ReliabilitySnapshot",
    "PredictedQuality",
]
