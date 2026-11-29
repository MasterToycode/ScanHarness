"""Unified world-model types for M3-2.2.

Three layers, three versions, one container
-------------------------------------------
The harness has exactly one target reconstruction map, one environment map and
one robot/sensor state.  This module freezes that structure as plain dataclasses
so that a later VLM adapter never touches ``VoxelMap`` internals.

Design rules (deliberate, and checked by tests):

* ``UNKNOWN`` is a first-class state: it is never counted as free space and never
  counted as observed surface.
* No ground-truth field exists anywhere in this module.  ``poses.ground_truth``
  from the simulator is dropped at the adapter boundary.
* Anything the simulator does not measure (base velocity, joint velocity, pose
  covariance) is ``None`` with an explicit ``unavailable`` entry, never zero.
* Every layer carries its own version; the container carries all three plus the
  evidence version so a decision can be checked for staleness.

The container is intentionally *summary-only*: point clouds, voxel arrays and
depth images stay in the harness and are referenced by relative path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

WORLD_SCHEMA_VERSION = "m3-2.2.world.1"

LAYER_TARGET = "target_reconstruction"
LAYER_ENVIRONMENT = "global_environment"
LAYER_ROBOT = "robot_sensor"

STATUS_AVAILABLE = "available"
STATUS_DEGRADED = "degraded"
STATUS_UNAVAILABLE = "unavailable"
LAYER_STATUSES = (STATUS_AVAILABLE, STATUS_DEGRADED, STATUS_UNAVAILABLE)


def _as_float_array(values: Any) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _as_matrix(value: Any) -> tuple[tuple[float, ...], ...] | None:
    if value is None:
        return None
    rows = []
    for row in value:
        rows.append(_as_float_array(row))
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ValueError("a pose matrix must be 4x4")
    return tuple(rows)


@dataclass(frozen=True)
class LayerMeta:
    """Provenance for one layer snapshot."""

    layer: str
    version: int
    status: str = STATUS_AVAILABLE
    source: str = ""
    updated_utc: str = ""
    unavailable: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.layer not in (LAYER_TARGET, LAYER_ENVIRONMENT, LAYER_ROBOT):
            raise ValueError(f"unknown layer {self.layer!r}")
        if self.status not in LAYER_STATUSES:
            raise ValueError(f"unknown layer status {self.status!r}")
        if int(self.version) < 0:
            raise ValueError("layer version must be >= 0")

    def as_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "version": int(self.version),
            "status": self.status,
            "source": self.source,
            "updated_utc": self.updated_utc,
            "unavailable": list(self.unavailable),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class FrontierSummary:
    """One frontier bin, as the agent sees it."""

    frontier_id: str
    kind: str  # "surface" | "free_unknown"
    count: int
    centroid_world_m: tuple[float, float, float]
    mean_undone_fraction: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "frontier_id": self.frontier_id,
            "kind": self.kind,
            "count": int(self.count),
            "centroid_world_m": list(self.centroid_world_m),
            "mean_undone_fraction": self.mean_undone_fraction,
        }


@dataclass(frozen=True)
class PatchSummary:
    """Compact per-patch view; the full evidence lives in the sidecar."""

    patch_id: str
    centroid_world_m: tuple[float, float, float]
    voxel_count: int
    status: str
    completeness_score: float | None = None
    reliability_score: float | None = None
    undone_fraction: float | None = None
    support_observations: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "centroid_world_m": list(self.centroid_world_m),
            "voxel_count": int(self.voxel_count),
            "status": self.status,
            "completeness_score": self.completeness_score,
            "reliability_score": self.reliability_score,
            "undone_fraction": self.undone_fraction,
            "support_observations": self.support_observations,
        }


@dataclass(frozen=True)
class TargetLayerSnapshot:
    """Layer 1: the object being reconstructed."""

    meta: LayerMeta
    res_m: float
    bounds_lo_m: tuple[float, float, float]
    bounds_hi_m: tuple[float, float, float]
    dims: tuple[int, int, int]
    surface_voxels: int
    done_voxels: int
    free_voxels: int
    frontier_voxels: int
    est_coverage: float | None
    pointcloud_ref: str | None
    accumulated_points: int
    region_count: int
    observed_regions: tuple[Mapping[str, Any], ...] = ()
    unknown_regions: tuple[Mapping[str, Any], ...] = ()
    frontier_bins: tuple[FrontierSummary, ...] = ()
    patches: tuple[PatchSummary, ...] = ()
    patch_count: int = 0
    patches_truncated: bool = False
    uncertainty: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.res_m <= 0:
            raise ValueError("res_m must be positive")
        if self.pointcloud_ref is not None and ":" in str(self.pointcloud_ref) and (
            "\\" in str(self.pointcloud_ref) or str(self.pointcloud_ref).startswith("/")
        ):
            raise ValueError("pointcloud_ref must be a relative reference, not an absolute path")

    def as_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta.as_dict(),
            "res_m": float(self.res_m),
            "bounds_lo_m": list(self.bounds_lo_m),
            "bounds_hi_m": list(self.bounds_hi_m),
            "dims": list(self.dims),
            "surface_voxels": int(self.surface_voxels),
            "done_voxels": int(self.done_voxels),
            "free_voxels": int(self.free_voxels),
            "frontier_voxels": int(self.frontier_voxels),
            "est_coverage": self.est_coverage,
            "pointcloud_ref": self.pointcloud_ref,
            "accumulated_points": int(self.accumulated_points),
            "region_count": int(self.region_count),
            "observed_regions": [dict(r) for r in self.observed_regions],
            "unknown_regions": [dict(r) for r in self.unknown_regions],
            "frontier_bins": [f.as_dict() for f in self.frontier_bins],
            "patches": [p.as_dict() for p in self.patches],
            "patch_count": int(self.patch_count),
            "patches_truncated": bool(self.patches_truncated),
            "uncertainty": dict(self.uncertainty),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class EnvironmentLayerSnapshot:
    """Layer 2: the workspace around the target (never merged with layer 1)."""

    meta: LayerMeta
    res_m: float
    bounds_lo_m: tuple[float, float, float]
    bounds_hi_m: tuple[float, float, float]
    dims: tuple[int, int, int]
    occupied_voxels: int
    free_voxels: int
    unknown_voxels: int
    unknown_fraction: float | None
    obstacle_count: int
    obstacle_z_lo_m: float
    obstacle_z_hi_m: float
    obstacle_bbox_lo_m: tuple[float, float, float] | None = None
    obstacle_bbox_hi_m: tuple[float, float, float] | None = None
    floor_voxels: int = 0
    elevated_voxels: int = 0
    support_objects_identified: bool = False
    workspace_bounds_lo_m: tuple[float, float, float] | None = None
    workspace_bounds_hi_m: tuple[float, float, float] | None = None
    robot_footprint_radius_m: float | None = None
    target_clearance_m: float | None = None
    occupancy_ref: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.res_m <= 0:
            raise ValueError("res_m must be positive")
        for name in ("occupied_voxels", "free_voxels", "unknown_voxels"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.unknown_fraction is not None and not (0.0 <= self.unknown_fraction <= 1.0):
            raise ValueError("unknown_fraction must be within [0, 1]")

    def as_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta.as_dict(),
            "res_m": float(self.res_m),
            "bounds_lo_m": list(self.bounds_lo_m),
            "bounds_hi_m": list(self.bounds_hi_m),
            "dims": list(self.dims),
            "occupancy_summary": {
                "occupied_voxels": int(self.occupied_voxels),
                "free_voxels": int(self.free_voxels),
                "unknown_voxels": int(self.unknown_voxels),
                "unknown_fraction": self.unknown_fraction,
            },
            "obstacles": {
                "count": int(self.obstacle_count),
                "z_band_m": [float(self.obstacle_z_lo_m), float(self.obstacle_z_hi_m)],
                "bbox_lo_m": None if self.obstacle_bbox_lo_m is None else list(self.obstacle_bbox_lo_m),
                "bbox_hi_m": None if self.obstacle_bbox_hi_m is None else list(self.obstacle_bbox_hi_m),
            },
            "support_objects": {
                "identified": bool(self.support_objects_identified),
                "floor_voxels": int(self.floor_voxels),
                "elevated_voxels": int(self.elevated_voxels),
                "note": (
                    "no semantic labels for stands/supports; counts are geometric only"
                    if not self.support_objects_identified
                    else "identified from simulator semantic labels"
                ),
            },
            "workspace_bounds_lo_m": None if self.workspace_bounds_lo_m is None else list(self.workspace_bounds_lo_m),
            "workspace_bounds_hi_m": None if self.workspace_bounds_hi_m is None else list(self.workspace_bounds_hi_m),
            "robot_footprint_radius_m": self.robot_footprint_radius_m,
            "target_clearance_m": self.target_clearance_m,
            "occupancy_ref": self.occupancy_ref,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RobotSensorState:
    """Layer 3: base, arm, camera and the transforms between them."""

    meta: LayerMeta
    base_position_m: tuple[float, float, float]
    base_yaw_rad: float
    base_pose_world: tuple[tuple[float, ...], ...]
    base_velocity_mps: float | None
    base_angular_velocity_radps: float | None
    joint_positions_rad: tuple[float, ...]
    joint_velocities_radps: tuple[float, ...] | None
    joint_limit_margin_rad: float | None
    ee_pose_world: tuple[tuple[float, ...], ...] | None
    camera_pose_world_optical: tuple[tuple[float, ...], ...]
    camera_intrinsics: Mapping[str, float]
    camera_extrinsics_translation_m: tuple[float, float, float]
    camera_timestamp_s: float
    observation_valid: bool
    frame_age_steps: int | None
    depth_valid_ratio: float | None
    transforms: Mapping[str, tuple[tuple[float, ...], ...] | None] = field(default_factory=dict)
    commanded_camera_pose_world_optical: tuple[tuple[float, ...], ...] | None = None
    pose_uncertainty_m: float | None = None
    execution_status: str | None = None
    last_execution: Mapping[str, Any] = field(default_factory=dict)
    consistency: Mapping[str, Any] = field(default_factory=dict)
    unavailable: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("base_pose_world", "camera_pose_world_optical"):
            matrix = getattr(self, name)
            if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
                raise ValueError(f"{name} must be 4x4")
        if self.base_velocity_mps is not None and not (self.base_velocity_mps >= 0.0):
            raise ValueError("base_velocity_mps must be >= 0 when present")
        if self.pose_uncertainty_m is not None and not (self.pose_uncertainty_m >= 0.0):
            raise ValueError("pose_uncertainty_m must be >= 0 when present")

    def as_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta.as_dict(),
            "base_pose": {
                "position_m": list(self.base_position_m),
                "yaw_rad": float(self.base_yaw_rad),
                "matrix_world_base": [list(r) for r in self.base_pose_world],
                "linear_velocity_mps": self.base_velocity_mps,
                "angular_velocity_radps": self.base_angular_velocity_radps,
            },
            "arm": {
                "joint_positions_rad": list(self.joint_positions_rad),
                "joint_velocities_radps": None if self.joint_velocities_radps is None else list(self.joint_velocities_radps),
                "joint_limit_margin_rad": self.joint_limit_margin_rad,
                "end_effector_pose_world": None if self.ee_pose_world is None else [list(r) for r in self.ee_pose_world],
            },
            "camera": {
                "pose_world_optical": [list(r) for r in self.camera_pose_world_optical],
                "intrinsics": {k: float(v) for k, v in self.camera_intrinsics.items()},
                "extrinsics_translation_m": list(self.camera_extrinsics_translation_m),
                "timestamp_s": float(self.camera_timestamp_s),
                "observation_valid": bool(self.observation_valid),
                "frame_age_steps": self.frame_age_steps,
                "depth_valid_ratio": self.depth_valid_ratio,
            },
            "transforms": {
                key: None if value is None else [list(r) for r in value]
                for key, value in self.transforms.items()
            },
            "commanded_camera_pose_world_optical": (
                None
                if self.commanded_camera_pose_world_optical is None
                else [list(r) for r in self.commanded_camera_pose_world_optical]
            ),
            "pose_uncertainty_m": self.pose_uncertainty_m,
            "execution_status": self.execution_status,
            "last_execution": dict(self.last_execution),
            "consistency": dict(self.consistency),
            "unavailable": list(self.unavailable),
        }


@dataclass(frozen=True)
class WorldState:
    """All three layers at one decision point."""

    schema_version: str
    episode_id: str
    run_id: str
    decision_step: int
    map_version: int
    env_version: int
    state_version: int
    evidence_version: int
    updated_utc: str
    target: TargetLayerSnapshot
    environment: EnvironmentLayerSnapshot
    robot_sensor: RobotSensorState
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("map_version", "env_version", "state_version", "evidence_version"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "decision_step": int(self.decision_step),
            "versions": {
                "map_version": int(self.map_version),
                "env_version": int(self.env_version),
                "state_version": int(self.state_version),
                "evidence_version": int(self.evidence_version),
            },
            "target": self.target.as_dict(),
            "environment": self.environment.as_dict(),
            "robot_sensor": self.robot_sensor.as_dict(),
            "notes": list(self.notes),
        }


__all__ = [
    "WORLD_SCHEMA_VERSION",
    "LAYER_TARGET",
    "LAYER_ENVIRONMENT",
    "LAYER_ROBOT",
    "STATUS_AVAILABLE",
    "STATUS_DEGRADED",
    "STATUS_UNAVAILABLE",
    "LayerMeta",
    "FrontierSummary",
    "PatchSummary",
    "TargetLayerSnapshot",
    "EnvironmentLayerSnapshot",
    "RobotSensorState",
    "WorldState",
]
