"""Frozen data contracts for the M3-1 Agent Harness.

Every module of this package depends on this file and on nothing else inside
the harness.  Nothing here imports Isaac Sim, Open3D or ``m2b.platform``:
contracts must be constructible and testable from a plain Python process.

Ground rules encoded here
-------------------------
* Metres, radians, quaternions **wxyz** (project convention).
* Poses are :class:`rgbd_recon.transforms.Transform` with explicit frame ids.
* ``map_version`` is bumped only when a *valid* observation is fused.
* ``decision_step``, ``motion_step``, ``observation_count`` and
  ``valid_observation_count`` are four different counters and never alias.
* A value that has no computed basis is ``None``; never a placeholder number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence

from rgbd_recon.transforms import Transform

SCHEMA_VERSION = "m3-1.0"

# --------------------------------------------------------------------- enums


class VoxelStatus(str, Enum):
    """Cognitive status of one voxel, derived from map state only."""

    UNKNOWN = "UNKNOWN"
    OBSERVED_FREE = "OBSERVED_FREE"
    OBSERVED_SURFACE = "OBSERVED_SURFACE"


class RegionStatus(str, Enum):
    """Task-level status of one spatial region.

    ``UNRESOLVED`` is a *task* label, not an occupancy state: the region holds
    surface voxels that the map itself does not yet consider "done" (fewer than
    ``MapSpec.min_dirs`` separated observation directions).  It is derived from
    map data only, never from ground truth.
    """

    UNKNOWN = "UNKNOWN"
    OBSERVED = "OBSERVED"
    UNRESOLVED = "UNRESOLVED"


class EpisodeStatus(str, Enum):
    """Task-level episode state (the spec's ``SCANNING`` is ``RUNNING``)."""

    RUNNING = "RUNNING"
    STOP_PROPOSED = "STOP_PROPOSED"
    STOP_COMPLETE = "STOP_COMPLETE"
    STOP_BUDGET = "STOP_BUDGET"
    STOP_BLOCKED = "STOP_BLOCKED"
    STOP_NO_PROGRESS = "STOP_NO_PROGRESS"
    STOP_SENSOR_FAILURE = "STOP_SENSOR_FAILURE"


class DecisionAction(str, Enum):
    """What an external agent is allowed to ask for."""

    CONTINUE = "CONTINUE"
    REOBSERVE = "REOBSERVE"
    STOP_PROPOSED = "STOP_PROPOSED"


class DecisionSource(str, Enum):
    LEGACY_GREEDY = "LEGACY_GREEDY"
    FIXED_VIEW = "FIXED_VIEW"
    MOCK_AGENT = "MOCK_AGENT"
    EXTERNAL_AGENT = "EXTERNAL_AGENT"


class TraceEventType(str, Enum):
    EPISODE_START = "EPISODE_START"
    EPISODE_RESUMED = "EPISODE_RESUMED"
    OBSERVATION_CAPTURED = "OBSERVATION_CAPTURED"
    OBSERVATION_REJECTED = "OBSERVATION_REJECTED"
    MAP_UPDATED = "MAP_UPDATED"
    DECISION_MADE = "DECISION_MADE"
    ACTION_EXECUTED = "ACTION_EXECUTED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    STOP_PROPOSED = "STOP_PROPOSED"
    STOP_DECIDED = "STOP_DECIDED"
    SNAPSHOT_WRITTEN = "SNAPSHOT_WRITTEN"
    EVIDENCE_COMPUTED = "EVIDENCE_COMPUTED"
    EPISODE_END = "EPISODE_END"


class CompletionBasis(str, Enum):
    """Who is allowed to declare a terminal state."""

    NONE = "NONE"
    BUDGET = "BUDGET"
    COMPLETION_CONTROLLER = "COMPLETION_CONTROLLER"
    SENSOR = "SENSOR"
    BLOCKED = "BLOCKED"


# ------------------------------------------------------------------ payloads


@dataclass(frozen=True)
class MapUpdateResult:
    """Outcome of submitting one observation to the belief map.

    ``accepted`` is ``False`` for invalid observations; in that case
    ``map_version`` is the *unchanged* version and ``reason`` says why.
    """

    accepted: bool
    map_version: int
    reason: str | None = None
    hit_voxels: int = 0
    new_surface_voxels: int = 0
    new_free_voxels: int = 0
    observed_surface_voxels: int = 0
    regions_touched: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "map_version": int(self.map_version),
            "reason": self.reason,
            "hit_voxels": int(self.hit_voxels),
            "new_surface_voxels": int(self.new_surface_voxels),
            "new_free_voxels": int(self.new_free_voxels),
            "observed_surface_voxels": int(self.observed_surface_voxels),
            "regions_touched": list(self.regions_touched),
        }


@dataclass(frozen=True)
class ObservationRecord:
    """Level-1 raw-observation memory entry (metadata only; pixels on disk).

    ``artifacts`` maps a logical name (``rgb``, ``depth``, ``target_mask``,
    ``local_cloud``, ...) to a path relative to the memory root, so a reader
    never needs absolute paths.
    """

    observation_id: str
    episode_id: str
    index: int
    timestamp: float
    decision_step: int
    simulation_frame_id: int
    camera_pose: Transform
    pose_source: str
    robot_pose: Transform | None
    joint_positions_rad: tuple[float, ...]
    intrinsics: dict[str, Any]
    depth_range_m: tuple[float, float]
    observation_quality: dict[str, Any]
    semantic_status: str
    target_mask_source: str
    valid: bool
    invalid_reason: str | None
    map_version_before: int
    map_version_after: int
    depth_valid_pixels: int = 0
    target_valid_pixels: int = 0
    artifacts: Mapping[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "episode_id": self.episode_id,
            "index": int(self.index),
            "timestamp": float(self.timestamp),
            "decision_step": int(self.decision_step),
            "simulation_frame_id": int(self.simulation_frame_id),
            "camera_pose": self.camera_pose.as_dict(),
            "pose_source": self.pose_source,
            "robot_pose": None if self.robot_pose is None else self.robot_pose.as_dict(),
            "joint_positions_rad": list(self.joint_positions_rad),
            "intrinsics": dict(self.intrinsics),
            "depth_range_m": list(self.depth_range_m),
            "observation_quality": dict(self.observation_quality),
            "semantic_status": self.semantic_status,
            "target_mask_source": self.target_mask_source,
            "valid": bool(self.valid),
            "invalid_reason": self.invalid_reason,
            "map_version_before": int(self.map_version_before),
            "map_version_after": int(self.map_version_after),
            "depth_valid_pixels": int(self.depth_valid_pixels),
            "target_valid_pixels": int(self.target_valid_pixels),
            "artifacts": dict(self.artifacts),
        }


@dataclass(frozen=True)
class RegionSummary:
    """Region-level memory entry — the unit a VLM agent will read.

    ``confidence`` and ``confidence_basis`` stay ``None`` until a calibrated
    uncertainty model exists; do not fill them with guesses.
    """

    region_id: str
    status: RegionStatus
    observed_surface_count: int
    observation_count: int
    first_observed_step: int | None
    last_observed_step: int | None
    angular_diversity: float | None
    confidence: float | None
    confidence_basis: str | None
    frontier_voxel_count: int
    done_surface_count: int
    bounds_lo: tuple[float, float, float]
    bounds_hi: tuple[float, float, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "status": self.status.value,
            "observed_surface_count": int(self.observed_surface_count),
            "observation_count": int(self.observation_count),
            "first_observed_step": self.first_observed_step,
            "last_observed_step": self.last_observed_step,
            "angular_diversity": self.angular_diversity,
            "confidence": self.confidence,
            "confidence_basis": self.confidence_basis,
            "frontier_voxel_count": int(self.frontier_voxel_count),
            "done_surface_count": int(self.done_surface_count),
            "bounds_lo": list(self.bounds_lo),
            "bounds_hi": list(self.bounds_hi),
        }


@dataclass(frozen=True)
class MapSummary:
    """Global map digest.  Never carries voxel arrays."""

    map_version: int
    res_m: float
    bounds_lo: tuple[float, float, float]
    bounds_hi: tuple[float, float, float]
    dims: tuple[int, int, int]
    n_voxels: int
    n_surface: int
    n_done: int
    n_frontier: int
    n_free: int
    n_unknown: int
    est_coverage: float
    n_frames: int
    region_count: int = 0
    unresolved_region_count: int = 0
    unknown_region_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "map_version": int(self.map_version),
            "res_m": float(self.res_m),
            "bounds_lo": list(self.bounds_lo),
            "bounds_hi": list(self.bounds_hi),
            "dims": [int(x) for x in self.dims],
            "n_voxels": int(self.n_voxels),
            "n_surface": int(self.n_surface),
            "n_done": int(self.n_done),
            "n_frontier": int(self.n_frontier),
            "n_free": int(self.n_free),
            "n_unknown": int(self.n_unknown),
            "est_coverage": float(self.est_coverage),
            "n_frames": int(self.n_frames),
            "region_count": int(self.region_count),
            "unresolved_region_count": int(self.unresolved_region_count),
            "unknown_region_count": int(self.unknown_region_count),
        }


@dataclass(frozen=True)
class AgentStateSnapshot:
    """Level-3 task state: references and counters, not raw history."""

    run_id: str
    episode_id: str
    episode_status: EpisodeStatus
    map_version: int
    decision_step: int
    motion_step: int
    observation_count: int
    valid_observation_count: int
    invalid_observation_count: int
    current_camera_pose: Transform | None
    current_robot_pose: Transform | None
    last_action: dict[str, Any] | None
    last_execution_result: dict[str, Any] | None
    unresolved_regions: tuple[str, ...]
    completion_status: str
    updated_utc: str
    schema_version: str = SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "episode_id": self.episode_id,
            "episode_status": self.episode_status.value,
            "map_version": int(self.map_version),
            "decision_step": int(self.decision_step),
            "motion_step": int(self.motion_step),
            "observation_count": int(self.observation_count),
            "valid_observation_count": int(self.valid_observation_count),
            "invalid_observation_count": int(self.invalid_observation_count),
            "current_camera_pose": None if self.current_camera_pose is None else self.current_camera_pose.as_dict(),
            "current_robot_pose": None if self.current_robot_pose is None else self.current_robot_pose.as_dict(),
            "last_action": dict(self.last_action) if self.last_action else None,
            "last_execution_result": dict(self.last_execution_result) if self.last_execution_result else None,
            "unresolved_regions": list(self.unresolved_regions),
            "completion_status": self.completion_status,
            "updated_utc": self.updated_utc,
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True)
class TraceEvent:
    """One append-only execution-trace line (JSONL)."""

    event_id: str
    episode_id: str
    decision_step: int
    event_type: TraceEventType
    timestamp: str
    observation_id: str | None = None
    map_version_before: int | None = None
    map_version_after: int | None = None
    camera_pose: Transform | None = None
    robot_pose: Transform | None = None
    actual_new_points: int | None = None
    observation_status: str | None = None
    decision_source: DecisionSource | None = None
    action_result: str | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "episode_id": self.episode_id,
            "decision_step": int(self.decision_step),
            "event_type": self.event_type.value,
            "timestamp": self.timestamp,
            "observation_id": self.observation_id,
            "map_version_before": self.map_version_before,
            "map_version_after": self.map_version_after,
            "camera_pose": None if self.camera_pose is None else self.camera_pose.as_dict(),
            "robot_pose": None if self.robot_pose is None else self.robot_pose.as_dict(),
            "actual_new_points": self.actual_new_points,
            "observation_status": self.observation_status,
            "decision_source": None if self.decision_source is None else self.decision_source.value,
            "action_result": self.action_result,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class CandidateView:
    """One globally-scoped observation candidate.

    Produced by a :class:`GlobalViewpointProvider`; never by the legacy local
    NBV pool, which stays untouched.
    """

    candidate_id: str
    region_id: str | None
    camera_pose: Transform
    standoff_m: float | None = None
    source: str = "unknown"
    score: float | None = None
    feasible: bool | None = None
    rejection_reason: str | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "region_id": self.region_id,
            "camera_pose": self.camera_pose.as_dict(),
            "standoff_m": self.standoff_m,
            "source": self.source,
            "score": self.score,
            "feasible": self.feasible,
            "rejection_reason": self.rejection_reason,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating an external (future VLM) view decision."""

    ok: bool
    checks: Mapping[str, bool] = field(default_factory=dict)
    issues: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "checks": {k: bool(v) for k, v in self.checks.items()},
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class ViewDecision:
    """External agent decision, protocol-compatible with the M3-1 spec.

    The wire form uses ``orientation_xyzw`` because it is language-model
    friendly; internally the project keeps ``wxyz``.  Conversion happens in
    exactly one place (``viewpoint.view_decision_from_wire``).
    """

    decision_id: str
    action: DecisionAction
    target_region: str | None
    target_camera_pose: Transform | None
    map_version_used: int
    rationale: str = ""
    source: DecisionSource = DecisionSource.EXTERNAL_AGENT
    raw: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "action": self.action.value,
            "target_region": self.target_region,
            "target_camera_pose": None if self.target_camera_pose is None else self.target_camera_pose.as_dict(),
            "map_version_used": int(self.map_version_used),
            "rationale": self.rationale,
            "source": self.source.value,
            "raw": dict(self.raw),
        }


@dataclass(frozen=True)
class CompletionReport:
    """Outcome of the completion controller (interface only in M3-1)."""

    status: EpisodeStatus
    stop_allowed: bool
    basis: CompletionBasis
    reasons: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "stop_allowed": bool(self.stop_allowed),
            "basis": self.basis.value,
            "reasons": list(self.reasons),
            "evidence": dict(self.evidence),
        }


# ----------------------------------------------------------------- protocols


class BeliefMapProtocol(Protocol):
    """What the harness and the agent tools may assume about the belief map."""

    map_version: int

    def update_from_observation(
        self,
        observation,
        *,
        decision_step: int,
        observation_id: str,
        map_version_before: int,
        map_deltas: Mapping[str, int] | None = None,
    ) -> MapUpdateResult: ...

    def get_map_summary(self) -> MapSummary: ...

    def get_region_summary(self, region_id: str) -> RegionSummary: ...

    def get_region_summaries(self) -> tuple[RegionSummary, ...]: ...

    def get_unknown_regions(self) -> tuple[RegionSummary, ...]: ...

    def get_unresolved_regions(self) -> tuple[RegionSummary, ...]: ...

    def get_observation_history(self, region_id: str | None = None) -> tuple[dict[str, Any], ...]: ...

    def export_snapshot(self, output_dir) -> str: ...

    def restore_snapshot(self, snapshot_path) -> int: ...


class GlobalViewpointProtocol(Protocol):
    """Contract only: no global planner is implemented in M3-1."""

    def generate_candidates(self, belief_map, task_spec: Mapping[str, Any]): ...

    def validate_candidate(self, candidate: CandidateView, robot_state): ...

    def get_candidate_summary(self, candidates: Sequence[CandidateView]) -> dict[str, Any]: ...


class CompletionControllerProtocol(Protocol):
    """Contract only: decides whether a scan may be declared complete."""

    def evaluate(
        self,
        *,
        belief_map,
        agent_state: AgentStateSnapshot,
        budget_exhausted: bool = False,
        sensor_healthy: bool = True,
        feasible_candidates: int | None = None,
    ) -> CompletionReport: ...
