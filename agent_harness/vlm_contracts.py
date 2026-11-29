"""Frozen VLM I/O contracts for the M3-2 scanning agent (batch 1).

Scope: this module only *describes* what a future VLM sees and what it may
answer.  It is intentionally free of Isaac, NumPy and policy code so that a
mock agent, a local-greedy baseline and a real VLM can all target the same
objects.

Hard rules encoded here:

* ``ScanContext`` never contains ground truth.  ``gt_present`` must be False
  and :func:`validate_context` rejects a context that claims otherwise.
* ``ScanDecision`` never contains motion/control output (base velocity, wheel
  speeds, joint angles, trajectories).  Those belong to the Motion Backend.
  :func:`validate_decision` rejects them and names the offending field.
* A ``STOP_PROPOSED`` decision must carry evidence and is not a completion
  proof; it only becomes a stop when the completion controller (M3-1) accepts
  it against the same evidence.
* Decisions are stamped with ``based_on_map_version``; a decision computed from
  an older map is rejected by :func:`validate_decision`.

Version: ``VLM_CONTRACT_VERSION`` changes only on breaking field changes.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

VLM_CONTRACT_VERSION = "m3-2.scan-io.1"

#: Any field matching these fragments is a control output and is forbidden in a
#: decision.  The check is substring-based so it also catches future aliases.
FORBIDDEN_CONTROL_FIELDS: tuple[str, ...] = (
    "velocity", "velocit", "wheel", "speed", "joint", "torque", "trajectory",
    "waypoint", "control", "throttle", "angular", "linear", "steer", "twist",
)


class ScanAction(str, enum.Enum):
    """What the agent asks for next.  No action implies a control command."""

    CONTINUE = "CONTINUE"
    SELECT_VIEW = "SELECT_VIEW"
    VERIFY_REGION = "VERIFY_REGION"
    STOP_PROPOSED = "STOP_PROPOSED"
    UNCERTAIN = "UNCERTAIN"


class EvidenceFamily(str, enum.Enum):
    COMPLETENESS = "completeness"
    RELIABILITY = "reliability"
    EXPLORATION = "exploration"


@dataclass(frozen=True)
class EvidenceSummary:
    """Bounded view of one evidence family for the context window.

    Full per-patch evidence lives in the sidecar; the context carries only the
    aggregate metrics, the worst patches and the frontier/direction bins, so a
    VLM prompt stays under a fixed budget.
    """

    family: EvidenceFamily
    aggregates: dict[str, dict[str, Any]] = field(default_factory=dict)
    worst_patches: tuple[dict[str, Any], ...] = ()
    unavailable_metrics: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "family": self.family.value,
            "aggregates": dict(self.aggregates),
            "worst_patches": list(self.worst_patches),
            "unavailable_metrics": list(self.unavailable_metrics),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceSummary":
        return cls(
            family=EvidenceFamily(payload["family"]),
            aggregates={str(k): dict(v) for k, v in (payload.get("aggregates") or {}).items()},
            worst_patches=tuple(dict(p) for p in payload.get("worst_patches") or ()),
            unavailable_metrics=tuple(payload.get("unavailable_metrics") or ()),
        )


@dataclass(frozen=True)
class ObservationRef:
    """Reference to the current RGB-D sample and its validity bookkeeping."""

    observation_id: str
    simulation_frame_id: int
    depth_artifact: str
    rgb_artifact: str | None = None
    target_mask_artifact: str | None = None
    intrinsics: dict[str, float] = field(default_factory=dict)
    valid_depth_ratio: float | None = None
    valid_target_pixels: int | None = None
    observation_valid: bool = True
    invalid_reason: str | None = None
    pose_source: str = "sim_actual_fk"

    def as_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "simulation_frame_id": int(self.simulation_frame_id),
            "depth_artifact": self.depth_artifact,
            "rgb_artifact": self.rgb_artifact,
            "target_mask_artifact": self.target_mask_artifact,
            "intrinsics": dict(self.intrinsics),
            "valid_depth_ratio": self.valid_depth_ratio,
            "valid_target_pixels": self.valid_target_pixels,
            "observation_valid": bool(self.observation_valid),
            "invalid_reason": self.invalid_reason,
            "pose_source": self.pose_source,
        }


@dataclass(frozen=True)
class RenderRef:
    """One multi-view render of the accumulated cloud (image reference only)."""

    view_id: str
    path: str
    camera_pose_world_optical: tuple[tuple[float, ...], ...]
    width: int
    height: int
    point_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "view_id": self.view_id,
            "path": self.path,
            "camera_pose_world_optical": [[float(v) for v in row] for row in self.camera_pose_world_optical],
            "width": int(self.width),
            "height": int(self.height),
            "point_count": int(self.point_count),
        }


@dataclass(frozen=True)
class CandidateProposal:
    """A candidate observation pose with predicted quality improvement."""

    candidate_id: str
    camera_pose_world_optical: tuple[tuple[float, ...], ...]
    predicted_surface_gain: int
    predicted_free_unknown_gain: int
    predicted_total_gain: float
    target_patch_ids: tuple[str, ...] = ()
    frontier_ids: tuple[str, ...] = ()
    feasible: bool | None = None
    feasibility_reason: str | None = None
    target_region_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "camera_pose_world_optical": [[float(v) for v in row] for row in self.camera_pose_world_optical],
            "predicted_surface_gain": int(self.predicted_surface_gain),
            "predicted_free_unknown_gain": int(self.predicted_free_unknown_gain),
            "predicted_total_gain": float(self.predicted_total_gain),
            "target_patch_ids": list(self.target_patch_ids),
            "frontier_ids": list(self.frontier_ids),
            "target_region_ids": list(self.target_region_ids),
            "feasible": self.feasible,
            "feasibility_reason": self.feasibility_reason,
        }


@dataclass(frozen=True)
class ObservationGain:
    """What a past observation actually bought (map-derived, never GT)."""

    observation_id: str
    decision_step: int
    valid: bool
    new_surface_voxels: int
    new_free_voxels: int
    map_version_after: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "decision_step": int(self.decision_step),
            "valid": bool(self.valid),
            "new_surface_voxels": int(self.new_surface_voxels),
            "new_free_voxels": int(self.new_free_voxels),
            "map_version_after": int(self.map_version_after),
        }


@dataclass
class ScanContext:
    """Everything the VLM may read at one decision point.

    ``evidence`` holds the three families; ``candidate_proposals`` is what the
    Global Viewpoint layer currently believes is worth looking at.  The agent
    may answer with any decision, including UNCERTAIN, without touching the
    robot.
    """

    contract_version: str
    episode_id: str
    run_id: str
    decision_step: int
    map_version: int
    observation: ObservationRef
    camera_pose_world_optical: dict[str, Any]
    robot_state: dict[str, Any]
    accumulated_cloud_ref: str | None
    accumulated_point_count: int
    render_refs: tuple[RenderRef, ...]
    evidence: dict[str, EvidenceSummary]
    candidate_proposals: tuple[CandidateProposal, ...]
    observation_history: tuple[ObservationGain, ...]
    region_hint: dict[str, Any] = field(default_factory=dict)
    gt_present: bool = False
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "decision_step": int(self.decision_step),
            "map_version": int(self.map_version),
            "observation": self.observation.as_dict(),
            "camera_pose_world_optical": dict(self.camera_pose_world_optical),
            "robot_state": dict(self.robot_state),
            "accumulated_cloud_ref": self.accumulated_cloud_ref,
            "accumulated_point_count": int(self.accumulated_point_count),
            "render_refs": [r.as_dict() for r in self.render_refs],
            "evidence": {k: v.as_dict() for k, v in self.evidence.items()},
            "candidate_proposals": [c.as_dict() for c in self.candidate_proposals],
            "observation_history": [h.as_dict() for h in self.observation_history],
            "region_hint": dict(self.region_hint),
            "gt_present": bool(self.gt_present),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScanContext":
        obs = payload["observation"]
        return cls(
            contract_version=str(payload.get("contract_version", VLM_CONTRACT_VERSION)),
            episode_id=str(payload.get("episode_id", "")),
            run_id=str(payload.get("run_id", "")),
            decision_step=int(payload.get("decision_step", 0)),
            map_version=int(payload.get("map_version", 0)),
            observation=ObservationRef(
                observation_id=str(obs["observation_id"]),
                simulation_frame_id=int(obs.get("simulation_frame_id", 0)),
                depth_artifact=str(obs.get("depth_artifact", "")),
                rgb_artifact=obs.get("rgb_artifact"),
                target_mask_artifact=obs.get("target_mask_artifact"),
                intrinsics={str(k): float(v) for k, v in (obs.get("intrinsics") or {}).items()},
                valid_depth_ratio=obs.get("valid_depth_ratio"),
                valid_target_pixels=obs.get("valid_target_pixels"),
                observation_valid=bool(obs.get("observation_valid", True)),
                invalid_reason=obs.get("invalid_reason"),
                pose_source=str(obs.get("pose_source", "sim_actual_fk")),
            ),
            camera_pose_world_optical=dict(payload.get("camera_pose_world_optical") or {}),
            robot_state=dict(payload.get("robot_state") or {}),
            accumulated_cloud_ref=payload.get("accumulated_cloud_ref"),
            accumulated_point_count=int(payload.get("accumulated_point_count", 0)),
            render_refs=tuple(
                RenderRef(
                    view_id=str(r["view_id"]), path=str(r["path"]),
                    camera_pose_world_optical=tuple(tuple(float(v) for v in row) for row in r["camera_pose_world_optical"]),
                    width=int(r["width"]), height=int(r["height"]), point_count=int(r["point_count"]),
                )
                for r in payload.get("render_refs") or ()
            ),
            evidence={str(k): EvidenceSummary.from_dict(v) for k, v in (payload.get("evidence") or {}).items()},
            candidate_proposals=tuple(
                CandidateProposal(
                    candidate_id=str(c["candidate_id"]),
                    camera_pose_world_optical=tuple(tuple(float(v) for v in row) for row in c["camera_pose_world_optical"]),
                    predicted_surface_gain=int(c.get("predicted_surface_gain", 0)),
                    predicted_free_unknown_gain=int(c.get("predicted_free_unknown_gain", 0)),
                    predicted_total_gain=float(c.get("predicted_total_gain", 0.0)),
                    target_patch_ids=tuple(c.get("target_patch_ids") or ()),
                    frontier_ids=tuple(c.get("frontier_ids") or ()),
                    feasible=c.get("feasible"),
                    feasibility_reason=c.get("feasibility_reason"),
                )
                for c in payload.get("candidate_proposals") or ()
            ),
            observation_history=tuple(
                ObservationGain(
                    observation_id=str(h["observation_id"]), decision_step=int(h.get("decision_step", 0)),
                    valid=bool(h.get("valid", True)), new_surface_voxels=int(h.get("new_surface_voxels", 0)),
                    new_free_voxels=int(h.get("new_free_voxels", 0)),
                    map_version_after=int(h.get("map_version_after", 0)),
                )
                for h in payload.get("observation_history") or ()
            ),
            region_hint=dict(payload.get("region_hint") or {}),
            gt_present=bool(payload.get("gt_present", False)),
            notes=tuple(payload.get("notes") or ()),
        )


@dataclass(frozen=True)
class EvidenceClaim:
    """One sentence of the decision's justification, tied to a measured value."""

    claim: str
    metric_id: str
    value: float | None
    unit: str
    threshold: float | None = None
    source: str = "evidence_snapshot"

    def as_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "metric_id": self.metric_id,
            "value": self.value,
            "unit": self.unit,
            "threshold": self.threshold,
            "source": self.source,
        }


@dataclass(frozen=True)
class StopEvidence:
    """Why the agent proposes stopping -- plus what is still known to be open.

    ``blocking_conditions`` must be empty for a defensible stop.  ``verified``
    lists evidence actually checked; ``unverified`` names what the agent could
    not check (advisory for the completion controller).
    """

    summary: str
    verified: tuple[str, ...] = ()
    unverified: tuple[str, ...] = ()
    blocking_conditions: tuple[str, ...] = ()
    remaining_unknown_frontier_count: int | None = None
    remaining_undone_fraction: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "verified": list(self.verified),
            "unverified": list(self.unverified),
            "blocking_conditions": list(self.blocking_conditions),
            "remaining_unknown_frontier_count": self.remaining_unknown_frontier_count,
            "remaining_undone_fraction": self.remaining_undone_fraction,
        }


@dataclass
class ScanDecision:
    """The agent's answer.  Never a control command; always map-versioned."""

    contract_version: str
    action: ScanAction
    based_on_map_version: int
    target_patch_ids: tuple[str, ...] = ()
    target_frontier_ids: tuple[str, ...] = ()
    target_region_ids: tuple[str, ...] = ()
    candidate_id: str | None = None
    suggested_camera_pose_world_optical: tuple[tuple[float, ...], ...] | None = None
    claims: tuple[EvidenceClaim, ...] = ()
    stop_evidence: StopEvidence | None = None
    rationale: str = ""
    uncertainty_reason: str | None = None
    agent_name: str = "unknown"

    def as_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "action": self.action.value,
            "based_on_map_version": int(self.based_on_map_version),
            "target_patch_ids": list(self.target_patch_ids),
            "target_frontier_ids": list(self.target_frontier_ids),
            "target_region_ids": list(self.target_region_ids),
            "candidate_id": self.candidate_id,
            "suggested_camera_pose_world_optical": None
            if self.suggested_camera_pose_world_optical is None
            else [[float(v) for v in row] for row in self.suggested_camera_pose_world_optical],
            "claims": [c.as_dict() for c in self.claims],
            "stop_evidence": None if self.stop_evidence is None else self.stop_evidence.as_dict(),
            "rationale": self.rationale,
            "uncertainty_reason": self.uncertainty_reason,
            "agent_name": self.agent_name,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScanDecision":
        stop = payload.get("stop_evidence")
        return cls(
            contract_version=str(payload.get("contract_version", VLM_CONTRACT_VERSION)),
            action=ScanAction(payload["action"]),
            based_on_map_version=int(payload.get("based_on_map_version", -1)),
            target_patch_ids=tuple(payload.get("target_patch_ids") or ()),
            target_frontier_ids=tuple(payload.get("target_frontier_ids") or ()),
            target_region_ids=tuple(payload.get("target_region_ids") or ()),
            candidate_id=payload.get("candidate_id"),
            suggested_camera_pose_world_optical=payload.get("suggested_camera_pose_world_optical"),
            claims=tuple(
                EvidenceClaim(
                    claim=str(c.get("claim", "")), metric_id=str(c.get("metric_id", "")),
                    value=c.get("value"), unit=str(c.get("unit", "")), threshold=c.get("threshold"),
                    source=str(c.get("source", "evidence_snapshot")),
                )
                for c in payload.get("claims") or ()
            ),
            stop_evidence=None if stop is None else StopEvidence(
                summary=str(stop.get("summary", "")),
                verified=tuple(stop.get("verified") or ()),
                unverified=tuple(stop.get("unverified") or ()),
                blocking_conditions=tuple(stop.get("blocking_conditions") or ()),
                remaining_unknown_frontier_count=stop.get("remaining_unknown_frontier_count"),
                remaining_undone_fraction=stop.get("remaining_undone_fraction"),
            ),
            rationale=str(payload.get("rationale", "")),
            uncertainty_reason=payload.get("uncertainty_reason"),
            agent_name=str(payload.get("agent_name", "unknown")),
        )


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _forbidden_hits(payload: Any, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_path = f"{path}.{key}" if path else str(key)
            lowered = str(key).lower()
            if any(fragment in lowered for fragment in FORBIDDEN_CONTROL_FIELDS):
                hits.append(key_path)
            hits.extend(_forbidden_hits(value, key_path))
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            hits.extend(_forbidden_hits(value, f"{path}[{index}]"))
    return hits


def validate_context(context: ScanContext) -> list[str]:
    """Return a list of contract violations (empty means valid)."""

    errors: list[str] = []
    if context.gt_present:
        errors.append("ScanContext must not carry ground truth (gt_present=True)")
    if context.contract_version != VLM_CONTRACT_VERSION:
        errors.append(f"context contract_version {context.contract_version!r} != {VLM_CONTRACT_VERSION!r}")
    if context.map_version < 0:
        errors.append("map_version must be >= 0")
    if not context.observation.observation_id:
        errors.append("observation.observation_id is empty")
    missing = [name for name in ("completeness", "reliability", "exploration") if name not in context.evidence]
    if missing:
        errors.append(f"context is missing evidence families: {missing}")
    # ``robot_state`` is an *observation* (measured joint angles and poses), not
    # a command.  The control-field rule exists so the agent cannot emit motion
    # control, and that is enforced on ScanDecision below; scanning the measured
    # state here would reject every context that reports the robot honestly.
    payload = dict(context.as_dict())
    payload.pop("robot_state", None)
    hits = _forbidden_hits(payload)
    if hits:
        errors.append(f"ScanContext contains control-like fields: {hits[:5]}")
    return errors


def validate_decision(decision: ScanDecision, context: ScanContext) -> list[str]:
    """Return contract violations for a decision against its context.

    These are *contract* checks, not feasibility checks: no IK, no collision,
    no completion-controller policy.  A valid decision may still be rejected by
    the Motion Backend or the completion controller -- that is by design.
    """

    errors: list[str] = []
    if decision.contract_version != VLM_CONTRACT_VERSION:
        errors.append(f"decision contract_version {decision.contract_version!r} != {VLM_CONTRACT_VERSION!r}")
    if decision.based_on_map_version != context.map_version:
        errors.append(
            f"decision based_on_map_version {decision.based_on_map_version} != context map_version {context.map_version}"
        )
    hits = _forbidden_hits(decision.as_dict())
    if hits:
        errors.append(f"ScanDecision contains control outputs: {hits[:5]}")

    known_candidates = {c.candidate_id for c in context.candidate_proposals}
    known_patches = set(context.region_hint.get("patch_ids") or ()) or None
    known_frontiers = {f for f in context.region_hint.get("frontier_ids") or ()}

    action = decision.action
    if action is ScanAction.SELECT_VIEW:
        if decision.candidate_id is None and decision.suggested_camera_pose_world_optical is None:
            errors.append("SELECT_VIEW needs candidate_id or suggested_camera_pose_world_optical")
        if decision.candidate_id is not None and decision.candidate_id not in known_candidates:
            errors.append(f"SELECT_VIEW candidate_id {decision.candidate_id!r} not in context candidates")
    elif action is ScanAction.VERIFY_REGION:
        if not decision.target_patch_ids and not decision.target_region_ids:
            errors.append("VERIFY_REGION needs target_patch_ids or target_region_ids")
    elif action is ScanAction.STOP_PROPOSED:
        if decision.stop_evidence is None:
            errors.append("STOP_PROPOSED needs stop_evidence")
        elif decision.stop_evidence.blocking_conditions:
            errors.append(
                "STOP_PROPOSED has blocking_conditions: " + "; ".join(decision.stop_evidence.blocking_conditions)
            )
    elif action is ScanAction.UNCERTAIN:
        if not decision.uncertainty_reason:
            errors.append("UNCERTAIN needs uncertainty_reason")

    if known_patches is not None:
        unknown_patches = [p for p in decision.target_patch_ids if p not in known_patches]
        if unknown_patches:
            errors.append(f"target_patch_ids not in context: {unknown_patches[:5]}")
    if known_frontiers:
        unknown_frontiers = [f for f in decision.target_frontier_ids if f not in known_frontiers]
        if unknown_frontiers:
            errors.append(f"target_frontier_ids not in context: {unknown_frontiers[:5]}")
    return errors


def assert_valid_decision(decision: ScanDecision, context: ScanContext) -> ScanDecision:
    errors = validate_decision(decision, context)
    if errors:
        raise ValueError("invalid ScanDecision: " + " | ".join(errors))
    return decision


__all__ = [
    "VLM_CONTRACT_VERSION",
    "FORBIDDEN_CONTROL_FIELDS",
    "ScanAction",
    "EvidenceFamily",
    "EvidenceSummary",
    "ObservationRef",
    "RenderRef",
    "CandidateProposal",
    "ObservationGain",
    "ScanContext",
    "EvidenceClaim",
    "StopEvidence",
    "ScanDecision",
    "validate_context",
    "validate_decision",
    "assert_valid_decision",
]
