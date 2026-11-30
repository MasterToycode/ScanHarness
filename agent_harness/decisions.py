"""Frozen ScanDecision contract (v2) and its validator for M3-2.2.

The agent may only express *intent about where to look*: pick a checked
candidate, ask for a region to be revisited, ask the harness to expand its
candidate set, or recommend stopping.  It never emits joint angles, wheel
speeds, velocities or trajectories -- and the validator enforces that by
scanning the whole serialized decision for control-like keys.

Five actions
------------
``SELECT_VIEW``       pick an existing, feasibility-checked candidate
``REVISIT_REGION``    ask for a new look at named patches (harness makes the view)
``EXPAND_CANDIDATES`` current candidate pool is insufficient (no raw XYZ accepted)
``STOP_COMPLETE``     reconstruction requirements met, evidence cited
``STOP_BLOCKED``      no defensible next move; *not* completion

The validator does not re-derive reconstruction quality.  It only checks that a
decision is well formed, that it was made against the current snapshot, that the
things it names actually exist and are feasible, and that stop claims cite
evidence that exists in that snapshot.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

DECISION_SCHEMA_VERSION = "m3-2.2.decision.1"

#: M5: how many decision steps a candidate stays unselectable after it failed.
#: Must stay equal to ``scan_loop_v2._FAILED_CANDIDATE_COOLDOWN_STEPS``: the loop
#: owns the pool filter, the validator mirrors the same window for a policy that
#: names a candidate the (already filtered) snapshot no longer contains.
#: ``tests/test_m5_failure_memory.py`` asserts the two constants agree.
_FAILED_CANDIDATE_COOLDOWN_STEPS = 3

CONTROL_KEY_FRAGMENTS: tuple[str, ...] = (
    "velocity",
    "velocit",
    "wheel",
    "speed",
    "joint_angle",
    "torque",
    "trajectory",
    "waypoint",
    "control",
    "throttle",
    "angular",
    "linear",
    "steer",
    "twist",
    "acceleration",
)

# Keys that legitimately contain a fragment above but are observation, not control.
CONTROL_SCAN_EXEMPT_PATHS: tuple[str, ...] = (
    "robot_state",
    "sensor_state",
    "joint_positions_rad",
    "joint_velocities_radps",
    "linear_velocity_mps",
    "angular_velocity_radps",
    "base_velocity",
)


class DecisionAction(str, enum.Enum):
    SELECT_VIEW = "SELECT_VIEW"
    REVISIT_REGION = "REVISIT_REGION"
    EXPAND_CANDIDATES = "EXPAND_CANDIDATES"
    STOP_COMPLETE = "STOP_COMPLETE"
    STOP_BLOCKED = "STOP_BLOCKED"


class CompletenessVerdict(str, enum.Enum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    UNKNOWN = "unknown"


class ReliabilityVerdict(str, enum.Enum):
    RELIABLE = "reliable"
    PARTIALLY_RELIABLE = "partially_reliable"
    UNRELIABLE = "unreliable"
    UNKNOWN = "unknown"


class ExplorationVerdict(str, enum.Enum):
    ACTIVE = "active"
    SATURATED = "saturated"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class StructuralVerdict(str, enum.Enum):
    SUFFICIENT = "sufficient"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DecisionBasis:
    """What the decision was made against."""

    snapshot_id: str
    map_version: int
    evidence_version: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "map_version": int(self.map_version),
            "evidence_version": int(self.evidence_version),
        }


@dataclass(frozen=True)
class ReconstructionAssessment:
    """The agent's read of the three evidence families, in fixed vocabulary."""

    completeness: str = CompletenessVerdict.UNKNOWN.value
    geometry_reliability: str = ReliabilityVerdict.UNKNOWN.value
    exploration_status: str = ExplorationVerdict.UNKNOWN.value
    structural_understanding: str = StructuralVerdict.UNKNOWN.value

    def __post_init__(self) -> None:
        _check_enum("completeness", self.completeness, CompletenessVerdict)
        _check_enum("geometry_reliability", self.geometry_reliability, ReliabilityVerdict)
        _check_enum("exploration_status", self.exploration_status, ExplorationVerdict)
        _check_enum("structural_understanding", self.structural_understanding, StructuralVerdict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "completeness": self.completeness,
            "geometry_reliability": self.geometry_reliability,
            "exploration_status": self.exploration_status,
            "structural_understanding": self.structural_understanding,
        }


def _check_enum(name: str, value: str, enum_type: type[enum.Enum]) -> None:
    if value not in {member.value for member in enum_type}:
        raise ValueError(f"{name}={value!r} is not one of {[m.value for m in enum_type]}")


@dataclass(frozen=True)
class DecisionActionSpec:
    """One action payload; only the fields relevant to ``kind`` are populated."""

    kind: DecisionAction
    candidate_id: str | None = None
    target_patch_ids: tuple[str, ...] = ()
    target_frontier_ids: tuple[str, ...] = ()
    target_region_ids: tuple[str, ...] = ()
    requested_view_directions: tuple[tuple[float, float, float], ...] = ()
    suggested_camera_pose_world_optical: tuple[tuple[float, ...], ...] | None = None
    expand_reason: str | None = None
    blocked_reason: str | None = None
    failed_candidate_ids: tuple[str, ...] = ()
    recovery_conditions: tuple[str, ...] = ()
    motion_cost: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, DecisionAction):
            raise ValueError("kind must be a DecisionAction")
        if self.suggested_camera_pose_world_optical is not None:
            matrix = self.suggested_camera_pose_world_optical
            if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
                raise ValueError("suggested_camera_pose_world_optical must be 4x4")
        if self.motion_cost is not None and self.motion_cost < 0:
            raise ValueError("motion_cost must be >= 0")

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.kind.value,
            "candidate_id": self.candidate_id,
            "target_patch_ids": list(self.target_patch_ids),
            "target_frontier_ids": list(self.target_frontier_ids),
            "target_region_ids": list(self.target_region_ids),
            "requested_view_directions": [list(d) for d in self.requested_view_directions],
            "suggested_camera_pose_world_optical": (
                None
                if self.suggested_camera_pose_world_optical is None
                else [list(r) for r in self.suggested_camera_pose_world_optical]
            ),
            "expand_reason": self.expand_reason,
            "blocked_reason": self.blocked_reason,
            "failed_candidate_ids": list(self.failed_candidate_ids),
            "recovery_conditions": list(self.recovery_conditions),
            "motion_cost": self.motion_cost,
        }


@dataclass(frozen=True)
class ScanDecisionV2:
    """Structured decision, JSON-serializable, versioned against one snapshot."""

    schema_version: str
    decision_id: str
    based_on: DecisionBasis
    reconstruction_assessment: ReconstructionAssessment
    action: DecisionActionSpec
    evidence_refs: tuple[str, ...] = ()
    stop_recommendation: bool = False
    reason: str = ""
    agent_name: str = "unknown"
    capability_notes: tuple[str, ...] = ()
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.schema_version:
            raise ValueError("schema_version must be set")
        if not self.decision_id:
            raise ValueError("decision_id must be set")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be within [0, 1] when present")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_id": self.decision_id,
            "based_on": self.based_on.as_dict(),
            "reconstruction_assessment": self.reconstruction_assessment.as_dict(),
            "action": self.action.as_dict(),
            "evidence_refs": list(self.evidence_refs),
            "stop_recommendation": bool(self.stop_recommendation),
            "reason": self.reason,
            "agent_name": self.agent_name,
            "capability_notes": list(self.capability_notes),
            "confidence": self.confidence,
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScanDecisionV2":
        based = payload.get("based_on") or {}
        assessment = payload.get("reconstruction_assessment") or {}
        action = payload.get("action") or {}
        try:
            kind = DecisionAction(str(action["type"]))
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError("action.type is required") from exc
        return cls(
            schema_version=str(payload.get("schema_version", DECISION_SCHEMA_VERSION)),
            decision_id=str(payload.get("decision_id", "")),
            based_on=DecisionBasis(
                snapshot_id=str(based.get("snapshot_id", "")),
                map_version=int(based.get("map_version", -1)),
                evidence_version=int(based.get("evidence_version", -1)),
            ),
            reconstruction_assessment=ReconstructionAssessment(
                completeness=str(assessment.get("completeness", "unknown")),
                geometry_reliability=str(assessment.get("geometry_reliability", "unknown")),
                exploration_status=str(assessment.get("exploration_status", "unknown")),
                structural_understanding=str(assessment.get("structural_understanding", "unknown")),
            ),
            action=DecisionActionSpec(
                kind=kind,
                candidate_id=action.get("candidate_id"),
                target_patch_ids=tuple(str(v) for v in (action.get("target_patch_ids") or ())),
                target_frontier_ids=tuple(str(v) for v in (action.get("target_frontier_ids") or ())),
                target_region_ids=tuple(str(v) for v in (action.get("target_region_ids") or ())),
                requested_view_directions=tuple(
                    tuple(float(x) for x in d) for d in (action.get("requested_view_directions") or ())
                ),
                suggested_camera_pose_world_optical=(
                    None
                    if action.get("suggested_camera_pose_world_optical") is None
                    else tuple(
                        tuple(float(x) for x in row)
                        for row in action["suggested_camera_pose_world_optical"]
                    )
                ),
                expand_reason=action.get("expand_reason"),
                blocked_reason=action.get("blocked_reason"),
                failed_candidate_ids=tuple(str(v) for v in (action.get("failed_candidate_ids") or ())),
                recovery_conditions=tuple(str(v) for v in (action.get("recovery_conditions") or ())),
                motion_cost=action.get("motion_cost"),
            ),
            evidence_refs=tuple(str(v) for v in (payload.get("evidence_refs") or ())),
            stop_recommendation=bool(payload.get("stop_recommendation", False)),
            reason=str(payload.get("reason", "")),
            agent_name=str(payload.get("agent_name", "unknown")),
            capability_notes=tuple(str(v) for v in (payload.get("capability_notes") or ())),
            confidence=payload.get("confidence"),
        )


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    severity: str = "error"  # "error" | "warning"
    #: M5 decision hygiene: True when the *snapshot* cannot satisfy the action
    #: (the named target does not exist / cannot be served), so asking the same
    #: policy again for the same snapshot would be rejected identically.  False
    #: means the model expressed something wrong (missing field, control field,
    #: fabricated candidate id) and a retry can still succeed.
    structural: bool = False


#: Rejection codes the loop must not retry: the current snapshot has no such
#: target, so a second identical request fails for the same reason.  A
#: fabricated ``unknown_candidate`` / missing field / control field stays
#: retryable: the model can pick a valid row on the next attempt.
STRUCTURAL_REJECTION_CODES: frozenset[str] = frozenset(
    {
        # REVISIT_REGION: no candidate serves the named patches/regions, or the
        # candidates that do were all rejected / never feasibility-checked.
        "no_candidate_for_revisit",
        "no_feasible_candidate_for_revisit",
        "candidate_infeasible",
        "feasibility_not_checked",
        # named ids are not snapshot content
        "unknown_patch",
        "unknown_region",
        # EXPAND_CANDIDATES without any region/frontier target to expand around
        "expand_targets_missing",
    }
)


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    issues: tuple[ValidationIssue, ...] = ()
    fallbacks: tuple[str, ...] = ()
    checked: tuple[str, ...] = ()

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def structural_errors(self) -> tuple[ValidationIssue, ...]:
        """Errors the same snapshot cannot satisfy, however often it is asked."""

        return tuple(i for i in self.errors if i.structural)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "issues": [
                {
                    "code": i.code,
                    "message": i.message,
                    "severity": i.severity,
                    "structural": bool(i.structural),
                }
                for i in self.issues
            ],
            "fallbacks": list(self.fallbacks),
            "checked": list(self.checked),
        }


class DecisionInvalid(ValueError):
    def __init__(self, result: ValidationResult) -> None:
        super().__init__("decision invalid: " + "; ".join(i.message for i in result.errors))
        self.result = result


def iter_key_paths(payload: Any, prefix: str = "") -> Any:
    """Yield ``(path, key, value)`` for every mapping key in ``payload``."""

    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_text = str(key)
            path = f"{prefix}.{key_text}" if prefix else key_text
            yield path, key_text, value
            yield from iter_key_paths(value, path)
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        for index, value in enumerate(payload):
            yield from iter_key_paths(value, f"{prefix}[{index}]")


def control_field_hits(payload: Any) -> list[str]:
    """Return paths whose key looks like robot control (not observation)."""

    hits: list[str] = []
    for path, key, _ in iter_key_paths(payload):
        lowered = key.lower()
        if any(exempt in path for exempt in CONTROL_SCAN_EXEMPT_PATHS):
            continue
        if any(fragment in lowered for fragment in CONTROL_KEY_FRAGMENTS):
            hits.append(path)
    return hits


def _snapshot_dict(snapshot: Any) -> dict[str, Any]:
    if hasattr(snapshot, "as_dict") and callable(snapshot.as_dict):
        return dict(snapshot.as_dict())
    if isinstance(snapshot, Mapping):
        return dict(snapshot)
    raise TypeError("snapshot must expose as_dict() or be a mapping")


def _evidence_index(snapshot_dict: Mapping[str, Any]) -> dict[str, Any]:
    evidence = snapshot_dict.get("reconstruction_evidence") or {}
    index = evidence.get("evidence_index")
    return dict(index) if isinstance(index, Mapping) else {}


def _candidate_list(snapshot_dict: Mapping[str, Any]) -> list[dict[str, Any]]:
    views = snapshot_dict.get("candidate_views") or {}
    raw = views.get("candidate_list") if isinstance(views, Mapping) else None
    if raw is None:
        raw = views if isinstance(views, list) else []
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def _known_region_ids(snapshot_dict: Mapping[str, Any]) -> set[str]:
    """Region ids the snapshot can ground a decision in.

    The authoritative table is ``metadata.region_index``; observed/unknown
    region summaries and the candidate pool are also snapshot content, so a
    region id that appears in any of them is grounded. Invented ids stay
    rejected.
    """

    ids: set[str] = set()
    meta = _metadata(snapshot_dict)
    for row in meta.get("region_index") or ():
        if isinstance(row, Mapping) and row.get("region_id"):
            ids.add(str(row["region_id"]))
    target = snapshot_dict.get("target_map") or {}
    for key in ("observed_regions", "unknown_regions"):
        for row in target.get(key) or ():
            if isinstance(row, Mapping):
                value = row.get("region_id") or row.get("id")
                if value:
                    ids.add(str(value))
    for candidate in _candidate_list(snapshot_dict):
        for value in candidate.get("target_region_ids") or ():
            ids.add(str(value))
    return ids


def _failed_candidate_steps(snapshot_dict: Mapping[str, Any]) -> dict[str, int | None]:
    """Per-candidate last failure step from ``agent_history.failed_candidates``.

    A repeated failure moves the bookmark to the later step: failing at step 5
    and again at step 6 cools the candidate from step 6.  Entries without a
    ``step`` (and bare string entries) keep ``None`` -- their age is unknown.
    """

    history = snapshot_dict.get("agent_history") or {}
    if not isinstance(history, Mapping):
        return {}
    steps: dict[str, int | None] = {}
    for item in history.get("failed_candidates") or ():
        if isinstance(item, Mapping):
            raw_id = item.get("candidate_id")
            raw_step = item.get("step")
        elif isinstance(item, str):
            raw_id, raw_step = item, None
        else:
            continue
        candidate_id = "" if raw_id is None else str(raw_id)
        if not candidate_id:
            continue
        try:
            failed_step: int | None = None if raw_step is None else int(raw_step)
        except (TypeError, ValueError):
            failed_step = None
        previous = steps.get(candidate_id)
        if candidate_id not in steps or (
            failed_step is not None and (previous is None or failed_step >= int(previous))
        ):
            steps[candidate_id] = failed_step
    return steps


def _decision_step(snapshot_dict: Mapping[str, Any]) -> int | None:
    """The loop's current decision step as recorded in the snapshot, if any."""

    blocks = [snapshot_dict.get("metadata"), snapshot_dict.get("task_state")]
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        for key in ("decision_step", "completed_steps"):
            value = block.get(key)
            if isinstance(value, bool):
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _cooling_failed_candidate_ids(snapshot_dict: Mapping[str, Any]) -> set[str]:
    """Failed candidate ids still inside their cooldown at the snapshot's step.

    A failure at step ``s`` blocks steps ``s + 1 .. s + N`` (N =
    ``_FAILED_CANDIDATE_COOLDOWN_STEPS``); the failure is only recorded after
    step ``s`` has decided, so step ``s`` itself is not blocked.  A failure with
    no recorded step, or a snapshot with no decision step, cannot be windowed
    and is treated as permanently failed -- the pre-cooldown behaviour that the
    older snapshots and their tests rely on.
    """

    steps = _failed_candidate_steps(snapshot_dict)
    if not steps:
        return set()
    current = _decision_step(snapshot_dict)
    cooling: set[str] = set()
    for candidate_id, failed_step in steps.items():
        if current is None or failed_step is None:
            cooling.add(candidate_id)
            continue
        elapsed = current - failed_step
        if 0 < elapsed <= _FAILED_CANDIDATE_COOLDOWN_STEPS:
            cooling.add(candidate_id)
    return cooling


def _metadata(snapshot_dict: Mapping[str, Any]) -> dict[str, Any]:
    meta = snapshot_dict.get("metadata") or {}
    return dict(meta) if isinstance(meta, Mapping) else {}

def _family_of(evidence_id: str) -> str:
    for family in ("completeness", "reliability", "exploration", "frontier", "visibility", "uncertainty"):
        if evidence_id.startswith(family) or f".{family}." in evidence_id:
            return family
    return "unknown"


class DecisionValidator:
    """Ten checks; ``strict=False`` only relaxes the snapshot/version checks.

    The feasibility gate (``candidate_feasible``) runs under ``strict=False``
    too; only ``require_feasible=False`` skips it, for historical payloads.
    """

    def __init__(
        self,
        snapshot: Any,
        *,
        strict: bool = True,
        require_feasible: bool = True,
        allowed_evidence_families: Sequence[str] = ("completeness", "reliability", "exploration", "frontier", "visibility", "uncertainty"),
    ) -> None:
        self.snapshot = _snapshot_dict(snapshot)
        self.strict = bool(strict)
        self.require_feasible = bool(require_feasible)
        self.allowed_families = tuple(allowed_evidence_families)

    # ---------------------------------------------------------------- public
    def validate(self, decision: ScanDecisionV2 | Mapping[str, Any]) -> ValidationResult:
        issues: list[ValidationIssue] = []
        checked: list[str] = []

        raw: Mapping[str, Any] | None = None
        if not isinstance(decision, ScanDecisionV2):
            # A JSON payload straight from an agent: scan it for control fields
            # *before* normalising, because from_dict drops unknown keys.
            raw = dict(decision)
            decision = ScanDecisionV2.from_dict(raw)

        payload = decision.as_dict()
        if raw is not None:
            payload = dict(raw)

        def check(name: str, fn: Any) -> None:
            checked.append(name)
            issues.extend(fn())

        check("format", lambda: self._check_format(decision))
        check("snapshot_id", lambda: self._check_snapshot_id(decision))
        check("versions", lambda: self._check_versions(decision))
        check("candidate_exists", lambda: self._check_candidate_exists(decision))
        check("candidate_feasible", lambda: self._check_candidate_feasible(decision))
        check("no_control_fields", lambda: self._check_no_control_fields(payload))
        check("evidence_refs", lambda: self._check_evidence_refs(decision))
        check("action_payload", lambda: self._check_action_payload(decision))
        check("stop_evidence", lambda: self._check_stop_evidence(decision))
        check("blocked_evidence", lambda: self._check_blocked_evidence(decision))

        # M5 decision hygiene: tag the retry class once, centrally, so every
        # check keeps constructing plain issues (and positional constructions in
        # older code/tests stay valid).
        issues = [
            ValidationIssue(
                i.code, i.message, i.severity, i.code in STRUCTURAL_REJECTION_CODES
            )
            if i.code in STRUCTURAL_REJECTION_CODES and not i.structural
            else i
            for i in issues
        ]

        errors = [i for i in issues if i.severity == "error"]
        fallbacks: list[str] = []
        if errors:
            fallbacks = ["request_regeneration"]
            if any(i.code in {"stale_decision", "snapshot_mismatch"} for i in errors):
                fallbacks.append("rebuild_snapshot")
            fallbacks.append("fallback_mock")
        return ValidationResult(
            ok=not errors,
            issues=tuple(issues),
            fallbacks=tuple(fallbacks),
            checked=tuple(checked),
        )

    def assert_valid(self, decision: ScanDecisionV2) -> ScanDecisionV2:
        result = self.validate(decision)
        if not result.ok:
            raise DecisionInvalid(result)
        return decision

    # ---------------------------------------------------------------- checks
    def _check_format(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if not decision.schema_version:
            issues.append(ValidationIssue("missing_schema_version", "schema_version is empty"))
        if not decision.decision_id:
            issues.append(ValidationIssue("missing_decision_id", "decision_id is empty"))
        if not decision.reason.strip():
            issues.append(ValidationIssue("missing_reason", "reason must explain the decision", "warning"))
        return issues

    def _check_snapshot_id(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        expected = str(_metadata(self.snapshot).get("snapshot_id", ""))
        if not expected:
            if self.strict:
                return [ValidationIssue("snapshot_id_unavailable", "snapshot has no snapshot_id")]
            return []
        if decision.based_on.snapshot_id != expected:
            return [
                ValidationIssue(
                    "snapshot_mismatch",
                    f"decision was built for snapshot {decision.based_on.snapshot_id!r}, "
                    f"current is {expected!r}",
                )
            ]
        return []

    def _check_versions(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        meta = _metadata(self.snapshot)
        issues: list[ValidationIssue] = []
        current_map = int(meta.get("map_version", -1))
        current_evidence = int(meta.get("evidence_version", -1))
        if decision.based_on.map_version != current_map:
            issues.append(
                ValidationIssue(
                    "stale_decision",
                    f"decision map_version={decision.based_on.map_version} "
                    f"but snapshot map_version={current_map}",
                )
            )
        if self.strict and current_evidence >= 0 and decision.based_on.evidence_version != current_evidence:
            issues.append(
                ValidationIssue(
                    "stale_evidence",
                    f"decision evidence_version={decision.based_on.evidence_version} "
                    f"but snapshot evidence_version={current_evidence}",
                )
            )
        return issues

    def _find_candidate(self, candidate_id: str | None) -> dict[str, Any] | None:
        if not candidate_id:
            return None
        for candidate in _candidate_list(self.snapshot):
            if str(candidate.get("candidate_id")) == str(candidate_id):
                return candidate
        return None

    def _check_candidate_exists(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        if decision.action.kind is not DecisionAction.SELECT_VIEW:
            return []
        candidate_id = decision.action.candidate_id
        # M5: check the cooldown *before* the snapshot lookup.  The loop now drops
        # a cooling candidate from the pool before the snapshot is built, so a
        # re-selection arrives here as "not in the snapshot"; reporting it as
        # ``candidate_known_failed`` keeps the cause visible (and preserves the
        # old per-episode rejection for entries without a step).
        if candidate_id is not None and str(candidate_id) in _cooling_failed_candidate_ids(
            self.snapshot
        ):
            return [
                ValidationIssue(
                    "candidate_known_failed",
                    f"candidate {candidate_id!r} failed earlier in this episode and is "
                    f"still cooling down ({_FAILED_CANDIDATE_COOLDOWN_STEPS} step window)",
                )
            ]
        candidate = self._find_candidate(candidate_id)
        if candidate is None:
            return [
                ValidationIssue(
                    "unknown_candidate",
                    f"candidate {decision.action.candidate_id!r} is not in the current snapshot",
                )
            ]
        return []

    def _check_candidate_feasible(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        if not self.require_feasible:
            return []
        if decision.action.kind not in (DecisionAction.SELECT_VIEW, DecisionAction.REVISIT_REGION):
            return []
        candidate_id = decision.action.candidate_id
        if candidate_id is None and decision.action.kind is DecisionAction.REVISIT_REGION:
            patches = set(decision.action.target_patch_ids)
            regions = set(decision.action.target_region_ids)
            pool = [
                c
                for c in _candidate_list(self.snapshot)
                if patches.intersection(c.get("target_patch_ids") or ())
                or regions.intersection(c.get("target_region_ids") or ())
            ]
            if not pool:
                return [
                    ValidationIssue(
                        "no_candidate_for_revisit",
                        "REVISIT_REGION needs at least one feasible candidate for the target patches or regions",
                    )
                ]
            if any(c.get("feasible") is True for c in pool):
                return []
            if all(c.get("feasible") is False for c in pool):
                return [
                    ValidationIssue(
                        "no_feasible_candidate_for_revisit",
                        "all candidates for the target patches or regions were rejected",
                    )
                ]
            return [
                ValidationIssue(
                    "feasibility_not_checked",
                    "no candidate for the target patches or regions has a verified feasibility result",
                )
            ]
        candidate = self._find_candidate(candidate_id)
        if candidate is None:
            # SELECT_VIEW already reports unknown_candidate; REVISIT_REGION keeps
            # its historical behaviour for an id that is not in the pool.
            return []
        feasible = candidate.get("feasible")
        if feasible is False:
            reason = candidate.get("feasibility_reason") or "unknown"
            return [
                ValidationIssue(
                    "candidate_infeasible",
                    f"candidate {candidate_id!r} was rejected by feasibility: {reason}",
                )
            ]
        if feasible is not True:
            # ``None`` (or a missing key) means the check never ran.  Neither
            # ``strict=False`` nor any other payload field may turn that into a
            # pass: only ``require_feasible=False`` skips this check entirely.
            return [
                ValidationIssue(
                    "feasibility_not_checked",
                    f"candidate {candidate_id!r} has no verified feasibility result",
                )
            ]
        return []

    def _check_no_control_fields(self, payload: Mapping[str, Any]) -> list[ValidationIssue]:
        hits = control_field_hits(payload)
        if not hits:
            return []
        return [
            ValidationIssue(
                "control_field",
                "decision may not contain control-like fields: " + ", ".join(sorted(set(hits))),
            )
        ]

    def _check_evidence_refs(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        index = _evidence_index(self.snapshot)
        issues: list[ValidationIssue] = []
        for ref in decision.evidence_refs:
            if ref not in index:
                issues.append(
                    ValidationIssue("unknown_evidence", f"evidence_ref {ref!r} is not in the snapshot")
                )
                continue
            record = index[ref]
            if isinstance(record, Mapping):
                if record.get("valid") is False:
                    issues.append(
                        ValidationIssue("invalid_evidence", f"evidence_ref {ref!r} is marked invalid")
                    )
                available = record.get("available")
                if available is False:
                    issues.append(
                        ValidationIssue(
                            "unavailable_evidence",
                            f"evidence_ref {ref!r} is unavailable and cannot support a claim",
                        )
                    )
        return issues

    def _check_action_payload(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        action = decision.action
        issues: list[ValidationIssue] = []
        if action.kind is DecisionAction.SELECT_VIEW:
            if not action.candidate_id:
                issues.append(
                    ValidationIssue("missing_candidate", "SELECT_VIEW requires candidate_id")
                )
        elif action.kind is DecisionAction.REVISIT_REGION:
            if not (action.target_patch_ids or action.target_region_ids):
                issues.append(
                    ValidationIssue(
                        "missing_target",
                        "REVISIT_REGION requires target_patch_ids or target_region_ids",
                    )
                )
            known = set()
            for patch in (self.snapshot.get("target_map") or {}).get("patches") or ():
                if isinstance(patch, Mapping):
                    known.add(str(patch.get("patch_id")))
            if known:
                unknown = [p for p in action.target_patch_ids if p not in known]
                if unknown:
                    issues.append(
                        ValidationIssue(
                            "unknown_patch",
                            "REVISIT_REGION names patches missing from the snapshot: "
                            + ", ".join(unknown),
                        )
                    )
            known_regions = _known_region_ids(self.snapshot)
            if known_regions and action.target_region_ids:
                unknown_regions = [r for r in action.target_region_ids if r not in known_regions]
                if unknown_regions:
                    issues.append(
                        ValidationIssue(
                            "unknown_region",
                            "REVISIT_REGION names regions missing from the snapshot: "
                            + ", ".join(unknown_regions),
                        )
                    )
        elif action.kind is DecisionAction.EXPAND_CANDIDATES:
            if action.suggested_camera_pose_world_optical is not None:
                issues.append(
                    ValidationIssue(
                        "raw_pose_in_expand",
                        "EXPAND_CANDIDATES must not carry an unchecked camera pose",
                    )
                )
            if not (
                action.target_region_ids
                or action.target_frontier_ids
                or action.requested_view_directions
            ):
                issues.append(
                    ValidationIssue(
                        "expand_targets_missing",
                        "EXPAND_CANDIDATES needs region, frontier or view-direction targets",
                    )
                )
            if not (action.expand_reason or decision.reason):
                issues.append(
                    ValidationIssue("missing_expand_reason", "EXPAND_CANDIDATES needs a reason")
                )
        elif action.kind in (DecisionAction.STOP_COMPLETE, DecisionAction.STOP_BLOCKED):
            if action.candidate_id or action.suggested_camera_pose_world_optical is not None:
                issues.append(
                    ValidationIssue(
                        "stop_with_motion",
                        f"{action.kind.value} must not name a candidate or camera pose",
                    )
                )
        return issues

    def _check_stop_evidence(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        if decision.action.kind is not DecisionAction.STOP_COMPLETE:
            if decision.stop_recommendation:
                return [
                    ValidationIssue(
                        "stop_flag_without_stop",
                        "stop_recommendation=True only applies to STOP_COMPLETE",
                        "warning",
                    )
                ]
            return []
        issues: list[ValidationIssue] = []
        assessment = decision.reconstruction_assessment
        if assessment.completeness != CompletenessVerdict.SUFFICIENT.value:
            issues.append(
                ValidationIssue(
                    "stop_completeness_not_sufficient",
                    f"STOP_COMPLETE requires completeness='sufficient', got {assessment.completeness!r}",
                )
            )
        if assessment.geometry_reliability in (
            ReliabilityVerdict.UNKNOWN.value,
            ReliabilityVerdict.UNRELIABLE.value,
        ):
            issues.append(
                ValidationIssue(
                    "stop_reliability_not_ok",
                    "STOP_COMPLETE requires a reliability verdict of reliable/partially_reliable",
                )
            )
        if not decision.evidence_refs:
            issues.append(
                ValidationIssue("stop_without_evidence", "STOP_COMPLETE must cite evidence_refs")
            )
            return issues
        families = {_family_of(ref) for ref in decision.evidence_refs}
        missing = [f for f in ("completeness", "reliability") if f not in families]
        if missing:
            issues.append(
                ValidationIssue(
                    "stop_evidence_incomplete",
                    "STOP_COMPLETE must cite both completeness and reliability evidence; missing: "
                    + ", ".join(missing),
                )
            )
        if not decision.stop_recommendation:
            issues.append(
                ValidationIssue(
                    "stop_flag_missing",
                    "STOP_COMPLETE should set stop_recommendation=True",
                    "warning",
                )
            )
        return issues

    def _check_blocked_evidence(self, decision: ScanDecisionV2) -> list[ValidationIssue]:
        if decision.action.kind is not DecisionAction.STOP_BLOCKED:
            return []
        issues: list[ValidationIssue] = []
        if not (decision.action.blocked_reason or decision.reason):
            issues.append(
                ValidationIssue("blocked_reason_missing", "STOP_BLOCKED needs an auditable reason")
            )
        if not (decision.action.failed_candidate_ids or decision.action.recovery_conditions):
            issues.append(
                ValidationIssue(
                    "blocked_audit_missing",
                    "STOP_BLOCKED needs failed_candidate_ids or recovery_conditions",
                )
            )
        if decision.stop_recommendation:
            issues.append(
                ValidationIssue(
                    "blocked_marked_complete",
                    "STOP_BLOCKED must not set stop_recommendation=True (it is not completion)",
                )
            )
        if decision.reconstruction_assessment.completeness == CompletenessVerdict.SUFFICIENT.value and not decision.action.blocked_reason:
            issues.append(
                ValidationIssue(
                    "blocked_claims_complete",
                    "STOP_BLOCKED contradicts its own completeness verdict",
                )
            )
        return issues


def make_decision(
    *,
    decision_id: str,
    snapshot: Any,
    action: DecisionActionSpec | Mapping[str, Any],
    assessment: ReconstructionAssessment | None = None,
    evidence_refs: Sequence[str] = (),
    stop_recommendation: bool = False,
    reason: str = "",
    agent_name: str = "unknown",
    confidence: float | None = None,
) -> ScanDecisionV2:
    """Convenience constructor that reads the basis from ``snapshot``.

    ``action`` may be a plain mapping (``{"kind": "select_view", ...}``); it is
    normalised into a :class:`DecisionActionSpec` so callers cannot smuggle an
    unvalidated dict into the decision.
    """

    if isinstance(action, Mapping):
        raw_kind = action.get("kind", action.get("action", ""))
        if not isinstance(raw_kind, DecisionAction):
            try:
                raw_kind = DecisionAction(str(raw_kind).upper())
            except ValueError as exc:  # unknown action strings are rejected loudly
                raise ValueError(f"unknown decision kind: {raw_kind!r}") from exc
        action = DecisionActionSpec(
            kind=raw_kind,
            candidate_id=action.get("candidate_id"),
            target_patch_ids=tuple(action.get("target_patch_ids") or ()),
            target_frontier_ids=tuple(action.get("target_frontier_ids") or ()),
            target_region_ids=tuple(action.get("target_region_ids") or ()),
            requested_view_directions=tuple(action.get("requested_view_directions") or ()),
            suggested_camera_pose_world_optical=action.get("suggested_camera_pose_world_optical"),
            expand_reason=action.get("expand_reason"),
            blocked_reason=action.get("blocked_reason"),
            failed_candidate_ids=tuple(action.get("failed_candidate_ids") or ()),
            recovery_conditions=tuple(action.get("recovery_conditions") or ()),
            motion_cost=action.get("motion_cost"),
        )

    meta = _metadata(_snapshot_dict(snapshot))
    return ScanDecisionV2(
        schema_version=DECISION_SCHEMA_VERSION,
        decision_id=decision_id,
        based_on=DecisionBasis(
            snapshot_id=str(meta.get("snapshot_id", "")),
            map_version=int(meta.get("map_version", -1)),
            evidence_version=int(meta.get("evidence_version", -1)),
        ),
        reconstruction_assessment=assessment or ReconstructionAssessment(),
        action=action,
        evidence_refs=tuple(evidence_refs),
        stop_recommendation=bool(stop_recommendation),
        reason=reason,
        agent_name=agent_name,
        confidence=confidence,
    )


__all__ = [
    "DECISION_SCHEMA_VERSION",
    "CONTROL_KEY_FRAGMENTS",
    "DecisionAction",
    "CompletenessVerdict",
    "ReliabilityVerdict",
    "ExplorationVerdict",
    "StructuralVerdict",
    "DecisionBasis",
    "ReconstructionAssessment",
    "DecisionActionSpec",
    "ScanDecisionV2",
    "ValidationIssue",
    "ValidationResult",
    "DecisionInvalid",
    "DecisionValidator",
    "STRUCTURAL_REJECTION_CODES",
    "control_field_hits",
    "iter_key_paths",
    "make_decision",
]
