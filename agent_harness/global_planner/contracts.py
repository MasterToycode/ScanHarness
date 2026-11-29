"""GlobalPlanningIntentV1 — the VLM's global reconstruction reasoning output.

The intent is *not* a control command and not a replacement for
``ScanDecisionV2``: it states what the agent believes about the reconstruction,
which global problem it wants to solve next, and which evidence backs that
claim.  :mod:`agent_harness.global_planner.compiler` turns it into a legal
``ScanDecisionV2`` which still goes through ``DecisionValidator``,
``StopGuard`` and the existing ``MotionBackend``.

Frozen contract (version ``m4-2.3b.intent.1``):

- every structural gap / quality conflict must carry ``evidence_refs``;
- every planning target must name a ``region_id`` or ``patch_id``;
- ``UNCERTAIN`` is a first-class assessment state — the model must not invent
  geometry it has no evidence for;
- confidence is recorded but never used as a completion proof.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

INTENT_SCHEMA_VERSION = "m4-2.3b.intent.1"
PROMPT_VERSION = "global_reconstruction_v6"

#: Assessment / planning / action vocabulary (strings stay JSON-friendly).
RECONSTRUCTION_STATES = ("INCOMPLETE", "COMPLETE", "UNCERTAIN")
GAP_KINDS = (
    "STRUCTURAL_MISSING",  # surface that should exist but has no observation
    "UNDER_OBSERVED",  # observed too few times / too thin
    "QUALITY_CONFLICT",  # multi-view inconsistency / unreliable geometry
    "BOUNDARY_UNKNOWN",  # observation boundary next to unknown space
    "UNREACHABLE",  # known region with no feasible view
)
PRIORITIES = ("HIGH", "MEDIUM", "LOW")
STRATEGIES = ("EXPLORE", "REVISIT", "EXPAND", "CONFIRM", "STOP")
NEXT_ACTIONS = ("SELECT_VIEW", "REVISIT_REGION", "EXPAND_CANDIDATES", "STOP_COMPLETE", "STOP_BLOCKED")
RECOMMENDATIONS = ("CONTINUE", "STOP_COMPLETE", "STOP_BLOCKED")

#: Fields a global intent may never carry (they belong to motion/control).
FORBIDDEN_CONTROL_FRAGMENTS = (
    "velocity",
    "wheel",
    "joint_angle",
    "joint_angles",
    "torque",
    "trajectory",
    "waypoint",
    "throttle",
    "steer",
    "twist",
    "wheel_speed",
)


def _clean_str(value: Any, *, field_name: str, required: bool = False) -> str:
    text = "" if value is None else str(value).strip()
    if required and not text:
        raise ValueError(f"{field_name} is required")
    return text


def _tuple_of_str(value: Any, *, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = (value,)
    items = []
    for item in value:
        text = str(item).strip()
        if text:
            items.append(text)
    return tuple(items)


def _optional_number(value: Any, *, field_name: str) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number or null") from exc
    return number


@dataclass(frozen=True)
class StructuralGap:
    """One concrete problem the agent believes exists in the reconstruction."""

    gap_id: str
    kind: str
    description: str = ""
    region_id: str | None = None
    patch_id: str | None = None
    evidence_refs: tuple[str, ...] = ()
    severity: str = "MEDIUM"

    def __post_init__(self) -> None:
        kind = _clean_str(self.kind, field_name="gap.kind", required=True).upper()
        if kind not in GAP_KINDS:
            raise ValueError(f"unknown gap kind: {kind!r}")
        object.__setattr__(self, "kind", kind)
        severity = _clean_str(self.severity or "MEDIUM", field_name="gap.severity").upper()
        if severity not in PRIORITIES:
            raise ValueError(f"unknown gap severity: {severity!r}")
        object.__setattr__(self, "severity", severity)
        object.__setattr__(self, "gap_id", _clean_str(self.gap_id, field_name="gap_id", required=True))
        if not (self.region_id or self.patch_id):
            raise ValueError("a structural gap must name a region_id or patch_id")
        refs = _tuple_of_str(self.evidence_refs, field_name="gap.evidence_refs")
        if not refs:
            raise ValueError(f"gap {self.gap_id!r} must carry evidence_refs (no unsupported claims)")
        object.__setattr__(self, "evidence_refs", refs)

    def as_dict(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "kind": self.kind,
            "description": self.description,
            "region_id": self.region_id,
            "patch_id": self.patch_id,
            "evidence_refs": list(self.evidence_refs),
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StructuralGap":
        return cls(
            gap_id=payload.get("gap_id", ""),
            kind=payload.get("kind", ""),
            description=str(payload.get("description", "") or ""),
            region_id=payload.get("region_id") or None,
            patch_id=payload.get("patch_id") or None,
            evidence_refs=payload.get("evidence_refs") or (),
            severity=payload.get("severity", "MEDIUM"),
        )


@dataclass(frozen=True)
class GlobalGoal:
    objective: str
    target_regions: tuple[str, ...] = ()
    target_patches: tuple[str, ...] = ()
    priority: str = "MEDIUM"
    expected_evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        objective = _clean_str(self.objective, field_name="global_goal.objective", required=True)
        object.__setattr__(self, "objective", objective)
        priority = _clean_str(self.priority or "MEDIUM", field_name="global_goal.priority").upper()
        if priority not in PRIORITIES:
            raise ValueError(f"unknown priority: {priority!r}")
        object.__setattr__(self, "priority", priority)
        regions = _tuple_of_str(self.target_regions, field_name="target_regions")
        patches = _tuple_of_str(self.target_patches, field_name="target_patches")
        if not regions and not patches:
            raise ValueError("global_goal must target at least one region or patch")
        object.__setattr__(self, "target_regions", regions)
        object.__setattr__(self, "target_patches", patches)
        object.__setattr__(
            self,
            "expected_evidence",
            _tuple_of_str(self.expected_evidence, field_name="expected_evidence"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "target_regions": list(self.target_regions),
            "target_patches": list(self.target_patches),
            "priority": self.priority,
            "expected_evidence": list(self.expected_evidence),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GlobalGoal":
        return cls(
            objective=payload.get("objective", ""),
            target_regions=payload.get("target_regions") or (),
            target_patches=payload.get("target_patches") or (),
            priority=payload.get("priority", "MEDIUM"),
            expected_evidence=payload.get("expected_evidence") or (),
        )


@dataclass(frozen=True)
class PlanningDirective:
    strategy: str = "EXPLORE"
    reasoning_summary: str = ""
    information_needed: tuple[str, ...] = ()
    next_action: str = "SELECT_VIEW"
    candidate_id: str | None = None

    def __post_init__(self) -> None:
        strategy = _clean_str(self.strategy or "EXPLORE", field_name="planning.strategy").upper()
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy: {strategy!r}")
        object.__setattr__(self, "strategy", strategy)
        action = _clean_str(self.next_action, field_name="planning.next_action", required=True).upper()
        if action not in NEXT_ACTIONS:
            raise ValueError(f"unknown next_action: {action!r}")
        object.__setattr__(self, "next_action", action)
        object.__setattr__(
            self,
            "information_needed",
            _tuple_of_str(self.information_needed, field_name="information_needed"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "reasoning_summary": self.reasoning_summary,
            "information_needed": list(self.information_needed),
            "next_action": self.next_action,
            "candidate_id": self.candidate_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PlanningDirective":
        return cls(
            strategy=payload.get("strategy", "EXPLORE"),
            reasoning_summary=str(payload.get("reasoning_summary", "") or ""),
            information_needed=payload.get("information_needed") or (),
            next_action=payload.get("next_action", ""),
            candidate_id=payload.get("candidate_id") or None,
        )


@dataclass(frozen=True)
class Assessment:
    reconstruction_state: str
    structural_gaps: tuple[StructuralGap, ...] = ()
    uncertain_regions: tuple[str, ...] = ()
    quality_conflicts: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        state = _clean_str(
            self.reconstruction_state, field_name="assessment.reconstruction_state", required=True
        ).upper()
        if state not in RECONSTRUCTION_STATES:
            raise ValueError(f"unknown reconstruction_state: {state!r}")
        object.__setattr__(self, "reconstruction_state", state)
        object.__setattr__(
            self,
            "uncertain_regions",
            _tuple_of_str(self.uncertain_regions, field_name="uncertain_regions"),
        )
        object.__setattr__(
            self,
            "quality_conflicts",
            _tuple_of_str(self.quality_conflicts, field_name="quality_conflicts"),
        )
        object.__setattr__(
            self, "evidence_refs", _tuple_of_str(self.evidence_refs, field_name="assessment.evidence_refs")
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "reconstruction_state": self.reconstruction_state,
            "structural_gaps": [gap.as_dict() for gap in self.structural_gaps],
            "uncertain_regions": list(self.uncertain_regions),
            "quality_conflicts": list(self.quality_conflicts),
            "evidence_refs": list(self.evidence_refs),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Assessment":
        gaps = tuple(StructuralGap.from_dict(item) for item in (payload.get("structural_gaps") or ()))
        return cls(
            reconstruction_state=payload.get("reconstruction_state", ""),
            structural_gaps=gaps,
            uncertain_regions=payload.get("uncertain_regions") or (),
            quality_conflicts=payload.get("quality_conflicts") or (),
            evidence_refs=payload.get("evidence_refs") or (),
        )


@dataclass(frozen=True)
class CompletionAssessment:
    recommendation: str = "CONTINUE"
    unresolved_requirements: tuple[str, ...] = ()
    confidence: float | None = None

    def __post_init__(self) -> None:
        recommendation = _clean_str(
            self.recommendation or "CONTINUE", field_name="completion.recommendation"
        ).upper()
        if recommendation not in RECOMMENDATIONS:
            raise ValueError(f"unknown completion recommendation: {recommendation!r}")
        object.__setattr__(self, "recommendation", recommendation)
        object.__setattr__(
            self,
            "unresolved_requirements",
            _tuple_of_str(self.unresolved_requirements, field_name="unresolved_requirements"),
        )
        confidence = _optional_number(self.confidence, field_name="completion.confidence")
        if confidence is not None:
            # M4-2.3B contract: the model must not attach a self-reported
            # probability — it is not calibrated and cannot justify stopping.
            raise ValueError("completion.confidence must be null (self-reported confidence is not accepted)")
        object.__setattr__(self, "confidence", None)

    def as_dict(self) -> dict[str, Any]:
        return {
            "recommendation": self.recommendation,
            "unresolved_requirements": list(self.unresolved_requirements),
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CompletionAssessment":
        return cls(
            recommendation=payload.get("recommendation", "CONTINUE"),
            unresolved_requirements=payload.get("unresolved_requirements") or (),
            confidence=payload.get("confidence"),
        )


@dataclass(frozen=True)
class GlobalPlanningIntentV1:
    intent_id: str
    snapshot_id: str
    assessment: Assessment
    global_goal: GlobalGoal
    planning: PlanningDirective
    completion_assessment: CompletionAssessment = field(default_factory=CompletionAssessment)
    schema_version: str = INTENT_SCHEMA_VERSION
    prompt_version: str = PROMPT_VERSION
    agent_name: str = "global_vlm"

    def __post_init__(self) -> None:
        object.__setattr__(self, "intent_id", _clean_str(self.intent_id, field_name="intent_id", required=True))
        object.__setattr__(
            self, "snapshot_id", _clean_str(self.snapshot_id, field_name="snapshot_id", required=True)
        )
        if str(self.schema_version) != INTENT_SCHEMA_VERSION:
            raise ValueError(f"unsupported intent schema: {self.schema_version!r}")
        hits = sorted({frag for frag in FORBIDDEN_CONTROL_FRAGMENTS if frag in json.dumps(self.as_dict())})
        if hits:
            raise ValueError(f"intent carries control fields: {hits}")

    # ------------------------------------------------------------- behaviour
    def evidence_refs(self) -> tuple[str, ...]:
        refs = list(self.assessment.evidence_refs)
        for gap in self.assessment.structural_gaps:
            refs.extend(gap.evidence_refs)
        seen: dict[str, None] = {}
        for ref in refs:
            seen.setdefault(str(ref), None)
        return tuple(seen)

    def target_regions(self) -> tuple[str, ...]:
        return self.global_goal.target_regions

    def target_patches(self) -> tuple[str, ...]:
        return self.global_goal.target_patches

    def gap_kinds(self) -> tuple[str, ...]:
        return tuple(gap.kind for gap in self.assessment.structural_gaps)

    # --------------------------------------------------------- serialization
    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "prompt_version": self.prompt_version,
            "intent_id": self.intent_id,
            "snapshot_id": self.snapshot_id,
            "agent_name": self.agent_name,
            "assessment": self.assessment.as_dict(),
            "global_goal": self.global_goal.as_dict(),
            "planning": self.planning.as_dict(),
            "completion_assessment": self.completion_assessment.as_dict(),
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, sort_keys=True, indent=indent)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GlobalPlanningIntentV1":
        if not isinstance(payload, Mapping):
            raise ValueError("intent payload must be an object")
        return cls(
            intent_id=payload.get("intent_id", ""),
            snapshot_id=payload.get("snapshot_id", ""),
            assessment=Assessment.from_dict(payload.get("assessment") or {}),
            global_goal=GlobalGoal.from_dict(payload.get("global_goal") or {}),
            planning=PlanningDirective.from_dict(payload.get("planning") or {}),
            completion_assessment=CompletionAssessment.from_dict(
                payload.get("completion_assessment") or {}
            ),
            schema_version=payload.get("schema_version", INTENT_SCHEMA_VERSION),
            prompt_version=payload.get("prompt_version", PROMPT_VERSION),
            agent_name=str(payload.get("agent_name", "global_vlm") or "global_vlm"),
        )


def validate_intent_refs(
    intent: GlobalPlanningIntentV1,
    *,
    evidence_ids: Sequence[str],
    region_ids: Sequence[str] = (),
    patch_ids: Sequence[str] = (),
    candidate_ids: Sequence[str] = (),
) -> list[str]:
    """Return human-readable problems; an empty list means the intent is grounded."""

    problems: list[str] = []
    known_evidence = set(map(str, evidence_ids))
    for ref in intent.evidence_refs():
        if ref not in known_evidence:
            problems.append(f"evidence_ref not in snapshot: {ref}")
    known_regions = set(map(str, region_ids))
    known_patches = set(map(str, patch_ids))
    for region in intent.global_goal.target_regions:
        if known_regions and region not in known_regions:
            problems.append(f"target region not in snapshot: {region}")
    for patch in intent.global_goal.target_patches:
        if known_patches and patch not in known_patches:
            problems.append(f"target patch not in snapshot: {patch}")
    for gap in intent.assessment.structural_gaps:
        if gap.region_id and known_regions and gap.region_id not in known_regions:
            problems.append(f"gap region not in snapshot: {gap.region_id}")
        if gap.patch_id and known_patches and gap.patch_id not in known_patches:
            problems.append(f"gap patch not in snapshot: {gap.patch_id}")
    candidate = intent.planning.candidate_id
    known_candidates = set(map(str, candidate_ids))
    if candidate and known_candidates and candidate not in known_candidates:
        problems.append(f"candidate not in snapshot: {candidate}")
    if intent.planning.next_action == "SELECT_VIEW" and not candidate:
        problems.append("SELECT_VIEW intent must name candidate_id")
    if intent.planning.next_action == "STOP_COMPLETE" and intent.completion_assessment.recommendation != "STOP_COMPLETE":
        problems.append("STOP_COMPLETE action disagrees with completion recommendation")
    return problems


def deep_copy(payload: Any) -> Any:
    return copy.deepcopy(payload)


