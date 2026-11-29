"""Global Plan Compiler: GlobalPlanningIntentV1 -> legal ScanDecisionV2.

The compiler is deliberately narrow:

- it never invents evidence, candidates, regions or patches;
- it filters evidence refs to the snapshot's ``evidence_index`` (dropped refs are
  reported, not silently accepted);
- it maps the intent's ``next_action`` onto the existing five ``DecisionAction``
  values and lets ``DecisionValidator`` / ``StopGuard`` keep the final veto.

``strict=True`` (default) raises :class:`IntentCompileError` when the intent
cannot be grounded; the live policy then reports the failure and lets the loop's
fallback policy act (or returns UNCERTAIN), which is the honest behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .contracts import (
    GAP_KINDS,
    GlobalPlanningIntentV1,
    validate_intent_refs,
)
from ..decisions import (
    DecisionAction,
    DecisionActionSpec,
    ReconstructionAssessment,
    ScanDecisionV2,
    make_decision,
)


class IntentCompileError(ValueError):
    """The intent references something the snapshot does not contain."""


@dataclass
class CompileResult:
    decision: ScanDecisionV2
    dropped_evidence_refs: tuple[str, ...] = ()
    dropped_patches: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    action: str = ""
    intent: GlobalPlanningIntentV1 | None = None
    report: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "decision": self.decision.as_dict(),
            "dropped_evidence_refs": list(self.dropped_evidence_refs),
            "dropped_patches": list(self.dropped_patches),
            "notes": list(self.notes),
            "intent": self.intent.as_dict() if self.intent is not None else None,
            "report": dict(self.report),
        }


def _snapshot_meta(snapshot: Any) -> dict[str, Any]:
    if hasattr(snapshot, "as_dict"):
        payload = snapshot.as_dict()
    elif isinstance(snapshot, Mapping):
        payload = dict(snapshot)
    else:
        raise IntentCompileError("snapshot must be a ScanStateSnapshot or mapping")
    return dict(payload.get("metadata") or {})


def _snapshot_dict(snapshot: Any) -> dict[str, Any]:
    if hasattr(snapshot, "as_dict"):
        return dict(snapshot.as_dict())
    if isinstance(snapshot, Mapping):
        return dict(snapshot)
    raise IntentCompileError("snapshot must be a ScanStateSnapshot or mapping")


def _evidence_ids(payload: Mapping[str, Any]) -> set[str]:
    index = ((payload.get("reconstruction_evidence") or {}).get("evidence_index") or {})
    return {str(k) for k in index}


def _candidate_ids(payload: Mapping[str, Any]) -> set[str]:
    rows = ((payload.get("candidate_views") or {}).get("candidate_list") or ())
    return {str(row.get("candidate_id")) for row in rows if isinstance(row, Mapping)}


def _candidate_row(payload: Mapping[str, Any], candidate_id: str) -> Mapping[str, Any] | None:
    rows = ((payload.get("candidate_views") or {}).get("candidate_list") or ())
    for row in rows:
        if isinstance(row, Mapping) and str(row.get("candidate_id")) == candidate_id:
            return row
    return None


def _regions_for_patches(payload: Mapping[str, Any], patch_ids: Sequence[str]) -> list[str]:
    """Map patch ids to the region whose bounds contain the patch centroid.

    ``EXPAND_CANDIDATES`` is defined over regions/frontiers/directions, not raw
    patches; this keeps a patch-targeted intent compilable without weakening the
    validator.  Missing centroids or bounds simply contribute nothing.
    """

    target = payload.get("target_map") or {}
    rows = {str(p.get("patch_id")): p for p in (target.get("patches") or ()) if isinstance(p, Mapping)}
    regions = [
        r
        for r in list(target.get("observed_regions") or ()) + list(target.get("unknown_regions") or ())
        if isinstance(r, Mapping)
    ]
    found: list[str] = []
    for patch_id in patch_ids:
        row = rows.get(patch_id)
        centroid = (row or {}).get("centroid_world_m")
        if not centroid or len(centroid) != 3:
            continue
        for region in regions:
            lo, hi = region.get("bounds_lo_m"), region.get("bounds_hi_m")
            if not lo or not hi or len(lo) != 3 or len(hi) != 3:
                continue
            if all(float(lo[i]) <= float(centroid[i]) <= float(hi[i]) for i in range(3)):
                region_id = str(region.get("region_id"))
                if region_id and region_id not in found:
                    found.append(region_id)
                break
    return found


def _target_regions(payload: Mapping[str, Any]) -> set[str]:
    target = payload.get("target_map") or {}
    ids: set[str] = set()
    for key in ("observed_regions", "unknown_regions", "regions"):
        for item in target.get(key) or ():
            if isinstance(item, Mapping):
                value = item.get("region_id") or item.get("id")
                if value:
                    ids.add(str(value))
    # Region binding publishes the authoritative region table in snapshot
    # metadata; without it a region-only REVISIT cannot be validated.
    meta = payload.get("metadata") or {}
    for item in meta.get("region_index") or ():
        if isinstance(item, Mapping) and item.get("region_id"):
            ids.add(str(item["region_id"]))
    # Candidate rows are snapshot content too: a region the model saw on a
    # feasible candidate must survive compilation even if region_index was
    # truncated.
    views = payload.get("candidate_views") or {}
    for item in (views.get("candidate_list") if isinstance(views, Mapping) else None) or ():
        if isinstance(item, Mapping):
            for value in item.get("target_region_ids") or ():
                ids.add(str(value))
    return ids


def _target_patches(payload: Mapping[str, Any]) -> set[str]:
    target = payload.get("target_map") or {}
    ids: set[str] = set()
    for key in ("patches", "worst_patches"):
        for item in target.get(key) or ():
            if isinstance(item, Mapping):
                value = item.get("patch_id") or item.get("id")
                if value:
                    ids.add(str(value))
    evidence = payload.get("reconstruction_evidence") or {}
    for item in evidence.get("patches") or ():
        if isinstance(item, Mapping) and item.get("patch_id"):
            ids.add(str(item["patch_id"]))
    return ids


def _assessment_for(intent: GlobalPlanningIntentV1) -> ReconstructionAssessment:
    kinds = {gap.kind for gap in intent.assessment.structural_gaps}
    state = intent.assessment.reconstruction_state
    structural = "uncertain" if (kinds & {"STRUCTURAL_MISSING", "BOUNDARY_UNKNOWN"}) else "unknown"
    if state == "COMPLETE":
        completeness = "sufficient"
        structural = "sufficient"
    elif kinds:
        completeness = "insufficient"
    else:
        completeness = "unknown"
    if "QUALITY_CONFLICT" in kinds or intent.assessment.quality_conflicts:
        reliability = "unreliable"
    elif "UNDER_OBSERVED" in kinds:
        reliability = "partially_reliable"
    elif state == "COMPLETE":
        reliability = "reliable"
    else:
        reliability = "unknown"
    if intent.planning.next_action == "STOP_BLOCKED" or "UNREACHABLE" in kinds:
        exploration = "blocked"
    elif intent.planning.strategy in ("EXPLORE", "EXPAND"):
        exploration = "active"
    elif state == "COMPLETE":
        exploration = "saturated"
    else:
        exploration = "unknown"
    return ReconstructionAssessment(
        completeness=completeness,
        geometry_reliability=reliability,
        exploration_status=exploration,
        structural_understanding=structural,
    )


def compile_intent(
    intent: GlobalPlanningIntentV1,
    snapshot: Any,
    *,
    decision_id: str,
    agent_name: str | None = None,
    strict: bool = True,
) -> CompileResult:
    """Compile ``intent`` into a ``ScanDecisionV2`` grounded in ``snapshot``."""

    payload = _snapshot_dict(snapshot)
    meta = _snapshot_meta(snapshot)
    snapshot_id = str(meta.get("snapshot_id", ""))
    if str(intent.snapshot_id) != snapshot_id:
        raise IntentCompileError(
            f"intent.snapshot_id={intent.snapshot_id!r} does not match snapshot {snapshot_id!r}"
        )

    known_evidence = _evidence_ids(payload)
    kept_evidence: list[str] = []
    dropped_evidence: list[str] = []
    for ref in intent.evidence_refs():
        if ref in known_evidence:
            kept_evidence.append(ref)
        else:
            dropped_evidence.append(ref)

    regions = _target_regions(payload)
    patches = _target_patches(payload)
    candidates = _candidate_ids(payload)

    target_regions = tuple(r for r in intent.target_regions() if not regions or r in regions)
    target_patches = tuple(p for p in intent.target_patches() if not patches or p in patches)
    dropped_regions = tuple(r for r in intent.target_regions() if regions and r not in regions)
    dropped_patches = tuple(p for p in intent.target_patches() if patches and p not in patches)

    gap_patches = tuple(
        gap.patch_id for gap in intent.assessment.structural_gaps if gap.patch_id and (not patches or gap.patch_id in patches)
    )

    notes: list[str] = []
    action = intent.planning.next_action
    kind = DecisionAction(action)

    if action == "SELECT_VIEW":
        candidate = str(intent.planning.candidate_id or "")
        if not candidate:
            raise IntentCompileError("SELECT_VIEW requires planning.candidate_id")
        row = _candidate_row(payload, candidate)
        if row is None:
            raise IntentCompileError(f"candidate {candidate!r} is not in the snapshot")
        if row.get("feasible") is False:
            raise IntentCompileError(f"candidate {candidate!r} is marked infeasible")
        spec = DecisionActionSpec(
            kind=kind,
            candidate_id=candidate,
            target_patch_ids=tuple(row.get("target_patch_ids") or ())[:8],
            target_frontier_ids=tuple(row.get("target_frontier_ids") or ())[:8],
            target_region_ids=target_regions[:8],
            motion_cost=row.get("motion_cost"),
        )
    elif action == "REVISIT_REGION":
        wanted = tuple(dict.fromkeys(target_patches + gap_patches))[:8]
        wanted_regions = target_regions[:8]
        if not wanted and not wanted_regions:
            raise IntentCompileError(
                "REVISIT_REGION needs at least one patch or region present in the snapshot"
            )
        spec = DecisionActionSpec(
            kind=kind,
            target_patch_ids=wanted,
            target_region_ids=wanted_regions,
        )
    elif action == "EXPAND_CANDIDATES":
        patches_for_expand = tuple(dict.fromkeys(target_patches + gap_patches))[:8]
        derived = _regions_for_patches(payload, patches_for_expand)
        expand_regions = list(dict.fromkeys(list(target_regions) + derived))[:8]
        spec = DecisionActionSpec(
            kind=kind,
            expand_reason=(intent.global_goal.objective or intent.planning.reasoning_summary or "expand")[:500],
            target_region_ids=tuple(expand_regions),
            target_patch_ids=patches_for_expand,
        )
    elif action == "STOP_COMPLETE":
        if intent.completion_assessment.recommendation != "STOP_COMPLETE":
            raise IntentCompileError("STOP_COMPLETE action disagrees with completion recommendation")
        if not kept_evidence:
            raise IntentCompileError("STOP_COMPLETE needs at least one valid evidence ref")
        spec = DecisionActionSpec(kind=kind)
    elif action == "STOP_BLOCKED":
        reason = (
            intent.planning.reasoning_summary
            or "; ".join(intent.completion_assessment.unresolved_requirements)
            or intent.global_goal.objective
        )
        if not reason.strip():
            raise IntentCompileError("STOP_BLOCKED needs a reason")
        spec = DecisionActionSpec(kind=kind, blocked_reason=reason[:500])
    else:  # pragma: no cover - NEXT_ACTIONS is closed
        raise IntentCompileError(f"unsupported action: {action!r}")

    if dropped_evidence:
        notes.append(f"dropped_unindexed_evidence_refs={len(dropped_evidence)}")
    if dropped_regions:
        notes.append(f"dropped_unknown_regions={len(dropped_regions)}")
    if dropped_patches:
        notes.append(f"dropped_unknown_patches={len(dropped_patches)}")
    if strict and action in ("SELECT_VIEW", "REVISIT_REGION") and not kept_evidence:
        notes.append("no_grounded_evidence_refs")

    decision = make_decision(
        decision_id=decision_id,
        snapshot=snapshot,
        action=spec,
        assessment=_assessment_for(intent),
        evidence_refs=tuple(kept_evidence[:12]),
        stop_recommendation=(action == "STOP_COMPLETE"),
        reason=(intent.planning.reasoning_summary or intent.global_goal.objective)[:1000],
        agent_name=agent_name or intent.agent_name,
        confidence=intent.completion_assessment.confidence,
    )
    report = {
        "intent_action": action,
        "gap_kinds": list(intent.gap_kinds()),
        "kept_evidence_refs": kept_evidence,
        "dropped_evidence_refs": dropped_evidence,
        "target_regions": list(target_regions),
        "target_patches": list(target_patches),
        "dropped_regions": list(dropped_regions),
        "dropped_patches": list(dropped_patches),
        "strict": bool(strict),
    }
    return CompileResult(
        decision=decision,
        dropped_evidence_refs=tuple(dropped_evidence),
        dropped_patches=dropped_patches + dropped_regions,
        notes=tuple(notes),
        action=action,
        intent=intent,
        report=report,
    )
