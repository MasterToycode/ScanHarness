"""Policies that consume the frozen ScanStateSnapshot (M3-2.2).

Three policies share one input contract and one candidate set:

``MockVLMPolicy``
    Deterministic stand-in for a VLM: reads only the snapshot JSON, emits one of
    the five actions with evidence references taken from the snapshot's own
    evidence index.

``MockAgentBridgePolicy``
    Adapter that reuses the existing :class:`agent_harness.policies.MockGlobalAgent`
    decision logic (no second implementation) by projecting the snapshot onto the
    legacy ``ScanContext`` and mapping the legacy action onto a v2 action.

``GreedySnapshotPolicy``
    Reference baseline: pick the feasible candidate with the best
    gain-per-motion-cost.  It is *not* the m2b Local Greedy NBV planner (that one
    needs the live planner callable); it is the honest snapshot-only counterpart
    used for ablation.

No policy can emit a control command: :class:`DecisionActionSpec` has no such
field and the validator scans the serialized decision for control-like keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from .decisions import (
    CompletenessVerdict,
    DecisionAction,
    DecisionActionSpec,
    ExplorationVerdict,
    ReconstructionAssessment,
    ReliabilityVerdict,
    ScanDecisionV2,
    StructuralVerdict,
    make_decision,
)

POLICY_SCHEMA_VERSION = "m3-2.2.policy.1"


# --------------------------------------------------------------------------- #
# snapshot helpers
# --------------------------------------------------------------------------- #


def _snapshot_dict(snapshot: Any) -> dict[str, Any]:
    if hasattr(snapshot, "as_dict") and callable(snapshot.as_dict):
        return dict(snapshot.as_dict())
    if isinstance(snapshot, Mapping):
        return dict(snapshot)
    raise TypeError("snapshot must expose as_dict() or be a mapping")


def _agg(evidence: Mapping[str, Any], family: str, metric: str) -> float | None:
    block = evidence.get(family) or {}
    entry = block.get(metric)
    if isinstance(entry, Mapping):
        value = entry.get("value")
        availability = entry.get("availability")
        if availability in ("unavailable", "degraded"):
            return None if availability == "unavailable" else _to_float(value)
        return _to_float(value)
    return _to_float(entry)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _patches(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(p) for p in ((snapshot.get("target_map") or {}).get("patches") or ()) if isinstance(p, Mapping)]


def _candidates(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    views = snapshot.get("candidate_views") or {}
    raw = views.get("candidate_list") if isinstance(views, Mapping) else views
    failed = set(_failed_candidate_ids(snapshot))
    return [
        dict(c)
        for c in (raw or ())
        if isinstance(c, Mapping) and str(c.get("candidate_id")) not in failed
    ]


def _feasible(candidate: Mapping[str, Any]) -> bool:
    return candidate.get("feasible") is True


def _evidence_ids(snapshot: Mapping[str, Any], *, families: Sequence[str]) -> tuple[str, ...]:
    index = ((snapshot.get("reconstruction_evidence") or {}).get("evidence_index") or {})
    picks: list[str] = []
    for evidence_id, record in index.items():
        if not isinstance(record, Mapping):
            continue
        family = str(record.get("family", ""))
        if family not in families:
            continue
        if record.get("available") is False or record.get("valid") is False:
            continue
        if record.get("target_patch_id"):
            continue  # prefer aggregate evidence in stop claims
        picks.append(str(evidence_id))
    picks.sort()
    return tuple(picks[:8])


def _assessment(snapshot: Mapping[str, Any]) -> ReconstructionAssessment:
    evidence = snapshot.get("reconstruction_evidence") or {}
    completeness = _agg(evidence, "completeness", "completeness_score")
    reliability = _agg(evidence, "reliability", "reliability_score")
    undone = _agg(evidence, "exploration", "undone_surface_fraction")
    unexplored = _agg(evidence, "exploration", "unexplored_direction_fraction")
    frontier = _agg(evidence, "exploration", "surface_frontier_voxels")
    if completeness is None:
        comp = CompletenessVerdict.UNKNOWN.value
    elif completeness >= 0.75:
        comp = CompletenessVerdict.SUFFICIENT.value
    else:
        comp = CompletenessVerdict.INSUFFICIENT.value
    if reliability is None:
        rel = ReliabilityVerdict.UNKNOWN.value
    elif reliability >= 0.75:
        rel = ReliabilityVerdict.RELIABLE.value
    elif reliability >= 0.45:
        rel = ReliabilityVerdict.PARTIALLY_RELIABLE.value
    else:
        rel = ReliabilityVerdict.UNRELIABLE.value
    blocked = frontier is not None and frontier <= 0 and (undone is None or undone <= 0.0)
    if blocked:
        expl = ExplorationVerdict.SATURATED.value
    elif unexplored is None and undone is None:
        expl = ExplorationVerdict.UNKNOWN.value
    else:
        expl = ExplorationVerdict.ACTIVE.value
    structural = (
        StructuralVerdict.SUFFICIENT.value
        if comp == CompletenessVerdict.SUFFICIENT.value and rel in (
            ReliabilityVerdict.RELIABLE.value,
            ReliabilityVerdict.PARTIALLY_RELIABLE.value,
        )
        else StructuralVerdict.UNCERTAIN.value
    )
    return ReconstructionAssessment(
        completeness=comp,
        geometry_reliability=rel,
        exploration_status=expl,
        structural_understanding=structural,
    )


def _worst_patch(snapshot: Mapping[str, Any], *, key: str) -> dict[str, Any] | None:
    patches = [p for p in _patches(snapshot) if p.get(key) is not None]
    if not patches:
        return None
    return min(patches, key=lambda p: (float(p.get(key)), str(p.get("patch_id"))))


def _candidate_for_patches(snapshot: Mapping[str, Any], patch_ids: Sequence[str]) -> dict[str, Any] | None:
    wanted = set(patch_ids)
    matches = [c for c in _candidates(snapshot) if wanted & set(c.get("target_patch_ids") or ()) and _feasible(c)]
    if not matches:
        return None
    return max(matches, key=lambda c: (float(c.get("expected_information_gain", {}).get("total", 0.0) or 0.0), str(c.get("candidate_id"))))


def _best_candidate(snapshot: Mapping[str, Any], *, by: str = "total") -> dict[str, Any] | None:
    pool = [c for c in _candidates(snapshot) if _feasible(c)]
    if not pool:
        return None

    def score(candidate: Mapping[str, Any]) -> float:
        gains = candidate.get("expected_information_gain") or {}
        if by == "surface":
            return float(gains.get("surface_voxels", 0.0) or 0.0)
        if by == "utility":
            cost = float(candidate.get("motion_cost") or 1.0)
            return float(gains.get("total", 0.0) or 0.0) / max(cost, 0.1)
        return float(gains.get("total", 0.0) or 0.0)

    return max(pool, key=lambda c: (score(c), str(c.get("candidate_id"))))


def _failed_candidate_ids(snapshot: Mapping[str, Any]) -> tuple[str, ...]:
    history = snapshot.get("agent_history") or {}
    ids: list[str] = []
    for item in history.get("failed_candidates") or ():
        if isinstance(item, Mapping) and item.get("candidate_id"):
            ids.append(str(item["candidate_id"]))
        elif isinstance(item, str):
            ids.append(item)
    return tuple(dict.fromkeys(ids))


# --------------------------------------------------------------------------- #
# protocol
# --------------------------------------------------------------------------- #


@runtime_checkable
class SnapshotPolicy(Protocol):
    name: str

    def decide(self, snapshot: Any) -> ScanDecisionV2:  # pragma: no cover - protocol
        ...


# --------------------------------------------------------------------------- #
# deterministic VLM stand-in
# --------------------------------------------------------------------------- #


@dataclass
class MockVLMPolicy:
    """Rule-based policy over the snapshot, no hidden state."""

    name: str = "mock_vlm"
    reliability_floor: float = 0.60
    unresolved_fraction_ceiling: float = 0.10
    completeness_floor: float = 0.75
    undone_ceiling: float = 0.10
    frontier_ceiling: float = 200.0
    max_steps_without_gain: int = 3

    # ------------------------------------------------------------------ decide
    def decide(self, snapshot: Any) -> ScanDecisionV2:
        snap = _snapshot_dict(snapshot)
        decision_id = f"decision_step{int((snap.get('metadata') or {}).get('decision_step', 0)):03d}"
        assessment = _assessment(snap)
        evidence = snap.get("reconstruction_evidence") or {}
        reliability = _agg(evidence, "reliability", "reliability_score")
        unreliable = _agg(evidence, "reliability", "unreliable_patch_fraction")
        completeness = _agg(evidence, "completeness", "completeness_score")
        undone = _agg(evidence, "exploration", "undone_surface_fraction")
        frontier = _agg(evidence, "exploration", "surface_frontier_voxels")

        # 1. reliability defect: revisit the worst patch
        if (reliability is not None and reliability < self.reliability_floor) or (
            unreliable is not None and unreliable > self.unresolved_fraction_ceiling
        ):
            worst = _worst_patch(snap, key="reliability_score")
            if worst is not None:
                patch_id = str(worst["patch_id"])
                candidate = _candidate_for_patches(snap, [patch_id])
                if candidate is not None:
                    refs = _evidence_ids(snap, families=("reliability",))
                    reason = (
                        f"reliability_score={reliability} below floor {self.reliability_floor}"
                        if reliability is not None
                        else f"unreliable_patch_fraction={unreliable} above ceiling "
                        f"{self.unresolved_fraction_ceiling}"
                    )
                    return self._decision(
                        snap,
                        decision_id=decision_id,
                        action=DecisionActionSpec(
                            kind=DecisionAction.REVISIT_REGION,
                            candidate_id=str(candidate["candidate_id"]),
                            target_patch_ids=(patch_id,),
                            target_region_ids=tuple(candidate.get("target_region_ids") or ()),
                        ),
                        assessment=assessment,
                        evidence_refs=refs,
                        reason=reason,
                    )
                # No feasible candidate targets that patch on this snapshot: fall
                # through to the completeness branch instead of proposing an
                # unexecutable REVISIT_REGION (the validator would reject it).

        # 2. completeness / sampling defect: look where the most surface is missing
        if (completeness is not None and completeness < self.completeness_floor) or (
            undone is not None and undone > self.undone_ceiling
        ):
            candidate = _best_candidate(snap, by="surface") or _best_candidate(snap, by="total")
            if candidate is not None:
                return self._decision(
                    snap,
                    decision_id=decision_id,
                    action=DecisionActionSpec(
                        kind=DecisionAction.SELECT_VIEW,
                        candidate_id=str(candidate["candidate_id"]),
                        target_patch_ids=tuple(candidate.get("target_patch_ids") or ()),
                        target_frontier_ids=tuple(candidate.get("target_frontier_ids") or ()),
                        target_region_ids=tuple(candidate.get("target_region_ids") or ()),
                    ),
                    assessment=assessment,
                    evidence_refs=_evidence_ids(snap, families=("completeness", "exploration")),
                    reason=(
                        f"completeness_score={completeness} undone_surface_fraction={undone}; "
                        f"choose candidate {candidate['candidate_id']} for missing surface"
                    ),
                )

        # 3. exploration still active: take the best total-gain candidate
        if frontier is not None and frontier > self.frontier_ceiling:
            candidate = _best_candidate(snap, by="total")
            if candidate is not None:
                return self._decision(
                    snap,
                    decision_id=decision_id,
                    action=DecisionActionSpec(
                        kind=DecisionAction.SELECT_VIEW,
                        candidate_id=str(candidate["candidate_id"]),
                        target_frontier_ids=tuple(candidate.get("target_frontier_ids") or ()),
                        target_patch_ids=tuple(candidate.get("target_patch_ids") or ()),
                        target_region_ids=tuple(candidate.get("target_region_ids") or ()),
                    ),
                    assessment=assessment,
                    evidence_refs=_evidence_ids(snap, families=("exploration", "completeness")),
                    reason=f"surface_frontier_voxels={frontier} above {self.frontier_ceiling}",
                )

        # 4. candidate space exhausted but reconstruction not complete: expand
        if _best_candidate(snap) is None:
            failed = _failed_candidate_ids(snap)
            directions = self._directions(snap)
            if assessment.completeness == CompletenessVerdict.SUFFICIENT.value and assessment.geometry_reliability in (
                ReliabilityVerdict.RELIABLE.value,
                ReliabilityVerdict.PARTIALLY_RELIABLE.value,
            ):
                return self._decision(
                    snap,
                    decision_id=decision_id,
                    action=DecisionActionSpec(kind=DecisionAction.STOP_COMPLETE),
                    assessment=assessment,
                    evidence_refs=_evidence_ids(snap, families=("completeness", "reliability")),
                    stop_recommendation=True,
                    reason="evidence sufficient and no feasible candidate remains",
                )
            targets = tuple(
                sorted(
                    {
                        str(p["patch_id"])
                        for p in _patches(snap)
                        if (p.get("undone_fraction") or 0) > 0
                    }
                )
            )[:6]
            if targets or directions:
                return self._decision(
                    snap,
                    decision_id=decision_id,
                    action=DecisionActionSpec(
                        kind=DecisionAction.EXPAND_CANDIDATES,
                        target_patch_ids=targets,
                        requested_view_directions=directions,
                        expand_reason="no feasible candidate in the current pool",
                    ),
                    assessment=assessment,
                    evidence_refs=_evidence_ids(snap, families=("completeness", "exploration")),
                    reason="candidate pool exhausted; widen the viewpoint search",
                )
            return self._decision(
                snap,
                decision_id=decision_id,
                action=DecisionActionSpec(
                    kind=DecisionAction.STOP_BLOCKED,
                    blocked_reason="no feasible candidate and no expansion target",
                    failed_candidate_ids=failed,
                    recovery_conditions=("provide_new_target_regions", "increase_motion_clearance"),
                ),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("exploration",)),
                reason="blocked: nothing feasible to try and nothing left to expand",
            )

        # 5. requirements met: recommend stop with evidence
        if (
            assessment.completeness == CompletenessVerdict.SUFFICIENT.value
            and assessment.geometry_reliability
            in (ReliabilityVerdict.RELIABLE.value, ReliabilityVerdict.PARTIALLY_RELIABLE.value)
            and (undone is None or undone <= self.undone_ceiling)
        ):
            return self._decision(
                snap,
                decision_id=decision_id,
                action=DecisionActionSpec(kind=DecisionAction.STOP_COMPLETE),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("completeness", "reliability")),
                stop_recommendation=True,
                reason=(
                    f"completeness_score={completeness} reliability_score={reliability} "
                    f"undone_surface_fraction={undone}: requirements met"
                ),
            )

        # 6. fall through: take the best remaining candidate
        candidate = _best_candidate(snap, by="utility")
        if candidate is not None:
            return self._decision(
                snap,
                decision_id=decision_id,
                action=DecisionActionSpec(
                    kind=DecisionAction.SELECT_VIEW,
                    candidate_id=str(candidate["candidate_id"]),
                    target_patch_ids=tuple(candidate.get("target_patch_ids") or ()),
                    target_region_ids=tuple(candidate.get("target_region_ids") or ()),
                ),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("exploration",)),
                reason="best remaining expected utility",
            )
        return self._decision(
            snap,
            decision_id=decision_id,
            action=DecisionActionSpec(
                kind=DecisionAction.STOP_BLOCKED,
                blocked_reason="no candidate and completion requirements not met",
                failed_candidate_ids=_failed_candidate_ids(snap),
                recovery_conditions=("new_observation_required",),
            ),
            assessment=assessment,
            evidence_refs=_evidence_ids(snap, families=("exploration",)),
            reason="blocked: evidence insufficient and no candidate available",
        )

    # ----------------------------------------------------------------- helpers
    def _decision(
        self,
        snap: Mapping[str, Any],
        *,
        decision_id: str,
        action: DecisionActionSpec,
        assessment: ReconstructionAssessment,
        evidence_refs: Sequence[str],
        reason: str,
        stop_recommendation: bool = False,
    ) -> ScanDecisionV2:
        return make_decision(
            decision_id=decision_id,
            snapshot=snap,
            action=action,
            assessment=assessment,
            evidence_refs=tuple(evidence_refs),
            stop_recommendation=stop_recommendation,
            reason=reason,
            agent_name=self.name,
        )

    @staticmethod
    def _directions(snapshot: Mapping[str, Any]) -> tuple[tuple[float, float, float], ...]:
        evidence = snapshot.get("reconstruction_evidence") or {}
        block = evidence.get("exploration") or {}
        raw = block.get("directions")
        out: list[tuple[float, float, float]] = []
        if isinstance(raw, Sequence):
            for item in raw[:3]:
                if isinstance(item, Mapping) and item.get("direction"):
                    values = item["direction"]
                    if len(values) == 3:
                        out.append(tuple(float(v) for v in values))
        return tuple(out)


# --------------------------------------------------------------------------- #
# bridge to the legacy MockGlobalAgent (no duplicated logic)
# --------------------------------------------------------------------------- #


@dataclass
class MockAgentBridgePolicy:
    """Reuse ``MockGlobalAgent`` by projecting the snapshot onto ScanContext."""

    name: str = "mock_agent_bridge"
    agent: Any = None

    def decide(self, snapshot: Any) -> ScanDecisionV2:
        from .policies import MockGlobalAgent  # local import keeps this module light

        from .scan_context_bridge import snapshot_to_scan_context, legacy_decision_to_v2

        snap = _snapshot_dict(snapshot)
        agent = self.agent or MockGlobalAgent()
        context = snapshot_to_scan_context(snap)
        legacy = agent.decide(context)
        return legacy_decision_to_v2(legacy, snap, agent_name=self.name)


# --------------------------------------------------------------------------- #
# greedy reference baseline
# --------------------------------------------------------------------------- #


@dataclass
class GreedySnapshotPolicy:
    """Snapshot-only baseline: max expected gain per unit motion cost."""

    name: str = "greedy_over_snapshot"

    def decide(self, snapshot: Any) -> ScanDecisionV2:
        snap = _snapshot_dict(snapshot)
        decision_id = f"decision_step{int((snap.get('metadata') or {}).get('decision_step', 0)):03d}"
        assessment = _assessment(snap)
        evidence = snap.get("reconstruction_evidence") or {}
        candidates = [c for c in _candidates(snap) if _feasible(c) and c.get("candidate_id")]
        if candidates:
            def utility(candidate: Mapping[str, Any]) -> float:
                gains = candidate.get("expected_information_gain") or {}
                cost = float(candidate.get("motion_cost") or 1.0)
                return float(gains.get("total", 0.0) or 0.0) / max(cost, 0.1)

            best = max(candidates, key=lambda c: (utility(c), str(c.get("candidate_id"))))
            return make_decision(
                decision_id=decision_id,
                snapshot=snap,
                action=DecisionActionSpec(
                    kind=DecisionAction.SELECT_VIEW,
                    candidate_id=str(best["candidate_id"]),
                    target_patch_ids=tuple(best.get("target_patch_ids") or ()),
                    target_frontier_ids=tuple(best.get("target_frontier_ids") or ()),
                    target_region_ids=tuple(best.get("target_region_ids") or ()),
                ),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("completeness", "exploration")),
                reason="greedy reference: highest predicted total gain per motion cost",
                agent_name=self.name,
            )
        completeness = _agg(evidence, "completeness", "completeness_score")
        reliability = _agg(evidence, "reliability", "reliability_score")
        if (
            completeness is not None
            and completeness >= 0.75
            and (reliability is None or reliability >= 0.45)
        ):
            return make_decision(
                decision_id=decision_id,
                snapshot=snap,
                action=DecisionActionSpec(kind=DecisionAction.STOP_COMPLETE),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("completeness", "reliability")),
                stop_recommendation=True,
                reason="no feasible candidate left and evidence is sufficient",
                agent_name=self.name,
            )
        return make_decision(
            decision_id=decision_id,
            snapshot=snap,
            action=DecisionActionSpec(
                kind=DecisionAction.STOP_BLOCKED,
                blocked_reason="no feasible candidate in the snapshot",
                recovery_conditions=("expand_candidates",),
            ),
            assessment=assessment,
            evidence_refs=_evidence_ids(snap, families=("exploration",)),
            reason="blocked: candidate list is empty",
            agent_name=self.name,
        )


POLICY_TYPES = {
    "mock_vlm": MockVLMPolicy,
    "mock_agent": MockAgentBridgePolicy,
    "greedy": GreedySnapshotPolicy,
}


def make_snapshot_policy(kind: str, **kwargs: Any) -> SnapshotPolicy:
    key = str(kind).strip().lower()
    if key not in POLICY_TYPES:
        raise ValueError(f"unknown policy {kind!r}; expected one of {sorted(POLICY_TYPES)}")
    return POLICY_TYPES[key](**kwargs)


__all__ = [
    "POLICY_SCHEMA_VERSION",
    "SnapshotPolicy",
    "MockVLMPolicy",
    "MockAgentBridgePolicy",
    "GreedySnapshotPolicy",
    "make_snapshot_policy",
]
