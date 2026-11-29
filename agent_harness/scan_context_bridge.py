"""Projections between the M3-2.2 snapshot and the legacy ScanContext/ScanDecision.

The legacy ``MockGlobalAgent`` and the legacy executor speak ``ScanContext`` /
``ScanDecision`` (M3-2 Batch 2).  Rather than re-implementing that policy for the
new snapshot, this module projects one onto the other:

* ``snapshot_to_scan_context`` builds a *read-only* context from the snapshot
  JSON; it does not add information the snapshot does not carry.
* ``legacy_decision_to_v2`` maps the legacy five-ish actions onto the frozen v2
  actions.  Where the legacy decision cannot be expressed honestly (a bare
  camera pose with no checked candidate), the projection returns a
  ``STOP_BLOCKED`` decision naming the limitation instead of inventing a
  candidate id.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .decisions import _cooling_failed_candidate_ids
from .vlm_contracts import (
    CandidateProposal,
    EvidenceFamily,
    EvidenceSummary,
    ObservationGain,
    ObservationRef,
    RenderRef,
    ScanAction,
    ScanContext,
    ScanDecision,
    VLM_CONTRACT_VERSION,
)

_LEGACY_FAMILIES = ("completeness", "reliability", "exploration")


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _aggregates(block: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(block, Mapping):
        return out
    for key, value in block.items():
        if isinstance(value, Mapping) and "value" in value:
            out[str(key)] = {
                "value": value.get("value"),
                "unit": value.get("unit"),
                "availability": value.get("availability"),
            }
        elif isinstance(value, (int, float)):
            out[str(key)] = {"value": float(value), "unit": None, "availability": "available"}
    return out


def _pose(value: Any) -> tuple[tuple[float, ...], ...] | None:
    if value is None:
        return None
    try:
        rows = tuple(tuple(float(v) for v in row) for row in value)
    except TypeError:
        return None
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        return None
    return rows


def snapshot_to_scan_context(snapshot: Mapping[str, Any]) -> ScanContext:
    """Build the legacy read-only context from a snapshot mapping."""

    meta = _mapping(snapshot.get("metadata"))
    robot = _mapping(snapshot.get("robot_state"))
    camera = _mapping(robot.get("camera"))
    sensor_state = _mapping(snapshot.get("sensor_state"))
    target = _mapping(snapshot.get("target_map"))
    evidence = _mapping(snapshot.get("reconstruction_evidence"))
    views = _mapping(snapshot.get("candidate_views"))
    history = _mapping(snapshot.get("agent_history"))
    task = _mapping(snapshot.get("task_state"))

    evidence_map: dict[str, EvidenceSummary] = {}
    for family in _LEGACY_FAMILIES:
        block = evidence.get(family)
        if not isinstance(block, Mapping):
            continue
        aggregate_map = _aggregates(block)
        worst = tuple(
            dict(p)
            for p in (block.get("worst_patches") or ())
            if isinstance(p, Mapping)
        )
        unavailable = tuple(
            str(k)
            for k, v in block.items()
            if isinstance(v, Mapping) and v.get("availability") == "unavailable"
        )
        evidence_map[family] = EvidenceSummary(
            family=EvidenceFamily(family),
            aggregates=aggregate_map,
            worst_patches=worst,
            unavailable_metrics=unavailable,
        )

    camera_pose = _pose(camera.get("pose_world_optical")) or ()
    observation_ref = ObservationRef(
        observation_id=str(meta.get("snapshot_id", "")),
        simulation_frame_id=int(meta.get("decision_step", 0)),
        depth_artifact=str(sensor_state.get("current_depth_visualization_ref") or ""),
        rgb_artifact=sensor_state.get("current_rgb_ref"),
        target_mask_artifact=None,
        intrinsics={str(k): float(v) for k, v in _mapping(sensor_state.get("camera_intrinsics")).items() if isinstance(v, (int, float))},
        valid_depth_ratio=camera.get("depth_valid_ratio"),
        valid_target_pixels=None,
        observation_valid=bool(camera.get("observation_valid", True)),
        invalid_reason=None,
        pose_source="robot_fk",
    )

    candidates: list[CandidateProposal] = []
    # A failed candidate leaves the proposal list only while it is cooling.
    # ``decisions.py`` owns that window (it rejects SELECT_VIEW of a cooling id
    # as ``candidate_known_failed`` and lets the id return afterwards), so the
    # context mirrors it exactly: dropping ids forever here made the pool's
    # retry after the cooldown unreachable, because the validator then saw a
    # candidate the context never offered.
    cooling_ids = _cooling_failed_candidate_ids(snapshot)
    for item in views.get("candidate_list") or ():
        if not isinstance(item, Mapping):
            continue
        if str(item.get("candidate_id")) in cooling_ids:
            continue
        gains = _mapping(item.get("expected_information_gain"))
        feasibility = _mapping(item.get("motion_feasibility"))
        pose = _pose(item.get("camera_pose_world_optical"))
        if pose is None:
            continue
        candidates.append(
            CandidateProposal(
                candidate_id=str(item.get("candidate_id")),
                camera_pose_world_optical=pose,
                predicted_surface_gain=int(round(float(gains.get("surface_voxels", 0.0) or 0.0))),
                predicted_free_unknown_gain=int(round(float(gains.get("free_unknown_voxels", 0.0) or 0.0))),
                predicted_total_gain=float(gains.get("total", 0.0) or 0.0),
                target_patch_ids=tuple(str(v) for v in item.get("target_patch_ids") or ()),
                frontier_ids=tuple(str(v) for v in item.get("target_frontier_ids") or ()),
                feasible=feasibility.get("feasible"),
                feasibility_reason=feasibility.get("reason"),
                target_region_ids=tuple(
                    str(v) for v in item.get("target_region_ids") or ()
                ),
            )
        )

    renders = tuple(
        RenderRef(
            view_id=str(item.get("kind", "render")),
            path=str(item.get("path", "")),
            camera_pose_world_optical=_pose(item.get("camera_pose_world_optical")) or (),
            width=int(item.get("width", 0) or 0),
            height=int(item.get("height", 0) or 0),
            point_count=int(target.get("accumulated_points", 0) or 0),
        )
        for item in (snapshot.get("attachments") or ())
        if isinstance(item, Mapping) and item.get("kind") and item.get("path")
    )

    gains_history: list[ObservationGain] = []
    for item in history.get("recent_observations") or ():
        if not isinstance(item, Mapping):
            continue
        gains_history.append(
            ObservationGain(
                observation_id=str(item.get("observation_id", "")),
                decision_step=int(item.get("decision_step", 0) or 0),
                valid=bool(item.get("valid", True)),
                new_surface_voxels=int(item.get("new_surface_voxels", 0) or 0),
                new_free_voxels=int(item.get("new_free_voxels", 0) or 0),
                map_version_after=int(item.get("map_version_after", 0) or 0),
            )
        )

    patch_ids = tuple(str(p.get("patch_id")) for p in (target.get("patches") or ()) if isinstance(p, Mapping))
    frontier_ids = tuple(
        str(p.get("frontier_id")) for p in (target.get("frontier_bins") or ()) if isinstance(p, Mapping)
    )
    return ScanContext(
        contract_version=VLM_CONTRACT_VERSION,
        episode_id=str(meta.get("episode_id", "")),
        run_id=str(meta.get("run_id", "")),
        decision_step=int(meta.get("decision_step", 0)),
        map_version=int(meta.get("map_version", 0)),
        observation=observation_ref,
        camera_pose_world_optical={
            "matrix_to_from": [list(r) for r in camera_pose] if camera_pose else None,
            "from_frame": "camera_optical",
            "to_frame": "world",
        },
        robot_state=robot,
        accumulated_cloud_ref=target.get("pointcloud_ref"),
        accumulated_point_count=int(target.get("accumulated_points", 0) or 0),
        render_refs=renders,
        evidence=evidence_map,
        candidate_proposals=tuple(candidates),
        observation_history=tuple(gains_history),
        region_hint={"patch_ids": list(patch_ids), "frontier_ids": list(frontier_ids)},
        gt_present=False,
        notes=(
            f"projected from snapshot {meta.get('snapshot_id')}",
            f"remaining_budget={task.get('remaining_budget')}",
        ),
    )


def legacy_decision_to_v2(
    decision: ScanDecision,
    snapshot: Mapping[str, Any],
    *,
    agent_name: str = "legacy_wrapper",
):
    """Map a legacy ScanDecision onto a frozen v2 decision (honest failures)."""

    from .decisions import (
        DecisionAction,
        DecisionActionSpec,
        ReliabilityVerdict,
        make_decision,
    )
    from .policies_v2 import _assessment, _evidence_ids, _snapshot_dict

    snap = _snapshot_dict(snapshot)
    meta = _mapping(snap.get("metadata"))
    decision_id = f"decision_step{int(meta.get('decision_step', 0)):03d}"
    assessment = _assessment(snap)
    reason = decision.rationale or f"legacy action {decision.action.value}"
    action = decision.action

    if action is ScanAction.SELECT_VIEW:
        candidate_id = decision.candidate_id
        known = {
            str(c.get("candidate_id"))
            for c in (_mapping(snap.get("candidate_views")).get("candidate_list") or ())
            if isinstance(c, Mapping)
        }
        if candidate_id and str(candidate_id) in known:
            return make_decision(
                decision_id=decision_id,
                snapshot=snap,
                action=DecisionActionSpec(
                    kind=DecisionAction.SELECT_VIEW,
                    candidate_id=str(candidate_id),
                    target_patch_ids=tuple(decision.target_patch_ids),
                ),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("completeness", "exploration")),
                reason=reason,
                agent_name=agent_name,
            )
        return make_decision(
            decision_id=decision_id,
            snapshot=snap,
            action=DecisionActionSpec(
                kind=DecisionAction.STOP_BLOCKED,
                blocked_reason=(
                    "legacy planner proposed a camera pose that is not a checked candidate; "
                    "the v2 contract only accepts candidate ids"
                ),
                recovery_conditions=("register_legacy_pose_as_candidate",),
            ),
            assessment=assessment,
            evidence_refs=_evidence_ids(snap, families=("exploration",)),
            reason="legacy pose cannot be projected into the v2 candidate contract",
            agent_name=agent_name,
        )

    if action is ScanAction.VERIFY_REGION:
        patches = tuple(str(v) for v in decision.target_patch_ids)
        known_patches = {
            str(p.get("patch_id"))
            for p in (_mapping(snap.get("target_map")).get("patches") or ())
            if isinstance(p, Mapping)
        }
        if patches and set(patches) <= known_patches:
            return make_decision(
                decision_id=decision_id,
                snapshot=snap,
                action=DecisionActionSpec(
                    kind=DecisionAction.REVISIT_REGION,
                    target_patch_ids=patches,
                ),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("reliability",)),
                reason=reason,
                agent_name=agent_name,
            )
        return make_decision(
            decision_id=decision_id,
            snapshot=snap,
            action=DecisionActionSpec(
                kind=DecisionAction.STOP_BLOCKED,
                blocked_reason="legacy verify_region named patches absent from the snapshot",
                recovery_conditions=("rebuild_snapshot",),
            ),
            assessment=assessment,
            evidence_refs=_evidence_ids(snap, families=("reliability",)),
            reason="legacy patch ids are not part of the current snapshot",
            agent_name=agent_name,
        )

    if action is ScanAction.STOP_PROPOSED:
        refs = _evidence_ids(snap, families=("completeness", "reliability"))
        if assessment.geometry_reliability in (
            ReliabilityVerdict.UNKNOWN.value,
            ReliabilityVerdict.UNRELIABLE.value,
        ):
            return make_decision(
                decision_id=decision_id,
                snapshot=snap,
                action=DecisionActionSpec(
                    kind=DecisionAction.STOP_BLOCKED,
                    blocked_reason="legacy stop proposed without a reliability verdict",
                    recovery_conditions=("collect_more_views",),
                ),
                assessment=assessment,
                evidence_refs=refs,
                reason="legacy stop recommendation is not backed by reliability evidence",
                agent_name=agent_name,
            )
        return make_decision(
            decision_id=decision_id,
            snapshot=snap,
            action=DecisionActionSpec(kind=DecisionAction.STOP_COMPLETE),
            assessment=assessment,
            evidence_refs=refs,
            stop_recommendation=True,
            reason=reason,
            agent_name=agent_name,
        )

    if action is ScanAction.CONTINUE:
        best = None
        for candidate in _mapping(snap.get("candidate_views")).get("candidate_list") or ():
            if not isinstance(candidate, Mapping):
                continue
            if _mapping(candidate.get("motion_feasibility")).get("feasible") is False:
                continue
            if best is None:
                best = candidate
            else:
                def gain(c: Mapping[str, Any]) -> float:
                    return float(_mapping(c.get("expected_information_gain")).get("total", 0.0) or 0.0)

                if gain(candidate) > gain(best):
                    best = candidate
        if best is not None:
            return make_decision(
                decision_id=decision_id,
                snapshot=snap,
                action=DecisionActionSpec(
                    kind=DecisionAction.SELECT_VIEW,
                    candidate_id=str(best.get("candidate_id")),
                ),
                assessment=assessment,
                evidence_refs=_evidence_ids(snap, families=("completeness",)),
                reason="legacy continue mapped to the best feasible candidate",
                agent_name=agent_name,
            )
        return make_decision(
            decision_id=decision_id,
            snapshot=snap,
            action=DecisionActionSpec(
                kind=DecisionAction.EXPAND_CANDIDATES,
                expand_reason="legacy asked to continue but no candidate is feasible",
            ),
            assessment=assessment,
            evidence_refs=_evidence_ids(snap, families=("exploration",)),
            reason="legacy continue has no feasible candidate to execute",
            agent_name=agent_name,
        )

    # UNCERTAIN (and anything new): blocked, with the legacy reason kept auditable.
    return make_decision(
        decision_id=decision_id,
        snapshot=snap,
        action=DecisionActionSpec(
            kind=DecisionAction.STOP_BLOCKED,
            blocked_reason=(
                decision.uncertainty_reason
                or "legacy policy reported uncertainty without an executable action"
            ),
            recovery_conditions=("provide_more_evidence",),
        ),
        assessment=assessment,
        evidence_refs=_evidence_ids(snap, families=("exploration",)),
        reason=reason,
        agent_name=agent_name,
    )


def v2_to_legacy_decision(decision, snapshot: Mapping[str, Any]) -> ScanDecision:
    """Project an executable v2 decision onto the legacy executor contract.

    Only SELECT_VIEW / REVISIT_REGION are executable here; stop and expand
    decisions are handled by the v2 loop itself.
    """

    from .decisions import DecisionAction
    from .vlm_contracts import EvidenceClaim, StopEvidence

    snap = dict(snapshot)
    meta = _mapping(snap.get("metadata"))
    kind = decision.action.kind
    if kind is DecisionAction.SELECT_VIEW:
        action = ScanAction.SELECT_VIEW
    elif kind is DecisionAction.REVISIT_REGION:
        action = ScanAction.VERIFY_REGION
    else:
        raise ValueError(f"{kind.value} is not an executable action in the legacy executor")

    claims = tuple(
        EvidenceClaim(
            claim=f"cited evidence {ref}",
            metric_id=ref,
            value=None,
            unit="mixed",
            threshold=None,
            source="snapshot.evidence_index",
        )
        for ref in decision.evidence_refs[:8]
    )
    # The v2 snapshot truncates patches/frontiers (max_patches/max_frontiers),
    # while a candidate may still target a patch outside that excerpt.  The
    # legacy contract only accepts ids present in its context, so project the
    # ids onto the snapshot's visible sets instead of failing the whole step.
    visible_patches = {
        str(p.get("patch_id"))
        for p in (_mapping(snap.get("target_map")).get("patches") or ())
        if isinstance(p, Mapping) and p.get("patch_id")
    }
    visible_frontiers = {
        str(p.get("frontier_id"))
        for p in (_mapping(snap.get("target_map")).get("frontier_bins") or ())
        if isinstance(p, Mapping) and p.get("frontier_id")
    }
    target_patches = tuple(
        pid for pid in decision.action.target_patch_ids if str(pid) in visible_patches
    )
    target_frontiers = tuple(
        fid for fid in decision.action.target_frontier_ids if str(fid) in visible_frontiers
    )
    target_regions = tuple(decision.action.target_region_ids)
    if action is ScanAction.VERIFY_REGION and not target_patches and not target_regions:
        # Nothing left to verify in the visible excerpt: execute it as a plain
        # select-view on the already validated candidate instead.
        action = ScanAction.SELECT_VIEW
    return ScanDecision(
        contract_version=VLM_CONTRACT_VERSION,
        action=action,
        based_on_map_version=int(decision.based_on.map_version),
        target_patch_ids=target_patches,
        target_frontier_ids=target_frontiers,
        target_region_ids=target_regions,
        candidate_id=decision.action.candidate_id,
        suggested_camera_pose_world_optical=(
            None
            if decision.action.suggested_camera_pose_world_optical is None
            else tuple(tuple(float(v) for v in row) for row in decision.action.suggested_camera_pose_world_optical)
        ),
        claims=claims,
        stop_evidence=StopEvidence(summary=decision.reason or "n/a"),
        rationale=decision.reason,
        uncertainty_reason=None,
        agent_name=decision.agent_name,
    )


__all__ = ["snapshot_to_scan_context", "legacy_decision_to_v2", "v2_to_legacy_decision"]
