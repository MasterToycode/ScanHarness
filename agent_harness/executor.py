"""Decision executor: ScanDecision -> MotionBackend -> simulator, honestly.

This is the "execution" leg of the batch-2 loop.  It is deliberately narrow:

* it never invents a camera pose that the motion layer has not checked (the
  backend's ``plan`` is always called first, and an infeasible plan is not
  executed);
* it never executes a decision whose ``based_on_map_version`` no longer matches
  the context it was made from (stale decisions are rejected, not "repaired");
* every decision is logged as one JSON document, including rejections, so a
  later reader can audit what the agent asked for and what the robot did;
* a ``STOP_PROPOSED`` decision is never honoured on the agent's word alone: the
  independent :class:`agent_harness.stop_guard.StopGuard` must approve it.

The executor owns the plan/execute calls but not the simulator's ``update()``:
the loop must fuse the captured frame (``sim.update``) after an execution, which
is what makes the next decision see the new map version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import TraceEvent, TraceEventType
from .motion_backend import CameraPoseGoal, ExecutionResult, MotionBackend, MotionPlan
from .vlm_contracts import (
    CandidateProposal,
    ScanAction,
    ScanContext,
    ScanDecision,
    validate_decision,
)

EXECUTOR_VERSION = "m3-2.batch2.executor.1"

#: Outcome tokens.  They describe what the *executor* did, not what the robot is.
OUTCOME_EXECUTED_OK = "executed_ok"
OUTCOME_EXECUTION_FAILED = "execution_failed"
OUTCOME_INFEASIBLE = "infeasible"
OUTCOME_REJECTED = "rejected"
OUTCOME_NOT_EXECUTED = "not_executed"
OUTCOME_STOP_APPROVED = "stop_approved"
OUTCOME_STOP_DENIED = "stop_denied"


@dataclass
class ExecutorOutcome:
    """What one decision turned into."""

    status: str
    action: str
    decision_step: int
    candidate_id: str | None = None
    target_patch_ids: tuple[str, ...] = ()
    moved: bool = False
    plan: MotionPlan | None = None
    execution: ExecutionResult | None = None
    stop_report: Any = None
    rejection_reasons: tuple[str, ...] = ()
    fallback_policy: str | None = None
    record: dict[str, Any] = field(default_factory=dict)
    #: Raw ``ActionResult`` from the simulator (never serialized).  The loop needs
    #: it for ``simulator.update(observation, result)``.
    raw_result: Any = None

    @property
    def executed(self) -> bool:
        return self.status in (OUTCOME_EXECUTED_OK, OUTCOME_EXECUTION_FAILED)

    @property
    def ok(self) -> bool:
        return self.status == OUTCOME_EXECUTED_OK

    def as_dict(self) -> dict[str, Any]:
        return {
            "executor_version": EXECUTOR_VERSION,
            "status": self.status,
            "action": self.action,
            "decision_step": int(self.decision_step),
            "candidate_id": self.candidate_id,
            "target_patch_ids": list(self.target_patch_ids),
            "moved": bool(self.moved),
            "plan": _plan_dict(self.plan),
            "execution": None if self.execution is None else _execution_dict(self.execution),
            "stop_report": None if self.stop_report is None else _stop_dict(self.stop_report),
            "rejection_reasons": list(self.rejection_reasons),
            "fallback_policy": self.fallback_policy,
            "record": dict(self.record),
        }


def _plan_dict(plan: MotionPlan | None) -> dict[str, Any] | None:
    if plan is None:
        return None
    return {
        "plan_id": plan.plan_id,
        "goal": {
            "candidate_id": plan.goal.candidate_id,
            "target_patch_ids": list(plan.goal.target_patch_ids),
            "map_version": int(plan.goal.map_version),
            "pose_world_optical": [[float(v) for v in row] for row in plan.goal.pose_world_optical],
        },
        "feasible": bool(plan.feasibility.feasible),
        "reason": plan.feasibility.reason,
        "ik_ok": plan.feasibility.ik_ok,
        "clearance_m": plan.feasibility.clearance_m,
        "work_distance_m": plan.feasibility.work_distance_m,
        "base_pose_world": None
        if plan.base_pose_world is None
        else [[float(v) for v in row] for row in plan.base_pose_world],
        "q_goal_rad": None if plan.q_goal_rad is None else [float(v) for v in plan.q_goal_rad],
        "trajectory_len": len(plan.trajectory),
        "feasibility_detail": dict(plan.feasibility.detail),
        "metadata": dict(plan.metadata),
    }


def _execution_dict(execution: ExecutionResult) -> dict[str, Any]:
    return {
        "plan_id": execution.plan_id,
        "status": execution.status,
        "reached_camera_pose_world_optical": None
        if execution.reached_camera_pose_world_optical is None
        else [[float(v) for v in row] for row in execution.reached_camera_pose_world_optical],
        "position_error_m": execution.position_error_m,
        "detail": _jsonable(execution.detail),
    }


def _stop_dict(report: Any) -> dict[str, Any]:
    if hasattr(report, "as_dict"):
        return report.as_dict()
    return {"report": str(report)}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [[float(v) for v in row] if hasattr(row, "__len__") else float(row) for row in value]
    if isinstance(value, (np.floating, np.integer)):
        return float(value) if isinstance(value, np.floating) else int(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _pose_matrix(pose: Any) -> tuple[tuple[float, ...], ...]:
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("camera pose must be a 4x4 matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("camera pose contains non-finite values")
    return tuple(tuple(float(v) for v in row) for row in matrix)


def _look_at_point(candidate: Any) -> tuple[float, float, float] | None:
    """World aim point a candidate carries, or ``None`` when it has none.

    The candidate's ``target_point_world`` is what the safety gate needs for its
    work-distance check; a malformed point is dropped rather than guessed.
    """

    if candidate is None:
        return None
    point = getattr(candidate, "target_point_world", None)
    if point is None:
        return None
    try:
        arr = np.asarray(point, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        return None
    return (float(arr[0]), float(arr[1]), float(arr[2]))


class DecisionExecutor:
    """Turn one validated :class:`ScanDecision` into motion (or a refusal)."""

    def __init__(
        self,
        backend: MotionBackend,
        *,
        trace: Any = None,
        decision_log_dir: str | Path | None = None,
        stop_guard: Any = None,
    ) -> None:
        if backend is None:
            raise ValueError("DecisionExecutor needs a motion backend")
        self.backend = backend
        self.trace = trace
        self.decision_log_dir = None if decision_log_dir is None else Path(decision_log_dir)
        self.stop_guard = stop_guard
        self._log_counter = 0

    # ---------------------------------------------------------------- public
    def execute(
        self,
        decision: ScanDecision,
        *,
        context: ScanContext,
        pool: Any = None,
        fallback_policy: Any = None,
        remaining_steps: int = 0,
        feasible_candidate_count: int | None = None,
        best_candidate_gain: float | None = None,
        recent_execution_failures: int = 0,
        budget_exhausted: bool = False,
    ) -> ExecutorOutcome:
        step = int(decision.based_on_map_version)
        errors = validate_decision(decision, context)
        if decision.based_on_map_version != context.map_version:
            errors.append(
                f"stale decision: based_on_map_version={decision.based_on_map_version} "
                f"context map_version={context.map_version}"
            )
        if errors:
            outcome = ExecutorOutcome(
                status=OUTCOME_REJECTED,
                action=decision.action.value,
                decision_step=step,
                candidate_id=decision.candidate_id,
                target_patch_ids=tuple(decision.target_patch_ids),
                rejection_reasons=tuple(errors),
            )
            self._finish(decision, context, outcome)
            return outcome

        action = decision.action
        if action in (ScanAction.CONTINUE, ScanAction.UNCERTAIN):
            if fallback_policy is None:
                outcome = ExecutorOutcome(
                    status=OUTCOME_NOT_EXECUTED,
                    action=action.value,
                    decision_step=step,
                    rejection_reasons=(f"{action.value.lower()}_without_fallback_policy",),
                )
                self._finish(decision, context, outcome)
                return outcome
            fallback_decision = fallback_policy.decide(context)
            fallback_outcome = self.execute(
                fallback_decision,
                context=context,
                pool=pool,
                fallback_policy=None,
                remaining_steps=remaining_steps,
                feasible_candidate_count=feasible_candidate_count,
                best_candidate_gain=best_candidate_gain,
                recent_execution_failures=recent_execution_failures,
                budget_exhausted=budget_exhausted,
            )
            fallback_outcome.fallback_policy = getattr(fallback_policy, "name", "fallback")
            fallback_outcome.record["original_decision"] = decision.as_dict()
            # The fallback decision is what actually ran; the original decision is
            # kept inside ``original_decision`` rather than logged twice.
            return fallback_outcome

        if action is ScanAction.STOP_PROPOSED:
            return self._handle_stop(
                decision,
                context,
                pool=pool,
                remaining_steps=remaining_steps,
                feasible_candidate_count=feasible_candidate_count,
                best_candidate_gain=best_candidate_gain,
                recent_execution_failures=recent_execution_failures,
                budget_exhausted=budget_exhausted,
            )

        candidate, reason = self._resolve_candidate(decision, context, pool)
        if candidate is None and reason != "pose_only_decision":
            outcome = ExecutorOutcome(
                status=OUTCOME_REJECTED if decision.candidate_id else OUTCOME_NOT_EXECUTED,
                action=action.value,
                decision_step=step,
                candidate_id=decision.candidate_id,
                target_patch_ids=tuple(decision.target_patch_ids),
                rejection_reasons=(reason,),
            )
            self._finish(decision, context, outcome)
            return outcome

        pose = self._resolve_pose(decision, candidate)
        if pose is None:
            outcome = ExecutorOutcome(
                status=OUTCOME_REJECTED,
                action=action.value,
                decision_step=step,
                candidate_id=decision.candidate_id,
                target_patch_ids=tuple(decision.target_patch_ids),
                rejection_reasons=("no_camera_pose_resolved",),
            )
            self._finish(decision, context, outcome)
            return outcome

        if candidate is not None and getattr(candidate, "feasible", None) is False:
            outcome = ExecutorOutcome(
                status=OUTCOME_INFEASIBLE,
                action=action.value,
                decision_step=step,
                candidate_id=candidate.candidate_id,
                rejection_reasons=(f"candidate_infeasible: {getattr(candidate, 'feasibility_reason', '')}",),
            )
            self._finish(decision, context, outcome)
            return outcome

        goal = CameraPoseGoal(
            pose_world_optical=pose,
            target_patch_ids=tuple(decision.target_patch_ids)
            or tuple(getattr(candidate, "target_patch_ids", ())),
            candidate_id=None if candidate is None else candidate.candidate_id,
            quality_goal={},
            map_version=int(context.map_version),
            base_pose_world=None
            if candidate is None
            else getattr(candidate, "base_pose_world", None),
            standoff_m=None if candidate is None else getattr(candidate, "standoff_m", None),
            look_at_world=_look_at_point(candidate),
            metadata={
                "action": action.value,
                "executor_version": EXECUTOR_VERSION,
                "decision_step": int(context.decision_step),
                "agent_name": decision.agent_name,
            },
        )
        plan = self.backend.plan(goal)
        rejected_attempts: list[str] = []
        # A single infeasible plan must not stall the loop: the provider's
        # feasibility check and the backend's planner can disagree (they plan
        # from different base poses).  Try the next verified candidate before
        # reporting infeasibility, and keep every rejection in the record.
        if not plan.feasibility.feasible:
            rejected_attempts.append(
                f"plan_infeasible[{goal.candidate_id}]: {plan.feasibility.reason}"
            )
            for alternative in self._alternative_candidates(decision, pool, exclude_ids={goal.candidate_id}):
                alternative_candidate, _ = alternative
                alternative_pose = self._resolve_pose(decision, alternative_candidate)
                if alternative_pose is None:
                    continue
                alternative_goal = CameraPoseGoal(
                    pose_world_optical=alternative_pose,
                    target_patch_ids=tuple(getattr(alternative_candidate, "target_patch_ids", ())),
                    candidate_id=alternative_candidate.candidate_id,
                    quality_goal={},
                    map_version=int(context.map_version),
                    base_pose_world=getattr(alternative_candidate, "base_pose_world", None),
                    standoff_m=getattr(alternative_candidate, "standoff_m", None),
                    look_at_world=_look_at_point(alternative_candidate),
                    metadata=dict(goal.metadata, retry=True),
                )
                alternative_plan = self.backend.plan(alternative_goal)
                if not alternative_plan.feasibility.feasible:
                    rejected_attempts.append(
                        f"plan_infeasible[{alternative_goal.candidate_id}]: "
                        f"{alternative_plan.feasibility.reason}"
                    )
                    continue
                candidate = alternative_candidate
                pose = alternative_pose
                goal = alternative_goal
                plan = alternative_plan
                break
        if not plan.feasibility.feasible:
            outcome = ExecutorOutcome(
                status=OUTCOME_INFEASIBLE,
                action=action.value,
                decision_step=step,
                candidate_id=goal.candidate_id,
                target_patch_ids=tuple(goal.target_patch_ids),
                plan=plan,
                rejection_reasons=tuple(rejected_attempts)
                or (f"plan_infeasible: {plan.feasibility.reason}",),
            )
            self._finish(decision, context, outcome)
            return outcome

        window_context = getattr(self.backend, "set_window_context", None)
        if callable(window_context):
            try:
                window_context(
                    episode_id=getattr(context, "episode_id", None),
                    step_id=step,
                )
            except Exception:  # pragma: no cover - diagnostics only
                pass
        execution = self.backend.execute(plan)
        outcome = ExecutorOutcome(
            status=OUTCOME_EXECUTED_OK if execution.status == "ok" else OUTCOME_EXECUTION_FAILED,
            action=action.value,
            decision_step=step,
            candidate_id=goal.candidate_id,
            target_patch_ids=tuple(goal.target_patch_ids),
            moved=execution.status == "ok",
            plan=plan,
            execution=execution,
            rejection_reasons=tuple(rejected_attempts),
        )
        # The loop needs the simulator's own result object for ``update()``; it is
        # kept out of the JSON record on purpose.
        outcome.raw_result = getattr(self.backend, "last_result", None)
        self._finish(decision, context, outcome)
        return outcome

    # --------------------------------------------------------------- helpers
    def _handle_stop(
        self,
        decision: ScanDecision,
        context: ScanContext,
        *,
        pool: Any,
        remaining_steps: int,
        feasible_candidate_count: int | None,
        best_candidate_gain: float | None,
        recent_execution_failures: int,
        budget_exhausted: bool,
    ) -> ExecutorOutcome:
        if self.stop_guard is None:
            outcome = ExecutorOutcome(
                status=OUTCOME_NOT_EXECUTED,
                action=decision.action.value,
                decision_step=int(decision.based_on_map_version),
                rejection_reasons=("stop_proposed_without_stop_guard",),
            )
            self._finish(decision, context, outcome)
            return outcome
        if feasible_candidate_count is None:
            feasible_candidate_count = len(getattr(pool, "feasible", ()) or ())
        report = self.stop_guard.evaluate(
            context,
            remaining_steps=int(remaining_steps),
            feasible_candidate_count=int(feasible_candidate_count),
            best_candidate_gain=best_candidate_gain,
            recent_execution_failures=int(recent_execution_failures),
            budget_exhausted=budget_exhausted,
        )
        status_value = str(getattr(getattr(report, "status", None), "value", getattr(report, "status", "")))
        allowed = bool(getattr(report, "allowed", False))
        outcome = ExecutorOutcome(
            status=OUTCOME_STOP_APPROVED if allowed else OUTCOME_STOP_DENIED,
            action=decision.action.value,
            decision_step=int(decision.based_on_map_version),
            stop_report=report,
            rejection_reasons=() if allowed else ("stop_not_approved",),
            record={"stop_status": status_value},
        )
        if self.trace is not None:
            self.trace.append(
                TraceEvent(
                    event_id=self.trace.next_event_id(),
                    episode_id=context.episode_id,
                    decision_step=int(context.decision_step),
                    event_type=TraceEventType.STOP_DECIDED,
                    timestamp=_utc_now(),
                    map_version_before=int(context.map_version),
                    map_version_after=int(context.map_version),
                    detail={"stop_status": status_value, "allowed": allowed},
                )
            )
        self._finish(decision, context, outcome)
        return outcome

    def _resolve_candidate(
        self, decision: ScanDecision, context: ScanContext, pool: Any
    ) -> tuple[Any | None, str]:
        if pool is None:
            if decision.candidate_id is not None:
                return None, f"candidate {decision.candidate_id!r} has no pool to resolve against"
            return None, "no_candidate_pool"
        candidates: Sequence[Any] = getattr(pool, "candidates", tuple())
        if decision.candidate_id is not None:
            for candidate in candidates:
                if getattr(candidate, "candidate_id", None) == decision.candidate_id:
                    return candidate, "ok"
            return None, f"candidate {decision.candidate_id!r} not in pool"
        if decision.action is ScanAction.VERIFY_REGION:
            regions = set(decision.target_region_ids)
            if regions:
                region_matches = [
                    c
                    for c in candidates
                    if getattr(c, "feasible", None) is True
                    and regions.intersection(getattr(c, "target_region_ids", ()))
                ]
                if region_matches:
                    # The VLM chose the global region; the local NBV picks the
                    # concrete view by predicted surface gain inside it.
                    return max(
                        region_matches,
                        key=lambda c: (
                            float(getattr(c, "predicted_surface_gain", 0.0)),
                            str(getattr(c, "candidate_id", "")),
                        ),
                    ), "ok"
                if not decision.target_patch_ids:
                    return None, "no_feasible_candidate_for_target_regions"
            targets = set(decision.target_patch_ids)
            matches = [
                c
                for c in candidates
                if getattr(c, "feasible", None) is True
                and targets.intersection(getattr(c, "target_patch_ids", ()))
            ]
            if matches:
                return max(
                    matches,
                    key=lambda c: (
                        float(getattr(c, "predicted_total_gain", 0.0)),
                        str(getattr(c, "candidate_id", "")),
                    ),
                ), "ok"
            return None, "no_feasible_candidate_for_target_patches"
        if decision.action is ScanAction.SELECT_VIEW and decision.suggested_camera_pose_world_optical is not None:
            # Pose without a candidate id: the proxy candidate carries no
            # feasibility verdict, so the backend's plan() decides.
            return None, "pose_only_decision"
        return None, "no_candidate_selected"

    def _alternative_candidates(
        self, decision: ScanDecision, pool: Any, *, exclude_ids: set[str], limit: int = 2
    ) -> list[tuple[Any, str]]:
        """Verified alternatives used when the selected candidate cannot execute."""

        if pool is None:
            return []
        candidates = [
            candidate
            for candidate in getattr(pool, "candidates", tuple())
            if getattr(candidate, "feasible", None) is True
            and getattr(candidate, "candidate_id", None) not in exclude_ids
        ]
        if decision.action is ScanAction.VERIFY_REGION and (decision.target_region_ids or decision.target_patch_ids):
            regions = set(decision.target_region_ids)
            if regions:
                preferred = [
                    candidate
                    for candidate in candidates
                    if regions.intersection(getattr(candidate, "target_region_ids", ()))
                ]
                candidates = preferred or candidates
            else:
                targets = set(decision.target_patch_ids)
                preferred = [
                    candidate
                    for candidate in candidates
                    if targets.intersection(getattr(candidate, "target_patch_ids", ()))
                ]
                candidates = preferred or candidates
        candidates.sort(
            key=lambda candidate: (
                -float(getattr(candidate, "predicted_total_gain", 0.0)),
                str(getattr(candidate, "candidate_id", "")),
            )
        )
        return [(candidate, "alternative") for candidate in candidates[: max(0, int(limit))]]

    def _resolve_pose(self, decision: ScanDecision, candidate: Any) -> tuple[tuple[float, ...], ...] | None:
        if decision.suggested_camera_pose_world_optical is not None:
            return _pose_matrix(decision.suggested_camera_pose_world_optical)
        if candidate is None:
            return None
        pose = getattr(candidate, "camera_pose_world_optical", None)
        if pose is None:
            return None
        return _pose_matrix(pose)

    # --------------------------------------------------------------- logging
    def _finish(self, decision: ScanDecision, context: ScanContext, outcome: ExecutorOutcome) -> None:
        outcome.record.update(
            {
                "executor_version": EXECUTOR_VERSION,
                "episode_id": context.episode_id,
                "run_id": context.run_id,
                "context_map_version": int(context.map_version),
                "decision_step": int(context.decision_step),
                "decision": decision.as_dict(),
                "outcome": outcome.status,
                "moved": bool(outcome.moved),
            }
        )
        if self.trace is not None:
            event_type = TraceEventType.DECISION_MADE
            if outcome.status == OUTCOME_EXECUTED_OK:
                event_type = TraceEventType.ACTION_EXECUTED
            elif outcome.status in (OUTCOME_EXECUTION_FAILED, OUTCOME_INFEASIBLE, OUTCOME_REJECTED):
                event_type = TraceEventType.EXECUTION_FAILED
            detail = {
                "outcome": outcome.status,
                "action": outcome.action,
                "candidate_id": outcome.candidate_id,
                "action_id": None
                if outcome.execution is None
                else outcome.execution.detail.get("action_id"),
                "position_error_m": None if outcome.execution is None else outcome.execution.position_error_m,
                "reasons": list(outcome.rejection_reasons),
                "fallback_policy": outcome.fallback_policy,
            }
            self.trace.append(
                TraceEvent(
                    event_id=self.trace.next_event_id(),
                    episode_id=context.episode_id,
                    decision_step=int(context.decision_step),
                    event_type=event_type,
                    timestamp=_utc_now(),
                    map_version_before=int(context.map_version),
                    map_version_after=int(context.map_version),
                    detail=detail,
                )
            )
        self._write(int(context.decision_step), decision, context, outcome)

    def _write(
        self,
        step: int,
        decision: ScanDecision,
        context: ScanContext,
        outcome: ExecutorOutcome,
    ) -> None:
        if self.decision_log_dir is None:
            return
        self._log_counter += 1
        self.decision_log_dir.mkdir(parents=True, exist_ok=True)
        path = self.decision_log_dir / f"decision_{self._log_counter:04d}_step{int(step):03d}.json"
        payload = {
            "executor_version": EXECUTOR_VERSION,
            "episode_id": context.episode_id,
            "run_id": context.run_id,
            "context": {
                "decision_step": int(context.decision_step),
                "map_version": int(context.map_version),
                "observation_id": context.observation.observation_id,
                "candidate_count": len(context.candidate_proposals),
            },
            "decision": decision.as_dict(),
            "outcome": outcome.as_dict(),
        }
        path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = [
    "EXECUTOR_VERSION",
    "OUTCOME_EXECUTED_OK",
    "OUTCOME_EXECUTION_FAILED",
    "OUTCOME_INFEASIBLE",
    "OUTCOME_REJECTED",
    "OUTCOME_NOT_EXECUTED",
    "OUTCOME_STOP_APPROVED",
    "OUTCOME_STOP_DENIED",
    "ExecutorOutcome",
    "DecisionExecutor",
]
