"""Batch-2 decision executor: contract, versioning, retry and stop gating."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent_harness.executor import (
    OUTCOME_EXECUTED_OK,
    OUTCOME_EXECUTION_FAILED,
    OUTCOME_INFEASIBLE,
    OUTCOME_NOT_EXECUTED,
    OUTCOME_REJECTED,
    OUTCOME_STOP_APPROVED,
    OUTCOME_STOP_DENIED,
    DecisionExecutor,
)
from agent_harness.motion_backend import (
    CameraPoseGoal,
    ExecutionResult,
    MotionPlan,
    PoseFeasibility,
)
from agent_harness.vlm_contracts import (
    VLM_CONTRACT_VERSION,
    CandidateProposal,
    EvidenceSummary,
    ObservationRef,
    ScanAction,
    ScanContext,
    ScanDecision,
    StopEvidence,
)

IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def _candidate(candidate_id: str, gain: float = 10.0) -> SimpleNamespace:
    return SimpleNamespace(
        candidate_id=candidate_id,
        target_patch_ids=("p_0_0_0",),
        target_frontier_ids=(),
        camera_pose_world_optical=IDENTITY,
        base_pose_world=None,
        standoff_m=0.55,
        predicted_total_gain=gain,
        feasible=True,
        feasibility_reason="ok",
        source="under_sampled_fill",
    )


def _region_candidate(
    candidate_id: str,
    *,
    region_ids=("r1",),
    surface_gain: float = 10.0,
    total_gain: float | None = None,
) -> SimpleNamespace:
    candidate = _candidate(candidate_id, gain=surface_gain if total_gain is None else total_gain)
    candidate.target_region_ids = tuple(region_ids)
    candidate.predicted_surface_gain = float(surface_gain)
    return candidate


def _context(map_version: int, candidates: list[SimpleNamespace]) -> ScanContext:
    summary = EvidenceSummary(
        family="completeness",
        aggregates={"completeness_score": 0.4},
        worst_patches=(),
        unavailable_metrics=(),
    )
    return ScanContext(
        contract_version=VLM_CONTRACT_VERSION,
        episode_id="ep",
        run_id="run",
        decision_step=1,
        map_version=map_version,
        observation=ObservationRef(
            observation_id="obs_000001",
            simulation_frame_id=1,
            depth_artifact="depth.npz",
            rgb_artifact="rgb.npz",
            target_mask_artifact="mask.npz",
            intrinsics={"fx": 213.0, "fy": 213.0, "cx": 159.5, "cy": 119.5},
            valid_depth_ratio=0.7,
            valid_target_pixels=1000,
            observation_valid=True,
            invalid_reason=None,
            pose_source="sim_actual_fk",
        ),
        camera_pose_world_optical=IDENTITY,
        robot_state={"joint_positions_rad": [0.0] * 6},
        accumulated_cloud_ref=None,
        accumulated_point_count=0,
        render_refs=(),
        evidence={
            "completeness": summary,
            "reliability": EvidenceSummary("reliability", {}, (), ()),
            "exploration": EvidenceSummary("exploration", {}, (), ()),
        },
        candidate_proposals=tuple(
            CandidateProposal(
                candidate_id=candidate.candidate_id,
                camera_pose_world_optical=candidate.camera_pose_world_optical,
                predicted_surface_gain=float(candidate.predicted_total_gain),
                predicted_free_unknown_gain=0.0,
                predicted_total_gain=float(candidate.predicted_total_gain),
                target_patch_ids=tuple(candidate.target_patch_ids),
                frontier_ids=(),
                feasible=bool(candidate.feasible),
                feasibility_reason=str(candidate.feasibility_reason),
            )
            for candidate in candidates
        ),
        observation_history=(),
        region_hint={"patch_ids": ["p_0_0_0"], "frontier_ids": []},
        gt_present=False,
        notes=(),
    )


def _decision(action: ScanAction, map_version: int, **kwargs) -> ScanDecision:
    return ScanDecision(
        contract_version=VLM_CONTRACT_VERSION,
        action=action,
        based_on_map_version=map_version,
        rationale="test decision",
        agent_name="unit-test",
        **kwargs,
    )


class FakeBackend:
    def __init__(self, outcomes: dict[str, bool] | None = None, status: str = "ok") -> None:
        self.outcomes = outcomes or {}
        self.status = status
        self.planned: list[str] = []
        self.executed: list[str] = []
        self.last_result = SimpleNamespace(action_id="fake")

    def plan(self, goal: CameraPoseGoal) -> MotionPlan:
        candidate_id = str(goal.candidate_id)
        self.planned.append(candidate_id)
        feasible = self.outcomes.get(candidate_id, True)
        return MotionPlan(
            plan_id=f"plan_{len(self.planned):04d}",
            goal=goal,
            feasibility=PoseFeasibility(
                feasible=feasible,
                reason="ok" if feasible else "arm_motion_too_large",
                ik_ok=feasible,
            ),
        )

    def execute(self, plan: MotionPlan) -> ExecutionResult:
        self.executed.append(plan.plan_id)
        return ExecutionResult(
            plan_id=plan.plan_id,
            status=self.status,
            position_error_m=0.01 if self.status == "ok" else 0.30,
        )


class TestDecisionExecutor(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tmp.name) / "decisions"
        self.candidates = [_candidate("cand_a", 10.0), _candidate("cand_b", 8.0)]
        self.pool = SimpleNamespace(candidates=self.candidates, feasible=self.candidates)
        self.context = _context(5, self.candidates)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _executor(self, backend: FakeBackend, guard=None) -> DecisionExecutor:
        return DecisionExecutor(backend, decision_log_dir=self.log_dir, stop_guard=guard)

    def test_select_view_executes_when_plan_feasible(self) -> None:
        backend = FakeBackend()
        decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
        outcome = self._executor(backend).execute(
            decision, context=self.context, pool=self.pool, remaining_steps=5
        )
        self.assertEqual(outcome.status, OUTCOME_EXECUTED_OK)
        self.assertTrue(outcome.moved)
        self.assertEqual(backend.executed, ["plan_0001"])

    def test_stale_decision_is_rejected(self) -> None:
        backend = FakeBackend()
        context = _context(6, self.candidates)
        decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
        outcome = self._executor(backend).execute(
            decision, context=context, pool=self.pool, remaining_steps=5
        )
        self.assertEqual(outcome.status, OUTCOME_REJECTED)
        self.assertTrue(any("stale" in reason for reason in outcome.rejection_reasons))
        self.assertEqual(backend.executed, [])

    def test_infeasible_plan_is_not_executed(self) -> None:
        backend = FakeBackend({"cand_a": False})
        pool = SimpleNamespace(candidates=[self.candidates[0]], feasible=[self.candidates[0]])
        decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
        outcome = self._executor(backend).execute(
            decision, context=self.context, pool=pool, remaining_steps=5
        )
        self.assertEqual(outcome.status, OUTCOME_INFEASIBLE)
        self.assertEqual(backend.executed, [])

    def test_alternative_candidate_is_tried_before_giving_up(self) -> None:
        backend = FakeBackend({"cand_a": False})
        decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
        outcome = self._executor(backend).execute(
            decision, context=self.context, pool=self.pool, remaining_steps=5
        )
        self.assertEqual(outcome.status, OUTCOME_EXECUTED_OK)
        self.assertEqual(outcome.candidate_id, "cand_b")
        self.assertTrue(any("cand_a" in reason for reason in outcome.rejection_reasons))
        self.assertEqual(len(backend.executed), 1)

    def test_execution_failure_is_reported_honestly(self) -> None:
        backend = FakeBackend(status="failed")
        decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
        outcome = self._executor(backend).execute(
            decision, context=self.context, pool=self.pool, remaining_steps=5
        )
        self.assertEqual(outcome.status, OUTCOME_EXECUTION_FAILED)
        self.assertFalse(outcome.moved)

    def test_decision_log_is_written(self) -> None:
        backend = FakeBackend()
        decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
        self._executor(backend).execute(
            decision, context=self.context, pool=self.pool, remaining_steps=5
        )
        files = sorted(self.log_dir.glob("*.json"))
        self.assertEqual(len(files), 1)
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["decision"]["action"], "SELECT_VIEW")
        self.assertNotIn("raw_result", json.dumps(payload))

    def test_stop_proposed_requires_stop_guard_approval(self) -> None:
        backend = FakeBackend()

        class DenyGuard:
            def evaluate(self, context, **kwargs):
                return SimpleNamespace(status="STOP_UNCERTAIN", allowed=False, reasons=("insufficient",))

        class AllowGuard:
            def evaluate(self, context, **kwargs):
                return SimpleNamespace(status="OPERATIONALLY_COMPLETE", allowed=True, reasons=())

        decision = _decision(
            ScanAction.STOP_PROPOSED,
            5,
            stop_evidence=StopEvidence(
                summary="enough",
                verified=("completeness_score >= 0.75",),
                unverified=(),
                blocking_conditions=(),
                remaining_unknown_frontier_count=0,
                remaining_undone_fraction=0.0,
            ),
        )
        denied = self._executor(backend, DenyGuard()).execute(
            decision, context=self.context, pool=self.pool, remaining_steps=0
        )
        self.assertEqual(denied.status, OUTCOME_STOP_DENIED)
        approved = self._executor(backend, AllowGuard()).execute(
            decision, context=self.context, pool=self.pool, remaining_steps=0
        )
        self.assertEqual(approved.status, OUTCOME_STOP_APPROVED)
        self.assertEqual(backend.executed, [])

    def test_no_pool_marks_decision_not_executed(self) -> None:
        backend = FakeBackend()
        decision = _decision(ScanAction.VERIFY_REGION, 5, target_patch_ids=("p_0_0_0",))
        outcome = self._executor(backend).execute(
            decision, context=self.context, pool=None, remaining_steps=5
        )
        self.assertEqual(outcome.status, "not_executed")

    def test_region_revisit_lets_local_nbv_pick_inside_region(self) -> None:
        inside = _region_candidate(
            "cand_inside", region_ids=("r1",), surface_gain=12.0, total_gain=12.0
        )
        outside = _region_candidate(
            "cand_outside", region_ids=("r2",), surface_gain=50.0, total_gain=50.0
        )
        pool = SimpleNamespace(candidates=[outside, inside], feasible=[outside, inside])
        decision = _decision(ScanAction.VERIFY_REGION, 5, target_region_ids=("r1",))
        outcome = self._executor(FakeBackend()).execute(
            decision, context=self.context, pool=pool, remaining_steps=5
        )
        self.assertEqual(outcome.status, OUTCOME_EXECUTED_OK)
        self.assertEqual(outcome.candidate_id, "cand_inside")

    def test_region_revisit_without_candidate_in_region_is_not_executed(self) -> None:
        outside = _region_candidate("cand_outside", region_ids=("r2",))
        pool = SimpleNamespace(candidates=[outside], feasible=[outside])
        decision = _decision(ScanAction.VERIFY_REGION, 5, target_region_ids=("r1",))
        outcome = self._executor(FakeBackend()).execute(
            decision, context=self.context, pool=pool, remaining_steps=5
        )
        self.assertEqual(outcome.status, OUTCOME_NOT_EXECUTED)
        self.assertTrue(
            any("target_regions" in reason for reason in outcome.rejection_reasons),
            outcome.rejection_reasons,
        )


if __name__ == "__main__":
    unittest.main()
