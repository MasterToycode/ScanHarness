"""M4-2.3 Experiment D: decision validation under hostile inputs."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from agent_harness.decisions import (
    DecisionAction,
    DecisionActionSpec,
    DecisionValidator,
    ReconstructionAssessment,
    make_decision,
)
from agent_harness.global_planner.compiler import IntentCompileError, compile_intent
from agent_harness.global_planner.contracts import GlobalPlanningIntentV1

SNAP_ID = "snap_002_map0004"


def _snapshot(*, failed=(), candidate_feasible=True) -> dict:
    candidate = {
        "candidate_id": "c1",
        "feasible": candidate_feasible,
        "predicted_surface_gain": 100,
        "motion_cost": 1.0,
    }
    return {
        "metadata": {
            "snapshot_id": SNAP_ID,
            "map_version": 4,
            "env_version": 2,
            "state_version": 2,
            "evidence_version": 4,
            "decision_step": 2,
        },
        "task_state": {"remaining_budget": 8},
        "robot_state": {},
        "sensor_state": {},
        "target_map": {
            "surface_voxels": 10,
            "observed_regions": [{"region_id": "r1"}],
            "patches": [{"patch_id": "p1"}],
        },
        "environment_map": {},
        "reconstruction_evidence": {
            "evidence_index": {"completeness.aggregate": {}, "completeness.patch_p1.aggregate": {}},
            "patches": [{"patch_id": "p1"}],
        },
        "candidate_views": {"candidate_list": [candidate]},
        "agent_history": {
            "recent_decisions": [],
            "failed_candidates": list(failed),
        },
    }


def _intent(**overrides) -> dict:
    payload = {
        "intent_id": "i1",
        "snapshot_id": SNAP_ID,
        "assessment": {
            "reconstruction_state": "INCOMPLETE",
            "structural_gaps": [
                {
                    "gap_id": "g1",
                    "kind": "UNDER_OBSERVED",
                    "region_id": "r1",
                    "patch_id": "p1",
                    "evidence_refs": ["completeness.patch_p1.aggregate"],
                }
            ],
            "quality_conflicts": [],
            "uncertain_regions": [],
            "evidence_refs": [],
        },
        "global_goal": {"objective": "cover r1", "target_regions": ["r1"], "priority": "HIGH"},
        "planning": {
            "strategy": "EXPLORE",
            "reasoning_summary": "need another view of r1",
            "next_action": "SELECT_VIEW",
            "candidate_id": "c1",
        },
        "completion_assessment": {"recommendation": "CONTINUE", "confidence": None},
    }
    payload.update(overrides)
    return payload


class ValidatorInterceptionTests(unittest.TestCase):
    def test_missing_candidate_compiler_rejects(self) -> None:
        payload = _intent()
        payload["planning"]["candidate_id"] = "ghost"
        with self.assertRaises(IntentCompileError):
            compile_intent(GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="d1")

    def test_known_failed_candidate_rejected_by_validator(self) -> None:
        snapshot = _snapshot(failed=[{"candidate_id": "c1", "reason": "execution_failed"}])
        payload = _intent()
        result = compile_intent(
            GlobalPlanningIntentV1.from_dict(payload), snapshot, decision_id="d1"
        )
        validation = DecisionValidator(snapshot).validate(result.decision)
        self.assertFalse(validation.ok)
        self.assertIn("candidate_known_failed", {issue.code for issue in validation.issues})

    def test_infeasible_candidate_rejected_by_compiler(self) -> None:
        payload = _intent()
        with self.assertRaises(IntentCompileError):
            compile_intent(
                GlobalPlanningIntentV1.from_dict(payload),
                _snapshot(candidate_feasible=False),
                decision_id="d1",
            )

    def test_stale_snapshot_rejected_by_validator(self) -> None:
        snapshot = _snapshot()
        decision = make_decision(
            decision_id="d1",
            snapshot=snapshot,
            action=DecisionActionSpec(kind=DecisionAction.SELECT_VIEW, candidate_id="c1"),
        )
        newer = dict(snapshot)
        newer["metadata"] = dict(snapshot["metadata"], map_version=99)
        validation = DecisionValidator(newer).validate(decision)
        self.assertFalse(validation.ok)
        self.assertIn("stale_decision", {i.code for i in validation.issues})

    def test_stop_complete_without_evidence_rejected(self) -> None:
        snapshot = _snapshot()
        decision = make_decision(
            decision_id="d1",
            snapshot=snapshot,
            action=DecisionActionSpec(kind=DecisionAction.STOP_COMPLETE),
            assessment=ReconstructionAssessment(completeness="sufficient"),
            stop_recommendation=True,
        )
        validation = DecisionValidator(snapshot).validate(decision)
        self.assertFalse(validation.ok)
        self.assertIn("stop_without_evidence", {i.code for i in validation.issues})

    def test_control_field_rejected_before_parse(self) -> None:
        from agent_harness.decisions import ScanDecisionV2

        payload = _snapshot()
        raw = {
            "schema_version": "m3-2.2.decision.1",
            "decision_id": "d1",
            "based_on": {"snapshot_id": SNAP_ID, "map_version": 4, "evidence_version": 4},
            "reconstruction_assessment": {},
            "action": {"type": "SELECT_VIEW", "candidate_id": "c1", "joint_angles": [0.1] * 6},
            "evidence_refs": [],
        }
        validation = DecisionValidator(payload).validate(raw)
        self.assertFalse(validation.ok)
        self.assertIn("control_field", {i.code for i in validation.issues})


if __name__ == "__main__":
    unittest.main()
