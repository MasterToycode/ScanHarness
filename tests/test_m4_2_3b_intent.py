"""M4-2.3B: intent contract, compiler and policy parsing."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from types import SimpleNamespace

from agent_harness.decisions import DecisionAction, DecisionValidator
from agent_harness.global_planner.compiler import IntentCompileError, compile_intent
from agent_harness.global_planner.contracts import GlobalPlanningIntentV1, PROMPT_VERSION
from agent_harness.global_planner.policy import GlobalReconstructionPolicy
from agent_harness.vlm_live import RealVLMConfig

SNAP_ID = "snap_001_map0003"


def _snapshot() -> dict:
    return {
        "metadata": {
            "snapshot_id": SNAP_ID,
            "map_version": 3,
            "env_version": 1,
            "state_version": 2,
            "evidence_version": 3,
            "decision_step": 1,
            "snapshot_uid": "ep:" + SNAP_ID,
        },
        "task_state": {"remaining_budget": 9, "completed_steps": 1},
        "robot_state": {},
        "sensor_state": {},
        "target_map": {
            "surface_voxels": 100,
            "observed_regions": [{"region_id": "r1", "status": "UNKNOWN"}],
            "unknown_regions": [{"region_id": "r2", "status": "UNKNOWN"}],
            "patches": [{"patch_id": "p1", "completeness_score": 0.2}],
        },
        "environment_map": {"occupancy_summary": {}},
        "reconstruction_evidence": {
            "evidence_index": {
                "completeness.aggregate": {"available": True},
                "completeness.patch_p1.aggregate": {"available": True},
            },
            "patches": [{"patch_id": "p1"}],
        },
        "candidate_views": {
            "candidate_list": [
                {"candidate_id": "c_good", "feasible": True, "motion_cost": 1.2, "target_patch_ids": ["p1"]},
                {"candidate_id": "c_bad", "feasible": False, "motion_cost": 0.2},
            ]
        },
        "agent_history": {"recent_decisions": [], "failed_candidates": []},
        "attachments": [],
        "notes": [],
    }


def _intent(**overrides) -> dict:
    gap = {
        "gap_id": "g1",
        "kind": "UNDER_OBSERVED",
        "region_id": "r1",
        "patch_id": "p1",
        "evidence_refs": ["completeness.patch_p1.aggregate"],
        "severity": "HIGH",
        "note": "only one view",
    }
    payload = {
        "intent_id": "intent_x",
        "snapshot_id": SNAP_ID,
        "assessment": {
            "reconstruction_state": "INCOMPLETE",
            "structural_gaps": [gap],
            "uncertain_regions": [],
            "quality_conflicts": [],
            "evidence_refs": ["completeness.aggregate"],
            "summary": "one patch under observed",
        },
        "global_goal": {
            "objective": "observe r1 from a second side",
            "target_regions": ["r1"],
            "target_patches": ["p1"],
            "priority": "HIGH",
            "expected_evidence": ["completeness.patch_p1.aggregate"],
        },
        "planning": {
            "strategy": "REVISIT",
            "reasoning_summary": "r1 is under observed, re-observe p1",
            "information_needed": ["second viewpoint"],
            "next_action": "REVISIT_REGION",
            "candidate_id": None,
        },
        "completion_assessment": {
            "recommendation": "CONTINUE",
            "unresolved_requirements": ["r1 second view"],
            "confidence": None,
        },
    }
    payload.update(overrides)
    return payload


class IntentContractTests(unittest.TestCase):
    def test_roundtrip_and_helpers(self) -> None:
        intent = GlobalPlanningIntentV1.from_dict(_intent())
        again = GlobalPlanningIntentV1.from_dict(intent.as_dict())
        self.assertEqual(again.snapshot_id, SNAP_ID)
        self.assertEqual(intent.gap_kinds(), ("UNDER_OBSERVED",))
        self.assertEqual(intent.target_regions(), ("r1",))
        self.assertIn("completeness.patch_p1.aggregate", intent.evidence_refs())

    def test_gap_requires_evidence_refs(self) -> None:
        payload = _intent()
        payload["assessment"]["structural_gaps"][0]["evidence_refs"] = []
        with self.assertRaises(ValueError):
            GlobalPlanningIntentV1.from_dict(payload)

    def test_goal_requires_region(self) -> None:
        payload = _intent()
        payload["global_goal"]["target_regions"] = []
        payload["global_goal"]["target_patches"] = []
        with self.assertRaises(ValueError):
            GlobalPlanningIntentV1.from_dict(payload)

    def test_confidence_must_be_omitted(self) -> None:
        payload = _intent()
        payload["completion_assessment"]["confidence"] = 0.9
        with self.assertRaises(ValueError):
            GlobalPlanningIntentV1.from_dict(payload)

    def test_unknown_enum_rejected(self) -> None:
        payload = _intent()
        payload["planning"]["next_action"] = "MOVE_BASE"
        with self.assertRaises(ValueError):
            GlobalPlanningIntentV1.from_dict(payload)

    def test_control_fields_rejected(self) -> None:
        payload = _intent()
        payload["planning"]["reasoning_summary"] = "set wheel speed 0.4"
        with self.assertRaises(ValueError):
            GlobalPlanningIntentV1.from_dict(payload)


class CompilerTests(unittest.TestCase):
    def test_select_view_grounded(self) -> None:
        payload = _intent()
        payload["planning"].update({"next_action": "SELECT_VIEW", "candidate_id": "c_good", "strategy": "EXPLORE"})
        result = compile_intent(
            GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="dec_s001_a00"
        )
        decision = result.decision
        self.assertEqual(decision.action.kind, DecisionAction.SELECT_VIEW)
        self.assertEqual(decision.action.candidate_id, "c_good")
        self.assertEqual(decision.based_on.snapshot_id, SNAP_ID)
        self.assertEqual(decision.evidence_refs, ("completeness.aggregate", "completeness.patch_p1.aggregate"))
        self.assertEqual(result.report["gap_kinds"], ["UNDER_OBSERVED"])
        validation = DecisionValidator(_snapshot()).validate(decision)
        self.assertTrue(validation.ok, validation.issues)

    def test_unknown_candidate_rejected(self) -> None:
        payload = _intent()
        payload["planning"].update({"next_action": "SELECT_VIEW", "candidate_id": "c_missing"})
        with self.assertRaises(IntentCompileError):
            compile_intent(GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="d1")

    def test_infeasible_candidate_rejected(self) -> None:
        payload = _intent()
        payload["planning"].update({"next_action": "SELECT_VIEW", "candidate_id": "c_bad"})
        with self.assertRaises(IntentCompileError):
            compile_intent(GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="d1")

    def test_stale_snapshot_rejected(self) -> None:
        payload = _intent()
        payload["snapshot_id"] = "snap_999_map0009"
        with self.assertRaises(IntentCompileError):
            compile_intent(GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="d1")

    def test_revisit_region_grounded(self) -> None:
        result = compile_intent(GlobalPlanningIntentV1.from_dict(_intent()), _snapshot(), decision_id="d1")
        self.assertEqual(result.decision.action.kind, DecisionAction.REVISIT_REGION)
        self.assertEqual(result.decision.action.target_patch_ids, ("p1",))
        validation = DecisionValidator(_snapshot()).validate(result.decision)
        self.assertTrue(validation.ok, validation.issues)

    def _region_only_payload(self, region_id: str = "r2") -> dict:
        payload = _intent()
        gap = payload["assessment"]["structural_gaps"][0]
        gap["region_id"] = region_id
        gap["patch_id"] = None
        payload["global_goal"]["target_regions"] = [region_id]
        payload["global_goal"]["target_patches"] = []
        return payload

    def _region_snapshot(self) -> dict:
        snapshot = deepcopy(_snapshot())
        snapshot["metadata"]["region_index"] = [{"region_id": "r1"}, {"region_id": "r2"}]
        snapshot["candidate_views"]["candidate_list"].append(
            {
                "candidate_id": "c_region",
                "feasible": True,
                "motion_cost": 0.9,
                "target_patch_ids": [],
                "target_region_ids": ["r2"],
            }
        )
        return snapshot

    def test_revisit_region_only_compiles_and_validates(self) -> None:
        snapshot = self._region_snapshot()
        result = compile_intent(
            GlobalPlanningIntentV1.from_dict(self._region_only_payload()),
            snapshot,
            decision_id="d1",
        )
        decision = result.decision
        self.assertEqual(decision.action.kind, DecisionAction.REVISIT_REGION)
        self.assertEqual(decision.action.target_patch_ids, ())
        self.assertEqual(decision.action.target_region_ids, ("r2",))
        self.assertIsNone(decision.action.candidate_id)
        validation = DecisionValidator(snapshot).validate(decision)
        self.assertTrue(validation.ok, validation.issues)

    def test_revisit_region_only_invented_region_rejected(self) -> None:
        with self.assertRaises(IntentCompileError):
            compile_intent(
                GlobalPlanningIntentV1.from_dict(self._region_only_payload("r_invented")),
                self._region_snapshot(),
                decision_id="d1",
            )

    def test_stop_complete_needs_evidence(self) -> None:
        payload = _intent()
        payload["planning"].update({"next_action": "STOP_COMPLETE", "strategy": "STOP"})
        payload["assessment"]["structural_gaps"] = []
        payload["assessment"]["evidence_refs"] = []
        payload["completion_assessment"]["recommendation"] = "STOP_COMPLETE"
        payload["completion_assessment"]["unresolved_requirements"] = []
        with self.assertRaises(IntentCompileError):
            compile_intent(GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="d1")

    def test_stop_blocked_requires_reason(self) -> None:
        payload = _intent()
        payload["planning"].update(
            {"next_action": "STOP_BLOCKED", "strategy": "STOP", "reasoning_summary": ""}
        )
        payload["assessment"]["structural_gaps"] = []
        payload["completion_assessment"]["unresolved_requirements"] = []
        payload["global_goal"]["objective"] = ""
        payload["global_goal"]["target_regions"] = ["r1"]
        with self.assertRaises(ValueError):
            compile_intent(GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="d1")

    def test_assessment_mapping(self) -> None:
        result = compile_intent(GlobalPlanningIntentV1.from_dict(_intent()), _snapshot(), decision_id="d1")
        assessment = result.decision.reconstruction_assessment
        self.assertEqual(assessment.completeness, "insufficient")
        self.assertEqual(assessment.geometry_reliability, "partially_reliable")
        self.assertEqual(assessment.structural_understanding, "unknown")

    def test_expand_reason_compiled(self) -> None:
        payload = _intent()
        payload["planning"].update({"next_action": "EXPAND_CANDIDATES", "strategy": "EXPAND"})
        result = compile_intent(GlobalPlanningIntentV1.from_dict(payload), _snapshot(), decision_id="d1")
        self.assertEqual(result.decision.action.kind, DecisionAction.EXPAND_CANDIDATES)
        self.assertIn("observe r1", result.decision.action.expand_reason)


class _Response:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class PolicyParseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = _snapshot()
        self.world = SimpleNamespace(map_version=3, env_version=1, state_version=2, evidence_version=3)
        self.intent = _intent()
        self.intent["planning"].update({"next_action": "SELECT_VIEW", "candidate_id": "c_good"})
        self.bodies: list[dict] = []

        def urlopen(request, timeout=0):
            body = json.loads(request.data.decode("utf-8"))
            self.bodies.append(body)
            return _Response(
                {
                    "choices": [
                        {
                            "message": {"content": json.dumps(self.intent), "reasoning_content": ""},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
            )

        config = RealVLMConfig(
            enable_tools=False, enable_multimodal=False, output_dir=None, name="global_vlm_test"
        )
        self.policy = GlobalReconstructionPolicy(config, urlopen=urlopen)
        self.policy.bind_live_context(
            {
                "world": self.world,
                "snapshot": self.snapshot,
                "step": 1,
                "remaining": 9,
                "evidence": None,
                "pool": None,
                "target_map": None,
                "failed_candidates": (),
                "decision_history": (),
            }
        )

    def test_parse_compiles_intent(self) -> None:
        decision = self.policy.decide(self.snapshot)
        self.assertEqual(decision.action.kind, DecisionAction.SELECT_VIEW)
        self.assertEqual(decision.action.candidate_id, "c_good")
        self.assertIsNotNone(self.policy.last_intent)
        self.assertIsNotNone(self.policy.last_compile)
        self.assertEqual(self.policy.last_audit["prompt_version"], PROMPT_VERSION)
        self.assertIn("tool_usage", self.policy.last_audit)
        body = self.bodies[0]
        self.assertIn("GlobalPlanningIntentV1", json.dumps(body["messages"][1]))

    def test_control_fields_rejected_before_compile(self) -> None:
        self.intent["planning"]["reasoning_summary"] = "wheel speed 0.5"
        with self.assertRaises(ValueError):
            self.policy.decide(self.snapshot)


if __name__ == "__main__":
    unittest.main()
