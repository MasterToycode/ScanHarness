"""Unit tests for the A0 live baseline (M2-B4 local greedy inside the V2 loop).

The planner is the frozen M2-B4 policy; these tests only pin the adapter rules:
match the planner pose to a snapshot-visible candidate, never reuse a view, and
fall back to the best unused feasible candidate by the planner's own gain/motion
ratio.  No Isaac, no API.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.candidates import GeneratedCandidate  # noqa: E402
from agent_harness.decisions import DecisionAction  # noqa: E402
from agent_harness.world.snapshot import ScanStateSnapshot  # noqa: E402


def _load_runner_module():
    path = PROJECT_ROOT / "scripts" / "run_m4_2_live_scan.py"
    spec = importlib.util.spec_from_file_location("m4_2_runner_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _pose(x: float, y: float, z: float) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = (x, y, z)
    return matrix


def _candidate(
    candidate_id: str, x: float, y: float, z: float, gain: float, cost: float
) -> GeneratedCandidate:
    return GeneratedCandidate(
        candidate_id=candidate_id,
        source="frontier_expand",
        target_patch_ids=(),
        target_frontier_ids=(),
        target_point_world=(x, y, z),
        camera_pose_world_optical=tuple(tuple(row) for row in _pose(x, y, z)),
        base_pose_world=tuple(tuple(row) for row in _pose(x, y - 0.5, 0.3)),
        predicted_surface_gain=int(gain),
        predicted_free_unknown_gain=0,
        predicted_total_gain=float(gain),
        feasible=True,
        feasibility_reason="ok",
        motion_cost=float(cost),
        path_length_m=float(cost),
        arm_cost_rad=0.0,
        clearance_m=0.2,
        standoff_m=0.6,
        quality_priority=1.0,
    )


def _snapshot(candidate_ids: list[str]) -> ScanStateSnapshot:
    views = {
        "available": True,
        "candidate_count": len(candidate_ids),
        "candidate_list": [
            {"candidate_id": candidate_id, "feasible": True} for candidate_id in candidate_ids
        ],
        "reason": None,
        "total_candidates": len(candidate_ids),
        "truncated": False,
    }
    return ScanStateSnapshot(
        metadata={"snapshot_id": "snap_001_map0002", "map_version": 2, "evidence_version": 2},
        task_state={},
        robot_state={},
        sensor_state={},
        target_map={},
        environment_map={},
        reconstruction_evidence={},
        candidate_views=views,
        agent_history={},
        attachments=(),
        notes=(),
    )


class LegacyLivePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy_class = _load_runner_module()._LegacyLivePolicy

    def _bind(self, policy, candidates) -> None:
        policy.bind_live_context(
            {"observation": SimpleNamespace(), "pool": SimpleNamespace(candidates=tuple(candidates))}
        )

    def test_planner_pose_matches_visible_candidate(self) -> None:
        candidate = _candidate("c_near", 0.2, 0.0, 0.55, 100.0, 1.0)
        policy = self.policy_class(lambda observation: (np.eye(4), {}))
        self._bind(policy, [candidate])
        decision = policy.decide(_snapshot(["c_near"]))
        self.assertEqual(decision.action.kind, DecisionAction.SELECT_VIEW)
        self.assertEqual(decision.action.candidate_id, "c_near")

    def test_used_view_is_not_repeated(self) -> None:
        first = _candidate("c_first", 0.2, 0.0, 0.55, 100.0, 1.0)
        second = _candidate("c_second", 0.9, 0.4, 0.60, 40.0, 0.5)
        policy = self.policy_class(lambda observation: (np.eye(4), {}))
        self._bind(policy, [first, second])
        snapshot = _snapshot(["c_first", "c_second"])
        one = policy.decide(snapshot)
        two = policy.decide(snapshot)
        self.assertEqual(one.action.candidate_id, "c_first")
        self.assertEqual(two.action.candidate_id, "c_second")

    def test_unmatched_pose_uses_greedy_replacement(self) -> None:
        candidate = _candidate("c_far", 0.5, 0.5, 0.6, 20.0, 2.0)
        policy = self.policy_class(lambda observation: (_pose(5.0, 5.0, 5.0), {}))
        self._bind(policy, [candidate])
        decision = policy.decide(_snapshot(["c_far"]))
        self.assertEqual(decision.action.kind, DecisionAction.SELECT_VIEW)
        self.assertEqual(decision.action.candidate_id, "c_far")

    def test_candidate_hidden_from_snapshot_is_not_selected(self) -> None:
        visible = _candidate("c_visible", 0.4, 0.0, 0.6, 10.0, 1.0)
        hidden = _candidate("c_hidden", 0.2, 0.0, 0.55, 99.0, 0.1)
        policy = self.policy_class(lambda observation: (np.eye(4), {}))
        self._bind(policy, [visible, hidden])
        decision = policy.decide(_snapshot(["c_visible"]))
        self.assertEqual(decision.action.candidate_id, "c_visible")

    def test_no_view_returns_blocked_not_crash(self) -> None:
        policy = self.policy_class(lambda observation: (None, {}))
        self._bind(policy, [])
        decision = policy.decide(_snapshot([]))
        self.assertEqual(decision.action.kind, DecisionAction.STOP_BLOCKED)
        self.assertTrue(decision.reason)


if __name__ == "__main__":
    unittest.main()
