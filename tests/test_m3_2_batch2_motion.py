"""Batch-2 motion wiring: planner honesty and execution verification."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from agent_harness.motion_backend import CameraPoseGoal, LegacyMotionBackend, PoseFeasibility
from agent_harness.motion_wiring import HonestExecutionConfig, IsaacMotionBackend, IsaacPosePlanner
from rgbd_recon.transforms import Transform

IDENTITY = np.eye(4, dtype=np.float64)


def _goal(pose: np.ndarray | None = None) -> CameraPoseGoal:
    return CameraPoseGoal(
        pose_world_optical=tuple(tuple(float(v) for v in row) for row in (IDENTITY if pose is None else pose)),
        target_patch_ids=("p_0_0_0",),
        candidate_id="cand_a",
        map_version=3,
        standoff_m=0.55,
    )


def _pose_at(dx: float) -> Transform:
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 3] = float(dx)
    return Transform.from_matrix(matrix, from_frame="camera_optical", to_frame="world")


class FakeSimulator:
    def __init__(self, *, offset: float = 0.01, status: str = "OK", arm_reached=True, obs_valid=True, raise_exc=None) -> None:
        self.offset = offset
        self.status = status
        self.arm_reached = arm_reached
        self.obs_valid = obs_valid
        self.raise_exc = raise_exc
        self.actions = []

    def execute(self, action):
        self.actions.append(action)
        if self.raise_exc is not None:
            raise self.raise_exc
        return SimpleNamespace(
            execution_status=self.status,
            detail={"arm_reached": self.arm_reached},
            observation_valid=self.obs_valid,
            actual_camera_pose=_pose_at(self.offset),
        )


class TestIsaacPosePlanner(unittest.TestCase):
    def test_missing_robot_handle_is_reported(self) -> None:
        planner = IsaacPosePlanner(SimpleNamespace())
        feasibility = planner(_goal())
        self.assertFalse(feasibility.feasible)
        self.assertEqual(feasibility.reason, "no_robot_handle")

    def test_missing_map_is_reported(self) -> None:
        simulator = SimpleNamespace(
            robot=SimpleNamespace(
                chain=object(),
                read_joint_positions=lambda: np.zeros(6),
                world_from_base=lambda: Transform.from_matrix(IDENTITY, from_frame="mobile_base", to_frame="world"),
                base_from_arm=lambda: Transform.from_matrix(IDENTITY, from_frame="mobile_base", to_frame="arm_base"),
            )
        )
        planner = IsaacPosePlanner(simulator)
        feasibility = planner(_goal())
        self.assertFalse(feasibility.feasible)
        self.assertEqual(feasibility.reason, "no_map")


class TestIsaacMotionBackend(unittest.TestCase):
    def _backend(self, simulator: FakeSimulator, feasible: bool = True) -> IsaacMotionBackend:
        class Planner:
            def __call__(self, goal):
                return PoseFeasibility(
                    feasible=feasible,
                    reason="ok" if feasible else "arm_motion_too_large",
                    ik_ok=feasible,
                )

        return IsaacMotionBackend(
            simulator,
            planner=Planner(),
            execution_config=HonestExecutionConfig(),
        )

    def test_execution_ok_when_pose_matches(self) -> None:
        backend = self._backend(FakeSimulator(offset=0.01))
        plan = backend.plan(_goal())
        result = backend.execute(plan)
        self.assertEqual(result.status, "ok")
        self.assertFalse(result.detail.get("pose_accuracy_degraded", False))
        self.assertAlmostEqual(result.position_error_m, 0.01, places=6)

    def test_degraded_pose_is_ok_but_flagged(self) -> None:
        backend = self._backend(FakeSimulator(offset=0.15))
        plan = backend.plan(_goal())
        result = backend.execute(plan)
        self.assertEqual(result.status, "ok")
        self.assertTrue(result.detail.get("pose_accuracy_degraded"))
        self.assertIn("pose_error_beyond_strict_tolerance", result.detail["degraded_reasons"])

    def test_pose_error_beyond_hard_gate_fails(self) -> None:
        backend = self._backend(FakeSimulator(offset=0.30))
        plan = backend.plan(_goal())
        result = backend.execute(plan)
        self.assertEqual(result.status, "failed")
        self.assertIn("pose_error_exceeded", result.detail["honest_failures"])

    def test_arm_not_reached_fails(self) -> None:
        backend = self._backend(FakeSimulator(arm_reached=False))
        plan = backend.plan(_goal())
        result = backend.execute(plan)
        self.assertEqual(result.status, "failed")
        self.assertIn("arm_not_reached", result.detail["honest_failures"])

    def test_invalid_observation_fails(self) -> None:
        backend = self._backend(FakeSimulator(obs_valid=False))
        plan = backend.plan(_goal())
        result = backend.execute(plan)
        self.assertEqual(result.status, "failed")
        self.assertIn("observation_invalid", result.detail["honest_failures"])

    def test_simulator_exception_is_recorded_not_raised(self) -> None:
        backend = self._backend(FakeSimulator(raise_exc=ValueError("bad base pose")))
        plan = backend.plan(_goal())
        result = backend.execute(plan)
        self.assertEqual(result.status, "failed")
        self.assertIn("ValueError", result.detail["exception"])

    def test_infeasible_plan_is_aborted_without_execution(self) -> None:
        simulator = FakeSimulator()
        backend = self._backend(simulator, feasible=False)
        plan = backend.plan(_goal())
        self.assertFalse(plan.feasibility.feasible)
        result = backend.execute(plan)
        self.assertEqual(result.status, "aborted")
        self.assertEqual(simulator.actions, [])

    def test_legacy_backend_reports_missing_planner(self) -> None:
        backend = LegacyMotionBackend(simulator=None, planner=None)
        plan = backend.plan(_goal())
        self.assertFalse(plan.feasibility.feasible)
        self.assertEqual(plan.feasibility.reason, "legacy_planner_not_wired")
        result = backend.execute(plan)
        self.assertEqual(result.status, "not_executed")


if __name__ == "__main__":
    unittest.main()
