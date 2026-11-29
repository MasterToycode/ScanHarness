"""R2-R4: attitude drift detection, pre-execution safety gate, pool filter."""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.motion_safety import (
    base_attitude_drift,
    base_tilt_deg,
    filter_pool_for_base_attitude,
    pre_execution_safety,
)
from agent_harness.viewpoint_manager import ViewCandidate, ViewCandidateSet
from rgbd_recon.transforms import Transform


def _rot(tilt_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    tilt = np.radians(tilt_deg)
    rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(tilt), -np.sin(tilt)],
            [0.0, np.sin(tilt), np.cos(tilt)],
        ]
    )
    return rz @ rx


def _pose(tilt_deg: float = 0.0, yaw_deg: float = 0.0) -> Transform:
    return Transform(
        rotation=_rot(tilt_deg, yaw_deg),
        translation=np.array([1.0, 2.0, 0.3], dtype=np.float64),
        from_frame="mobile_base",
        to_frame="world",
    )


def _matrix(tilt_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = _rot(tilt_deg, yaw_deg)
    matrix[:3, 3] = np.array([1.0, 2.0, 0.3])
    return matrix


def _snapshot(tilt_deg: float, *, status: str = "available", include_robot: bool = True) -> dict:
    robot = {
        "meta": {"layer": "robot", "status": status, "version": 3, "unavailable": []},
        "transforms": {"world_from_base": tuple(tuple(float(v) for v in row) for row in _matrix(tilt_deg))},
        "base_pose_world": tuple(tuple(float(v) for v in row) for row in _matrix(tilt_deg)),
        "unavailable": [],
    }
    payload = {"metadata": {"snapshot_id": "snap_test"}}
    if include_robot:
        payload["robot_state"] = robot
    return payload


def _candidate(index: int, *, feasible: bool | None = True) -> ViewCandidate:
    pose = np.eye(4)
    pose[0, 3] = 0.1 * index
    pose[2, 3] = 0.6
    return ViewCandidate(
        candidate_id=f"c_{index:03d}",
        map_version=3,
        source="under_sampled_fill",
        target_patch_ids=(f"p_{index}",),
        target_frontier_ids=(),
        target_region_ids=(),
        camera_pose_world_optical=tuple(tuple(float(v) for v in row) for row in pose),
        base_pose_world=None,
        predicted_surface_gain=10.0,
        predicted_free_unknown_gain=5.0,
        predicted_total_gain=15.0,
        motion_cost=1.0,
        feasible=feasible,
        feasibility_reason=None if feasible else "not_checked_budget",
        collision_status="clear",
    )


class TestBaseAttitudeDrift(unittest.TestCase):
    def test_arm_window_drift_is_flagged(self) -> None:
        detail = {
            "base_plan": {"matrix_to_from": _matrix(0.0, 180.0).tolist()},
            "base_recovery_runs": [{"base_tilt_deg": 0.2852}],
            "base_yaw_error_deg": 1.9936,
        }
        drift = base_attitude_drift(detail, _pose(25.016, 188.16))
        self.assertTrue(drift["available"])
        self.assertTrue(drift["unsafe"])
        self.assertAlmostEqual(drift["tilt_before_deg"], 0.2852, places=6)
        self.assertAlmostEqual(drift["tilt_after_deg"], 25.016, places=3)
        self.assertGreater(drift["tilt_delta_deg"], 24.0)
        self.assertGreater(drift["yaw_error_growth_deg"], 5.0)

    def test_level_pose_is_safe(self) -> None:
        detail = {
            "base_plan": {"matrix_to_from": _matrix(0.0, 180.0).tolist()},
            "base_recovery_runs": [{"base_tilt_deg": 0.30}],
            "base_yaw_error_deg": 1.5,
        }
        drift = base_attitude_drift(detail, _pose(0.35, 181.2))
        self.assertTrue(drift["available"])
        self.assertFalse(drift["unsafe"])
        self.assertLess(drift["tilt_delta_deg"], 3.0)

    def test_missing_attitude_is_unavailable_and_unsafe(self) -> None:
        drift = base_attitude_drift({"base_recovery_runs": []}, None)
        self.assertFalse(drift["available"])
        self.assertTrue(drift["unsafe"])
        self.assertEqual(drift["reason"], "attitude_unavailable")


class TestPreExecutionSafety(unittest.TestCase):
    def test_level_available_robot_is_allowed(self) -> None:
        gate = pre_execution_safety(_snapshot(1.0))
        self.assertTrue(gate["allowed"])
        self.assertEqual(gate["action"], "ALLOW")
        self.assertAlmostEqual(gate["base_tilt_deg"], 1.0, places=6)

    def test_unsafe_tilt_is_blocked(self) -> None:
        gate = pre_execution_safety(_snapshot(25.0))
        self.assertFalse(gate["allowed"])
        self.assertEqual(gate["action"], "SAFETY_STOP")
        self.assertEqual(gate["reason"], "base_tilt_exceeded")

    def test_degraded_inconsistent_robot_is_blocked(self) -> None:
        snapshot = _snapshot(1.0, status="degraded")
        snapshot["robot_state"]["consistency"] = {"ok": False, "max_abs_delta_m": 0.9}
        gate = pre_execution_safety(snapshot)
        self.assertFalse(gate["allowed"])
        self.assertEqual(gate["reason"], "robot_state_degraded")

    def test_degraded_only_by_missing_chain_is_not_a_base_safety_stop(self) -> None:
        # ``chain=None`` makes the robot layer degraded (no EE pose); the base
        # attitude itself is healthy, so this is not a base-motion safety stop.
        snapshot = _snapshot(1.0, status="degraded")
        snapshot["robot_state"]["consistency"] = {"ok": True, "max_abs_delta_m": 0.0}
        snapshot["robot_state"]["unavailable"] = ["end_effector_pose"]
        gate = pre_execution_safety(snapshot)
        self.assertTrue(gate["allowed"])
        self.assertIn("robot_meta_degraded_non_base", gate["notes"])

    def test_missing_robot_state_is_blocked(self) -> None:
        gate = pre_execution_safety(_snapshot(1.0, include_robot=False))
        self.assertFalse(gate["allowed"])
        self.assertEqual(gate["reason"], "base_attitude_unknown")

    def test_tilt_deg_helper_handles_bad_input(self) -> None:
        self.assertAlmostEqual(base_tilt_deg(_matrix(12.0)), 12.0, places=6)
        self.assertIsNone(base_tilt_deg(None))


class TestPoolSafetyFilter(unittest.TestCase):
    def _pool(self, feasible=True) -> ViewCandidateSet:
        return ViewCandidateSet(
            map_version=3,
            observation_id="obs_test",
            candidates=tuple(_candidate(i, feasible=feasible) for i in range(3)),
            diagnostics={"source": "test"},
        )

    def test_tilted_base_makes_every_candidate_infeasible(self) -> None:
        pool = self._pool()
        filtered = filter_pool_for_base_attitude(pool, base_pose=_pose(25.0))
        self.assertEqual(len(filtered.candidates), 3)
        self.assertTrue(all(c.feasible is False for c in filtered.candidates))
        self.assertTrue(all(c.feasibility_reason == "base_attitude_unsafe" for c in filtered.candidates))
        self.assertIn("base_attitude_filter", filtered.diagnostics)

    def test_level_base_leaves_pool_untouched(self) -> None:
        pool = self._pool()
        filtered = filter_pool_for_base_attitude(pool, base_pose=_pose(0.3))
        self.assertEqual([c.candidate_id for c in filtered.candidates], [c.candidate_id for c in pool.candidates])
        self.assertTrue(all(c.feasible is True for c in filtered.candidates))

    def test_unknown_pose_makes_every_candidate_infeasible(self) -> None:
        filtered = filter_pool_for_base_attitude(self._pool(), base_pose=None)
        self.assertTrue(all(c.feasibility_reason == "base_attitude_unknown" for c in filtered.candidates))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
