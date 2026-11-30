"""The four-transform self-check must not read a stale pose reference as a runaway robot.

Regression for 2026-11-30 (gate2, aircraft_full): an ``infeasible`` revisit moved
the arm 2 cm without a fresh capture.  The snapshot's ``robot.camera_pose`` still
held the pose from the previous fusion, so the self-check disagreed by 0.0270 m,
``pre_execution_safety`` reported ``robot_state_degraded`` and the loop ended a
healthy episode at decision step 35 as ``STOP_UNCERTAIN``.
"""

from __future__ import annotations

import unittest

from agent_harness.motion_safety import INCONSISTENCY_AFTER_FAILURE_M, pre_execution_safety
from agent_harness.scan_loop_v2 import StepRecordV2, _stale_pose_reference


def _snapshot(delta_m: float, *, status: str = "degraded") -> dict:
    return {
        "robot_state": {
            "meta": {"status": status},
            "observation_valid": None,
            "base_pose_world": None,
            "transforms": {
                "world_from_base": [
                    [1.0, 0.0, 0.0, 1.80],
                    [0.0, 1.0, 0.0, 0.74],
                    [0.0, 0.0, 1.0, 0.24],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "world_from_camera": [
                    [1.0, 0.0, 0.0, 1.11],
                    [0.0, 1.0, 0.0, 0.74],
                    [0.0, 0.0, 1.0, 0.74],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
            "consistency": {
                "ok": False,
                "max_abs_delta_m": float(delta_m),
                "checked": True,
                "reference": "robot.camera_pose",
            },
        }
    }


class StalePoseReferenceTest(unittest.TestCase):
    def test_infeasible_step_leaves_the_reference_stale(self) -> None:
        record = StepRecordV2(step=33, execution_status="infeasible", moved=False)
        self.assertTrue(_stale_pose_reference(record))

    def test_failed_step_leaves_the_reference_stale(self) -> None:
        record = StepRecordV2(step=4, execution_status="execution_failed", moved=False)
        self.assertTrue(_stale_pose_reference(record))

    def test_successful_capture_is_a_fresh_reference(self) -> None:
        record = StepRecordV2(
            step=32,
            execution_status="executed_ok",
            map_version_before=26,
            map_version_after=27,
            moved=True,
        )
        self.assertFalse(_stale_pose_reference(record))

    def test_success_without_a_new_map_version_is_not_fresh(self) -> None:
        record = StepRecordV2(
            step=30,
            execution_status="executed_ok",
            map_version_before=27,
            map_version_after=27,
            moved=True,
        )
        self.assertTrue(_stale_pose_reference(record))

    def test_no_previous_step_is_unknown(self) -> None:
        self.assertIsNone(_stale_pose_reference(None))

    def test_measured_delta_is_explained_after_an_infeasible_step(self) -> None:
        verdict = pre_execution_safety(_snapshot(0.02699076019009078), last_action_failed=True)
        self.assertTrue(verdict["allowed"])
        self.assertEqual(verdict["reason"], "within_limits")
        self.assertIn("pose_inconsistent_after_failed_action", verdict["notes"])

    def test_same_delta_without_a_stale_reference_still_stops(self) -> None:
        verdict = pre_execution_safety(_snapshot(0.02699076019009078), last_action_failed=False)
        self.assertFalse(verdict["allowed"])
        self.assertEqual(verdict["reason"], "robot_state_degraded")

    def test_large_delta_is_never_explained_by_a_stale_reference(self) -> None:
        big = INCONSISTENCY_AFTER_FAILURE_M + 0.03
        verdict = pre_execution_safety(_snapshot(big), last_action_failed=True)
        self.assertFalse(verdict["allowed"])
        self.assertEqual(verdict["reason"], "robot_state_degraded")

    def test_healthy_robot_is_allowed_regardless(self) -> None:
        verdict = pre_execution_safety(_snapshot(0.0, status="available"), last_action_failed=True)
        self.assertTrue(verdict["allowed"])


if __name__ == "__main__":
    unittest.main()
