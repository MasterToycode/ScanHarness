"""R3 motion-safety gate: a pre-execution view veto is not a degraded robot.

Regression evidence (2026-11-29, chair + GPT-6): the camera-safety filter refused
one view with ``view_blocked_by_surface``, the step recorded
``observation_valid=False``, and ``pre_execution_safety`` then stopped the whole
episode with ``safety_gate:robot_state_degraded`` after 13 steps.  A refused view
never moved an actuator, so the robot state is unchanged.
"""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.motion_safety import pre_execution_safety

class SafetyVetoTests(unittest.TestCase):
    """A pre-execution view veto must not be read as a degraded robot."""

    @staticmethod
    def _snapshot(*, veto: bool) -> dict:
        return {
            "robot_state": {
                "transforms": {"world_from_base": np.eye(4).tolist()},
                "meta": {"status": "degraded"},
                "consistency": {"ok": True},
                "observation_valid": False,
                "last_execution": {
                    "execution_status": "FAILED",
                    "observation_valid": False,
                    "detail": (
                        {"safety": {"ok": False, "reason": "view_blocked_by_surface"}}
                        if veto
                        else {}
                    ),
                },
            }
        }

    def test_vetoed_view_keeps_the_robot_usable(self) -> None:
        report = pre_execution_safety(self._snapshot(veto=True))
        self.assertTrue(report["allowed"], report)
        self.assertIn("view_vetoed_before_motion", report["notes"])

    def test_attempted_but_invalid_capture_still_stops(self) -> None:
        report = pre_execution_safety(self._snapshot(veto=False))
        self.assertFalse(report["allowed"])
        self.assertEqual(report["reason"], "robot_state_degraded")


    def test_veto_is_detected_under_the_snapshot_contract_key(self) -> None:
        """The snapshot publishes ``last_execution_result``, not ``last_execution``.

        Measured 2026-11-29: the chair run died at step 3 because the helper only
        read ``last_execution``, so a ``view_safety_rejected`` veto was counted as a
        degraded robot.
        """

        snapshot = {
            "robot_state": {
                "transforms": {"world_from_base": np.eye(4).tolist()},
                "meta": {"status": "degraded"},
                "consistency": {"ok": True},
                "observation_valid": False,
                "last_execution_result": {
                    "execution_status": "FAILED",
                    "observation_valid": False,
                    "failure_reason": "view_safety_rejected:view_blocked_by_surface",
                    "detail": {"safety": {"ok": False, "reason": "view_blocked_by_surface"}},
                },
            }
        }
        report = pre_execution_safety(snapshot)
        self.assertTrue(report["allowed"], report)
        self.assertIn("view_vetoed_before_motion", report["notes"])

    def test_veto_is_detected_from_the_reason_string_alone(self) -> None:
        snapshot = {
            "robot_state": {
                "transforms": {"world_from_base": np.eye(4).tolist()},
                "meta": {"status": "degraded"},
                "consistency": {"ok": True},
                "observation_valid": False,
                "last_execution_result": {
                    "execution_status": "FAILED",
                    "failure_reason": "view_safety_rejected:camera_too_close",
                },
            }
        }
        report = pre_execution_safety(snapshot)
        self.assertTrue(report["allowed"], report)

    def test_failed_move_with_small_delta_keeps_scanning(self) -> None:
        """Measured 2026-11-29: 0.0127 m disagreement after one refused candidate."""

        snapshot = {
            "robot_state": {
                "transforms": {"world_from_base": np.eye(4).tolist()},
                "meta": {"status": "degraded"},
                "consistency": {"ok": False, "max_abs_delta_m": 0.0127},
                "observation_valid": False,
                "last_execution_result": {
                    "execution_status": "failed",
                    "failure_reason": "view_safety_rejected:view_blocked_by_surface",
                },
            }
        }
        report = pre_execution_safety(snapshot)
        self.assertTrue(report["allowed"], report)
        self.assertTrue({
            "pose_inconsistent_after_failed_action",
            "view_vetoed_before_motion",
        } & set(report["notes"]), report["notes"])

    def test_large_delta_after_failure_still_stops(self) -> None:
        snapshot = {
            "robot_state": {
                "transforms": {"world_from_base": np.eye(4).tolist()},
                "meta": {"status": "degraded"},
                "consistency": {"ok": False, "max_abs_delta_m": 0.20},
                "observation_valid": False,
                "last_execution_result": {"execution_status": "failed"},
            }
        }
        report = pre_execution_safety(snapshot)
        self.assertFalse(report["allowed"], report)
        self.assertEqual(report["reason"], "robot_state_degraded")

    def test_loop_supplied_failure_flag_is_honoured(self) -> None:
        """The snapshot carries no execution record, so the loop passes the flag."""

        snapshot = {
            "robot_state": {
                "transforms": {"world_from_base": np.eye(4).tolist()},
                "meta": {"status": "degraded"},
                "consistency": {"ok": False, "max_abs_delta_m": 0.0127},
                "observation_valid": False,
                "last_execution": {},
            }
        }
        allowed = pre_execution_safety(snapshot, last_action_failed=True)
        self.assertTrue(allowed["allowed"], allowed)
        self.assertIn("pose_inconsistent_after_failed_action", allowed["notes"])

        blocked = pre_execution_safety(snapshot, last_action_failed=False)
        self.assertFalse(blocked["allowed"], blocked)
        self.assertEqual(blocked["reason"], "robot_state_degraded")
