"""M2-B4 recovery policy and trace tests (no Isaac)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from m2b.mobile.trace import TRACE_FIELDS, MotionTracer
from m2b.platform.action import ActionResult
from m2b.platform.policies.local_greedy import LocalGreedyNBVPolicy
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform


def _pose() -> Transform:
    return Transform(np.eye(3), np.zeros(3), CAMERA_OPTICAL_FRAME, WORLD_FRAME)


class RecoveryPolicyTests(unittest.TestCase):
    def test_base_failure_does_not_retire_group(self):
        retired = []
        policy = LocalGreedyNBVPolicy(
            lambda obs: (None, {"group_key": "g1"}),
            on_failure=lambda diag, result: retired.append(diag["group_key"]),
        )
        policy._last = {"group_key": "g1"}
        policy.update(
            ActionResult("a", "FAILED", failure_reason="base_move_incomplete")
        )
        self.assertEqual(retired, [])

    def test_view_failure_retires_group(self):
        retired = []
        policy = LocalGreedyNBVPolicy(
            lambda obs: (None, {"group_key": "g1"}),
            on_failure=lambda diag, result: retired.append(diag["group_key"]),
        )
        policy._last = {"group_key": "g1"}
        policy.update(
            ActionResult(
                "a", "FAILED", failure_reason="view_safety_rejected:clearance"
            )
        )
        self.assertEqual(retired, ["g1"])

    def test_invalid_observation_retires_group(self):
        retired = []
        policy = LocalGreedyNBVPolicy(
            lambda obs: (None, {"group_key": "g1"}),
            on_failure=lambda diag, result: retired.append(diag["group_key"]),
        )
        policy._last = {"group_key": "g1"}
        policy.update(ActionResult("a", "INVALID_OBSERVATION", observation_valid=False))
        self.assertEqual(retired, ["g1"])


class TraceTests(unittest.TestCase):
    def test_trace_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.csv"
            tracer = MotionTracer(path, episode_id="ep", action_id="a0")
            tracer.add(controller_phase="TRACK_PATH", base_x=1.0, base_y=2.0)
            tracer.add(controller_phase="SETTLE", base_x=1.1, base_y=2.1)
            tracer.save()
            rows = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(rows[0].split(","), list(TRACE_FIELDS))
            self.assertEqual(tracer.summary()["rows"], 2)

    def test_pose_contract_still_accepts_identity(self):
        p = _pose()
        self.assertEqual(p.from_frame, CAMERA_OPTICAL_FRAME)
        self.assertEqual(p.to_frame, WORLD_FRAME)


if __name__ == "__main__":
    unittest.main()
