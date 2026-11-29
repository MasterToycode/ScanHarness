"""R2.1 contract tests — contract B (action-window cumulative drift).

Approved contract (2026-11-21):

* one posture baseline per logical ``execute`` action, established *before*
  ``simulator.execute()``;
* ``retract`` and ``drive_arm`` share it; phase switches do not reset it;
* action drift is the maximum scalar base-tilt magnitude difference from that
  baseline (not the sum of per-phase drifts);
* every ``_begin_arm_window`` call creates a new phase window, identified by
  ``phase_window_id``; phase-local drift is diagnostic only;
* yaw keeps its phase-local 5 deg criterion; the 3 deg comparison remains a
  tilt-magnitude difference, not an SO(3) distance.

These tests pin down the contract.  They were written RED before the
implementation; the implementation is in ``agent_harness/motion_safety.py``.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.motion_safety import ARM_WINDOW_CSV_FIELDS, ArmWindowMonitor


def _pose(pitch=0.0, roll=0.0, yaw=0.0, xyz=(1.35, 0.0, 0.24)) -> np.ndarray:
    rx, ry, rz = (math.radians(v) for v in (roll, pitch, yaw))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    matrix = np.eye(4)
    matrix[:3, :3] = (
        np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    )
    matrix[:3, 3] = xyz
    return matrix


def _sample(*, tick, phase, pitch, start, window_id, action_id="act_1", step_index=0):
    return {
        "action_id": action_id,
        "phase_window_id": window_id,
        "phase": phase,
        "timestamp_s": tick * 0.016,
        "physics_tick": tick,
        "base_pose": _pose(pitch=pitch),
        "phase_start_pose": start,
        "joint_positions": [0.0] * 6,
    }


class TestActionWindowContract(unittest.TestCase):
    def test_cross_phase_drift_accumulates_to_action_limit(self) -> None:
        monitor = ArmWindowMonitor(episode_id="ep_x", step_index=3)
        start = _pose(pitch=0.0)
        monitor.begin_action("act_1", start_pose=start)

        self.assertTrue(monitor.on_tick(_sample(tick=1, phase="retract", pitch=1.0,
                                                start=start, window_id=1)))
        self.assertTrue(monitor.on_tick(_sample(tick=2, phase="retract", pitch=2.0,
                                                start=start, window_id=1)))
        self.assertTrue(monitor.on_tick(_sample(tick=3, phase="drive_arm", pitch=3.0,
                                                start=_pose(pitch=2.0), window_id=2)))
        self.assertFalse(monitor.on_tick(_sample(tick=4, phase="drive_arm", pitch=4.0,
                                                 start=_pose(pitch=2.0), window_id=2)))

        self.assertEqual(monitor.status, "SAFETY_STOP")
        self.assertEqual(monitor.reason, "tilt_drift_exceeded")
        summary = monitor.summary()
        self.assertAlmostEqual(summary["max_action_drift_deg"], 4.0, places=4)
        self.assertAlmostEqual(summary["max_phase_drift_deg"], 2.0, places=4)
        self.assertEqual(summary["action_id"], "act_1")
        self.assertEqual(summary["step_index"], 3)

    def test_second_phase_window_rebases_local_drift(self) -> None:
        """Same action, a second ``retract`` window must start from its own pose."""

        monitor = ArmWindowMonitor()
        action_start = _pose(pitch=0.0)
        monitor.begin_action("act_1", start_pose=action_start)

        # Window 1: 0 -> 2 deg.
        monitor.on_tick(_sample(tick=1, phase="retract", pitch=1.0, start=action_start,
                                window_id=1))
        monitor.on_tick(_sample(tick=2, phase="retract", pitch=2.0, start=action_start,
                                window_id=1))
        # Drive phase, then a second retract window starting at 2 deg.
        monitor.on_tick(_sample(tick=3, phase="drive_arm", pitch=2.2,
                                start=_pose(pitch=2.0), window_id=2))
        self.assertTrue(
            monitor.on_tick(_sample(tick=4, phase="retract", pitch=2.5,
                                    start=_pose(pitch=2.0), window_id=3))
        )
        summary = monitor.summary()
        self.assertEqual(summary["status"], "OK")
        self.assertAlmostEqual(monitor.rows[-1]["phase_drift_deg"], 0.5, places=4)
        self.assertAlmostEqual(summary["max_phase_drift_deg"], 2.0, places=4)
        self.assertAlmostEqual(summary["max_action_drift_deg"], 2.5, places=4)
        self.assertEqual(summary["phase_windows"], ["retract#1", "drive_arm#2", "retract#3"])

    def test_phase_switch_keeps_action_baseline(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose(pitch=0.0)
        monitor.begin_action("act_1", start_pose=start)
        monitor.on_tick(_sample(tick=1, phase="retract", pitch=2.0, start=start, window_id=1))
        self.assertTrue(
            monitor.on_tick(_sample(tick=2, phase="drive_arm", pitch=2.5,
                                    start=_pose(pitch=2.0), window_id=2))
        )
        self.assertAlmostEqual(monitor.max_action_drift, 2.5, places=4)
        self.assertAlmostEqual(monitor.action_baseline_tilt_deg, 0.0, places=4)

    def test_new_action_resets_action_baseline(self) -> None:
        monitor = ArmWindowMonitor()
        monitor.begin_action("act_1", start_pose=_pose(pitch=0.0))
        monitor.on_tick(_sample(tick=1, phase="retract", pitch=2.5,
                                start=_pose(pitch=0.0), window_id=1))

        start_b = _pose(pitch=3.0)
        monitor.begin_action("act_2", start_pose=start_b)
        self.assertTrue(
            monitor.on_tick(_sample(tick=2, phase="retract", pitch=3.5, start=start_b,
                                    window_id=1, action_id="act_2"))
        )
        self.assertEqual(monitor.status, "OK")
        self.assertAlmostEqual(monitor.max_action_drift, 0.5, places=4)

    def test_phase_window_ids_are_distinct_even_with_identical_start(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose(pitch=0.0)
        monitor.begin_action("act_1", start_pose=start)
        monitor.on_tick(_sample(tick=1, phase="retract", pitch=1.0, start=start, window_id=1))
        monitor.on_tick(_sample(tick=2, phase="retract", pitch=1.2, start=start, window_id=2))
        windows = [row["phase_window_id"] for row in monitor.rows]
        self.assertEqual(windows, [1, 2])
        self.assertAlmostEqual(monitor.rows[1]["phase_drift_deg"], 1.2, places=4)

    def test_action_id_and_step_index_are_consistent(self) -> None:
        monitor = ArmWindowMonitor(episode_id="ep_x", step_index=7, step_id=8)
        monitor.begin_action("act_9", start_pose=_pose())
        monitor.on_tick(_sample(tick=1, phase="retract", pitch=0.4, start=_pose(),
                                window_id=1, action_id="act_9", step_index=7))
        row = monitor.rows[0]
        self.assertEqual(row["action_id"], "act_9")
        self.assertEqual(row["step_index"], 7)
        self.assertEqual(row["step_id"], 8)
        summary = monitor.summary()
        self.assertEqual(summary["action_id"], "act_9")
        self.assertEqual(summary["step_index"], 7)
        self.assertIn("action_id", ARM_WINDOW_CSV_FIELDS)
        self.assertIn("step_index", ARM_WINDOW_CSV_FIELDS)
        self.assertIn("phase_window_id", ARM_WINDOW_CSV_FIELDS)


class TestBaselineFallback(unittest.TestCase):
    def test_falls_back_to_first_valid_tick_when_start_pose_missing(self) -> None:
        monitor = ArmWindowMonitor()
        monitor.begin_action("act_1", start_pose=None)
        self.assertTrue(
            monitor.on_tick(_sample(tick=1, phase="retract", pitch=3.5,
                                    start=_pose(pitch=3.5), window_id=1))
        )
        self.assertAlmostEqual(monitor.action_baseline_tilt_deg, 3.5, places=4)
        self.assertTrue(
            monitor.on_tick(_sample(tick=2, phase="retract", pitch=4.0,
                                    start=_pose(pitch=3.5), window_id=1))
        )
        self.assertAlmostEqual(monitor.max_action_drift, 0.5, places=4)

    def test_missing_pose_fails_closed(self) -> None:
        monitor = ArmWindowMonitor()
        monitor.begin_action("act_1", start_pose=None)
        bad = _sample(tick=1, phase="retract", pitch=0.0, start=_pose(), window_id=1)
        bad["base_pose"] = None
        self.assertFalse(monitor.on_tick(bad))
        self.assertEqual(monitor.reason, "attitude_unknown")
        self.assertEqual(monitor.status, "UNKNOWN")
        self.assertFalse(monitor.summary()["available"])


class TestTickAndCsvIntegrity(unittest.TestCase):
    def test_rows_preserve_tick_order_and_phases(self) -> None:
        monitor = ArmWindowMonitor(episode_id="ep_x", step_index=4, step_id=5)
        start = _pose()
        monitor.begin_action("act_1", start_pose=start)
        ticks = [(1, "retract", 1), (2, "retract", 1), (3, "drive_arm", 2)]
        for tick, phase, window in ticks:
            monitor.on_tick(_sample(tick=tick, phase=phase, pitch=0.1 * tick,
                                    start=start, window_id=window))
        self.assertEqual([row["physics_tick"] for row in monitor.rows], [1, 2, 3])
        self.assertEqual([row["arm_motion_phase"] for row in monitor.rows],
                         ["retract", "retract", "drive_arm"])
        self.assertTrue(all(row["episode_id"] == "ep_x" for row in monitor.rows))
        self.assertTrue(all(row["step_index"] == 4 for row in monitor.rows))

    def test_csv_keeps_the_abort_sample(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose()
        monitor.begin_action("act_1", start_pose=start)
        monitor.on_tick(_sample(tick=1, phase="drive_arm", pitch=0.5, start=start, window_id=1))
        monitor.on_tick(_sample(tick=2, phase="drive_arm", pitch=5.0, start=start, window_id=1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.csv"
            monitor.write_csv(path)
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("SAFETY_STOP", lines[-1])

    def test_unknown_keeps_last_valid_row(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose()
        monitor.begin_action("act_1", start_pose=start)
        self.assertTrue(monitor.on_tick(_sample(tick=1, phase="retract", pitch=0.4,
                                                start=start, window_id=1)))
        bad = _sample(tick=2, phase="retract", pitch=0.4, start=start, window_id=1)
        bad["base_pose"] = None
        self.assertFalse(monitor.on_tick(bad))
        self.assertEqual([row["safety_status"] for row in monitor.rows], ["OK", "UNKNOWN"])


if __name__ == "__main__":
    unittest.main()
