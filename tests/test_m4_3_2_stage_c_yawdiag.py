"""Unit tests for the Stage C yaw diagnostic sampler (no Isaac boot)."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from m2b.platform.isaac_sim import (
    DIAG_CSV_NAME,
    DIAG_UNAVAILABLE,
    DIAG_FIELDS,
    _DiagTickWriter,
    diag_is_enabled,
    diag_number,
    diag_pitch_roll_deg,
    diag_yaw_rate_deg_s,
    parse_step_index,
)


class TestDiagSchema(unittest.TestCase):
    def test_fields_are_unique_and_cover_the_contract(self) -> None:
        self.assertEqual(len(DIAG_FIELDS), len(set(DIAG_FIELDS)))
        for key in (
            "run_id",
            "action_id",
            "step_index",
            "phase",
            "sample_role",
            "diag_phase_window_id",
            "physics_tick",
            "arm_physics_tick",
            "yaw_deg",
            "tilt_deg",
            "yaw_rate_fd_deg_s",
            "wheel_left_actual_rad_s",
            "wheel_right_actual_rad_s",
            "wheel_left_target_rad_s",
            "wheel_right_target_rad_s",
            "vx_mps",
            "vy_mps",
            "wz_rad_s",
            "dq0",
            "effort5",
            "safety_status",
        ):
            self.assertIn(key, DIAG_FIELDS)

    def test_enable_flag_is_env_only(self) -> None:
        self.assertFalse(diag_is_enabled({}))
        self.assertFalse(diag_is_enabled({"M4_3_2_DIAG_DIR": "  "}))
        self.assertTrue(diag_is_enabled({"M4_3_2_DIAG_DIR": "runs/diag"}))

    def test_step_index_is_labelled_inferred(self) -> None:
        self.assertEqual(parse_step_index("plan_0003_a1_move_to_view"), (2, "plan_id_inferred"))
        self.assertEqual(parse_step_index("plan_0001"), (0, "plan_id_inferred"))
        self.assertEqual(parse_step_index("other_id"), (None, DIAG_UNAVAILABLE))


class TestDiagNumbers(unittest.TestCase):
    def test_non_finite_and_missing_become_unavailable(self) -> None:
        for value in (None, float("nan"), float("inf"), "not-a-number"):
            self.assertEqual(diag_number(value), DIAG_UNAVAILABLE)
        self.assertEqual(diag_number(1.25), "1.25")
        self.assertEqual(diag_number(-0.0), "-0")

    def test_yaw_rate_uses_shortest_arc(self) -> None:
        self.assertAlmostEqual(diag_yaw_rate_deg_s(179.0, 1.0, -179.0, 2.0), 2.0, places=9)
        self.assertEqual(diag_yaw_rate_deg_s(None, None, 90.0, 1.0), None)
        self.assertEqual(diag_yaw_rate_deg_s(0.0, 1.0, 90.0, 1.0), None)
        self.assertAlmostEqual(diag_yaw_rate_deg_s(0.0, 1.0, 90.0, 1.5), 180.0, places=9)

    def test_pitch_roll_matches_monitor_formula(self) -> None:
        pitch, roll = diag_pitch_roll_deg(np.eye(3), 0.0)
        self.assertAlmostEqual(pitch, 0.0, places=9)
        self.assertAlmostEqual(roll, 0.0, places=9)
        angle = math.radians(10.0)
        rotation = np.array(
            [
                [math.cos(angle), 0.0, math.sin(angle)],
                [0.0, 1.0, 0.0],
                [-math.sin(angle), 0.0, math.cos(angle)],
            ]
        )
        pitch, roll = diag_pitch_roll_deg(rotation, 0.0)
        self.assertAlmostEqual(pitch, 10.0, places=6)
        self.assertAlmostEqual(roll, 0.0, places=6)


class TestDiagWriter(unittest.TestCase):
    def test_writer_is_lazy_until_first_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            writer = _DiagTickWriter(tmp, run_id="run-1")
            path = Path(tmp) / DIAG_CSV_NAME
            self.assertFalse(path.exists())
            writer.record({"diag_seq": 0, "run_id": "run-1", "phase": "settle"})
            writer.close()
            self.assertTrue(path.exists())

    def test_missing_fields_are_unavailable_and_header_is_not_duplicated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = _DiagTickWriter(tmp, run_id="run-1")
            first.record({"diag_seq": 0, "run_id": "run-1", "phase": "settle"})
            first.close()
            second = _DiagTickWriter(tmp, run_id="run-1")
            second.record(
                {
                    "diag_seq": 1,
                    "run_id": "run-1",
                    "phase": "retract",
                    "wheel_left_actual_rad_s": "1.5",
                }
            )
            second.close()
            with (Path(tmp) / DIAG_CSV_NAME).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["wheel_left_actual_rad_s"], DIAG_UNAVAILABLE)
            self.assertEqual(rows[0]["step_index"], DIAG_UNAVAILABLE)
            self.assertEqual(rows[1]["wheel_left_actual_rad_s"], "1.5")
            self.assertEqual(rows[1]["sample_role"], DIAG_UNAVAILABLE)

    def test_summary_reports_rows_and_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            writer = _DiagTickWriter(tmp, run_id="run-9")
            writer.record({"diag_seq": 0, "run_id": "run-9"})
            writer.record({"diag_seq": 1, "run_id": "run-9"})
            summary = writer.summary()
            writer.close()
            self.assertEqual(summary["rows"], 2)
            self.assertEqual(summary["run_id"], "run-9")
            self.assertTrue(summary["path"].endswith(DIAG_CSV_NAME))


if __name__ == "__main__":
    unittest.main()
