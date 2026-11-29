"""Stage C.1: diagnostics finalize/close lifecycle tests (no Isaac)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import run_m3_2_2_episode as episode  # noqa: E402
from m2b.platform.isaac_sim import DIAG_CSV_NAME, _DiagTickWriter  # noqa: E402


def _record(writer: _DiagTickWriter, action: str, tick: int, *, role: str = "tick", step: int | None = 0, step_source: str = "plan_id_inferred") -> None:
    writer.record(
        {
            "diag_seq": tick,
            "action_id": action,
            "step_index": step,
            "step_index_source": step_source,
            "phase": "retract",
            "sample_role": role,
            "physics_tick": tick,
            "arm_physics_tick": tick if role == "tick" else None,
            "phase_tick": tick,
            "safety_status": "ok",
        }
    )


def _write_arm_csv(directory: Path, action: str, ticks: list[int]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{action}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["action_id", "physics_tick"])
        writer.writeheader()
        for tick in ticks:
            writer.writerow({"action_id": action, "physics_tick": tick})


class _Inner:
    def __init__(self, writer=None, error: Exception | None = None) -> None:
        self._diag_writer = writer
        self._error = error

    def _diag_report(self):
        if self._error is not None:
            raise self._error
        self._diag_writer.flush()
        self._diag_writer.close()
        return self._diag_writer.summary()


class DiagFinalizeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.episode = self.root / "episode"
        self.diag_dir = self.root / "diag"
        self.writer = _DiagTickWriter(self.diag_dir, run_id="run_test")
        self.inner = _Inner(self.writer)

    def tearDown(self) -> None:
        self.writer.close()
        self.tmp.cleanup()

    def _csv_rows(self) -> list[dict[str, str]]:
        with (self.diag_dir / DIAG_CSV_NAME).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_normal_finalize_flushes_tail_buffer(self) -> None:
        ticks = list(range(1, 41))
        for tick in ticks:
            _record(self.writer, "plan_0001", tick)
        _write_arm_csv(self.episode / "arm_windows", "plan_0001", ticks)
        self.assertEqual(len(self._csv_rows()), 32)  # last 8 rows still buffered

        summary = episode._finalize_diag(
            self.inner, run_status="STOP_BUDGET", episode_dir=self.episode, run_id="run_test"
        )

        self.assertEqual(len(self._csv_rows()), 40)
        self.assertEqual(summary["written_arm_ticks"], 40)
        self.assertEqual(summary["expected_arm_ticks"], 40)
        self.assertEqual(summary["missing_arm_ticks"], 0)
        self.assertEqual(summary["duplicate_arm_ticks"], 0)
        self.assertEqual(summary["finalize_status"], "FINALIZED")
        self.assertEqual(summary["integrity_status"], "PASS")
        self.assertEqual(summary["first_physics_tick"], 1)
        self.assertEqual(summary["last_physics_tick"], 40)
        self.assertTrue(summary["summary_matches_csv"])
        self.assertTrue((self.diag_dir / episode.DIAG_SUMMARY_NAME).is_file())

    def test_safety_stop_keeps_last_valid_tick(self) -> None:
        ticks = [1, 2, 3, 4, 5]
        for tick in ticks:
            _record(self.writer, "plan_0001", tick)
        _write_arm_csv(self.episode / "arm_windows", "plan_0001", ticks)
        summary = episode._finalize_diag(
            self.inner, run_status="STOP_UNCERTAIN", episode_dir=self.episode
        )
        self.assertEqual(summary["run_status"], "STOP_UNCERTAIN")
        self.assertEqual(summary["written_arm_ticks"], 5)
        self.assertEqual(summary["last_physics_tick"], 5)
        self.assertEqual(summary["integrity_status"], "PASS")

    def test_exception_path_keeps_collected_rows(self) -> None:
        for tick in range(1, 8):
            _record(self.writer, "plan_0001", tick)
        _write_arm_csv(self.episode / "arm_windows", "plan_0001", list(range(1, 8)))
        summary = episode._finalize_diag(
            self.inner, run_status="ERROR", episode_dir=self.episode
        )
        self.assertEqual(summary["run_status"], "ERROR")
        self.assertEqual(len(self._csv_rows()), 7)
        self.assertEqual(summary["integrity_status"], "PASS")

    def test_duplicate_finalize_is_noop(self) -> None:
        for tick in range(1, 6):
            _record(self.writer, "plan_0001", tick)
        _write_arm_csv(self.episode / "arm_windows", "plan_0001", list(range(1, 6)))
        first = episode._finalize_diag(self.inner, run_status="STOP_BUDGET", episode_dir=self.episode)
        csv_before = (self.diag_dir / DIAG_CSV_NAME).read_bytes()
        second = episode._finalize_diag(self.inner, run_status="STOP_BUDGET", episode_dir=self.episode)
        self.assertEqual(first["finalize_status"], "FINALIZED")
        self.assertEqual(second["finalize_status"], "ALREADY_FINALIZED")
        self.assertEqual(second["written_arm_ticks"], first["written_arm_ticks"])
        self.assertEqual((self.diag_dir / DIAG_CSV_NAME).read_bytes(), csv_before)

    def test_disabled_diagnostics_touch_nothing(self) -> None:
        result = episode._finalize_diag(
            object(), run_status="COMPLETED", episode_dir=self.episode
        )
        self.assertIsNone(result)
        self.assertFalse(self.diag_dir.exists())
        self.assertFalse(self.episode.exists())

    def test_writer_failure_marks_failed_and_keeps_summary_honest(self) -> None:
        for tick in range(1, 4):
            _record(self.writer, "plan_0001", tick)
        _write_arm_csv(self.episode / "arm_windows", "plan_0001", list(range(1, 4)))
        failing = _Inner(self.writer, error=RuntimeError("disk full"))
        summary = episode._finalize_diag(
            failing, run_status="STOP_BUDGET", episode_dir=self.episode
        )
        self.assertEqual(summary["finalize_status"], "ERROR")
        self.assertEqual(summary["integrity_status"], "FAILED")
        self.assertFalse(summary["csv_flush_success"])
        self.assertFalse(summary["csv_close_success"])
        self.assertIn("disk full", summary["finalize_error"])
        stored = json.loads((self.diag_dir / episode.DIAG_SUMMARY_NAME).read_text(encoding="utf-8"))
        self.assertEqual(stored["integrity_status"], "FAILED")

    def test_missing_tick_detected(self) -> None:
        ticks = list(range(1, 41))
        for tick in ticks[:-1]:
            _record(self.writer, "plan_0001", tick)
        _write_arm_csv(self.episode / "arm_windows", "plan_0001", ticks)
        summary = episode._finalize_diag(
            self.inner, run_status="STOP_BUDGET", episode_dir=self.episode
        )
        self.assertEqual(summary["expected_arm_ticks"], 40)
        self.assertEqual(summary["written_arm_ticks"], 39)
        self.assertEqual(summary["missing_arm_ticks"], 1)
        self.assertEqual(summary["integrity_status"], "PARTIAL")
        self.assertIn("plan_0001", summary["join_mismatch_actions"])

    def test_summary_counts_match_csv_and_unavailable_step_index_flagged(self) -> None:
        for tick in range(1, 6):
            _record(
                self.writer,
                "plan_0001",
                tick,
                step=None,
                step_source="unavailable",
            )
        _write_arm_csv(self.episode / "arm_windows", "plan_0001", list(range(1, 6)))
        summary = episode._finalize_diag(
            self.inner, run_status="STOP_BUDGET", episode_dir=self.episode
        )
        stored = json.loads((self.diag_dir / episode.DIAG_SUMMARY_NAME).read_text(encoding="utf-8"))
        self.assertEqual(stored["written_arm_ticks"], len(self._csv_rows()))
        self.assertEqual(stored["csv_rows"], len(self._csv_rows()))
        self.assertTrue(stored["summary_matches_csv"])
        self.assertEqual(summary["step_index_unavailable_rows"], 5)
        self.assertEqual(summary["integrity_status"], "PARTIAL")

    def test_missing_arm_window_csv_is_partial(self) -> None:
        _record(self.writer, "plan_0001", 1)
        summary = episode._finalize_diag(
            self.inner, run_status="STOP_BUDGET", episode_dir=self.episode
        )
        self.assertEqual(summary["expected_arm_ticks"], "unavailable")
        self.assertEqual(summary["integrity_status"], "PARTIAL")


if __name__ == "__main__":
    unittest.main()
