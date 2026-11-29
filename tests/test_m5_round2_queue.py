"""Round-2 queue: which cells count as finished -- temp file only, no Isaac, no API.

The matrix driver skips a cell that is already in the registry.  That shortcut is
only safe if "already done" means "produced data".  Two real runs proved it did
not: ``m5_D_gpt6_mug_p0_r2`` died on its first call when the ChatGPT allowance ran
out (``STOP_POLICY``, 1 step, 0 calls) and ``m5_gpt6_smoke3`` stopped on a 3-step
budget.  Both carried a termination record, so both looked finished.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_round2_queue import (  # noqa: E402
    MIN_DECISIONS_FOR_DONE,
    build_queue,
    completed_pairs,
)


def _row(**overrides):
    base = {
        "object_id": "mug",
        "init_pose_id": "p0",
        "condition": "H_gpt6",
        "termination": "STOP_BUDGET",
        "max_steps": 0,
        "steps_run": 40,
        "api_calls": 30,
    }
    base.update(overrides)
    return base


class CompletedPairsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.registry = pathlib.Path(self._tmp.name) / "registry.jsonl"

    def _write(self, rows):
        text = "\n".join(json.dumps(row) for row in rows) + "\n"
        self.registry.write_text(text, encoding="utf-8")

    def test_finished_free_run_counts(self):
        self._write([_row()])
        self.assertEqual(completed_pairs(self.registry), {("mug", "p0", "H_gpt6")})

    def test_smoke_never_counts(self):
        self._write([_row(max_steps=3, steps_run=3, api_calls=0)])
        self.assertEqual(completed_pairs(self.registry), set())

    def test_quota_killed_policy_run_does_not_count(self):
        self._write([_row(termination="STOP_POLICY", steps_run=1, api_calls=0)])
        self.assertEqual(completed_pairs(self.registry), set())

    def test_short_run_below_the_floor_does_not_count(self):
        self._write([_row(termination="STOP_UNCERTAIN", steps_run=MIN_DECISIONS_FOR_DONE - 1)])
        self.assertEqual(completed_pairs(self.registry), set())

    def test_crashed_row_without_termination_does_not_count(self):
        self._write([_row(termination=None)])
        self.assertEqual(completed_pairs(self.registry), set())

    def test_missing_registry_is_empty_not_an_error(self):
        self.assertEqual(completed_pairs(self.registry), set())

    def test_each_condition_is_its_own_key(self):
        self._write([_row(), _row(condition="D_gpt6"), _row(object_id="chair")])
        self.assertEqual(
            completed_pairs(self.registry),
            {("mug", "p0", "H_gpt6"), ("mug", "p0", "D_gpt6"), ("chair", "p0", "H_gpt6")},
        )


class QueueShapeTest(unittest.TestCase):
    def test_queue_covers_every_combination(self):
        cells = build_queue(["mug", "chair"], ["H", "D"], ["gpt6", "deepseek"], ["p0"])
        seen = {(c.object_id, c.arm, c.model_key, c.pose) for c in cells}
        self.assertEqual(len(seen), 2 * 2 * 2 * 1)

    def test_queue_is_deterministic(self):
        first = [(c.object_id, c.condition) for c in build_queue(["mug"], ["H", "D"], ["gpt6"], ["p0"])]
        second = [(c.object_id, c.condition) for c in build_queue(["mug"], ["H", "D"], ["gpt6"], ["p0"])]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
