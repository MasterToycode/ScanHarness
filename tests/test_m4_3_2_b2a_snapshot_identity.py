"""Batch 2A M2-C: per-episode ordinal allocator, lock, gaps, regression."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.versioning import (
    OrdinalEpisodeMismatch,
    OrdinalLockContended,
    OrdinalRegression,
    SnapshotOrdinalAllocator,
)


class TestAllocator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _allocator(self, episode: str = "ep1", run: str = "run1", use_lock: bool = True):
        return SnapshotOrdinalAllocator(self.root, episode_id=episode, run_id=run, use_lock=use_lock)

    def test_reserve_is_monotonic_and_persistent(self) -> None:
        with self._allocator() as allocator:
            self.assertEqual(allocator.reserve(), 1)
            self.assertEqual(allocator.reserve(), 2)
            allocator.commit(1)
            allocator.commit(2)
        with self._allocator() as reopened:
            self.assertEqual(reopened.reserve(), 3)
        self.assertTrue((self.root / "snapshots" / "_ordinal.json").exists())

    def test_second_writer_is_refused(self) -> None:
        first = self._allocator()
        first.load()
        second = self._allocator()
        with self.assertRaises(OrdinalLockContended):
            second.load()
        first.release()

    def test_same_process_takeover_without_lock(self) -> None:
        with self._allocator(use_lock=False) as allocator:
            self.assertEqual(allocator.reserve(), 1)
        with self._allocator(use_lock=False) as allocator:
            self.assertEqual(allocator.reserve(), 2)

    def test_episode_mismatch(self) -> None:
        with self._allocator(episode="ep1") as allocator:
            allocator.reserve()
        with self.assertRaises(OrdinalEpisodeMismatch):
            self._allocator(episode="ep2").load()

    def test_run_mismatch(self) -> None:
        with self._allocator(run="run1") as allocator:
            allocator.reserve()
        with self.assertRaises(OrdinalEpisodeMismatch):
            self._allocator(run="run2").load()

    def test_regression_when_directory_has_higher_ordinal(self) -> None:
        with self._allocator() as allocator:
            allocator.reserve()
        (self.root / "snapshots" / "snap_s0001_r0005.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(OrdinalRegression):
            self._allocator().load()

    def test_gap_is_reported_not_reused(self) -> None:
        with self._allocator() as allocator:
            allocator.reserve()  # next=2, committed=0 -> gap
        with self._allocator() as reopened:
            self.assertTrue(any("ordinal_gap" in warning for warning in reopened.warnings))
            self.assertEqual(reopened.reserve(), 2)

    def test_out_of_order_commit_is_rejected(self) -> None:
        with self._allocator() as allocator:
            allocator.reserve()
            allocator.reserve()
            allocator.commit(2)
        with self.assertRaises(OrdinalRegression):
            allocator.commit(1)

    def test_corrupt_ordinal_file(self) -> None:
        with self._allocator() as allocator:
            allocator.reserve()
        (self.root / "snapshots" / "_ordinal.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self._allocator().load()


if __name__ == "__main__":
    unittest.main()
