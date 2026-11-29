"""Batch 2A M2-A: two-phase map/env content versioning (unit tests)."""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.versioning.config import VersioningConfig
from agent_harness.versioning.map_content import MapContentTracker


class _VoxelMap:
    def __init__(self, n: int, fill_state: int = 0) -> None:
        self.state = np.full(n, fill_state, dtype=np.uint8)
        self.dirs = np.zeros(n, dtype=np.uint32)
        self.done = np.zeros(n, dtype=np.uint8)
        self.n_surface = 0
        self.n_done = 0
        self.n_free = n
        self.n_frames = 0


class _TargetEnv:
    def __init__(self, n: int = 64) -> None:
        self.target = _VoxelMap(n)
        self.env = _VoxelMap(n)


def _config(**overrides) -> VersioningConfig:
    base = dict(enabled=True, map_content=True)
    base.update(overrides)
    return VersioningConfig.from_mapping(base)


def _tracker(n: int = 64, **overrides):
    env = _TargetEnv(n)
    tracker = MapContentTracker(_config(**overrides), record_indices=bool(overrides.pop("record_indices", True)))
    tracker.attach(env)
    return env, tracker


class DisabledTests(unittest.TestCase):
    def test_master_off_disables_every_feature(self) -> None:
        cfg = VersioningConfig.from_mapping({"enabled": False, "map_content": True})
        self.assertFalse(cfg.feature("map_content"))
        self.assertFalse(cfg.feature("evidence_version"))

    def test_feature_off(self) -> None:
        cfg = VersioningConfig.from_mapping({"enabled": True, "map_content": False})
        self.assertFalse(cfg.feature("map_content"))


class MapContentVersionTests(unittest.TestCase):
    def test_a1_single_target_voxel_bumps_map_only(self) -> None:
        env, tracker = _tracker()
        env.target.state[3] = 2
        staged = tracker.probe(env)
        self.assertTrue(staged.target_changed)
        self.assertFalse(staged.env_changed)
        committed = tracker.commit(staged)
        self.assertEqual(committed.map_content_version, 1)
        self.assertEqual(committed.env_content_version, 0)
        self.assertEqual(staged.target_counts.get("state"), 1)
        indices = tracker.changed_indices()
        self.assertEqual(indices["target"]["state"].tolist(), [3])

    def test_a2_multi_voxel_change_bumps_once(self) -> None:
        env, tracker = _tracker()
        env.target.state[[1, 2, 3]] = 2
        env.target.dirs[[5, 6]] = 9
        staged = tracker.probe(env)
        self.assertEqual(staged.target_counts["state"], 3)
        self.assertEqual(staged.target_counts["dirs"], 2)
        tracker.commit(staged)
        self.assertEqual(tracker.map_content_version, 1)

    def test_a3_dirs_only_bumps(self) -> None:
        env, tracker = _tracker()
        env.target.dirs[7] = 4
        staged = tracker.probe(env)
        self.assertTrue(staged.target_changed)
        tracker.commit(staged)
        self.assertEqual(tracker.map_content_version, 1)
        self.assertEqual(staged.target_counts.get("dirs"), 1)

    def test_a4_done_only_bumps(self) -> None:
        env, tracker = _tracker()
        env.target.done[9] = 1
        staged = tracker.probe(env)
        tracker.commit(staged)
        self.assertEqual(tracker.map_content_version, 1)

    def test_a5_same_content_counters_do_not_bump(self) -> None:
        env, tracker = _tracker()
        env.target.n_frames += 1
        env.target.n_surface += 10
        staged = tracker.probe(env)
        self.assertFalse(staged.target_changed)
        tracker.commit(staged)
        self.assertEqual(tracker.map_content_version, 0)

    def test_a6_content_changed_without_counter_bumps(self) -> None:
        # Quality gate off: the map is written even when the frame is rejected
        # downstream; content version must follow the arrays, not the counter.
        env, tracker = _tracker()
        env.target.state[11] = 1
        staged = tracker.probe(env)
        tracker.commit(staged)
        self.assertEqual(tracker.map_content_version, 1)
        self.assertEqual(env.target.n_frames, 0)

    def test_a7_no_change_no_bump(self) -> None:
        env, tracker = _tracker()
        staged = tracker.probe(env)
        committed = tracker.commit(staged)
        self.assertEqual(committed.map_content_version, 0)
        self.assertEqual(committed.env_content_version, 0)

    def test_a8_resume_restores_versions_and_baseline(self) -> None:
        env, tracker = _tracker()
        env.target.state[1] = 1
        tracker.probe(env)
        tracker.commit()
        self.assertEqual(tracker.map_content_version, 1)

        env2 = _TargetEnv(64)
        resumed = MapContentTracker(_config(), record_indices=True)
        resumed.reset_versions(map_content_version=7, env_content_version=3)
        resumed.attach(env2)
        staged = resumed.probe(env2)
        self.assertFalse(staged.target_changed)
        self.assertEqual(resumed.map_content_version, 7)
        env2.target.state[2] = 1
        staged = resumed.probe(env2)
        self.assertTrue(staged.target_changed)
        resumed.commit(staged)
        self.assertEqual(resumed.map_content_version, 8)

    def test_a9_env_only_bumps_env(self) -> None:
        env, tracker = _tracker()
        env.env.state[4] = 3
        staged = tracker.probe(env)
        self.assertTrue(staged.env_changed)
        self.assertFalse(staged.target_changed)
        tracker.commit(staged)
        self.assertEqual(tracker.map_content_version, 0)
        self.assertEqual(tracker.env_content_version, 1)

    def test_a10_commit_failure_leaves_state_untouched(self) -> None:
        env, tracker = _tracker()
        env.target.state[0] = 2
        staged = tracker.probe(env)

        original = np.array

        def boom(*args, **kwargs):
            raise MemoryError("injected")

        import agent_harness.versioning.map_content as module

        module.np.array = boom  # type: ignore[assignment]
        try:
            with self.assertRaises(MemoryError):
                tracker.commit(staged)
        finally:
            module.np.array = original  # type: ignore[assignment]

        self.assertEqual(tracker.map_content_version, 0)
        self.assertEqual(tracker.commit_count, 0)
        # Baseline unchanged: the next probe still reports the change.
        staged2 = tracker.probe(env)
        self.assertTrue(staged2.target_changed)
        tracker.commit(staged2)
        self.assertEqual(tracker.map_content_version, 1)

    def test_a11_indices_optional(self) -> None:
        env = _TargetEnv(64)
        tracker = MapContentTracker(_config(), record_indices=False)
        tracker.attach(env)
        env.target.state[5] = 1
        staged = tracker.probe(env)
        self.assertFalse(staged.indices_available)
        self.assertEqual(staged.target_indices, ())
        tracker.commit(staged)
        self.assertEqual(tracker.map_content_version, 1)
        self.assertEqual(tracker.changed_indices(), {})

    def test_a12_indices_recorded_when_enabled(self) -> None:
        env, tracker = _tracker(record_indices=True)
        env.target.state[[10, 20]] = 1
        staged = tracker.probe(env)
        self.assertTrue(staged.indices_available)
        self.assertEqual(sorted(staged.target_indices), [10, 20])
        tracker.commit(staged)
        self.assertEqual(sorted(tracker.changed_indices()["target"]["state"].tolist()), [10, 20])

    def test_duplicate_probe_keeps_latest(self) -> None:
        env, tracker = _tracker()
        env.target.state[1] = 1
        first = tracker.probe(env)
        env.target.state[2] = 1
        second = tracker.probe(env)
        self.assertNotEqual(first, second)
        tracker.commit(second)
        self.assertEqual(tracker.map_content_version, 1)
        # No second bump for the first probe.
        self.assertEqual(tracker.commit_count, 1)


if __name__ == "__main__":
    unittest.main()
