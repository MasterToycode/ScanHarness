"""Batch 2A M2-E: environment map persistence (checkpoint + delta + recovery)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.versioning import EnvironmentMapStore, EnvironmentStoreError, occupancy_summary


class FakeEnvMap:
    def __init__(self, dims=(2, 2, 2), res=0.25, lo=(0.0, 0.0, 0.0)) -> None:
        self.dims = tuple(int(x) for x in dims)
        n = int(np.prod(self.dims))
        self.state = np.zeros(n, dtype=np.uint8)
        self.dirs = np.zeros(n, dtype=np.uint32)
        self.done = np.zeros(n, dtype=np.uint8)
        self.res = float(res)
        self.lo = tuple(float(x) for x in lo)
        self.n_frames = 0

    def snapshot_arrays(self):
        return {name: np.array(getattr(self, name), copy=True) for name in ("state", "dirs", "done")}


class TestEnvironmentStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = EnvironmentMapStore(self.root, episode_id="ep1", checkpoint_every=5)
        self.env = FakeEnvMap()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _save_versions(self, count: int) -> list[FakeEnvMap]:
        snapshots = [self.env.snapshot_arrays()]
        self.store.save(self.env, version=0)
        for version in range(1, count):
            # one state change and one dirs/done change per version
            self.env.state[version % 8] = 1
            self.env.dirs[version % 8] = version
            self.env.done[version % 8] = 1
            self.store.save(self.env, version=version)
            snapshots.append(self.env.snapshot_arrays())
        return snapshots

    def test_checkpoint_and_delta_roundtrip(self) -> None:
        snapshots = self._save_versions(6)  # v0, v1..v4 deltas, v5 checkpoint
        records = self.store.records()
        self.assertEqual([record.version for record in records], list(range(6)))
        self.assertTrue(records[0].checkpoint)
        self.assertFalse(records[1].checkpoint)
        self.assertTrue(records[5].checkpoint)
        for version, expected in enumerate(snapshots):
            loaded = self.store.load(version)
            for name in ("state", "dirs", "done"):
                np.testing.assert_array_equal(loaded["arrays"][name], expected[name], err_msg=f"v{version} {name}")

    def test_restore_latest(self) -> None:
        self._save_versions(4)
        payload = self.store.restore_latest()
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["version"], 3)
        np.testing.assert_array_equal(payload["arrays"]["dirs"], self.env.dirs)

    def test_verify_clean(self) -> None:
        self._save_versions(4)
        self.assertEqual(self.store.verify(), [])
        self.assertEqual(self.store.latest_version(), 3)

    def test_duplicate_version_rejected(self) -> None:
        self.store.save(self.env, version=0)
        with self.assertRaises(FileExistsError):
            self.store.save(self.env, version=0)

    def test_missing_parent_rejected(self) -> None:
        with self.assertRaises(EnvironmentStoreError):
            self.store.save(self.env, version=3)

    def test_corrupt_delta_detected_on_load(self) -> None:
        self._save_versions(3)
        delta_path = self.root / "ep1" / "environment" / "env_d000002.npz"
        self.assertTrue(delta_path.exists())
        with np.load(delta_path, allow_pickle=False) as archive:
            payload = {key: np.array(archive[key]) for key in archive.files}
        payload["state_val"] = payload["state_val"].copy()
        if payload["state_val"].size:
            payload["state_val"][0] = 2
        np.savez(delta_path, **payload)
        with self.assertRaises(EnvironmentStoreError):
            self.store.load(2)

    def test_episode_isolation(self) -> None:
        self.store.save(self.env, version=0)
        other = EnvironmentMapStore(self.root, episode_id="ep2")
        self.assertIsNone(other.latest_version())
        with self.assertRaises(KeyError):
            other.load(0)

    def test_index_corruption_is_quarantined(self) -> None:
        self.store.save(self.env, version=0)
        (self.root / "ep1" / "environment" / "index.json").write_text("{bad", encoding="utf-8")
        with self.assertRaises(EnvironmentStoreError):
            self.store.load_index()
        self.assertIsNotNone(self.store.quarantine_note)
        self.assertTrue(Path(self.store.quarantine_note).exists())

    def test_occupancy_summary(self) -> None:
        self.env.state[:] = 0
        self.env.state[0:2] = 1
        self.env.state[2:4] = 2
        summary = occupancy_summary(self.env)
        self.assertEqual(summary["occupied_voxels"], 2)
        self.assertEqual(summary["unknown_voxels"], 2)
        self.assertEqual(summary["free_voxels"], 4)


if __name__ == "__main__":
    unittest.main()
