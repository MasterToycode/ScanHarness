"""M4-2.2A map store: checkpoints, deltas, replay and tamper detection.

The tests target the failure modes that would silently corrupt a recorded
episode: a delta that does not replay to the original map, a replayed map that
differs by one voxel, a version overwritten in place, a data file edited behind
the index, an index that cannot be parsed, and a record path that points outside
the episode root.

Run with the project interpreter (no Isaac, no pytest)::

    D:\\isaac\\sim62\\Scripts\\python.exe -m unittest tests.test_m4_2_2a_map_store -v
"""

from __future__ import annotations

import copy
import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from agent_harness.recording.ids import episode_tag
from agent_harness.recording.map_store import (
    ENVIRONMENT_KIND,
    MAP_STORE_SCHEMA_VERSION,
    TARGET_KIND,
    EpisodeMapStore,
    MapVersionRecord,
)
from m2b.mapping.voxel_map import MapSpec, VoxelMap

EPISODE = "ep_20261119_001122_deadbeef"


class TargetRig:
    """Minimal stand-in for ``VoxelMap`` with the same public attributes."""

    def __init__(self, dims=(4, 3, 2), res=0.5, seed=0) -> None:
        self.dims = np.asarray(dims, dtype=np.int64)
        self.n = int(np.prod(self.dims))
        self.res = float(res)
        self.lo = np.array([-0.5, -1.0, 0.0], dtype=np.float64)
        rng = np.random.default_rng(seed)
        self.state = rng.integers(0, 3, self.n).astype(np.uint8)
        self.dirs = rng.integers(0, 1 << 26, self.n).astype(np.uint32)
        self.done = rng.integers(0, 2, self.n).astype(np.uint8)
        self.spec = MapSpec(res=self.res, pad=0.0)

    def copy(self) -> "TargetRig":
        return copy.deepcopy(self)


def mutate_target(rig: TargetRig, *, seed: int, count: int = 3) -> np.ndarray:
    """Change ``count`` voxels so state, dirs and done all differ."""

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(rig.n, size=count, replace=False))
    rig.state[idx] = (rig.state[idx] + np.uint8(1)) % np.uint8(3)
    rig.dirs[idx] = rng.integers(0, 1 << 26, size=count, dtype=np.uint32)
    rig.done[idx] = rig.done[idx] ^ np.uint8(1)
    return idx


def changed_voxels(before: TargetRig, after: TargetRig) -> int:
    mask = (before.state != after.state) | (before.dirs != after.dirs) | (before.done != after.done)
    return int(np.count_nonzero(mask))


def assert_rig_equal(test: unittest.TestCase, payload: dict, rig: TargetRig) -> None:
    np.testing.assert_array_equal(payload["state"], rig.state)
    np.testing.assert_array_equal(payload["dirs"], rig.dirs)
    np.testing.assert_array_equal(payload["done"], rig.done)
    np.testing.assert_array_equal(payload["lo"], rig.lo)
    np.testing.assert_array_equal(payload["dims"], rig.dims)
    test.assertAlmostEqual(float(payload["res"]), rig.res, places=6)


class EpisodeMapStoreTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "episode"
        self.store = EpisodeMapStore(self.root, EPISODE)

    # ---------------------------------------------------------- checkpoints
    def test_checkpoint_record_and_arrays_roundtrip(self) -> None:
        rig = TargetRig()
        record = self.store.save_target(rig, version=0)

        self.assertIsInstance(record, MapVersionRecord)
        self.assertEqual(record.kind, TARGET_KIND)
        self.assertEqual(record.episode_id, EPISODE)
        self.assertEqual(record.version, 0)
        self.assertIsNone(record.parent_version)
        self.assertTrue(record.checkpoint)
        self.assertIsNone(record.n_changed)
        self.assertEqual(record.n_voxels, rig.n)
        self.assertEqual(record.coordinate_frame, "world")
        self.assertAlmostEqual(record.voxel_resolution_m, 0.5)
        self.assertGreater(record.size_bytes, 0)
        self.assertFalse(Path(record.file).is_absolute())
        self.assertRegex(record.created_utc, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

        payload = self.store.load_target(0)
        self.assertEqual(payload["record"].content_hash, record.content_hash)
        self.assertEqual(payload["kind"], TARGET_KIND)
        self.assertEqual(payload["version"], 0)
        self.assertEqual(payload["state"].dtype, np.uint8)
        self.assertEqual(payload["dirs"].dtype, np.uint32)
        self.assertEqual(payload["done"].dtype, np.uint8)
        self.assertTrue(np.issubdtype(payload["dims"].dtype, np.integer))
        assert_rig_equal(self, payload, rig)

    def test_index_layout_and_spec_are_written(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        self.assertEqual(
            self.store.directory,
            (self.root / "maps" / episode_tag(EPISODE)).resolve(),
        )
        index = self.store.index()
        self.assertEqual(index["schema_version"], MAP_STORE_SCHEMA_VERSION)
        self.assertEqual(index["episode_id"], EPISODE)
        self.assertEqual(len(index["records"]), 1)
        entry = index["records"][0]
        self.assertNotIn("ground_truth", json.dumps(index).lower())
        self.assertEqual(entry["spec"]["res"], rig.spec.res)
        self.assertEqual(entry["spec"]["min_dirs"], rig.spec.min_dirs)
        self.assertEqual(entry["spec"]["min_angle_deg"], rig.spec.min_angle_deg)
        self.assertEqual(self.store.load_target(0)["spec"]["min_dirs"], rig.spec.min_dirs)

    def test_index_contains_only_relative_paths(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        text = self.store.index_path.read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), text)
        entry = self.store.index()["records"][0]
        self.assertTrue(entry["file"].startswith("maps/"))
        self.assertFalse(Path(entry["file"]).is_absolute())

    def test_index_snapshot_is_detached(self) -> None:
        self.store.save_target(TargetRig(), version=0)
        snapshot = self.store.index()
        snapshot["records"].clear()
        self.assertEqual(len(self.store.index()["records"]), 1)

    # ---------------------------------------------------------------- deltas
    def test_delta_stores_only_changed_voxels(self) -> None:
        rig = TargetRig()
        base = rig.copy()
        record0 = self.store.save_target(rig, version=0)
        mutate_target(rig, seed=7, count=4)
        expected = changed_voxels(base, rig)
        record1 = self.store.save_target(rig, version=1)

        self.assertFalse(record1.checkpoint)
        self.assertEqual(record1.parent_version, 0)
        self.assertEqual(record1.n_changed, expected)
        self.assertEqual(record1.n_changed, 4)
        self.assertEqual(record1.voxel_resolution_m, record0.voxel_resolution_m)

        with np.load(self.root / record1.file) as archive:
            self.assertEqual(
                int(archive["state_idx"].size),
                int(np.count_nonzero(base.state != rig.state)),
            )
            self.assertEqual(
                int(archive["dirs_idx"].size),
                int(np.count_nonzero(base.dirs != rig.dirs)),
            )
            self.assertEqual(
                int(archive["done_idx"].size),
                int(np.count_nonzero(base.done != rig.done)),
            )
            self.assertNotIn("state", archive.files)  # no full arrays in a delta

        assert_rig_equal(self, self.store.load_target(1), rig)
        assert_rig_equal(self, self.store.load_target(0), base)

    def test_multi_version_chain_replays_exactly(self) -> None:
        store = EpisodeMapStore(self.root, "ep_chain", checkpoint_every=4)
        rig = TargetRig()
        snapshots = {0: rig.copy()}
        records = [store.save_target(rig, version=0)]
        for version in range(1, 10):
            mutate_target(rig, seed=100 + version, count=3)
            snapshots[version] = rig.copy()
            records.append(store.save_target(rig, version=version))

        self.assertEqual(store.versions(TARGET_KIND), tuple(range(10)))
        self.assertEqual(store.latest_version(TARGET_KIND), 9)
        self.assertEqual([record.checkpoint for record in records], [v % 4 == 0 for v in range(10)])
        for version in range(10):
            payload = store.load_target(version)
            self.assertEqual(payload["record"].version, version)
            assert_rig_equal(self, payload, snapshots[version])

    def test_force_checkpoint_writes_full_map(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        mutate_target(rig, seed=3, count=2)
        record = self.store.save_target(rig, version=1, force_checkpoint=True)
        self.assertTrue(record.checkpoint)
        self.assertIsNone(record.n_changed)
        assert_rig_equal(self, self.store.load_target(1), rig)

    def test_delta_max_versions_forces_periodic_checkpoint(self) -> None:
        store = EpisodeMapStore(
            self.root, "ep_dmax", checkpoint_every=1000, delta_max_versions=2
        )
        rig = TargetRig()
        flags = []
        for version in range(6):
            if version:
                mutate_target(rig, seed=version, count=2)
            flags.append(store.save_target(rig, version=version).checkpoint)
        self.assertEqual(flags, [True, False, False, True, False, False])
        self.assertEqual(store.verify(), [])

    def test_missing_declared_parent_forces_checkpoint(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        mutate_target(rig, seed=5, count=2)
        record = self.store.save_target(rig, version=6, parent_version=5)
        self.assertTrue(record.checkpoint)
        self.assertEqual(record.parent_version, 5)  # declared provenance kept
        assert_rig_equal(self, self.store.load_target(6), rig)
        self.assertEqual(self.store.verify(), [])

    def test_declared_parent_that_is_not_the_tip_forces_checkpoint(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        mutate_target(rig, seed=6, count=2)
        delta = self.store.save_target(rig, version=1)
        self.assertFalse(delta.checkpoint)
        mutate_target(rig, seed=7, count=2)
        record = self.store.save_target(rig, version=2, parent_version=0)
        self.assertTrue(record.checkpoint)
        assert_rig_equal(self, self.store.load_target(2), rig)
        self.assertEqual(self.store.verify(), [])

    # ------------------------------------------------------- write discipline
    def test_duplicate_version_raises_file_exists(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        with self.assertRaises(FileExistsError):
            self.store.save_target(rig, version=0)

    def test_version_must_increase(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        self.store.save_target(rig, version=2)
        with self.assertRaises(ValueError):
            self.store.save_target(rig, version=1)

    def test_invalid_versions_rejected(self) -> None:
        rig = TargetRig()
        with self.assertRaises(ValueError):
            self.store.save_target(rig, version=-1)
        with self.assertRaises(TypeError):
            self.store.save_target(rig, version=True)
        self.store.save_target(rig, version=2)
        with self.assertRaises(ValueError):
            self.store.save_target(rig, version=3, parent_version=3)

    def test_constructor_rejects_bad_settings(self) -> None:
        with self.assertRaises(ValueError):
            EpisodeMapStore(self.root, "  ")
        with self.assertRaises(ValueError):
            EpisodeMapStore(self.root, "ep_bad", checkpoint_every=0)
        with self.assertRaises(ValueError):
            EpisodeMapStore(self.root, "ep_bad", delta_max_versions=0)
        with self.assertRaises(ValueError):
            EpisodeMapStore(self.root, "ep_bad", coordinate_frame="")

    def test_inconsistent_target_geometry_rejected(self) -> None:
        rig = TargetRig()
        rig.dims = np.array([4, 3, 3])
        with self.assertRaises(ValueError):
            self.store.save_target(rig, version=0)
        rig = TargetRig()
        rig.res = 0.0
        with self.assertRaises(ValueError):
            self.store.save_target(rig, version=0)
        rig = TargetRig()
        rig.done = rig.done[:-1]
        with self.assertRaises(ValueError):
            self.store.save_target(rig, version=0)

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.versions("nope")
        with self.assertRaises(ValueError):
            self.store.latest_version("nope")
        with self.assertRaises(ValueError):
            self.store.get_record("nope", 0)

    def test_unknown_version_raises_key_error(self) -> None:
        self.store.save_target(TargetRig(), version=0)
        with self.assertRaises(KeyError):
            self.store.load_target(99)

    # ------------------------------------------------------------ corruption
    def test_tampered_relative_path_cannot_escape_root(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        payload = json.loads(self.store.index_path.read_text(encoding="utf-8"))
        payload["records"][0]["file"] = "../../../escape.npz"
        self.store.index_path.write_text(json.dumps(payload), encoding="utf-8")

        fresh = EpisodeMapStore(self.root, EPISODE)
        with self.assertRaises(ValueError):
            fresh.load_target(0)
        problems = fresh.verify()
        self.assertTrue(any("escape" in problem.lower() for problem in problems), problems)

    def test_edited_voxels_fail_the_content_hash(self) -> None:
        rig = TargetRig()
        record = self.store.save_target(rig, version=0)
        path = self.root / record.file
        with np.load(path) as data:
            archive = {key: data[key].copy() for key in data.files}
        archive["state"][0] = np.uint8((int(archive["state"][0]) + 1) % 3)
        np.savez_compressed(path, **archive)

        with self.assertRaises(ValueError):
            self.store.load_target(0)
        problems = self.store.verify()
        self.assertTrue(any("hash" in problem for problem in problems), problems)

    def test_truncated_data_file_is_reported(self) -> None:
        rig = TargetRig()
        record = self.store.save_target(rig, version=0)
        (self.root / record.file).write_bytes(b"")
        with self.assertRaises(ValueError):
            self.store.load_target(0)
        self.assertTrue(self.store.verify())

    def test_deleted_delta_breaks_replay(self) -> None:
        store = EpisodeMapStore(self.root, "ep_gap", checkpoint_every=1000)
        rig = TargetRig()
        store.save_target(rig, version=0)
        mutate_target(rig, seed=1, count=2)
        record1 = store.save_target(rig, version=1)
        mutate_target(rig, seed=2, count=2)
        store.save_target(rig, version=2)
        self.assertFalse(record1.checkpoint)

        (self.root / record1.file).unlink()
        with self.assertRaises(FileNotFoundError):
            store.load_target(2)
        problems = store.verify()
        self.assertTrue(any("v1" in problem for problem in problems), problems)

    def test_missing_base_checkpoint_is_reported(self) -> None:
        store = EpisodeMapStore(self.root, "ep_nobase", checkpoint_every=1000)
        rig = TargetRig()
        store.save_target(rig, version=0)
        mutate_target(rig, seed=1, count=2)
        store.save_target(rig, version=1)

        payload = json.loads(store.index_path.read_text(encoding="utf-8"))
        payload["records"] = [entry for entry in payload["records"] if entry["version"] != 0]
        store.index_path.write_text(json.dumps(payload), encoding="utf-8")

        fresh = EpisodeMapStore(self.root, "ep_nobase")
        with self.assertRaises(ValueError):
            fresh.load_target(1)
        problems = fresh.verify()
        self.assertTrue(
            any(("v0" in problem) or ("checkpoint" in problem) for problem in problems),
            problems,
        )

    def test_corrupt_index_is_quarantined_and_store_recovers(self) -> None:
        rig = TargetRig()
        self.store.save_target(rig, version=0)
        self.store.index_path.write_text("{ this is not json", encoding="utf-8")

        fresh = EpisodeMapStore(self.root, EPISODE)
        self.assertEqual(fresh.index()["records"], [])
        corrupt = list(fresh.index_path.parent.glob("index.json.corrupt-*"))
        self.assertEqual(len(corrupt), 1)
        # The orphan data file still exists, so reusing its version must fail
        # instead of silently overwriting it.
        with self.assertRaises(FileExistsError):
            fresh.save_target(rig, version=0)
        record = fresh.save_target(rig, version=1)
        self.assertTrue(record.checkpoint)
        self.assertEqual(fresh.versions(TARGET_KIND), (1,))
        assert_rig_equal(self, fresh.load_target(1), rig)

    def test_verify_clean_chain_has_no_problems(self) -> None:
        store = EpisodeMapStore(self.root, "ep_clean", checkpoint_every=3)
        rig = TargetRig()
        for version in range(7):
            if version:
                mutate_target(rig, seed=version, count=2)
            store.save_target(rig, version=version)
        self.assertEqual(store.verify(), [])

    # -------------------------------------------------------------- large map
    def test_large_map_delta_is_much_smaller_than_full(self) -> None:
        store = EpisodeMapStore(self.root, "ep_large", checkpoint_every=1000)
        rig = TargetRig(dims=(60, 40, 30), res=0.02, seed=11)
        self.assertEqual(rig.n, 72_000)
        started = time.perf_counter()
        record0 = store.save_target(rig, version=0)
        mutate_target(rig, seed=12, count=50)
        record1 = store.save_target(rig, version=1)
        payload = store.load_target(1)
        elapsed = time.perf_counter() - started

        self.assertTrue(record0.checkpoint)
        self.assertFalse(record1.checkpoint)
        self.assertEqual(record1.n_changed, 50)
        self.assertLess(record1.size_bytes * 5, record0.size_bytes)
        np.testing.assert_array_equal(payload["state"], rig.state)
        np.testing.assert_array_equal(payload["dirs"], rig.dirs)
        # 60x40x30 must not be a multi-second operation on any machine.
        self.assertLess(elapsed, 10.0)

    # ------------------------------------------------------------- real map
    def test_real_voxel_map_roundtrip(self) -> None:
        spec = MapSpec(res=0.1, pad=0.0, near=0.02, free_stride=2, n_free_samples=4)
        vox = VoxelMap(spec, bounds=((-0.5, -0.5, 0.0), (0.5, 0.5, 1.0)))
        depth = np.full((8, 8), 0.8, dtype=np.float64)
        intrinsics = np.array(
            [[10.0, 0.0, 3.5], [0.0, 10.0, 3.5], [0.0, 0.0, 1.0]]
        )
        vox.update(depth, np.eye(4), intrinsics)
        self.assertGreater(vox.n_surface, 0)
        self.assertGreater(vox.n_free, 0)

        store = EpisodeMapStore(self.root, "ep_real_voxel")
        store.save_target(vox, version=0)
        payload = store.load_target(0)
        np.testing.assert_array_equal(payload["state"], vox.state)
        np.testing.assert_array_equal(payload["dirs"], vox.dirs)
        np.testing.assert_array_equal(payload["done"], vox.done)
        np.testing.assert_array_equal(payload["dims"], vox.dims)
        np.testing.assert_array_equal(payload["lo"], vox.lo)
        self.assertAlmostEqual(float(payload["res"]), vox.res, places=6)
        self.assertEqual(payload["spec"]["near"], spec.near)

        camera = np.eye(4)
        camera[0, 3] = 0.15
        vox.update(depth, camera, intrinsics)
        store.save_target(vox, version=1)
        record1 = store.get_record(TARGET_KIND, 1)
        self.assertFalse(record1.checkpoint)
        np.testing.assert_array_equal(store.load_target(1)["dirs"], vox.dirs)
        np.testing.assert_array_equal(store.load_target(0)["state"], payload["state"])
        self.assertEqual(store.verify(), [])


class EpisodeMapStoreEnvironmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "episode"
        self.dims = (3, 2, 2)
        self.res = 0.25
        self.store = EpisodeMapStore(self.root, "ep_environment")

    def test_environment_roundtrip_tristate_and_delta(self) -> None:
        occupancy = np.array([0, 1, 2, 0, 1, 1, 2, 2, 0, 1, 0, 2], dtype=np.uint8)
        record0 = self.store.save_environment(
            occupancy, version=0, dims=self.dims, res=self.res
        )
        self.assertEqual(record0.kind, ENVIRONMENT_KIND)
        self.assertTrue(record0.checkpoint)
        self.assertIsNone(record0.n_changed)
        self.assertEqual(record0.n_voxels, 12)
        self.assertAlmostEqual(record0.voxel_resolution_m, 0.25)
        self.assertIsNone(self.store.load_environment(0)["spec"])
        np.testing.assert_array_equal(
            self.store.load_environment(0)["occupancy"], occupancy
        )

        changed = occupancy.copy()
        changed[[0, 5, 11]] = np.array([2, 0, 1], dtype=np.uint8)
        record1 = self.store.save_environment(
            changed, version=1, dims=self.dims, res=self.res
        )
        self.assertFalse(record1.checkpoint)
        self.assertEqual(record1.parent_version, 0)
        self.assertEqual(record1.n_changed, 3)
        payload = self.store.load_environment(1)
        np.testing.assert_array_equal(payload["occupancy"], changed)
        np.testing.assert_array_equal(payload["dims"], np.asarray(self.dims, np.int32))
        self.assertAlmostEqual(float(payload["res"]), 0.25)
        np.testing.assert_array_equal(
            self.store.load_environment(0)["occupancy"], occupancy
        )

    def test_environment_accepts_bool_and_shaped_input(self) -> None:
        bool_store = EpisodeMapStore(self.root, "ep_env_bool")
        mask = np.array(
            [
                [[True, False], [False, True]],
                [[False, True], [True, False]],
                [[True, True], [False, False]],
            ]
        )
        bool_store.save_environment(mask, version=0, dims=self.dims, res=self.res)
        np.testing.assert_array_equal(
            bool_store.load_environment(0)["occupancy"],
            mask.reshape(-1).astype(np.uint8),
        )

        shaped = np.arange(12, dtype=np.uint8).reshape(self.dims) % 3
        record = self.store.save_environment(
            shaped, version=0, dims=self.dims, res=self.res, coordinate_frame="base"
        )
        self.assertEqual(record.coordinate_frame, "base")
        payload = self.store.load_environment(0)
        self.assertEqual(payload["coordinate_frame"], "base")
        np.testing.assert_array_equal(payload["occupancy"], shaped.reshape(-1))

    def test_environment_delta_with_no_changes_is_empty(self) -> None:
        occupancy = np.array([0, 1, 2, 0, 1, 1, 2, 2, 0, 1, 0, 2], dtype=np.uint8)
        record0 = self.store.save_environment(
            occupancy, version=0, dims=self.dims, res=self.res
        )
        record1 = self.store.save_environment(
            occupancy, version=1, dims=self.dims, res=self.res
        )
        self.assertFalse(record1.checkpoint)
        self.assertEqual(record1.n_changed, 0)
        np.testing.assert_array_equal(
            self.store.load_environment(1)["occupancy"], occupancy
        )
        self.assertEqual(self.store.verify(), [])

    def test_environment_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save_environment(
                np.array([0, 1, 3], dtype=np.uint8), version=0, dims=(3, 1, 1), res=0.1
            )
        with self.assertRaises(ValueError):
            self.store.save_environment(
                np.zeros(5, dtype=np.uint8), version=0, dims=self.dims, res=0.25
            )
        with self.assertRaises(TypeError):
            self.store.save_environment(
                np.zeros(12, dtype=np.float32), version=0, dims=self.dims, res=0.25
            )
        with self.assertRaises(ValueError):
            self.store.save_environment(
                np.zeros(12, dtype=np.uint8), version=0, dims=self.dims, res=0.0
            )

    def test_target_and_environment_indices_stay_separate(self) -> None:
        target = TargetRig(dims=(2, 2, 2), res=0.5)
        self.store.save_target(target, version=0)
        occupancy = np.zeros(12, dtype=np.uint8)
        self.store.save_environment(occupancy, version=0, dims=self.dims, res=0.25)
        self.assertEqual(self.store.versions(TARGET_KIND), (0,))
        self.assertEqual(self.store.versions(ENVIRONMENT_KIND), (0,))
        self.assertEqual(len(self.store.index()["records"]), 2)
        self.assertEqual(self.store.verify(), [])


if __name__ == "__main__":
    unittest.main()
