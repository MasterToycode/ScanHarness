"""Tests for :mod:`agent_harness.world.env_map` (M3-2.2 environment layer).

No Isaac, no simulator, no ground truth: every fixture is a real
:class:`m2b.mapping.target_env.TargetEnvMap` on a small synthetic grid whose
voxel arrays are filled directly with NumPy (then recounted), so the tests
never need a depth image.

Coverage map (label -> test class):

(a) UNKNOWN is not free ............................. TestOccupancyAccounting
(b) occupied+free+unknown == n, unknown_fraction ..... TestOccupancyAccounting
(c) obstacle band / floor / elevated counts ......... TestObstacleBand
(d) zero surface -> bbox None, clearance None ....... TestEmptyEnvironment
(e) target clearance = nearest env->target distance .. TestTargetClearance
(f) npz round trip + env_version preserved .......... TestNpzRoundTrip
(g) deterministic key set, no extra keys ............ TestNpzRoundTrip
(h) tampered npz fails loudly (dims/fingerprint/...) . TestNpzTamper
(i) version starts at 0, monotone, no-change no-bump .. TestVersioning
(j) workspace_bounds / footprint passthrough ........ TestPassthrough
(k) res_override is display-only .................... TestPassthrough
(l) snapshot dict: JSON-safe, no abs path, no GT ...... TestSnapshotHygiene
(m) snapshot/export never mutate the maps ............ TestReadOnly
(n) summary shape .................................... TestSummary

Run::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest discover -s tests -p "test_m3_2_2_env_map.py" -t .
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.world.env_map import (
    NPZ_KEYS,
    OBSTACLE_Z_HI_M,
    OBSTACLE_Z_LO_M,
    EnvironmentMapAdapter,
)
from agent_harness.world.types import LAYER_ENVIRONMENT
from m2b.mapping.target_env import TargetEnvMap
from m2b.mapping.voxel_map import FREE, SURFACE, UNKNOWN, MapSpec

RES_M = 0.1
GRID_BOUNDS = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))


# --------------------------------------------------------------------------- helpers
def make_target_env(res: float = RES_M) -> TargetEnvMap:
    """A real two-map object on a synthetic grid (``pad=0`` keeps ``lo`` exact)."""
    return TargetEnvMap(MapSpec(res=res, pad=0.0), bounds=GRID_BOUNDS)


def flat_index(map_, ijk) -> int:
    dims = [int(v) for v in np.asarray(map_.dims).reshape(3)]
    i, j, k = (int(v) for v in ijk)
    return i * dims[1] * dims[2] + j * dims[2] + k


def voxel_centre(map_, ijk) -> np.ndarray:
    lo = np.asarray(map_.lo, dtype=np.float64).reshape(3)
    return lo + (np.asarray(ijk, dtype=np.float64) + 0.5) * float(map_.res)


def z_index(map_, z_m: float) -> int:
    lo_z = float(np.asarray(map_.lo).reshape(3)[2])
    return int(round((float(z_m) - lo_z) / float(map_.res) - 0.5))


def write_voxels(map_, entries) -> None:
    """``entries`` = iterable of ``(ijk, state_value, done_flag)``; recount after."""
    for ijk, state_value, done_flag in entries:
        flat = flat_index(map_, ijk)
        map_.state[flat] = state_value
        map_.done[flat] = 1 if done_flag else 0
    map_._recount()


def populated_adapter(**kwargs) -> tuple[TargetEnvMap, EnvironmentMapAdapter]:
    """Three env surfaces (floor / band / above band), two free voxels, one target voxel."""
    target_env = make_target_env()
    env = target_env.env
    write_voxels(
        env,
        [
            ((10, 10, z_index(env, -0.05)), SURFACE, False),
            ((10, 10, z_index(env, 0.45)), SURFACE, True),
            ((10, 10, z_index(env, 0.95)), SURFACE, False),
            ((12, 12, 12), FREE, False),
            ((13, 13, 13), FREE, False),
        ],
    )
    env.dirs[flat_index(env, (10, 10, z_index(env, 0.45)))] = 0b111
    env.n_frames = 4
    write_voxels(target_env.target, [((10, 10, z_index(env, 0.55)), SURFACE, False)])
    return target_env, EnvironmentMapAdapter(target_env, **kwargs)


def rewrite_npz(path: Path, *, drop=(), **changes) -> None:
    with np.load(path) as archive:
        data = {key: np.array(archive[key]) for key in archive.files}
    for key in drop:
        data.pop(key, None)
    data.update(changes)
    with path.open("wb") as handle:
        np.savez_compressed(handle, **data)


def _all_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _all_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _all_keys(item)


# ------------------------------------------------------------------- occupancy
class TestOccupancyAccounting(unittest.TestCase):
    def test_unknown_is_not_free(self):
        target_env = make_target_env()
        env = target_env.env
        write_voxels(
            env,
            [
                ((2, 3, 4), SURFACE, True),
                ((2, 3, 5), SURFACE, False),
                ((5, 5, 5), FREE, False),
                ((6, 6, 6), FREE, False),
                ((7, 7, 7), FREE, False),
            ],
        )
        snapshot = EnvironmentMapAdapter(target_env).snapshot()
        self.assertEqual(snapshot.occupied_voxels, 2)
        self.assertEqual(snapshot.free_voxels, 3)
        self.assertGreater(snapshot.unknown_voxels, 0)
        self.assertNotEqual(snapshot.free_voxels, snapshot.free_voxels + snapshot.unknown_voxels)
        self.assertEqual(snapshot.free_voxels, int(np.count_nonzero(env.state == FREE)))
        self.assertEqual(snapshot.occupied_voxels, int(np.count_nonzero(env.state == SURFACE)))

    def test_three_states_sum_to_voxel_count(self):
        target_env, adapter = populated_adapter()
        snapshot = adapter.snapshot()
        n_voxels = int(target_env.env.n)
        self.assertEqual(
            snapshot.occupied_voxels + snapshot.free_voxels + snapshot.unknown_voxels,
            n_voxels,
        )
        self.assertEqual(int(np.prod(snapshot.dims)), n_voxels)
        self.assertEqual(
            snapshot.unknown_voxels,
            int(np.count_nonzero(target_env.env.state == UNKNOWN)),
        )
        expected_fraction = snapshot.unknown_voxels / n_voxels
        self.assertAlmostEqual(snapshot.unknown_fraction, expected_fraction, places=12)
        self.assertGreaterEqual(snapshot.unknown_fraction, 0.0)
        self.assertLessEqual(snapshot.unknown_fraction, 1.0)

    def test_fully_unknown_map(self):
        snapshot = EnvironmentMapAdapter(make_target_env()).snapshot()
        self.assertEqual(snapshot.occupied_voxels, 0)
        self.assertEqual(snapshot.free_voxels, 0)
        self.assertEqual(snapshot.unknown_fraction, 1.0)


class TestObstacleBand(unittest.TestCase):
    def test_band_floor_and_elevated_counts(self):
        target_env = make_target_env()
        env = target_env.env
        k_floor = z_index(env, -0.05)
        k_mid = z_index(env, 0.45)
        k_high = z_index(env, 0.95)
        # Guard the fixture: the chosen centres must fall in distinct z regimes.
        self.assertLess(float(voxel_centre(env, (10, 10, k_floor))[2]), OBSTACLE_Z_LO_M)
        mid_z = float(voxel_centre(env, (10, 10, k_mid))[2])
        self.assertGreaterEqual(mid_z, OBSTACLE_Z_LO_M)
        self.assertLessEqual(mid_z, OBSTACLE_Z_HI_M)
        self.assertGreater(float(voxel_centre(env, (10, 10, k_high))[2]), OBSTACLE_Z_HI_M)

        adapter = populated_adapter()[1]
        snapshot = adapter.snapshot()
        self.assertEqual(snapshot.obstacle_count, 1)
        self.assertEqual(snapshot.floor_voxels, 1)
        self.assertEqual(snapshot.elevated_voxels, 2)
        self.assertEqual(snapshot.floor_voxels + snapshot.elevated_voxels, snapshot.occupied_voxels)
        self.assertEqual(snapshot.obstacle_z_lo_m, OBSTACLE_Z_LO_M)
        self.assertEqual(snapshot.obstacle_z_hi_m, OBSTACLE_Z_HI_M)

        centre = voxel_centre(env, (10, 10, k_mid))
        for index in range(3):
            self.assertAlmostEqual(snapshot.obstacle_bbox_lo_m[index], float(centre[index]), places=9)
            self.assertAlmostEqual(snapshot.obstacle_bbox_hi_m[index], float(centre[index]), places=9)
        self.assertFalse(snapshot.support_objects_identified)


class TestEmptyEnvironment(unittest.TestCase):
    def test_no_surface_means_no_bbox_and_no_clearance(self):
        empty = EnvironmentMapAdapter(make_target_env())
        snapshot = empty.snapshot()
        self.assertEqual(snapshot.obstacle_count, 0)
        self.assertIsNone(snapshot.obstacle_bbox_lo_m)
        self.assertIsNone(snapshot.obstacle_bbox_hi_m)
        self.assertEqual(snapshot.floor_voxels, 0)
        self.assertEqual(snapshot.elevated_voxels, 0)
        self.assertIsNone(snapshot.target_clearance_m)


class TestTargetClearance(unittest.TestCase):
    def test_clearance_is_nearest_env_surface_distance(self):
        target_env = make_target_env()
        env = target_env.env
        env_ijk = (5, 5, 14)
        far_target_ijk = (5, 9, 14)
        near_target_ijk = (5, 5, 15)
        write_voxels(env, [(env_ijk, SURFACE, False)])
        write_voxels(
            target_env.target,
            [(far_target_ijk, SURFACE, False), (near_target_ijk, SURFACE, False)],
        )
        snapshot = EnvironmentMapAdapter(target_env).snapshot()
        expected = float(
            np.linalg.norm(voxel_centre(env, env_ijk) - voxel_centre(target_env.target, near_target_ijk))
        )
        self.assertAlmostEqual(snapshot.target_clearance_m, expected, places=12)

    def test_clearance_is_none_without_target_surface(self):
        target_env = make_target_env()
        write_voxels(target_env.env, [((5, 5, 5), SURFACE, False)])
        self.assertIsNone(EnvironmentMapAdapter(target_env).snapshot().target_clearance_m)


# -------------------------------------------------------------------- npz io
class TestNpzRoundTrip(unittest.TestCase):
    def test_arrays_and_version_survive_a_round_trip(self):
        _target_env, adapter = populated_adapter()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "env.npz"
            written = adapter.export_npz(path)
            self.assertEqual(written, str(path))
            self.assertTrue(path.exists())

            with np.load(path) as archive:
                self.assertEqual(sorted(archive.files), sorted(NPZ_KEYS))
                fingerprint = str(np.asarray(archive["fingerprint"]).reshape(-1)[0])
                self.assertEqual(len(fingerprint), 64)
                int(fingerprint, 16)  # hex digest
                self.assertEqual(int(np.asarray(archive["env_version"]).reshape(-1)[0]), adapter.version)

            restored = EnvironmentMapAdapter.restore_npz(path)
            for key in ("state", "dirs", "done"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(restored.env, key)),
                    np.asarray(getattr(adapter.env, key)),
                    err_msg=key,
                )
            self.assertEqual(
                [int(v) for v in np.asarray(restored.env.dims).reshape(3)],
                [int(v) for v in np.asarray(adapter.env.dims).reshape(3)],
            )
            self.assertTrue(np.allclose(np.asarray(restored.env.lo), np.asarray(adapter.env.lo)))
            self.assertAlmostEqual(restored.env.res, adapter.env.res)
            self.assertEqual(restored.version, adapter.version)
            # n_frames is not part of the fixed key set: the restore starts at 0.
            self.assertEqual(int(restored.env.n_frames), 0)

            original = adapter.snapshot()
            restored_snapshot = restored.snapshot()
            for field in ("occupied_voxels", "free_voxels", "unknown_voxels", "floor_voxels", "elevated_voxels"):
                self.assertEqual(getattr(restored_snapshot, field), getattr(original, field), field)
            self.assertEqual(restored_snapshot.meta.version, original.meta.version)
            self.assertAlmostEqual(
                restored_snapshot.unknown_fraction, original.unknown_fraction, places=12
            )

    def test_export_is_repeatable_and_nested_paths_are_created(self):
        _target_env, adapter = populated_adapter()
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a" / "env.npz"
            second = Path(tmp) / "b" / "env.npz"
            adapter.export_npz(first)
            adapter.export_npz(second)
            with np.load(first) as archive_a, np.load(second) as archive_b:
                self.assertEqual(sorted(archive_a.files), sorted(archive_b.files))
                for key in NPZ_KEYS:
                    np.testing.assert_array_equal(
                        np.asarray(archive_a[key]), np.asarray(archive_b[key]), err_msg=key
                    )
            self.assertEqual(adapter.version, 0)


class TestNpzTamper(unittest.TestCase):
    def _export(self, tmp: str) -> tuple[Path, EnvironmentMapAdapter]:
        _target_env, adapter = populated_adapter()
        path = Path(tmp) / "env.npz"
        adapter.export_npz(path)
        return path, adapter

    def test_dims_mismatch_names_both_dims(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, adapter = self._export(tmp)
            rewrite_npz(path, dims=np.array([5, 5, 5], dtype=np.int64))
            with self.assertRaises(ValueError) as caught:
                EnvironmentMapAdapter.restore_npz(path)
            message = str(caught.exception)
            self.assertIn("dims", message)
            self.assertIn("[5, 5, 5]", message)
            self.assertIn(str(int(adapter.env.n)), message)
            self.assertIn("125", message)

    def test_fingerprint_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _adapter = self._export(tmp)
            rewrite_npz(path, res_m=np.float64(RES_M * 2.0))
            with self.assertRaises(ValueError) as caught:
                EnvironmentMapAdapter.restore_npz(path)
            self.assertIn("fingerprint", str(caught.exception))

    def test_missing_and_unexpected_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _adapter = self._export(tmp)
            rewrite_npz(path, drop=("dirs",))
            with self.assertRaises(ValueError) as caught:
                EnvironmentMapAdapter.restore_npz(path)
            self.assertIn("missing", str(caught.exception))
        with tempfile.TemporaryDirectory() as tmp:
            path, _adapter = self._export(tmp)
            rewrite_npz(path, extra=np.zeros(3, dtype=np.float64))
            with self.assertRaises(ValueError) as caught:
                EnvironmentMapAdapter.restore_npz(path)
            self.assertIn("unexpected", str(caught.exception))

    def test_out_of_range_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _adapter = self._export(tmp)
            with np.load(path) as archive:
                state = np.array(archive["state"])
            state[0] = 9
            rewrite_npz(path, state=state)
            with self.assertRaises(ValueError) as caught:
                EnvironmentMapAdapter.restore_npz(path)
            self.assertIn("state", str(caught.exception))

    def test_missing_file_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                EnvironmentMapAdapter.restore_npz(Path(tmp) / "absent.npz")


# ------------------------------------------------------------------- version
class TestVersioning(unittest.TestCase):
    def test_starts_at_zero_and_no_change_does_not_bump(self):
        target_env, adapter = populated_adapter()
        self.assertEqual(adapter.version, 0)
        self.assertEqual(adapter.refresh(), 0)
        self.assertEqual(adapter.version, 0)
        self.assertEqual(adapter.snapshot().meta.version, 0)
        self.assertEqual(int(target_env.env.n_surface), adapter.snapshot().occupied_voxels)

    def test_version_increases_once_per_change(self):
        target_env, adapter = populated_adapter()
        env = target_env.env
        self.assertEqual(adapter.version, 0)

        env.state[flat_index(env, (3, 3, 3))] = SURFACE
        env._recount()
        self.assertEqual(adapter.version, 1)
        self.assertEqual(adapter.refresh(), 1)  # idempotent
        self.assertEqual(adapter.snapshot().meta.version, 1)

        env.done[flat_index(env, (3, 3, 3))] = 1
        env._recount()
        self.assertEqual(adapter.version, 2)

        env.state[flat_index(env, (4, 4, 4))] = FREE
        env._recount()
        self.assertEqual(adapter.version, 3)

        versions = [adapter.version, adapter.refresh(), adapter.version]
        self.assertEqual(versions, [3, 3, 3])

    def test_export_writes_the_current_version(self):
        _target_env, adapter = populated_adapter()
        adapter.refresh()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "env.npz"
            adapter.export_npz(path)
            with np.load(path) as archive:
                self.assertEqual(
                    int(np.asarray(archive["env_version"]).reshape(-1)[0]), adapter.version
                )


# --------------------------------------------------- passthrough / validation
class TestPassthrough(unittest.TestCase):
    def test_workspace_bounds_and_footprint(self):
        _target_env, adapter = populated_adapter(
            workspace_bounds=((-1.0, -2.0, 0.0), (1.0, 2.0, 1.5)),
            robot_footprint_radius_m=0.32,
        )
        snapshot = adapter.snapshot()
        self.assertEqual(snapshot.workspace_bounds_lo_m, (-1.0, -2.0, 0.0))
        self.assertEqual(snapshot.workspace_bounds_hi_m, (1.0, 2.0, 1.5))
        self.assertEqual(snapshot.robot_footprint_radius_m, 0.32)
        self.assertIsNone(snapshot.occupancy_ref)

    def test_defaults_are_none(self):
        snapshot = populated_adapter()[1].snapshot()
        self.assertIsNone(snapshot.workspace_bounds_lo_m)
        self.assertIsNone(snapshot.workspace_bounds_hi_m)
        self.assertIsNone(snapshot.robot_footprint_radius_m)

    def test_res_override_only_changes_the_snapshot_res(self):
        target_env, adapter = populated_adapter(res_override=0.05)
        snapshot = adapter.snapshot()
        self.assertEqual(snapshot.res_m, 0.05)
        self.assertAlmostEqual(float(target_env.env.res), RES_M)
        self.assertTrue(any("display override" in note for note in snapshot.notes))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "env.npz"
            adapter.export_npz(path)
            with np.load(path) as archive:
                self.assertAlmostEqual(float(np.asarray(archive["res_m"]).reshape(-1)[0]), RES_M)
            restored = EnvironmentMapAdapter.restore_npz(path)
            self.assertAlmostEqual(float(restored.snapshot().res_m), RES_M)

    def test_invalid_arguments_are_rejected(self):
        target_env = make_target_env()
        with self.assertRaises(ValueError):
            EnvironmentMapAdapter(target_env, robot_footprint_radius_m=-0.1)
        with self.assertRaises(ValueError):
            EnvironmentMapAdapter(target_env, workspace_bounds=((-1.0, -1.0), (1.0, 1.0)))
        with self.assertRaises(ValueError):
            EnvironmentMapAdapter(target_env, res_override=0.0)
        with self.assertRaises(TypeError):
            EnvironmentMapAdapter(object())


# --------------------------------------------------------------- hygiene
class TestSnapshotHygiene(unittest.TestCase):
    def test_as_dict_is_json_safe_without_paths_or_ground_truth(self):
        snapshot = populated_adapter()[1].snapshot()
        payload = snapshot.as_dict()
        text = json.dumps(payload)  # must be JSON-safe (no numpy scalars/arrays)
        for token in ("D:\\", "D:", "C:\\", "C:", "\\\\", "/home/", "/tmp/"):
            self.assertNotIn(token, text)
        self.assertNotIn("ground_truth", text.lower())
        for key in _all_keys(payload):
            lowered = key.lower()
            self.assertNotIn("ground_truth", lowered)
            self.assertFalse(lowered.startswith("gt_"), key)
        self.assertEqual(payload["meta"]["layer"], LAYER_ENVIRONMENT)
        self.assertEqual(payload["meta"]["status"], "available")
        self.assertIn("target_env", payload["meta"]["source"])
        self.assertGreater(len(payload["meta"]["updated_utc"]), 0)
        self.assertIsNone(payload["occupancy_ref"])

    def test_notes_match_the_measurement_definitions(self):
        snapshot = populated_adapter()[1].snapshot()
        joined = " ".join(snapshot.notes)
        self.assertIn("UNKNOWN", joined)
        self.assertIn("support_objects_identified=False", joined)
        self.assertIn("target_clearance_m", joined)
        self.assertFalse(any("C:" in note or "D:" in note for note in snapshot.notes))


class TestReadOnly(unittest.TestCase):
    def test_snapshot_export_and_summary_do_not_mutate_the_maps(self):
        target_env, adapter = populated_adapter()
        env, target = target_env.env, target_env.target
        before = [
            (m, name, np.array(getattr(m, name)))
            for m in (env, target)
            for name in ("state", "dirs", "done")
        ]
        counters_before = (env.n_surface, env.n_done, env.n_free, env.n_frames, target_env.n_frames)
        adapter.snapshot()
        adapter.summary()
        with tempfile.TemporaryDirectory() as tmp:
            adapter.export_npz(Path(tmp) / "env.npz")
        for m, name, value in before:
            np.testing.assert_array_equal(getattr(m, name), value, err_msg=name)
        self.assertEqual(
            (env.n_surface, env.n_done, env.n_free, env.n_frames, target_env.n_frames),
            counters_before,
        )


class TestSummary(unittest.TestCase):
    def test_summary_is_small_json_safe_and_consistent(self):
        target_env, adapter = populated_adapter()
        summary = adapter.summary()
        self.assertEqual(
            set(summary),
            {
                "version",
                "res_m",
                "dims",
                "n_voxels",
                "occupied",
                "free",
                "unknown",
                "unknown_fraction",
                "n_frames",
            },
        )
        json.dumps(summary)
        self.assertEqual(summary["n_voxels"], int(target_env.env.n))
        self.assertEqual(summary["version"], adapter.version)
        self.assertEqual(summary["occupied"] + summary["free"] + summary["unknown"], summary["n_voxels"])
        self.assertGreater(summary["unknown"], 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
