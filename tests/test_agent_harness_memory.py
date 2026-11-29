"""Tests for the M3-1 memory (L1/L2/L3) and agent-state layers.

Covers the acceptance list:

* A  Level-1 write/read round-trip (arrays byte-equal, artifacts relative).
* B  Level-2/Level-3 writes and the root manifest index.
* C  Resume round-trip through a brand-new memory/state pair.
* D  Tolerant loading of a damaged episode (corrupt/missing meta, missing npz,
  quarantined root manifest).
* E  Atomic writes, no duplicate observation dirs, bounded state log.
* F  ``motion_step`` counts only motion action types (``action_type`` gate).

Everything runs in a ``tempfile.TemporaryDirectory``; the real ``agent_memory``
directory is never touched, and no Isaac Sim / Open3D / ``m2b.platform`` import
happens anywhere in this file.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent_harness.contracts import EpisodeStatus, ObservationRecord
from agent_harness.memory import PersistentMemory
from agent_harness.state import AgentStateManager
from rgbd_recon.transforms import Transform

SHAPE = (12, 16)


class _FakeSensor:
    """Minimal duck-typed sensor frame (rgb/depth/target_mask only)."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.rgb = rng.integers(0, 256, size=(*SHAPE, 3), dtype=np.uint8)
        depth = rng.uniform(0.4, 3.0, size=SHAPE)
        depth[0, 0] = np.inf  # mirror the simulator's invalid-depth marker
        self.depth = depth
        self.target_mask = rng.random(SHAPE) > 0.4
        self.observation_valid = True
        self.invalid_reason = None


class _FakeObservation:
    def __init__(self, seed: int) -> None:
        self.sensor = _FakeSensor(seed)


class _FakeSummary:
    """``MapSummary``-shaped digest without importing the real map module."""

    def __init__(self, map_version: int, n_surface: int) -> None:
        self._payload = {
            "map_version": map_version,
            "res_m": 0.01,
            "bounds_lo": [0.0, 0.0, 0.0],
            "bounds_hi": [1.0, 1.0, 1.0],
            "dims": [100, 100, 100],
            "n_voxels": 1000,
            "n_surface": n_surface,
            "n_done": 0,
            "n_frontier": 10,
            "n_free": 100,
            "n_unknown": 890,
            "est_coverage": 0.1,
            "n_frames": 1,
            "region_count": 4,
            "unresolved_region_count": 2,
            "unknown_region_count": 1,
        }

    def as_dict(self) -> dict:
        return dict(self._payload)


class _FakeBelief:
    """Duck-typed stand-in for ``BeliefMap``.

    ``export_snapshot`` writes a side-car metadata file the real backend also
    emits; the memory layer must prefer it over the live summary (it describes
    the arrays actually on disk).
    """

    SIDECAR = {
        "res": 0.02,
        "dims": [200, 150, 90],
        "lo": [-2.0, -1.5, -0.4],
        "hi": [2.0, 1.5, 1.4],
        "spec": {"min_dirs": 2, "min_angle_deg": 35.0},
        "n_estimates": 17,
    }

    def __init__(self, map_version: int, n_surface: int = 42, fail_export: bool = False) -> None:
        self.map_version = map_version
        self._n_surface = n_surface
        self._fail_export = fail_export
        self.n_estimates = 23  # third-choice fallback when the side-car is absent

    def export_snapshot(self, output_dir):
        if self._fail_export:
            raise RuntimeError("export exploded")
        target = Path(output_dir)
        np.savez_compressed(target / "belief_voxels.npz", surface=np.zeros((2, 3), dtype=np.int16))
        (target / "spec.json").write_text(json.dumps(self.SIDECAR), encoding="utf-8")
        return str(target)

    def get_map_summary(self) -> _FakeSummary:
        return _FakeSummary(self.map_version, self._n_surface)


def _camera_pose(dx: float = 0.0) -> Transform:
    return Transform(
        rotation=np.eye(3),
        translation=np.array([dx, 0.0, 0.0]),
        from_frame="camera_optical",
        to_frame="world",
    )


def _robot_pose(dz: float = 0.0) -> Transform:
    return Transform(
        rotation=np.eye(3),
        translation=np.array([0.0, 0.0, dz]),
        from_frame="base_link",
        to_frame="world",
    )


def _record(
    observation_id: str = "obs_000001",
    *,
    index: int = 0,
    decision_step: int = 0,
    episode_id: str = "ep_test",
    valid: bool = True,
) -> ObservationRecord:
    return ObservationRecord(
        observation_id=observation_id,
        episode_id=episode_id,
        index=index,
        timestamp=1000.0 + index,
        decision_step=decision_step,
        simulation_frame_id=index * 3,
        camera_pose=_camera_pose(dx=0.01 * index),
        pose_source="sim_actual_fk",
        robot_pose=_robot_pose(dz=0.01 * index),
        joint_positions_rad=(0.0, 0.1, 0.2),
        intrinsics={
            "width": SHAPE[1],
            "height": SHAPE[0],
            "fx": 20.0,
            "fy": 20.0,
            "cx": 8.0,
            "cy": 6.0,
        },
        depth_range_m=(0.4, 3.0),
        observation_quality={"near_clipped_ratio": 0.0},
        semantic_status="available",
        target_mask_source="oracle_semantic",
        valid=valid,
        invalid_reason=None if valid else "low_gain",
        map_version_before=index,
        map_version_after=index,
    )


class MemoryStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._temp.name)
        self.root = self.tmp_path / "agent_memory"

    def tearDown(self) -> None:
        self._temp.cleanup()

    # ------------------------------------------------------------------ A
    def test_a_level1_round_trip(self) -> None:
        memory = PersistentMemory(self.root, episode_id="ep_a", run_id="run_a")
        observation = _FakeObservation(seed=7)
        record = memory.save_observation(observation, _record(episode_id="ep_a"))

        self.assertEqual(set(record.artifacts), {"rgb", "depth", "target_mask", "meta"})
        for relative in record.artifacts.values():
            self.assertFalse(Path(relative).is_absolute(), relative)
            self.assertNotIn("\\", relative)
            self.assertTrue((self.root / relative).is_file(), relative)

        arrays_path = self.root / record.artifacts["rgb"]
        self.assertEqual(record.artifacts["rgb"], record.artifacts["depth"])
        self.assertEqual(record.artifacts["rgb"], record.artifacts["target_mask"])
        with np.load(arrays_path) as arrays:
            np.testing.assert_array_equal(arrays["rgb"], observation.sensor.rgb)
            depth = arrays["depth"]
            self.assertEqual(depth.dtype, np.float32)
            np.testing.assert_array_equal(depth, observation.sensor.depth.astype(np.float32))
            np.testing.assert_array_equal(arrays["target_mask"], observation.sensor.target_mask)

        meta = json.loads((self.root / record.artifacts["meta"]).read_text(encoding="utf-8"))
        self.assertEqual(meta["observation_id"], "obs_000001")
        self.assertEqual(meta["episode_id"], "ep_a")
        self.assertEqual(meta["artifacts"], dict(record.artifacts))
        self.assertTrue(meta["valid"])
        self.assertEqual(meta["camera_pose"], _camera_pose().as_dict())

        observation_dir = arrays_path.parent
        self.assertEqual(sorted(path.name for path in observation_dir.iterdir()), ["arrays.npz", "meta.json"])

        # No absolute path may reach the disk, including the manifest.
        absolute_root = str(self.root).replace("\\", "/")
        for path in self.root.rglob("*.json"):
            self.assertNotIn(absolute_root, path.read_text(encoding="utf-8"), path)

    # ------------------------------------------------------------------ B
    def test_b_global_map_and_manifest(self) -> None:
        memory = PersistentMemory(self.root, episode_id="ep_b", run_id="run_b")
        memory.write_global_map(_FakeBelief(0, n_surface=11), map_version=0)
        memory.write_global_map(_FakeBelief(3, n_surface=42), map_version=3)

        manifest = memory.manifest()
        self.assertEqual(manifest["latest_map_version"], 3)
        self.assertEqual([entry["map_version"] for entry in manifest["maps"]], [0, 3])

        latest = memory.load_global_map()
        self.assertEqual(latest["map_version"], 3)
        self.assertEqual(latest["path"], "maps/map_v000003")
        self.assertEqual(latest["summary"]["summary"]["n_surface"], 42)
        self.assertIn("belief_voxels.npz", latest["files"])
        self.assertIsNone(latest["export_error"])

        # The grid fingerprint prefers the side-car written by the belief export
        # (it describes the arrays actually on disk) over the live summary.
        self.assertEqual(latest["grid"]["res_m"], 0.02)
        self.assertEqual(latest["grid"]["dims"], [200, 150, 90])
        self.assertEqual(latest["grid"]["bounds_lo"], [-2.0, -1.5, -0.4])
        self.assertEqual(latest["grid"]["bounds_hi"], [2.0, 1.5, 1.4])
        self.assertEqual(latest["grid"]["spec"], {"min_dirs": 2, "min_angle_deg": 35.0})
        self.assertEqual(
            latest["counters"],
            {"map_version": 3, "n_surface": 42, "n_done": 0, "n_free": 100, "n_estimates": 17},
        )
        # The same fingerprint is copied into summary.json at top level, so a
        # reader can verify "which grid, which run" without loading the arrays.
        on_disk = json.loads((self.root / "maps/map_v000003/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["grid"], latest["grid"])
        self.assertEqual(on_disk["n_surface"], 42)
        self.assertEqual(on_disk["n_estimates"], 17)
        self.assertEqual(on_disk["schema_version"], latest["summary"]["schema_version"])

        earlier = memory.load_global_map(map_version=0)
        self.assertEqual(earlier["map_version"], 0)
        self.assertEqual(earlier["summary"]["summary"]["n_surface"], 11)
        self.assertEqual(earlier["grid"]["res_m"], 0.02)

        # Level 2 is write-once per version: a repeat call cannot rewrite it.
        memory.write_global_map(_FakeBelief(3, n_surface=999), map_version=3)
        self.assertEqual(memory.load_global_map(map_version=3)["summary"]["summary"]["n_surface"], 42)

        # A failing export is recorded instead of raised; the fingerprint then
        # falls back to the live summary (and to belief attributes, if any).
        memory.write_global_map(_FakeBelief(4, fail_export=True), map_version=4)
        broken = memory.load_global_map(map_version=4)
        self.assertEqual(broken["map_version"], 4)
        self.assertIn("RuntimeError: export exploded", broken["export_error"])
        self.assertEqual(broken["grid"]["res_m"], 0.01)
        self.assertEqual(broken["grid"]["dims"], [100, 100, 100])
        self.assertIsNone(broken["grid"]["spec"])
        self.assertEqual(broken["counters"]["n_surface"], 42)
        self.assertEqual(broken["counters"]["n_estimates"], 23)

        # Level 3 checkpoint plus the episode index.
        memory.write_checkpoint({"decision_step": 2, "episode_status": "RUNNING", "observation_count": 4})
        episodes = memory.list_episodes()
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["episode_id"], "ep_b")
        self.assertTrue(episodes[0]["present"])
        self.assertTrue(episodes[0]["has_checkpoint"])
        self.assertEqual(memory.load_latest_checkpoint()["decision_step"], 2)

    # ------------------------------------------------------------------ C
    def test_c_resume_round_trip(self) -> None:
        memory = PersistentMemory(self.root, episode_id="ep_c", run_id="run_9")
        state = AgentStateManager(run_id="run_9", episode_id="ep_c", memory=memory)

        for index in range(5):
            valid = index != 2
            saved = memory.save_observation(
                _FakeObservation(seed=index),
                _record(
                    f"obs_{index + 1:06d}",
                    index=index,
                    decision_step=index // 2,
                    episode_id="ep_c",
                    valid=valid,
                ),
            )
            state.record_observation(saved, valid=valid)
            state.update_map_reference(index)
            state.update_camera_state(saved.camera_pose)
            state.update_robot_state(saved.robot_pose)
            state.record_execution_result({"execution_status": "OK"}, ok=True)
            state.set_unresolved_regions(["r1", "r2"] if index % 2 else ["r1"])
            state.save_checkpoint()

        state.set_agent_decision({"decision_id": "d1", "action": "CONTINUE"})
        state.set_episode_status_from_termination({"terminated_reason": "STOP_BUDGET"})
        state.save_checkpoint()

        before = state.snapshot()
        self.assertEqual(before.observation_count, 5)
        self.assertEqual(before.valid_observation_count, 4)
        self.assertEqual(before.invalid_observation_count, 1)
        self.assertEqual(before.decision_step, 2)
        self.assertEqual(before.motion_step, 5)
        self.assertEqual(before.map_version, 4)
        self.assertEqual(before.episode_status, EpisodeStatus.STOP_BUDGET)
        self.assertEqual(before.completion_status, "STOP_BUDGET")
        self.assertEqual(before.unresolved_regions, ("r1",))
        self.assertEqual(before.last_action, {"decision_id": "d1", "action": "CONTINUE"})

        # Resume with fresh instances, exactly as a restarted process would.
        resumed_memory = PersistentMemory(self.root, episode_id="ep_c", run_id="run_9")
        episode = resumed_memory.load_episode("ep_c")
        self.assertEqual(episode["record_count"], 5)
        self.assertEqual(episode["skipped"], [])
        self.assertEqual([meta["observation_id"] for meta in episode["records"]],
                         [f"obs_{index + 1:06d}" for index in range(5)])
        self.assertIsNotNone(episode["checkpoint"])

        resumed_state = AgentStateManager(run_id="run_9", episode_id="ep_c", memory=resumed_memory)
        resumed_state.load_checkpoint(episode["checkpoint"])
        after = resumed_state.snapshot()

        before_dict = before.as_dict()
        after_dict = after.as_dict()
        before_dict.pop("updated_utc")
        after_dict.pop("updated_utc")
        self.assertEqual(before_dict, after_dict)

        # The manifest index agrees with the resumed state.
        self.assertEqual(resumed_memory.list_episodes()[0]["observation_count"], 5)

    # ------------------------------------------------------------------ D
    def test_d_damaged_episode_is_skipped_not_fatal(self) -> None:
        memory = PersistentMemory(self.root, episode_id="ep_d", run_id="run_d")
        for index in range(4):
            memory.save_observation(
                _FakeObservation(seed=index),
                _record(f"obs_{index + 1:06d}", index=index, episode_id="ep_d"),
            )

        observations = self.root / "episodes" / "ep_d" / "observations"
        (observations / "obs_000001" / "meta.json").write_text("{not valid json", encoding="utf-8")
        (observations / "obs_000002" / "arrays.npz").unlink()
        (observations / "obs_000003" / "meta.json").unlink()
        (self.root / "episodes" / "ep_d" / "agent_state.json").write_text("[]", encoding="utf-8")

        episode = memory.load_episode("ep_d")  # must not raise

        self.assertEqual(episode["record_count"], 1)
        self.assertEqual(episode["records"][0]["observation_id"], "obs_000004")
        self.assertEqual(episode["skipped_count"], 3)
        reasons = {entry["observation_id"]: entry["reason"] for entry in episode["skipped"]}
        self.assertIn("corrupt_meta_json", reasons["obs_000001"])
        self.assertIn("missing_artifact", reasons["obs_000002"])
        self.assertIn("missing_meta_json", reasons["obs_000003"])
        self.assertIsNone(episode["checkpoint"])
        self.assertIsNone(memory.load_latest_checkpoint())

        # A corrupt root manifest is quarantined (evidence kept) and the index
        # rebuilds instead of aborting the run.
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text("{broken manifest", encoding="utf-8")
        rebuilt = PersistentMemory(self.root, episode_id="ep_d", run_id="run_d")
        corrupt = self.root / "manifest.corrupt.json"
        self.assertTrue(corrupt.is_file())
        self.assertEqual(corrupt.read_text(encoding="utf-8"), "{broken manifest")
        self.assertEqual([entry["episode_id"] for entry in rebuilt.manifest()["episodes"]], ["ep_d"])
        self.assertIsInstance(json.loads(manifest_path.read_text(encoding="utf-8")), dict)

        # Path components are validated, so an episode id can never escape the root.
        with self.assertRaises(ValueError):
            memory.load_episode("../escape")
        with self.assertRaises(ValueError):
            PersistentMemory(self.root, episode_id="..", run_id="run_d")

    # ------------------------------------------------------------------ E
    def test_e_atomic_writes_and_no_duplicates(self) -> None:
        memory = PersistentMemory(self.root, episode_id="ep_e", run_id="run_e")
        observation = _FakeObservation(seed=3)
        first = memory.save_observation(observation, _record(episode_id="ep_e"))
        second = memory.save_observation(observation, _record(episode_id="ep_e"))
        self.assertEqual(first.artifacts, second.artifacts)

        episode_dir = self.root / "episodes" / "ep_e"
        observation_dirs = list((episode_dir / "observations").iterdir())
        self.assertEqual(len(observation_dirs), 1)
        self.assertEqual(
            sorted(path.name for path in observation_dirs[0].iterdir()),
            ["arrays.npz", "meta.json"],
        )
        self.assertEqual(memory.list_episodes()[0]["observation_count"], 1)
        self.assertEqual([path for path in self.root.rglob("*.tmp*")], [])

        # The state log keeps one line per decision step, holding its last state.
        memory.write_checkpoint({"decision_step": 0, "episode_status": "RUNNING", "n": 1})
        memory.write_checkpoint({"decision_step": 0, "episode_status": "RUNNING", "n": 2})
        log_path = episode_dir / "agent_state_log.jsonl"

        def log_lines() -> list[dict]:
            return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(log_lines()), 1)
        self.assertEqual(log_lines()[0]["n"], 2)
        memory.write_checkpoint({"decision_step": 1, "episode_status": "RUNNING", "n": 3})
        self.assertEqual(len(log_lines()), 2)
        checkpoint = json.loads((episode_dir / "agent_state.json").read_text(encoding="utf-8"))
        self.assertEqual(checkpoint["n"], 3)

        # The log is capped: only the newest decision steps survive.
        with mock.patch("agent_harness.memory.LOG_MAX_LINES", 3):
            for step in range(2, 8):
                memory.write_checkpoint({"decision_step": step, "episode_status": "RUNNING", "n": step})
        steps = [line["decision_step"] for line in log_lines()]
        self.assertEqual(steps, [5, 6, 7])

        # A failed npz write leaves no temporary file behind.
        with mock.patch("agent_harness.memory.np.savez_compressed", side_effect=RuntimeError("disk full")):
            with self.assertRaises(RuntimeError):
                memory.save_observation(
                    _FakeObservation(seed=4),
                    _record("obs_000099", index=99, episode_id="ep_e"),
                )
        self.assertEqual([path for path in self.root.rglob("*.tmp*")], [])
        self.assertEqual([path for path in episode_dir.rglob("*.tmp*")], [])

    # ------------------------------------------------------------------ F
    def test_f_motion_step_counts_motion_actions_only(self) -> None:
        state = AgentStateManager(run_id="run_f", episode_id="ep_f")

        # Captures and stops are executions too, but they move nothing.
        state.record_execution_result({"execution_status": "OK", "action_type": "CAPTURE_RGBD"}, ok=True)
        state.record_execution_result({"execution_status": "OK", "action_type": "STOP"}, ok=True)
        state.record_execution_result({"execution_status": "OK", "action_type": "WAIT"}, ok=True)
        self.assertEqual(state.snapshot().motion_step, 0)

        for action_type in ("MOVE_TO_VIEW", "MOVE_ARM", "MOVE_BASE", "SCAN"):
            state.record_execution_result({"execution_status": "OK", "action_type": action_type}, ok=True)
        self.assertEqual(state.snapshot().motion_step, 4)

        # A failed motion never counts.
        state.record_execution_result({"execution_status": "FAILED", "action_type": "MOVE_TO_VIEW"}, ok=False)
        self.assertEqual(state.snapshot().motion_step, 4)
        self.assertEqual(state.snapshot().last_execution_result["execution_status"], "FAILED")

        # Legacy callers (no action_type) keep counting; an ActionType enum
        # member is compared by its value, not by its ``repr``.
        state.record_execution_result({"execution_status": "OK"}, ok=True)
        self.assertEqual(state.snapshot().motion_step, 5)

        class _ActionType:
            def __init__(self, value: str) -> None:
                self.value = value

            def __str__(self) -> str:  # would never match the plain strings
                return f"ActionType.{self.value}"

        state.record_execution_result({"execution_status": "OK", "action_type": _ActionType("MOVE_ARM")}, ok=True)
        state.record_execution_result({"execution_status": "OK", "action_type": _ActionType("STOP")}, ok=True)
        self.assertEqual(state.snapshot().motion_step, 6)


if __name__ == "__main__":
    unittest.main()
