"""Integration tests for the M3-1 agent harness.

These tests exercise the *whole* chain without Isaac Sim:

    run_scan_episode  ->  InstrumentedSimulator  ->  AgentHarness
                      ->  belief / memory / state / trace

The fake simulator below mirrors the public contract of
``m2b.platform.isaac_sim.IsaacScanSimulator`` exactly where the harness relies
on it:

* ``reset()`` builds the maps and fuses one bootstrap frame,
* ``execute()`` stores the captured frame as *pending*,
* ``update()`` fuses the pending frame (its arguments are ignored, as in the
  real simulator) and bumps ``revision``; a STOP leaves nothing pending,
* ``observation()`` is a pure read of ``_last_sensor``.

The most important test is ``TestHarnessOff.test_runner_summary_identical``:
the same episode runs with and without the wrapper and the runner's summary must
be identical.  That is the executable form of "plugins off == old behaviour".
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled
from agent_harness.config import HarnessConfig
from m2b.mapping.target_env import CLASS_TARGET, TargetEnvMap
from m2b.mapping.voxel_map import MapSpec
from m2b.platform.action import ActionResult, ActionType, RobotAction
from m2b.platform.observation import (
    CameraPoseTriplet,
    ObservationBundle,
    RobotState,
    SensorFrame,
)
from m2b.platform.policy import PolicyDecision
from m2b.platform.runner import run_scan_episode
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics

WIDTH, HEIGHT = 64, 48
FX = FY = 80.0
CX, CY = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0
BOUNDS = np.array([[-0.6, -0.6, 2.4], [0.6, 0.6, 3.6]], dtype=np.float64)
RES = 0.04


def _intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(width=WIDTH, height=HEIGHT, fx=FX, fy=FY, cx=CX, cy=CY)


def _camera_pose(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Transform:
    return Transform(
        rotation=np.eye(3),
        translation=np.array([x, y, z], dtype=np.float64),
        from_frame="camera_optical",
        to_frame="world",
    )


class FakeScanSimulator:
    """Minimal stand-in for ``IsaacScanSimulator`` (no Isaac, no Open3D)."""

    name = "fake_scan_simulator"

    def __init__(self, *, depth_m: float = 3.0, drift_per_step: float = 0.05) -> None:
        self._depth_m = float(depth_m)
        self._drift = float(drift_per_step)
        self._frame = 0
        self._revision = 0
        self._done = False
        self._last_sensor: SensorFrame | None = None
        self._pending: SensorFrame | None = None
        self._last_execution: dict | None = None
        self._points = np.zeros((0, 3), dtype=np.float64)
        self.target_env: TargetEnvMap | None = None
        self.evaluate_calls = 0

    # -- GT tripwire: any access means a leak of ground truth -------------
    @property
    def ground_truth_mesh(self):  # pragma: no cover - only fires on a bug
        raise AssertionError("the harness must never read ground truth")

    # -- lifecycle --------------------------------------------------------
    def reset(self, task=None) -> SensorFrame:
        if self.target_env is not None:
            raise RuntimeError("fake simulator only supports one reset")
        self.target_env = TargetEnvMap(
            MapSpec(res=RES, min_dirs=2, min_angle_deg=35.0, pad=0.2), bounds=BOUNDS
        )
        sensor = self._capture()
        self._fuse_pending()
        return sensor

    def observation(self) -> ObservationBundle:
        assert self._last_sensor is not None
        sensor = self._last_sensor
        return ObservationBundle(
            episode_id="ep_fake",
            sensor=sensor,
            robot=RobotState(
                base_pose=_camera_pose(),
                camera_pose=sensor.poses.actual,
                joint_positions_rad=np.zeros(6, dtype=np.float64),
            ),
            camera_pose=sensor.poses.actual,
            accumulated_target_cloud=self._points,
            environment_summary={"map_res_m": RES},
            coverage_state=self._coverage(),
            scan_history=(),
            previous_action=None,
            previous_action_result=None,
            task_description="fake plane scan",
        )

    def execute(self, action: RobotAction) -> ActionResult:
        if action.action_type is ActionType.STOP:
            self._done = True
            self._last_execution = {"action_type": "STOP", "execution_status": "OK"}
            return ActionResult(action_id=action.action_id, execution_status="OK", observation_valid=False)
        sensor = self._capture()
        self._last_execution = {"action_type": action.action_type.value, "execution_status": "OK"}
        return ActionResult(
            action_id=action.action_id,
            execution_status="OK",
            actual_camera_pose=sensor.poses.actual,
            actual_base_pose=_camera_pose(),
            observation_valid=bool(sensor.observation_valid),
            valid_target_pixels=int(sensor.target_valid_pixels),
            valid_depth_pixels=int(sensor.depth_valid_pixels),
            detail={"captured_frame": int(sensor.simulation_frame_id)},
        )

    def update(self, observation: ObservationBundle, result: ActionResult) -> None:
        self._fuse_pending()

    def terminated(self) -> bool:
        return bool(self._done)

    # -- forwarded queries ------------------------------------------------
    def map_snapshot(self) -> dict:
        assert self.target_env is not None
        target = self.target_env.target
        return {
            "revision": int(self._revision),
            "frames": int(self.target_env.n_frames),
            "target_surface": int(target.n_surface),
            "target_done": int(target.n_done),
            "target_frontier": int(target.n_surface - target.n_done),
            "target_est_coverage": float(target.estimated_coverage()),
            "env_surface": int(self.target_env.env.n_surface),
            "accumulated_points": int(self._points.shape[0]),
        }

    def execution_snapshot(self) -> dict:
        return dict(self._last_execution or {})

    def evaluate(self) -> dict:
        self.evaluate_calls += 1
        # Deliberately GT-shaped, and only reachable through this call.
        return {"gt_visible_coverage": 0.42, "gt_bottom_coverage": 0.21}

    # -- internals --------------------------------------------------------
    def _capture(self) -> SensorFrame:
        self._frame += 1
        camera = _camera_pose(x=self._drift * (self._frame - 1))
        depth = np.full((HEIGHT, WIDTH), self._depth_m, dtype=np.float64)
        mask = np.ones((HEIGHT, WIDTH), dtype=bool)
        self._last_sensor = SensorFrame(
            simulation_frame_id=self._frame,
            timestamp=float(self._frame) * 0.1,
            rgb=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
            depth=depth,
            intrinsics=_intrinsics(),
            poses=CameraPoseTriplet(planned=camera, actual=camera, mapping=camera, ground_truth=camera),
            target_mask=mask,
            target_mask_source="fake",
            depth_valid_pixels=int(depth.size),
            target_valid_pixels=int(mask.size),
            observation_valid=True,
            invalid_reason=None,
            quality=None,
        )
        self._pending = self._last_sensor
        return self._last_sensor

    def _fuse_pending(self) -> None:
        sensor = self._pending
        if sensor is None:
            return
        self._pending = None
        assert self.target_env is not None
        labels = np.full(sensor.depth.shape, CLASS_TARGET, dtype=np.int32)
        self.target_env.update(sensor.depth, labels, sensor.poses.mapping.matrix(), _intrinsics().K)
        self._points = self.target_env.target_points()
        self._revision += 1

    def _coverage(self) -> dict:
        assert self.target_env is not None
        return {"map_frames": int(self.target_env.n_frames), "map_revision": int(self._revision)}


class WalkingPolicy:
    """Deterministic policy: N moves, then STOP."""

    name = "walking"

    def __init__(self, moves: int) -> None:
        self._moves = int(moves)
        self._step = 0

    def reset(self, task=None) -> None:
        self._step = 0

    def act(self, observation: ObservationBundle) -> PolicyDecision:
        if self._step >= self._moves:
            return PolicyDecision(
                action=RobotAction(action_id=f"a{self._step:03d}", action_type=ActionType.STOP),
                reason="walking policy finished",
            )
        self._step += 1
        return PolicyDecision(
            action=RobotAction(
                action_id=f"a{self._step:03d}",
                action_type=ActionType.MOVE_TO_VIEW,
                target_camera_pose_world=_camera_pose(x=0.05 * self._step),
                standoff_m=0.55,
            ),
            reason=f"move {self._step}",
        )

    def update(self, action_result: ActionResult) -> None:
        return None


def _enabled_config(memory_root: str = "agent_memory") -> HarnessConfig:
    return HarnessConfig.from_mapping(
        {
            "agent_harness": {
                "enabled": True,
                "memory_root": memory_root,
                "policy_type": "legacy_greedy",
                "region_profile": "fuselage",
                "snapshot_every_n_observations": 1,
                "belief_map": {"enabled": True},
                "persistent_memory": {"enabled": True},
                "agent_state": {"enabled": True},
                "observation_builder": {"enabled": True},
                "global_viewpoint": {"enabled": True},
                "completion_controller": {"enabled": True, "allow_stop_complete": False},
                "trace": {"enabled": True},
            }
        }
    )


class _MemoryRootCase(unittest.TestCase):
    """Points ``AGENT_HARNESS_MEMORY_ROOT`` at a temporary directory."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.memory_root = Path(self._tmp.name) / "agent_memory"
        self._old = os.environ.get("AGENT_HARNESS_MEMORY_ROOT")
        os.environ["AGENT_HARNESS_MEMORY_ROOT"] = str(self.memory_root)

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("AGENT_HARNESS_MEMORY_ROOT", None)
        else:
            os.environ["AGENT_HARNESS_MEMORY_ROOT"] = self._old

    def _read_jsonl(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestHarnessOff(_MemoryRootCase):
    def test_wrapper_is_skipped_entirely(self) -> None:
        sim = FakeScanSimulator()
        self.assertIs(wrap_if_enabled(sim, HarnessConfig.disabled(), episode_id="ep", run_id="run"), sim)

    def test_episode_writes_nothing(self) -> None:
        sim = FakeScanSimulator()
        wrapped = wrap_if_enabled(sim, HarnessConfig.disabled(), episode_id="ep", run_id="run")
        summary = run_scan_episode(
            simulator=wrapped, policy=WalkingPolicy(2), task={}, episode_id="ep_off", max_steps=6
        )
        self.assertFalse(self.memory_root.exists())
        self.assertEqual(summary["termination"]["valid_scan_captures"], 2)
        self.assertEqual(sim.target_env.target.n_frames, 3)

    def test_runner_summary_identical(self) -> None:
        off_summary = run_scan_episode(
            simulator=FakeScanSimulator(),
            policy=WalkingPolicy(3),
            task={},
            episode_id="ep_same",
            max_steps=8,
        )
        on_sim = FakeScanSimulator()
        on_wrapped = wrap_if_enabled(on_sim, _enabled_config(), episode_id="ep_same", run_id="run_same")
        on_summary = run_scan_episode(
            simulator=on_wrapped,
            policy=WalkingPolicy(3),
            task={},
            episode_id="ep_same",
            max_steps=8,
        )
        self.assertEqual(off_summary, on_summary)


class TestHarnessOn(_MemoryRootCase):
    def _run(self, *, moves: int = 3, max_steps: int = 8):
        sim = FakeScanSimulator()
        wrapped = wrap_if_enabled(sim, _enabled_config(), episode_id="ep_on", run_id="run_on")
        self.assertIsInstance(wrapped, InstrumentedSimulator)
        summary = run_scan_episode(
            simulator=wrapped,
            policy=WalkingPolicy(moves),
            task={"k": 1},
            episode_id="ep_on",
            max_steps=max_steps,
        )
        wrapped.finish(termination=summary["termination"], evaluation=summary["evaluation"])
        return sim, wrapped, summary

    def test_counters_and_belief_match_the_map(self) -> None:
        sim, wrapped, _ = self._run(moves=3)
        harness = wrapped.harness
        self.assertEqual(harness.observation_count, 4)  # bootstrap + 3 fused frames
        self.assertEqual(harness.decision_step, 4)  # 3 moves + 1 STOP
        self.assertEqual(harness.motion_step, 3)
        self.assertEqual(harness.map_version, 4)
        self.assertEqual(harness.valid_observation_count, 4)

        summary = harness.map_summary().as_dict()
        self.assertEqual(summary["map_version"], 4)
        self.assertEqual(summary["n_surface"], int(sim.target_env.target.n_surface))
        self.assertEqual(summary["n_free"], int(sim.target_env.target.n_free))
        self.assertEqual(summary["n_done"], int(sim.target_env.target.n_done))
        self.assertGreater(summary["n_surface"], 0)
        self.assertGreaterEqual(summary["region_count"], 1)

    def test_level1_memory_on_disk(self) -> None:
        self._run(moves=2)
        episode_dir = self.memory_root / "episodes" / "ep_on"
        self.assertTrue((self.memory_root / "manifest.json").is_file())
        observations = sorted(p for p in (episode_dir / "observations").iterdir() if p.is_dir())
        self.assertEqual([p.name for p in observations], ["obs_000001", "obs_000002", "obs_000003"])
        meta = json.loads((observations[0] / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["observation_id"], "obs_000001")
        self.assertEqual(meta["decision_step"], 0)
        self.assertTrue(meta["artifacts"])
        for relative in meta["artifacts"].values():
            self.assertFalse(Path(relative).is_absolute())
            self.assertTrue((self.memory_root / relative).is_file(), relative)

    def test_global_map_snapshots(self) -> None:
        self._run(moves=2)
        maps = sorted(p for p in (self.memory_root / "maps").iterdir() if p.is_dir())
        self.assertEqual(len(maps), 3)
        self.assertTrue((self.memory_root / "maps" / "map_v000003").is_dir())

    def test_trace_is_ordered_and_complete(self) -> None:
        self._run(moves=2)
        events = self._read_jsonl(self.memory_root / "episodes" / "ep_on" / "trace.jsonl")
        types = [e["event_type"] for e in events]
        self.assertEqual(types[0], "EPISODE_START")
        self.assertEqual(types[-1], "EPISODE_END")
        self.assertEqual(types.count("OBSERVATION_CAPTURED"), 3)
        self.assertEqual(types.count("MAP_UPDATED"), 3)
        self.assertEqual([e["event_id"] for e in events], [f"evt_{i:06d}" for i in range(1, len(events) + 1)])
        self.assertTrue(all(e["episode_id"] == "ep_on" for e in events))
        versions = [e["map_version_after"] for e in events if e["event_type"] == "MAP_UPDATED"]
        self.assertEqual(versions, [1, 2, 3])

    def test_agent_state_and_resume(self) -> None:
        _, wrapped, _ = self._run(moves=3)
        state_path = self.memory_root / "episodes" / "ep_on" / "agent_state.json"
        self.assertTrue(state_path.is_file())
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["observation_count"], 4)
        self.assertEqual(payload["map_version"], 4)
        self.assertEqual(payload["episode_status"], "STOP_COMPLETE")

        from agent_harness.memory import PersistentMemory
        from agent_harness.state import AgentStateManager

        memory = PersistentMemory(self.memory_root, episode_id="ep_on", run_id="run_on")
        restored = AgentStateManager(run_id="run_on", episode_id="ep_on", memory=memory)
        restored.load_checkpoint(memory.load_latest_checkpoint())
        snapshot = restored.snapshot()
        self.assertEqual(snapshot.observation_count, 4)
        self.assertEqual(snapshot.map_version, 4)
        self.assertEqual(snapshot.decision_step, 3)

    def test_no_ground_truth_is_read(self) -> None:
        sim, _, _ = self._run(moves=2)
        self.assertGreaterEqual(sim.evaluate_calls, 1)  # the runner owns evaluate()
        trace_text = (self.memory_root / "episodes" / "ep_on" / "trace.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("gt_visible_coverage", trace_text)
        self.assertNotIn("ground_truth", trace_text.lower())


class TestConfigGate(unittest.TestCase):
    def test_disabled_overrides_enabled_sections(self) -> None:
        cfg = HarnessConfig.from_mapping({"agent_harness": {"enabled": False, "belief_map": {"enabled": True}}})
        self.assertFalse(cfg.enabled)
        self.assertFalse(cfg.belief_map_enabled)
        self.assertFalse(cfg.module_enabled("belief_map"))

    def test_yaml_config_loads(self) -> None:
        cfg = HarnessConfig.from_yaml(Path(__file__).resolve().parent.parent / "configs" / "m3_agent.yaml")
        self.assertTrue(cfg.enabled)
        self.assertTrue(cfg.belief_map_enabled)
        self.assertTrue(cfg.persistent_memory_enabled)
        self.assertTrue(cfg.agent_state_enabled)
        self.assertTrue(cfg.trace_enabled)
        self.assertFalse(cfg.section("completion_controller").get("allow_stop_complete"))
        self.assertEqual(cfg.memory_root, "agent_memory")
        self.assertEqual(cfg.region_profile, "generic")  # object-agnostic default (2026-11-29)
        self.assertEqual(cfg.unknown_keys, ())


if __name__ == "__main__":
    unittest.main(verbosity=2)
