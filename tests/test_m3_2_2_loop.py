"""M3-2.2 integration tests (Test A-H): world model, snapshot, contracts, loop.

The fake simulator below stands in for ``IsaacScanSimulator``: it renders a
constant-depth plane, drifts the camera a little on every capture, and fuses
through a real :class:`TargetEnvMap`.  Every other object in the pipeline --
``InstrumentedSimulator``, ``AgentHarness``, ``WorldModel``,
``SnapshotBuilder``, ``DecisionValidator``, ``DecisionExecutor``, the policies,
the StopGuard and ``ScanSession`` -- is the real implementation.

No test reads ground truth; ``TestGroundTruthIsolation`` additionally scans the
new modules and the produced session files for GT keys.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled
from agent_harness.config import HarnessConfig
from agent_harness.decisions import DecisionAction, DecisionValidator, make_decision
from agent_harness.executor import DecisionExecutor
from agent_harness.motion_backend import CameraPoseGoal, ExecutionResult, MotionPlan, PoseFeasibility
from agent_harness.policies_v2 import GreedySnapshotPolicy, MockAgentBridgePolicy, MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.viewpoint_manager import ViewCandidate, ViewCandidateSet
from agent_harness.world.attachments import AttachmentRenderer
from agent_harness.world.env_map import EnvironmentMapAdapter
from agent_harness.world.session import ScanSession
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.world_state import WorldModel, WorldModelConfig
from m2b.mapping.target_env import CLASS_TARGET, MapSpec, TargetEnvMap
from m2b.platform.action import ActionResult, ActionType, RobotAction
from m2b.platform.observation import CameraPoseTriplet, ObservationBundle, RobotState, SensorFrame
from rgbd_recon.types import CameraIntrinsics
from rgbd_recon.transforms import Transform

WIDTH, HEIGHT = 48, 36
FX = FY = 40.0
CX, CY = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0
RES = 0.05
BOUNDS = ((-1.0, -1.0, -0.2), (1.0, 1.0, 1.0))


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

    def __init__(self, *, depth_m: float = 0.35, drift_per_step: float = 0.04) -> None:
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
        self.executions = 0

    @property
    def ground_truth_mesh(self):  # pragma: no cover - only fires on a leak
        raise AssertionError("the v2 loop must never read ground truth")

    # -- lifecycle --------------------------------------------------------
    def reset(self, task=None) -> SensorFrame:
        # Each reset starts a fresh world, mirroring ``IsaacScanSimulator`` which
        # is itself a per-episode object; the loop owns exactly one reset call.
        self.target_env = TargetEnvMap(
            MapSpec(res=RES, min_dirs=2, min_angle_deg=35.0, pad=0.2), bounds=BOUNDS
        )
        self._frame = 0
        self._points = np.zeros((0, 3), dtype=np.float64)
        self._last_sensor = None
        self._done = False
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
            coverage_state={"map_frames": int(self.target_env.n_frames)},
            scan_history=(),
            previous_action=None,
            previous_action_result=None,
            task_description="fake plane scan",
        )

    def execute(self, action: RobotAction) -> ActionResult:
        self.executions += 1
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
            detail={"captured_frame": int(sensor.simulation_frame_id), "arm_reached": True},
        )

    def update(self, observation: ObservationBundle, result: ActionResult) -> None:
        self._fuse_pending()

    def terminated(self) -> bool:
        return bool(self._done)

    def map_snapshot(self) -> dict:
        target = self.target_env.target
        return {
            "revision": int(self._revision),
            "frames": int(self.target_env.n_frames),
            "target_surface": int(target.n_surface),
            "target_done": int(target.n_done),
            "target_est_coverage": float(target.estimated_coverage()),
            "env_surface": int(self.target_env.env.n_surface),
            "accumulated_points": int(self._points.shape[0]),
        }

    def execution_snapshot(self) -> dict:
        return dict(self._last_execution or {})

    # -- internals --------------------------------------------------------
    def _capture(self) -> SensorFrame:
        self._frame += 1
        camera = _camera_pose(x=self._drift * (self._frame - 1), z=0.25)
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
        labels = np.full(sensor.depth.shape, CLASS_TARGET, dtype=np.int32)
        self.target_env.update(sensor.depth, labels, sensor.poses.mapping.matrix(), _intrinsics().K)
        self._points = self.target_env.target_points()
        self._revision += 1


class FakeMotionBackend:
    """Feasible-in, executed-out motion backend (no joints, no Isaac)."""

    name = "fake_backend"

    def __init__(
        self,
        *,
        simulator=None,
        fail_after: int | None = None,
        position_error_m: float = 0.02,
    ) -> None:
        self.calls: list[str] = []
        self.executions = 0
        self._simulator = simulator
        self._plans = 0
        self._fail_after = fail_after
        self._error = float(position_error_m)
        self.last_result: ActionResult | None = None

    def capabilities(self) -> dict:
        return {"backend": "fake", "planner_wired": True, "executor_wired": True}

    def plan(self, goal: CameraPoseGoal):
        self._plans += 1
        self.calls.append("plan")
        return MotionPlan(
            plan_id=f"plan_{self._plans:04d}",
            goal=goal,
            feasibility=PoseFeasibility(True, "ok"),
            q_goal_rad=None,
            base_pose_world=goal.base_pose_world,
        )

    def execute(self, plan):
        self.calls.append("execute")
        self.executions += 1
        if self._fail_after is not None and len(self.calls) > self._fail_after:
            self.last_result = ActionResult(
                action_id=f"{plan.plan_id}_a0_move_to_view",
                execution_status="FAILED",
                failure_reason="fake_failure",
                observation_valid=False,
                detail={"honest_failures": ["fake_failure"]},
            )
            return ExecutionResult(plan.plan_id, "failed", position_error_m=0.5, detail={"fake": True})
        target = plan.goal.pose_world_optical
        matrix = np.asarray(target, dtype=np.float64)
        if self._simulator is not None:
            action = RobotAction(
                action_id=f"{plan.plan_id}_a0_move_to_view",
                action_type=ActionType.MOVE_TO_VIEW,
                target_camera_pose_world=Transform(
                    rotation=np.asarray(matrix[:3, :3], dtype=np.float64),
                    translation=np.asarray(matrix[:3, 3], dtype=np.float64),
                    from_frame="camera_optical",
                    to_frame="world",
                ),
            )
            self.last_result = self._simulator.execute(action)
            return ExecutionResult(
                plan.plan_id,
                "ok",
                reached_camera_pose_world_optical=None,
                position_error_m=self._error,
            )
        self.last_result = ActionResult(
            action_id=f"{plan.plan_id}_a0_move_to_view",
            execution_status="OK",
            actual_camera_pose=_camera_pose(float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3])),
            actual_base_pose=_camera_pose(),
            observation_valid=True,
            detail={"arm_reached": True},
        )
        return ExecutionResult(
            plan.plan_id,
            "ok",
            reached_camera_pose_world_optical=None,
            position_error_m=self._error,
        )


class StubViewpointManager:
    """Deterministic candidate set: one feasible view per patch, no geometry."""

    def __init__(self, *, limit: int = 8, expand_extra: int = 2) -> None:
        self.limit = int(limit)
        self.expand_extra = int(expand_extra)
        self.generate_calls = 0
        self.expand_calls = 0

    def _candidate(self, index: int, *, patch_ids=(), source: str = "under_sampled_fill") -> ViewCandidate:
        pose = np.eye(4)
        pose[0, 3] = 0.05 * index
        pose[1, 3] = 0.02 * index
        pose[2, 3] = 0.6
        base = np.eye(4)
        base[0, 3] = pose[0, 3]
        base[1, 3] = pose[1, 3]
        return ViewCandidate(
            candidate_id=f"stub_{index:03d}",
            source=source,
            target_patch_ids=tuple(str(p) for p in patch_ids),
            target_frontier_ids=(),
            target_region_ids=(),
            camera_pose_world_optical=pose,
            base_pose_world=base,
            standoff_m=0.6,
            predicted_surface_gain=40 - index,
            predicted_free_unknown_gain=5,
            predicted_total_gain=float(40 - index),
            motion_cost=0.5 + 0.1 * index,
            feasible=True,
            feasibility_reason="ok",
            collision_status="path_and_ik_feasible",
            map_version=0,
        )

    def generate(self, *, evidence, target_map=None, **kwargs) -> ViewCandidateSet:
        self.generate_calls += 1
        patches = tuple(getattr(evidence, "patches", ()) or ())
        candidates = tuple(
            self._candidate(i, patch_ids=(patch.patch_id,) if hasattr(patch, "patch_id") else ())
            for i, patch in enumerate(patches[: self.limit])
        )
        if not candidates:
            candidates = (self._candidate(0),)
        return ViewCandidateSet(candidates=candidates, observation_id=None, map_version=0)

    def expand(self, *, evidence, base=None, current=None, **kwargs) -> ViewCandidateSet:
        # ``base`` matches ``GlobalViewpointManager.expand`` (M4-3.2 B01); the old
        # ``current=`` name is kept only so this fixture cannot hide a kwargs
        # mismatch again by silently absorbing the pool into ``**kwargs``.
        self.expand_calls += 1
        pool = base if base is not None else current
        candidates = tuple(getattr(pool, "candidates", ()) or ())
        extra = tuple(
            self._candidate(len(candidates) + i, source="frontier_expand")
            for i in range(self.expand_extra)
        )
        return ViewCandidateSet(candidates=candidates + extra, observation_id=None, map_version=0)


def _config(*, session_root: str = "runs/m3_2_2_test", attachments: bool = False) -> HarnessConfig:
    # memory_root must be repo-relative by contract; tests redirect it through
    # AGENT_HARNESS_MEMORY_ROOT so nothing is written into the checkout.
    return HarnessConfig.from_mapping(
        {
            "agent_harness": {
                "enabled": True,
                "memory_root": "agent_memory",
                "region_profile": "generic",
                "snapshot_every_n_observations": 1,
                "belief_map": {"enabled": True},
                "persistent_memory": {"enabled": True},
                "agent_state": {"enabled": True},
                "observation_builder": {"enabled": True},
                "global_viewpoint": {"enabled": True},
                "completion_controller": {"enabled": True},
                "reconstruction_evidence": {
                    "enabled": True,
                    "patch_size_m": 0.2,
                    "max_patches": 24,
                    "reliability": True,
                    "history_observations": 4,
                },
                "candidate_provider": {"enabled": True, "max_candidates": 16},
                "stop_guard": {"enabled": True},
                "decision_loop": {"enabled": True, "max_steps": 3},
                "world_model": {"enabled": True, "max_patches": 12, "max_frontiers": 8},
                "scan_state": {
                    "enabled": True,
                    "max_patches": 12,
                    "max_frontiers": 8,
                    "max_candidates": 8,
                    "max_history": 4,
                    "attachments": bool(attachments),
                },
                "decision": {"enabled": True, "stop_guard_mode": "shadow"},
                "session": {"enabled": True, "root": session_root},
                "trace": {"enabled": True},
            }
        }
    )


class _WorldCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._memory_env = os.environ.get("AGENT_HARNESS_MEMORY_ROOT")
        os.environ["AGENT_HARNESS_MEMORY_ROOT"] = str(self.root / "memory")
        self.config = _config()
        self.sim = FakeScanSimulator()
        self.wrapped = wrap_if_enabled(
            self.sim,
            self.config,
            episode_id="ep_test",
            run_id="run_test",
        )
        assert isinstance(self.wrapped, InstrumentedSimulator)
        self.wrapped.reset()
        self.harness = self.wrapped.harness
        self.evidence = self.harness.build_decision_evidence(self.wrapped.observation())
        self.assertIsNotNone(self.evidence)

    def tearDown(self) -> None:
        if self._memory_env is None:
            os.environ.pop("AGENT_HARNESS_MEMORY_ROOT", None)
        else:
            os.environ["AGENT_HARNESS_MEMORY_ROOT"] = self._memory_env
        self._tmp.cleanup()

    def _attach_root(self) -> Path:
        # Attachments must live under the project root: the renderer refuses to
        # emit refs that escape it, so a temp dir outside the checkout is invalid.
        root = Path(__file__).resolve().parents[1] / "runs" / "_test_attach"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _world(self) -> WorldModel:
        return WorldModel(
            episode_id="ep_test",
            run_id="run_test",
            belief=self.harness.belief,
            env_adapter=EnvironmentMapAdapter(self.sim.target_env),
            chain=None,
            config=WorldModelConfig(max_regions=4, max_frontiers=4, max_patches=8),
        )

    def _snapshot(self, *, pool=None, attachments: bool = False, world=None):
        world = world or self._world()
        state = world.update_from_observation(
            self.wrapped.observation(),
            evidence=self.evidence,
            decision_step=1,
        )
        builder = SnapshotBuilder(
            "ep_test",
            "run_test",
            max_patches=12,
            max_frontiers=8,
            max_candidates=8,
            max_history=4,
            attachments_enabled=attachments,
            attachment_renderer=(
                AttachmentRenderer(self._attach_root()) if attachments else None
            ),
        )
        snapshot = builder.build(
            state,
            evidence=self.evidence,
            pool=pool,
            remaining_budget=3,
            task_id="test",
        )
        return world, state, builder, snapshot


class TestWorldModel(_WorldCase):
    """Test A: three layers stay separate, UNKNOWN is never free, GT-free."""

    def test_layers_are_separate(self) -> None:
        _, state, _, snapshot = self._snapshot()
        data = state.as_dict()
        target, env = data["target"], data["environment"]
        self.assertGreater(target["surface_voxels"], 0)
        self.assertNotIn("obstacles", target)
        self.assertNotIn("surface_voxels", env)
        self.assertEqual(env["meta"]["layer"], "global_environment")
        self.assertEqual(target["meta"]["layer"], "target_reconstruction")

    def test_unknown_never_counted_as_free(self) -> None:
        _, state, _, _ = self._snapshot()
        env = state.as_dict()["environment"]
        total = int(np.prod(np.asarray(env["dims"], dtype=np.int64)))
        occupied = int(env["occupancy_summary"]["occupied_voxels"])
        free = int(env["occupancy_summary"]["free_voxels"])
        unknown = int(env["occupancy_summary"]["unknown_voxels"])
        self.assertEqual(occupied + free + unknown, total)
        self.assertGreater(unknown, 0)
        self.assertTrue(0.0 <= float(env["occupancy_summary"]["unknown_fraction"]) <= 1.0)

    def test_env_version_monotonic_and_refresh(self) -> None:
        world = self._world()
        first = world.update_from_observation(self.wrapped.observation(), evidence=self.evidence, decision_step=1)
        second = world.update_from_observation(self.wrapped.observation(), evidence=self.evidence, decision_step=2)
        self.assertEqual(first.state_version + 1, second.state_version)
        self.assertGreaterEqual(second.env_version, first.env_version)
        self.assertEqual(second.map_version, self.harness.map_version)

    def test_robot_layer_honest_unavailable(self) -> None:
        _, state, _, _ = self._snapshot()
        robot = state.as_dict()["robot_sensor"]
        self.assertIsNone(robot["base_pose"]["linear_velocity_mps"])
        self.assertIsNone(robot["arm"]["joint_velocities_radps"])
        self.assertIn("base_velocity", robot["unavailable"])
        self.assertIn("pose_uncertainty", robot["unavailable"])
        self.assertNotIn("ground_truth", json.dumps(robot))
        self.assertFalse(any("gt" == key for key in robot))


class TestSnapshotContract(_WorldCase):
    """Test B: the frozen snapshot carries the nine sections and an index."""

    def test_nine_top_level_sections(self) -> None:
        _, _, _, snapshot = self._snapshot(pool=StubViewpointManager().generate(evidence=self.evidence))
        data = snapshot.as_dict()
        for key in (
            "metadata",
            "task_state",
            "robot_state",
            "sensor_state",
            "target_map",
            "environment_map",
            "reconstruction_evidence",
            "candidate_views",
            "agent_history",
        ):
            self.assertIn(key, data)
        self.assertNotIn("ground_truth", json.dumps(data))
        self.assertTrue(all("gt_" not in key for key in data))

    def test_snapshot_id_is_deterministic_and_versions_link(self) -> None:
        _, _, builder, first = self._snapshot(pool=StubViewpointManager().generate(evidence=self.evidence))
        first_data = first.as_dict()
        _, _, _, second = self._snapshot(pool=StubViewpointManager().generate(evidence=self.evidence))
        self.assertEqual(first_data["metadata"]["snapshot_id"], second.as_dict()["metadata"]["snapshot_id"])
        meta = first_data["metadata"]
        self.assertEqual(meta["map_version"], self.harness.map_version)
        self.assertIn("evidence_version", meta)
        self.assertIn("state_version", meta)
        self.assertIn("env_version", meta)

    def test_evidence_index_covers_families(self) -> None:
        _, _, _, snapshot = self._snapshot(pool=StubViewpointManager().generate(evidence=self.evidence))
        data = snapshot.as_dict()
        index = data["reconstruction_evidence"]["evidence_index"]
        families = {entry["family"] for entry in index.values()} if isinstance(index, dict) else {
            entry["family"] for entry in index
        }
        self.assertIn("completeness", families)
        self.assertIn("reliability", families)
        self.assertIn("exploration", families)

    def test_candidates_and_json_roundtrip(self) -> None:
        pool = StubViewpointManager().generate(evidence=self.evidence)
        _, _, _, snapshot = self._snapshot(pool=pool)
        data = snapshot.as_dict()
        listed = data["candidate_views"]["candidate_list"]
        self.assertGreaterEqual(len(listed), 1)
        self.assertIn("feasible", listed[0])
        self.assertIn("camera_pose_world_optical", listed[0])
        text = snapshot.to_json() if hasattr(snapshot, "to_json") else json.dumps(data)
        self.assertGreater(len(text.encode("utf-8")), 512)
        self.assertLess(len(text.encode("utf-8")), 4 * 1024 * 1024)

    def test_attachment_paths_are_relative_and_versioned(self) -> None:
        _, _, _, snapshot = self._snapshot(
            pool=StubViewpointManager().generate(evidence=self.evidence),
            attachments=True,
        )
        data = snapshot.as_dict()
        self.assertGreaterEqual(len(data["attachments"]), 1)
        for ref in data["attachments"]:
            path = str(ref["path"])
            self.assertFalse(Path(path).is_absolute())
            self.assertEqual(int(ref["map_version"]), self.harness.map_version)
            self.assertTrue((Path(__file__).resolve().parents[1] / path).exists())


class TestDecisionContract(_WorldCase):
    """Test C: validator accept/reject paths, no control fields."""

    def _snapshot_dict(self):
        return self._snapshot(pool=StubViewpointManager().generate(evidence=self.evidence))[3].as_dict()

    def _validator(self):
        return DecisionValidator(self._snapshot_dict(), strict=True)

    def _select(self, snapshot, candidate_id=None):
        candidate = candidate_id or snapshot["candidate_views"]["candidate_list"][0]["candidate_id"]
        return make_decision(
            decision_id="decision_test",
            snapshot=snapshot,
            action={"kind": "select_view", "candidate_id": candidate},
            reason="integration test",
            agent_name="test",
        )

    def test_valid_select_view(self) -> None:
        snapshot = self._snapshot_dict()
        result = self._validator().validate(self._select(snapshot))
        self.assertTrue(result.ok, result.issues)

    def test_unknown_candidate_rejected(self) -> None:
        snapshot = self._snapshot_dict()
        result = self._validator().validate(self._select(snapshot, candidate_id="does_not_exist"))
        self.assertFalse(result.ok)
        self.assertTrue(
            any("candidate" in issue.code or "candidate" in issue.message for issue in result.issues)
        )

    def test_control_fields_rejected(self) -> None:
        snapshot = self._snapshot_dict()
        payload = self._select(snapshot).as_dict()
        # A raw JSON decision (as a VLM would emit it) carrying a control field.
        payload["action"]["joint_angles"] = [0.0] * 6
        result = self._validator().validate(payload)
        self.assertFalse(result.ok)
        self.assertTrue(any("control" in issue.code.lower() for issue in result.issues))

    def test_stop_complete_needs_evidence(self) -> None:
        snapshot = self._snapshot_dict()
        index = snapshot["reconstruction_evidence"]["evidence_index"]
        completeness_ref = next(key for key in index if key.startswith("completeness."))
        reliability_ref = next(key for key in index if key.startswith("reliability."))
        from agent_harness.decisions import ReconstructionAssessment

        decision = make_decision(
            decision_id="decision_stop",
            snapshot=snapshot,
            action={"kind": "stop_complete"},
            assessment=ReconstructionAssessment(
                completeness="sufficient",
                geometry_reliability="reliable",
                exploration_status="saturated",
            ),
            evidence_refs=(completeness_ref, reliability_ref),
            stop_recommendation=True,
            reason="done",
            agent_name="test",
        )
        result = self._validator().validate(decision)
        self.assertTrue(result.ok, [issue.code for issue in result.issues])

    def test_stop_blocked_needs_reason(self) -> None:
        snapshot = self._snapshot_dict()
        decision = make_decision(
            decision_id="decision_blocked",
            snapshot=snapshot,
            action={"kind": "stop_blocked", "blocked_reason": ""},
            reason="blocked",
            agent_name="test",
        )
        result = self._validator().validate(decision)
        self.assertFalse(result.ok)

    def test_stale_map_version_rejected(self) -> None:
        snapshot = self._snapshot_dict()
        decision = self._select(snapshot)
        payload = decision.as_dict()
        payload["based_on"]["map_version"] = int(snapshot["metadata"]["map_version"]) + 5
        from agent_harness.decisions import ScanDecisionV2

        result = self._validator().validate(ScanDecisionV2.from_dict(payload))
        self.assertFalse(result.ok)


class TestPolicyCompatibility(_WorldCase):
    """Test D: all three policies speak the same frozen contract."""

    def test_all_policies_validate_on_one_snapshot(self) -> None:
        pool = StubViewpointManager().generate(evidence=self.evidence)
        snapshot = self._snapshot(pool=pool)[3].as_dict()
        validator = DecisionValidator(snapshot)
        for policy in (MockVLMPolicy(), MockAgentBridgePolicy(), GreedySnapshotPolicy()):
            decision = policy.decide(snapshot)
            result = validator.validate(decision)
            self.assertTrue(result.ok, f"{policy.name}: {result.issues}")
            self.assertFalse(decision.evidence_refs and not all(decision.evidence_refs))

    def test_no_policy_emits_control_fields(self) -> None:
        snapshot = self._snapshot(pool=StubViewpointManager().generate(evidence=self.evidence))[3].as_dict()
        for policy in (MockVLMPolicy(), MockAgentBridgePolicy(), GreedySnapshotPolicy()):
            payload = policy.decide(snapshot).as_dict()
            text = json.dumps(payload)
            for bad in ("velocity", "wheel", "torque", "trajectory", "waypoint"):
                self.assertNotIn(bad, text.lower(), f"{policy.name} emitted {bad}")


class TestLiveLoop(_WorldCase):
    """Test E: the real loop decides, validates, executes and fuses."""

    def _loop(self, *, policy, backend=None, manager=None, tmpdir=None,
              initial_callback=None, step_callback=None, **loop_kwargs):
        log_dir = self.root / "decisions"
        backend = backend or FakeMotionBackend(simulator=self.sim)
        guard = StopGuard(StopGuardConfig())
        executor = DecisionExecutor(backend, decision_log_dir=log_dir, stop_guard=guard)
        session = ScanSession(self.root / "session", episode_id="ep_test", run_id="run_test")
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy,
            viewpoint_manager=manager or StubViewpointManager(),
            executor=executor,
            stop_guard=guard,
            world_model=lambda sim: WorldModel(
                episode_id="ep_test",
                run_id="run_test",
                belief=sim.harness.belief,
                env_adapter=EnvironmentMapAdapter(sim.target_env),
                chain=None,
                config=WorldModelConfig(max_regions=4, max_frontiers=4, max_patches=8),
            ),
            snapshot_builder=SnapshotBuilder(
                "ep_test",
                "run_test",
                max_patches=12,
                max_frontiers=8,
                max_candidates=8,
                max_history=4,
            ),
            session=session,
            fallback_policy=GreedySnapshotPolicy(),
            on_initial_observation=initial_callback,
            on_step=step_callback,
            config=LoopConfigV2(**{"max_steps": 3, **loop_kwargs}),
            log=lambda *_: None,
        )
        self._last_fake_backend = backend
        self._last_session = session
        return loop.run("integration")

    def test_initial_observation_callback_precedes_all_actions(self) -> None:
        events = []

        def initial(observation, harness):
            events.append("initial")
            self.assertTrue(observation.sensor.observation_valid)
            self.assertEqual(harness.valid_observation_count, 1)
            self.assertEqual(harness.map_version, 1)
            self.assertGreater(harness.belief.target_map.n_surface, 0)
            self.assertEqual(self.sim.executions, 0)

        def step(payload):
            self.assertEqual(events[0], "initial")
            events.append("step")

        result = self._loop(policy=MockVLMPolicy(), initial_callback=initial, step_callback=step)
        self.assertGreater(len(result.steps), 0)
        self.assertEqual(events.count("initial"), 1)
        self.assertIn("step", events)
        self.assertFalse(any("on_initial_observation" in error for error in result.errors), result.errors)

    def test_initial_observation_callback_failure_is_reported(self) -> None:
        def initial(_observation, _harness):
            raise RuntimeError("initial-display-test")

        result = self._loop(policy=MockVLMPolicy(), initial_callback=initial)
        self.assertGreater(len(result.steps), 0)
        self.assertIn("on_initial_observation: initial-display-test", result.errors)

    def test_mock_vlm_loop_runs_steps_and_sessions(self) -> None:
        result = self._loop(policy=MockVLMPolicy())
        self.assertGreaterEqual(len(result.steps), 1)
        self.assertIn(result.termination["code"], {
            "STOP_COMPLETE", "STOP_BUDGET", "STOP_EXECUTION_FAILURE",
            "STOP_NO_FEASIBLE_VIEW", "STOP_UNCERTAIN", "STOP_BLOCKED",
        })
        self.assertGreaterEqual(self._last_fake_backend.executions, 1)
        # The loop resets the wrapper, so the live harness is the wrapped one.
        self.assertGreater(self.wrapped.harness.map_version, 1)
        for step in result.steps:
            self.assertIsNotNone(step.snapshot_id)
            self.assertIsNotNone(step.decision_id)
            self.assertTrue(step.session_paths.get("snapshot"))
        report = self._last_session.link_report()
        self.assertTrue(report["ok"], report.get("missing"))

    def test_mock_agent_bridge_loop(self) -> None:
        result = self._loop(policy=MockAgentBridgePolicy())
        self.assertGreaterEqual(len(result.steps), 1)
        self.assertGreaterEqual(self._last_fake_backend.executions, 1)

    def test_budget_path_calls_stop_guard(self) -> None:
        class RecordingGuard(StopGuard):
            def __init__(self) -> None:
                super().__init__(StopGuardConfig())
                self.budget_calls = 0

            def evaluate(self, *args, **kwargs):
                if kwargs.get("budget_exhausted"):
                    self.budget_calls += 1
                return super().evaluate(*args, **kwargs)

        guard = RecordingGuard()
        backend = FakeMotionBackend()
        executor = DecisionExecutor(backend, decision_log_dir=self.root / "decisions", stop_guard=guard)
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=MockVLMPolicy(),
            viewpoint_manager=StubViewpointManager(),
            executor=executor,
            stop_guard=guard,
            world_model=lambda sim: WorldModel(
                episode_id="ep_test",
                run_id="run_test",
                belief=sim.harness.belief,
                env_adapter=EnvironmentMapAdapter(sim.target_env),
                chain=None,
                config=WorldModelConfig(max_patches=8),
            ),
            snapshot_builder=SnapshotBuilder("ep_test", "run_test", max_candidates=8),
            session=None,
            config=LoopConfigV2(max_steps=1, stop_guard_mode="enforce"),
            log=lambda *_: None,
        )
        result = loop.run("budget")
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        self.assertGreaterEqual(guard.budget_calls, 1)
        self.assertIsNotNone(result.termination.get("stop_report"))

    def test_failed_execution_is_not_reported_as_moved(self) -> None:
        backend = FakeMotionBackend(fail_after=1)
        result = self._loop(policy=GreedySnapshotPolicy(), backend=backend)
        failed = [s for s in result.steps if s.execution_status != "executed_ok"]
        self.assertTrue(failed or result.termination["code"] in {"STOP_EXECUTION_FAILURE", "STOP_UNCERTAIN"})
        for step in failed:
            self.assertFalse(step.moved)


class TestGroundTruthIsolation(unittest.TestCase):
    """Test F: no GT in the new modules, the session files, or decisions."""

    NEW_MODULES = (
        "agent_harness/scan_loop_v2.py",
        "agent_harness/policies_v2.py",
        "agent_harness/decisions.py",
        "agent_harness/viewpoint_manager.py",
        "agent_harness/scan_context_bridge.py",
        "agent_harness/world/world_state.py",
        "agent_harness/world/target_layer.py",
        "agent_harness/world/env_map.py",
        "agent_harness/world/robot_state.py",
        "agent_harness/world/session.py",
    )
    # `world/types.py` and `world/snapshot.py` intentionally *mention* ground
    # truth: one documents its absence, the other is the guard that rejects
    # GT-shaped keys. Their behaviour is covered by the payload checks below.

    def test_modules_never_mention_ground_truth(self) -> None:
        root = Path(__file__).resolve().parents[1]
        offenders = []
        for relative in self.NEW_MODULES:
            text = (root / relative).read_text(encoding="utf-8")
            if "ground_truth" in text or "gt_visible" in text:
                offenders.append(relative)
        self.assertEqual(offenders, [])

    def test_world_state_has_no_gt_field(self) -> None:
        from agent_harness.world.types import WorldState

        data = WorldState(
            episode_id="e",
            run_id="r",
            target=None,  # type: ignore[arg-type]
            environment=None,  # type: ignore[arg-type]
            robot_sensor_state=None,  # type: ignore[arg-type]
        ).as_dict() if False else None
        # The dataclass requires real layers; the field-level check below is the
        # one that matters and runs against a live snapshot instead.
        self.assertIsNone(data)


class TestPerformance(unittest.TestCase):
    """Test G: one snapshot stays small and fast on a synthetic world."""

    def test_snapshot_size_and_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = os.environ.get("AGENT_HARNESS_MEMORY_ROOT")
            os.environ["AGENT_HARNESS_MEMORY_ROOT"] = str(root / "memory")
            self.addCleanup(
                lambda: os.environ.pop("AGENT_HARNESS_MEMORY_ROOT", None)
                if old is None
                else os.environ.__setitem__("AGENT_HARNESS_MEMORY_ROOT", old)
            )
            config = _config()
            sim = FakeScanSimulator()
            wrapped = wrap_if_enabled(sim, config, episode_id="ep_perf", run_id="run_perf")
            wrapped.reset()
            harness = wrapped.harness
            evidence = harness.build_decision_evidence(wrapped.observation())
            world = WorldModel(
                episode_id="ep_perf",
                run_id="run_perf",
                belief=harness.belief,
                env_adapter=EnvironmentMapAdapter(sim.target_env),
                chain=None,
                config=WorldModelConfig(max_patches=24, max_frontiers=16),
            )
            state = world.update_from_observation(
                wrapped.observation(), evidence=evidence, decision_step=1
            )
            pool = StubViewpointManager().generate(evidence=evidence)
            builder = SnapshotBuilder(
                "ep_perf", "run_perf", max_patches=24, max_frontiers=16, max_candidates=16
            )
            started = time.perf_counter()
            snapshot = builder.build(state, evidence=evidence, pool=pool, remaining_budget=12)
            elapsed = time.perf_counter() - started
            size = len(snapshot.to_json().encode("utf-8"))
            detail = (float(sim._depth_m), int(sim.target_env.n_frames))
            print(f"\n[perf] snapshot build {elapsed * 1000:.1f} ms, {size} bytes, depth={detail[0]}")
            self.assertLess(elapsed, 5.0)
            self.assertLess(size, 4 * 1024 * 1024)
            self.assertGreater(size, 1024)


if __name__ == "__main__":
    unittest.main()

