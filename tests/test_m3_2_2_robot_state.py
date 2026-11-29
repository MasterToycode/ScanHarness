"""M3-2.2 robot & sensor layer: four transforms, honest gaps, no oracle pose."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agent_harness.motion_backend import ExecutionResult
from agent_harness.world import robot_state as robot_state_module
from agent_harness.world.robot_state import (
    CONSISTENCY_TOLERANCE_M,
    UNAVAILABLE_FROM_SIM,
    build_robot_sensor_state,
)
from agent_harness.world.types import STATUS_AVAILABLE, STATUS_DEGRADED
from m2b.platform.observation import (
    CameraPoseTriplet,
    ObservationBundle,
    RobotState,
    SensorFrame,
)
from rgbd_recon.robot.camera_mount import MOUNT_TRANSLATION_M, tool_from_camera_optical
from rgbd_recon.robot.urdf_chain import DEFAULT_UR10E_URDF, load_ur10e_chain
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics

#: Split so a grep for the oracle attribute finds it anywhere but here.
FORBIDDEN_ORACLE_KEY = "ground" + "_truth"


def _rotation_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _pose(x: float = 0.0, y: float = 0.0, z: float = 0.0, yaw: float = 0.0) -> Transform:
    return Transform(
        rotation=_rotation_z(yaw),
        translation=np.array([x, y, z], dtype=np.float64),
        from_frame="mobile_base",
        to_frame="world",
    )


def _camera_pose_over(base_pose: Transform) -> Transform:
    """``camera_optical -> world`` of an identity-FK arm on the mount plate.

    Matches :class:`FakeChain`'s identity ``base_from_tool`` so the default
    fixture is self-consistent (the four-transform check must pass).
    """
    plate = np.eye(4, dtype=np.float64)
    plate[:3, 3] = (0.05, 0.0, 0.42)
    matrix = base_pose.matrix() @ plate @ tool_from_camera_optical(MOUNT_TRANSLATION_M).matrix()
    return Transform.from_matrix(matrix, from_frame="camera_optical", to_frame="world")


def _intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(width=5, height=4, fx=10.0, fy=11.0, cx=2.0, cy=1.5)


def _sensor(camera_pose: Transform, *, depth_valid_pixels: int = 7, observation_valid: bool = True) -> SensorFrame:
    depth = np.full((4, 5), 1.0, dtype=np.float32)
    return SensorFrame(
        simulation_frame_id=3,
        timestamp=12.5,
        rgb=np.zeros((4, 5, 3), dtype=np.uint8),
        depth=depth,
        intrinsics=_intrinsics(),
        poses=CameraPoseTriplet(planned=None, actual=camera_pose, mapping=camera_pose),
        depth_valid_pixels=depth_valid_pixels,
        observation_valid=observation_valid,
    )


def _bundle(
    *,
    camera_pose: Transform | None = None,
    base_pose: Transform | None = None,
    q: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    base_from_arm: Transform | None = None,
    depth_valid_pixels: int = 7,
    observation_valid: bool = True,
) -> ObservationBundle:
    base_pose = _pose(1.0, 2.0, 0.3, 0.4) if base_pose is None else base_pose
    base_from_arm = _arm_mount() if base_from_arm is None else base_from_arm
    camera_pose = _camera_pose_over(base_pose) if camera_pose is None else camera_pose
    sensor = _sensor(camera_pose, depth_valid_pixels=depth_valid_pixels, observation_valid=observation_valid)
    robot = RobotState(
        base_pose=base_pose,
        camera_pose=camera_pose,
        joint_positions_rad=np.asarray(q, dtype=np.float64),
        base_from_arm=base_from_arm,
    )
    return ObservationBundle(episode_id="ep_test", sensor=sensor, robot=robot, camera_pose=camera_pose)


class FakeChain:
    """Minimal chain: fixed ``base_from_tool`` matrix plus URDF-style limits."""

    def __init__(
        self,
        base_from_tool: np.ndarray | None = None,
        *,
        lower: tuple[float, ...] = (-1.0, -2.0),
        upper: tuple[float, ...] = (1.0, 2.0),
        raise_exc: Exception | None = None,
    ) -> None:
        self._matrix = np.eye(4, dtype=np.float64) if base_from_tool is None else np.asarray(base_from_tool)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.raise_exc = raise_exc
        self.calls: list[tuple[float, ...]] = []

    def fk(self, q) -> Transform:
        self.calls.append(tuple(float(v) for v in q))
        if self.raise_exc is not None:
            raise self.raise_exc
        return Transform.from_matrix(self._matrix, from_frame="wrist_3_link", to_frame="base_link")


def _arm_mount() -> Transform:
    """Same constant as ``m2b.mobile.robot.ARM_MOUNT_TRANSLATION_M``."""
    return Transform.from_translation((0.05, 0.0, 0.42), from_frame="base_link", to_frame="mobile_base")


class TestFourTransformSelfCheck(unittest.TestCase):
    def test_chained_product_reproduces_fk_camera_pose(self) -> None:
        base_pose = _pose(1.25, -0.4, 0.31, yaw=0.7)
        arm_mount = _arm_mount()
        base_from_tool = np.eye(4, dtype=np.float64)
        base_from_tool[0, 3] = 0.3
        base_from_tool[2, 3] = -0.2
        chain = FakeChain(base_from_tool)
        fk_camera_pose = base_pose @ arm_mount @ chain.fk((0.0, 0.0)) @ tool_from_camera_optical(
            MOUNT_TRANSLATION_M
        )

        state = build_robot_sensor_state(
            _bundle(camera_pose=fk_camera_pose, base_pose=base_pose, base_from_arm=arm_mount),
            chain=chain,
        )

        self.assertEqual(
            set(state.transforms),
            {"world_from_base", "base_from_ee", "ee_from_camera", "world_from_camera"},
        )
        for matrix in state.transforms.values():
            self.assertEqual(np.asarray(matrix).shape, (4, 4))
        self.assertLess(state.consistency["max_abs_delta_m"], 1e-9)
        self.assertTrue(state.consistency["checked"])
        self.assertTrue(state.consistency["ok"])
        self.assertEqual(state.consistency["reference"], "robot.camera_pose")
        self.assertEqual(state.meta.status, STATUS_AVAILABLE)
        np.testing.assert_allclose(
            np.asarray(state.camera_pose_world_optical), fk_camera_pose.matrix(), atol=1e-12
        )

    def test_real_ur10e_chain_matches_platform_fk(self) -> None:
        if not DEFAULT_UR10E_URDF.exists():
            self.skipTest(f"UR10e URDF not installed at {DEFAULT_UR10E_URDF}")
        from m2b.mobile.robot import ARM_MOUNT_TRANSLATION_M

        chain = load_ur10e_chain()
        q = (0.0, -math.pi / 2.0, 0.0, -math.pi / 2.0, 0.0, 0.0)
        arm_mount = Transform.from_translation(
            ARM_MOUNT_TRANSLATION_M, from_frame=chain.base_frame, to_frame="mobile_base"
        )
        base_pose = _pose(1.25, -0.4, 0.31, yaw=0.7)
        # Exactly m2b.mobile.robot.camera_pose(): world_from_base @ base_from_arm @ fk(q) @ mount.
        fk_camera_pose = base_pose @ arm_mount @ chain.fk(q) @ tool_from_camera_optical(MOUNT_TRANSLATION_M)

        state = build_robot_sensor_state(
            _bundle(camera_pose=fk_camera_pose, base_pose=base_pose, q=q, base_from_arm=arm_mount),
            chain=chain,
        )

        self.assertLess(state.consistency["max_abs_delta_m"], 1e-9)
        self.assertTrue(state.consistency["ok"])
        self.assertIsNotNone(state.ee_pose_world)
        self.assertEqual(state.meta.status, STATUS_AVAILABLE)

    def test_disagreement_is_flagged_not_raised(self) -> None:
        base_pose = _pose(0.0, 0.0, 0.0, 0.0)
        arm_mount = _arm_mount()
        chain = FakeChain()
        right_pose = base_pose @ arm_mount @ chain.fk((0.0, 0.0)) @ tool_from_camera_optical(
            MOUNT_TRANSLATION_M
        )
        shifted = right_pose.matrix()
        shifted[0, 3] += 0.01
        wrong_pose = Transform.from_matrix(shifted, from_frame="camera_optical", to_frame="world")

        state = build_robot_sensor_state(
            _bundle(camera_pose=wrong_pose, base_pose=base_pose, base_from_arm=arm_mount), chain=chain
        )

        self.assertFalse(state.consistency["ok"])
        self.assertAlmostEqual(state.consistency["max_abs_delta_m"], 0.01, places=9)
        self.assertEqual(state.meta.status, STATUS_DEGRADED)
        self.assertTrue(any("self-check disagrees" in note for note in state.meta.notes))

    def test_without_chain_the_check_is_skipped_not_faked(self) -> None:
        bundle = _bundle()
        state = build_robot_sensor_state(bundle)

        self.assertFalse(state.consistency["checked"])
        self.assertIsNone(state.consistency["ok"])
        self.assertIsNone(state.consistency["max_abs_delta_m"])
        self.assertIsNone(state.transforms["world_from_camera"])
        self.assertIsNone(state.transforms["base_from_ee"])
        self.assertIsNotNone(state.transforms["ee_from_camera"])


class TestHonestUnavailable(unittest.TestCase):
    def test_velocities_and_covariance_are_none_never_zero(self) -> None:
        state = build_robot_sensor_state(_bundle(), chain=FakeChain())

        self.assertIsNone(state.base_velocity_mps)
        self.assertIsNone(state.base_angular_velocity_radps)
        self.assertIsNone(state.joint_velocities_radps)
        self.assertIsNone(state.pose_uncertainty_m)
        for name in UNAVAILABLE_FROM_SIM:
            self.assertIn(name, state.unavailable)
            self.assertIn(name, state.meta.unavailable)
        payload = state.as_dict()
        self.assertIsNone(payload["base_pose"]["linear_velocity_mps"])
        self.assertIsNone(payload["base_pose"]["angular_velocity_radps"])
        self.assertIsNone(payload["arm"]["joint_velocities_radps"])

    def test_no_chain_drops_only_ee_and_margin(self) -> None:
        state = build_robot_sensor_state(_bundle())

        self.assertIsNone(state.ee_pose_world)
        self.assertIsNone(state.joint_limit_margin_rad)
        self.assertIn("ee_pose", state.unavailable)
        self.assertIn("joint_limit_margin", state.unavailable)
        self.assertEqual(len(state.joint_positions_rad), 6)
        self.assertEqual(np.asarray(state.camera_pose_world_optical).shape, (4, 4))
        self.assertEqual(np.asarray(state.base_pose_world).shape, (4, 4))
        self.assertEqual(state.meta.status, STATUS_DEGRADED)

    def test_fk_failure_degrades_instead_of_raising(self) -> None:
        chain = FakeChain(raise_exc=ValueError("joint value outside URDF limits"))

        state = build_robot_sensor_state(_bundle(), chain=chain)

        self.assertIsNone(state.ee_pose_world)
        self.assertIsNone(state.joint_limit_margin_rad)
        self.assertIn("ee_pose", state.unavailable)
        self.assertEqual(state.meta.status, STATUS_DEGRADED)
        self.assertTrue(any("chain.fk failed" in note for note in state.meta.notes))
        self.assertEqual(np.asarray(state.camera_pose_world_optical).shape, (4, 4))

    def test_missing_depth_count_is_unavailable(self) -> None:
        bundle = _bundle()
        sensor = SimpleNamespace(
            timestamp=1.0,
            intrinsics=_intrinsics(),
            depth=None,
            depth_valid_pixels=None,
            observation_valid=False,
        )
        observation = SimpleNamespace(sensor=sensor, robot=bundle.robot, camera_pose=bundle.camera_pose)

        state = build_robot_sensor_state(observation)

        self.assertIsNone(state.depth_valid_ratio)
        self.assertIn("depth_valid_ratio", state.unavailable)
        self.assertFalse(state.observation_valid)


class TestBaseAndJoints(unittest.TestCase):
    def test_base_position_and_yaw(self) -> None:
        state = build_robot_sensor_state(_bundle(base_pose=_pose(1.0, 2.0, 0.5, yaw=math.pi / 2.0)))

        self.assertAlmostEqual(state.base_position_m[0], 1.0, places=12)
        self.assertAlmostEqual(state.base_position_m[1], 2.0, places=12)
        self.assertAlmostEqual(state.base_position_m[2], 0.5, places=12)
        self.assertAlmostEqual(state.base_yaw_rad, math.pi / 2.0, places=12)
        np.testing.assert_allclose(np.asarray(state.base_pose_world), _pose(1.0, 2.0, 0.5, math.pi / 2.0).matrix())

    def test_joint_positions_published_in_chain_order(self) -> None:
        q = (0.1, -0.2, 0.3, -0.4, 0.5, -0.6)
        state = build_robot_sensor_state(_bundle(q=q), chain=FakeChain(lower=(-1.0,) * 6, upper=(1.0,) * 6))

        self.assertEqual(state.joint_positions_rad, q)
        self.assertEqual(state.as_dict()["arm"]["joint_positions_rad"], list(q))

    def test_joint_limit_margin_is_the_smallest_distance_to_a_limit(self) -> None:
        chain = FakeChain(lower=(-1.0, -2.0), upper=(1.0, 2.0))

        state = build_robot_sensor_state(_bundle(q=(0.5, -1.5)), chain=chain)

        # min(0.5, 0.5) for joint 0 and min(0.5, 0.5) for joint 1.
        self.assertAlmostEqual(state.joint_limit_margin_rad, 0.5, places=12)

    def test_joint_limit_margin_mismatch_is_unavailable(self) -> None:
        chain = FakeChain(lower=(-1.0, -2.0), upper=(1.0, 2.0))

        state = build_robot_sensor_state(_bundle(q=(0.0, 0.0, 0.0)), chain=chain)

        self.assertIsNone(state.joint_limit_margin_rad)
        self.assertIn("joint_limit_margin", state.unavailable)
        self.assertIsNotNone(state.ee_pose_world)


class TestCameraSensor(unittest.TestCase):
    def test_intrinsics_are_scalars_only(self) -> None:
        state = build_robot_sensor_state(_bundle())

        self.assertEqual(set(state.camera_intrinsics), {"fx", "fy", "cx", "cy", "width", "height"})
        self.assertEqual(state.camera_intrinsics["width"], 5.0)
        self.assertEqual(state.camera_intrinsics["height"], 4.0)
        self.assertEqual(state.camera_extrinsics_translation_m, tuple(float(v) for v in MOUNT_TRANSLATION_M))
        self.assertAlmostEqual(state.camera_timestamp_s, 12.5, places=12)

    def test_depth_valid_ratio(self) -> None:
        state = build_robot_sensor_state(_bundle(depth_valid_pixels=5))

        self.assertAlmostEqual(state.depth_valid_ratio, 5.0 / 20.0, places=12)

    def test_zero_valid_pixels_is_zero_ratio_not_none(self) -> None:
        state = build_robot_sensor_state(_bundle(depth_valid_pixels=0))

        self.assertEqual(state.depth_valid_ratio, 0.0)

    def test_intrinsics_without_required_key_raise(self) -> None:
        bundle = _bundle()
        sensor = SimpleNamespace(
            timestamp=1.0,
            intrinsics=SimpleNamespace(fx=1.0, fy=1.0, cx=0.0, cy=0.0, width=5),
            depth=np.ones((4, 5), dtype=np.float32),
            depth_valid_pixels=1,
            observation_valid=True,
        )
        observation = SimpleNamespace(sensor=sensor, robot=bundle.robot, camera_pose=bundle.camera_pose)

        with self.assertRaises(ValueError):
            build_robot_sensor_state(observation)


class TestCommandedPoseAndExecution(unittest.TestCase):
    def test_commanded_pose_accepts_transform_and_matrix(self) -> None:
        passed = _pose(3.0, 0.0, 1.0, yaw=0.2)

        from_transform = build_robot_sensor_state(_bundle(), commanded_pose=passed)
        from_matrix = build_robot_sensor_state(_bundle(), commanded_pose=passed.matrix())

        np.testing.assert_allclose(np.asarray(from_transform.commanded_camera_pose_world_optical), passed.matrix())
        np.testing.assert_allclose(np.asarray(from_matrix.commanded_camera_pose_world_optical), passed.matrix())
        self.assertIsNone(build_robot_sensor_state(_bundle()).commanded_camera_pose_world_optical)

    def test_execution_dict_is_stored_verbatim(self) -> None:
        execution = {"status": "failed", "detail": {"reason": "base_tilt_exceeded"}, "attempt": 3}

        state = build_robot_sensor_state(_bundle(), execution=execution)

        self.assertEqual(state.last_execution, execution)
        self.assertEqual(state.execution_status, "failed")
        self.assertEqual(state.as_dict()["last_execution"]["detail"]["reason"], "base_tilt_exceeded")

    def test_execution_dataclass_is_flattened(self) -> None:
        result = ExecutionResult(plan_id="plan_0001", status="aborted", detail={"reason": "infeasible"})

        state = build_robot_sensor_state(_bundle(), execution=result)

        self.assertEqual(state.execution_status, "aborted")
        self.assertEqual(state.last_execution["plan_id"], "plan_0001")
        self.assertEqual(state.last_execution["detail"]["reason"], "infeasible")

    def test_frame_age_and_state_version_pass_through(self) -> None:
        state = build_robot_sensor_state(_bundle(), frame_age_steps=2, state_version=7)

        self.assertEqual(state.frame_age_steps, 2)
        self.assertEqual(state.meta.version, 7)
        self.assertIsNone(build_robot_sensor_state(_bundle()).frame_age_steps)


class TestSerialisationAndGuards(unittest.TestCase):
    def _payload(self) -> dict:
        return build_robot_sensor_state(_bundle(), chain=FakeChain()).as_dict()

    def test_as_dict_is_json_serialisable(self) -> None:
        payload = self._payload()

        text = json.dumps(payload)
        self.assertIsInstance(text, str)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "robot_sensor.json"
            path.write_text(text, encoding="utf-8")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["meta"]["layer"], "robot_sensor")

    def test_no_oracle_pose_key_anywhere_in_payload(self) -> None:
        text = json.dumps(self._payload())

        self.assertNotIn(FORBIDDEN_ORACLE_KEY, text)
        self.assertNotIn("gt", json.dumps(self._payload()["camera"]))

    def test_module_never_reads_oracle_pose_and_imports_no_isaac(self) -> None:
        source = Path(robot_state_module.__file__).read_text(encoding="utf-8")

        self.assertNotIn(FORBIDDEN_ORACLE_KEY, source)
        self.assertNotIn("isaacsim", source)
        self.assertNotIn("import omni", source)

    def test_duck_typed_observation_is_supported(self) -> None:
        bundle = _bundle()
        observation = SimpleNamespace(
            sensor=bundle.sensor, robot=bundle.robot, camera_pose=bundle.camera_pose
        )

        state = build_robot_sensor_state(observation, chain=FakeChain())

        self.assertTrue(state.consistency["ok"])
        self.assertEqual(state.meta.source, "types.SimpleNamespace")
        self.assertEqual(state.joint_positions_rad, (0.0,) * 6)

    def test_consistency_tolerance_is_one_micrometre(self) -> None:
        self.assertEqual(CONSISTENCY_TOLERANCE_M, 1e-6)


if __name__ == "__main__":
    unittest.main()
