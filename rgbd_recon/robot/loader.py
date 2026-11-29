"""Isaac Sim loader for the UR10e arm and its wrist-mounted RGB-D camera."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

from ..sim.camera import CameraConfig, RGBDCamera
from ..transforms import (
    CAMERA_OPTICAL_FRAME,
    WORLD_FRAME,
    Transform,
    quaternion_wxyz_from_matrix,
)
from .camera_mount import TOOL_FRAME, tool_from_camera_usd
from .urdf_chain import DEFAULT_UR10E_URDF, UrdfChain, load_ur10e_chain

ROBOT_USD = Path(
    r"D:\isaac\sim62\Lib\site-packages\isaacsim\exts"
    r"\isaacsim.asset.transformer.rules\data\tests\ur10e\configuration\ur10e_physics.usd"
)


@dataclass(frozen=True)
class RobotConfig:
    usd_path: Path = ROBOT_USD
    urdf_path: Path = DEFAULT_UR10E_URDF
    mount_path: str = "/World/RobotMount"
    robot_path: str = "/World/RobotMount/UR10e"
    base_world_m: tuple[float, float, float] = (0.7, 0.0, 0.0)
    base_yaw_deg: float = 0.0
    camera_path: str = "/World/RobotMount/UR10e/wrist_3_link/RGBD_Camera"
    focal_length_m: float = 0.024
    horizontal_aperture_m: float = 0.036
    vertical_aperture_m: float = 0.027
    resolution_hw: tuple[int, int] = (240, 320)
    camera_mount_translation_m: tuple[float, float, float] = (0.0, 0.0, 0.08)


class RobotArm:
    """Articulation wrapper with an explicit base frame and FK chain."""

    def __init__(self, app, config: RobotConfig):
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, XformPrim
        from isaacsim.core.experimental.utils.stage import add_reference_to_stage

        self.app = app
        self.config = config
        self.stage = omni.usd.get_context().get_stage()
        self.chain: UrdfChain = load_ur10e_chain(config.urdf_path)

        self._mount = UsdGeom.Xform.Define(self.stage, config.mount_path)
        self._mount_x = UsdGeom.Xformable(self._mount)
        self._mount_x.AddTranslateOp().Set(Gf.Vec3d(*config.base_world_m))
        if abs(config.base_yaw_deg) > 1e-12:
            self._mount_x.AddRotateZOp().Set(float(config.base_yaw_deg))
        add_reference_to_stage(str(config.usd_path), config.robot_path)
        self.robot = Articulation(config.robot_path, reset_xform_op_properties=True)

        self.base_from_world = Transform(
            np.eye(3, dtype=np.float64),
            np.asarray(config.base_world_m, dtype=np.float64),
            "base_link",
            WORLD_FRAME,
        )
        self.camera = None
        self._camera_xform = None

    def initialize(self) -> None:
        """Create the wrist camera, start physics, and hold the measured pose."""
        import isaacsim.core.experimental.utils.app as app_utils

        self._create_camera()
        app_utils.play(commit=True)
        for _ in range(5):
            self.app.update()
        q = self.read_joint_positions()
        self.robot.set_dof_positions(q[None, :])
        self.robot.set_dof_position_targets(q[None, :])
        self.robot.set_dof_gains(stiffnesses=1.0e5, dampings=1.0e4)

    def _create_camera(self) -> None:
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from isaacsim.core.experimental.prims import XformPrim

        cam = RtxCamera(self.config.camera_path, tick_rate=30.0)
        cam.camera.set_focal_lengths(self.config.focal_length_m)
        cam.camera.set_apertures(
            horizontal_apertures=self.config.horizontal_aperture_m,
            vertical_apertures=self.config.vertical_aperture_m,
        )
        cam.camera.set_clipping_ranges(0.01, 100.0)

        mount = tool_from_camera_usd(self.config.camera_mount_translation_m)
        xform = XformPrim(self.config.camera_path, reset_xform_op_properties=True)
        xform.set_local_poses(
            translations=[mount.translation],
            orientations=[quaternion_wxyz_from_matrix(mount.rotation)],
        )
        self._camera_xform = xform
        self.camera = RGBDCamera.__new__(RGBDCamera)
        self.camera.config = CameraConfig(
            resolution_hw=self.config.resolution_hw,
            focal_length_m=self.config.focal_length_m,
            horizontal_aperture_m=self.config.horizontal_aperture_m,
            vertical_aperture_m=self.config.vertical_aperture_m,
        )
        self.camera._rtx_camera = cam
        self.camera._sensor = CameraSensor(
            cam,
            resolution=self.config.resolution_hw,
            annotators=["rgb", "distance_to_image_plane"],
        )
        self.camera._intrinsics = self.camera._read_intrinsics()
        self.camera._camera_pose = self.camera._read_camera_pose()
        self.camera.refresh()

    def read_joint_positions(self) -> np.ndarray:
        return self.robot.get_dof_positions().numpy()[0].astype(np.float64)

    def set_joint_targets(self, q) -> None:
        q = np.asarray(tuple(q), dtype=np.float64)
        if q.shape != (len(self.chain.revolute),):
            raise ValueError(f"expected {len(self.chain.revolute)} joints, got {q.shape}")
        self.robot.set_dof_position_targets(q[None, :])

    def move_to(self, q_target, steps: int = 120) -> None:
        """Drive to ``q_target`` through a linear joint-space path.

        This is a visibility/execution aid, not a collision-free planner.  A
        GUI session sees the arm move instead of teleporting to the final
        pose; the final state is the same command target.
        """
        if steps <= 0:
            raise ValueError("steps must be positive")
        q_target = np.asarray(tuple(q_target), dtype=np.float64)
        if q_target.shape != (len(self.chain.revolute),):
            raise ValueError(f"expected {len(self.chain.revolute)} joints, got {q_target.shape}")
        q_start = self.read_joint_positions()
        for index in range(1, int(steps) + 1):
            alpha = float(index) / float(steps)
            self.set_joint_targets(q_start + (q_target - q_start) * alpha)
            self.app.update()

    def step(self, updates: int = 1) -> None:
        for _ in range(updates):
            self.app.update()

    def base_from_tool(self, q=None) -> Transform:
        values = self.read_joint_positions() if q is None else np.asarray(q, dtype=np.float64)
        return self.chain.fk(values)

    def world_from_tool(self, q=None) -> Transform:
        return self.base_from_world.compose(self.base_from_tool(q))

    def camera_pose(self) -> Transform:
        from .camera_mount import tool_from_camera_optical

        return self.world_from_tool().compose(
            tool_from_camera_optical(self.config.camera_mount_translation_m)
        )

    def set_base_pose(self, position_world_m, yaw_deg: float = 0.0) -> None:
        self._mount_x.GetOrderedXformOps()
        self._mount_x.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*position_world_m))
        if abs(yaw_deg) > 1e-12:
            op = self._mount_x.GetPrim().GetAttribute("xformOp:rotateZ")
            if op:
                op.Set(float(yaw_deg))
        self.base_from_world = Transform(
            np.eye(3, dtype=np.float64),
            np.asarray(position_world_m, dtype=np.float64),
            "base_link",
            WORLD_FRAME,
        )
