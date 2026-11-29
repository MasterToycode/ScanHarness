"""UR10e arm and wrist-mounted RGB-D camera fixed to the differential base.

``MobileManipulator`` owns the composite: the UR10e asset is referenced under
the Carter chassis link, its world-base joint is disabled, and a fixed joint
attaches the arm base to the chassis.  PhysX therefore sees one articulation:
four Carter joints plus six arm joints.  The class exposes the base pose and
the FK camera pose; it deliberately does not do any NBV planning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rgbd_recon.robot.camera_mount import MOUNT_TRANSLATION_M, tool_from_camera_optical
from rgbd_recon.robot.loader import ROBOT_USD, RobotConfig
from rgbd_recon.robot.urdf_chain import DEFAULT_UR10E_URDF, UrdfChain, load_ur10e_chain
from rgbd_recon.transforms import (
    CAMERA_OPTICAL_FRAME,
    CAMERA_USD_FRAME,
    WORLD_FRAME,
    Transform,
    matrix_from_quaternion_wxyz,
    quaternion_wxyz_from_matrix,
    usd_from_optical,
)
from rgbd_recon.types import CameraIntrinsics

from .base import (
    CARTER_CHASSIS_PATH,
    DifferentialDrive,
    DifferentialDriveConfig,
    spawn_carter_base,
)

# Mounting plate on top of the Carter chassis (chassis frame, metres).
ARM_MOUNT_TRANSLATION_M = (0.05, 0.0, 0.42)
ARM_MOUNT_YAW_RAD = 0.0

# A folded ready pose: keeps the arm near the chassis instead of fully upright.
ARM_HOME_RAD = (0.0, -math.pi / 2.0, 0.0, -math.pi / 2.0, 0.0, 0.0)

# The Carter platform alone is statically marginal once a 32.7 kg UR10e is
# mounted on its deck: its only rear support is behind the drive axle, so the
# combined centre of mass sits in front of the wheel contact line and the base
# slowly tips forward.  A passive low-friction ball caster ahead of the drive
# wheels extends the support polygon without adding actuation.
FRONT_CASTER_X_M = 0.34
FRONT_CASTER_Z_M = -0.185
FRONT_CASTER_RADIUS_M = 0.05
FRONT_CASTER_MASS_KG = 0.2
FRONT_CASTER_FRICTION = 0.02


class _MobileCaptureCamera:
    """Adapter that gives ``rgbd_recon.sim.capture`` its expected interface."""

    def __init__(self, camera, resolution_hw: tuple[int, int]):
        from types import SimpleNamespace

        from isaacsim.sensors.experimental.rtx import CameraSensor

        self.camera = camera
        self.config = SimpleNamespace(resolution_hw=tuple(int(v) for v in resolution_hw))
        self.sensor = CameraSensor(
            camera,
            resolution=self.config.resolution_hw,
            annotators=["rgb", "distance_to_image_plane", "semantic_segmentation"],
        )
        height, width = self.config.resolution_hw
        fl = float(np.asarray(camera.camera.get_focal_lengths()).reshape(-1)[0])
        ha, va = np.asarray(camera.camera.get_apertures()).reshape(-1)[:2]
        self.intrinsics = CameraIntrinsics(
            width=width,
            height=height,
            fx=fl / float(ha) * width,
            fy=fl / float(va) * height,
            cx=(width - 1) * 0.5,
            cy=(height - 1) * 0.5,
        )
        self._pose: Transform | None = None
        self.refresh()

    def refresh(self) -> None:
        positions, orientations = self.camera.get_world_poses()
        pose = Transform(
            matrix_from_quaternion_wxyz(np.asarray(orientations[0], dtype=np.float64)),
            np.asarray(positions[0], dtype=np.float64),
            CAMERA_USD_FRAME,
            WORLD_FRAME,
        ).compose(usd_from_optical())
        self._pose = pose

    @property
    def camera_pose(self) -> Transform:
        if self._pose is None:
            self.refresh()
        return self._pose

    def semantic_labels(self):
        """Return ``(H,W)`` semantic class ids and the annotator label map.

        The labels are an instance/semantic perception input, not geometry
        ground truth: they only say which class produced each visible pixel.
        """
        data, info = self.sensor.get_data("semantic_segmentation")
        if data is None:
            return None, info
        arr = data.numpy() if hasattr(data, "numpy") else np.asarray(data)
        arr = np.asarray(arr)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        return arr.astype(np.int32, copy=False), info


@dataclass(frozen=True)
class ManipulatorConfig:
    """Asset and mounting parameters for the arm on the mobile base."""

    arm_usd: Path = ROBOT_USD
    urdf_path: Path = DEFAULT_UR10E_URDF
    mount_translation_m: tuple[float, float, float] = ARM_MOUNT_TRANSLATION_M
    mount_yaw_rad: float = ARM_MOUNT_YAW_RAD
    home_joints_rad: tuple[float, ...] = ARM_HOME_RAD
    arm_stiffness: float = 1.0e4
    arm_damping: float = 1.0e3
    camera_focal_length_m: float = 0.024
    camera_horizontal_aperture_m: float = 0.036
    camera_vertical_aperture_m: float = 0.027
    camera_resolution_hw: tuple[int, int] = (240, 320)
    camera_mount_translation_m: tuple[float, float, float] = MOUNT_TRANSLATION_M
    front_caster_x_m: float = FRONT_CASTER_X_M
    front_caster_z_m: float = FRONT_CASTER_Z_M
    front_caster_radius_m: float = FRONT_CASTER_RADIUS_M
    front_caster_mass_kg: float = FRONT_CASTER_MASS_KG
    front_caster_friction: float = FRONT_CASTER_FRICTION


class MobileManipulator:
    """Carter chassis + UR10e arm + wrist camera as one PhysX articulation."""

    def __init__(
        self,
        app,
        *,
        drive_config: DifferentialDriveConfig | None = None,
        config: ManipulatorConfig | None = None,
    ) -> None:
        self.app = app
        self.config = config or ManipulatorConfig()
        self.drive_config = drive_config or DifferentialDriveConfig()
        if self.drive_config.chassis_path != CARTER_CHASSIS_PATH:
            raise ValueError(
                "MobileManipulator expects the default Carter chassis path "
                f"{CARTER_CHASSIS_PATH!r}, got {self.drive_config.chassis_path!r}"
            )
        self.drive = DifferentialDrive(app, self.drive_config)
        self.chain: UrdfChain = load_ur10e_chain(self.config.urdf_path)
        if len(self.chain.revolute) != 6:
            raise RuntimeError(f"expected 6 arm joints, got {len(self.chain.revolute)}")

        self.mount_path = f"{self.drive_config.chassis_path}/arm_mount"
        self.arm_base_path = self.mount_path + "/base_link"
        self.camera_path = self.mount_path + "/wrist_3_link/RGBD_Camera"
        self.camera = None
        self._initialized = False
        self._arm_dof_indices: np.ndarray | None = None
        self._base_from_arm = self._make_base_from_arm()

    def _make_base_from_arm(self) -> Transform:
        rotation = np.eye(3, dtype=np.float64)
        if abs(float(self.config.mount_yaw_rad)) > 1.0e-12:
            c, s = math.cos(float(self.config.mount_yaw_rad)), math.sin(float(self.config.mount_yaw_rad))
            rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return Transform(
            rotation,
            np.asarray(self.config.mount_translation_m, dtype=np.float64),
            self.chain.base_frame,
            self.drive_config.base_frame,
        )

    def initialize(self) -> None:
        """Mount the arm, build the drive wrapper/camera, and start physics."""
        if self._initialized:
            raise RuntimeError("MobileManipulator.initialize() already called")
        self._attach_arm()
        self.drive.initialize()
        self._arm_dof_indices = np.asarray(
            self.drive.articulation.get_dof_indices(self.chain.joint_names).numpy(),
            dtype=np.int64,
        ).reshape(-1)
        if self._arm_dof_indices.size != len(self.chain.revolute):
            raise RuntimeError(
                f"expected {len(self.chain.revolute)} arm DOFs, got {self._arm_dof_indices.size}; "
                f"dofs={self.drive.articulation.dof_names}"
            )
        self._create_camera()
        self._initialized = True

        import isaacsim.core.experimental.utils.app as app_utils

        app_utils.play(commit=True)
        # Raising the arm from its stretched UR zero pose to the upright home
        # pose reacts on the (now movable) chassis.  Move it with soft gains
        # first so the base does not get kicked over, then hold stiffly.
        self._ramp_home()
        self.drive.articulation.set_dof_gains(
            stiffnesses=float(self.config.arm_stiffness),
            dampings=float(self.config.arm_damping),
            dof_indices=self._arm_dof_indices,
        )
        self.hold_home(updates=5)

    def _ramp_home(self, stages: int = 4, updates_per_stage: int = 45) -> None:
        """Move the arm to ``home_joints_rad`` without an impulsive reaction."""
        self.drive.articulation.set_dof_gains(
            stiffnesses=1.0e3,
            dampings=1.0e2,
            dof_indices=self._arm_dof_indices,
        )
        start = self.read_joint_positions()
        target = np.asarray(self.config.home_joints_rad, dtype=np.float64)
        for stage in range(1, int(stages) + 1):
            fraction = stage / float(stages)
            self.drive.articulation.set_dof_position_targets(
                (start + fraction * (target - start))[None, :],
                dof_indices=self._arm_dof_indices,
            )
            for _ in range(int(updates_per_stage)):
                self.app.update()
        final_error = float(np.max(np.abs(self.read_joint_positions() - target)))
        if final_error > 0.1:
            raise RuntimeError(f"arm did not reach its home pose, max error {final_error:.3f} rad")

    def _attach_arm(self) -> None:
        from isaacsim.core.experimental.utils.stage import add_reference_to_stage
        from pxr import Gf, UsdGeom, UsdPhysics

        import omni.usd

        arm_usd = Path(self.config.arm_usd)
        if not arm_usd.is_file():
            raise FileNotFoundError(f"UR10e USD does not exist: {arm_usd}")
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("no active USD stage")

        add_reference_to_stage(arm_usd.resolve().as_posix(), self.mount_path)
        mount = UsdGeom.Xform.Define(stage, self.mount_path)
        xform = UsdGeom.Xformable(mount.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, self.config.mount_translation_m)))
        if abs(float(self.config.mount_yaw_rad)) > 1.0e-12:
            xform.AddRotateZOp().Set(math.degrees(float(self.config.mount_yaw_rad)))

        # The UR10e asset is authored as a world-fixed arm: its root_joint is a
        # fixed joint from the world to base_link and carries the articulation
        # root API.  Re-target that joint at the chassis instead of authoring a
        # second joint, so PhysX sees one connected tree (Carter joints + arm
        # joints) and the arm base rides on the mobile base.
        root_joint = stage.GetPrimAtPath(self.mount_path + "/root_joint")
        if not root_joint:
            raise RuntimeError(f"UR10e root_joint not found at {self.mount_path}/root_joint")
        root_joint.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        joint = UsdPhysics.FixedJoint(root_joint)
        joint.GetBody0Rel().SetTargets([self.drive_config.chassis_path])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, self.config.mount_translation_m)))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        if not stage.GetPrimAtPath(self.arm_base_path):
            raise RuntimeError(f"UR10e base_link not found at {self.arm_base_path}")

        self._add_front_caster()

    def _add_front_caster(self) -> None:
        """Add the passive ball caster that keeps the loaded base upright."""
        from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

        import omni.usd

        stage = omni.usd.get_context().get_stage()
        caster_path = "/World/MobileBase/front_caster"
        UsdGeom.Scope.Define(stage, "/World/MobileBase/Physics")

        body = UsdGeom.Xform.Define(stage, caster_path)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr().Set(float(self.config.front_caster_mass_kg))

        sphere = UsdGeom.Sphere.Define(stage, caster_path + "/geometry")
        sphere.CreateRadiusAttr().Set(float(self.config.front_caster_radius_m))
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())

        material = UsdShade.Material.Define(stage, "/World/MobileBase/Physics/low_friction")
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)
        material_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        material_api.CreateDynamicFrictionAttr().Set(float(self.config.front_caster_friction))
        material_api.CreateStaticFrictionAttr().Set(float(self.config.front_caster_friction))
        material_api.CreateRestitutionAttr().Set(0.0)

        joint = UsdPhysics.FixedJoint.Define(
            stage, "/World/MobileBase/Physics/front_caster_joint"
        )
        joint.GetBody0Rel().SetTargets([self.drive_config.chassis_path])
        joint.GetBody1Rel().SetTargets([caster_path])
        joint.CreateLocalPos0Attr().Set(
            Gf.Vec3f(
                float(self.config.front_caster_x_m),
                0.0,
                float(self.config.front_caster_z_m),
            )
        )
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    def _create_camera(self) -> None:
        from isaacsim.sensors.experimental.rtx import RtxCamera
        from pxr import Gf, UsdGeom

        import omni.usd

        from rgbd_recon.robot.camera_mount import tool_from_camera_usd

        camera = RtxCamera(self.camera_path, tick_rate=30.0)
        camera.camera.set_focal_lengths(self.config.camera_focal_length_m)
        camera.camera.set_apertures(
            horizontal_apertures=self.config.camera_horizontal_aperture_m,
            vertical_apertures=self.config.camera_vertical_aperture_m,
        )
        camera.camera.set_clipping_ranges(0.01, 100.0)
        mount = tool_from_camera_usd(self.config.camera_mount_translation_m)
        quaternion = quaternion_wxyz_from_matrix(mount.rotation)
        # Author the mount in USD (not only in Fabric): the probe and the FK
        # check read the camera pose back with ComputeLocalToWorldTransform.
        # RtxCamera ships double-precision xform ops; reuse them so the op
        # precision stays consistent.
        stage = omni.usd.get_context().get_stage()
        xformable = UsdGeom.Xformable(stage.GetPrimAtPath(self.camera_path))
        existing = list(xformable.GetOrderedXformOps())
        translate_op = next(
            (op for op in existing if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None
        )
        orient_op = next(
            (op for op in existing if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None
        )
        if translate_op is None:
            translate_op = xformable.AddTranslateOp()
        if orient_op is None:
            orient_op = xformable.AddOrientOp()
        double = UsdGeom.XformOp.PrecisionDouble
        translation = [float(v) for v in mount.translation]
        if translate_op.GetPrecision() == double:
            translate_op.Set(Gf.Vec3d(*translation))
        else:
            translate_op.Set(Gf.Vec3f(*translation))
        if orient_op.GetPrecision() == double:
            orient_op.Set(Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*map(float, quaternion[1:]))))
        else:
            orient_op.Set(Gf.Quatf(float(quaternion[0]), Gf.Vec3f(*map(float, quaternion[1:]))))
        xformable.SetXformOpOrder([translate_op, orient_op])
        self.camera = camera
        self.capture_camera = _MobileCaptureCamera(camera, self.config.camera_resolution_hw)

    def _require_initialized(self) -> None:
        if not self._initialized or self._arm_dof_indices is None:
            raise RuntimeError("MobileManipulator.initialize() must be called first")

    def read_joint_positions(self) -> np.ndarray:
        """Measured six arm joint positions (rad), in URDF chain order."""
        self._require_initialized()
        values = self.drive.articulation.get_dof_positions(dof_indices=self._arm_dof_indices)
        return np.asarray(values.numpy(), dtype=np.float64).reshape(-1)

    def set_joint_targets(self, q) -> None:
        """Command arm joint positions (rad) after checking URDF limits."""
        self._require_initialized()
        values = np.asarray(tuple(q), dtype=np.float64)
        if values.shape != (len(self.chain.revolute),):
            raise ValueError(f"expected {len(self.chain.revolute)} joints, got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError("joint targets must be finite")
        if np.any(values < self.chain.lower - 1e-9) or np.any(values > self.chain.upper + 1e-9):
            raise ValueError("joint target outside URDF limits")
        self.drive.articulation.set_dof_position_targets(
            values[None, :], dof_indices=self._arm_dof_indices
        )

    def hold_home(self, updates: int = 5) -> None:
        """Command the folded ready pose and advance a few frames."""
        self._require_initialized()
        self.set_joint_targets(self.config.home_joints_rad)
        for _ in range(int(updates)):
            self.app.update()

    def world_from_base(self) -> Transform:
        """Actual ``T_world_from_mobile_base`` (read-only live pose)."""
        return self.drive.read_pose()

    def base_from_arm(self) -> Transform:
        """``T_mobile_base_from_ur10e_base`` from the mounting plate."""
        return self._base_from_arm

    def world_from_tool(self, q=None) -> Transform:
        """FK ``T_world_from_wrist_3_link`` including the mobile base pose."""
        self._require_initialized()
        values = self.read_joint_positions() if q is None else np.asarray(q, dtype=np.float64)
        return self.world_from_base().compose(self._base_from_arm).compose(self.chain.fk(values))

    def camera_pose(self, q=None) -> Transform:
        """FK ``T_world_from_camera_optical`` for the wrist camera."""
        tool_from_camera = tool_from_camera_optical(self.config.camera_mount_translation_m)
        return self.world_from_tool(q).compose(tool_from_camera)

    def camera_usd_pose(self) -> Transform:
        """Actual USD camera prim world pose (``camera_usd`` frame, GT only)."""
        return self._usd_world_pose(self.camera_path, "camera_usd")

    def tool_usd_pose(self) -> Transform:
        """Actual USD ``wrist_3_link`` world pose (diagnostics only)."""
        return self._usd_world_pose(self.mount_path + "/wrist_3_link", self.chain.tool_frame)

    def _usd_world_pose(self, prim_path: str, frame: str) -> Transform:
        from pxr import UsdGeom

        import omni.usd

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim:
            raise RuntimeError(f"prim missing at {prim_path}")
        matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        translation = np.array(matrix.ExtractTranslation(), dtype=np.float64)
        # USD/Gf matrices act on row vectors (p' = p @ M), so the upper-left
        # 3x3 is the transpose of the usual column-vector rotation.
        rotation = np.array(matrix.ExtractRotationMatrix(), dtype=np.float64).T
        return Transform(rotation, translation, frame, WORLD_FRAME)


def spawn_mobile_manipulator(
    app,
    *,
    drive_config: DifferentialDriveConfig | None = None,
    config: ManipulatorConfig | None = None,
    spawn_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.30),
    yaw_rad: float = 0.0,
) -> MobileManipulator:
    """Spawn the Carter base and initialize the arm on it.

    The base must not be simulated yet: the arm reference, disabled world joint
    and fixed mount joint are authored before ``PhysicsScene`` starts.  This
    function only places the asset; all later motion is wheel-driven.
    """
    spawn_carter_base(spawn_xyz_m=spawn_xyz_m, yaw_rad=yaw_rad)
    manipulator = MobileManipulator(app, drive_config=drive_config, config=config)
    manipulator.initialize()
    return manipulator
