"""Isaac Sim 6.2 differential-drive mobile base built on the Nova Carter asset.

The base is a real PhysX articulation: motion comes from velocity drives on the
left/right wheel joints.  The primary pose is always read back from the live
articulation root in the USD stage; this module never writes the root transform
during motion (only :meth:`DifferentialDrive.reset` places the base, and that
method is for initialization/testing, never for locomotion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rgbd_recon.transforms import WORLD_FRAME, Transform, matrix_from_quaternion_wxyz

from .kinematics import integrate_pose, twist_from_wheel_speeds

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Converted from isaacsim.asset.importer.urdf's Carter URDF with the local
# URDF importer (URDFImporterConfig, fix_base=False).  See
# probes/mobile_base_report.md for the audit trail.
CARTER_USD = PROJECT_ROOT / "assets" / "mobile_base" / "carter" / "carter.usda"

CARTER_PRIM_PATH = "/World/MobileBase/Carter"
CARTER_CHASSIS_PATH = CARTER_PRIM_PATH + "/Geometry/chassis_link"

# Carter URDF measurements: 0.240 m wheel radius, 2 * 0.31420517 m track.
CARTER_WHEEL_RADIUS_M = 0.24
CARTER_WHEEL_BASE_M = 2.0 * 0.31420517


@dataclass(frozen=True)
class DifferentialDriveConfig:
    """Geometry, joint names and control gains of one differential base."""

    chassis_path: str = CARTER_CHASSIS_PATH
    left_wheel_joint: str = "left_wheel"
    right_wheel_joint: str = "right_wheel"
    wheel_radius_m: float = CARTER_WHEEL_RADIUS_M
    wheel_base_m: float = CARTER_WHEEL_BASE_M
    max_wheel_speed_rad_s: float = 20.0
    wheel_damping: float = 1.0e3
    physics_dt_s: float = 1.0 / 60.0
    base_frame: str = "mobile_base"


def spawn_carter_base(
    *,
    usd_path: Path = CARTER_USD,
    prim_path: str = CARTER_PRIM_PATH,
    spawn_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.30),
    yaw_rad: float = 0.0,
) -> str:
    """Reference the converted Carter asset into the current stage.

    Selects the ``physics`` variant explicitly: the asset's first variant is
    ``mujoco``, which removes the PhysX angular drives from the wheel joints.
    The initial pose is written once, before simulation starts; this is asset
    placement, not locomotion.  Returns the chassis (articulation root) path.
    """
    import omni.usd
    from pxr import Gf, UsdGeom

    usd_path = Path(usd_path)
    if not usd_path.is_file():
        raise FileNotFoundError(f"Carter USD does not exist: {usd_path}")
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("no active USD stage; call this after SimulationApp boot")

    xform = UsdGeom.Xform.Define(stage, prim_path)
    prim = xform.GetPrim()
    prim.GetReferences().AddReference(usd_path.resolve().as_posix())

    variant_names = prim.GetVariantSets().GetVariantSet("Physics").GetVariantNames()
    if "physics" not in variant_names:
        raise RuntimeError(f"Carter asset has no 'physics' variant, found {variant_names}")
    prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physics")

    ops = UsdGeom.Xformable(prim)
    ops.ClearXformOpOrder()
    ops.AddTranslateOp().Set(Gf.Vec3d(*map(float, spawn_xyz_m)))
    if abs(float(yaw_rad)) > 1.0e-12:
        ops.AddRotateZOp().Set(math.degrees(float(yaw_rad)))

    chassis_path = prim_path + "/Geometry/chassis_link"
    if not stage.GetPrimAtPath(chassis_path):
        raise RuntimeError(f"chassis prim not found after reference: {chassis_path}")
    return chassis_path


class DifferentialDrive:
    """Velocity-driven differential base with read-only world pose and odometry.

    Usage::

        drive = DifferentialDrive(app, DifferentialDriveConfig())
        drive.initialize()
        app_utils.play(commit=True)
        drive.step(60)                       # settle on the ground
        drive.set_wheel_velocity(2.0, 2.0)   # both wheels forward
        drive.step(120)
        pose = drive.read_pose()             # actual USD world pose
        drive.stop()
    """

    def __init__(self, app, config: DifferentialDriveConfig | None = None) -> None:
        self.app = app
        self.config = config or DifferentialDriveConfig()
        if self.config.wheel_radius_m <= 0.0:
            raise ValueError("wheel_radius_m must be positive")
        if self.config.wheel_base_m <= 0.0:
            raise ValueError("wheel_base_m must be positive")
        self.articulation = None
        self._wheel_dof_indices: np.ndarray | None = None
        self._dt = float(self.config.physics_dt_s)
        self._sim_time = 0.0
        self._odom_xyyaw = (0.0, 0.0, 0.0)
        self._distance_m = 0.0

    def initialize(self) -> None:
        """Wrap the existing articulation and resolve the two wheel DOFs."""
        from isaacsim.core.experimental.prims import Articulation

        self.articulation = Articulation(self.config.chassis_path)
        indices = self.articulation.get_dof_indices(
            [self.config.left_wheel_joint, self.config.right_wheel_joint]
        )
        wheel_indices = np.asarray(indices.numpy(), dtype=np.int64).reshape(-1)
        if wheel_indices.size != 2:
            raise RuntimeError(
                f"expected 2 wheel DOFs, got {wheel_indices.size}; "
                f"dofs={self.articulation.dof_names}"
            )
        self._wheel_dof_indices = wheel_indices
        self._apply_wheel_gains()

        try:
            from isaacsim.core.simulation_manager import SimulationManager

            self._dt = float(SimulationManager.get_physics_dt())
        except Exception:  # pragma: no cover - older/newer API fallback
            self._dt = float(self.config.physics_dt_s)
        if not math.isfinite(self._dt) or self._dt <= 0.0:
            self._dt = float(self.config.physics_dt_s)

    def _require_initialized(self) -> None:
        if self.articulation is None or self._wheel_dof_indices is None:
            raise RuntimeError("DifferentialDrive.initialize() must be called first")

    def _apply_wheel_gains(self) -> None:
        # Velocity drive: zero stiffness, non-zero damping.
        self.articulation.set_dof_gains(
            stiffnesses=0.0,
            dampings=float(self.config.wheel_damping),
            dof_indices=self._wheel_dof_indices,
        )

    @property
    def wheel_dof_names(self) -> tuple[str, str]:
        return (self.config.left_wheel_joint, self.config.right_wheel_joint)

    @property
    def physics_dt(self) -> float:
        """Physics step (s) read from the active physics scene."""
        return self._dt

    @property
    def sim_time(self) -> float:
        """Integrated simulation time (s) advanced by :meth:`step`."""
        return self._sim_time

    def set_wheel_velocity(self, left_rad_s: float, right_rad_s: float) -> tuple[float, float]:
        """Command left/right wheel angular velocities (rad/s), clamped."""
        self._require_initialized()
        left = float(left_rad_s)
        right = float(right_rad_s)
        if not (math.isfinite(left) and math.isfinite(right)):
            raise ValueError(f"wheel speeds must be finite, got {left_rad_s}, {right_rad_s}")
        limit = float(self.config.max_wheel_speed_rad_s)
        left = max(-limit, min(limit, left))
        right = max(-limit, min(limit, right))
        self._apply_wheel_gains()
        self.articulation.set_dof_velocity_targets(
            np.asarray([[left, right]], dtype=np.float64),
            dof_indices=self._wheel_dof_indices,
        )
        return left, right

    def read_wheel_velocities(self) -> tuple[float, float]:
        """Measured left/right wheel joint velocities (rad/s)."""
        self._require_initialized()
        values = self.articulation.get_dof_velocities(dof_indices=self._wheel_dof_indices)
        array = np.asarray(values.numpy(), dtype=np.float64).reshape(-1)
        if array.size != 2:
            raise RuntimeError(f"expected 2 wheel velocities, got shape {array.shape}")
        return float(array[0]), float(array[1])

    def read_pose(self) -> Transform:
        """Actual ``T_world_from_base`` read from the live articulation root."""
        self._require_initialized()
        positions, orientations = self.articulation.get_world_poses()
        position = np.asarray(positions.numpy(), dtype=np.float64).reshape(-1, 3)[0]
        quaternion = np.asarray(orientations.numpy(), dtype=np.float64).reshape(-1, 4)[0]
        rotation = matrix_from_quaternion_wxyz(quaternion)
        return Transform(rotation, position, self.config.base_frame, WORLD_FRAME)

    def odometry_pose(self) -> tuple[float, float, float]:
        """Integrated ``(x, y, yaw)`` from measured wheel velocities."""
        return self._odom_xyyaw

    def distance_travelled(self) -> float:
        """Path length (m) accumulated by wheel odometry since reset."""
        return self._distance_m

    def step(self, updates: int = 1) -> Transform:
        """Advance ``updates`` simulation frames and integrate wheel odometry.

        The physics step is one ``app.update()`` call; ``dt`` is read from the
        active physics scene.  Odometry integrates the mid-point of the wheel
        velocities measured before/after each frame.
        """
        self._require_initialized()
        updates = int(updates)
        if updates <= 0:
            raise ValueError(f"updates must be positive, got {updates}")
        previous = np.asarray(self.read_wheel_velocities(), dtype=np.float64)
        for _ in range(updates):
            self.app.update()
            current = np.asarray(self.read_wheel_velocities(), dtype=np.float64)
            midpoint = 0.5 * (previous + current)
            self._integrate_odometry(float(midpoint[0]), float(midpoint[1]))
            previous = current
            self._sim_time += self._dt
        return self.read_pose()

    def _integrate_odometry(self, left_rad_s: float, right_rad_s: float) -> None:
        before = self._odom_xyyaw
        after = integrate_pose(
            before,
            left_rad_s,
            right_rad_s,
            self._dt,
            wheel_radius_m=self.config.wheel_radius_m,
            wheel_base_m=self.config.wheel_base_m,
        )
        travelled = math.hypot(after[0] - before[0], after[1] - before[1])
        self._odom_xyyaw = after
        self._distance_m += travelled

    def stop(self) -> None:
        """Zero both wheel velocity targets; the base coasts to rest."""
        self._require_initialized()
        self.articulation.set_dof_velocity_targets(
            np.zeros((1, 2), dtype=np.float64),
            dof_indices=self._wheel_dof_indices,
        )

    def reset(
        self,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.30),
        yaw_rad: float = 0.0,
        *,
        settle_updates: int = 0,
    ) -> Transform:
        """Place the base at a known pose and clear odometry.

        This is the only method that writes the articulation root pose.  It is
        meant for test setup/teardown, not for moving the robot.
        """
        self._require_initialized()
        self.stop()
        positions = np.asarray([position_m], dtype=np.float64)
        half = 0.5 * float(yaw_rad)
        orientations = np.asarray([[math.cos(half), 0.0, 0.0, math.sin(half)]], dtype=np.float64)
        self.articulation.set_world_poses(positions=positions, orientations=orientations)
        self.articulation.set_velocities(
            linear_velocities=np.zeros((1, 3), dtype=np.float64),
            angular_velocities=np.zeros((1, 3), dtype=np.float64),
        )
        self.articulation.set_dof_velocities(
            np.zeros((1, 2), dtype=np.float64),
            dof_indices=self._wheel_dof_indices,
        )
        for _ in range(int(settle_updates)):
            self.app.update()
        self._odom_xyyaw = (0.0, 0.0, 0.0)
        self._distance_m = 0.0
        self._sim_time = 0.0
        return self.read_pose()

    def base_twist(self) -> tuple[float, float]:
        """Current body twist ``(v, omega)`` from measured wheel speeds."""
        left, right = self.read_wheel_velocities()
        return twist_from_wheel_speeds(
            left,
            right,
            wheel_radius_m=self.config.wheel_radius_m,
            wheel_base_m=self.config.wheel_base_m,
        )
