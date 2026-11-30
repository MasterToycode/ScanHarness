"""Isaac Sim backend for the modular scanning platform.

This module is the executable side of ``m2b/platform``: it turns a
:class:`~m2b.platform.action.RobotAction` into real wheel/joint motion in the
S3 workcell and turns the resulting RGB-D sample into an
:class:`~m2b.platform.observation.ObservationBundle`.

Contract notes
--------------
* **One process == one episode.**  :meth:`IsaacScanSimulator.reset` builds the
  workcell, spawns the mobile manipulator and fuses the bootstrap frame.  There
  is deliberately no scene-reset path that teleports the base, so a second
  ``reset`` raises instead of silently rewinding physics.
* **Real motion only.**  The base moves through
  :meth:`m2b.mobile.base.DifferentialDrive.set_wheel_velocity` plus
  ``app.update`` loops; the arm moves through joint targets.  The only root-pose
  writer in the repo is ``DifferentialDrive.reset`` and this adapter never
  calls it.
* **The map is fused from the actual FK pose.**  ``build_sensor_frame`` puts
  the FK pose in ``poses.mapping``; the planned pose is recorded next to it so
  plan-vs-actual error is measurable rather than assumed.
* **Isaac is imported lazily**, so importing this module (tests, tooling)
  never boots ``SimulationApp``.

The module-level helpers are pure NumPy and carry the parts of the motion /
labelling logic that are worth testing without a simulator.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from rgbd_recon.geometry import reconstruct_frame
from rgbd_recon.io import (
    save_depth_npy,
    save_depth_vis_png,
    save_intrinsics_json,
    save_pointcloud_ply,
    save_rgb_png,
    write_json,
)
from rgbd_recon.robot.camera_mount import (
    camera_optical_from_look_at,
    tool_from_camera_optical,
)
from rgbd_recon.sim.capture import capture_frame
from rgbd_recon.transforms import (
    CAMERA_OPTICAL_FRAME,
    WORLD_FRAME,
    Transform,
)
from rgbd_recon.types import PointCloud

from ..mapping.target_env import (
    CLASS_TARGET,
    TargetEnvMap,
    class_ids_from_instances,
)
from ..mapping.voxel_map import MapSpec
from ..motion.astar import BasePath, GridSpec
from ..mobile.trace import MotionTracer

from .action import ActionResult, ActionType, RobotAction
from .camera_pipeline import RawCapture, build_sensor_frame
from .observation import ObservationBundle, RobotState, SensorFrame
from .physics_audit import audit_step
from .quality import QualityConfig
from .safety import ViewSafetyConfig, ViewSafetyResult, ViewSafetyValidator
from .target_mask import TargetMaskResult, TargetMaskSource

MOBILE_BASE_FRAME = "mobile_base"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_USD = PROJECT_ROOT / "assets" / "m2b1" / "m2b1_workcell.usd"

#: Arm mounting offset from the URDF ``base_link`` origin, in the mobile-base
#: frame.  The URDF chain parsed by ``rgbd_recon.robot.urdf_chain`` starts at
#: the arm's own ``base_link`` and therefore has no chassis mounting plate:
#: without this offset the shoulder sits at z~=0.18 m instead of ~=0.60 m.
#: Value measured 2026-11-30 from the four recorded scan episodes by solving
#: the recorded camera poses against URDF FK (residual 0.0 m on the D episodes,
#: <=1 cm on H); see ``docs/M5_PHYSICAL_AUDIT_20261130.md``.  It equals
#: ``m2b.mobile.robot.ARM_MOUNT_TRANSLATION_M``; it is repeated here so the
#: audit does not depend on a live robot object.  The mount yaw is 0.0 rad in
#: this workcell; a nonzero yaw would require rotating this offset, not adding it.
ARM_MOUNT_OFFSET_BASE_M = (0.05, 0.0, 0.42)


# ---------------------------------------------------------------------------
# Stage C yaw diagnostics (opt-in, observation only)
# ---------------------------------------------------------------------------
#
# ``M4_3_2_DIAG_DIR`` turns on a separate per-physics-tick CSV.  Nothing is
# read from the simulator and nothing is written unless that variable is set,
# so the production path is byte-for-byte the same when diagnostics are off.
# The CSV is independent from the R2.1 arm-window CSV (whose column list lives
# in ``agent_harness/motion_safety.py``); rows are joined post-hoc by the shared
# Isaac ``physics_tick`` (``arm_physics_tick``) and validated in
# ``STAGE_C_YAW_DIAGNOSTIC.md``.

DIAG_DIR_ENV = "M4_3_2_DIAG_DIR"
DIAG_RUN_ENV = "M4_3_2_DIAG_RUN_ID"
DIAG_CSV_NAME = "stage_c_yaw_diag_ticks.csv"
DIAG_UNAVAILABLE = "unavailable"

DIAG_JOINT_FIELDS = tuple(
    [f"q{i}" for i in range(6)]
    + [f"dq{i}" for i in range(6)]
    + [f"effort{i}" for i in range(6)]
)

DIAG_FIELDS = (
    "diag_seq",
    "run_id",
    "action_id",
    "step_index",
    "step_index_source",
    "phase",
    "sample_role",
    "diag_phase_window_id",
    "physics_tick",
    "arm_physics_tick",
    "phase_tick",
    "host_time_s",
    "sim_time_s",
    "x_m",
    "y_m",
    "z_m",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "tilt_deg",
    "yaw_rate_fd_deg_s",
    "vx_mps",
    "vy_mps",
    "wz_rad_s",
    "wheel_left_actual_rad_s",
    "wheel_right_actual_rad_s",
    "wheel_left_target_rad_s",
    "wheel_right_target_rad_s",
) + DIAG_JOINT_FIELDS + ("safety_status", "note")


def diag_is_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True when the diagnostic directory is configured (no I/O performed)."""

    source = os.environ if environ is None else environ
    return bool(str(source.get(DIAG_DIR_ENV, "")).strip())


def parse_step_index(action_id: Any) -> tuple[int | None, str]:
    """Best-effort ``step_index`` from the deterministic ``plan_NNNN`` id.

    ``plan_id`` is a per-backend creation counter, not a semantic step field;
    the value is therefore labelled ``plan_id_inferred`` and must be checked
    against the execution records before being treated as authoritative.
    """

    match = re.match(r"^plan_(\d+)(?:_|$)", str(action_id or ""))
    if not match:
        return None, DIAG_UNAVAILABLE
    return max(0, int(match.group(1)) - 1), "plan_id_inferred"


#: Joint names whose axis origins become audit spheres.  ``upper_arm`` and
#: ``forearm`` are link midpoints, not URDF joints (see ``physics_audit``).
_PHYSICS_AXIS_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def _physics_joint_origins_base(chain: Any, joint_positions_rad: Any) -> np.ndarray:
    """Return the 7 arm audit-sphere centres in the mobile-base frame.

    ``joint_origins_base`` in :func:`physics_audit.audit_step` expects the
    order ``shoulder, elbow, upper_arm, forearm, wrist1, wrist2, wrist3``.
    Shoulder/elbow/wrist entries are URDF joint-axis origins; ``upper_arm``
    and ``forearm`` are the midpoints of the two long bones so those links are
    covered too.  The URDF chain has no chassis mounting offset, so
    :data:`ARM_MOUNT_OFFSET_BASE_M` is added last.
    """

    from rgbd_recon.robot.urdf_chain import _joint_origin

    q = np.asarray(joint_positions_rad, dtype=np.float64)
    if q.shape != (6,):
        raise ValueError(f"expected 6 joint values, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("joint values must be finite")

    transform = np.eye(4, dtype=np.float64)
    frames: dict[str, np.ndarray] = {}
    index = 0
    for joint in chain.chain:
        transform = transform @ _joint_origin(joint)
        if joint.type == "revolute":
            transform = transform @ chain._revolute_matrix(joint, float(q[index]))
            frames[joint.name] = transform.copy()
            index += 1
    missing = [name for name in _PHYSICS_AXIS_JOINTS if name not in frames]
    if missing:
        raise ValueError(f"URDF chain is missing joints {missing}")

    shoulder = frames["shoulder_pan_joint"][:3, 3]
    shoulder_lift = frames["shoulder_lift_joint"][:3, 3]
    elbow = frames["elbow_joint"][:3, 3]
    wrist1 = frames["wrist_1_joint"][:3, 3]
    wrist2 = frames["wrist_2_joint"][:3, 3]
    wrist3 = frames["wrist_3_joint"][:3, 3]
    origins = np.stack(
        [
            shoulder,
            elbow,
            0.5 * (shoulder_lift + elbow),
            0.5 * (elbow + wrist1),
            wrist1,
            wrist2,
            wrist3,
        ],
        axis=0,
    )
    return origins + np.asarray(ARM_MOUNT_OFFSET_BASE_M, dtype=np.float64)


def _physics_link_samples_base(
    chain: Any, joint_positions_rad: Any, *, samples_per_link: int = 9
) -> dict[str, "np.ndarray"]:
    """Return interior sample points along the four long links, base frame.

    Sphere centres at the joints are not enough: a thin forearm can pass
    straight through a wing while both of its end joints stay clear (measured
    2026-11-30, 0.1 mm axis clearance with a 55 mm radius).  These samples are
    fed to :func:`physics_audit.audit_step` as ``link_points`` so the online
    monitor sees the same capsules the offline audit does.
    """

    from rgbd_recon.robot.urdf_chain import _joint_origin

    q = np.asarray(joint_positions_rad, dtype=np.float64)
    if q.shape != (6,):
        raise ValueError(f"expected 6 joint values, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("joint values must be finite")

    transform = np.eye(4, dtype=np.float64)
    frames: dict[str, np.ndarray] = {}
    index = 0
    for joint in chain.chain:
        transform = transform @ _joint_origin(joint)
        if joint.type == "revolute":
            transform = transform @ chain._revolute_matrix(joint, float(q[index]))
            frames[joint.name] = transform.copy()
            index += 1

    def point(name: str) -> "np.ndarray":
        return frames[name][:3, 3] + np.asarray(ARM_MOUNT_OFFSET_BASE_M, dtype=np.float64)

    spans = {
        "upper_arm": (point("shoulder_pan_joint"), point("elbow_joint")),
        "forearm": (point("elbow_joint"), point("wrist_1_joint")),
        "wrist1": (point("wrist_1_joint"), point("wrist_2_joint")),
        "wrist2": (point("wrist_2_joint"), point("wrist_3_joint")),
    }
    t = np.linspace(0.0, 1.0, int(samples_per_link))[:, None]
    return {
        part: (a[None, :] * (1.0 - t) + b[None, :] * t)
        for part, (a, b) in spans.items()
    }


def diag_number(value: Any, digits: int = 12) -> Any:
    """Format a float for the diagnostic CSV; non-finite becomes unavailable."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return DIAG_UNAVAILABLE
    if not math.isfinite(number):
        return DIAG_UNAVAILABLE
    return f"{number:.{digits}g}"


def diag_pitch_roll_deg(matrix: Any, yaw_deg_value: float) -> tuple[float | None, float | None]:
    """Pitch/roll after removing yaw; mirrors ``motion_safety.pitch_roll_deg``."""

    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    cy, sy = np.cos(np.radians(float(yaw_deg_value))), np.sin(np.radians(float(yaw_deg_value)))
    level = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ rotation
    pitch = float(
        np.degrees(np.arctan2(-level[2, 0], float(np.hypot(level[2, 1], level[2, 2]))))
    )
    roll = float(np.degrees(np.arctan2(level[2, 1], level[2, 2])))
    return pitch, roll


def diag_yaw_rate_deg_s(
    previous_yaw_deg: float | None,
    previous_host_s: float | None,
    yaw_deg_value: float | None,
    host_s: float,
) -> float | None:
    """Finite-difference yaw rate; ``None`` until two valid samples exist."""

    if previous_yaw_deg is None or previous_host_s is None or yaw_deg_value is None:
        return None
    dt = float(host_s) - float(previous_host_s)
    if not math.isfinite(dt) or dt <= 1e-9:
        return None
    delta = math.degrees(wrap_angle(math.radians(float(yaw_deg_value) - float(previous_yaw_deg))))
    return delta / dt


class _DiagTickWriter:
    """Append-only writer for the Stage C diagnostic CSV.

    The file is only opened on the first sampled tick, so constructing the
    writer with diagnostics enabled but no samples still touches nothing.
    """

    def __init__(self, directory: str | os.PathLike[str], *, run_id: str | None = None) -> None:
        self.directory = Path(directory)
        self.path = self.directory / DIAG_CSV_NAME
        self.run_id = str(run_id) if run_id else DIAG_UNAVAILABLE
        self._handle = None
        self._writer: csv.DictWriter | None = None
        self.rows = 0

    def _ensure_open(self) -> None:
        if self._writer is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = (not self.path.exists()) or self.path.stat().st_size == 0
        self._handle = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=list(DIAG_FIELDS))
        if needs_header:
            self._writer.writeheader()

    def record(self, row: Mapping[str, Any]) -> None:
        self._ensure_open()
        assert self._writer is not None
        self._writer.writerow(
            {name: DIAG_UNAVAILABLE if row.get(name) is None else row.get(name) for name in DIAG_FIELDS}
        )
        self.rows += 1
        if self.rows % 32 == 0:
            self.flush()

    def flush(self) -> None:
        if self._handle is not None:
            self._handle.flush()

    def close(self) -> None:
        self.flush()
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._writer = None

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "path": str(self.path),
            "rows": int(self.rows),
            "run_id": self.run_id,
        }




# ---------------------------------------------------------------------------
# pure helpers (no Isaac import; unit-testable)
# ---------------------------------------------------------------------------


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``(-pi, pi]``."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def base_pose_from_camera_pose(
    camera_pose: Transform,
    *,
    standoff_m: float = 0.60,
    base_z_m: float = 0.30,
) -> Transform:
    """Place the chassis so the arm looks along the camera's viewing direction.

    ``camera_optical_from_look_at`` puts the optical ``+Z`` axis on the look
    vector, so the base is ``standoff_m`` back along the horizontal projection
    of that axis and yawed to face the target.
    """
    if not isinstance(camera_pose, Transform):
        raise TypeError("camera_pose must be a Transform")
    if camera_pose.from_frame != CAMERA_OPTICAL_FRAME or camera_pose.to_frame != WORLD_FRAME:
        raise ValueError("camera_pose must be camera_optical -> world")
    standoff = float(standoff_m)
    if not np.isfinite(standoff) or standoff <= 0.0:
        raise ValueError("standoff_m must be finite and positive")
    look = np.asarray(camera_pose.rotation, dtype=np.float64)[:, 2]
    flat = np.array([look[0], look[1], 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(flat))
    if norm < 1e-6:
        raise ValueError("camera looks straight up/down; base pose is undefined")
    look_xy = flat / norm
    eye = np.asarray(camera_pose.translation, dtype=np.float64)
    xy = eye[:2] - standoff * look_xy[:2]
    return base_pose(xy[0], xy[1], math.atan2(look_xy[1], look_xy[0]), base_z_m=base_z_m)


def base_pose(x: float, y: float, yaw: float, *, base_z_m: float = 0.30) -> Transform:
    """Chassis pose as ``mobile_base -> world`` (same convention as M2-B)."""
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return Transform(
        np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
        np.array([float(x), float(y), float(base_z_m)]),
        MOBILE_BASE_FRAME,
        WORLD_FRAME,
    )


def _empty_cloud(frame: str, timestamp: float) -> PointCloud:
    """Empty cloud so an invalid frame still has the offline-eval PLY files."""
    return PointCloud(
        points=np.zeros((0, 3), dtype=np.float32),
        colors=np.zeros((0, 3), dtype=np.uint8),
        coordinate_frame=frame,
        timestamp=float(timestamp),
    )


def yaw_from_pose(pose: Transform) -> float:
    """Yaw of a pose whose ``+X`` axis points forward."""
    rotation = np.asarray(pose.rotation, dtype=np.float64)
    return float(math.atan2(rotation[1, 0], rotation[0, 0]))


def wheel_velocities_for_twist(
    linear_mps: float,
    angular_rad_s: float,
    *,
    wheel_radius_m: float,
    wheel_base_m: float,
) -> tuple[float, float]:
    """Differential-drive inverse kinematics, ``(left, right)`` wheel speeds."""
    radius = float(wheel_radius_m)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("wheel_radius_m must be finite and positive")
    half = 0.5 * float(wheel_base_m)
    left = (float(linear_mps) - float(angular_rad_s) * half) / radius
    right = (float(linear_mps) + float(angular_rad_s) * half) / radius
    return left, right


#: Label vocabulary, not object identity.  A scene may name the thing it wants
#: measured "Aircraft", "Target" or "Object"; the harness must not care which.
#: Keep this a *role* vocabulary -- adding a category name here is what would make
#: the harness object-specific again.
TARGET_SEMANTIC_LABELS: tuple[str, ...] = ("aircraft", "target", "object")
ENVIRONMENT_SEMANTIC_LABELS: tuple[str, ...] = (
    "support",
    "ground",
    "environment",
    "robot",
)


def class_image_from_semantics(
    semantic_ids: np.ndarray,
    semantic_info: Mapping[str, Any] | None,
    *,
    target_labels: Sequence[str] = TARGET_SEMANTIC_LABELS,
    environment_labels: Sequence[str] = ENVIRONMENT_SEMANTIC_LABELS,
) -> np.ndarray:
    """Map an Isaac semantic id image to the ``0/1/2`` target/env contract.

    The rule is role-based: ids whose label matches one of ``target_labels`` are
    target, ids matching ``environment_labels`` are environment, everything else
    is ignored.  The defaults cover the M2-B "Aircraft" convention and the
    generic "Target" convention side by side, so a scene declares its own role
    instead of having it inferred from an object class name.  If the semantic
    annotator exposes no target id at all, the result is all-ignore (and the
    caller's validity gate reports ``target_pixels_below_*``) instead of silently
    labelling the environment as target.
    """
    ids = np.asarray(semantic_ids)
    if ids.ndim == 3 and ids.shape[-1] == 1:
        ids = ids[..., 0]
    if ids.ndim != 2:
        raise ValueError("semantic_ids must be (H, W) or (H, W, 1)")
    target_ids: set[int] = set()
    env_ids: set[int] = set()
    id_to_labels = (semantic_info or {}).get("idToLabels", {}) or {}
    for raw_id, label in dict(id_to_labels).items():
        name = label.get("class", "") if isinstance(label, dict) else str(label)
        name_l = str(name).lower()
        try:
            class_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if any(key in name_l for key in target_labels):
            target_ids.add(class_id)
        elif any(key in name_l for key in environment_labels):
            env_ids.add(class_id)
    if not target_ids:
        return np.zeros(ids.shape, dtype=np.uint8)
    env_only = env_ids - target_ids
    return class_ids_from_instances(ids, target_ids=target_ids, env_ids=env_only)


# ---------------------------------------------------------------------------
# configuration / bookkeeping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IsaacScanConfig:
    """Scene, motion and artifact settings for :class:`IsaacScanSimulator`."""

    scene_usd: str = str(DEFAULT_SCENE_USD)
    spawn_xyz_m: tuple[float, float, float] = (1.35, 0.0, 0.30)
    spawn_yaw_rad: float = math.pi
    map_res_m: float = 0.02
    map_bounds_lo_m: tuple[float, float, float] = (-1.8, -1.3, -0.2)
    map_bounds_hi_m: tuple[float, float, float] = (1.8, 1.3, 1.2)
    min_depth_m: float = 0.05
    max_depth_m: float = 20.0
    min_target_pixels: int = 50
    # observation quality gate (off = exact legacy behavior)
    quality_gate_enabled: bool = False
    max_near_clip_ratio: float = 0.30
    min_valid_target_points: int = 1000
    camera_near_plane_m: float = 0.01
    # shared camera safety filter.  On by default: between 2026-11-16 and
    # 2026-11-28 every new entry point forgot to set it, so the gate never ran
    # and a camera could be placed inside an unobserved solid.  Opt out with
    # ``--no-safety-filter`` and record why.
    safety_filter_enabled: bool = True
    safety_clearance_m: float = 0.12
    safety_min_work_distance_m: float = 0.15
    safety_max_work_distance_m: float = 2.00
    safety_require_known_geometry: bool = False
    # base placement
    base_z_m: float = 0.30
    base_standoff_m: float = 0.60
    base_standoff_trials_m: tuple[float, ...] = (0.45, 0.55, 0.70, 0.85)
    base_pos_tolerance_m: float = 0.15
    base_goal_slack_m: float = 0.10
    base_waypoint_tolerance_m: float = 0.06
    max_ik_joint_delta_rad: float = 5.5
    # motion budgets (updates == app.update calls)
    retract_updates: int = 180
    waypoint_max_updates: int = 900
    yaw_max_updates: int = 300
    arm_max_updates: int = 360
    arm_tolerance_rad: float = 0.03
    # R5 arm transit softening: ramp joint targets with soft gains so the
    # reaction torque cannot tip the mobile base (see M4_3_2_R5 report).
    arm_transit_rad_per_update: float = 0.01
    arm_transit_min_travel_rad: float = 0.5
    arm_transit_stiffness: float = 1.0e3
    arm_transit_damping: float = 1.0e2
    drive_max_linear_mps: float = 0.30
    drive_min_linear_mps: float = 0.04
    drive_distance_gain: float = 0.8
    drive_omega_gain: float = 1.6
    drive_omega_max: float = 0.7
    drive_align_threshold_rad: float = math.radians(35.0)
    base_max_tilt_deg: float = 12.0
    base_recovery_attempts: int = 1
    base_recovery_settle_updates: int = 20
    yaw_omega_gain: float = 1.2
    yaw_omega_max: float = 0.6
    yaw_tolerance_rad: float = math.radians(2.0)
    # M2-B4 passive base-motion trace (does not change control output)
    motion_trace_dir: str | None = None
    # M5 passive physical audit (record-only; None disables all writes).  The
    # D and H entry scripts set this to ``<episode_dir>/physics.jsonl``.
    physics_log_path: str | None = None
    # artifacts
    save_views: bool = True
    view_match_m: float = 0.05

    def __post_init__(self) -> None:
        for name in (
            "arm_transit_rad_per_update",
            "arm_transit_min_travel_rad",
            "arm_transit_stiffness",
            "arm_transit_damping",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite number, got {value!r}")


@dataclass(frozen=True)
class _PendingCapture:
    """One captured frame that ``update`` has not yet fused."""

    sensor: SensorFrame
    labels: np.ndarray
    frame: Any
    tag: str
    capture_info: dict[str, Any]
    base_pose: Transform
    joints: np.ndarray
    directory: Path | None = None


@dataclass(frozen=True)
class _BasePlan:
    base_pose: Transform
    path: BasePath
    q_planned: np.ndarray
    source: str
    attempts: tuple[dict[str, Any], ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# simulator adapter
# ---------------------------------------------------------------------------


class IsaacScanSimulator:
    """Drive the S3 workcell through the platform's simulator protocol."""

    def __init__(
        self,
        app: Any,
        *,
        episode_dir: Path | str,
        episode_id: str,
        config: IsaacScanConfig | None = None,
        log: Any = print,
    ) -> None:
        if not episode_id:
            raise ValueError("episode_id is required")
        self.app = app
        self.episode_dir = Path(episode_dir)
        self.episode_id = str(episode_id)
        self.config = config or IsaacScanConfig()
        self._log_fn = log
        self._quality_config = QualityConfig(
            enabled=bool(self.config.quality_gate_enabled),
            max_near_clip_ratio=float(self.config.max_near_clip_ratio),
            min_valid_target_points=int(self.config.min_valid_target_points),
            min_depth_m=float(self.config.min_depth_m),
            max_depth_m=float(self.config.max_depth_m),
            camera_near_plane_m=float(self.config.camera_near_plane_m),
        )
        self._safety = ViewSafetyValidator(
            ViewSafetyConfig(
                enabled=bool(self.config.safety_filter_enabled),
                clearance_m=float(self.config.safety_clearance_m),
                min_work_distance_m=float(self.config.safety_min_work_distance_m),
                max_work_distance_m=float(self.config.safety_max_work_distance_m),
                require_known_geometry=bool(self.config.safety_require_known_geometry),
            )
        )

        self.robot: Any = None
        self.target_env: TargetEnvMap | None = None
        self._points = np.zeros((0, 3), dtype=np.float32)
        self._colors = np.zeros((0, 3), dtype=np.uint8)
        self._frame_counter = 0
        self._map_revision = 0
        self._last_sensor: SensorFrame | None = None
        self._pending: _PendingCapture | None = None
        self._last_action: dict[str, Any] | None = None
        self._last_result: ActionResult | None = None
        self._last_execution: dict[str, Any] = {}
        self._last_arm_motion: dict[str, Any] = {}
        # R2.1: per-physics-tick arm-window observer (None = disabled).
        self._arm_tick_hook: Any = None
        self._arm_ticks_total = 0
        self._arm_phase_start_pose: Any = None
        self._arm_phase_start_joints: list[float] | None = None
        self._arm_phase_ticks = 0
        self._history: list[dict[str, Any]] = []
        self._view_visits: dict[str, int] = {}
        self._reference_views: tuple[tuple[str, Transform], ...] = ()
        self._task: dict[str, Any] = {}
        self._built = False
        self._done = False
        self._scene_usd = Path(self.config.scene_usd)
        # Passive physical audit state.  ``_physics_step`` is the fallback
        # executed-action ordinal; D arm ids (``direct_sNNN``) carry the real
        # decision step, which is parsed in ``_record_physics_audit``.
        self._physics_step = 0
        self._physics_summary_written = False
        self._physics_chain: Any = None
        # Stage C diagnostics: env-gated; None means no extra reads/writes.
        self._diag_init()

    # -- protocol -----------------------------------------------------------

    @property
    def name(self) -> str:
        return "isaac_sim"

    def reset(self, task: Mapping[str, Any] | None = None) -> SensorFrame:
        """Build the scene and fuse the bootstrap frame (single use)."""
        if self._built:
            raise RuntimeError("IsaacScanSimulator.reset() may only run once per process")
        self._built = True
        self._task = dict(task or {})
        self._reference_views = self._normalize_reference_views(
            self._task.get("reference_views", ())
        )
        self._build_scene()
        self._build_maps()
        sensor = self._capture("init", planned=None)
        self._fuse_pending()
        if not sensor.observation_valid:
            self._log(f"bootstrap observation invalid: {sensor.invalid_reason}")
        return sensor

    def observation(self) -> ObservationBundle:
        if not self._built or self._last_sensor is None:
            raise RuntimeError("reset() must run before observation()")
        sensor = self._last_sensor
        base = self.robot.world_from_base()
        joints = np.asarray(self.robot.read_joint_positions(), dtype=np.float64)
        robot_state = RobotState(
            base_pose=base,
            camera_pose=sensor.poses.actual,
            joint_positions_rad=joints,
            base_from_arm=self.robot.base_from_arm(),
        )
        coverage = self._coverage_state()
        summary = self._environment_summary()
        return ObservationBundle(
            episode_id=self.episode_id,
            sensor=sensor,
            robot=robot_state,
            camera_pose=sensor.poses.actual,
            accumulated_target_cloud=self._points,
            environment_summary=summary,
            coverage_state=coverage,
            scan_history=tuple(dict(entry) for entry in self._history),
            previous_action=self._last_action,
            previous_action_result=(
                None if self._last_result is None else self._last_result.as_dict()
            ),
            task_description=str(self._task.get("task_description", "scan the target object")),
        )

    def execute(self, action: RobotAction) -> ActionResult:
        """Run one action in the simulator and return its measured outcome."""
        if not self._built:
            raise RuntimeError("reset() must run before execute()")
        if not isinstance(action, RobotAction):
            raise TypeError("execute() expects a RobotAction")
        if getattr(self, "_diag_writer", None) is not None:
            self._diag_action_id = action.action_id
            self._diag_step_index, self._diag_step_source = parse_step_index(action.action_id)
            self._diag_window = 0
            self._diag_phase_window_id = None
        safety = self._validate_action_safety(action)
        if safety is not None and not safety.ok:
            self._last_action = action.as_dict()
            result = self._make_result(
                action,
                "FAILED",
                failure_reason=f"view_safety_rejected:{safety.reason}",
                detail={"safety": safety.as_dict()},
            )
            self._last_result = result
            self._last_execution = {
                "action_id": result.action_id,
                "action_type": action.action_type.value,
                "execution_status": result.execution_status,
                "observation_valid": False,
                "detail": dict(result.detail),
            }
            self._history.append(
                {
                    "action_id": action.action_id,
                    "rejected_by": "view_safety",
                    "reason": safety.reason,
                    "safety": safety.as_dict(),
                }
            )
            return result
        result = self._dispatch(action)
        self._last_action = action.as_dict()
        self._last_result = result
        self._last_execution = {
            "action_id": result.action_id,
            "action_type": action.action_type.value,
            "execution_status": result.execution_status,
            "observation_valid": bool(result.observation_valid),
            "detail": dict(result.detail),
        }
        # Passive audit: record-only, after the action's own result is complete.
        # It must never change the returned ActionResult or raise into execute().
        try:
            self._record_physics_audit(action, result)
        except Exception as exc:  # pragma: no cover - monitoring must never block
            self._log(f"physics audit skipped: {type(exc).__name__}: {exc}")
        return result

    def update(self, observation: ObservationBundle, result: ActionResult) -> None:
        """Fuse the capture produced by the action behind ``observation``."""
        if not isinstance(result, ActionResult):
            raise TypeError("update() expects an ActionResult")
        self._fuse_pending()

    def terminated(self) -> bool:
        return bool(self._done)

    def evaluate(self) -> dict[str, Any]:
        """Map-only summary; ground truth stays offline (``evaluate_m2b1.py``)."""
        if self.target_env is None:
            return {}
        payload = {
            "gt_used_in_policy": False,
            "gt_evaluation": "offline: run scripts/evaluate_m2b1.py on this episode directory",
            "map_estimated_coverage": float(self.target_env.estimated_coverage()),
            "map_frames": int(self.target_env.n_frames),
            "target_surface": int(self.target_env.target.n_surface),
            "target_done": int(self.target_env.target.n_done),
            "target_frontier": int(self.target_env.target.n_surface - self.target_env.target.n_done),
            "env_surface": int(self.target_env.env.n_surface),
            "accumulated_points": int(self._points.shape[0]),
            "captures": len(self._history),
        }
        report = self._diag_report()
        if report:
            payload["diag"] = report
        # Passive audit summary; idempotent and isolated so the returned map
        # summary is byte-for-byte what it was before this feature existed.
        try:
            self.finalize_physics_audit()
        except Exception as exc:  # pragma: no cover - monitoring must never block
            self._log(f"physics summary skipped: {type(exc).__name__}: {exc}")
        return payload

    def map_snapshot(self) -> dict[str, Any]:
        """JSON-safe map state recorded next to every platform frame."""
        if self.target_env is None:
            return {}
        target = self.target_env.target
        return {
            "revision": int(self._map_revision),
            "frames": int(self.target_env.n_frames),
            "target_surface": int(target.n_surface),
            "target_done": int(target.n_done),
            "target_frontier": int(target.n_surface - target.n_done),
            "target_est_coverage": float(self.target_env.estimated_coverage()),
            "env_surface": int(self.target_env.env.n_surface),
            "accumulated_points": int(self._points.shape[0]),
        }

    def execution_snapshot(self) -> dict[str, Any]:
        """JSON-safe view of the last executed action."""
        return dict(self._last_execution)

    # -- passive physical audit --------------------------------------------

    def _physics_log_file(self) -> Path | None:
        """Configured JSONL path, or ``None`` (the audit is silently disabled)."""

        raw = self.config.physics_log_path
        if raw is None or not str(raw).strip():
            return None
        return Path(raw)

    def _physics_surface_points(self) -> np.ndarray:
        """Read-only SURFACE voxel centres of the **target** layer only.

        The environment layer is deliberately excluded: it merges the support
        stands with whatever the wrist camera saw of the robot itself (the
        ``robot`` semantic class goes to the env map), so using it for the
        camera/arm clearance would report the arm colliding with its own
        previously observed body.  The base check gets the env points through
        ``_physics_base_obstacle_points`` instead, where a chassis overlap with
        a stand is still visible.
        """

        if self.target_env is None:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(self.target_env.target.surface_points(), dtype=np.float64)

    def _physics_base_obstacle_points(self) -> np.ndarray:
        """Read-only env-layer points in the chassis height band (base check)."""

        if self.target_env is None:
            return np.zeros((0, 3), dtype=np.float64)
        try:
            points = self.target_env.obstacle_points()
        except (AttributeError, ValueError, TypeError):
            # A map double without the obstacle query simply has no base
            # diagnostic; the camera/arm audit must still run.
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(points, dtype=np.float64)

    def _physics_chain_or_load(self) -> Any:
        if self._physics_chain is None:
            from rgbd_recon.robot.urdf_chain import load_ur10e_chain

            self._physics_chain = load_ur10e_chain()
        return self._physics_chain

    def _record_physics_audit(self, action: RobotAction, result: ActionResult) -> None:
        """Append one passive clearance record; never called by a policy path."""

        path = self._physics_log_file()
        if path is None:
            return
        step = int(self._physics_step)
        step_source = "executed_action_ordinal"
        # The D arm names actions ``direct_sNNN`` where NNN is the runner's
        # 0-based decision step (history is appended for every move decision,
        # including safety-rejected ones).  Recovering it keeps the JSONL
        # aligned with ``clouds/step_NNN.npz`` even when a step executes no
        # action.  H arm ids (``plan_...``) are not decision-step numbered, so
        # they keep the executed-action ordinal and are joined by action_id.
        match = re.match(r"^direct_s(\d+)", str(result.action_id or ""))
        if match:
            step = max(0, int(match.group(1)))
            step_source = "action_id_direct_s"
        payload: dict[str, Any] = {
            "step": step,
            "step_source": step_source,
            "action_id": result.action_id,
            "action_type": action.action_type.value,
            "execution_status": result.execution_status,
        }
        try:
            payload.update(self._physics_audit(step, result))
        except Exception as exc:
            # A missing URDF / malformed pose is recorded, not raised: the
            # episode must behave exactly as if this monitor did not exist.
            payload["skipped"] = f"audit_error:{type(exc).__name__}: {exc}"
        self._physics_step += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        violations = payload.get("violations") or ()
        if violations:
            self._log(
                f"physics step {step}: {len(violations)} violation(s), "
                f"penetration {float(payload.get('penetration_m') or 0.0):.4f} m"
            )

    def _physics_audit(self, step: int, result: ActionResult) -> dict[str, Any]:
        if self.target_env is None:
            return {"skipped": "no_target_env_map"}
        surface = self._physics_surface_points()
        if surface.shape[0] == 0:
            return {"skipped": "no_observed_surface"}
        camera_pose = result.actual_camera_pose
        base_pose = result.actual_base_pose
        joints = result.actual_arm_state_rad
        if camera_pose is None or base_pose is None or joints is None:
            return {"skipped": "missing_actual_pose"}
        chain = self._physics_chain_or_load()
        origins = _physics_joint_origins_base(chain, joints)
        return audit_step(
            step=step,
            surface_points=surface,
            camera_xyz=np.asarray(camera_pose.translation, dtype=np.float64),
            joint_origins_base=origins,
            base_pose_matrix=base_pose.matrix(),
            base_height_m=0.24,
            base_obstacle_points=self._physics_base_obstacle_points(),
            link_points=_physics_link_samples_base(chain, joints),
        )

    def finalize_physics_audit(self) -> dict[str, Any] | None:
        """Write ``physics_summary.json`` next to the JSONL; idempotent.

        Returns the summary on the first successful call and ``None`` when the
        audit is disabled or the summary was already written.
        """

        path = self._physics_log_file()
        if path is None:
            return None
        if self._physics_summary_written:
            return None
        steps = 0
        violations_total = 0
        max_penetration: float | None = None
        by_part: dict[str, int] = {}
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if not isinstance(row, dict) or "step" not in row:
                        continue
                    steps += 1
                    penetration = row.get("penetration_m")
                    if isinstance(penetration, (int, float)) and math.isfinite(
                        float(penetration)
                    ):
                        value = float(penetration)
                        max_penetration = (
                            value if max_penetration is None else max(max_penetration, value)
                        )
                    violations = row.get("violations")
                    if not isinstance(violations, list):
                        continue
                    for violation in violations:
                        if not isinstance(violation, dict):
                            continue
                        part = str(violation.get("part", "unknown"))
                        by_part[part] = by_part.get(part, 0) + 1
                        violations_total += 1
        summary = {
            "steps": steps,
            "violations_total": violations_total,
            "max_penetration_m": max_penetration,
            "by_part": by_part,
        }
        write_json(path.with_name("physics_summary.json"), summary)
        self._physics_summary_written = True
        return summary

    # -- scene construction -------------------------------------------------

    def _log(self, message: str) -> None:
        try:
            self._log_fn(f"[m2b3-isaac] {message}")
        except Exception:  # logging must never break the episode
            pass

    def _build_scene(self) -> None:
        import isaacsim.core.experimental.utils.app as app_utils
        import omni.usd
        from isaacsim.core.experimental.objects import DomeLight, GroundPlane
        from isaacsim.core.experimental.utils import semantics
        from pxr import Usd, UsdGeom

        from ..mobile.robot import spawn_mobile_manipulator

        scene_usd = self._scene_usd
        if not scene_usd.is_file():
            raise FileNotFoundError(f"scene USD not found: {scene_usd}")

        stage = omni.usd.get_context().get_stage()
        DomeLight("/World/DomeLight").set_intensities(900.0)
        GroundPlane(
            "/World/Ground",
            sizes=6.0,
            colors="gray",
            templates=None,
            positions=np.array([[0.0, 0.0, 0.0]]),
        )
        workcell_path = "/World/Workcell"
        workcell = UsdGeom.Xform.Define(stage, workcell_path)
        workcell.GetPrim().GetReferences().AddReference(scene_usd.resolve().as_posix())
        self.robot = spawn_mobile_manipulator(
            self.app,
            spawn_xyz_m=tuple(self.config.spawn_xyz_m),
            yaw_rad=float(self.config.spawn_yaw_rad),
        )
        app_utils.play(commit=True)
        self.robot.hold_home(3)

        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            path = str(prim.GetPath())
            if "SupportStands" in path:
                semantics.add_labels(prim, labels="Support")
            elif "/Aircraft/" in path or path.startswith(workcell_path + "/Aircraft"):
                semantics.add_labels(prim, labels="Aircraft")
            elif "/Target/" in path or path.startswith(workcell_path + "/Target"):
                # Role-based labelling for scenes that are not aircraft: the scene
                # says "this is what you measure", not "this is an aircraft".
                semantics.add_labels(prim, labels="Target")
            elif path.startswith("/World/Ground"):
                semantics.add_labels(prim, labels="Ground")
            elif path.startswith("/World/Robot") or "UR10e" in path or "carter" in path:
                semantics.add_labels(prim, labels="Environment")
        mesh_paths = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        self._log(f"scene={scene_usd.name} mesh_prims={len(mesh_paths)}")
        self._bootstrap_camera()

    def _bootstrap_camera(self) -> None:
        """Put the wrist camera in a useful pose before the first frame."""
        from rgbd_recon.robot.ik import solve_ik

        boot_camera = camera_optical_from_look_at((0.55, -0.55, 0.75), (0.0, 0.0, 0.55))
        boot_tool = boot_camera.compose(tool_from_camera_optical().inverse())
        world_from_arm = self.robot.world_from_base().compose(self.robot.base_from_arm())
        boot_target = world_from_arm.inverse().compose(boot_tool)
        ik = solve_ik(self.robot.chain, boot_target, initial_q=self.robot.read_joint_positions())
        if not ik.ok or ik.q is None:
            self._log(f"bootstrap IK failed: {ik.message}")
            return
        self.robot.set_joint_targets(ik.q)
        for _ in range(240):
            self.app.update()
        self._log(f"bootstrap camera pose set, ik_position_error_m={ik.position_error_m:.4f}")

    def _build_maps(self) -> None:
        self.target_env = TargetEnvMap(
            MapSpec(res=float(self.config.map_res_m), min_dirs=2, min_angle_deg=35.0, pad=0.2),
            bounds=[
                list(self.config.map_bounds_lo_m),
                list(self.config.map_bounds_hi_m),
            ],
        )

    # -- capture / fusion ---------------------------------------------------

    def _capture(self, tag: str, *, planned: Transform | None) -> SensorFrame:
        if self._pending is not None:  # never drop a captured frame
            self._fuse_pending()
        frame, capture_info = capture_frame(
            self.app, self.robot.capture_camera, frame_id=tag, max_updates=240
        )
        self.robot.capture_camera.refresh()
        fk_pose = self.robot.camera_pose()
        gt_pose = self.robot.capture_camera.camera_pose
        labels = self._read_labels()
        target_mask = TargetMaskResult(
            mask=(labels == CLASS_TARGET),
            source=TargetMaskSource.ORACLE_SEMANTIC,
            source_detail="isaac semantic_segmentation",
            class_map=labels,
        )
        sensor = build_sensor_frame(
            RawCapture(
                simulation_frame_id=self._frame_counter,
                timestamp=float(frame.timestamp),
                rgb=frame.rgb,
                depth=frame.depth,
                intrinsics=frame.intrinsics,
                planned_pose=None if planned is None else planned,
                actual_pose=fk_pose,
                ground_truth_pose=gt_pose,
            ),
            target_mask=target_mask,
            min_depth_m=float(self.config.min_depth_m),
            max_depth_m=float(self.config.max_depth_m),
            min_target_pixels=int(self.config.min_target_pixels),
            quality_config=self._quality_config,
        )
        self._frame_counter += 1
        directory = None
        if self.config.save_views:
            directory = self.episode_dir / "views" / tag
            self._save_raw_view(directory, frame, labels, fk_pose, gt_pose, sensor)
        pending = _PendingCapture(
            sensor=sensor,
            labels=labels,
            frame=frame,
            tag=tag,
            capture_info=dict(capture_info),
            base_pose=self.robot.world_from_base(),
            joints=np.asarray(self.robot.read_joint_positions(), dtype=np.float64),
            directory=directory,
        )
        self._pending = pending
        self._last_sensor = sensor
        self._log(
            f"capture tag={tag} frame={sensor.simulation_frame_id} "
            f"valid={sensor.observation_valid} depth_px={sensor.depth_valid_pixels} "
            f"target_px={sensor.target_valid_pixels}"
            + ("" if sensor.invalid_reason is None else f" reason={sensor.invalid_reason}")
        )
        return sensor

    def _read_labels(self) -> np.ndarray:
        sem, info = self.robot.capture_camera.semantic_labels()
        for _ in range(20):
            if sem is not None:
                break
            self.app.update()
            sem, info = self.robot.capture_camera.semantic_labels()
        if sem is None:
            raise RuntimeError("semantic_segmentation annotator returned no data")
        return class_image_from_semantics(sem, info)

    def _fuse_pending(self) -> dict[str, Any] | None:
        """Fuse the pending frame exactly once, in capture order."""
        pending = self._pending
        if pending is None:
            return None
        self._pending = None
        assert self.target_env is not None
        sensor = pending.sensor
        delta: dict[str, Any] = {}
        points_added = 0
        result = None
        if self._quality_config.enabled and not sensor.observation_valid:
            # Quality gate is before the map transaction: an invalid frame
            # must not write target surface, done/free state, or points.
            delta = {
                "quality_rejected": True,
                "invalid_reason": sensor.invalid_reason,
                "quality": None if sensor.quality is None else sensor.quality.as_dict(),
            }
            self._log(
                f"quality gate rejected tag={pending.tag} reason={sensor.invalid_reason}"
            )
        elif sensor.depth_valid_pixels > 0:
            if sensor.target_valid_pixels > 0:
                target_depth = np.where(sensor.target_mask, sensor.depth, np.inf).astype(
                    np.float32, copy=False
                )
                target_frame = replace(pending.frame, depth=target_depth)
                fk_frame = replace(target_frame, camera_pose=sensor.poses.actual)
                result = reconstruct_frame(
                    fk_frame,
                    min_depth_m=float(self.config.min_depth_m),
                    max_depth_m=float(self.config.max_depth_m),
                )
            delta = self.target_env.update(
                sensor.depth,
                pending.labels,
                sensor.poses.actual.matrix(),
                sensor.intrinsics.K,
            )
            self._map_revision += 1
            if result is not None:
                cloud = result.pointcloud_world
                points_added = int(cloud.points.shape[0])
                # Commit points only after a successful map update.
                self._points = np.concatenate([self._points, cloud.points], axis=0)
                self._colors = np.concatenate([self._colors, cloud.colors], axis=0)
        if sensor.observation_valid:
            self._note_view_visit(sensor)
        entry = {
            "frame": int(sensor.simulation_frame_id),
            "tag": pending.tag,
            "simulation_frame_id": int(sensor.simulation_frame_id),
            "observation_valid": bool(sensor.observation_valid),
            "invalid_reason": sensor.invalid_reason,
            "quality": None if sensor.quality is None else sensor.quality.as_dict(),
            "depth_valid_pixels": int(sensor.depth_valid_pixels),
            "target_valid_pixels": int(sensor.target_valid_pixels),
            "points_added": int(points_added),
            "points_total": int(self._points.shape[0]),
            "map_frames": int(self.target_env.n_frames),
            "target_surface": int(self.target_env.target.n_surface),
            "target_est_coverage": float(self.target_env.estimated_coverage()),
            "n_target_px": int(delta.get("n_target_px", 0)),
            "n_env_px": int(delta.get("n_env_px", 0)),
            "target_surface_new": int(
                delta.get("target", {}).get("n_surface_new", 0)
            ),
        }
        self._history.append(entry)
        if self.config.save_views and pending.directory is not None:
            world_cloud = None if result is None else result.pointcloud_world
            camera_cloud = None if result is None else result.pointcloud_camera
            self._save_fused_view(
                pending, delta=delta, entry=entry, world_cloud=world_cloud, camera_cloud=camera_cloud
            )
        return delta

    def _note_view_visit(self, sensor: SensorFrame) -> None:
        xyz = np.asarray(sensor.poses.actual.translation, dtype=np.float64)
        for view_id, reference in self._reference_views:
            delta = float(np.linalg.norm(xyz - np.asarray(reference.translation, dtype=np.float64)))
            if delta <= float(self.config.view_match_m):
                self._view_visits[view_id] = self._view_visits.get(view_id, 0) + 1

    def _normalize_reference_views(self, raw: Any) -> tuple[tuple[str, Transform], ...]:
        views: list[tuple[str, Transform]] = []
        for item in raw or ():
            if isinstance(item, (tuple, list)) and len(item) == 2:
                view_id, pose = item
            elif isinstance(item, Mapping):
                view_id, pose = item.get("view_id"), item.get("camera_pose")
            else:
                raise TypeError("reference_views entries must be (view_id, pose) or a mapping")
            if not isinstance(pose, Transform):
                raise TypeError("reference view camera_pose must be a Transform")
            views.append((str(view_id), pose))
        return tuple(views)

    # -- artifacts ----------------------------------------------------------

    def _save_raw_view(
        self,
        directory: Path,
        frame: Any,
        labels: np.ndarray,
        fk_pose: Transform,
        gt_pose: Transform,
        sensor: SensorFrame,
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        save_rgb_png(directory / "RGB.png", frame.rgb)
        save_depth_npy(directory / "Depth.npy", frame.depth)
        np.save(directory / "semantic_labels.npy", np.asarray(labels, dtype=np.int32))
        save_depth_vis_png(directory / "Depth.png", frame.depth)
        save_intrinsics_json(directory / "intrinsics.json", frame.intrinsics)
        write_json(
            directory / "capture_pose.json",
            {
                "frame_id": str(frame.frame_id),
                "timestamp": float(frame.timestamp),
                "camera_fk": fk_pose.as_dict(),
                "camera_gt": gt_pose.as_dict(),
                "base": self.robot.world_from_base().as_dict(),
                "joints_rad": [
                    float(v)
                    for v in np.asarray(self.robot.read_joint_positions(), dtype=np.float64)
                ],
                "observation_valid": bool(sensor.observation_valid),
                "target_mask_source": sensor.target_mask_source,
                "observation_quality": (
                    None if sensor.quality is None else sensor.quality.as_dict()
                ),
                "poses": {
                    "planned": None
                    if sensor.poses.planned is None
                    else sensor.poses.planned.as_dict(),
                    "actual": sensor.poses.actual.as_dict(),
                    "mapping": sensor.poses.mapping.as_dict(),
                    "ground_truth": None
                    if sensor.poses.ground_truth is None
                    else sensor.poses.ground_truth.as_dict(),
                    "errors": sensor.poses.errors(),
                },
            },
        )
        if sensor.quality is not None:
            write_json(directory / "quality.json", sensor.quality.as_dict())

    def _save_fused_view(
        self,
        pending: _PendingCapture,
        *,
        delta: dict[str, Any],
        entry: dict[str, Any],
        world_cloud: Any,
        camera_cloud: Any,
    ) -> None:
        directory = pending.directory
        assert directory is not None
        sensor = pending.sensor
        if world_cloud is None:  # keep the offline evaluator's input layout
            world_cloud = _empty_cloud(WORLD_FRAME, float(sensor.timestamp))
        if camera_cloud is None:
            camera_cloud = _empty_cloud(CAMERA_OPTICAL_FRAME, float(sensor.timestamp))
        save_pointcloud_ply(directory / "pointcloud_world_fk.ply", world_cloud)
        save_pointcloud_ply(directory / "pointcloud_camera.ply", camera_cloud)
        write_json(
            directory / "metadata.json",
            {
                # keys consumed by scripts/evaluate_m2b1.py
                "tag": pending.tag,
                "camera_fk": sensor.poses.actual.as_dict(),
                "camera_gt": None
                if sensor.poses.ground_truth is None
                else sensor.poses.ground_truth.as_dict(),
                "base": pending.base_pose.as_dict(),
                "joints_rad": [float(v) for v in pending.joints],
                "observation": {
                    "simulation_frame_id": int(sensor.simulation_frame_id),
                    "timestamp": float(sensor.timestamp),
                    "valid": bool(sensor.observation_valid),
                    "invalid_reason": sensor.invalid_reason,
                    "depth_valid_pixels": int(sensor.depth_valid_pixels),
                    "target_valid_pixels": int(sensor.target_valid_pixels),
                    "target_mask_source": sensor.target_mask_source,
                    "quality": None if sensor.quality is None else sensor.quality.as_dict(),
                },
                "pose_errors": sensor.poses.errors(),
                "capture_info": dict(pending.capture_info),
                "map_delta": {
                    "frame": int(delta.get("frame", 0)),
                    "n_target_px": int(delta.get("n_target_px", 0)),
                    "n_env_px": int(delta.get("n_env_px", 0)),
                    "n_ignore_px": int(delta.get("n_ignore_px", 0)),
                    "n_unknown_label_px": int(delta.get("n_unknown_label_px", 0)),
                    "target_surface_new": int(delta.get("target", {}).get("n_surface_new", 0)),
                },
                "map": entry,
                "accumulated_points": int(self._points.shape[0]),
            },
        )

    # -- summaries ----------------------------------------------------------

    def _coverage_state(self) -> dict[str, Any]:
        assert self.target_env is not None
        return {
            "view_counts": {str(k): int(v) for k, v in self._view_visits.items()},
            "map_estimated_coverage": float(self.target_env.estimated_coverage()),
            "map_frames": int(self.target_env.n_frames),
            "target_surface": int(self.target_env.target.n_surface),
            "target_frontier": int(self.target_env.target.n_surface - self.target_env.target.n_done),
            "captures": len(self._history),
        }

    def _environment_summary(self) -> dict[str, Any]:
        assert self.target_env is not None
        return {
            "scene_usd": str(self._scene_usd),
            "map_res_m": float(self.target_env.res),
            "map_frames": int(self.target_env.n_frames),
            "env_surface": int(self.target_env.env.n_surface),
            "env_done": int(self.target_env.env.n_done),
            "target_surface": int(self.target_env.target.n_surface),
            "target_done": int(self.target_env.target.n_done),
            "accumulated_points": int(self._points.shape[0]),
            "gt_in_policy": False,
        }

    # -- action dispatch ----------------------------------------------------

    def _validate_action_safety(self, action: RobotAction):
        """Apply the same geometric gate to every policy's camera action."""
        if not self._safety.config.enabled:
            return None
        if action.action_type in (ActionType.MOVE_BASE, ActionType.MOVE_ARM):
            # These primitives do not yet carry a validated end-camera pose
            # (MOVE_ARM has no IK-resolved goal here, MOVE_BASE has no path
            # sweep).  Reject rather than let a policy bypass the gate.
            return ViewSafetyResult(
                ok=False,
                reason="unsupported_action_under_safety_filter",
                clearance_m=None,
                work_distance_m=None,
                known_geometry=True,
                detail={"action_type": action.action_type.value},
            )
        if action.action_type != ActionType.MOVE_TO_VIEW:
            return None
        target = action.target_camera_pose_world
        if target is None:
            return None
        points = None
        if self.target_env is not None:
            try:
                points = self.target_env.obstacle_points(z_lo_m=-0.20, z_hi_m=1.20)
            except (ValueError, IndexError):
                points = None
        target_world = action.look_at_world
        if target_world is None:
            # No explicit look-at was sent: use the optical axis at the
            # requested standoff only as a work-distance sanity check.
            axis = np.asarray(target.rotation, dtype=np.float64)[:, 2]
            distance = float(action.standoff_m if action.standoff_m is not None else 0.55)
            target_world = np.asarray(target.translation, dtype=np.float64) + distance * axis
        # Judge the camera against the base pose the action will actually drive
        # to: ``camera_inside_base`` must describe the planned configuration, not
        # the current one (which rejected every legal plan from a parked base).
        base_pose = action.preferred_base_pose_world
        if base_pose is None:
            base_pose = None if self.robot is None else self.robot.world_from_base()
        result = self._safety.validate_camera(
            target,
            obstacle_points=points,
            target_world=target_world,
            base_pose=base_pose,
            occupancy=None if self.target_env is None else self.target_env.occupancy_map(),
        )
        self._log(f"safety action={action.action_id} ok={result.ok} reason={result.reason}")
        return result

    def _dispatch(self, action: RobotAction) -> ActionResult:
        kind = action.action_type
        if kind == ActionType.MOVE_TO_VIEW:
            return self._execute_move_to_view(action)
        if kind == ActionType.MOVE_BASE:
            return self._execute_move_base(action)
        if kind == ActionType.MOVE_ARM:
            return self._execute_move_arm(action)
        if kind == ActionType.CAPTURE_RGBD:
            return self._execute_capture(action)
        if kind == ActionType.STOP:
            self._done = True
            return self._make_result(action, "OK", detail={"stopped": True})
        if kind == ActionType.WAIT:
            updates = int(action.parameters.get("updates", 1))
            for _ in range(max(0, updates)):
                self.app.update()
            return self._make_result(action, "OK", detail={"updates": max(0, updates)})
        return self._make_result(
            action, "FAILED", failure_reason=f"unsupported_action_type:{kind}"
        )

    def _execute_move_to_view(self, action: RobotAction) -> ActionResult:
        target = action.target_camera_pose_world
        if not isinstance(target, Transform):
            return self._make_result(
                action, "FAILED", failure_reason="missing_target_camera_pose_world"
            )
        base_run_details: list[dict[str, Any]] = []
        plan = None
        attempts: list[dict[str, Any]] = []
        drive: dict[str, Any] | None = None
        actual_base = self.robot.world_from_base()
        base_error = float("inf")
        yaw_error = float("inf")
        for base_attempt in range(int(self.config.base_recovery_attempts) + 1):
            plan, attempts = self._plan_base_for_target(
                target, action.preferred_base_pose_world, standoff_m=action.standoff_m
            )
            if plan is None:
                return self._make_result(
                    action,
                    "FAILED",
                    failure_reason="no_reachable_base_pose",
                    detail={"attempts": list(attempts)},
                )
            if not self._retract_arm():
                return self._make_result(
                    action,
                    "FAILED",
                    failure_reason="arm_window_safety_stop",
                    detail={
                        "arm_window_safety_stop": True,
                        "arm_motion_phase": "retract",
                    },
                )
            trace = None
            if self.config.motion_trace_dir:
                suffix = "" if base_attempt == 0 else f"_retry{base_attempt}"
                trace = MotionTracer(
                    Path(self.config.motion_trace_dir)
                    / f"base_{action.action_id}{suffix}.csv",
                    episode_id=self.episode_id,
                    action_id=action.action_id,
                )
            drive = self._drive_to(plan.base_pose, plan.path, trace=trace)
            actual_base = self.robot.world_from_base()
            base_error = float(
                np.linalg.norm(actual_base.translation[:2] - plan.base_pose.translation[:2])
            )
            yaw_error = abs(
                wrap_angle(yaw_from_pose(actual_base) - yaw_from_pose(plan.base_pose))
            )
            run = {
                "attempt": base_attempt,
                "plan_source": plan.source,
                "path_length_m": float(plan.path.length_m),
                "updates": int(drive["updates"]),
                "timed_out": bool(drive["timed_out"]),
                "base_error_m": base_error,
                "base_yaw_error_deg": float(math.degrees(yaw_error)),
            }
            if "tilt_deg" in drive:
                run["base_tilt_deg"] = float(drive["tilt_deg"])
            if trace is not None:
                run["motion_trace"] = trace.summary()
            base_run_details.append(run)
            if bool(drive.get("tilt_exceeded")):
                # A tipped base is not a retryable controller timeout.
                return self._make_result(
                    action,
                    "FAILED",
                    failure_reason="base_tilt_exceeded",
                    detail={
                        "base_runs": base_run_details,
                        "base_error_m": base_error,
                        "base_yaw_error_deg": float(math.degrees(yaw_error)),
                    },
                )
            if not drive["timed_out"] and base_error <= float(self.config.base_pos_tolerance_m):
                break
            if base_attempt >= int(self.config.base_recovery_attempts):
                break
            # Bounded recovery: stop, settle, re-plan from the measured pose.
            for _ in range(max(0, int(self.config.base_recovery_settle_updates))):
                self.app.update()
                if getattr(self, "_diag_writer", None) is not None:
                    self._diag_settle_seq += 1
                    prefix = self._diag_action_id or DIAG_UNAVAILABLE
                    self._diag_phase_window_id = f"{prefix}:r{self._diag_settle_seq}"
                    self._diag_record(phase="recovery_settle", sample_role="settle")
            actual_base = self.robot.world_from_base()
        assert drive is not None and plan is not None
        detail: dict[str, Any] = {
            "base_source": plan.source,
            "base_plan": plan.base_pose.as_dict(),
            "base_error_m": base_error,
            "base_yaw_error_deg": float(math.degrees(yaw_error)),
            "base_path_length_m": float(plan.path.length_m),
            "base_path_waypoints": int(len(plan.path.points_xy)),
            "updates": int(drive["updates"]),
            "timed_out": bool(drive["timed_out"]),
            "base_recovery_runs": base_run_details,
            "attempts": list(attempts),
        }
        if "tilt_deg" in drive:
            detail["base_tilt_deg"] = float(drive["tilt_deg"])
        if bool(drive.get("tilt_exceeded")):
            return self._make_result(
                action, "FAILED", failure_reason="base_tilt_exceeded", detail=detail
            )
        if drive["timed_out"] or base_error > float(self.config.base_pos_tolerance_m):
            return self._make_result(
                action, "FAILED", failure_reason="base_move_incomplete", detail=detail
            )

        q_goal, ik_detail = self._solve_arm_for_camera(
            target,
            actual_base,
            initial_q=np.asarray(self.robot.read_joint_positions(), dtype=np.float64),
            position_tolerance_m=0.01,
            rotation_tolerance_deg=2.0,
        )
        detail["arm_ik"] = ik_detail
        if q_goal is None:
            return self._make_result(
                action, "FAILED", failure_reason="arm_ik_failed_at_actual_base", detail=detail
            )
        reached, arm_updates, arm_error = self._drive_arm(q_goal)
        detail["arm_reached"] = bool(reached)
        detail["arm_updates"] = int(arm_updates)
        detail["arm_joint_error_rad"] = float(arm_error)
        motion = getattr(self, "_last_arm_motion", {}) or {}
        detail["arm_ramp_triggered"] = bool(motion.get("ramp_triggered", False))
        detail["arm_ramp_updates"] = int(motion.get("ramp_updates") or 0)
        detail["arm_hold_updates"] = int(motion.get("hold_updates") or 0)
        detail["arm_motion_wall_time_s"] = float(motion.get("wall_time_s") or 0.0)
        if motion.get("error"):
            detail["arm_motion_error"] = str(motion["error"])
        if bool(motion.get("safety_stop")):
            detail["arm_window_safety_stop"] = True
            detail["arm_motion_phase"] = "drive_arm"
            return self._make_result(
                action,
                "FAILED",
                failure_reason="arm_window_safety_stop",
                detail=detail,
            )
        sensor = self._capture(action.action_id, planned=target)
        detail["captured_frame"] = int(sensor.simulation_frame_id)
        status = "OK" if sensor.observation_valid else "INVALID_OBSERVATION"
        return self._make_result(action, status, sensor=sensor, detail=detail)

    def _execute_move_base(self, action: RobotAction) -> ActionResult:
        goal = action.preferred_base_pose_world
        if not isinstance(goal, Transform):
            return self._make_result(
                action, "FAILED", failure_reason="missing_preferred_base_pose_world"
            )
        if goal.from_frame != MOBILE_BASE_FRAME or goal.to_frame != WORLD_FRAME:
            return self._make_result(
                action, "FAILED", failure_reason="base_pose_frame_mismatch"
            )
        grid = self.astar_grid()
        if grid is None:
            return self._make_result(action, "FAILED", failure_reason="no_obstacle_map")
        current_xy = np.asarray(self.robot.world_from_base().translation, dtype=np.float64)[:2]
        goal_xy = np.asarray(goal.translation, dtype=np.float64)[:2]
        path = grid.plan(current_xy, goal_xy)
        if not path.ok:
            return self._make_result(
                action, "FAILED", failure_reason="no_base_path", detail={"goal": goal.as_dict()}
            )
        if not self._retract_arm():
            return self._make_result(
                action,
                "FAILED",
                failure_reason="arm_window_safety_stop",
                detail={"arm_window_safety_stop": True, "arm_motion_phase": "retract"},
            )
        drive = self._drive_to(goal, path)
        actual = self.robot.world_from_base()
        error = float(np.linalg.norm(actual.translation[:2] - goal_xy))
        detail = {
            "base_error_m": error,
            "base_path_length_m": float(path.length_m),
            "updates": int(drive["updates"]),
            "timed_out": bool(drive["timed_out"]),
        }
        if drive["timed_out"] or error > float(self.config.base_pos_tolerance_m):
            return self._make_result(
                action, "FAILED", failure_reason="base_move_incomplete", detail=detail
            )
        return self._make_result(action, "OK", detail=detail)

    def _execute_move_arm(self, action: RobotAction) -> ActionResult:
        raw = action.parameters.get("joint_positions_rad")
        if raw is None:
            return self._make_result(
                action, "FAILED", failure_reason="missing_joint_positions_rad"
            )
        q = np.asarray(raw, dtype=np.float64)
        if q.ndim != 1 or not np.all(np.isfinite(q)):
            return self._make_result(
                action, "FAILED", failure_reason="invalid_joint_positions_rad"
            )
        try:
            self.robot.set_joint_targets(q)
        except ValueError as exc:
            return self._make_result(
                action, "FAILED", failure_reason="joint_target_rejected", detail={"error": str(exc)}
            )
        reached, updates, error = self._drive_arm(q)
        detail = {"arm_reached": bool(reached), "updates": int(updates), "arm_joint_error_rad": float(error)}
        if not reached:
            return self._make_result(
                action, "FAILED", failure_reason="arm_move_incomplete", detail=detail
            )
        return self._make_result(action, "OK", detail=detail)

    def _execute_capture(self, action: RobotAction) -> ActionResult:
        planned = action.target_camera_pose_world
        if planned is not None and not isinstance(planned, Transform):
            return self._make_result(
                action, "FAILED", failure_reason="invalid_target_camera_pose_world"
            )
        sensor = self._capture(action.action_id, planned=planned)
        detail = {"captured_frame": int(sensor.simulation_frame_id)}
        status = "OK" if sensor.observation_valid else "INVALID_OBSERVATION"
        return self._make_result(action, status, sensor=sensor, detail=detail)

    def _make_result(
        self,
        action: RobotAction,
        status: str,
        *,
        sensor: SensorFrame | None = None,
        failure_reason: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> ActionResult:
        joints = np.asarray(self.robot.read_joint_positions(), dtype=np.float64)
        return ActionResult(
            action_id=action.action_id,
            execution_status=status,
            actual_camera_pose=self.robot.camera_pose(),
            actual_base_pose=self.robot.world_from_base(),
            actual_arm_state_rad=tuple(float(v) for v in joints),
            observation_valid=bool(sensor.observation_valid) if sensor is not None else False,
            valid_target_pixels=int(sensor.target_valid_pixels) if sensor is not None else 0,
            valid_depth_pixels=int(sensor.depth_valid_pixels) if sensor is not None else 0,
            failure_reason=failure_reason,
            detail=dict(detail or {}),
        )

    # -- motion -------------------------------------------------------------

    def astar_grid(self):
        from ..motion.astar import BaseGrid

        if self.target_env is None:
            return None
        try:
            return BaseGrid(
                self.target_env.obstacle_points(z_lo_m=0.05, z_hi_m=0.70),
                GridSpec(res_m=0.05, margin_m=2.0, robot_radius_m=0.30),
            )
        except (ValueError, IndexError) as exc:  # no obstacle surface observed yet
            self._log(f"astar grid unavailable: {exc}")
            return None

    def _plan_base_for_target(
        self,
        target: Transform,
        preferred: Transform | None,
        *,
        standoff_m: float | None = None,
    ) -> tuple[_BasePlan | None, tuple[dict[str, Any], ...]]:
        if preferred is not None and not isinstance(preferred, Transform):
            raise TypeError("preferred_base_pose_world must be a Transform")
        grid = self.astar_grid()
        if grid is None:
            return None, ({"source": "none", "ok": False, "reason": "no_obstacle_map"},)
        current_xy = np.asarray(self.robot.world_from_base().translation, dtype=np.float64)[:2]
        home_q = np.asarray(self.robot.config.home_joints_rad, dtype=np.float64)
        candidates: list[tuple[str, Transform]] = []
        if preferred is not None:
            candidates.append(("preferred", preferred))
        requested = [] if standoff_m is None else [float(standoff_m)]
        standoffs: list[float] = []
        for standoff in requested + [float(self.config.base_standoff_m)] + [
            float(value) for value in self.config.base_standoff_trials_m
        ]:
            if all(abs(standoff - kept) > 1e-6 for kept in standoffs):
                standoffs.append(standoff)
        for standoff in standoffs:
            candidates.append(
                (
                    f"derived_{standoff:.2f}",
                    base_pose_from_camera_pose(
                        target, standoff_m=standoff, base_z_m=float(self.config.base_z_m)
                    ),
                )
            )
        attempts: list[dict[str, Any]] = []
        for source, plan_base in candidates:
            goal_xy = np.asarray(plan_base.translation, dtype=np.float64)[:2]
            path = grid.plan(current_xy, goal_xy)
            if not path.ok:
                attempts.append({"source": source, "ok": False, "reason": "no_base_path"})
                continue
            end_error = float(np.linalg.norm(path.points_xy[-1] - goal_xy))
            if end_error > float(self.config.base_goal_slack_m):
                attempts.append(
                    {
                        "source": source,
                        "ok": False,
                        "reason": "base_path_dead_end",
                        "end_error_m": end_error,
                    }
                )
                continue
            q_goal, ik_detail = self._solve_arm_for_camera(
                target,
                plan_base,
                initial_q=home_q,
                position_tolerance_m=0.02,
                rotation_tolerance_deg=3.0,
            )
            if q_goal is None:
                attempts.append(
                    {"source": source, "ok": False, "reason": "arm_unreachable", "ik": ik_detail}
                )
                continue
            delta = float(np.max(np.abs(q_goal - home_q)))
            if delta > float(self.config.max_ik_joint_delta_rad):
                attempts.append(
                    {
                        "source": source,
                        "ok": False,
                        "reason": "arm_joint_delta_too_large",
                        "max_joint_delta_rad": delta,
                    }
                )
                continue
            attempts.append({"source": source, "ok": True, "ik": ik_detail})
            return (
                _BasePlan(
                    base_pose=plan_base,
                    path=path,
                    q_planned=np.asarray(q_goal, dtype=np.float64),
                    source=source,
                ),
                tuple(attempts),
            )
        return None, tuple(attempts)

    def _tool_target_from_camera(
        self, camera_pose: Transform, world_from_base: Transform
    ) -> Transform:
        world_from_tool = camera_pose.compose(tool_from_camera_optical().inverse())
        world_from_arm = world_from_base.compose(self.robot.base_from_arm())
        return world_from_arm.inverse().compose(world_from_tool)

    def _solve_arm_for_camera(
        self,
        camera_pose: Transform,
        world_from_base: Transform,
        *,
        initial_q: np.ndarray,
        position_tolerance_m: float,
        rotation_tolerance_deg: float,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        from rgbd_recon.robot.ik import solve_ik

        target = self._tool_target_from_camera(camera_pose, world_from_base)
        ik = solve_ik(
            self.robot.chain,
            target,
            initial_q=initial_q,
            position_tolerance_m=float(position_tolerance_m),
            rotation_tolerance_deg=float(rotation_tolerance_deg),
        )
        detail = {
            "ok": bool(ik.ok and ik.q is not None),
            "position_error_m": float(ik.position_error_m),
            "rotation_error_deg": float(ik.rotation_error_deg),
            "nfev": int(ik.nfev),
        }
        q = None if (not ik.ok or ik.q is None) else np.asarray(ik.q, dtype=np.float64)
        return q, detail

    def _retract_arm(self) -> bool:
        """Retract the arm to home with the R5.2 soft-gain transit ramp.

        R5.1 smoothed ``_drive_arm``; the retract move was left as a single
        stiff step and is the excitation source of the base yaw oscillation
        documented in ``docs/STAGE_C_YAW_CAUSAL_ANALYSIS.md``. For moves above
        ``arm_transit_min_travel_rad`` this mirrors the R5.1 scheme: the target
        is interpolated by at most ``arm_transit_rad_per_update`` per update
        under lowered gains, which are restored before the original hold loop.
        Small retracts keep the legacy single-step path unchanged.
        """

        started = time.perf_counter()
        cfg = self.config
        updates = 0
        ramp_updates = 0
        hold_updates = 0
        worst = float("inf")
        motion: dict[str, Any] = {
            "ok": False,
            "ramp_triggered": False,
            "ramp_updates": 0,
            "hold_updates": 0,
            "total_updates": 0,
            "travel_rad": None,
            "wall_time_s": 0.0,
            "final_joint_error": None,
        }
        self._last_retract_motion = motion
        self._begin_arm_window("retract")
        try:
            goal = np.asarray(
                self.robot.config.home_joints_rad, dtype=np.float64
            ).reshape(-1)
            if goal.size != 6 or not np.all(np.isfinite(goal)):
                motion["error"] = "invalid_home_target"
                return False
            start = np.asarray(
                self.robot.read_joint_positions(), dtype=np.float64
            ).reshape(-1)
            if start.size != goal.size or not np.all(np.isfinite(start)):
                motion["error"] = "invalid_joint_state"
                return False
            travel = float(np.max(np.abs(goal - start)))
            if not math.isfinite(travel):
                motion["error"] = "non_finite_travel"
                return False
            motion["travel_rad"] = travel
            step = float(cfg.arm_transit_rad_per_update)
            steps = max(1, int(math.ceil(travel / step)))
            triggered = steps > 1 and travel > float(cfg.arm_transit_min_travel_rad)
            motion["ramp_triggered"] = bool(triggered)
            articulation = self.robot.drive.articulation
            indices = self.robot._arm_dof_indices
            if triggered:
                articulation.set_dof_gains(
                    stiffnesses=float(cfg.arm_transit_stiffness),
                    dampings=float(cfg.arm_transit_damping),
                    dof_indices=indices,
                )
                try:
                    for index in range(1, steps + 1):
                        target = start + (float(index) / float(steps)) * (goal - start)
                        self.robot.set_joint_targets(target)
                        self.app.update()
                        updates += 1
                        ramp_updates += 1
                        if not self._arm_tick("retract"):
                            motion["safety_stop"] = True
                            motion["error"] = "arm_window_safety_stop"
                            return False
                finally:
                    # Restore the operating gains before the hold loop: the
                    # final approach must keep the legacy stiffness.
                    try:
                        articulation.set_dof_gains(
                            stiffnesses=float(self.robot.config.arm_stiffness),
                            dampings=float(self.robot.config.arm_damping),
                            dof_indices=indices,
                        )
                    except Exception as exc:  # pragma: no cover - hardware path
                        motion["gain_restore_error"] = f"{type(exc).__name__}:{exc}"
            self.robot.set_joint_targets(goal)
            for _ in range(int(cfg.retract_updates)):
                self.app.update()
                updates += 1
                hold_updates += 1
                if not self._arm_tick("retract"):
                    motion["safety_stop"] = True
                    motion["error"] = "arm_window_safety_stop"
                    return False
                current = np.asarray(
                    self.robot.read_joint_positions(), dtype=np.float64
                ).reshape(-1)
                if current.size != goal.size:
                    motion["error"] = "invalid_joint_state"
                    return False
                worst = float(np.max(np.abs(current - goal)))
            motion["ok"] = True
            motion["final_joint_error"] = worst
            return True
        except Exception as exc:
            # Never keep issuing targets after a failure; the finally block
            # restores the operating gains either way.
            motion["error"] = f"{type(exc).__name__}:{exc}"
            return False
        finally:
            motion["total_updates"] = updates
            motion["ramp_updates"] = ramp_updates
            motion["hold_updates"] = hold_updates
            motion["wall_time_s"] = float(time.perf_counter() - started)

    # ------------------------------------------------------------------ R2.1
    def set_arm_tick_hook(self, hook: Any) -> None:
        """Install ``hook(sample) -> bool`` for every arm-motion physics tick.

        The hook enforces the R2.1 attitude monitor; ``False`` asks the caller to
        stop issuing arm targets immediately. ``None`` disables sampling.
        """

        self._arm_tick_hook = hook

    def _begin_arm_window(self, phase: str) -> None:
        if getattr(self, "_arm_tick_hook", None) is None:
            return
        self._arm_phase = str(phase)
        self._arm_phase_ticks = 0
        self._arm_phase_start_pose = self.robot.world_from_base()
        self._arm_phase_start_joints = [
            float(v) for v in self.robot.read_joint_positions()
        ]
        if getattr(self, "_diag_writer", None) is not None:
            self._diag_window += 1
            prefix = self._diag_action_id or DIAG_UNAVAILABLE
            self._diag_phase_window_id = f"{prefix}:w{self._diag_window}"
            self._diag_record(phase=str(phase), sample_role="pre")

    def _arm_tick(self, phase: str) -> bool:
        hook = getattr(self, "_arm_tick_hook", None)
        if hook is None:
            return True
        self._arm_ticks_total = int(getattr(self, "_arm_ticks_total", 0)) + 1
        self._arm_phase_ticks = int(getattr(self, "_arm_phase_ticks", 0)) + 1
        sample = {
            "phase": str(phase),
            "timestamp_s": float(time.monotonic()),
            "physics_tick": int(self._arm_ticks_total),
            "phase_tick": int(self._arm_phase_ticks),
            "base_pose": self.robot.world_from_base(),
            "phase_start_pose": self._arm_phase_start_pose,
            "joint_positions": [float(v) for v in self.robot.read_joint_positions()],
            "phase_start_joints": self._arm_phase_start_joints,
        }
        try:
            allowed = bool(hook(sample))
        except Exception:  # pragma: no cover - defensive: unknown state is unsafe
            allowed = False
        self._diag_record(
            phase=phase,
            sample_role="tick",
            arm_physics_tick=int(self._arm_ticks_total),
            phase_tick=int(self._arm_phase_ticks),
            safety_status="ok" if allowed else "stop_requested",
        )
        return allowed

    # -- Stage C diagnostics (observation only) -----------------------------

    def _diag_init(self) -> None:
        self._diag_writer: _DiagTickWriter | None = None
        self._diag_seq = 0
        self._diag_physics_tick = 0
        self._diag_window = 0
        self._diag_settle_seq = 0
        self._diag_action_id: str | None = None
        self._diag_step_index: int | None = None
        self._diag_step_source = DIAG_UNAVAILABLE
        self._diag_phase_window_id: str | None = None
        self._diag_prev_yaw_deg: float | None = None
        self._diag_prev_host_s: float | None = None
        self._diag_sample_s: list[float] = []
        if not diag_is_enabled():
            return
        directory = os.environ.get(DIAG_DIR_ENV, "")
        try:
            self._diag_writer = _DiagTickWriter(
                directory, run_id=os.environ.get(DIAG_RUN_ENV)
            )
        except Exception as exc:  # diagnostics must never break motion
            self._diag_writer = None
            self._log(f"diagnostics disabled: {exc}")

    def _diag_read_state(self) -> dict[str, Any]:
        """Best-effort per-tick snapshot; every failure stays ``unavailable``."""

        state: dict[str, Any] = {
            "x": None,
            "y": None,
            "z": None,
            "yaw": None,
            "tilt": None,
            "pitch": None,
            "roll": None,
            "vx": None,
            "vy": None,
            "wz": None,
            "wheel_left": None,
            "wheel_right": None,
            "wheel_left_target": None,
            "wheel_right_target": None,
            "q": [None] * 6,
            "dq": [None] * 6,
            "effort": [None] * 6,
            "sim_time": None,
            "effort_note": "",
        }
        robot = self.robot
        if robot is None:
            return state
        try:
            pose = robot.world_from_base()
            matrix = np.asarray(pose.rotation, dtype=np.float64)
            state["x"], state["y"], state["z"] = (
                float(value) for value in np.asarray(pose.translation, dtype=np.float64)[:3]
            )
            yaw = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
            state["yaw"] = yaw
            state["tilt"] = math.degrees(
                math.acos(float(np.clip(matrix[2, 2], -1.0, 1.0)))
            )
            pitch, roll = diag_pitch_roll_deg(matrix, yaw)
            state["pitch"], state["roll"] = pitch, roll
        except Exception:
            pass
        try:
            positions = np.asarray(robot.read_joint_positions(), dtype=np.float64).reshape(-1)
            for index in range(min(6, positions.size)):
                state["q"][index] = float(positions[index])
        except Exception:
            pass
        articulation = None
        try:
            articulation = robot.drive.articulation
        except Exception:
            articulation = None
        if articulation is None:
            return state
        try:
            state["sim_time"] = float(robot.drive.sim_time)
        except Exception:
            pass
        try:
            wheel_left, wheel_right = robot.drive.read_wheel_velocities()
            state["wheel_left"] = float(wheel_left)
            state["wheel_right"] = float(wheel_right)
        except Exception:
            pass
        try:
            targets = articulation.get_dof_velocity_targets(
                dof_indices=robot.drive._wheel_dof_indices
            )
            array = np.asarray(
                targets.numpy() if hasattr(targets, "numpy") else targets, dtype=np.float64
            ).reshape(-1)
            if array.size >= 2:
                state["wheel_left_target"] = float(array[0])
                state["wheel_right_target"] = float(array[1])
        except Exception:
            pass
        try:
            linear, angular = articulation.get_velocities()
            lin = np.asarray(
                linear.numpy() if hasattr(linear, "numpy") else linear, dtype=np.float64
            ).reshape(-1, 3)[0]
            ang = np.asarray(
                angular.numpy() if hasattr(angular, "numpy") else angular, dtype=np.float64
            ).reshape(-1, 3)[0]
            state["vx"], state["vy"], state["wz"] = float(lin[0]), float(lin[1]), float(ang[2])
        except Exception:
            pass
        try:
            velocities = articulation.get_dof_velocities(dof_indices=robot._arm_dof_indices)
            values = np.asarray(
                velocities.numpy() if hasattr(velocities, "numpy") else velocities,
                dtype=np.float64,
            ).reshape(-1)
            for index in range(min(6, values.size)):
                state["dq"][index] = float(values[index])
        except Exception:
            pass
        try:
            efforts = articulation.get_dof_efforts(dof_indices=robot._arm_dof_indices)
            values = np.asarray(
                efforts.numpy() if hasattr(efforts, "numpy") else efforts, dtype=np.float64
            ).reshape(-1)
            if values.size and float(np.max(np.abs(values))) <= 1e-9:
                # The Isaac articulation view reports 0.0 for these position
                # drives even while the arm moves; 0 is not a measurement.
                state["effort_note"] = "efforts_unavailable(api_reports_zero)"
            else:
                for index in range(min(6, values.size)):
                    state["effort"][index] = float(values[index])
        except Exception:
            state["effort_note"] = "efforts_unavailable(read_error)"
        return state

    def _diag_record(
        self,
        *,
        phase: str,
        sample_role: str,
        arm_physics_tick: int | None = None,
        phase_tick: int | None = None,
        safety_status: str = "ok",
        note: str = "",
    ) -> None:
        writer = getattr(self, "_diag_writer", None)
        if writer is None:
            return
        started = time.perf_counter()
        host_s = time.monotonic()
        state = self._diag_read_state()
        yaw = state["yaw"]
        yaw_rate = diag_yaw_rate_deg_s(
            self._diag_prev_yaw_deg, self._diag_prev_host_s, yaw, host_s
        )
        if sample_role != "pre":
            self._diag_prev_yaw_deg = yaw
            self._diag_prev_host_s = host_s
            self._diag_physics_tick += 1
        row: dict[str, Any] = {
            "diag_seq": self._diag_seq,
            "run_id": writer.run_id,
            "action_id": self._diag_action_id,
            "step_index": self._diag_step_index,
            "step_index_source": self._diag_step_source,
            "phase": phase,
            "sample_role": sample_role,
            "diag_phase_window_id": self._diag_phase_window_id,
            "physics_tick": self._diag_physics_tick,
            "arm_physics_tick": arm_physics_tick,
            "phase_tick": phase_tick,
            "host_time_s": diag_number(host_s),
            "sim_time_s": diag_number(state["sim_time"]),
            "x_m": diag_number(state["x"]),
            "y_m": diag_number(state["y"]),
            "z_m": diag_number(state["z"]),
            "yaw_deg": diag_number(yaw),
            "pitch_deg": diag_number(state["pitch"]),
            "roll_deg": diag_number(state["roll"]),
            "tilt_deg": diag_number(state["tilt"]),
            "yaw_rate_fd_deg_s": diag_number(yaw_rate),
            "vx_mps": diag_number(state["vx"]),
            "vy_mps": diag_number(state["vy"]),
            "wz_rad_s": diag_number(state["wz"]),
            "wheel_left_actual_rad_s": diag_number(state["wheel_left"]),
            "wheel_right_actual_rad_s": diag_number(state["wheel_right"]),
            "wheel_left_target_rad_s": diag_number(state["wheel_left_target"]),
            "wheel_right_target_rad_s": diag_number(state["wheel_right_target"]),
            "safety_status": str(safety_status),
            "note": str(note or state.get("effort_note") or ""),
        }
        for index in range(6):
            row[f"q{index}"] = diag_number(state["q"][index])
            row[f"dq{index}"] = diag_number(state["dq"][index])
            row[f"effort{index}"] = diag_number(state["effort"][index])
        try:
            writer.record(row)
            self._diag_seq += 1
            self._diag_sample_s.append((time.perf_counter() - started) * 1e3)
            if str(safety_status) != "ok":
                writer.flush()
                self._diag_write_summary()
        except Exception as exc:  # never break motion for diagnostics
            self._diag_writer = None
            self._log(f"diagnostics stopped: {exc}")

    def _diag_write_summary(self) -> None:
        writer = getattr(self, "_diag_writer", None)
        if writer is None:
            return
        try:
            payload = {
                "schema": "m4-3.2.stage-c-yawdiag.1",
                "run_id": writer.run_id,
                "csv": writer.path.name,
                "rows": int(writer.rows),
                "physics_ticks": int(getattr(self, "_diag_physics_tick", 0)),
                "arm_ticks": int(getattr(self, "_arm_ticks_total", 0)),
                "sample_ms": {
                    "n": len(getattr(self, "_diag_sample_s", [])),
                    "mean": float(np.mean(self._diag_sample_s)) if self._diag_sample_s else None,
                    "max": float(np.max(self._diag_sample_s)) if self._diag_sample_s else None,
                },
            }
            path = writer.path.with_name("stage_c_yaw_diag_summary.json")
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _diag_report(self) -> dict[str, Any]:
        writer = getattr(self, "_diag_writer", None)
        if writer is None:
            return {}
        try:
            writer.flush()
            self._diag_write_summary()
            writer.close()
        finally:
            samples = self._diag_sample_s
            report = writer.summary()
            report["physics_ticks"] = int(self._diag_physics_tick)
            if samples:
                report["sample_ms_mean"] = float(sum(samples) / len(samples))
                report["sample_ms_max"] = float(max(samples))
            return report

    def _drive_to(self, goal: Transform, path: BasePath, trace: MotionTracer | None = None) -> dict[str, Any]:
        """Wheel-velocity path following, then in-place yaw alignment."""

        def tilt_deg(pose: Transform) -> float:
            up = np.asarray(pose.rotation, dtype=np.float64)[:, 2]
            return float(math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0)))))
        drive = self.robot.drive
        cfg = self.robot.drive.config
        radius = float(cfg.wheel_radius_m)
        wheel_base = float(cfg.wheel_base_m)
        points = np.asarray(path.points_xy, dtype=np.float64)
        goal_yaw = yaw_from_pose(goal)
        updates = 0
        timed_out = False
        timed_out_index = -1
        for index in range(1, points.shape[0]):
            waypoint = points[index]
            for _ in range(int(self.config.waypoint_max_updates)):
                pose = self.robot.world_from_base()
                dx = float(waypoint[0] - pose.translation[0])
                dy = float(waypoint[1] - pose.translation[1])
                distance = math.hypot(dx, dy)
                if distance < float(self.config.base_waypoint_tolerance_m):
                    break
                heading = math.atan2(dy, dx)
                error = wrap_angle(heading - yaw_from_pose(pose))
                linear = 0.0 if abs(error) > float(self.config.drive_align_threshold_rad) else min(
                    float(self.config.drive_max_linear_mps),
                    max(float(self.config.drive_min_linear_mps), float(self.config.drive_distance_gain) * distance),
                )
                angular = float(
                    np.clip(
                        float(self.config.drive_omega_gain) * error,
                        -float(self.config.drive_omega_max),
                        float(self.config.drive_omega_max),
                    )
                )
                left, right = wheel_velocities_for_twist(
                    linear, angular, wheel_radius_m=radius, wheel_base_m=wheel_base
                )
                drive.set_wheel_velocity(left, right)
                drive.step(1)
                updates += 1
                actual = self.robot.world_from_base()
                if tilt_deg(actual) > float(self.config.base_max_tilt_deg):
                    drive.stop()
                    if trace is not None:
                        trace.add(
                            sim_time_s=float(drive.sim_time),
                            physics_dt_s=float(drive.physics_dt),
                            controller_phase="TILT_ABORT",
                            waypoint_index=index,
                            base_x=float(actual.translation[0]),
                            base_y=float(actual.translation[1]),
                            base_yaw_rad=float(yaw_from_pose(actual)),
                            goal_x=float(goal.translation[0]),
                            goal_y=float(goal.translation[1]),
                            goal_yaw_rad=float(goal_yaw),
                            position_error_m=float(distance),
                            heading_error_rad=float(error),
                            linear_cmd_mps=0.0,
                            angular_cmd_rad_s=0.0,
                            contact_state="unavailable",
                            collision_state="tilt_abort",
                            completion_predicates=f"tilt_deg={tilt_deg(actual):.3f}",
                            failure_reason="EXECUTION_STALLED",
                        )
                        trace.save()
                    return {
                        "updates": updates,
                        "timed_out": False,
                        "timed_out_waypoint": -1,
                        "tilt_exceeded": True,
                        "tilt_deg": tilt_deg(actual),
                    }
                if trace is not None:
                    actual_linear, actual_angular = drive.base_twist()
                    actual_left, actual_right = drive.read_wheel_velocities()
                    remaining = float(np.linalg.norm(points[index:] - actual.translation[:2], axis=1).sum())
                    trace.add(
                        sim_time_s=float(drive.sim_time),
                        physics_dt_s=float(drive.physics_dt),
                        controller_phase="TRACK_PATH",
                        waypoint_index=index,
                        waypoint_x=float(waypoint[0]),
                        waypoint_y=float(waypoint[1]),
                        base_x=float(actual.translation[0]),
                        base_y=float(actual.translation[1]),
                        base_yaw_rad=float(yaw_from_pose(actual)),
                        goal_x=float(goal.translation[0]),
                        goal_y=float(goal.translation[1]),
                        goal_yaw_rad=float(goal_yaw),
                        position_error_m=float(distance),
                        heading_error_rad=float(error),
                        linear_cmd_mps=float(linear),
                        angular_cmd_rad_s=float(angular),
                        left_wheel_cmd_rad_s=float(left),
                        right_wheel_cmd_rad_s=float(right),
                        left_wheel_actual_rad_s=float(actual_left),
                        right_wheel_actual_rad_s=float(actual_right),
                        path_remaining_m=float(remaining),
                        path_progress_m=float(max(0.0, float(path.length_m) - remaining)),
                        contact_state="unavailable",
                        collision_state="unavailable",
                        completion_predicates="",
                        failure_reason="",
                    )
            else:
                timed_out = True
                timed_out_index = index
                if trace is not None:
                    trace.add(
                        sim_time_s=float(drive.sim_time),
                        physics_dt_s=float(drive.physics_dt),
                        controller_phase="TRACK_PATH_TIMEOUT",
                        waypoint_index=index,
                        waypoint_x=float(waypoint[0]),
                        waypoint_y=float(waypoint[1]),
                        base_x=float(pose.translation[0]),
                        base_y=float(pose.translation[1]),
                        base_yaw_rad=float(yaw_from_pose(pose)),
                        goal_x=float(goal.translation[0]),
                        goal_y=float(goal.translation[1]),
                        goal_yaw_rad=float(goal_yaw),
                        position_error_m=float(distance),
                        heading_error_rad=float(error),
                        path_remaining_m=float(distance),
                        contact_state="unavailable",
                        collision_state="unavailable",
                        completion_predicates="waypoint_timeout",
                        failure_reason="EXECUTION_TIMEOUT",
                    )
                break
        yaw_target = goal_yaw
        for _ in range(int(self.config.yaw_max_updates)):
            error = wrap_angle(yaw_target - yaw_from_pose(self.robot.world_from_base()))
            if abs(error) < float(self.config.yaw_tolerance_rad):
                break
            angular = float(
                np.clip(
                    float(self.config.yaw_omega_gain) * error,
                    -float(self.config.yaw_omega_max),
                    float(self.config.yaw_omega_max),
                )
            )
            left, right = wheel_velocities_for_twist(
                0.0, angular, wheel_radius_m=radius, wheel_base_m=wheel_base
            )
            drive.set_wheel_velocity(left, right)
            drive.step(1)
            updates += 1
            if trace is not None:
                actual = self.robot.world_from_base()
                actual_left, actual_right = drive.read_wheel_velocities()
                trace.add(
                    sim_time_s=float(drive.sim_time),
                    physics_dt_s=float(drive.physics_dt),
                    controller_phase="FINAL_ALIGN",
                    base_x=float(actual.translation[0]),
                    base_y=float(actual.translation[1]),
                    base_yaw_rad=float(yaw_from_pose(actual)),
                    goal_x=float(goal.translation[0]),
                    goal_y=float(goal.translation[1]),
                    goal_yaw_rad=float(goal_yaw),
                    heading_error_rad=float(error),
                    angular_cmd_rad_s=float(angular),
                    left_wheel_cmd_rad_s=float(left),
                    right_wheel_cmd_rad_s=float(right),
                    left_wheel_actual_rad_s=float(actual_left),
                    right_wheel_actual_rad_s=float(actual_right),
                    contact_state="unavailable",
                    collision_state="unavailable",
                    completion_predicates="",
                    failure_reason="",
                )
        drive.stop()
        if getattr(self, "_diag_writer", None) is None:
            drive.step(20)
        else:
            for _ in range(20):
                drive.step(1)
                self._diag_settle_seq += 1
                prefix = self._diag_action_id or DIAG_UNAVAILABLE
                self._diag_phase_window_id = f"{prefix}:s{self._diag_settle_seq}"
                self._diag_record(phase="settle", sample_role="settle")
        updates += 20
        if trace is not None:
            actual = self.robot.world_from_base()
            trace.add(
                sim_time_s=float(drive.sim_time),
                physics_dt_s=float(drive.physics_dt),
                controller_phase="SETTLE",
                base_x=float(actual.translation[0]),
                base_y=float(actual.translation[1]),
                base_yaw_rad=float(yaw_from_pose(actual)),
                goal_x=float(goal.translation[0]),
                goal_y=float(goal.translation[1]),
                goal_yaw_rad=float(goal_yaw),
                heading_error_rad=float(wrap_angle(goal_yaw - yaw_from_pose(actual))),
                contact_state="unavailable",
                collision_state="unavailable",
                completion_predicates="settled",
                failure_reason="EXECUTION_TIMEOUT" if timed_out else "",
            )
            trace.save()
        return {
            "updates": updates,
            "timed_out": timed_out,
            "timed_out_waypoint": timed_out_index,
            "tilt_exceeded": False,
            "tilt_deg": tilt_deg(self.robot.world_from_base()),
        }

    def _drive_arm(self, q_goal: np.ndarray) -> tuple[bool, int, float]:
        """Drive the arm to ``q_goal`` with a soft-gain transit ramp.

        A single step command at the operating stiffness saturates the shoulder
        torque; the resulting reaction torque can tip the mobile base over (see
        ``docs/M4_3_2_R5_BASE_STABILITY_REPORT.md``). For moves above
        ``arm_transit_min_travel_rad`` the target is interpolated by at most
        ``arm_transit_rad_per_update`` per ``app.update`` and the joint gains are
        lowered during the transit. The operating gains are always restored
        (``finally``) before the original hold/timeout loop, so success/failure
        semantics are unchanged.
        """
        started = time.perf_counter()
        cfg = self.config
        updates = 0
        ramp_updates = 0
        hold_updates = 0
        worst = float("inf")
        motion: dict[str, Any] = {
            "ok": False,
            "ramp_triggered": False,
            "ramp_updates": 0,
            "hold_updates": 0,
            "total_updates": 0,
            "travel_rad": None,
            "wall_time_s": 0.0,
            "final_joint_error": None,
        }
        self._last_arm_motion = motion
        try:
            goal = np.asarray(q_goal, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            motion["error"] = "invalid_joint_target"
            return False, 0, worst
        if goal.size != 6 or not np.all(np.isfinite(goal)):
            motion["error"] = "invalid_joint_target"
            return False, 0, worst
        try:
            start = np.asarray(self.robot.read_joint_positions(), dtype=np.float64).reshape(-1)
        except Exception as exc:  # pragma: no cover - hardware path
            motion["error"] = f"read_joint_positions:{type(exc).__name__}"
            return False, 0, worst
        if start.size != goal.size or not np.all(np.isfinite(start)):
            motion["error"] = "invalid_joint_state"
            return False, 0, worst
        travel = float(np.max(np.abs(goal - start)))
        if not math.isfinite(travel):
            motion["error"] = "non_finite_travel"
            return False, 0, worst
        motion["travel_rad"] = travel
        step = float(cfg.arm_transit_rad_per_update)
        steps = max(1, int(math.ceil(travel / step)))
        triggered = steps > 1 and travel > float(cfg.arm_transit_min_travel_rad)
        motion["ramp_triggered"] = bool(triggered)
        self._begin_arm_window("drive_arm")
        articulation = self.robot.drive.articulation
        indices = self.robot._arm_dof_indices
        gains_soft = False
        try:
            if triggered:
                articulation.set_dof_gains(
                    stiffnesses=float(cfg.arm_transit_stiffness),
                    dampings=float(cfg.arm_transit_damping),
                    dof_indices=indices,
                )
                gains_soft = True
                try:
                    for index in range(1, steps + 1):
                        target = start + (float(index) / float(steps)) * (goal - start)
                        self.robot.set_joint_targets(target)
                        self.app.update()
                        updates += 1
                        ramp_updates += 1
                        if not self._arm_tick("drive_arm"):
                            motion["safety_stop"] = True
                            motion["error"] = "arm_window_safety_stop"
                            return False, updates, worst
                finally:
                    # Restore the operating gains *before* the hold loop: the
                    # final approach must keep the legacy stiffness.
                    try:
                        articulation.set_dof_gains(
                            stiffnesses=float(self.robot.config.arm_stiffness),
                            dampings=float(self.robot.config.arm_damping),
                            dof_indices=indices,
                        )
                        gains_soft = False
                    except Exception as exc:  # pragma: no cover - hardware path
                        motion["gain_restore_error"] = f"{type(exc).__name__}:{exc}"
            self.robot.set_joint_targets(goal)
            for _ in range(int(cfg.arm_max_updates)):
                self.app.update()
                updates += 1
                hold_updates += 1
                if not self._arm_tick("drive_arm"):
                    motion["safety_stop"] = True
                    motion["error"] = "arm_window_safety_stop"
                    return False, updates, worst
                current = np.asarray(
                    self.robot.read_joint_positions(), dtype=np.float64
                ).reshape(-1)
                if current.size != goal.size:
                    motion["error"] = "invalid_joint_state"
                    return False, updates, worst
                worst = float(np.max(np.abs(current - goal)))
                if worst < float(cfg.arm_tolerance_rad):
                    motion["ok"] = True
                    return True, updates, worst
            motion["error"] = "timeout"
            return False, updates, worst
        except Exception as exc:
            # Never keep commanding targets after a failure; the finally block
            # restores the operating gains either way.
            motion["error"] = f"{type(exc).__name__}:{exc}"
            return False, updates, worst
        finally:
            if gains_soft:
                try:
                    articulation.set_dof_gains(
                        stiffnesses=float(self.robot.config.arm_stiffness),
                        dampings=float(self.robot.config.arm_damping),
                        dof_indices=indices,
                    )
                except Exception as exc:  # pragma: no cover - hardware path
                    motion["gain_restore_error"] = f"{type(exc).__name__}:{exc}"
            motion["ramp_updates"] = ramp_updates
            motion["hold_updates"] = hold_updates
            motion["total_updates"] = updates
            if math.isfinite(worst):
                motion["final_joint_error"] = worst
            motion["wall_time_s"] = float(time.perf_counter() - started)

