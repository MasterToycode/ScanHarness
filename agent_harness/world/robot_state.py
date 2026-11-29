"""Robot & sensor layer (layer 3) for the M3-2.2 world model.

One frame, one honest state
---------------------------
This adapter turns a platform observation (``ObservationBundle`` or any
duck-typed object exposing ``sensor`` / ``robot`` / ``camera_pose``) into
:class:`agent_harness.world.types.RobotSensorState`.  It is read-only: it never
touches the simulator, the maps or the motion stack, and it imports nothing from
``m2b``.

Four transforms, one self-check
-------------------------------
The camera pose is recomputed from the physical chain and then compared with the
FK pose the frame was actually mapped with::

    T_world_camera = T_world_base @ T_base_ee @ T_ee_camera

* ``T_world_base``: ``robot.base_pose`` (live base read-back).
* ``T_base_ee``: ``robot.base_from_arm`` @ ``chain.fk(q)``.  ``chain.fk`` returns
  ``base_from_tool`` (arm base -> ``wrist_3_link``), so the chassis mounting
  plate is folded in here to keep the product exact.
* ``T_ee_camera``: ``tool_from_camera_optical(MOUNT_TRANSLATION_M)``.
* ``T_world_camera``: the product, stored under ``transforms`` for the audit.

``consistency["max_abs_delta_m"]`` is the largest absolute element difference of
the two 4x4 matrices compared with ``robot.camera_pose`` (falling back to
``sensor.poses.actual``).  Rotation entries are dimensionless, so the name is
kept for continuity with the task contract while the value is a matrix-element
delta.  A mismatch is recorded, never raised: state building must not stop an
episode.

What is not measured
--------------------
Base linear/angular velocity, arm joint velocities and pose covariance do not
exist anywhere in this repository (no simulation articulation velocity is read
into the observation), so they stay ``None`` and are named in ``unavailable`` -
never zero-filled.  Without ``chain`` the end-effector pose and the joint-limit
margin are ``None`` for the same reason, while every other field is still filled.

``meta.status`` is ``"degraded"`` only when the end-effector pose or the
self-check is missing; the structurally absent velocities are reported through
``unavailable`` instead, otherwise every frame in this repository would be
permanently degraded.

The simulator's oracle camera pose is dropped at this boundary: it is never read
and never serialised.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from rgbd_recon.robot.camera_mount import MOUNT_TRANSLATION_M, tool_from_camera_optical

from .types import (
    LAYER_ROBOT,
    STATUS_AVAILABLE,
    STATUS_DEGRADED,
    LayerMeta,
    RobotSensorState,
)

#: Largest element-wise difference still treated as the same pose (4x4 matrix).
CONSISTENCY_TOLERANCE_M = 1e-6

#: Entries that are structurally unavailable in this repository (never zero).
UNAVAILABLE_FROM_SIM = ("base_velocity", "arm_joint_velocities", "pose_uncertainty")

_INTRINSIC_KEYS = ("fx", "fy", "cx", "cy", "width", "height")


def _field(obj: Any, name: str) -> Any:
    """Read ``obj.name`` if present, else ``None`` (never raises AttributeError)."""
    return getattr(obj, name, None)


def _matrix_of(pose: Any, name: str) -> np.ndarray:
    """4x4 float64 matrix of a :class:`Transform`-like object (or a raw matrix)."""
    getter = getattr(pose, "matrix", None)
    if callable(getter):
        return np.asarray(getter(), dtype=np.float64)
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be a Transform-like pose or a 4x4 matrix, got {matrix.shape}")
    return matrix


def _matrix_tuple(matrix: Any) -> tuple[tuple[float, ...], ...]:
    """JSON-friendly tuple-of-tuples copy of a 4x4 matrix."""
    return tuple(tuple(float(v) for v in row) for row in np.asarray(matrix, dtype=np.float64))


def _yaw_from_matrix(matrix: np.ndarray) -> float:
    """Planar heading of the base, same convention as ``m2b.platform.isaac_sim``."""
    return float(np.arctan2(float(matrix[1, 0]), float(matrix[0, 0])))


def _joint_limit_margin(chain: Any, joint_positions: Sequence[float]) -> float | None:
    """Smallest distance from any joint to either of its URDF limits (rad)."""
    lower = _field(chain, "lower")
    upper = _field(chain, "upper")
    if lower is None or upper is None:
        return None
    values = np.asarray(joint_positions, dtype=np.float64)
    lower_values = np.asarray(lower, dtype=np.float64)
    upper_values = np.asarray(upper, dtype=np.float64)
    if values.shape != lower_values.shape or values.shape != upper_values.shape:
        return None
    return float(np.min(np.minimum(values - lower_values, upper_values - values)))


def _execution_payload(execution: Any) -> tuple[dict[str, Any], str | None]:
    """Verbatim ``last_execution`` payload plus its status token."""
    if isinstance(execution, Mapping):
        return dict(execution), execution.get("status")
    as_dict = getattr(execution, "as_dict", None)
    if callable(as_dict):
        payload = dict(as_dict())
    elif is_dataclass(execution) and not isinstance(execution, type):
        payload = asdict(execution)
    else:
        payload = {}
    return payload, getattr(execution, "status", None)


def build_robot_sensor_state(
    observation: Any,
    *,
    chain: Any = None,
    commanded_pose: Any = None,
    execution: Any = None,
    frame_age_steps: int | None = None,
    state_version: int = 0,
) -> RobotSensorState:
    """Build the robot & sensor layer from one observation.

    Parameters
    ----------
    observation:
        ``m2b.platform.observation.ObservationBundle`` or a duck-typed object with
        the same ``sensor`` / ``robot`` / ``camera_pose`` attributes.
    chain:
        URDF chain exposing ``fk(q)`` (\(q\) -> ``base_from_tool``) and the
        ``lower`` / ``upper`` joint-limit arrays.  ``None`` degrades honestly
        instead of inventing an end-effector pose.
    commanded_pose:
        Pose that was commanded for this frame (``Transform`` or 4x4 matrix,
        optical camera frame -> world), or ``None`` when nothing was commanded.
    execution:
        Last execution record: a mapping stored verbatim, a dataclass, or an
        object exposing ``as_dict()``; only its ``status`` is lifted out.
    frame_age_steps:
        Age of the sensor frame in decision steps, when the caller knows it.
    state_version:
        Counter for the layer snapshot; stored in ``meta.version``.
    """
    sensor = _field(observation, "sensor")
    robot = _field(observation, "robot")
    if sensor is None or robot is None:
        raise ValueError("observation must expose 'sensor' and 'robot'")

    base_pose = _field(robot, "base_pose")
    if base_pose is None:
        raise ValueError("observation.robot must expose 'base_pose'")
    reference_pose = _field(robot, "camera_pose")
    camera_pose = _field(observation, "camera_pose")
    if camera_pose is None:
        camera_pose = reference_pose
    if camera_pose is None:
        raise ValueError("observation must expose observation.camera_pose or robot.camera_pose")

    intrinsics_source = _field(sensor, "intrinsics")
    if intrinsics_source is None:
        raise ValueError("observation.sensor must expose 'intrinsics'")
    timestamp = _field(sensor, "timestamp")
    if timestamp is None:
        raise ValueError("observation.sensor must expose 'timestamp'")

    unavailable: list[str] = list(UNAVAILABLE_FROM_SIM)
    notes: list[str] = [
        "base/joint velocities and pose covariance are not measured in this repository; see unavailable"
    ]

    T_world_base = _matrix_of(base_pose, "robot.base_pose")
    camera_matrix = _matrix_of(camera_pose, "camera pose")

    q_raw = _field(robot, "joint_positions_rad")
    if q_raw is None:
        joint_positions: tuple[float, ...] = ()
        unavailable.append("joint_positions")
        notes.append("robot.joint_positions_rad is missing; joint state cannot be reported")
    else:
        joint_positions = tuple(float(v) for v in np.asarray(q_raw, dtype=np.float64).reshape(-1))

    base_from_arm = _field(robot, "base_from_arm")
    ee_pose_world: tuple[tuple[float, ...], ...] | None = None
    base_from_ee: np.ndarray | None = None
    joint_limit_margin_rad: float | None = None
    if chain is None:
        unavailable.extend(("ee_pose", "joint_limit_margin"))
        notes.append("no URDF chain supplied: end-effector pose and joint-limit margin are unavailable")
    else:
        try:
            arm_from_ee = _matrix_of(chain.fk(joint_positions), "chain.fk")
        except Exception as exc:  # honest degradation; a bad chain must not stop the episode
            unavailable.extend(("ee_pose", "joint_limit_margin"))
            notes.append(f"chain.fk failed ({type(exc).__name__}: {exc}); end-effector pose is unavailable")
        else:
            if base_from_arm is None:
                base_from_ee = arm_from_ee
                notes.append("robot.base_from_arm is missing; T_base_ee uses the arm base frame only")
            else:
                base_from_ee = _matrix_of(base_from_arm, "robot.base_from_arm") @ arm_from_ee
            ee_pose_world = _matrix_tuple(T_world_base @ base_from_ee)
            joint_limit_margin_rad = _joint_limit_margin(chain, joint_positions)
            if joint_limit_margin_rad is None:
                unavailable.append("joint_limit_margin")
                notes.append("chain does not expose matching lower/upper joint limits")

    ee_from_camera = tool_from_camera_optical(MOUNT_TRANSLATION_M).matrix()
    transforms: dict[str, tuple[tuple[float, ...], ...] | None] = {
        "world_from_base": _matrix_tuple(T_world_base),
        "base_from_ee": None if base_from_ee is None else _matrix_tuple(base_from_ee),
        "ee_from_camera": _matrix_tuple(ee_from_camera),
        "world_from_camera": None,
    }
    if base_from_ee is not None:
        transforms["world_from_camera"] = _matrix_tuple(T_world_base @ base_from_ee @ ee_from_camera)

    reference_name = "robot.camera_pose" if reference_pose is not None else None
    if reference_pose is None:
        poses = _field(sensor, "poses")
        reference_pose = _field(poses, "actual") if poses is not None else None
        reference_name = "sensor.poses.actual" if reference_pose is not None else None

    consistency: dict[str, Any] = {
        "checked": False,
        "max_abs_delta_m": None,
        "ok": None,
        "reference": reference_name,
        "tolerance_m": CONSISTENCY_TOLERANCE_M,
    }
    recomputed = transforms["world_from_camera"]
    if recomputed is None or reference_pose is None:
        notes.append("four-transform self-check skipped: recomputed or reference camera pose missing")
    else:
        reference_matrix = _matrix_of(reference_pose, "reference camera pose")
        delta = float(np.max(np.abs(np.asarray(recomputed, dtype=np.float64) - reference_matrix)))
        ok = bool(delta < CONSISTENCY_TOLERANCE_M)
        consistency.update({"checked": True, "max_abs_delta_m": delta, "ok": ok})
        if not ok:
            notes.append(
                f"four-transform self-check disagrees with {reference_name} "
                f"by {delta:.6f} matrix-element delta; recorded, not raised"
            )

    camera_intrinsics: dict[str, float] = {}
    for key in _INTRINSIC_KEYS:
        value = _field(intrinsics_source, key)
        if value is None:
            raise ValueError(f"observation.sensor.intrinsics must expose {key!r}")
        camera_intrinsics[key] = float(value)

    depth = _field(sensor, "depth")
    depth_valid_pixels = _field(sensor, "depth_valid_pixels")
    depth_valid_ratio: float | None = None
    if depth is not None and depth_valid_pixels is not None:
        depth_pixels = int(np.asarray(depth).size)
        if depth_pixels > 0:
            depth_valid_ratio = float(depth_valid_pixels) / float(depth_pixels)
    if depth_valid_ratio is None:
        unavailable.append("depth_valid_ratio")
        notes.append("depth_valid_ratio unavailable: no depth array or no valid-pixel count")

    commanded_matrix = (
        None if commanded_pose is None else _matrix_tuple(_matrix_of(commanded_pose, "commanded_pose"))
    )

    last_execution: dict[str, Any] = {}
    execution_status: str | None = None
    if execution is not None:
        last_execution, status_value = _execution_payload(execution)
        if status_value is not None:
            execution_status = str(status_value)

    unavailable_tuple = tuple(dict.fromkeys(unavailable))
    meta = LayerMeta(
        layer=LAYER_ROBOT,
        version=int(state_version),
        status=(
            STATUS_AVAILABLE
            if ee_pose_world is not None and consistency["ok"] is not False
            else STATUS_DEGRADED
        ),
        source=f"{type(observation).__module__}.{type(observation).__qualname__}",
        updated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        unavailable=unavailable_tuple,
        notes=tuple(notes),
    )

    return RobotSensorState(
        meta=meta,
        base_position_m=tuple(float(v) for v in T_world_base[:3, 3]),
        base_yaw_rad=_yaw_from_matrix(T_world_base),
        base_pose_world=_matrix_tuple(T_world_base),
        base_velocity_mps=None,
        base_angular_velocity_radps=None,
        joint_positions_rad=joint_positions,
        joint_velocities_radps=None,
        joint_limit_margin_rad=joint_limit_margin_rad,
        ee_pose_world=ee_pose_world,
        camera_pose_world_optical=_matrix_tuple(camera_matrix),
        camera_intrinsics=camera_intrinsics,
        camera_extrinsics_translation_m=tuple(float(v) for v in MOUNT_TRANSLATION_M),
        camera_timestamp_s=float(timestamp),
        observation_valid=bool(_field(sensor, "observation_valid")),
        frame_age_steps=None if frame_age_steps is None else int(frame_age_steps),
        depth_valid_ratio=depth_valid_ratio,
        transforms=transforms,
        commanded_camera_pose_world_optical=commanded_matrix,
        pose_uncertainty_m=None,
        execution_status=execution_status,
        last_execution=last_execution,
        consistency=consistency,
        unavailable=unavailable_tuple,
    )


__all__ = ["CONSISTENCY_TOLERANCE_M", "UNAVAILABLE_FROM_SIM", "build_robot_sensor_state"]
