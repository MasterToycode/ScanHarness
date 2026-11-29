"""Typed observation contract for the modular scanning platform."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics


@dataclass(frozen=True)
class CameraPoseTriplet:
    """Four poses kept separate on purpose.

    ``planned`` is what the policy asked for; ``actual`` is the FK pose after
    execution; ``mapping`` is the pose used to put this frame in the map;
    ``ground_truth`` is simulator oracle data for diagnostics only.
    """

    planned: Transform | None
    actual: Transform
    mapping: Transform
    ground_truth: Transform | None = None

    def errors(self) -> dict[str, float | None]:
        def _translation(a: Transform, b: Transform) -> float:
            return float(np.linalg.norm(a.translation - b.translation))

        def _rotation_deg(a: Transform, b: Transform) -> float:
            rel = a.rotation.T @ b.rotation
            cos = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
            return float(np.degrees(np.arccos(cos)))

        out: dict[str, float | None] = {
            "planned_to_actual_translation_m": None,
            "planned_to_actual_rotation_deg": None,
            "actual_to_gt_translation_m": None,
            "actual_to_gt_rotation_deg": None,
        }
        if self.planned is not None:
            out["planned_to_actual_translation_m"] = _translation(self.planned, self.actual)
            out["planned_to_actual_rotation_deg"] = _rotation_deg(self.planned, self.actual)
        if self.ground_truth is not None:
            out["actual_to_gt_translation_m"] = _translation(self.actual, self.ground_truth)
            out["actual_to_gt_rotation_deg"] = _rotation_deg(self.actual, self.ground_truth)
        return out


@dataclass(frozen=True)
class SensorFrame:
    """RGB-D plus the exact poses/intrinsics of one simulation sample."""

    simulation_frame_id: int
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics
    poses: CameraPoseTriplet
    target_mask: np.ndarray | None = None
    target_mask_source: str = "none"
    depth_valid_pixels: int = 0
    target_valid_pixels: int = 0
    observation_valid: bool = False
    invalid_reason: str | None = None
    quality: Any = None

    def __post_init__(self) -> None:
        if self.depth.ndim != 2:
            raise ValueError("depth must be (H, W)")
        if self.rgb.shape[:2] != self.depth.shape:
            raise ValueError("RGB and depth resolution mismatch")
        if not np.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")


@dataclass(frozen=True)
class RobotState:
    base_pose: Transform
    camera_pose: Transform
    joint_positions_rad: np.ndarray
    base_from_arm: Transform | None = None

    def __post_init__(self) -> None:
        q = np.asarray(self.joint_positions_rad, dtype=np.float64)
        if q.ndim != 1 or not np.all(np.isfinite(q)):
            raise ValueError("joint_positions_rad must be a finite 1-D array")
        object.__setattr__(self, "joint_positions_rad", q)


@dataclass(frozen=True)
class ObservationBundle:
    """Everything a policy may read.  No oracle mesh/GT coverage here."""

    episode_id: str
    sensor: SensorFrame
    robot: RobotState
    camera_pose: Transform
    accumulated_target_cloud: np.ndarray | None = None
    environment_summary: dict[str, Any] = field(default_factory=dict)
    coverage_state: dict[str, Any] = field(default_factory=dict)
    scan_history: tuple[dict[str, Any], ...] = ()
    previous_action: dict[str, Any] | None = None
    previous_action_result: dict[str, Any] | None = None
    task_description: str = "scan the target object"

    def __post_init__(self) -> None:
        if not self.episode_id:
            raise ValueError("episode_id is required")
        if self.camera_pose.from_frame != "camera_optical" or self.camera_pose.to_frame != "world":
            raise ValueError("camera_pose must be camera_optical -> world")
        if self.accumulated_target_cloud is not None:
            arr = np.asarray(self.accumulated_target_cloud)
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError("accumulated_target_cloud must be (N, 3)")
