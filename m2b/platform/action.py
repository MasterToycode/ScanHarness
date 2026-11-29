"""Robot action contract between a policy and the motion controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from rgbd_recon.transforms import Transform


class ActionType(str, Enum):
    MOVE_TO_VIEW = "MOVE_TO_VIEW"
    MOVE_BASE = "MOVE_BASE"
    MOVE_ARM = "MOVE_ARM"
    CAPTURE_RGBD = "CAPTURE_RGBD"
    STOP = "STOP"
    WAIT = "WAIT"


@dataclass(frozen=True)
class RobotAction:
    action_id: str
    action_type: ActionType
    target_camera_pose_world: Transform | None = None
    look_at_world: tuple[float, float, float] | None = None
    preferred_base_pose_world: Transform | None = None
    standoff_m: float | None = None
    timeout_s: float | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.action_id:
            raise ValueError("action_id is required")
        if not isinstance(self.action_type, ActionType):
            raise TypeError("action_type must be ActionType")
        if self.action_type in (ActionType.MOVE_BASE,) and self.preferred_base_pose_world is None:
            raise ValueError("MOVE_BASE requires preferred_base_pose_world")
        if self.action_type in (ActionType.MOVE_TO_VIEW,) and self.target_camera_pose_world is None:
            raise ValueError("MOVE_TO_VIEW requires target_camera_pose_world")
        if self.standoff_m is not None and self.standoff_m <= 0.0:
            raise ValueError("standoff_m must be positive")
        if self.timeout_s is not None and self.timeout_s <= 0.0:
            raise ValueError("timeout_s must be positive")

    def as_dict(self) -> dict[str, Any]:
        def _tf(t: Transform | None):
            return None if t is None else t.as_dict()

        return {
            "action_id": self.action_id,
            "action_type": self.action_type.value,
            "target_camera_pose_world": _tf(self.target_camera_pose_world),
            "look_at_world": self.look_at_world,
            "preferred_base_pose_world": _tf(self.preferred_base_pose_world),
            "standoff_m": self.standoff_m,
            "timeout_s": self.timeout_s,
            "parameters": dict(self.parameters),
        }


@dataclass(frozen=True)
class ActionResult:
    action_id: str
    execution_status: str  # "OK" | "FAILED" | "INVALID_OBSERVATION" | "TIMEOUT"
    actual_camera_pose: Transform | None = None
    actual_base_pose: Transform | None = None
    actual_arm_state_rad: tuple[float, ...] | None = None
    observation_valid: bool = False
    valid_target_pixels: int = 0
    valid_depth_pixels: int = 0
    failure_reason: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.execution_status not in {
            "OK",
            "FAILED",
            "INVALID_OBSERVATION",
            "TIMEOUT",
        }:
            raise ValueError("unknown execution_status")
        if self.valid_target_pixels < 0 or self.valid_depth_pixels < 0:
            raise ValueError("pixel counts must be non-negative")
        if self.execution_status == "FAILED" and not self.failure_reason:
            raise ValueError("FAILED requires failure_reason")

    def as_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "execution_status": self.execution_status,
            "actual_camera_pose": None if self.actual_camera_pose is None else self.actual_camera_pose.as_dict(),
            "actual_base_pose": None if self.actual_base_pose is None else self.actual_base_pose.as_dict(),
            "actual_arm_state_rad": None if self.actual_arm_state_rad is None else list(self.actual_arm_state_rad),
            "observation_valid": self.observation_valid,
            "valid_target_pixels": self.valid_target_pixels,
            "valid_depth_pixels": self.valid_depth_pixels,
            "failure_reason": self.failure_reason,
            "detail": dict(self.detail),
        }
