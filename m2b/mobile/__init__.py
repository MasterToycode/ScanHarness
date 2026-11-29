"""Physical differential-drive mobile base for M2-B."""

from __future__ import annotations

from .base import (
    CARTER_CHASSIS_PATH,
    CARTER_USD,
    CARTER_WHEEL_BASE_M,
    CARTER_WHEEL_RADIUS_M,
    DifferentialDrive,
    DifferentialDriveConfig,
    spawn_carter_base,
)
from .kinematics import (
    integrate_pose,
    twist_from_wheel_speeds,
    wheel_angular_speed_from_linear,
    wheel_linear_speed_from_angular,
    wheel_speeds_from_twist,
    wrap_angle,
)

__all__ = [
    "CARTER_CHASSIS_PATH",
    "CARTER_USD",
    "CARTER_WHEEL_BASE_M",
    "CARTER_WHEEL_RADIUS_M",
    "DifferentialDrive",
    "DifferentialDriveConfig",
    "integrate_pose",
    "spawn_carter_base",
    "twist_from_wheel_speeds",
    "wheel_angular_speed_from_linear",
    "wheel_linear_speed_from_angular",
    "wheel_speeds_from_twist",
    "wrap_angle",
]
