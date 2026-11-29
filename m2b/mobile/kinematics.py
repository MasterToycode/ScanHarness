"""Pure differential-drive kinematics and odometry (no Isaac Sim imports).

Sign conventions used by the whole mobile-base module:

* Base frame: +X forward, +Y left, +Z up (Isaac/ROS REP-103 style).
* Wheel joints rotate about +Y; a positive joint velocity drives the base
  forward (rolling without slipping, right-hand rule).
* Yaw is the rotation of the base frame about world +Z, measured from +X.

All lengths are metres, angles radians, time seconds.
"""

from __future__ import annotations

import math


def _require_positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive value, got {value}")
    return value


def wrap_angle(angle_rad: float) -> float:
    """Wrap ``angle_rad`` to ``[-pi, pi)``."""
    angle = float(angle_rad)
    if not math.isfinite(angle):
        raise ValueError(f"angle must be finite, got {angle}")
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def wheel_angular_speed_from_linear(linear_m_s: float, *, wheel_radius_m: float) -> float:
    """Wheel joint angular speed (rad/s) for a wheel surface speed (m/s)."""
    radius = _require_positive("wheel_radius_m", wheel_radius_m)
    return float(linear_m_s) / radius


def wheel_linear_speed_from_angular(angular_rad_s: float, *, wheel_radius_m: float) -> float:
    """Wheel surface speed (m/s) for a wheel joint angular speed (rad/s)."""
    radius = _require_positive("wheel_radius_m", wheel_radius_m)
    return float(angular_rad_s) * radius


def twist_from_wheel_speeds(
    left_rad_s: float,
    right_rad_s: float,
    *,
    wheel_radius_m: float,
    wheel_base_m: float,
) -> tuple[float, float]:
    """Body twist ``(v, omega)`` from measured left/right wheel speeds."""
    radius = _require_positive("wheel_radius_m", wheel_radius_m)
    base = _require_positive("wheel_base_m", wheel_base_m)
    left = float(left_rad_s)
    right = float(right_rad_s)
    if not (math.isfinite(left) and math.isfinite(right)):
        raise ValueError(f"wheel speeds must be finite, got {left_rad_s}, {right_rad_s}")
    linear = 0.5 * radius * (left + right)
    angular = radius * (right - left) / base
    return float(linear), float(angular)


def wheel_speeds_from_twist(
    linear_m_s: float,
    angular_rad_s: float,
    *,
    wheel_radius_m: float,
    wheel_base_m: float,
    max_wheel_speed_rad_s: float | None = None,
) -> tuple[float, float]:
    """Inverse differential-drive mapping ``(v, omega) -> (left, right)``.

    If ``max_wheel_speed_rad_s`` is given, both wheel speeds are clamped
    symmetrically.  Clamping each wheel independently can change the commanded
    turn radius at saturation; the caller should keep commands inside the
    envelope when the path matters.
    """
    radius = _require_positive("wheel_radius_m", wheel_radius_m)
    base = _require_positive("wheel_base_m", wheel_base_m)
    linear = float(linear_m_s)
    angular = float(angular_rad_s)
    if not (math.isfinite(linear) and math.isfinite(angular)):
        raise ValueError(f"twist must be finite, got {linear_m_s}, {angular_rad_s}")
    left = (2.0 * linear - angular * base) / (2.0 * radius)
    right = (2.0 * linear + angular * base) / (2.0 * radius)
    if max_wheel_speed_rad_s is not None:
        limit = _require_positive("max_wheel_speed_rad_s", max_wheel_speed_rad_s)
        left = max(-limit, min(limit, left))
        right = max(-limit, min(limit, right))
    return float(left), float(right)


def integrate_pose(
    pose_xyyaw: tuple[float, float, float],
    left_rad_s: float,
    right_rad_s: float,
    dt_s: float,
    *,
    wheel_radius_m: float,
    wheel_base_m: float,
) -> tuple[float, float, float]:
    """Integrate one exact (constant-twist) differential-drive arc step.

    ``pose_xyyaw`` is ``(x, y, yaw)`` in the world frame.  The exact arc
    solution is used instead of the small-angle Euler step so that long
    in-place turns do not drift.
    """
    x, y, yaw = (float(component) for component in pose_xyyaw)
    dt = float(dt_s)
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt_s must be a finite non-negative value, got {dt_s}")
    radius = _require_positive("wheel_radius_m", wheel_radius_m)
    base = _require_positive("wheel_base_m", wheel_base_m)
    left = float(left_rad_s)
    right = float(right_rad_s)
    if not (math.isfinite(left) and math.isfinite(right)):
        raise ValueError(f"wheel speeds must be finite, got {left_rad_s}, {right_rad_s}")
    if dt == 0.0:
        return x, y, yaw

    distance = 0.5 * radius * (left + right) * dt
    delta_yaw = radius * (right - left) / base * dt
    new_yaw = wrap_angle(yaw + delta_yaw)

    if abs(delta_yaw) < 1.0e-12:
        return x + distance * math.cos(yaw), y + distance * math.sin(yaw), new_yaw

    arc_radius = distance / delta_yaw
    new_x = x + arc_radius * (math.sin(yaw + delta_yaw) - math.sin(yaw))
    new_y = y - arc_radius * (math.cos(yaw + delta_yaw) - math.cos(yaw))
    return float(new_x), float(new_y), new_yaw
