"""Pure-Python tests for the M2-B differential base (no Isaac Sim imports)."""

from __future__ import annotations

import math
import unittest

from m2b.mobile import (
    CARTER_WHEEL_BASE_M,
    CARTER_WHEEL_RADIUS_M,
    DifferentialDriveConfig,
    integrate_pose,
    twist_from_wheel_speeds,
    wheel_angular_speed_from_linear,
    wheel_linear_speed_from_angular,
    wheel_speeds_from_twist,
    wrap_angle,
)

RADIUS = 0.24
BASE = 0.62841034


class WheelSpeedTests(unittest.TestCase):
    def test_linear_to_angular_and_back(self) -> None:
        omega = wheel_angular_speed_from_linear(0.48, wheel_radius_m=RADIUS)
        self.assertAlmostEqual(omega, 2.0)
        self.assertAlmostEqual(wheel_linear_speed_from_angular(omega, wheel_radius_m=RADIUS), 0.48)

    def test_angular_rejects_bad_radius(self) -> None:
        with self.assertRaises(ValueError):
            wheel_angular_speed_from_linear(1.0, wheel_radius_m=0.0)
        with self.assertRaises(ValueError):
            wheel_linear_speed_from_angular(1.0, wheel_radius_m=-0.1)


class DifferentialKinematicsTests(unittest.TestCase):
    def test_equal_wheel_speeds_go_straight(self) -> None:
        linear, angular = twist_from_wheel_speeds(
            2.0, 2.0, wheel_radius_m=RADIUS, wheel_base_m=BASE
        )
        self.assertAlmostEqual(linear, 0.48)
        self.assertAlmostEqual(angular, 0.0)

    def test_right_faster_turns_left(self) -> None:
        linear, angular = twist_from_wheel_speeds(
            1.0, 2.0, wheel_radius_m=RADIUS, wheel_base_m=BASE
        )
        self.assertAlmostEqual(linear, 0.5 * RADIUS * 3.0)
        self.assertAlmostEqual(angular, RADIUS / BASE)

    def test_twist_to_wheels_inverts_wheel_to_twist(self) -> None:
        left, right = wheel_speeds_from_twist(
            0.31, -0.42, wheel_radius_m=RADIUS, wheel_base_m=BASE
        )
        linear, angular = twist_from_wheel_speeds(
            left, right, wheel_radius_m=RADIUS, wheel_base_m=BASE
        )
        self.assertAlmostEqual(linear, 0.31)
        self.assertAlmostEqual(angular, -0.42)

    def test_twist_clamps_wheel_speeds(self) -> None:
        left, right = wheel_speeds_from_twist(
            5.0, 0.0, wheel_radius_m=RADIUS, wheel_base_m=BASE, max_wheel_speed_rad_s=10.0
        )
        self.assertAlmostEqual(left, 10.0)
        self.assertAlmostEqual(right, 10.0)

    def test_kinematics_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            twist_from_wheel_speeds(1.0, 1.0, wheel_radius_m=RADIUS, wheel_base_m=0.0)
        with self.assertRaises(ValueError):
            twist_from_wheel_speeds(float("nan"), 1.0, wheel_radius_m=RADIUS, wheel_base_m=BASE)
        with self.assertRaises(ValueError):
            wheel_speeds_from_twist(1.0, 0.0, wheel_radius_m=-1.0, wheel_base_m=BASE)


class OdometryTests(unittest.TestCase):
    def test_straight_line(self) -> None:
        pose = integrate_pose(
            (0.0, 0.0, 0.0),
            2.0,
            2.0,
            2.0,
            wheel_radius_m=RADIUS,
            wheel_base_m=BASE,
        )
        self.assertAlmostEqual(pose[0], 0.96)
        self.assertAlmostEqual(pose[1], 0.0)
        self.assertAlmostEqual(pose[2], 0.0)

    def test_in_place_turn(self) -> None:
        pose = integrate_pose(
            (1.0, 2.0, 0.0),
            -1.0,
            1.0,
            1.0,
            wheel_radius_m=RADIUS,
            wheel_base_m=BASE,
        )
        expected_yaw = RADIUS * 2.0 / BASE
        self.assertAlmostEqual(pose[0], 1.0)
        self.assertAlmostEqual(pose[1], 2.0)
        self.assertAlmostEqual(pose[2], expected_yaw)

    def test_quarter_circle_arc(self) -> None:
        # v = 0.5 m/s, omega = 1 rad/s, dt = pi/2 -> 90 deg arc of radius 0.5 m.
        linear, angular = 0.5, 1.0
        left, right = wheel_speeds_from_twist(
            linear, angular, wheel_radius_m=RADIUS, wheel_base_m=BASE
        )
        pose = integrate_pose(
            (0.0, 0.0, 0.0),
            left,
            right,
            math.pi / 2.0,
            wheel_radius_m=RADIUS,
            wheel_base_m=BASE,
        )
        self.assertAlmostEqual(pose[0], 0.5, places=9)
        self.assertAlmostEqual(pose[1], 0.5, places=9)
        self.assertAlmostEqual(pose[2], math.pi / 2.0, places=9)

    def test_yaw_wraps_across_pi(self) -> None:
        pose = integrate_pose(
            (0.0, 0.0, math.pi - 0.1),
            0.0,
            5.0,
            0.1,
            wheel_radius_m=RADIUS,
            wheel_base_m=BASE,
        )
        self.assertGreaterEqual(pose[2], -math.pi)
        self.assertLess(pose[2], math.pi)
        self.assertAlmostEqual(pose[2], wrap_angle(math.pi - 0.1 + RADIUS * 5.0 / BASE * 0.1))

    def test_zero_dt_keeps_pose(self) -> None:
        pose = integrate_pose(
            (0.1, -0.2, 0.3), 3.0, 4.0, 0.0, wheel_radius_m=RADIUS, wheel_base_m=BASE
        )
        self.assertEqual(pose, (0.1, -0.2, 0.3))

    def test_integration_rejects_negative_dt(self) -> None:
        with self.assertRaises(ValueError):
            integrate_pose(
                (0.0, 0.0, 0.0), 1.0, 1.0, -1.0, wheel_radius_m=RADIUS, wheel_base_m=BASE
            )


class ConfigTests(unittest.TestCase):
    def test_carter_defaults(self) -> None:
        config = DifferentialDriveConfig()
        self.assertAlmostEqual(config.wheel_radius_m, CARTER_WHEEL_RADIUS_M)
        self.assertAlmostEqual(config.wheel_base_m, CARTER_WHEEL_BASE_M)
        self.assertAlmostEqual(config.wheel_base_m, 2.0 * 0.31420517)


if __name__ == "__main__":
    unittest.main()
