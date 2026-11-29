"""Pure tests for the Isaac adapter helpers (no SimulationApp boot).

``m2b.platform.isaac_sim`` keeps every Isaac import inside methods, so the
motion/labelling helpers can be checked here without a simulator.
"""

import math
import sys
import unittest

import numpy as np

from m2b.platform.isaac_sim import (
    base_pose,
    base_pose_from_camera_pose,
    class_image_from_semantics,
    wheel_velocities_for_twist,
    wrap_angle,
    yaw_from_pose,
)
from rgbd_recon.robot.camera_mount import camera_optical_from_look_at
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform


class PureHelpersTest(unittest.TestCase):
    def test_import_does_not_pull_in_isaac(self):
        self.assertNotIn("isaacsim", sys.modules)
        self.assertNotIn("omni", sys.modules)

    def test_wrap_angle_range(self):
        for angle in (-3 * math.pi, -math.pi, 0.0, math.pi, 5.0, 10.0):
            wrapped = wrap_angle(angle)
            self.assertGreater(wrapped, -math.pi - 1e-12)
            self.assertLessEqual(wrapped, math.pi + 1e-12)

    def test_base_pose_roundtrip_yaw(self):
        pose = base_pose(1.3, -0.6, math.pi)
        self.assertEqual(pose.from_frame, "mobile_base")
        self.assertEqual(pose.to_frame, WORLD_FRAME)
        self.assertAlmostEqual(yaw_from_pose(pose), math.pi, places=12)
        np.testing.assert_allclose(pose.translation, [1.3, -0.6, 0.30])

    def test_base_pose_from_camera_pose_is_behind_the_view(self):
        camera_pose = camera_optical_from_look_at((1.155, 0.0, 0.55), (0.0, 0.0, 0.55))
        derived = base_pose_from_camera_pose(camera_pose, standoff_m=0.60, base_z_m=0.30)
        self.assertEqual(derived.from_frame, "mobile_base")
        # look direction is -X, so the chassis sits 0.6 m further out along +X
        np.testing.assert_allclose(derived.translation, [1.755, 0.0, 0.30], atol=1e-9)
        self.assertAlmostEqual(abs(yaw_from_pose(derived)), math.pi, places=9)
        # the chassis forward axis points at the target: +X axis == -look_xy
        forward = np.asarray(derived.rotation)[:, 0]
        self.assertAlmostEqual(float(forward[0]), -1.0, places=9)

    def test_base_pose_from_camera_pose_respects_standoff(self):
        camera_pose = camera_optical_from_look_at((0.8, 0.0, 0.6), (0.0, 0.0, 0.13))
        near = base_pose_from_camera_pose(camera_pose, standoff_m=0.45)
        far = base_pose_from_camera_pose(camera_pose, standoff_m=0.85)
        near_distance = float(np.linalg.norm(near.translation[:2]))
        far_distance = float(np.linalg.norm(far.translation[:2]))
        self.assertGreater(far_distance, near_distance)
        self.assertAlmostEqual(far_distance - near_distance, 0.40, places=6)

    def test_base_pose_from_camera_pose_rejects_degenerate_look(self):
        # optical +Z points straight down, so the look vector has no xy part
        straight_down = Transform(
            np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
            np.array([0.0, 0.0, 1.0]),
            CAMERA_OPTICAL_FRAME,
            WORLD_FRAME,
        )
        with self.assertRaises(ValueError):
            base_pose_from_camera_pose(straight_down)

    def test_base_pose_from_camera_pose_rejects_wrong_frames(self):
        wrong = Transform.from_translation((0.0, 0.0, 0.0), CAMERA_OPTICAL_FRAME, "mobile_base")
        with self.assertRaises(ValueError):
            base_pose_from_camera_pose(wrong)

    def test_wheel_velocities_forward_and_turn(self):
        radius, wheel_base = 0.24, 2 * 0.31420517
        left, right = wheel_velocities_for_twist(0.24, 0.0, wheel_radius_m=radius, wheel_base_m=wheel_base)
        self.assertAlmostEqual(left, 1.0, places=12)
        self.assertAlmostEqual(right, 1.0, places=12)
        left, right = wheel_velocities_for_twist(0.0, 1.0, wheel_radius_m=radius, wheel_base_m=wheel_base)
        self.assertLess(left, 0.0)
        self.assertGreater(right, 0.0)
        self.assertAlmostEqual(left, -right, places=12)
        # inverse check: the same pair must reproduce the commanded twist
        linear = radius * (left + right) * 0.5
        angular = radius * (right - left) / wheel_base
        self.assertAlmostEqual(linear, 0.0, places=12)
        self.assertAlmostEqual(angular, 1.0, places=9)

    def test_wheel_velocities_validate_radius(self):
        with self.assertRaises(ValueError):
            wheel_velocities_for_twist(0.1, 0.1, wheel_radius_m=0.0, wheel_base_m=0.6)

    def test_class_image_from_semantics_contract(self):
        ids = np.array([[3, 3, 5], [7, 9, 0]], dtype=np.int32)
        info = {
            "idToLabels": {
                "3": {"class": "Aircraft"},
                "5": {"class": "Support"},
                "7": {"class": "Ground"},
                "9": {"class": "Environment"},
            }
        }
        classes = class_image_from_semantics(ids, info)
        self.assertEqual(classes.dtype, np.uint8)
        np.testing.assert_array_equal(
            classes,
            np.array([[1, 1, 2], [2, 2, 0]], dtype=np.uint8),
        )

    def test_class_image_from_semantics_squeezes_single_channel(self):
        ids = np.array([[[3], [5]]], dtype=np.int32)
        info = {"idToLabels": {"3": {"class": "Aircraft"}, "5": {"class": "Support"}}}
        classes = class_image_from_semantics(ids, info)
        np.testing.assert_array_equal(classes, np.array([[1, 2]], dtype=np.uint8))

    def test_class_image_from_semantics_without_target_is_all_ignore(self):
        ids = np.zeros((2, 2), dtype=np.int32)
        classes = class_image_from_semantics(ids, {"idToLabels": {"7": "Ground"}})
        np.testing.assert_array_equal(classes, np.zeros((2, 2), dtype=np.uint8))

    def test_class_image_from_semantics_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            class_image_from_semantics(np.zeros((4,), dtype=np.int32), None)


if __name__ == "__main__":
    unittest.main()
