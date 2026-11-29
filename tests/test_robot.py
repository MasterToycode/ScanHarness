"""Pure-Python tests for the UR10e FK/IK and wrist camera mount."""

from __future__ import annotations

import unittest

import numpy as np

from rgbd_recon.robot.camera_mount import (
    camera_optical_from_look_at,
    tool_from_camera_optical,
    tool_target_from_camera_target,
)
from rgbd_recon.robot.ik import solve_ik
from rgbd_recon.robot.scan_plan import plan_three_views
from rgbd_recon.robot.urdf_chain import load_ur10e_chain
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform


class RobotChainTests(unittest.TestCase):
    def setUp(self):
        self.chain = load_ur10e_chain()

    def test_joint_names_and_count(self):
        self.assertEqual(len(self.chain.revolute), 6)
        self.assertEqual(
            self.chain.joint_names,
            [
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
        )

    def test_fk_zero_matches_known_wrist_pose(self):
        tool = self.chain.fk(np.zeros(6))
        np.testing.assert_allclose(tool.translation, [1.18425, 0.2907, 0.06085], atol=2e-5)

    def test_fk_rejects_out_of_limits(self):
        with self.assertRaises(ValueError):
            self.chain.fk(np.full(6, 100.0))

    def test_fk_changes_with_joint(self):
        a = self.chain.fk(np.zeros(6)).translation
        q = np.zeros(6)
        q[0] = 0.4
        b = self.chain.fk(q).translation
        self.assertGreater(np.linalg.norm(b - a), 0.02)


class RobotIkTests(unittest.TestCase):
    def setUp(self):
        self.chain = load_ur10e_chain()

    def test_ik_solves_reachable_fk_target(self):
        q_target = np.array([0.3, -1.0, 1.2, -0.2, 1.5, 0.1])
        target = self.chain.fk(q_target)
        result = solve_ik(self.chain, target, initial_q=np.zeros(6), seed=0)
        self.assertTrue(result.ok, result)
        self.assertLess(result.position_error_m, 1e-4)
        self.assertLess(result.rotation_error_deg, 0.05)


class CameraMountTests(unittest.TestCase):
    def test_optical_mount_translation(self):
        transform = tool_from_camera_optical((0.0, 0.0, 0.08))
        self.assertEqual(transform.from_frame, CAMERA_OPTICAL_FRAME)
        np.testing.assert_allclose(transform.translation, [0.0, 0.0, 0.08])

    def test_look_at_optical_forward(self):
        pose = camera_optical_from_look_at((1.0, 0.0, 1.0), (0.0, 0.0, 0.5))
        optical_forward = pose.rotation @ np.array([0.0, 0.0, 1.0])
        expected = np.array([-1.0, 0.0, -0.5])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(optical_forward, expected, atol=1e-9)

    def test_camera_target_round_trip(self):
        camera = camera_optical_from_look_at((1.0, -1.0, 1.0), (0.0, 0.0, 0.5))
        base = Transform(np.eye(3), np.zeros(3), "base_link", WORLD_FRAME)
        tool_target = tool_target_from_camera_target(camera, world_from_base=base)
        rebuilt = base.compose(tool_target).compose(tool_from_camera_optical())
        np.testing.assert_allclose(rebuilt.translation, camera.translation, atol=1e-9)
        np.testing.assert_allclose(rebuilt.rotation, camera.rotation, atol=1e-9)


class ScanPlanTests(unittest.TestCase):
    def test_three_views_are_outside_target(self):
        views = plan_three_views((-0.286, -0.045, 0.308), (0.286, 0.045, 0.394))
        self.assertEqual([v.view_id for v in views], ["left", "top", "right"])
        center = np.array([0.0, 0.0, 0.351])
        for view in views:
            eye = np.asarray(view.eye_world_m)
            self.assertGreater(np.linalg.norm(eye - center), 0.3)
            self.assertLess(eye[2], 1.2)
        self.assertLess(views[0].eye_world_m[1], 0.0)
        self.assertGreater(views[2].eye_world_m[1], 0.0)
        self.assertGreater(views[1].eye_world_m[2], views[0].eye_world_m[2])

    def test_degenerate_bounds_rejected(self):
        with self.assertRaises(ValueError):
            plan_three_views((0.0, 0.0, 0.0), (0.0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
