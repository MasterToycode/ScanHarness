"""Batch 2A M2-D: canonical robot-state fingerprint and UNKNOWN semantics."""

from __future__ import annotations

import math
import unittest

import numpy as np

from agent_harness.versioning import DEFAULT_JOINT_ORDER, StateFingerprinter, quaternion_from_matrix


def _pose(xyz=(1.0, 2.0, 3.0)):
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    return matrix


def _rot_z(angle: float):
    matrix = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    matrix[:2, :2] = [[c, -s], [s, c]]
    return matrix


class TestStateFingerprint(unittest.TestCase):
    def setUp(self) -> None:
        self.fp = StateFingerprinter()
        self.joints = [0.1 * index for index in range(len(DEFAULT_JOINT_ORDER))]

    def _call(self, **overrides):
        args = dict(
            base_pose=_pose(),
            joint_positions=self.joints,
            camera_pose=_pose((0.4, 0.2, 0.9)),
            observation_valid=True,
            depth_valid_ratio=0.5,
            decision_step=3,
        )
        args.update(overrides)
        return self.fp.fingerprint(**args)

    def test_deterministic(self) -> None:
        first = self._call()
        second = self._call()
        self.assertEqual(first.status, "AVAILABLE")
        self.assertIsNotNone(first.digest)
        self.assertEqual(first.digest, second.digest)

    def test_pose_change_changes_digest(self) -> None:
        self.assertNotEqual(self._call().digest, self._call(base_pose=_pose((9, 9, 9))).digest)

    def test_joint_reorder_is_normalised(self) -> None:
        reordered = list(reversed(self.joints))
        names = list(reversed(DEFAULT_JOINT_ORDER))
        self.assertEqual(self._call().digest, self._call(joint_positions=reordered, joint_names=names).digest)

    def test_missing_camera_is_unknown(self) -> None:
        result = self._call(camera_pose=None)
        self.assertEqual(result.status, "UNKNOWN")
        self.assertIsNone(result.digest)
        self.assertIn("camera_pose", result.unavailable_fields)

    def test_non_finite_joint_is_unknown(self) -> None:
        joints = list(self.joints)
        joints[2] = float("nan")
        result = self._call(joint_positions=joints)
        self.assertEqual(result.status, "UNKNOWN")
        self.assertIn("joint_positions", result.unavailable_fields)

    def test_missing_depth_ratio_is_unknown(self) -> None:
        result = self._call(depth_valid_ratio=None)
        self.assertEqual(result.status, "UNKNOWN")
        self.assertIn("depth_valid_ratio", result.unavailable_fields)

    def test_missing_joint_name_is_unknown(self) -> None:
        result = self._call(joint_positions=self.joints, joint_names=["only_one"])
        self.assertEqual(result.status, "UNKNOWN")

    def test_observation_valid_is_part_of_fingerprint(self) -> None:
        self.assertNotEqual(self._call().digest, self._call(observation_valid=False).digest)

    def test_quaternion_sign_is_canonical(self) -> None:
        a = quaternion_from_matrix(_rot_z(0.5))
        b = quaternion_from_matrix(_rot_z(0.5 + 2.0 * math.pi))
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        assert a is not None and b is not None
        self.assertGreaterEqual(a[0], 0.0)
        for left, right in zip(a, b):
            self.assertAlmostEqual(left, right, places=9)


if __name__ == "__main__":
    unittest.main()
