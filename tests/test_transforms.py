"""Tests for rigid transforms and quaternion conventions (no Isaac Sim)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from rgbd_recon.transforms import (
    CAMERA_OPTICAL_FRAME,
    CAMERA_USD_FRAME,
    WORLD_FRAME,
    Transform,
    look_at_rotation,
    matrix_from_quaternion_wxyz,
    quaternion_wxyz_from_matrix,
    usd_from_optical,
)


class TransformTests(unittest.TestCase):
    def test_identity_apply(self) -> None:
        transform = Transform.identity(WORLD_FRAME)
        points = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]])
        np.testing.assert_allclose(transform.apply(points), points)

    def test_translation(self) -> None:
        transform = Transform.from_translation([1.0, -2.0, 0.5], "a", "b")
        points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        np.testing.assert_allclose(
            transform.apply(points),
            np.array([[1.0, -2.0, 0.5], [2.0, -1.0, 1.5]]),
        )

    def test_rotation_about_z_90_degrees(self) -> None:
        quat = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)])
        rotation = matrix_from_quaternion_wxyz(quat)
        transform = Transform.from_rotation(rotation, "a", "b")
        result = transform.apply(np.array([[1.0, 0.0, 0.0]]))
        np.testing.assert_allclose(result, np.array([[0.0, 1.0, 0.0]]), atol=1e-12)

    def test_look_at_points_forward(self) -> None:
        eye = np.array([1.0, -2.0, 3.0])
        target = np.array([0.0, 0.0, 0.0])
        rotation = look_at_rotation(eye, target, up=(0.0, 0.0, 1.0))
        forward = rotation @ np.array([0.0, 0.0, -1.0])
        expected = (target - eye) / np.linalg.norm(target - eye)
        np.testing.assert_allclose(forward, expected, atol=1e-12)
        # Columns are right, up, backward and form a proper rotation.
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=12)

    def test_look_at_up_parallel_rejected(self) -> None:
        with self.assertRaises(ValueError):
            look_at_rotation([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], up=(0.0, 0.0, 1.0))

    def test_compose_and_inverse_roundtrip(self) -> None:
        rotation = matrix_from_quaternion_wxyz([0.5, 0.5, 0.5, 0.5])
        transform = Transform(rotation, np.array([0.3, -0.2, 1.5]), "b", "a")
        points = np.array([[0.1, 0.2, 0.3], [-1.0, 2.0, 0.5]])
        roundtrip = transform.inverse().apply(transform.apply(points))
        np.testing.assert_allclose(roundtrip, points, atol=1e-12)
        identity = transform.compose(transform.inverse())
        np.testing.assert_allclose(identity.rotation, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(identity.translation, np.zeros(3), atol=1e-12)
        self.assertEqual(identity.from_frame, "a")
        self.assertEqual(identity.to_frame, "a")

    def test_compose_frame_mismatch_rejected(self) -> None:
        first = Transform.identity("a")
        second = Transform.from_translation([1.0, 0.0, 0.0], "c", "d")
        with self.assertRaises(ValueError):
            first.compose(second)

    def test_non_orthonormal_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Transform(np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), np.zeros(3), "a", "b")

    def test_reflection_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Transform(np.diag([1.0, 1.0, -1.0]), np.zeros(3), "a", "b")

    def test_same_frame_non_identity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Transform.from_translation([1.0, 0.0, 0.0], WORLD_FRAME, WORLD_FRAME)

    def test_quaternion_matrix_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            quat = rng.normal(size=4)
            matrix = matrix_from_quaternion_wxyz(quat)
            recovered = quaternion_wxyz_from_matrix(matrix)
            np.testing.assert_allclose(
                matrix_from_quaternion_wxyz(recovered), matrix, atol=1e-12
            )
            self.assertAlmostEqual(float(np.linalg.norm(recovered)), 1.0, places=12)
            self.assertGreaterEqual(recovered[0], 0.0)

    def test_matrix_from_quaternion_matches_scipy_convention(self) -> None:
        try:
            from scipy.spatial.transform import Rotation
        except ImportError:  # pragma: no cover
            self.skipTest("scipy not installed")
        quat = np.array([0.2, -0.3, 0.4, 0.5])
        quat /= np.linalg.norm(quat)
        expected = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        np.testing.assert_allclose(matrix_from_quaternion_wxyz(quat), expected, atol=1e-12)

    def test_usd_from_optical_flip(self) -> None:
        transform = usd_from_optical()
        self.assertEqual(transform.from_frame, CAMERA_OPTICAL_FRAME)
        self.assertEqual(transform.to_frame, CAMERA_USD_FRAME)
        np.testing.assert_allclose(
            transform.apply(np.array([[1.0, 2.0, 3.0]])),
            np.array([[1.0, -2.0, -3.0]]),
        )

    def test_matrix_roundtrip(self) -> None:
        transform = Transform(
            matrix_from_quaternion_wxyz([0.9, 0.1, -0.2, 0.3]),
            np.array([1.0, 2.0, 3.0]),
            "from",
            "to",
        )
        restored = Transform.from_matrix(transform.matrix(), "from", "to")
        np.testing.assert_allclose(restored.rotation, transform.rotation)
        np.testing.assert_allclose(restored.translation, transform.translation)


if __name__ == "__main__":
    unittest.main()
