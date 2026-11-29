"""Unit tests for the pure-NumPy geometry layer (no Isaac Sim)."""

from __future__ import annotations

import unittest

import numpy as np

from rgbd_recon.geometry import (
    DEFAULT_MAX_DEPTH_M,
    DEFAULT_MIN_DEPTH_M,
    colors_from_rgb,
    depth_to_camera_points,
    depth_validity_mask,
    project_camera_points,
    reconstruct_frame,
)
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
from rgbd_recon.types import (
    DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE,
    CameraIntrinsics,
    RGBDFrame,
)


def make_intrinsics(width: int = 8, height: int = 6) -> CameraIntrinsics:
    return CameraIntrinsics(width=width, height=height, fx=10.0, fy=12.0, cx=3.5, cy=2.5)


def make_frame(depth: np.ndarray, rgb: np.ndarray, pose: Transform | None = None) -> RGBDFrame:
    height, width = depth.shape
    intrinsics = CameraIntrinsics(
        width=width,
        height=height,
        fx=10.0,
        fy=12.0,
        cx=(width - 1) / 2.0,
        cy=(height - 1) / 2.0,
    )
    if pose is None:
        pose = Transform(np.eye(3), np.zeros(3), CAMERA_OPTICAL_FRAME, WORLD_FRAME)
    return RGBDFrame(
        rgb=rgb,
        depth=depth,
        intrinsics=intrinsics,
        camera_pose=pose,
        timestamp=1_700_000_000.0,
        frame_id="unit_test",
        depth_type=DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE,
    )


class ConstantDepthTests(unittest.TestCase):
    def test_center_and_corners_match_theory(self) -> None:
        intrinsics = make_intrinsics()
        depth = np.full((6, 8), 2.0, dtype=np.float32)
        points, uv, stats = depth_to_camera_points(depth, intrinsics)
        self.assertEqual(stats.valid_pixels, 48)
        self.assertEqual(points.shape, (48, 3))
        self.assertEqual(uv.shape, (48, 2))

        by_pixel = {(int(u), int(v)): points[index] for index, (u, v) in enumerate(uv)}

        expected = {
            (0, 0): (-0.7, -0.4166666666666667, 2.0),
            (7, 5): (0.7, 0.4166666666666667, 2.0),
            (3, 2): (-0.1, -0.08333333333333333, 2.0),
            (4, 3): (0.1, 0.08333333333333333, 2.0),
            (3, 3): (-0.1, 0.08333333333333333, 2.0),
        }
        for pixel, values in expected.items():
            np.testing.assert_allclose(by_pixel[pixel], np.array(values), atol=1e-6)

    def test_all_points_share_plane_z(self) -> None:
        intrinsics = make_intrinsics()
        depth = np.full((6, 8), 3.25, dtype=np.float32)
        points, _, _ = depth_to_camera_points(depth, intrinsics)
        np.testing.assert_allclose(points[:, 2], np.full(points.shape[0], 3.25, dtype=np.float32))


class ProjectionTests(unittest.TestCase):
    def test_project_then_unproject_integer_pixels(self) -> None:
        intrinsics = make_intrinsics()
        depth = np.full((6, 8), 1.7, dtype=np.float32)
        points, uv, _ = depth_to_camera_points(depth, intrinsics)
        projected = project_camera_points(points, intrinsics)
        np.testing.assert_allclose(projected, uv.astype(np.float64), atol=1e-6)

    def test_project_then_round_trip_fractional_pixels(self) -> None:
        intrinsics = CameraIntrinsics(width=640, height=480, fx=600.0, fy=610.0, cx=319.5, cy=239.5)
        rng = np.random.default_rng(7)
        points = np.column_stack(
            (
                rng.uniform(-1.0, 1.0, size=200),
                rng.uniform(-0.7, 0.7, size=200),
                rng.uniform(0.5, 5.0, size=200),
            )
        )
        projected = project_camera_points(points, intrinsics)
        in_bounds = (
            (projected[:, 0] >= 0.0)
            & (projected[:, 0] <= intrinsics.width - 1)
            & (projected[:, 1] >= 0.0)
            & (projected[:, 1] <= intrinsics.height - 1)
        )
        points = points[in_bounds]
        pixel_uv = np.rint(projected[in_bounds]).astype(np.int32)
        # Keep one point per pixel so the depth image has an unambiguous
        # value at every sampled pixel, then order them row-major (the order
        # in which depth_to_camera_points returns pixels).
        _, keep = np.unique(pixel_uv, axis=0, return_index=True)
        points = points[keep]
        pixel_uv = pixel_uv[keep]
        order = np.lexsort((pixel_uv[:, 0], pixel_uv[:, 1]))
        points = points[order]
        pixel_uv = pixel_uv[order]
        self.assertGreater(points.shape[0], 100)

        depth = np.zeros((480, 640), dtype=np.float32)
        depth[pixel_uv[:, 1], pixel_uv[:, 0]] = points[:, 2].astype(np.float32)
        recovered, recovered_uv, _ = depth_to_camera_points(depth, intrinsics)
        self.assertEqual(recovered.shape[0], points.shape[0])
        np.testing.assert_array_equal(recovered_uv, pixel_uv)
        # Rounding to the nearest pixel shifts a ray by at most half a pixel.
        max_error_x = 0.51 * float(np.max(points[:, 2])) / intrinsics.fx
        max_error_y = 0.51 * float(np.max(points[:, 2])) / intrinsics.fy
        np.testing.assert_allclose(recovered[:, 2], points[:, 2], atol=1e-6)
        self.assertLessEqual(float(np.max(np.abs(recovered[:, 0] - points[:, 0]))), max_error_x)
        self.assertLessEqual(float(np.max(np.abs(recovered[:, 1] - points[:, 1]))), max_error_y)

    def test_project_rejects_points_behind_camera(self) -> None:
        intrinsics = make_intrinsics()
        with self.assertRaises(ValueError):
            project_camera_points(np.array([[0.0, 0.0, -1.0]]), intrinsics)


class TransformPipelineTests(unittest.TestCase):
    def test_identity_camera_pose_keeps_camera_coordinates(self) -> None:
        depth = np.full((6, 8), 2.0, dtype=np.float32)
        rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        frame = make_frame(depth, rgb)
        result = reconstruct_frame(frame)
        np.testing.assert_allclose(result.pointcloud_world.points, result.pointcloud_camera.points)
        self.assertEqual(result.pointcloud_world.coordinate_frame, WORLD_FRAME)

    def test_translation_moves_cloud(self) -> None:
        depth = np.full((6, 8), 2.0, dtype=np.float32)
        rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        pose = Transform.from_translation([1.0, -2.0, 0.5], CAMERA_OPTICAL_FRAME, WORLD_FRAME)
        result = reconstruct_frame(make_frame(depth, rgb, pose))
        np.testing.assert_allclose(
            result.pointcloud_world.points,
            result.pointcloud_camera.points + np.array([1.0, -2.0, 0.5], dtype=np.float32),
            atol=1e-6,
        )

    def test_rotation_about_z_flips_x_and_y(self) -> None:
        depth = np.full((6, 8), 2.0, dtype=np.float32)
        rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        rotation = np.diag([-1.0, -1.0, 1.0])
        pose = Transform.from_rotation(rotation, CAMERA_OPTICAL_FRAME, WORLD_FRAME)
        result = reconstruct_frame(make_frame(depth, rgb, pose))
        expected = result.pointcloud_camera.points @ rotation.T
        np.testing.assert_allclose(result.pointcloud_world.points, expected, atol=1e-6)


class InvalidDepthTests(unittest.TestCase):
    def test_rejection_counts(self) -> None:
        depth = np.array(
            [[np.nan, np.inf, -np.inf, 0.0, -1.0, 0.01, 0.05, 2.0, 20.0, 20.1]],
            dtype=np.float32,
        )
        intrinsics = CameraIntrinsics(width=10, height=1, fx=10.0, fy=10.0, cx=4.5, cy=0.5)
        mask, stats = depth_validity_mask(depth, DEFAULT_MIN_DEPTH_M, DEFAULT_MAX_DEPTH_M)
        self.assertEqual(int(np.count_nonzero(mask)), 3)
        self.assertEqual(stats.valid_pixels, 3)
        self.assertEqual(stats.rejected_nonfinite, 3)
        self.assertEqual(stats.rejected_nonpositive, 2)
        self.assertEqual(stats.rejected_out_of_range, 2)
        self.assertEqual(stats.total_pixels, 10)
        self.assertAlmostEqual(stats.min_depth_m, 0.05, places=6)
        self.assertAlmostEqual(stats.max_depth_m, 20.0, places=6)

        points, uv, _ = depth_to_camera_points(depth, intrinsics)
        self.assertEqual(points.shape, (3, 3))
        self.assertEqual(uv.tolist(), [[6, 0], [7, 0], [8, 0]])

    def test_all_invalid_depth_returns_empty(self) -> None:
        depth = np.full((2, 3), np.nan, dtype=np.float32)
        intrinsics = CameraIntrinsics(width=3, height=2, fx=10.0, fy=10.0, cx=1.0, cy=1.0)
        points, uv, stats = depth_to_camera_points(depth, intrinsics)
        self.assertEqual(points.shape, (0, 3))
        self.assertEqual(uv.shape, (0, 2))
        self.assertEqual(stats.valid_pixels, 0)

    def test_reconstruct_all_invalid_raises(self) -> None:
        depth = np.zeros((6, 8), dtype=np.float32)
        rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        frame = make_frame(depth, rgb)
        with self.assertRaises(ValueError):
            reconstruct_frame(frame)

    def test_threshold_validation(self) -> None:
        depth = np.full((2, 2), 1.0, dtype=np.float32)
        with self.assertRaises(ValueError):
            depth_validity_mask(depth, min_depth_m=0.0)
        with self.assertRaises(ValueError):
            depth_validity_mask(depth, min_depth_m=1.0, max_depth_m=1.0)

    def test_wrong_depth_dtype_rejected(self) -> None:
        depth = np.ones((2, 2), dtype=np.float64)
        intrinsics = CameraIntrinsics(width=2, height=2, fx=1.0, fy=1.0, cx=0.5, cy=0.5)
        with self.assertRaises(TypeError):
            depth_to_camera_points(depth, intrinsics)


class ColourTests(unittest.TestCase):
    def test_colour_sampling_and_count_alignment(self) -> None:
        rng = np.random.default_rng(3)
        rgb = rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
        depth = np.full((6, 8), 2.0, dtype=np.float32)
        intrinsics = make_intrinsics()
        points, uv, _ = depth_to_camera_points(depth, intrinsics)
        colors = colors_from_rgb(rgb, uv)
        self.assertEqual(colors.shape[0], points.shape[0])
        for index, (u, v) in enumerate(uv):
            np.testing.assert_array_equal(colors[index], rgb[v, u])

    def test_reconstructed_cloud_colours_match_source(self) -> None:
        rng = np.random.default_rng(4)
        rgb = rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
        depth = np.full((6, 8), 2.0, dtype=np.float32)
        result = reconstruct_frame(make_frame(depth, rgb))
        self.assertEqual(result.pointcloud_camera.size, result.pointcloud_camera.colors.shape[0])
        self.assertEqual(result.pointcloud_world.size, result.pointcloud_world.colors.shape[0])
        # Row-major valid-pixel order: every source pixel is valid.
        expected = rgb.reshape(-1, 3)
        np.testing.assert_array_equal(result.pointcloud_camera.colors, expected)

    def test_colour_uv_out_of_bounds_rejected(self) -> None:
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            colors_from_rgb(rgb, np.array([[4, 0]], dtype=np.int32))


if __name__ == "__main__":
    unittest.main()
