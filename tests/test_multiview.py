"""Tests for multi-view viewpoints, fusion and visibility evaluation."""

from __future__ import annotations

import unittest

import numpy as np

from rgbd_recon.multiview.evaluation import evaluate_multiview
from rgbd_recon.multiview.fusion import FusionConfig, fuse_arrays
from rgbd_recon.multiview.viewpoints import ViewpointConfig, generate_viewpoints
from rgbd_recon.types import CameraIntrinsics
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform


BOUNDS_MIN = np.array([-0.286384, -0.044988, 0.255771])
BOUNDS_MAX = np.array([0.286384, 0.044988, 0.344229])


class ViewpointTests(unittest.TestCase):
    def test_default_layout_has_14_views_and_long_axis_x(self):
        layout = generate_viewpoints(BOUNDS_MIN, BOUNDS_MAX)
        self.assertEqual(layout.long_axis_name, "x")
        self.assertEqual(len(layout.views), 14)
        self.assertEqual(layout.views[0].view_id, "front_az045")
        self.assertEqual(layout.views[-2].view_id, "nose_end")
        self.assertEqual(layout.views[-1].view_id, "tail_end")
        self.assertTrue(np.allclose(layout.long_axis_world, [1.0, 0.0, 0.0]))
        for view in layout.views:
            self.assertGreaterEqual(view.eye_world_m[2], 0.12)

    def test_explicit_long_axis_and_endpoints(self):
        layout = generate_viewpoints(BOUNDS_MIN, BOUNDS_MAX, ViewpointConfig(long_axis="y"))
        self.assertEqual(layout.long_axis_name, "y")
        self.assertTrue(np.allclose(layout.long_axis_world, [0.0, 1.0, 0.0]))
        nose = layout.views[-2]
        tail = layout.views[-1]
        self.assertAlmostEqual(nose.target_world_m[1], BOUNDS_MAX[1], places=6)
        self.assertAlmostEqual(tail.target_world_m[1], BOUNDS_MIN[1], places=6)

    def test_ground_clearance_is_enforced(self):
        with self.assertRaises(ValueError):
            generate_viewpoints(
                BOUNDS_MIN,
                BOUNDS_MAX,
                ViewpointConfig(distance_m=0.2, elevation_deg=-30.0, ground_clearance_m=0.5),
            )


class FusionTests(unittest.TestCase):
    def test_voxel_fusion_merges_and_downsamples(self):
        rng = np.random.default_rng(0)
        points_a = rng.normal(size=(500, 3)).astype(np.float32) * 0.01
        points_b = rng.normal(size=(500, 3)).astype(np.float32) * 0.01
        colors_a = np.tile(np.array([255, 0, 0], dtype=np.uint8), (500, 1))
        colors_b = np.tile(np.array([0, 255, 0], dtype=np.uint8), (500, 1))
        fused = fuse_arrays(
            [points_a, points_b],
            [colors_a, colors_b],
            FusionConfig(voxel_size_m=0.01),
            source_views=("a", "b"),
        )
        self.assertEqual(fused.coordinate_frame, "world")
        self.assertGreater(fused.points.shape[0], 0)
        self.assertLess(fused.points.shape[0], 1000)
        self.assertEqual(fused.colors.shape, fused.points.shape)
        self.assertEqual(fused.source_views, ("a", "b"))
        self.assertEqual(fused.stats["raw_points"], 1000)

    def test_color_shape_mismatch_is_rejected(self):
        points = np.zeros((2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            fuse_arrays([points], [np.zeros((3, 3), dtype=np.uint8)])


class VisibilityTests(unittest.TestCase):
    def _plane_mesh(self):
        import trimesh

        mesh = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
        mesh.apply_translation((0.0, 0.0, 0.3))
        return mesh

    def _view(self, eye, target, depth_value=0.4, size=(64, 64), up=(0.0, 1.0, 0.0)):
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        from rgbd_recon.transforms import look_at_rotation, usd_from_optical

        rotation_world_usd = look_at_rotation(eye, target, up=up)
        rotation_world_optical = rotation_world_usd @ usd_from_optical().rotation
        pose = Transform(rotation_world_optical, eye, CAMERA_OPTICAL_FRAME, WORLD_FRAME)
        h, w = size
        intrinsics = CameraIntrinsics(width=w, height=h, fx=60.0, fy=60.0, cx=(w - 1) / 2, cy=(h - 1) / 2)
        depth = np.full((h, w), float(depth_value), dtype=np.float64)
        return {"view_id": "test", "depth": depth, "camera_pose": pose, "intrinsics": intrinsics}

    def test_evaluate_multiview_reports_occluded_surface(self):
        mesh = self._plane_mesh()
        view = self._view((0.0, 0.0, 0.8), (0.0, 0.0, 0.3), depth_value=0.4)
        cloud = np.asarray(mesh.vertices, dtype=np.float64)
        evaluation = evaluate_multiview(cloud, mesh, [view], config=None)
        self.assertEqual(evaluation["view_count"], 1)
        self.assertGreater(evaluation["occluded_samples"], 0)
        self.assertGreater(evaluation["union_visible_samples"], 0)
        self.assertIn("5mm", evaluation["fscore"])
        self.assertGreaterEqual(evaluation["chamfer_m"], 0.0)

    def test_empty_cloud_is_rejected(self):
        mesh = self._plane_mesh()
        view = self._view((0.0, 0.0, 0.8), (0.0, 0.0, 0.3), depth_value=0.4)
        with self.assertRaises(ValueError):
            evaluate_multiview(np.empty((0, 3)), mesh, [view])


if __name__ == "__main__":
    unittest.main()
