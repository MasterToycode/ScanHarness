"""Tests for the offline ground-truth evaluation helpers."""

from __future__ import annotations

import unittest

import numpy as np

from rgbd_recon.evaluation import (
    box_surface_distance,
    compare_pointclouds,
    evaluate_against_mesh,
    evaluate_against_box,
    mesh_surface_distances,
    visible_reference_samples,
)
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
from rgbd_recon.types import CameraIntrinsics


class BoxDistanceTests(unittest.TestCase):
    def test_known_distances(self) -> None:
        points = np.array(
            [
                [0.0, 0.0, 0.0],  # centre: nearest face is 1 m away
                [1.0, 0.0, 0.0],  # face
                [1.1, 0.0, 0.0],  # 0.1 m outside
                [2.0, 2.0, 2.0],  # corner outside
                [1.0, 1.0, 1.0],  # corner on the surface
            ]
        )
        distances = box_surface_distance(points, center=(0.0, 0.0, 0.0), extents=(2.0, 2.0, 2.0))
        np.testing.assert_allclose(distances, [1.0, 0.0, 0.1, np.sqrt(3.0), 0.0], atol=1e-12)

    def test_invalid_extents_rejected(self) -> None:
        with self.assertRaises(ValueError):
            box_surface_distance(np.zeros((1, 3)), extents=(1.0, 0.0, 1.0))


class EvaluateAgainstBoxTests(unittest.TestCase):
    def test_three_visible_faces(self) -> None:
        center = np.array([0.0, 0.0, 0.3])
        size = 0.6
        half = size / 2.0
        # Dense samples on the +X, -Y and +Z faces of the cube.  Local
        # coordinates stay 2 cm inside each edge so every sample lies on
        # exactly one face (edge samples are within 5 mm of two faces).
        coords = np.linspace(-half + 0.02, half - 0.02, 40)
        ys, zs = np.meshgrid(coords, coords)
        face_x = np.column_stack(
            (np.full(ys.size, half), ys.ravel(), zs.ravel())
        ) + center
        xs, zs2 = np.meshgrid(coords, coords)
        face_ymin = np.column_stack(
            (xs.ravel(), np.full(xs.size, -half), zs2.ravel())
        ) + center
        xs2, ys2 = np.meshgrid(coords, coords)
        face_zmax = np.column_stack(
            (xs2.ravel(), ys2.ravel(), np.full(xs2.size, half))
        ) + center
        points = np.vstack((face_x, face_ymin, face_zmax)).astype(np.float32)

        report = evaluate_against_box(points, center=center, extents=(size, size, size))
        self.assertEqual(report["n_points"], points.shape[0])
        self.assertAlmostEqual(report["distance_to_box_m"]["median_m"], 0.0, places=6)
        self.assertEqual(report["within_distance"]["1mm"]["count"], points.shape[0])
        self.assertGreater(report["faces_near_5mm"]["+X"]["count"], 0)
        self.assertGreater(report["faces_near_5mm"]["-Y"]["count"], 0)
        self.assertGreater(report["faces_near_5mm"]["+Z"]["count"], 0)
        self.assertEqual(report["faces_near_5mm"]["-X"]["count"], 0)
        self.assertEqual(report["faces_near_5mm"]["+Y"]["count"], 0)
        self.assertEqual(report["faces_near_5mm"]["-Z"]["count"], 0)
        np.testing.assert_allclose(
            report["bbox_world_m"]["min"], [-0.28, -0.3, 0.02], atol=1e-5
        )
        np.testing.assert_allclose(
            report["bbox_world_m"]["max"], [0.3, 0.28, 0.6], atol=1e-5
        )

    def test_empty_cloud(self) -> None:
        report = evaluate_against_box(np.empty((0, 3)), center=(0, 0, 0), extents=(1, 1, 1))
        self.assertEqual(report["n_points"], 0)


class MeshEvaluationTests(unittest.TestCase):
    @staticmethod
    def _box():
        try:
            import trimesh
        except ImportError:  # pragma: no cover - optional evaluator dependency
            raise unittest.SkipTest("trimesh is not installed")
        return trimesh.creation.box(extents=(1.0, 1.0, 1.0))

    def test_mesh_surface_distances_known_values(self) -> None:
        box = self._box()
        points = np.array(
            [
                [0.6, 0.0, 0.0],  # 0.1 m outside the +X face
                [0.0, 0.0, 0.0],  # centre, 0.5 m from the nearest face
                [0.0, 0.0, 0.5],  # on the +Z face
                [2.0, 0.0, 0.0],  # 1.5 m outside
            ],
            dtype=np.float64,
        )
        distances = mesh_surface_distances(points, box)
        np.testing.assert_allclose(distances, [0.1, 0.5, 0.0, 1.5], atol=1e-9)

    def test_visible_reference_samples_rejects_occluded_plane(self) -> None:
        try:
            import trimesh
        except ImportError:  # pragma: no cover
            self.skipTest("trimesh is not installed")
        vertices = np.array(
            [[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [1.0, 1.0, 2.0], [-1.0, 1.0, 2.0]],
            dtype=np.float64,
        )
        faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
        plane = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        intrinsics = CameraIntrinsics(100, 100, 100.0, 100.0, 50.0, 50.0)
        pose = Transform(np.eye(3), np.zeros(3), CAMERA_OPTICAL_FRAME, WORLD_FRAME)

        visible, info = visible_reference_samples(
            plane,
            pose,
            intrinsics,
            np.full((100, 100), 2.0, dtype=np.float32),
            sample_count=2000,
            seed=0,
        )
        self.assertGreater(info["visible_count"], 0)
        np.testing.assert_allclose(visible[:, 2], 2.0)

        _, occluded_info = visible_reference_samples(
            plane,
            pose,
            intrinsics,
            np.full((100, 100), 1.0, dtype=np.float32),
            sample_count=2000,
            seed=0,
        )
        self.assertEqual(occluded_info["visible_count"], 0)

    def test_evaluate_against_mesh_region_and_accuracy(self) -> None:
        box = self._box()
        points = np.array(
            [
                [0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [2.0, 0.0, 0.0],  # outside the 2 cm region margin
            ],
            dtype=np.float64,
        )
        report = evaluate_against_mesh(points, box, region_margin_m=0.02)
        self.assertEqual(report["points_in_region"], 3)
        self.assertAlmostEqual(report["distance_to_mesh_m"]["median_m"], 0.0, places=12)
        self.assertEqual(report["within_distance"]["1mm"]["count"], 3)


class CloudComparisonTests(unittest.TestCase):
    def test_identical_and_shifted_clouds(self) -> None:
        rng = np.random.default_rng(11)
        reference = rng.uniform(-0.5, 0.5, size=(50, 3))
        identical = compare_pointclouds(reference, reference)
        self.assertAlmostEqual(identical["median_m"], 0.0, places=12)

        shifted = reference + np.array([0.01, 0.0, 0.0])
        comparison = compare_pointclouds(shifted, reference)
        self.assertAlmostEqual(comparison["median_m"], 0.01, delta=0.002)

    def test_empty_reference_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_pointclouds(np.zeros((1, 3)), np.empty((0, 3)))


if __name__ == "__main__":
    unittest.main()
