"""Unit tests for ``agent_harness.quality.crossview`` (M4-2.2B).

Synthetic only: no Isaac, no real sensor frames, no ground truth.  The map is
either a minimal duck-typed fake (``state`` + ``_centres``) or a real
``m2b.mapping.voxel_map.VoxelMap`` fed one synthetic depth frame.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace

import numpy as np

from agent_harness.quality.contracts import (
    AVAILABLE,
    DEGRADED,
    UNAVAILABLE,
    CrossViewReport,
    QualityConfig,
)
from agent_harness.quality.crossview import (
    INDEPENDENT_VIEW_MIN_ROTATION_DEG,
    INDEPENDENT_VIEW_MIN_TRANSLATION_M,
    PLANE_NEIGHBOURS,
    _independent_views,
    _plane_fit_offsets,
    _subsample_indices,
    assess_cross_view,
)
from m2b.mapping.voxel_map import SURFACE
from scipy.spatial import cKDTree


# --------------------------------------------------------------------- helpers
class FakeMap:
    """Minimal voxel-map duck type: flat ``state`` + ``_centres(flat)``."""

    def __init__(self, centres, state_value: int = SURFACE):
        self._xyz = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
        self.state = np.full(self._xyz.shape[0], int(state_value), dtype=np.uint8)
        self.centre_calls: list[np.ndarray] = []

    def _centres(self, flat):
        flat = np.asarray(flat, dtype=np.int64)
        self.centre_calls.append(flat.copy())
        return self._xyz[flat]


def plane_grid(spacing: float = 0.04, half: float = 0.40, z: float = 0.0) -> np.ndarray:
    axis = np.arange(-half, half + spacing * 0.5, spacing)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack(
        [xx.ravel(), yy.ravel(), np.full(xx.size, float(z), dtype=np.float64)]
    )


def up_normals(count: int) -> np.ndarray:
    return np.tile(np.array([0.0, 0.0, 1.0]), (count, 1))


def pose(translation=(0.0, 0.0, 0.0), rotation_deg: float = 0.0) -> np.ndarray:
    angle = np.radians(rotation_deg)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


class CrossViewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = plane_grid()
        self.normals = up_normals(self.grid.shape[0])
        self.map = FakeMap(self.grid)
        self.past = [pose(), pose(translation=(0.3, 0.0, 0.0))]
        self.current = pose(translation=(0.0, 0.0, 0.0))

    # 1 -----------------------------------------------------------------
    def test_perfect_overlap_reports_zero_residuals(self) -> None:
        report = assess_cross_view(
            self.grid,
            self.normals,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertIsInstance(report, CrossViewReport)
        self.assertEqual(report.correspondence_count, self.grid.shape[0])
        self.assertEqual(report.p2p_median_m, 0.0)
        self.assertEqual(report.p2p_p90_m, 0.0)
        self.assertEqual(report.p2p_max_m, 0.0)
        self.assertAlmostEqual(report.plane_median_m, 0.0, places=9)
        self.assertAlmostEqual(report.plane_p90_m, 0.0, places=9)
        self.assertAlmostEqual(report.normal_angle_median_deg, 0.0, places=6)
        self.assertEqual(report.independent_views, 1)
        self.assertEqual(report.status, AVAILABLE)
        self.assertEqual(report.unavailable, ())

    # 2 -----------------------------------------------------------------
    def test_normal_translation_matches_displacement(self) -> None:
        shifted = self.grid + np.array([0.0, 0.0, 0.02])
        report = assess_cross_view(
            shifted,
            self.normals,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
            config=QualityConfig(
                inconsistent_residual_p90_m=0.03, inconsistent_normal_deg=35.0
            ),
        )
        self.assertAlmostEqual(report.p2p_median_m, 0.02, places=12)
        self.assertAlmostEqual(report.p2p_p90_m, 0.02, places=12)
        self.assertAlmostEqual(report.p2p_max_m, 0.02, places=12)
        self.assertAlmostEqual(report.plane_median_m, 0.02, places=9)
        # 2 cm is below the 3 cm p90 inconsistency threshold.
        self.assertEqual(report.status, AVAILABLE)

    def test_normal_translation_beyond_threshold_degrades(self) -> None:
        shifted = self.grid + np.array([0.0, 0.0, 0.05])
        report = assess_cross_view(
            shifted,
            self.normals,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
            config=QualityConfig(
                inconsistent_residual_p90_m=0.03, inconsistent_normal_deg=35.0
            ),
        )
        self.assertAlmostEqual(report.p2p_median_m, 0.05, places=12)
        self.assertEqual(report.status, DEGRADED)

    # 3 -----------------------------------------------------------------
    def test_in_plane_shift_is_flagged_while_plane_stays_flat(self) -> None:
        sparse_map = FakeMap(plane_grid(spacing=0.08))
        shifted = plane_grid(spacing=0.08) + np.array([0.04, 0.0, 0.0])
        report = assess_cross_view(
            shifted,
            up_normals(shifted.shape[0]),
            sparse_map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
            # Pin the pre-calibration thresholds: this test is about plane vs
            # point-to-point sensitivity, not about the default cut-off.
            config=QualityConfig(
                inconsistent_residual_p90_m=0.03, inconsistent_normal_deg=35.0
            ),
        )
        self.assertAlmostEqual(report.p2p_median_m, 0.04, places=9)
        # Every shifted point still lies in the history plane.
        self.assertAlmostEqual(report.plane_median_m, 0.0, places=9)
        self.assertLess(report.plane_median_m, report.p2p_median_m)
        self.assertEqual(report.status, DEGRADED)

    # 4 -----------------------------------------------------------------
    def test_flipped_normals_are_not_an_inconsistency(self) -> None:
        flipped = -self.normals
        report = assess_cross_view(
            self.grid,
            flipped,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertAlmostEqual(report.normal_angle_median_deg, 0.0, places=6)
        self.assertAlmostEqual(report.normal_angle_p90_deg, 0.0, places=6)
        self.assertEqual(report.status, AVAILABLE)

    # 5 -----------------------------------------------------------------
    def test_rotated_normals_degrade_status(self) -> None:
        angle = np.radians(60.0)
        rotated = np.tile(
            np.array([0.0, -np.sin(angle), np.cos(angle)]), (self.grid.shape[0], 1)
        )
        report = assess_cross_view(
            self.grid,
            rotated,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertAlmostEqual(report.normal_angle_median_deg, 60.0, places=4)
        # Positions still agree, so the p2p evidence stays clean.
        self.assertEqual(report.p2p_median_m, 0.0)
        self.assertEqual(report.status, DEGRADED)

    # 6 -----------------------------------------------------------------
    def test_correspondence_count_is_capped(self) -> None:
        rng = np.random.default_rng(7)
        many = np.column_stack(
            [
                rng.uniform(-0.4, 0.4, size=5000),
                rng.uniform(-0.4, 0.4, size=5000),
                np.zeros(5000),
            ]
        )
        config = replace(QualityConfig(), cross_view_max_points=300)
        report = assess_cross_view(
            many,
            up_normals(many.shape[0]),
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
            config=config,
        )
        self.assertEqual(report.correspondence_count, 300)
        self.assertEqual(report.status, AVAILABLE)

    def test_subsample_is_deterministic(self) -> None:
        first = _subsample_indices(10_000, 120)
        second = _subsample_indices(10_000, 120)
        self.assertEqual(first.shape[0], 120)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(np.diff(first) > 0))

    # 7 -----------------------------------------------------------------
    def test_no_history_surface_is_unavailable(self) -> None:
        empty = FakeMap(np.zeros((0, 3)), state_value=1)  # FREE everywhere
        report = assess_cross_view(
            self.grid,
            self.normals,
            empty,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertEqual(report.status, UNAVAILABLE)
        self.assertEqual(report.correspondence_count, 0)
        self.assertIn("history_surface", report.unavailable)
        for field in (
            "p2p_median_m",
            "p2p_p90_m",
            "p2p_max_m",
            "plane_median_m",
            "plane_p90_m",
            "normal_angle_median_deg",
            "normal_angle_p90_deg",
        ):
            self.assertIsNone(getattr(report, field))

    # 8 -----------------------------------------------------------------
    def test_no_current_points_is_unavailable(self) -> None:
        report = assess_cross_view(
            np.zeros((0, 3)),
            None,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertEqual(report.status, UNAVAILABLE)
        self.assertIn("current_points", report.unavailable)
        self.assertIsNone(report.p2p_median_m)

    # 9 -----------------------------------------------------------------
    def test_camera_history_missing_is_reported(self) -> None:
        report = assess_cross_view(self.grid, self.normals, self.map)
        self.assertEqual(report.independent_views, 0)
        self.assertIn("camera_history", report.unavailable)
        # Geometry is independent of the pose history and stays valid.
        self.assertEqual(report.status, AVAILABLE)
        self.assertEqual(report.p2p_median_m, 0.0)

    # 10 ----------------------------------------------------------------
    def test_independent_views_counts_translation_or_rotation(self) -> None:
        past = [
            pose(),                                             # identical
            pose(translation=(0.0, 0.0, 0.2)),                  # 0.2 m
            pose(rotation_deg=INDEPENDENT_VIEW_MIN_ROTATION_DEG + 15.0),
            pose(translation=(0.01, 0.0, 0.0), rotation_deg=5.0),   # too close
        ]
        count, ok = _independent_views(past, pose())
        self.assertTrue(ok)
        self.assertEqual(count, 2)

    # 11 ----------------------------------------------------------------
    def test_independent_view_thresholds_are_configurable(self) -> None:
        near = [pose(translation=(0.02, 0.0, 0.0))]
        default_count, ok = _independent_views(near, pose())
        tight_count, ok_tight = _independent_views(
            near, pose(), min_translation_m=0.01
        )
        rotated = [pose(rotation_deg=3.0)]
        default_rot, _ = _independent_views(rotated, pose())
        tight_rot, _ = _independent_views(rotated, pose(), min_rotation_deg=1.0)
        self.assertTrue(ok and ok_tight)
        self.assertEqual(default_count, 0)
        self.assertEqual(tight_count, 1)
        self.assertEqual(default_rot, 0)
        self.assertEqual(tight_rot, 1)
        self.assertAlmostEqual(INDEPENDENT_VIEW_MIN_TRANSLATION_M, 0.10)
        self.assertAlmostEqual(INDEPENDENT_VIEW_MIN_ROTATION_DEG, 15.0)

    # 12 ----------------------------------------------------------------
    def test_p90_survives_a_few_outliers(self) -> None:
        outliers = np.array(
            [
                [0.0, 0.0, 0.09],
                [0.2, -0.2, 0.09],
            ]
        )
        cloud = np.vstack([self.grid, outliers])
        report = assess_cross_view(
            cloud,
            up_normals(cloud.shape[0]),
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertEqual(report.correspondence_count, cloud.shape[0])
        self.assertEqual(report.p2p_median_m, 0.0)
        self.assertEqual(report.p2p_p90_m, 0.0)
        self.assertAlmostEqual(report.p2p_max_m, 0.09, places=9)
        self.assertEqual(report.status, AVAILABLE)

    # 13 ----------------------------------------------------------------
    def test_collinear_history_skips_plane_fit(self) -> None:
        line = np.column_stack(
            [
                np.arange(-0.5, 0.5001, 0.01),
                np.zeros(101),
                np.zeros(101),
            ]
        )
        line_map = FakeMap(line)
        report = assess_cross_view(
            line,
            None,
            line_map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertEqual(report.correspondence_count, 101)
        self.assertIsNone(report.plane_median_m)
        self.assertIsNone(report.plane_p90_m)
        self.assertIn("plane_fit", report.unavailable)
        self.assertIn("current_normals", report.unavailable)
        self.assertEqual(report.p2p_median_m, 0.0)
        # The frozen status rule only looks at p2p_p90 and the normal angle.
        self.assertEqual(report.status, AVAILABLE)

    # 14 ----------------------------------------------------------------
    def test_plane_fit_counts_usable_neighbourhoods(self) -> None:
        tree = cKDTree(self.grid)
        residual, normal, usable = _plane_fit_offsets(
            self.grid, tree, self.grid, PLANE_NEIGHBOURS
        )
        self.assertEqual(usable.shape[0], self.grid.shape[0])
        self.assertTrue(bool(usable.all()))
        self.assertAlmostEqual(float(np.max(np.abs(residual))), 0.0, places=9)
        self.assertAlmostEqual(float(np.max(np.abs(normal[:, 2]))), 1.0, places=6)

        line = np.column_stack(
            [np.arange(-0.5, 0.5001, 0.01), np.zeros(101), np.zeros(101)]
        )
        line_tree = cKDTree(line)
        _, _, line_usable = _plane_fit_offsets(line, line_tree, line, PLANE_NEIGHBOURS)
        self.assertEqual(int(np.count_nonzero(line_usable)), 0)

    def test_coincident_history_is_degenerate(self) -> None:
        same = np.zeros((30, 3))
        tree = cKDTree(same)
        _, _, usable = _plane_fit_offsets(same, tree, same[:5], PLANE_NEIGHBOURS)
        self.assertEqual(int(np.count_nonzero(usable)), 0)

    def test_plane_fit_accepts_small_history(self) -> None:
        # Fewer points than PLANE_NEIGHBOURS but enough for a plane.
        small = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.1, 0.0],
                [0.1, 0.1, 0.0],
                [0.05, 0.05, 0.0],
            ]
        )
        tree = cKDTree(small)
        _, _, usable = _plane_fit_offsets(small, tree, small, PLANE_NEIGHBOURS)
        self.assertTrue(bool(usable.any()))

    # 15 ----------------------------------------------------------------
    def test_too_few_correspondences_is_unavailable(self) -> None:
        subset = self.grid[:50]
        report = assess_cross_view(
            subset,
            up_normals(subset.shape[0]),
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertEqual(report.correspondence_count, 50)
        self.assertEqual(report.status, UNAVAILABLE)
        self.assertIn("min_points_cross_view", report.unavailable)
        # Diagnostics are still reported, they are just not trusted.
        self.assertEqual(report.p2p_median_m, 0.0)

    def test_zero_correspondences_is_unavailable(self) -> None:
        far = self.grid + np.array([0.0, 0.0, 5.0])
        report = assess_cross_view(
            far,
            self.normals,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertEqual(report.correspondence_count, 0)
        self.assertEqual(report.status, UNAVAILABLE)
        self.assertIn("cross_view_correspondence", report.unavailable)
        self.assertIsNone(report.p2p_median_m)
        self.assertIsNone(report.plane_median_m)

    # 16 ----------------------------------------------------------------
    def test_missing_normals_only_removes_the_angle(self) -> None:
        report = assess_cross_view(
            self.grid,
            None,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertIn("current_normals", report.unavailable)
        self.assertIsNone(report.normal_angle_median_deg)
        self.assertIsNone(report.normal_angle_p90_deg)
        self.assertAlmostEqual(report.plane_median_m, 0.0, places=9)
        self.assertEqual(report.status, AVAILABLE)

    # 17 ----------------------------------------------------------------
    def test_invalid_normal_rows_are_skipped(self) -> None:
        normals = self.normals.copy()
        normals[0:2] = np.nan
        normals[2:4] = 0.0
        report = assess_cross_view(
            self.grid,
            normals,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertAlmostEqual(report.normal_angle_median_deg, 0.0, places=6)
        self.assertNotIn("current_normals", report.unavailable)
        self.assertEqual(report.correspondence_count, self.grid.shape[0])

    def test_normal_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            assess_cross_view(
                self.grid,
                up_normals(self.grid.shape[0] - 1),
                self.map,
            )

    # 18 ----------------------------------------------------------------
    def test_non_finite_points_are_dropped(self) -> None:
        dirty = np.vstack(
            [
                self.grid,
                np.array([[np.nan, 0.0, 0.0], [0.0, np.inf, 0.0]]),
            ]
        )
        report = assess_cross_view(
            dirty,
            None,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        self.assertEqual(report.correspondence_count, self.grid.shape[0])

    # 19 ----------------------------------------------------------------
    def test_map_is_read_only(self) -> None:
        before = self.map.state.copy()
        self.map.state.setflags(write=False)   # any write would raise
        assess_cross_view(
            self.grid,
            self.normals,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        np.testing.assert_array_equal(self.map.state, before)
        self.assertEqual(len(self.map.centre_calls), 1)
        self.assertEqual(self.map.centre_calls[0].dtype, np.int64)

    # 20 ----------------------------------------------------------------
    def test_report_dict_is_json_serialisable(self) -> None:
        report = assess_cross_view(
            self.grid,
            self.normals,
            self.map,
            past_camera_poses=self.past,
            current_camera_pose=self.current,
        )
        payload = report.as_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(decoded["correspondence_count"], self.grid.shape[0])
        self.assertEqual(decoded["status"], AVAILABLE)
        self.assertEqual(decoded["unavailable"], [])
        self.assertEqual(
            set(decoded),
            {
                "correspondence_count",
                "p2p_median_m",
                "p2p_p90_m",
                "p2p_max_m",
                "plane_median_m",
                "plane_p90_m",
                "normal_angle_median_deg",
                "normal_angle_p90_deg",
                "independent_views",
                "status",
                "unavailable",
            },
        )

    # 21 ----------------------------------------------------------------
    def test_map_contract_errors_are_explicit(self) -> None:
        with self.assertRaises(ValueError):
            assess_cross_view(self.grid, None, None)
        with self.assertRaises(ValueError):
            assess_cross_view(self.grid, None, object())

        class BadMap:
            state = np.array([SURFACE], dtype=np.uint8)

            def _centres(self, flat):
                return np.zeros((1, 2))

        with self.assertRaises(ValueError):
            assess_cross_view(self.grid, None, BadMap())

    # 22 ----------------------------------------------------------------
    def test_transform_like_pose_is_accepted(self) -> None:
        from rgbd_recon.transforms import Transform

        current = Transform(
            rotation=np.eye(3),
            translation=np.zeros(3),
            from_frame="camera_optical",
            to_frame="world",
        )
        moved = Transform(
            rotation=np.eye(3),
            translation=np.array([0.0, 0.0, 0.4]),
            from_frame="camera_optical",
            to_frame="world",
        )
        count, ok = _independent_views([moved], current)
        self.assertTrue(ok)
        self.assertEqual(count, 1)
        report = assess_cross_view(
            self.grid,
            self.normals,
            self.map,
            past_camera_poses=[moved],
            current_camera_pose=current,
        )
        self.assertEqual(report.independent_views, 1)

    def test_malformed_pose_is_not_counted(self) -> None:
        count, ok = _independent_views([np.eye(3)], np.eye(4))
        self.assertTrue(ok)
        self.assertEqual(count, 0)
        count_none, ok_none = _independent_views([np.eye(4)], None)
        self.assertFalse(ok_none)
        self.assertEqual(count_none, 0)

    # 23 ----------------------------------------------------------------
    def test_real_voxel_map_integration(self) -> None:
        from m2b.mapping.voxel_map import MapSpec, VoxelMap

        voxel_map = VoxelMap(
            spec=MapSpec(res=0.04, pad=0.2),
            bounds=((-0.6, -0.6, 0.6), (0.6, 0.6, 1.4)),
        )
        intrinsics = np.array(
            [[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]]
        )
        depth = np.full((48, 64), 1.0, dtype=np.float32)
        voxel_map.update(depth, np.eye(4), intrinsics)
        self.assertGreater(voxel_map.n_surface, 100)

        state_before = voxel_map.state.copy()
        centres = voxel_map._centres(
            np.flatnonzero(voxel_map.state == SURFACE)
        )
        report = assess_cross_view(
            centres,
            np.tile(np.array([0.0, 0.0, -1.0]), (centres.shape[0], 1)),
            voxel_map,
            past_camera_poses=[np.eye(4)],
            current_camera_pose=np.eye(4),
        )
        self.assertEqual(report.correspondence_count, centres.shape[0])
        self.assertEqual(report.status, AVAILABLE)
        self.assertAlmostEqual(report.p2p_max_m, 0.0, places=12)
        self.assertAlmostEqual(report.normal_angle_median_deg, 0.0, places=6)
        np.testing.assert_array_equal(voxel_map.state, state_before)
        self.assertEqual(voxel_map.n_surface, int(np.count_nonzero(state_before == SURFACE)))


if __name__ == "__main__":
    unittest.main()
