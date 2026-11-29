"""M4-2.2B pipeline tests: sensor -> geometric -> cross-view -> patch roll-up."""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.evidence.patches import SurfacePatchIndex
from agent_harness.quality.contracts import (
    STATUS_DEGRADED,
    STATUS_OK,
    STATUS_UNUSABLE,
    QualityConfig,
)
from agent_harness.quality.pipeline import QualityPipeline, _backproject
from m2b.mapping.voxel_map import MapSpec, VoxelMap


def _intrinsics(width: int = 320, height: int = 240, f: float = 213.3333) -> dict:
    return {
        "fx": f,
        "fy": f,
        "cx": (width - 1) / 2.0,
        "cy": (height - 1) / 2.0,
        "width": float(width),
        "height": float(height),
    }


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Optical frame: z forward, x right, y down."""

    z = target - eye
    z /= np.linalg.norm(z)
    down = np.array([0.0, 0.0, -1.0])
    if abs(float(np.dot(z, down))) > 0.95:
        down = np.array([1.0, 0.0, 0.0])
    x = np.cross(down, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    matrix = np.eye(4)
    matrix[:3, 0] = x
    matrix[:3, 1] = y
    matrix[:3, 2] = z
    matrix[:3, 3] = eye
    return matrix


def _plane_frame(distance: float = 0.60, size: float = 200, noise: float = 0.0):
    height, width = 240, 320
    depth = np.full((height, width), np.inf, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    mask = (np.abs(xx - 160) < size) & (np.abs(yy - 120) < size)
    depth[mask] = distance
    if noise:
        rng = np.random.default_rng(0)
        depth[mask] += rng.normal(0.0, noise, size=int(mask.sum())).astype(np.float32)
    return depth, mask


def _map_from_cloud(points: np.ndarray, *, res: float = 0.02) -> VoxelMap:
    """Fuse a synthetic cloud into a real VoxelMap (surface cells marked done)."""

    lo = np.min(points, axis=0) - 0.10
    hi = np.max(points, axis=0) + 0.10
    voxel_map = VoxelMap(spec=MapSpec(res=res, pad=0.0), bounds=(lo, hi))
    flat, ok = voxel_map._flat(points)
    flat = np.asarray(flat)[ok]
    voxel_map.state[flat] = 2
    voxel_map.dirs[flat] = 0b111111
    voxel_map.done[flat] = 1
    voxel_map._recount()
    return voxel_map


class TestPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = QualityPipeline(QualityConfig(sample_stride=2, max_points=4000))
        eye = np.array([0.0, 0.0, 0.60])
        self.eye = eye
        self.pose = _look_at(eye, np.array([0.0, 0.0, 0.0]))
        self.depth, self.mask = _plane_frame(0.60)

    def _assess(self, depth, mask, *, map_object=None, patch_index=None, **kwargs):
        return self.pipeline.assess(
            observation_id="obs_000001",
            frame_id="frm_000001",
            decision_step=3,
            map_version=7,
            depth=depth,
            target_mask=mask,
            intrinsics=_intrinsics(),
            world_from_camera=self.pose,
            target_map=map_object,
            patch_index=patch_index,
            **kwargs,
        )

    def test_sensor_section_counts_are_separated(self):
        depth = self.depth.copy()
        depth[100, 100] = np.nan
        depth[100, 101] = 0.0
        depth[100, 102] = 0.01
        depth[100, 103] = 50.0
        report = self._assess(depth, self.mask)
        counts = report.sensor.counts
        self.assertEqual(counts["nan_pixels"], 1)
        self.assertEqual(counts["zero_pixels"], 1)
        self.assertEqual(counts["near_clipped_pixels"], 1)
        self.assertEqual(counts["far_clipped_pixels"], 1)
        self.assertLessEqual(counts["valid_target_pixels"], counts["target_pixels"])
        self.assertAlmostEqual(
            report.sensor.ratios["valid_depth_ratio"],
            counts["valid_target_pixels"] / counts["target_pixels"],
            places=6,
        )

    def test_empty_mask_is_unusable_and_does_not_fabricate(self):
        depth = np.full((240, 320), np.inf, dtype=np.float32)
        report = self._assess(depth, np.zeros((240, 320), dtype=bool))
        self.assertEqual(report.sensor.status, STATUS_UNUSABLE)
        self.assertIn("depth_quantiles", report.sensor.unavailable)
        self.assertEqual(report.patch_stats, ())

    def test_geometric_section_on_plane(self):
        report = self._assess(self.depth, self.mask)
        self.assertIsNotNone(report.geometric)
        geom = report.geometric
        self.assertEqual(geom.status, "available")
        self.assertGreater(geom.sample_count, 200)
        self.assertLess(geom.plane_residual_rms_m, 0.01)
        self.assertLess(geom.curvature, 0.1)
        self.assertGreater(geom.density_per_m2, 0.0)
        self.assertLess(geom.incidence_deg_median, 45.0)

    def test_cross_view_without_map_is_honest(self):
        report = self._assess(self.depth, self.mask)
        self.assertIsNone(report.cross_view)
        self.assertIn("cross_view_no_map", report.unavailable)

    def test_cross_view_against_matching_map(self):
        points = _backproject(self.depth, self.mask, _intrinsics(), self.pose, stride=2)
        target_map = _map_from_cloud(points)
        report = self._assess(self.depth, self.mask, map_object=target_map)
        self.assertIsNotNone(report.cross_view)
        cross = report.cross_view
        self.assertEqual(cross.status, "available")
        self.assertGreater(cross.correspondence_count, 20)
        self.assertLess(cross.p2p_median_m, 0.05)
        self.assertIn("camera_history", cross.unavailable)
        self.assertEqual(cross.independent_views, 0)

    def test_patch_stats_are_assigned_from_patch_index(self):
        points = _backproject(self.depth, self.mask, _intrinsics(), self.pose, stride=2)
        target_map = _map_from_cloud(points)
        patch_index = SurfacePatchIndex(patch_size_m=0.15)
        patch_index.update(target_map)
        report = self._assess(
            self.depth, self.mask, map_object=target_map, patch_index=patch_index
        )
        self.assertGreater(len(report.patch_stats), 0)
        ids = {patch.patch_id for patch in report.patch_stats}
        self.assertTrue(ids.issubset(set(patch_index.patch_ids)))
        total = sum(patch.sample_count for patch in report.patch_stats)
        self.assertGreater(total, 100)
        for patch in report.patch_stats:
            self.assertIsNone(patch.valid_depth_ratio)

    def test_noise_degrades_geometric_quality(self):
        clean = self._assess(self.depth, self.mask)
        noisy_depth, noisy_mask = _plane_frame(0.60, noise=0.03)
        noisy = self._assess(noisy_depth, noisy_mask)
        self.assertGreater(
            noisy.geometric.plane_residual_rms_m,
            clean.geometric.plane_residual_rms_m,
        )

    def test_disabling_geometric_and_cross_view(self):
        report = self._assess(
            self.depth,
            self.mask,
            enable_geometric=False,
            enable_cross_view=False,
        )
        self.assertIsNone(report.geometric)
        self.assertIn("geometric_disabled", report.unavailable)
        self.assertIn("cross_view_disabled", report.unavailable)
        self.assertEqual(report.status, STATUS_OK)

    def test_report_is_jsonable(self):
        import json

        report = self._assess(self.depth, self.mask)
        payload = report.as_dict()
        text = json.dumps(payload)
        self.assertIn("sensor", text)
        self.assertNotIn("ground_truth", text)
        self.assertNotIn("gt_", text)
        self.assertAlmostEqual(payload["cost_ms"], report.cost_ms or 0.0, places=6)

    def test_degraded_status_propagates(self):
        depth = self.depth.copy()
        depth[20:230, 20:300] = np.inf  # keep a thin valid border only
        report = self._assess(depth, self.mask)
        self.assertIn(report.status, (STATUS_DEGRADED, STATUS_UNUSABLE))
        self.assertLess(report.sensor.ratios["valid_depth_ratio"], 0.5)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
