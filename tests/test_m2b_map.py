"""Unit tests for the pure-NumPy M2-B voxel map and NBV scoring."""

from __future__ import annotations

import ast
import copy
import inspect
import unittest

import numpy as np

from m2b.mapping.voxel_map import FREE, SURFACE, UNKNOWN, MapSpec, VoxelMap
from m2b.nbv.scoring import score_views


def _intrinsics(width: int, height: int, fx: float) -> np.ndarray:
    """Pinhole K matching rgbd_recon (pixel centres at integer coordinates)."""
    return np.array(
        [
            [fx, 0.0, (width - 1) * 0.5],
            [0.0, fx, (height - 1) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _optical_pose(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Build T_world_from_camera_optical for a look-at camera."""
    eye = np.asarray(eye, dtype=np.float64).reshape(3)
    target = np.asarray(target, dtype=np.float64).reshape(3)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up_vec = np.asarray(up, dtype=np.float64).reshape(3)
    right = np.cross(forward, up_vec)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.column_stack((right, down, forward))
    pose[:3, 3] = eye
    return pose


def _plane_depth(pose, K, shape, plane_z=2.0, max_depth=20.0) -> np.ndarray:
    """Synthetic distance-to-image-plane depth of one infinite Z=plane_z plane."""
    height, width = shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    v, u = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    ray = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u, dtype=float)), axis=-1)
    dir_world = ray @ pose[:3, :3].T
    dz = dir_world[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (plane_z - pose[2, 3]) / dz
    valid = np.isfinite(s) & (s > 0.0) & (s <= max_depth)
    return np.where(valid, s, np.inf).astype(np.float32)


def _wall_map(min_dirs=2, free_stride=4):
    """16x16 depth frame of a Z=2 wall seen from the origin, resolution 0.1 m."""
    spec = MapSpec(
        res=0.1,
        min_dirs=min_dirs,
        min_angle_deg=35.0,
        pad=0.0,
        near=0.05,
        free_stride=free_stride,
        n_free_samples=10,
        depth_min_m=0.05,
        depth_max_m=5.0,
    )
    map_ = VoxelMap(spec, bounds=[(-1.0, -1.0, 0.0), (1.0, 1.0, 3.0)])
    K = _intrinsics(16, 16, 20.0)
    depth = np.full((16, 16), 2.0, dtype=np.float32)
    map_.update(depth, np.eye(4), K)
    return map_, K


def _single_voxel_map():
    """One surface voxel at (0, 0, 2.05) seen from the origin."""
    spec = MapSpec(
        res=0.1,
        min_dirs=2,
        min_angle_deg=35.0,
        pad=0.0,
        near=0.05,
        free_stride=4,
        n_free_samples=10,
        depth_min_m=0.05,
        depth_max_m=5.0,
    )
    map_ = VoxelMap(spec, bounds=[(-1.5, -1.5, 0.0), (1.5, 1.5, 2.2)])
    K = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]])
    map_.update(np.array([[2.0]], dtype=np.float32), np.eye(4), K)
    return map_


class VoxelMapTests(unittest.TestCase):
    def test_empty_map(self) -> None:
        map_ = VoxelMap(
            MapSpec(res=0.1, pad=0.0),
            bounds=[(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)],
        )
        summary = map_.summary()
        self.assertEqual(summary["n_surface"], 0)
        self.assertEqual(summary["n_free"], 0)
        self.assertEqual(summary["n_done"], 0)
        self.assertEqual(summary["n_frontier"], 0)
        self.assertEqual(summary["n_unknown"], summary["n_voxels"])
        self.assertEqual(summary["est_coverage"], 0.0)
        self.assertEqual(map_.frontier_cells().shape, (0, 3))
        self.assertEqual(map_.surface_points().shape, (0, 3))
        self.assertEqual(map_.estimated_coverage(), 0.0)

    def test_one_planar_frame_has_three_states(self) -> None:
        map_, _ = _wall_map()
        summary = map_.summary()
        self.assertGreater(summary["n_surface"], 0)
        self.assertGreater(summary["n_free"], 0)
        self.assertGreater(summary["n_unknown"], 0)
        self.assertEqual(summary["n_frontier"], summary["n_surface"])
        self.assertEqual(summary["n_done"], 0)
        self.assertEqual(summary["est_coverage"], 0.0)
        self.assertEqual(map_.frontier_cells().shape[0], summary["n_surface"])
        self.assertEqual(set(np.unique(map_.state).tolist()), {UNKNOWN, FREE, SURFACE})

        points = map_.surface_points()
        self.assertTrue(np.all(points[:, 2] > 1.5))
        self.assertTrue(np.all(points[:, 2] < 2.2))

    def test_missing_depth_is_not_surface(self) -> None:
        spec = MapSpec(res=0.1, pad=0.0, min_dirs=2)
        map_ = VoxelMap(spec, bounds=[(-1.0, -1.0, 0.0), (1.0, 1.0, 3.0)])
        K = _intrinsics(16, 16, 20.0)
        depth = np.full((16, 16), 2.0, dtype=np.float32)
        depth[:, 8:] = np.inf
        info = map_.update(depth, np.eye(4), K)
        self.assertEqual(info["n_rays"], 8 * 16)
        points = map_.surface_points()
        self.assertGreater(points.shape[0], 0)
        self.assertTrue(np.all(points[:, 0] < 0.0))

    def test_min_dirs_one_marks_done_in_one_frame(self) -> None:
        map_, _ = _wall_map(min_dirs=1)
        summary = map_.summary()
        self.assertGreater(summary["n_surface"], 0)
        self.assertEqual(summary["n_done"], summary["n_surface"])
        self.assertEqual(summary["n_frontier"], 0)
        self.assertEqual(summary["est_coverage"], 1.0)
        self.assertEqual(map_.frontier_cells().shape, (0, 3))

    def test_second_view_reduces_frontier(self) -> None:
        map_, K = _wall_map()
        first = map_.summary()
        self.assertEqual(first["est_coverage"], 0.0)

        eye = (2.0, 0.0, 0.5)
        target = (0.0, 0.0, 2.0)
        pose = _optical_pose(eye, target)
        depth = _plane_depth(pose, K, (16, 16), plane_z=2.0)
        info = map_.update(depth, pose, K)
        self.assertGreater(info["n_done_new"], 0)

        second = map_.summary()
        self.assertGreater(second["n_done"], 0)
        self.assertLess(second["n_frontier"], second["n_surface"])
        self.assertGreater(second["est_coverage"], 0.0)
        self.assertEqual(
            second["n_frontier"], second["n_surface"] - second["n_done"]
        )


class ScoreViewsTests(unittest.TestCase):
    def test_empty_map_scores_zero(self) -> None:
        map_ = VoxelMap(
            MapSpec(res=0.1, pad=0.0),
            bounds=[(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)],
        )
        pose = np.eye(4)
        scores = score_views(map_, pose[None], 60.0, 16, 16)
        np.testing.assert_array_equal(scores, np.zeros(1))
        empty = score_views(map_, np.zeros((0, 4, 4)), 60.0, 16, 16)
        self.assertEqual(empty.shape, (0,))

    def test_same_direction_has_no_gain(self) -> None:
        map_, _ = _wall_map()
        scores = score_views(map_, np.eye(4), 60.0, 16, 16)
        self.assertEqual(scores.shape, (1,))
        self.assertEqual(float(scores[0]), 0.0)

    def test_oblique_front_view_scores(self) -> None:
        map_, _ = _wall_map()
        pose = _optical_pose((2.0, 0.0, 0.5), (0.0, 0.0, 2.0))
        scores = score_views(
            map_, pose[None], 60.0, 16, 16,
            min_depth_m=0.05, max_depth_m=5.0, max_incidence_deg=60.0,
        )
        self.assertGreater(float(scores[0]), 0.0)
        self.assertLessEqual(float(scores[0]), map_.summary()["n_frontier"])

    def test_incidence_gate(self) -> None:
        map_ = _single_voxel_map()
        # 90 deg from the outward normal: rejected at 60, accepted at 120.
        pose = _optical_pose((1.0, 0.0, 2.05), (0.0, 0.0, 2.05))
        rejected = score_views(
            map_, pose[None], 60.0, 16, 16,
            min_depth_m=0.05, max_depth_m=5.0, max_incidence_deg=60.0,
        )
        accepted = score_views(
            map_, pose[None], 60.0, 16, 16,
            min_depth_m=0.05, max_depth_m=5.0, max_incidence_deg=120.0,
        )
        self.assertEqual(float(rejected[0]), 0.0)
        self.assertEqual(float(accepted[0]), 1.0)

    def test_known_surface_occludes(self) -> None:
        map_ = _single_voxel_map()
        pose = _optical_pose((1.0, 0.0, 1.0), (0.0, 0.0, 2.05))
        clear = score_views(
            map_, pose[None], 60.0, 16, 16,
            min_depth_m=0.05, max_depth_m=5.0, max_incidence_deg=60.0,
        )
        self.assertEqual(float(clear[0]), 1.0)

        blocked_map = copy.deepcopy(map_)
        flat, ok = blocked_map._flat(np.array([[0.45, 0.05, 1.55]]))
        self.assertTrue(bool(ok[0]))
        blocked_map.state[flat[0]] = SURFACE
        blocked_map.done[flat[0]] = 1
        blocked_map._recount()

        blocked = score_views(
            blocked_map, pose[None], 60.0, 16, 16,
            min_depth_m=0.05, max_depth_m=5.0, max_incidence_deg=60.0,
        )
        self.assertEqual(float(blocked[0]), 0.0)

    def test_max_cells_is_deterministic(self) -> None:
        map_, _ = _wall_map()
        pose = _optical_pose((2.0, 0.0, 0.5), (0.0, 0.0, 2.0))
        first = score_views(
            map_, pose[None], 60.0, 16, 16,
            min_depth_m=0.05, max_depth_m=5.0, max_incidence_deg=60.0,
            max_cells=7, seed=0,
        )
        second = score_views(
            map_, pose[None], 60.0, 16, 16,
            min_depth_m=0.05, max_depth_m=5.0, max_incidence_deg=60.0,
            max_cells=7, seed=0,
        )
        np.testing.assert_array_equal(first, second)
        self.assertLessEqual(float(first[0]), 7.0)

    def test_api_has_no_ground_truth(self) -> None:
        update_params = list(inspect.signature(VoxelMap.update).parameters)
        self.assertEqual(
            update_params,
            ["self", "depth_m", "T_world_from_camera_optical", "K"],
        )
        score_params = list(inspect.signature(score_views).parameters)
        self.assertEqual(
            score_params[:5],
            ["map", "camera_poses_world_optical", "fov_deg", "width", "height"],
        )
        for name in score_params:
            self.assertNotIn("gt", name.lower())
            self.assertNotIn("truth", name.lower())

        import m2b.mapping.voxel_map as voxel_module
        import m2b.nbv.scoring as scoring_module

        banned = {"isaacsim", "omni", "open3d", "sapien"}
        for module in (voxel_module, scoring_module):
            tree = ast.parse(inspect.getsource(module))
            for node in ast.walk(tree):
                roots = []
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots = [node.module.split(".")[0]]
                for root in roots:
                    self.assertNotIn(root, banned)


if __name__ == "__main__":
    unittest.main()
