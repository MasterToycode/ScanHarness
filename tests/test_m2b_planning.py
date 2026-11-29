"""Pure-NumPy tests for M2-B candidate, A* and state primitives."""

from __future__ import annotations

import unittest

import numpy as np

from m2b.mapping.voxel_map import MapSpec, SURFACE, VoxelMap
from m2b.motion.astar import BaseGrid, GridSpec
from m2b.nbv.candidates import CandidateConfig, generate_candidates
from m2b.state import ScanState


def _map_with_bumps() -> VoxelMap:
    bounds = [[-1.0, -1.0, 0.0], [1.0, 1.0, 0.6]]
    m = VoxelMap(MapSpec(res=0.05, pad=0.0), bounds=bounds)
    # Mark a compact object at the origin as observed surface.
    centres = m._centres(np.arange(m.n))
    idx = np.argwhere(
        (np.abs(centres[:, 0]) < 0.2)
        & (np.abs(centres[:, 1]) < 0.2)
        & (np.abs(centres[:, 2] - 0.3) < 0.1)
    )
    m.state[idx] = SURFACE
    m.n_surface = int(idx.size)
    return m


class CandidateTests(unittest.TestCase):
    def test_candidates_are_generated_and_not_fixed_schedule(self):
        m = _map_with_bumps()
        a = generate_candidates(m, config=CandidateConfig(max_targets=2, base_azimuths=4, base_radii_m=(0.8,)))
        b = generate_candidates(
            m,
            config=CandidateConfig(max_targets=2, base_azimuths=4, base_radii_m=(0.8,)),
            visited_keys={a[0].candidate_id},
        )
        self.assertGreater(len(a), 0)
        self.assertGreater(len(b), 0)
        self.assertNotIn(a[0].candidate_id, {c.candidate_id for c in b})

    def test_candidate_pose_frames(self):
        m = _map_with_bumps()
        c = generate_candidates(m, config=CandidateConfig(max_targets=1, base_azimuths=1, base_radii_m=(0.8,)))[0]
        self.assertEqual(c.base_pose.to_frame, "world")
        self.assertEqual(c.camera_pose.from_frame, "camera_optical")
        self.assertEqual(c.camera_pose.to_frame, "world")


class AStarTests(unittest.TestCase):
    def test_path_avoids_inflated_obstacle(self):
        pts = np.array([[0.0, 0.0, 0.1], [0.05, 0.0, 0.1], [-0.05, 0.0, 0.1]])
        grid = BaseGrid(pts, GridSpec(res_m=0.05, margin_m=1.0, robot_radius_m=0.3))
        path = grid.plan((-0.8, 0.0), (0.8, 0.0))
        self.assertTrue(path.ok)
        self.assertGreater(path.length_m, 0.0)
        for x, y in path.points_xy[1:-1]:
            self.assertGreater(np.hypot(x, y), 0.25)

    def test_same_cell(self):
        grid = BaseGrid(np.zeros((1, 3)), GridSpec(res_m=0.05, margin_m=1.0, robot_radius_m=0.1))
        path = grid.plan((0.0, 0.0), (0.0, 0.0))
        self.assertTrue(path.ok)


class StateTests(unittest.TestCase):
    def test_add_points_and_summary(self):
        m = _map_with_bumps()
        s = ScanState(
            accumulated_points=np.zeros((0, 3), dtype=np.float32),
            accumulated_colors=np.zeros((0, 3), dtype=np.uint8),
            voxel_map=m,
            current_base_pose=None,
            current_camera_pose=None,
            current_joints=np.zeros(6),
        )
        s.add_points(np.ones((2, 3), dtype=np.float32), np.full((2, 3), 255, dtype=np.uint8))
        self.assertEqual(s.summary()["points"], 2)


if __name__ == "__main__":
    unittest.main()
