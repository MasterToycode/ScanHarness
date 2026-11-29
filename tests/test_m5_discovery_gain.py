"""Discovery-gain prediction: completion and discovery are different quantities.

Measured 2026-11-28 on the cross-object round: on a chair the harness predicted a
median 95 *completed* frontier voxels per pick while discovering 0 new surface
voxels, because ``score_views`` counts direction completion on already-known
surface.  These tests pin the second, distinct prediction in place.
"""

from __future__ import annotations

import unittest

import numpy as np

from m2b.mapping.voxel_map import SURFACE, VoxelMap, MapSpec
from m2b.nbv.scoring import score_discovery_views, score_views, unknown_shell


WIDTH, HEIGHT = 320, 240
FOV_DEG = 58.7


def _intrinsics() -> np.ndarray:
    fy = (HEIGHT * 0.5) / np.tan(np.radians(FOV_DEG) * 0.5)
    return np.array(
        [[fy, 0.0, (WIDTH - 1) * 0.5], [0.0, fy, (HEIGHT - 1) * 0.5], [0.0, 0.0, 1.0]]
    )


def _pose(eye, target) -> np.ndarray:
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = down
    pose[:3, 2] = forward
    pose[:3, 3] = eye
    return pose


def _map_with_wall(res: float = 0.02) -> VoxelMap:
    """One depth frame of a 0.4 x 0.4 m wall at z = 0.5 m, seen from the origin."""

    target_map = VoxelMap(MapSpec(res=res, pad=0.6))
    K = _intrinsics()
    fy = K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    z0 = 0.5
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    x = (u - cx) * z0 / fy
    y = (v - cy) * z0 / fy
    depth = np.full((HEIGHT, WIDTH), np.nan)
    inside = (np.abs(x) < 0.2) & (np.abs(y) < 0.2)
    depth[inside] = z0
    target_map.update(depth, np.eye(4), K)
    return target_map


class UnknownShellTests(unittest.TestCase):
    def test_empty_map_has_no_shell(self) -> None:
        shell, hosts = unknown_shell(VoxelMap(MapSpec(res=0.02, pad=0.5)))
        self.assertEqual(shell.size, 0)
        self.assertEqual(hosts.size, 0)

    def test_shell_is_unknown_touching_surface(self) -> None:
        target_map = _map_with_wall()
        shell, hosts = unknown_shell(target_map)
        self.assertGreater(shell.size, 0)
        self.assertEqual(shell.size, hosts.size)
        # Every shell voxel is UNKNOWN and every host is SURFACE.
        self.assertTrue(np.all(target_map.state[shell] != SURFACE))
        self.assertTrue(np.all(target_map.state[hosts] == SURFACE))
        # Unique: one representative host per shell voxel.
        self.assertEqual(np.unique(shell).size, shell.size)


class DiscoveryScoreTests(unittest.TestCase):
    def test_occluded_view_scores_zero(self) -> None:
        target_map = _map_with_wall()
        # Camera on the far side: every ray to the unknown shell behind the wall
        # would have to cross the wall itself.
        blocked = score_discovery_views(
            target_map, np.stack([_pose([0.0, 0.0, 1.2], [0.0, 0.0, 0.5])]),
            FOV_DEG, WIDTH, HEIGHT,
        )
        self.assertEqual(float(blocked[0]), 0.0)

    def test_visible_shell_scores_positive(self) -> None:
        target_map = _map_with_wall()
        # Camera in the plane of the wall, looking at its rim: the shell around
        # the patch edge is visible and not occluded.
        seen = score_discovery_views(
            target_map, np.stack([_pose([1.0, 0.0, 0.5], [0.0, 0.0, 0.5])]),
            FOV_DEG, WIDTH, HEIGHT,
        )
        self.assertGreater(float(seen[0]), 0.0)

    def test_discovery_is_not_completion(self) -> None:
        """Discovery counts UNKNOWN shell voxels, never SURFACE ones.

        The two functions are computed from different populations, so discovery
        is bounded by the shell size and a view of the mapped face still has a
        front shell layer to reveal.  (The ghost-shell implementation this test
        used to encode made the front/rim ranking an artefact of voxels a metre
        away from the wall; those numbers are not a property of the map.)
        """

        target_map = _map_with_wall()
        shell, _ = unknown_shell(target_map)
        poses = np.stack([
            _pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.5]),
            _pose([1.0, 0.0, 0.5], [0.0, 0.0, 0.5]),
            _pose([0.0, 0.0, 1.2], [0.0, 0.0, 0.5]),
        ])
        completion = score_views(target_map, poses, FOV_DEG, WIDTH, HEIGHT)
        discovery = score_discovery_views(target_map, poses, FOV_DEG, WIDTH, HEIGHT)
        self.assertEqual(completion.shape, discovery.shape)
        # A discovery count can never exceed the shell it is counting.
        self.assertTrue(np.all(discovery <= float(shell.size)))
        # The viewing pose sees the free layer in front of the mapped face; the
        # rim pose sees only the thin edge -- both positive, different counts.
        self.assertGreater(float(discovery[0]), 0.0)
        self.assertGreater(float(discovery[1]), 0.0)
        self.assertNotEqual(float(discovery[0]), float(discovery[1]))
        # From behind the wall there is nothing to discover: occlusion, not a
        # smaller rescaling of the same number.
        self.assertEqual(float(discovery[2]), 0.0)

    def test_rejects_non_map(self) -> None:
        with self.assertRaises(TypeError):
            score_discovery_views("not a map", np.zeros((1, 4, 4)), FOV_DEG, WIDTH, HEIGHT)


if __name__ == "__main__":
    unittest.main()
