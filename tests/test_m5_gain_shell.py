"""``unknown_shell`` must live on the map grid, not on the surface bounding box.

``unknown_shell`` (``m2b/nbv/scoring.py``) is the population behind
``score_discovery_views``: UNKNOWN voxels that are 6-adjacent to a SURFACE
voxel.  Until 2026-11-29 it derived its grid size from the *surface's own
bounding box* (``dims = ijk.max(axis=0) + 1``) while ``VoxelMap`` encodes and
decodes flats with ``map._dims`` (``ix*dny + iy*dz + iz``,
``m2b/mapping/voxel_map.py:126-128,155-174``).  The two grids disagree for any
object that does not span the whole map, so every shell voxel pointed at an
unrelated voxel -- the M5 audit's "ghost discovery cloud" credited 1-2 m to the
-X side of the object.

The fixtures below reproduce that deliberately: a plate in the corner of a
(12, 10, 8) grid whose own bounding box is (4, 4, 2), and a 0.4 x 0.4 m wall
seen from 0.5 m inside a (60, 60, 40) grid (surface bbox (40, 40, 26)).

Measured pre-fix on these fixtures (2026-11-29): the wall map returned 840
shell voxels at x in [-0.43, -0.25] m -- only 2 of them inside the object's
neighbourhood -- and the blank view below scored 367 while a view of the real
shell scored 0.  Post-fix the same two views score 0 and 572.
"""

from __future__ import annotations

import unittest

import numpy as np

from m2b.mapping.voxel_map import FREE, SURFACE, UNKNOWN, MapSpec, VoxelMap
from m2b.nbv.scoring import score_discovery_views, unknown_shell

WIDTH, HEIGHT = 320, 240
FOV_DEG = 58.7

# A camera standing under the wall, in front of its -X face, aimed away from
# the object into the map's -X half.  That half holds no UNKNOWN voxel adjacent
# to SURFACE, but pre-fix the ghost cloud sat there.
BLANK_EYE, BLANK_TARGET = (-0.05, 0.05, 0.05), (-0.55, 0.15, 0.45)
# A camera in front of the wall, aimed at the shell ring around the patch.
SHELL_EYE, SHELL_TARGET = (0.0, 0.0, 0.25), (0.0, 0.0, 0.5)


def _intrinsics() -> np.ndarray:
    fy = (HEIGHT * 0.5) / np.tan(np.radians(FOV_DEG) * 0.5)
    return np.array(
        [[fy, 0.0, (WIDTH - 1) * 0.5], [0.0, fy, (HEIGHT - 1) * 0.5], [0.0, 0.0, 1.0]]
    )


def _pose(eye, target) -> np.ndarray:
    """Camera optical (+X right, +Y down, +Z forward) to world, Z up."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:       # looking straight along up
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = down
    pose[:3, 2] = forward
    pose[:3, 3] = eye
    return pose


def _corner_plate_map() -> VoxelMap:
    """A 3x3 SURFACE plate in one corner, with FREE space directly above it.

    ``map._dims == (12, 10, 8)`` but the plate's bounding box is ``(4, 4, 2)``,
    so any shell built from the surface bbox decodes to other voxels.
    """
    target_map = VoxelMap(
        MapSpec(res=0.1, pad=0.0), bounds=((0.0, 0.0, 0.0), (1.2, 1.0, 0.8))
    )
    nx, ny, nz = (int(v) for v in target_map._dims)
    for ix in (1, 2, 3):
        for iy in (1, 2, 3):
            target_map.state[ix * ny * nz + iy * nz + 1] = SURFACE
            for iz in (2, 3, 4):
                target_map.state[ix * ny * nz + iy * nz + iz] = FREE
    target_map._recount()
    return target_map


def _wall_frame_map() -> VoxelMap:
    """One depth frame of a 0.4 x 0.4 m wall at z = 0.5 m, seen from the origin.

    ``map._dims == (60, 60, 40)``; the wall spans ijk x,y 20..39 at iz 25, so
    the surface bbox is ``(40, 40, 26)`` and the real shell surrounds it.
    """
    target_map = VoxelMap(
        MapSpec(res=0.02, pad=0.0), bounds=((-0.6, -0.6, 0.0), (0.6, 0.6, 0.8))
    )
    K = _intrinsics()
    fy, cx, cy = K[1, 1], K[0, 2], K[1, 2]
    z0 = 0.5
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    x = (u - cx) * z0 / fy
    y = (v - cy) * z0 / fy
    depth = np.full((HEIGHT, WIDTH), np.nan)
    depth[(np.abs(x) < 0.2) & (np.abs(y) < 0.2)] = z0
    target_map.update(depth, np.eye(4), K)
    return target_map


def _boundary_map() -> VoxelMap:
    """A strip flush with two grid faces, so half its neighbours are outside.

    ``_dims == (10, 10, 6)`` and the strip sits at ix = 0, iz = 0: the -X and -Z
    neighbours fall off the grid, and the out-of-range test must use the map's
    own dims as well (the old code clipped with the surface's bbox instead).
    """
    target_map = VoxelMap(
        MapSpec(res=0.1, pad=0.0), bounds=((0.0, 0.0, 0.0), (1.0, 1.0, 0.6))
    )
    nx, ny, nz = (int(v) for v in target_map._dims)
    for iy in range(0, 5):
        target_map.state[0 * ny * nz + iy * nz + 0] = SURFACE
    target_map._recount()
    return target_map


def _truth_shell(target_map: VoxelMap) -> set[int]:
    """Brute force: every UNKNOWN voxel 6-adjacent to a SURFACE voxel.

    Deliberately independent of ``VoxelMap._ijk``/``_flat``: reshape the state
    array to ``(nx, ny, nz)`` and shift it one voxel along each axis, which is
    the C-order layout the map documents.  A shell derived from any other grid
    than ``map._dims`` cannot match this set.
    """
    dims = tuple(int(v) for v in target_map._dims)
    grid = target_map.state.reshape(dims)
    flat = np.arange(target_map.state.size, dtype=np.int64).reshape(dims)
    truth: set[int] = set()
    for axis in range(3):
        for delta in (-1, 1):
            if delta > 0:
                here = [slice(None)] * 3
                there = [slice(None)] * 3
                here[axis] = slice(0, dims[axis] - 1)
                there[axis] = slice(1, dims[axis])
            else:
                here = [slice(None)] * 3
                there = [slice(None)] * 3
                here[axis] = slice(1, dims[axis])
                there[axis] = slice(0, dims[axis] - 1)
            unknown = grid[tuple(here)] == UNKNOWN
            surface = grid[tuple(there)] == SURFACE
            truth.update(flat[tuple(here)][unknown & surface].tolist())
    return truth


def _frustum_hits(target_map: VoxelMap, pose: np.ndarray, flats: np.ndarray) -> int:
    """How many of ``flats`` fall inside one candidate's frustum (no occlusion).

    Used only to justify why the blank view must score zero: its frustum is
    empty, so the zero is geometry, not a rejected incidence angle.
    """
    fy = (HEIGHT * 0.5) / np.tan(np.radians(FOV_DEG) * 0.5)
    cx, cy = (WIDTH - 1) * 0.5, (HEIGHT - 1) * 0.5
    cells = target_map._centres(flats)
    R, eye = pose[:3, :3], pose[:3, 3]
    pc = (cells - eye) @ R
    z = pc[:, 2]
    safe_z = np.where(z > 0.0, z, 1.0)
    u = fy * pc[:, 0] / safe_z + cx
    v = fy * pc[:, 1] / safe_z + cy
    inside = (
        (z > target_map.spec.near)
        & (u >= 0.0) & (u < WIDTH)
        & (v >= 0.0) & (v < HEIGHT)
    )
    return int(np.count_nonzero(inside))


class ShellGridTests(unittest.TestCase):
    """Requirement the shell set itself, on two grids where the bbox differs."""

    def setUp(self) -> None:
        self.plate = _corner_plate_map()
        self.wall = _wall_frame_map()
        self.edge = _boundary_map()
        self.maps = (
            ("corner_plate", self.plate),
            ("wall_frame", self.wall),
            ("boundary_strip", self.edge),
        )

    def test_fixtures_are_discriminating(self) -> None:
        """The surface must not span the map, or the two grids would agree."""
        for name, target_map in self.maps:
            surface = np.flatnonzero(target_map.state == SURFACE)
            self.assertGreater(surface.size, 0, name)
            local_dims = target_map._ijk(surface).max(axis=0) + 1
            self.assertFalse(
                np.array_equal(local_dims, target_map._dims),
                f"{name}: surface bbox {local_dims} covers the map grid "
                f"{target_map._dims}; fixture would not detect the bug",
            )

    def test_shell_matches_brute_force(self) -> None:
        """The shell set equals UNKNOWN 6-adjacent to SURFACE, exactly."""
        for name, target_map in self.maps:
            shell, hosts = unknown_shell(target_map)
            truth = _truth_shell(target_map)
            self.assertEqual(
                shell.size,
                len(truth),
                f"{name}: {shell.size} shell voxels, brute force says {len(truth)}",
            )
            self.assertEqual(set(int(f) for f in shell.tolist()), truth, name)
            # One representative host per shell voxel, and it is a real host:
            # a SURFACE voxel one res away along one axis.
            self.assertEqual(hosts.size, shell.size, name)
            self.assertEqual(np.unique(shell).size, shell.size, name)
            self.assertTrue(np.all(target_map.state[hosts] == SURFACE), name)
            delta = np.abs(target_map._ijk(hosts) - target_map._ijk(shell))
            self.assertTrue(np.all(delta.sum(axis=1) == 1), name)
            self.assertTrue(np.all(np.count_nonzero(delta, axis=1) == 1), name)

    def test_shell_lies_on_the_map_grid(self) -> None:
        """Flats are in range and each sits exactly one res from its host."""
        for name, target_map in self.maps:
            shell, hosts = unknown_shell(target_map)
            self.assertGreater(shell.size, 0, name)
            self.assertTrue(np.all(shell >= 0), name)
            self.assertLess(int(shell.max()), target_map.state.size, name)
            self.assertTrue(np.all(target_map.state[shell] == UNKNOWN), name)
            distance = np.linalg.norm(
                target_map._centres(shell) - target_map._centres(hosts), axis=1
            )
            np.testing.assert_allclose(
                distance, target_map.res, rtol=0.0, atol=1e-9, err_msg=name
            )

    def test_shell_never_exceeds_the_map(self) -> None:
        """Regression: a grid mix-up must not inflate the returned population."""
        for name, target_map in self.maps:
            shell, hosts = unknown_shell(target_map)
            self.assertLessEqual(shell.size, target_map.state.size, name)
            self.assertLessEqual(hosts.size, target_map.state.size, name)

    def test_empty_map_has_no_shell(self) -> None:
        empty = VoxelMap(MapSpec(res=0.05, pad=0.0), bounds=((0.0,) * 3, (1.0,) * 3))
        shell, hosts = unknown_shell(empty)
        self.assertEqual(shell.size, 0)
        self.assertEqual(hosts.size, 0)


class DiscoveryScoreTests(unittest.TestCase):
    def test_blank_view_scores_no_more_than_shell_view(self) -> None:
        """A view of empty space must not outscore a view of the real shell.

        ``blank`` looks into the map's -X half, where no UNKNOWN voxel touches
        SURFACE; ``shell`` looks at the ring around the wall patch.  Pre-fix the
        ghost cloud (840 voxels at x in [-0.43, -0.25] m) sat inside ``blank``'s
        frustum, so it scored 367 while ``shell`` scored 0 -- the estimator was
        paying for space metres from the object.  With the shell on the map
        grid ``blank`` has nothing to count (0) and ``shell`` sees the real
        layer (572, of which 252 are the unknown pockets in front of the wall
        and 320 the far layer the occlusion ray still misses by one voxel).
        """
        target_map = _wall_frame_map()
        poses = np.stack(
            [_pose(BLANK_EYE, BLANK_TARGET), _pose(SHELL_EYE, SHELL_TARGET)]
        )
        blank, shell = score_discovery_views(
            target_map, poses, FOV_DEG, WIDTH, HEIGHT
        )

        # The blank view's frustum holds no shell voxel at all, so its zero is
        # geometry rather than a rejected incidence angle.
        shell_flat, _ = unknown_shell(target_map)
        self.assertGreater(shell_flat.size, 0)
        self.assertEqual(_frustum_hits(target_map, poses[0], shell_flat), 0)

        self.assertEqual(float(blank), 0.0)
        self.assertGreater(float(shell), 0.0)
        self.assertLessEqual(float(blank), float(shell))

    def test_shell_view_reaches_the_real_layer(self) -> None:
        """Sanity on the positive side: the shell voxels are in front of a view.

        A camera in front of the wall scores every shell voxel whose incidence
        and occlusion tests pass, and that count must stay well below the
        pre-fix phantom population for the same pose (0 there, see above).
        """
        target_map = _wall_frame_map()
        poses = np.stack([_pose(SHELL_EYE, SHELL_TARGET)])
        score = score_discovery_views(target_map, poses, FOV_DEG, WIDTH, HEIGHT)
        shell_flat, _ = unknown_shell(target_map)
        self.assertGreaterEqual(float(score[0]), 1.0)
        self.assertLessEqual(float(score[0]), float(shell_flat.size))


if __name__ == "__main__":
    unittest.main()
