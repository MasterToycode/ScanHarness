"""Tests for the M3-2 batch-1 exploration evidence and motion backend.

Standard-library ``unittest`` only (this project has no pytest).  Every test
builds a small synthetic map by hand and never imports Isaac Sim: the map is the
pure-NumPy ``m2b.mapping.VoxelMap`` and the only external algorithm used is the
existing ``m2b.nbv.scoring.score_views``.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent_harness import motion_backend as mb
from agent_harness.evidence import exploration
from agent_harness.evidence.contracts import Availability
from agent_harness.evidence.exploration import (
    ExplorationConfig,
    Intrinsics,
    compute,
)
from agent_harness.evidence.patches import SurfacePatchIndex
from m2b.mapping import MapSpec, VoxelMap
from m2b.mapping.voxel_map import DIR26, FREE, SURFACE
from m2b.nbv.scoring import score_views
from m2b.platform.action import ActionType, ActionResult
from rgbd_recon.transforms import Transform

_ROOT = Path(__file__).resolve().parents[1]
_RES = 0.05
_SPEC = MapSpec(res=_RES, min_dirs=2, min_angle_deg=35.0)
_BOUNDS = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]
_FULL_DIRS = np.uint32((1 << 26) - 1)
_PATCH_SIZE_M = 0.15


def _new_map() -> VoxelMap:
    """A 40x40x40 map (0.05 m voxels) with world origin at ``(-1, -1, -1)``."""
    return VoxelMap(_SPEC, bounds=_BOUNDS)


def _flat(target_map: VoxelMap, ijk: tuple[int, int, int]) -> int:
    dims = target_map.dims
    return int((ijk[0] * dims[1] + ijk[1]) * dims[2] + ijk[2])


def _mark_surface(
    target_map: VoxelMap,
    ijk_list,
    *,
    dirs: int = 0,
    done: int = 0,
) -> None:
    for ijk in ijk_list:
        flat = _flat(target_map, ijk)
        target_map.state[flat] = SURFACE
        target_map.dirs[flat] = np.uint32(dirs)
        target_map.done[flat] = np.uint8(done)


def _mark_free(target_map: VoxelMap, ijk_list) -> None:
    for ijk in ijk_list:
        target_map.state[_flat(target_map, ijk)] = FREE


def _index(target_map: VoxelMap) -> SurfacePatchIndex:
    return SurfacePatchIndex.from_map(target_map, patch_size_m=_PATCH_SIZE_M)


def _look_at(
    eye, target, up_ref=(0.0, 1.0, 0.0)
) -> np.ndarray:
    """Optical-frame look-at: columns are right, down, forward (+Z forward)."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    up = np.asarray(up_ref, dtype=np.float64)
    up /= np.linalg.norm(up)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.column_stack([right, down, forward])
    pose[:3, 3] = eye
    return pose


def _intrinsics() -> Intrinsics:
    return Intrinsics(fx=80.0, fy=80.0, cx=31.5, cy=23.5, width=64, height=48)


def _candidate_map() -> tuple[VoxelMap, np.ndarray]:
    """5x5 undone surface plane at world z=0.025 plus four free voxels above.

    The plane carries one prior recording direction (bit 25, ``DIR26[25]`` at
    54.7 deg from +Z).  A candidate above the plane looking down adds the +Z
    direction, which completes ``min_dirs=2`` (54.7 deg > 35 deg) and therefore
    makes the existing scorer count the voxels.
    """
    target_map = _new_map()
    plane = [(x, y, 20) for x in range(18, 23) for y in range(18, 23)]
    _mark_surface(target_map, plane, dirs=1 << 25, done=0)
    _mark_free(target_map, [(x, y, 25) for x in (20, 21) for y in (20, 21)])
    target_map._recount()
    poses = np.stack(
        [
            _look_at((0.025, 0.025, 0.6), (0.025, 0.025, 0.025)),
            _look_at((0.4, 0.025, 0.4), (0.025, 0.025, 0.025)),
        ]
    )
    return target_map, poses


class IntrinsicsAndConfigTest(unittest.TestCase):
    """Contract dataclasses and their validation."""

    def test_intrinsics_fov_k_and_validation(self) -> None:
        intr = _intrinsics()
        expected_fov = np.degrees(2.0 * np.arctan(intr.height / (2.0 * intr.fy)))
        self.assertAlmostEqual(intr.fov_deg, expected_fov, places=12)
        np.testing.assert_allclose(
            intr.K,
            np.array([[80.0, 0.0, 31.5], [0.0, 80.0, 23.5], [0.0, 0.0, 1.0]]),
        )
        with self.assertRaises(ValueError):
            Intrinsics(fx=0.0, fy=80.0, cx=31.5, cy=23.5, width=64, height=48)
        with self.assertRaises(ValueError):
            Intrinsics(fx=80.0, fy=80.0, cx=31.5, cy=23.5, width=0, height=48)

    def test_config_defaults_and_bounds(self) -> None:
        config = ExplorationConfig()
        self.assertEqual(config.frontier_bin_size_m, 0.30)
        self.assertEqual(config.max_frontiers, 64)
        self.assertEqual(config.candidate_max_cells, 4096)
        self.assertEqual(config.direction_top_k, 26)
        self.assertEqual(config.min_free_neighbours, 1)
        self.assertEqual(exploration.FREE_UNKNOWN_GAIN_WEIGHT, 0.5)
        with self.assertRaises(ValueError):
            ExplorationConfig(frontier_bin_size_m=0.0)
        with self.assertRaises(ValueError):
            ExplorationConfig(direction_top_k=27)


class PatchMetricsTest(unittest.TestCase):
    def test_undone_fraction_zero_partial_full(self) -> None:
        target_map = _new_map()
        # Patch cells (x=6, y=6, z=6), (7, 6, 6) and (8, 6, 6) at 0.15 m.
        _mark_surface(
            target_map,
            [(x, y, 18) for x in range(18, 21) for y in (18, 19)],
            dirs=int(_FULL_DIRS),
            done=1,
        )
        _mark_surface(
            target_map,
            [(x, y, 18) for x in range(21, 24) for y in (18, 19)],
            dirs=int(_FULL_DIRS),
            done=0,
        )
        _mark_surface(
            target_map,
            [(x, y, 18) for x in range(24, 27) for y in (18, 19)],
            dirs=int(_FULL_DIRS),
            done=0,
        )
        # Half of the middle patch (3 of its 6 voxels) is done.
        for ijk in [(21, 18, 18), (22, 18, 18), (23, 18, 18)]:
            target_map.done[_flat(target_map, ijk)] = 1
        target_map._recount()

        result = compute(target_map=target_map, patch_index=_index(target_map))
        self.assertEqual(set(result.patches), {"p_6_6_6", "p_7_6_6", "p_8_6_6"})
        fractions = {
            patch_id: metrics["undone_fraction"].value
            for patch_id, metrics in result.patches.items()
        }
        self.assertEqual(fractions, {"p_6_6_6": 0.0, "p_7_6_6": 0.5, "p_8_6_6": 1.0})
        for patch_id, metrics in result.patches.items():
            self.assertEqual(metrics["unexplored_directions"].value, 0.0, patch_id)
            self.assertEqual(metrics["undone_fraction"].availability, Availability.AVAILABLE)
        self.assertEqual(
            result.patches["p_8_6_6"]["surface_frontier_voxels"].value, 6.0
        )
        self.assertEqual(result.aggregates["surface_voxels"].value, 18.0)
        self.assertEqual(result.aggregates["surface_frontier_voxels"].value, 9.0)
        self.assertAlmostEqual(
            result.aggregates["undone_surface_fraction"].value, 0.5, places=12
        )
        self.assertAlmostEqual(
            result.aggregates["fully_explored_patch_fraction"].value, 1.0 / 3.0, places=12
        )

    def test_surface_frontier_bins_grouped_and_capped(self) -> None:
        target_map = _new_map()
        line = [(x, 20, 20) for x in range(18, 23)]
        _mark_surface(target_map, line, dirs=int(_FULL_DIRS), done=0)
        _mark_surface(target_map, [(30, 20, 20)], dirs=int(_FULL_DIRS), done=0)
        target_map._recount()
        index = _index(target_map)

        result = compute(target_map=target_map, patch_index=index)
        # World-aligned bins split the line at x=0: two voxels fall in bin -1.
        self.assertEqual(len(result.surface_frontiers), 3)
        first, second, third = result.surface_frontiers
        self.assertEqual(first.frontier_id, "sf_0_0_0")
        self.assertEqual(first.count, 3)
        self.assertEqual(first.kind, "surface")
        self.assertEqual(tuple(first.patch_ids), ("p_6_6_6", "p_7_6_6"))
        self.assertAlmostEqual(first.mean_undone_fraction, 1.0, places=12)
        self.assertEqual(second.frontier_id, "sf_-1_0_0")
        self.assertEqual(second.count, 2)
        self.assertEqual(tuple(second.patch_ids), ("p_6_6_6",))
        self.assertEqual(third.frontier_id, "sf_1_0_0")
        self.assertEqual(third.count, 1)
        self.assertEqual(result.unknown_frontiers, ())

        capped = compute(
            target_map=target_map,
            patch_index=index,
            config=ExplorationConfig(max_frontiers=1),
        )
        self.assertEqual(len(capped.surface_frontiers), 1)
        self.assertEqual(capped.surface_frontiers[0].count, 3)
        # The cap only limits the reported list; the aggregate still counts all.
        self.assertEqual(capped.aggregates["surface_frontier_voxels"].value, 6.0)
        self.assertLess(
            sum(bin_.count for bin_ in capped.surface_frontiers),
            capped.aggregates["surface_frontier_voxels"].value,
        )


class UnknownSpaceTest(unittest.TestCase):
    def test_unknown_space_is_never_surface(self) -> None:
        target_map = _new_map()
        target_map._recount()
        result = compute(target_map=target_map, patch_index=_index(target_map))
        self.assertEqual(result.surface_frontiers, ())
        self.assertEqual(result.aggregates["surface_voxels"].value, 0.0)
        self.assertEqual(result.aggregates["surface_frontier_voxels"].value, 0.0)
        self.assertEqual(
            result.aggregates["undone_surface_fraction"].availability,
            Availability.UNAVAILABLE,
        )
        self.assertEqual(
            result.aggregates["undone_surface_fraction"].unavailable_reason,
            "no_surface_voxels",
        )
        self.assertEqual(result.aggregates["free_unknown_frontier_voxels"].value, 0.0)

        # One FREE voxel surrounded by UNKNOWN is a free/unknown boundary, but
        # it must not create any surface frontier.
        _mark_free(target_map, [(20, 20, 20)])
        target_map._recount()
        result = compute(target_map=target_map, patch_index=_index(target_map))
        self.assertEqual(result.aggregates["free_unknown_frontier_voxels"].value, 1.0)
        self.assertEqual(result.aggregates["surface_frontier_voxels"].value, 0.0)
        self.assertEqual(result.surface_frontiers, ())
        self.assertEqual(len(result.unknown_frontiers), 1)
        self.assertEqual(result.unknown_frontiers[0].kind, "free_unknown")
        self.assertEqual(result.unknown_frontiers[0].count, 1)
        self.assertEqual(result.unknown_frontiers[0].patch_ids, ())
        self.assertIsNone(result.unknown_frontiers[0].mean_undone_fraction)

    def test_free_unknown_boundary_threshold_is_a_neighbour_count(self) -> None:
        target_map = _new_map()
        _mark_free(target_map, [(20, 20, 20)])
        target_map._recount()
        strict = ExplorationConfig(min_free_neighbours=6)
        result = compute(
            target_map=target_map, patch_index=_index(target_map), config=strict
        )
        self.assertEqual(result.aggregates["free_unknown_frontier_voxels"].value, 1.0)

        _mark_free(target_map, [(21, 20, 20)])
        target_map._recount()
        result = compute(
            target_map=target_map, patch_index=_index(target_map), config=strict
        )
        self.assertEqual(result.aggregates["free_unknown_frontier_voxels"].value, 0.0)
        self.assertEqual(result.unknown_frontiers, ())

        loose = compute(
            target_map=target_map,
            patch_index=_index(target_map),
            config=ExplorationConfig(min_free_neighbours=1),
        )
        self.assertEqual(loose.aggregates["free_unknown_frontier_voxels"].value, 2.0)


class DirectionEvidenceTest(unittest.TestCase):
    def test_unexplored_direction_counts_with_crafted_masks(self) -> None:
        target_map = _new_map()
        _mark_surface(
            target_map,
            [(x, y, 18) for x in range(18, 21) for y in (18, 19)],
            dirs=1 << 25,
            done=0,
        )
        _mark_surface(
            target_map,
            [(x, y, 18) for x in range(21, 24) for y in (18, 19)],
            dirs=int(_FULL_DIRS) & ~0b11,
            done=0,
        )
        target_map._recount()
        result = compute(target_map=target_map, patch_index=_index(target_map))
        self.assertEqual(result.patches["p_6_6_6"]["unexplored_directions"].value, 25.0)
        self.assertEqual(result.patches["p_7_6_6"]["unexplored_directions"].value, 2.0)
        expected_mean = ((25.0 * 4.0) + (2.0 * 4.0)) / 8.0 / 26.0
        self.assertAlmostEqual(
            result.aggregates["unexplored_direction_fraction"].value,
            expected_mean,
            places=12,
        )
        self.assertAlmostEqual(
            result.aggregates["fully_explored_patch_fraction"].value, 0.0, places=12
        )

    def test_direction_bins_sorted_and_capped(self) -> None:
        target_map = _new_map()
        full = int(_FULL_DIRS)
        _mark_surface(target_map, [(18, 20, 20)], dirs=0, done=0)
        _mark_surface(target_map, [(19, 20, 20)], dirs=0, done=0)
        _mark_surface(target_map, [(20, 20, 20)], dirs=full, done=0)
        _mark_surface(target_map, [(21, 20, 20)], dirs=full ^ 0b1, done=0)
        _mark_surface(target_map, [(22, 20, 20)], dirs=full ^ 0b10, done=0)
        target_map._recount()
        index = _index(target_map)

        result = compute(target_map=target_map, patch_index=index)
        self.assertEqual(len(result.unexplored_view_directions), 26)
        bins = result.unexplored_view_directions
        self.assertEqual([bin_.direction_index for bin_ in bins[:3]], [0, 1, 2])
        self.assertEqual([bin_.surface_voxels_uncovered for bin_ in bins[:3]], [3, 3, 2])
        counts = [bin_.surface_voxels_uncovered for bin_ in bins]
        self.assertEqual(counts, sorted(counts, reverse=True))
        for bin_ in bins:
            expected_direction = tuple(float(v) for v in DIR26[bin_.direction_index])
            self.assertEqual(tuple(bin_.direction), expected_direction)
            self.assertLessEqual(len(bin_.patch_ids), 8)

        capped = compute(
            target_map=target_map,
            patch_index=index,
            config=ExplorationConfig(direction_top_k=3),
        )
        self.assertEqual(len(capped.unexplored_view_directions), 3)
        self.assertEqual(
            [b.surface_voxels_uncovered for b in capped.unexplored_view_directions],
            [3, 3, 2],
        )
        empty = compute(
            target_map=target_map,
            patch_index=index,
            config=ExplorationConfig(direction_top_k=0),
        )
        self.assertEqual(empty.unexplored_view_directions, ())


class CandidatePotentialTest(unittest.TestCase):
    def test_candidate_surface_gain_reuses_score_views(self) -> None:
        target_map, poses = _candidate_map()
        index = _index(target_map)
        intr = _intrinsics()
        config = ExplorationConfig()
        result = compute(
            target_map=target_map,
            patch_index=index,
            candidate_poses_world_optical=poses,
            intrinsics=intr,
            config=config,
        )
        direct = score_views(
            target_map,
            poses,
            intr.fov_deg,
            intr.width,
            intr.height,
            max_cells=config.candidate_max_cells,
        )
        self.assertEqual(len(result.candidate_potentials), 2)
        self.assertEqual(
            [p.candidate_id for p in result.candidate_potentials], ["cand_000", "cand_001"]
        )
        self.assertEqual(
            [p.predicted_surface_gain for p in result.candidate_potentials],
            [int(value) for value in direct],
        )
        self.assertGreater(result.candidate_potentials[0].predicted_surface_gain, 0)
        self.assertEqual(
            [p.predicted_free_unknown_gain for p in result.candidate_potentials], [4, 0]
        )
        frontier_ids = {bin_.frontier_id for bin_ in result.surface_frontiers}
        patch_ids = set(index.patch_ids)
        for offset, candidate in enumerate(result.candidate_potentials):
            self.assertTrue(candidate.available)
            self.assertIsNone(candidate.unavailable_reason)
            np.testing.assert_allclose(
                np.asarray(candidate.camera_pose_world_optical, dtype=np.float64),
                poses[offset],
            )
            self.assertTrue(set(candidate.frontier_ids) <= frontier_ids)
            self.assertTrue(set(candidate.patch_ids) <= patch_ids)
            self.assertTrue(candidate.patch_ids)
            self.assertAlmostEqual(
                candidate.predicted_total_gain,
                candidate.predicted_surface_gain
                + exploration.FREE_UNKNOWN_GAIN_WEIGHT * candidate.predicted_free_unknown_gain,
                places=12,
            )

    def test_candidates_absent_produce_empty_tuple(self) -> None:
        target_map, _poses = _candidate_map()
        index = _index(target_map)
        no_candidates = compute(target_map=target_map, patch_index=index)
        self.assertEqual(no_candidates.candidate_potentials, ())
        poses_only = compute(
            target_map=target_map,
            patch_index=index,
            candidate_poses_world_optical=_poses,
        )
        self.assertEqual(poses_only.candidate_potentials, ())
        empty_poses = compute(
            target_map=target_map,
            patch_index=index,
            candidate_poses_world_optical=np.zeros((0, 4, 4)),
            intrinsics=_intrinsics(),
        )
        self.assertEqual(empty_poses.candidate_potentials, ())

    def test_score_views_failure_degrades_to_unavailable(self) -> None:
        target_map, poses = _candidate_map()
        index = _index(target_map)
        with mock.patch(
            "m2b.nbv.scoring.score_views", side_effect=RuntimeError("boom")
        ):
            result = compute(
                target_map=target_map,
                patch_index=index,
                candidate_poses_world_optical=poses,
                intrinsics=_intrinsics(),
            )
        self.assertEqual(len(result.candidate_potentials), 2)
        for candidate in result.candidate_potentials:
            self.assertFalse(candidate.available)
            self.assertEqual(
                candidate.unavailable_reason, "score_views_failed:RuntimeError:boom"
            )
            self.assertEqual(candidate.predicted_surface_gain, 0)
            self.assertEqual(candidate.predicted_free_unknown_gain, 0)
            self.assertEqual(candidate.predicted_total_gain, 0.0)
            self.assertEqual(candidate.frontier_ids, ())
            self.assertEqual(candidate.patch_ids, ())
        # The rest of the evidence must still be produced.
        self.assertEqual(len(result.aggregates), 7)
        self.assertTrue(result.surface_frontiers)
        self.assertGreater(
            result.aggregates["surface_frontier_voxels"].value, 0.0
        )


class AvailabilityAndDeterminismTest(unittest.TestCase):
    def test_empty_map_reports_unavailable_with_reasons(self) -> None:
        target_map = _new_map()
        result = compute(target_map=target_map, patch_index=_index(target_map))
        self.assertEqual(result.patches, {})
        self.assertEqual(result.surface_frontiers, ())
        self.assertEqual(result.unknown_frontiers, ())
        self.assertEqual(result.unexplored_view_directions, ())
        self.assertEqual(result.candidate_potentials, ())
        self.assertEqual(
            result.unavailable,
            (
                "fully_explored_patch_fraction",
                "undone_surface_fraction",
                "unexplored_direction_fraction",
            ),
        )
        for name in result.unavailable:
            metric = result.aggregates[name]
            self.assertEqual(metric.availability, Availability.UNAVAILABLE)
            self.assertEqual(metric.unavailable_reason, "no_surface_voxels")
            self.assertIsNone(metric.value)
        self.assertEqual(result.aggregates["surface_voxels"].value, 0.0)
        self.assertEqual(result.aggregates["free_voxels"].value, 0.0)

    def test_missing_direction_masks_are_unavailable_not_zero(self) -> None:
        target_map = _new_map()
        _mark_surface(target_map, [(18, 18, 18)], dirs=0, done=0)
        target_map._recount()
        index = _index(target_map)

        class _MapWithoutDirs:
            def __init__(self, inner: VoxelMap) -> None:
                self._inner = inner

            def __getattr__(self, name: str):
                if name == "dirs":
                    raise AttributeError("dirs missing")
                return getattr(self._inner, name)

        result = compute(target_map=_MapWithoutDirs(target_map), patch_index=index)
        patch_metrics = result.patches["p_6_6_6"]
        self.assertEqual(
            patch_metrics["unexplored_directions"].availability, Availability.UNAVAILABLE
        )
        self.assertEqual(
            patch_metrics["unexplored_directions"].unavailable_reason,
            "direction_mask_unavailable",
        )
        self.assertEqual(
            result.aggregates["unexplored_direction_fraction"].unavailable_reason,
            "direction_mask_unavailable",
        )
        self.assertEqual(
            result.aggregates["fully_explored_patch_fraction"].unavailable_reason,
            "direction_mask_unavailable",
        )
        self.assertEqual(result.unexplored_view_directions, ())

    def test_compute_is_deterministic(self) -> None:
        target_map, poses = _candidate_map()
        index = _index(target_map)
        first = compute(
            target_map=target_map,
            patch_index=index,
            candidate_poses_world_optical=poses,
            intrinsics=_intrinsics(),
        )
        second = compute(
            target_map=target_map,
            patch_index=index,
            candidate_poses_world_optical=poses,
            intrinsics=_intrinsics(),
        )
        self.assertEqual(first, second)
        self.assertEqual(
            [bin_.as_dict() for bin_ in first.surface_frontiers],
            [bin_.as_dict() for bin_ in second.surface_frontiers],
        )

    def test_two_point_seven_million_voxel_map_is_fast(self) -> None:
        target_map = VoxelMap(
            MapSpec(res=_RES, min_dirs=2, min_angle_deg=35.0),
            bounds=[(-2.5, -2.5, -4.0), (2.5, 2.5, 4.0)],
        )
        self.assertGreaterEqual(target_map.n, 2_500_000)
        dims = target_map.dims
        ny, nz = int(dims[1]), int(dims[2])
        grid = np.stack(
            np.meshgrid(
                np.arange(60, 85), np.arange(60, 85), np.arange(90, 123), indexing="ij"
            ),
            axis=-1,
        ).reshape(-1, 3)[:20_000]
        flat = (grid[:, 0] * ny + grid[:, 1]) * nz + grid[:, 2]
        target_map.state[flat] = SURFACE
        target_map.dirs[flat] = _FULL_DIRS
        target_map.done[flat[:10_000]] = 1
        rng = np.random.default_rng(7)
        free_flat = rng.choice(target_map.n, size=40_000, replace=False)
        free_flat = free_flat[target_map.state[free_flat] == 0][:10_000]
        target_map.state[free_flat] = FREE
        target_map._recount()
        index = _index(target_map)

        started = time.perf_counter()
        result = compute(target_map=target_map, patch_index=index)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0)
        self.assertTrue(result.patches)
        self.assertEqual(result.aggregates["surface_voxels"].value, 20_000.0)


class MotionBackendContractTest(unittest.TestCase):
    def test_dataclasses_plan_ids_and_serialisation(self) -> None:
        pose = np.eye(4)
        pose[:3, 3] = (0.2, 0.1, 0.5)
        goal = mb.CameraPoseGoal(
            pose_world_optical=pose.tolist(),
            target_patch_ids=("p_1_2_3",),
            candidate_id="cand_000",
            quality_goal={"min_incidence_deg": 60.0},
            map_version=3,
            metadata={"reason": "frontier"},
        )
        self.assertIsInstance(goal.pose_world_optical, tuple)
        self.assertEqual(goal.pose_world_optical[0][3], 0.2)

        feasibility = mb.PoseFeasibility(
            feasible=False,
            reason="ik_failed",
            ik_ok=False,
            clearance_m=None,
            work_distance_m=None,
            base_pose_world=None,
            detail={"joint_limit": "wrist_3"},
        )
        self.assertFalse(feasibility.feasible)
        self.assertIsNone(feasibility.clearance_m)

        timed = mb.TimedPose(t_s=0.0, q_rad=(0.0, 0.1))
        self.assertEqual(timed.q_rad, (0.0, 0.1))

        backend = mb.LegacyMotionBackend()
        plan = backend.plan(goal)
        self.assertEqual(plan.plan_id, "plan_0001")
        self.assertEqual(plan.trajectory, ())
        self.assertFalse(plan.feasibility.feasible)
        self.assertEqual(plan.feasibility.reason, "legacy_planner_not_wired")
        self.assertEqual(plan.metadata["planner_wired"], False)
        second = backend.plan(goal)
        self.assertEqual(second.plan_id, "plan_0002")

        payload = json.dumps(dataclasses.asdict(plan))
        self.assertIn("plan_0001", payload)
        self.assertEqual(dataclasses.asdict(goal)["map_version"], 3)
        with self.assertRaises(ValueError):
            mb.ExecutionResult(plan_id="plan_0001", status="succeeded")
        with self.assertRaises(ValueError):
            mb.CameraPoseGoal(pose_world_optical=np.eye(3).tolist())
        with self.assertRaises(TypeError):
            mb.LegacyMotionBackend(planner=object())
        with self.assertRaises(TypeError):
            mb.LegacyMotionBackend(simulator=object())

    def test_capabilities_flags(self) -> None:
        default = mb.LegacyMotionBackend().capabilities()
        self.assertEqual(default["backend"], "legacy_m2b4")
        self.assertFalse(default["planner_wired"])
        self.assertFalse(default["executor_wired"])
        self.assertFalse(default["supports_trajectories"])
        self.assertTrue(default["supports_base_replan"])
        self.assertEqual(
            mb.EXECUTION_STATUSES, ("ok", "failed", "aborted", "not_executed")
        )

        wired = mb.LegacyMotionBackend(
            simulator=mock.Mock(execute=mock.Mock()),
            planner=lambda goal: mb.PoseFeasibility(feasible=True),
            robot=object(),
        ).capabilities()
        self.assertTrue(wired["planner_wired"])
        self.assertTrue(wired["executor_wired"])
        self.assertTrue(wired["robot_wired"])

    def test_execute_without_simulator_is_not_executed(self) -> None:
        goal = _goal()
        backend = mb.LegacyMotionBackend(
            planner=lambda goal: mb.PoseFeasibility(feasible=True)
        )
        result = backend.execute(backend.plan(goal))
        self.assertEqual(result.status, "not_executed")
        self.assertEqual(result.detail, {"reason": "no_simulator"})
        self.assertIsNone(result.reached_camera_pose_world_optical)
        self.assertIsNone(result.position_error_m)

    def test_execute_ok_maps_status_and_reached_pose(self) -> None:
        goal = _goal()
        fake = _FakeSimulator()
        backend = mb.LegacyMotionBackend(
            simulator=fake,
            planner=lambda goal: mb.PoseFeasibility(feasible=True, ik_ok=True),
        )
        plan = backend.plan(goal)
        result = backend.execute(plan)
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(fake.calls), 1)
        action = fake.calls[0]
        self.assertIs(action.action_type, ActionType.MOVE_TO_VIEW)
        target = action.target_camera_pose_world
        self.assertEqual(target.from_frame, "camera_optical")
        self.assertEqual(target.to_frame, "world")
        np.testing.assert_allclose(
            target.matrix(), np.asarray(goal.pose_world_optical, dtype=np.float64)
        )
        self.assertIsNotNone(result.reached_camera_pose_world_optical)
        np.testing.assert_allclose(
            np.asarray(result.reached_camera_pose_world_optical, dtype=np.float64),
            np.asarray(goal.pose_world_optical, dtype=np.float64),
        )
        self.assertAlmostEqual(result.position_error_m, 0.0, places=12)
        self.assertEqual(result.detail["execution_status"], "OK")

    def test_execute_non_ok_statuses_never_promote_to_ok(self) -> None:
        goal = _goal()
        for legacy_status, expected in (
            ("FAILED", "failed"),
            ("INVALID_OBSERVATION", "failed"),
            ("TIMEOUT", "failed"),
        ):
            with self.subTest(legacy_status=legacy_status):
                fake = _FakeSimulator(
                    status=legacy_status, failure_reason="ik_drift"
                )
                backend = mb.LegacyMotionBackend(
                    simulator=fake,
                    planner=lambda goal: mb.PoseFeasibility(feasible=True),
                )
                result = backend.execute(backend.plan(goal))
                self.assertEqual(result.status, expected)
                self.assertEqual(result.detail["failure_reason"], "ik_drift")
                self.assertEqual(result.detail["execution_status"], legacy_status)

    def test_non_feasible_plan_is_aborted_before_the_simulator(self) -> None:
        goal = _goal()
        fake = _FakeSimulator()
        backend = mb.LegacyMotionBackend(
            simulator=fake,
            planner=lambda goal: mb.PoseFeasibility(feasible=False, reason="ik_failed"),
        )
        plan = backend.plan(goal)
        self.assertFalse(plan.feasibility.feasible)
        result = backend.execute(plan)
        self.assertEqual(result.status, "aborted")
        self.assertEqual(result.detail, {"reason": "ik_failed"})
        self.assertEqual(fake.calls, [])

    def test_no_isaac_import(self) -> None:
        source = Path(mb.__file__).read_text(encoding="utf-8")
        for forbidden in ("import isaacsim", "from isaacsim", "import omni"):
            self.assertNotIn(forbidden, source)
        self.assertNotIn("isaacsim", sys.modules)

        code = (
            "import sys; import agent_harness.motion_backend; "
            "bad = sorted(m for m in sys.modules if 'isaacsim' in m or m == 'omni'); "
            "assert not bad, bad; print('fresh-import-ok')"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("fresh-import-ok", completed.stdout)


def _goal() -> mb.CameraPoseGoal:
    pose = np.eye(4)
    pose[:3, 3] = (0.1, -0.05, 0.45)
    return mb.CameraPoseGoal(pose_world_optical=pose.tolist())


class _FakeSimulator:
    """Minimal M2-B4 executor: records actions and echoes a planned result."""

    def __init__(self, *, status: str = "OK", failure_reason: str | None = None) -> None:
        self.calls: list = []
        self._status = status
        self._failure_reason = failure_reason

    def execute(self, action):
        self.calls.append(action)
        return ActionResult(
            action_id=action.action_id,
            execution_status=self._status,
            actual_camera_pose=action.target_camera_pose_world,
            observation_valid=self._status == "OK",
            failure_reason=self._failure_reason,
            detail={"steps": 3},
        )


if __name__ == "__main__":
    unittest.main()
