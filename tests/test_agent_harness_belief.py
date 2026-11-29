"""Tests for the M3-1 belief map and its region grids (no Isaac Sim required).

The belief map must reproduce, with its own projection code, exactly the
surface-voxel set that :class:`m2b.mapping.VoxelMap` writes, accumulate
per-voxel evidence the map itself does not store, derive region status from
that evidence, and round-trip through an explicit snapshot.  Ground truth never
appears here: every input is a synthetic depth image plus a camera pose.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.belief import BeliefMap
from agent_harness.contracts import RegionStatus
from agent_harness.regions import (
    GENERIC_CELL_M,
    GENERIC_MAX_BINS,
    region_grid_for_profile,
)
from m2b.mapping import SURFACE, MapSpec, VoxelMap
from m2b.mapping.target_env import CLASS_TARGET, TargetEnvMap
from m2b.platform.observation import (
    CameraPoseTriplet,
    ObservationBundle,
    RobotState,
    SensorFrame,
)
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics

WIDTH, HEIGHT = 64, 48
FX = FY = 80.0
CX = (WIDTH - 1) / 2.0
CY = (HEIGHT - 1) / 2.0
RES = 0.04
SPEC = MapSpec(res=RES, min_dirs=2, min_angle_deg=35.0, pad=0.2)
BOUNDS = np.array([[-0.6, -0.6, 2.4], [0.6, 0.6, 3.6]], dtype=np.float64)
INTRINSICS = CameraIntrinsics(width=WIDTH, height=HEIGHT, fx=FX, fy=FY, cx=CX, cy=CY)

N_DIRECTIONS = 26
FUSELAGE_REGIONS = 48


# --------------------------------------------------------------------- helpers
def _pose(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Transform:
    return Transform.from_translation((x, y, z), "camera_optical", "world")


def _depth(value: float = 3.0) -> np.ndarray:
    return np.full((HEIGHT, WIDTH), float(value), dtype=np.float64)


def _mask(*, left_half_only: bool = False) -> np.ndarray:
    mask = np.ones((HEIGHT, WIDTH), dtype=bool)
    if left_half_only:
        mask[:, WIDTH // 2:] = False
    return mask


def _labels() -> np.ndarray:
    return np.full((HEIGHT, WIDTH), CLASS_TARGET, dtype=np.int32)


def _observation(
    *,
    depth: np.ndarray | None = None,
    pose: Transform | None = None,
    mask: np.ndarray | None = None,
    valid: bool = True,
    reason: str | None = None,
    frame_id: int = 1,
) -> ObservationBundle:
    depth_array = _depth() if depth is None else np.asarray(depth, dtype=np.float64)
    camera_pose = _pose() if pose is None else pose
    target_mask = None if mask is None else np.asarray(mask, dtype=bool)
    sensor = SensorFrame(
        simulation_frame_id=int(frame_id),
        timestamp=float(frame_id),
        rgb=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
        depth=depth_array,
        intrinsics=INTRINSICS,
        poses=CameraPoseTriplet(planned=camera_pose, actual=camera_pose, mapping=camera_pose),
        target_mask=target_mask,
        target_mask_source="oracle_semantic" if target_mask is not None else "none",
        depth_valid_pixels=int(np.count_nonzero(np.isfinite(depth_array) & (depth_array > 0.0))),
        target_valid_pixels=0 if target_mask is None else int(np.count_nonzero(target_mask)),
        observation_valid=bool(valid),
        invalid_reason=reason,
    )
    robot = RobotState(
        base_pose=camera_pose,
        camera_pose=camera_pose,
        joint_positions_rad=np.zeros(6, dtype=np.float64),
    )
    return ObservationBundle(
        episode_id="belief_test",
        sensor=sensor,
        robot=robot,
        camera_pose=camera_pose,
    )


def _make_env() -> TargetEnvMap:
    return TargetEnvMap(SPEC, BOUNDS)


def _new_belief(env: TargetEnvMap, profile: str = "fuselage") -> BeliefMap:
    return BeliefMap(
        target_env=env,
        region_grid=region_grid_for_profile(profile),
        map_version=0,
    )


def _fuse(env: TargetEnvMap, depth: np.ndarray, pose: Transform) -> dict:
    """Fuse a frame the way the simulator does, before the belief sees it."""
    return env.update(np.asarray(depth, dtype=np.float64), _labels(), pose.matrix(), INTRINSICS.K)


def _update(
    belief: BeliefMap,
    *,
    step: int,
    obs_id: str | None = None,
    depth: np.ndarray | None = None,
    pose: Transform | None = None,
    mask: np.ndarray | None = None,
    valid: bool = True,
    reason: str | None = None,
):
    observation_id = f"obs_{step + 1:06d}" if obs_id is None else obs_id
    observation = _observation(
        depth=depth,
        pose=pose,
        mask=mask,
        valid=valid,
        reason=reason,
        frame_id=step + 1,
    )
    return belief.update_from_observation(
        observation,
        decision_step=step,
        observation_id=observation_id,
        map_version_before=step,
    )


class TestHitSetConsistency(unittest.TestCase):
    """Test A: the belief hit set equals ``VoxelMap.update()``'s new surface."""

    def test_single_frame_matches_voxel_map_delta(self) -> None:
        depth = _depth(3.0)
        pose = _pose()
        reference = VoxelMap(SPEC, BOUNDS)
        delta = reference.update(depth, pose.matrix(), INTRINSICS.K)
        self.assertGreater(int(delta["n_surface_new"]), 0)

        env = _make_env()
        belief = _new_belief(env)
        result = _update(belief, step=0, depth=depth, pose=pose)

        self.assertTrue(result.accepted)
        self.assertEqual(result.new_surface_voxels, int(delta["n_surface_new"]))
        # An empty belief record: every hit voxel is new.
        self.assertEqual(result.hit_voxels, int(delta["n_surface_new"]))
        self.assertEqual(result.observed_surface_voxels, 0)
        self.assertEqual(result.new_free_voxels, int(reference.n_free))
        self.assertEqual(result.map_version, 1)
        self.assertEqual(result.reason, None)

    def test_second_frame_matches_cumulative_deltas(self) -> None:
        frames = (_depth(3.0), _depth(2.5), _depth(2.5))
        reference = VoxelMap(SPEC, BOUNDS)
        env = _make_env()
        belief = _new_belief(env)
        new_counts: list[int] = []

        for step, depth in enumerate(frames):
            delta = reference.update(depth, _pose().matrix(), INTRINSICS.K)
            _fuse(env, depth, _pose())
            result = _update(belief, step=step, depth=depth, pose=_pose())
            self.assertTrue(result.accepted)
            self.assertEqual(result.new_surface_voxels, int(delta["n_surface_new"]))
            self.assertEqual(result.map_version, step + 1)
            new_counts.append(result.new_surface_voxels)

        self.assertGreater(new_counts[0], 0)
        self.assertGreater(new_counts[1], 0)  # a different depth plane is new surface
        self.assertEqual(new_counts[2], 0)  # identical re-observation adds nothing
        self.assertEqual(int(reference.n_surface), belief.get_map_summary().n_surface)
        self.assertEqual(int(reference.n_done), belief.get_map_summary().n_done)

    def test_target_mask_limits_the_hit_set(self) -> None:
        depth = _depth(3.0)
        mask = _mask(left_half_only=True)
        pose = _pose()
        reference = VoxelMap(SPEC, BOUNDS)
        delta = reference.update(np.where(mask, depth, np.inf), pose.matrix(), INTRINSICS.K)
        self.assertGreater(int(delta["n_surface_new"]), 0)

        env = _make_env()
        belief = _new_belief(env)
        result = _update(belief, step=0, depth=depth, pose=pose, mask=mask)

        self.assertTrue(result.accepted)
        self.assertEqual(result.new_surface_voxels, int(delta["n_surface_new"]))
        self.assertEqual(result.hit_voxels, int(delta["n_surface_new"]))
        full = _update(_new_belief(_make_env()), step=0, depth=depth, pose=pose)
        self.assertLess(result.hit_voxels, full.hit_voxels)


class TestPerVoxelEvidence(unittest.TestCase):
    """Test B: per-voxel counts/steps/ids accumulate; invalid frames do not."""

    def test_counts_and_steps_accumulate(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        depth = _depth(3.0)
        pose = _pose()

        _fuse(env, depth, pose)
        first = _update(belief, step=0, depth=depth, pose=pose)
        self.assertGreater(first.hit_voxels, 0)
        _fuse(env, depth, pose)
        second = _update(belief, step=1, depth=depth, pose=pose)

        self.assertEqual(second.hit_voxels, first.hit_voxels)
        self.assertEqual(second.new_surface_voxels, 0)
        self.assertEqual(second.observed_surface_voxels, second.hit_voxels)

        hit = np.flatnonzero(belief._obs_count > 0)
        self.assertEqual(hit.size, first.hit_voxels)
        np.testing.assert_array_equal(belief._obs_count[hit], 2)
        np.testing.assert_array_equal(belief._first_step[hit], 0)
        np.testing.assert_array_equal(belief._last_step[hit], 1)
        np.testing.assert_array_equal(belief._first_obs[hit], 0)
        np.testing.assert_array_equal(belief._last_obs[hit], 1)

        history = belief.get_observation_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["observation_id"], "obs_000001")
        self.assertEqual(history[0]["new_surface_voxels"], first.hit_voxels)
        self.assertEqual(history[1]["observation_id"], "obs_000002")
        self.assertEqual(history[1]["observed_surface_voxels"], first.hit_voxels)

    def test_invalid_frames_do_not_touch_memory(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        depth = _depth(3.0)
        pose = _pose()
        _fuse(env, depth, pose)
        accepted = _update(belief, step=0, depth=depth, pose=pose)
        self.assertTrue(accepted.accepted)
        counts_before = belief._obs_count.copy()

        rejected = _update(
            belief,
            step=1,
            depth=depth,
            pose=pose,
            valid=False,
            reason="target_pixels_below_1000",
        )
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "observation_invalid: target_pixels_below_1000")
        self.assertEqual(rejected.map_version, 1)
        self.assertEqual(rejected.hit_voxels, 0)
        self.assertEqual(rejected.new_surface_voxels, 0)
        self.assertEqual(belief.map_version, 1)
        np.testing.assert_array_equal(belief._obs_count, counts_before)

        blank = _update(belief, step=2, depth=np.zeros((HEIGHT, WIDTH)), pose=pose)
        self.assertFalse(blank.accepted)
        self.assertEqual(blank.reason, "observation_invalid: no_valid_depth")
        np.testing.assert_array_equal(belief._obs_count, counts_before)

        history = belief.get_observation_history()
        self.assertEqual(len(history), 3)
        self.assertFalse(history[1]["accepted"])
        self.assertFalse(history[2]["accepted"])
        self.assertEqual(history[1]["reason"], "observation_invalid: target_pixels_below_1000")

    def test_rejected_first_frame_leaves_grid_unfrozen(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        result = _update(belief, step=0, valid=False, reason="no_valid_depth")
        self.assertFalse(result.accepted)
        self.assertEqual(result.map_version, 0)
        self.assertEqual(belief.map_version, 0)
        self.assertFalse(belief.region_grid.frozen)
        self.assertEqual(belief.get_region_summaries(), ())
        self.assertEqual(belief.get_unknown_regions(), ())
        self.assertEqual(belief.get_unresolved_regions(), ())
        self.assertEqual(belief.n_estimates, 0)
        summary = belief.get_map_summary()
        self.assertEqual(summary.region_count, 0)
        self.assertEqual(summary.n_surface, 0)


class TestRegionGridBasics(unittest.TestCase):
    """Test C (unit part): freeze/assign/bounds semantics, both profiles."""

    def test_unfrozen_grid_is_inert(self) -> None:
        grid = region_grid_for_profile("fuselage")
        self.assertFalse(grid.frozen)
        self.assertEqual(grid.region_ids(), ())
        self.assertEqual(len(grid), 0)
        with self.assertRaises(RuntimeError):
            grid.assign(np.zeros((2, 3)))
        with self.assertRaises(RuntimeError):
            grid.bounds(0)

    def test_freeze_is_idempotent_only_for_the_same_box(self) -> None:
        grid = region_grid_for_profile("fuselage")
        lo = np.array([-0.5, -0.5, 2.5])
        hi = np.array([0.5, 0.5, 3.5])
        grid.freeze(lo, hi)
        self.assertTrue(grid.frozen)
        ids = grid.region_ids()
        self.assertEqual(len(ids), FUSELAGE_REGIONS)
        self.assertEqual(len(set(ids)), FUSELAGE_REGIONS)
        grid.freeze(lo.copy(), hi.copy())
        self.assertEqual(grid.region_ids(), ids)
        with self.assertRaises(ValueError):
            grid.freeze(lo, hi + 0.01)
        with self.assertRaises(ValueError):
            region_grid_for_profile("no_such_profile")
        self.assertEqual(region_grid_for_profile("default").profile, "fuselage")
        self.assertEqual(region_grid_for_profile("generic").profile, "generic")

    def test_fuselage_assignment_and_bounds(self) -> None:
        grid = region_grid_for_profile("fuselage")
        grid.freeze([-0.5, -0.5, 2.5], [0.5, 0.5, 3.5])
        ids = grid.region_ids()
        self.assertEqual(ids[0], "fus_x0_yp")
        points = np.array(
            [
                [0.0, 0.0, 3.0],   # exactly on the +Y axis, but at the centre: theta=0
                [0.0, 0.4, 3.0],   # +Y sector
                [0.0, 0.0, 3.2],   # +Z sector
                [0.0, 0.0, 2.8],   # -Z sector
                [0.0, -0.4, 3.0],  # -Y sector
            ]
        )
        indices = grid.assign(points)
        self.assertEqual(
            [ids[int(index)] for index in indices],
            ["fus_x3_yp", "fus_x3_yp", "fus_x3_zp", "fus_x3_zn", "fus_x3_yn"],
        )
        for index in range(len(ids)):
            lo, hi = grid.bounds(index)
            self.assertEqual(len(lo), 3)
            self.assertEqual(len(hi), 3)
            self.assertTrue(all(hi[axis] >= lo[axis] for axis in range(3)))
        with self.assertRaises(IndexError):
            grid.bounds(-1)
        with self.assertRaises(IndexError):
            grid.bounds(len(ids))

    def test_generic_assignment_and_bounds(self) -> None:
        grid = region_grid_for_profile("generic")
        lo = np.array([-1.0, -0.5, 2.0])
        hi = np.array([0.5, 0.5, 2.6])
        grid.freeze(lo, hi)
        ids = grid.region_ids()
        extent = hi - lo
        bins = np.clip(
            np.ceil(extent / GENERIC_CELL_M).astype(np.int64), 1, GENERIC_MAX_BINS
        )
        self.assertEqual(len(ids), int(bins[0] * bins[1] * bins[2]))
        for index in (0, len(ids) // 3, len(ids) // 2, len(ids) - 1):
            region_lo, region_hi = grid.bounds(index)
            centre = 0.5 * (np.asarray(region_lo) + np.asarray(region_hi))
            self.assertEqual(int(grid.assign(centre[None, :])[0]), index)
        outside = grid.assign(np.array([[99.0, 99.0, 99.0], [-99.0, -99.0, -99.0]]))
        self.assertEqual(int(outside[0]), len(ids) - 1)
        self.assertEqual(int(outside[1]), 0)


class TestBeliefRegions(unittest.TestCase):
    """Test C (integration): freeze from observed surface, status transitions."""

    def test_grid_freezes_from_observed_surface_bbox(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        depth = _depth(3.0)
        pose = _pose()
        _fuse(env, depth, pose)
        _update(belief, step=0, depth=depth, pose=pose)

        grid = belief.region_grid
        self.assertTrue(grid.frozen)
        surface = env.target.surface_points()
        expected_lo = surface.min(axis=0)
        expected_hi = surface.max(axis=0)
        for axis in range(3):
            if expected_hi[axis] - expected_lo[axis] < RES:
                centre = 0.5 * (expected_lo[axis] + expected_hi[axis])
                expected_lo[axis] = centre - 0.5 * RES
                expected_hi[axis] = centre + 0.5 * RES
        np.testing.assert_allclose(grid.lo, expected_lo, atol=1e-9)
        np.testing.assert_allclose(grid.hi, expected_hi, atol=1e-9)
        self.assertAlmostEqual(float(grid.hi[2] - grid.lo[2]), RES, places=9)
        # The bbox is the observed surface, not the map's configured bounds.
        self.assertGreater(float(grid.lo[0]), float(env.target.lo[0]) + 1e-6)
        self.assertLess(float(grid.hi[0]), float(env.target.hi[0]) - 1e-6)
        self.assertEqual(len(grid.region_ids()), FUSELAGE_REGIONS)

        indices = grid.assign(surface)
        for point, index in zip(surface, indices):
            region_lo, region_hi = grid.bounds(int(index))
            for axis in range(3):
                self.assertLessEqual(region_lo[axis] - 1e-9, point[axis])
                self.assertLessEqual(point[axis], region_hi[axis] + 1e-9)

    def test_unresolved_then_observed_and_unknown_regions(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        depth = _depth(3.0)
        pose = _pose()
        _fuse(env, depth, pose)
        _update(belief, step=0, depth=depth, pose=pose)

        grid = belief.region_grid
        ids = grid.region_ids()
        summaries = belief.get_region_summaries()
        self.assertEqual(len(summaries), FUSELAGE_REGIONS)
        populated = [region for region in summaries if region.observed_surface_count > 0]
        unresolved = belief.get_unresolved_regions()
        unknown = belief.get_unknown_regions()
        self.assertEqual(len(populated), 12)  # 6 X bands x {+Y, -Y}; stencil is a plane
        self.assertEqual(len(unresolved), 12)
        self.assertEqual(len(unknown), 36)
        self.assertEqual(len(unresolved) + len(unknown), FUSELAGE_REGIONS)

        for region in unresolved:
            self.assertIs(region.status, RegionStatus.UNRESOLVED)
            self.assertGreater(region.observed_surface_count, 0)
            self.assertEqual(region.done_surface_count, 0)
            self.assertEqual(region.frontier_voxel_count, region.observed_surface_count)
            self.assertEqual(region.observation_count, 1)
            self.assertEqual(region.first_observed_step, 0)
            self.assertEqual(region.last_observed_step, 0)
            self.assertIsNone(region.confidence)
            self.assertIsNone(region.confidence_basis)
            # One frame, one ray per voxel, all of them nearly axial -> one bit.
            self.assertAlmostEqual(region.angular_diversity, 1.0 / N_DIRECTIONS, places=12)

        for region in unknown:
            self.assertIs(region.status, RegionStatus.UNKNOWN)
            self.assertEqual(region.observed_surface_count, 0)
            self.assertEqual(region.observation_count, 0)
            self.assertIsNone(region.angular_diversity)
            self.assertIsNone(region.first_observed_step)
            self.assertIsNone(region.last_observed_step)
            self.assertEqual(region.frontier_voxel_count, 0)
            self.assertEqual(belief.get_observation_history(region.region_id), ())

        with self.assertRaises(KeyError):
            belief.get_region_summary("no_such_region")
        with self.assertRaises(KeyError):
            belief.get_observation_history("no_such_region")

        # Make one region's surface voxels "done" the way VoxelMap does (two
        # directions, min_dirs=2) and re-observe, so the cached summaries are
        # rebuilt from real map data + belief history.
        surface_flat = np.flatnonzero(env.target.state == SURFACE)
        region_of_voxel = grid.assign(belief._centres(surface_flat))
        counts = np.bincount(region_of_voxel, minlength=FUSELAGE_REGIONS)
        target_index = int(np.argmax(counts))
        voxels = surface_flat[region_of_voxel == target_index]
        self.assertGreater(voxels.size, 0)
        used_bits = int(np.bitwise_or.reduce(env.target.dirs[surface_flat]))
        spare_bits = [bit for bit in range(N_DIRECTIONS) if not (used_bits >> bit) & 1]
        self.assertGreaterEqual(len(spare_bits), 2)
        fabricated = (1 << spare_bits[0]) | (1 << spare_bits[1])
        region_or_before = int(np.bitwise_or.reduce(np.asarray(env.target.dirs[voxels], dtype=np.uint32)))
        env.target.dirs[voxels] |= np.uint32(fabricated)
        env.target.done[voxels] = 1
        env.target._recount()
        expected_angular = float(bin(region_or_before | fabricated).count("1")) / N_DIRECTIONS

        _fuse(env, depth, pose)
        second = _update(belief, step=1, depth=depth, pose=pose)
        self.assertTrue(second.accepted)
        observed = belief.get_region_summary(ids[target_index])
        self.assertIs(observed.status, RegionStatus.OBSERVED)
        self.assertEqual(observed.done_surface_count, observed.observed_surface_count)
        self.assertEqual(observed.frontier_voxel_count, 0)
        self.assertEqual(observed.observation_count, 2)
        self.assertEqual(observed.first_observed_step, 0)
        self.assertEqual(observed.last_observed_step, 1)
        self.assertAlmostEqual(observed.angular_diversity, expected_angular, places=12)
        self.assertEqual(len(belief.get_unknown_regions()), 36)
        self.assertEqual(len(belief.get_unresolved_regions()), 11)

    def test_generic_profile_from_belief(self) -> None:
        env = _make_env()
        belief = _new_belief(env, profile="generic")
        depth = _depth(3.0)
        pose = _pose()
        _fuse(env, depth, pose)
        _update(belief, step=0, depth=depth, pose=pose)
        self.assertTrue(belief.region_grid.frozen)
        self.assertTrue(belief.region_grid.region_ids())
        summaries = belief.get_region_summaries()
        populated = [region for region in summaries if region.observed_surface_count > 0]
        self.assertTrue(populated)
        self.assertEqual(len(belief.get_unknown_regions()), len(summaries) - len(populated))
        self.assertLessEqual(len(summaries), GENERIC_MAX_BINS ** 3)
        for region in populated:
            self.assertIn(region.status, (RegionStatus.UNRESOLVED, RegionStatus.OBSERVED))
            self.assertGreater(region.angular_diversity, 0.0)
        self.assertEqual(belief.get_map_summary().region_count, len(summaries))


class TestVersionAndSummary(unittest.TestCase):
    """Test D: map_version semantics and summary self-consistency."""

    def test_summary_matches_authoritative_map(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        depth = _depth(3.0)
        pose = _pose()
        _fuse(env, depth, pose)
        _update(belief, step=0, depth=depth, pose=pose)

        target = env.target
        summary = belief.get_map_summary()
        self.assertEqual(summary.map_version, 1)
        self.assertEqual(summary.n_voxels, int(target.n))
        self.assertEqual(summary.n_surface, int(target.n_surface))
        self.assertEqual(summary.n_free, int(target.n_free))
        self.assertEqual(summary.n_done, int(target.n_done))
        self.assertEqual(
            summary.n_unknown, int(target.n) - int(target.n_surface) - int(target.n_free)
        )
        self.assertEqual(summary.n_surface + summary.n_free + summary.n_unknown, summary.n_voxels)
        self.assertEqual(summary.n_frontier, summary.n_surface - summary.n_done)
        self.assertEqual(summary.dims, tuple(int(value) for value in target.dims))
        self.assertEqual(summary.n_frames, int(target.n_frames))
        self.assertAlmostEqual(summary.res_m, float(target.res))
        np.testing.assert_allclose(summary.bounds_lo, np.asarray(target.lo).reshape(-1))
        np.testing.assert_allclose(summary.bounds_hi, np.asarray(target.hi).reshape(-1))
        self.assertAlmostEqual(summary.est_coverage, float(target.estimated_coverage()))
        self.assertEqual(summary.region_count, FUSELAGE_REGIONS)
        self.assertEqual(summary.unresolved_region_count, 12)
        self.assertEqual(summary.unknown_region_count, 36)
        self.assertEqual(
            summary.unresolved_region_count + summary.unknown_region_count,
            summary.region_count,
        )
        json.dumps(summary.as_dict())
        json.dumps(belief.as_dict())

    def test_zero_hit_valid_frame_still_bumps_the_version(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        depth = _depth(3.0)
        _fuse(env, depth, _pose())
        first = _update(belief, step=0, depth=depth, pose=_pose())
        self.assertTrue(first.accepted)
        summary_before = belief.get_map_summary()

        far = _pose(x=50.0)
        _fuse(env, depth, far)
        result = _update(belief, step=1, depth=depth, pose=far)

        self.assertTrue(result.accepted)
        self.assertIsNone(result.reason)
        self.assertEqual(result.hit_voxels, 0)
        self.assertEqual(result.new_surface_voxels, 0)
        self.assertEqual(result.observed_surface_voxels, 0)
        self.assertEqual(result.map_version, 2)
        self.assertEqual(belief.map_version, 2)
        self.assertEqual(belief.get_map_summary().n_surface, summary_before.n_surface)
        self.assertEqual(len(belief.get_observation_history()), 2)

    def test_rejected_frame_keeps_the_caller_version(self) -> None:
        env = _make_env()
        belief = _new_belief(env)
        result = belief.update_from_observation(
            _observation(valid=False, reason="sensor_reported_invalid"),
            decision_step=0,
            observation_id="obs_000001",
            map_version_before=7,
            map_deltas={"sim_map_revision": 11, "sim_map_revision_before": 10},
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.map_version, 7)
        self.assertEqual(result.reason, "observation_invalid: sensor_reported_invalid")
        self.assertEqual(belief.map_version, 0)
        history = belief.get_observation_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["map_version_before"], 7)
        self.assertEqual(history[0]["map_version_after"], 7)
        self.assertEqual(
            history[0]["sim_map_deltas"], {"sim_map_revision": 11, "sim_map_revision_before": 10}
        )


class TestSnapshotRoundTrip(unittest.TestCase):
    """Test E: export/restore reproduces map, memory, grid and version."""

    def _build_episode(self) -> tuple[TargetEnvMap, BeliefMap]:
        env = _make_env()
        belief = _new_belief(env)
        for step, depth in enumerate((_depth(3.0), _depth(2.5))):
            _fuse(env, depth, _pose())
            result = _update(belief, step=step, depth=depth, pose=_pose())
            self.assertTrue(result.accepted)
        self.assertEqual(belief.map_version, 2)
        return env, belief

    def test_round_trip_restores_map_and_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env, belief = self._build_episode()
            path = belief.export_snapshot(Path(tmp) / "map_v000002")
            self.assertTrue((Path(path) / "belief_snapshot.json").is_file())
            self.assertTrue((Path(path) / "belief_voxels.npz").is_file())

            env2 = _make_env()
            belief2 = _new_belief(env2)
            version = belief2.restore_snapshot(path)

            self.assertEqual(version, 2)
            self.assertEqual(belief2.map_version, 2)
            np.testing.assert_array_equal(env2.target.state, env.target.state)
            np.testing.assert_array_equal(env2.target.dirs, env.target.dirs)
            np.testing.assert_array_equal(env2.target.done, env.target.done)
            self.assertEqual(env2.target.n_surface, env.target.n_surface)
            self.assertEqual(env2.target.n_done, env.target.n_done)
            self.assertEqual(env2.target.n_free, env.target.n_free)
            self.assertEqual(env2.target.n_frames, env.target.n_frames)

            for name in ("_obs_count", "_first_step", "_last_step", "_first_obs", "_last_obs", "_free_seen"):
                np.testing.assert_array_equal(getattr(belief2, name), getattr(belief, name))
            self.assertEqual(belief2.get_observation_history(), belief.get_observation_history())
            self.assertEqual(belief2.region_grid.region_ids(), belief.region_grid.region_ids())
            np.testing.assert_allclose(belief2.region_grid.lo, belief.region_grid.lo)
            np.testing.assert_allclose(belief2.region_grid.hi, belief.region_grid.hi)
            self.assertEqual(
                [region.as_dict() for region in belief2.get_region_summaries()],
                [region.as_dict() for region in belief.get_region_summaries()],
            )
            self.assertEqual(belief2.get_map_summary().as_dict(), belief.get_map_summary().as_dict())

            # Resume: the restored memory keeps counting.
            depth = _depth(3.0)
            probe_belief = _new_belief(_make_env())
            _update(probe_belief, step=0, depth=depth, pose=_pose())
            frame_hit = np.flatnonzero(probe_belief._obs_count > 0)
            self.assertGreater(frame_hit.size, 0)
            _fuse(env2, depth, _pose())
            resumed = _update(belief2, step=2, depth=depth, pose=_pose())
            self.assertTrue(resumed.accepted)
            self.assertEqual(resumed.map_version, 3)
            np.testing.assert_array_equal(
                belief2._obs_count[frame_hit], belief._obs_count[frame_hit] + 1
            )
            np.testing.assert_array_equal(belief2._last_step[frame_hit], 2)
            np.testing.assert_array_equal(
                belief2._first_step[frame_hit], belief._first_step[frame_hit]
            )
            self.assertEqual(belief2.get_observation_history()[-1]["observation_id"], "obs_000003")

    def test_export_creates_the_directory_and_json_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _env, belief = self._build_episode()
            target_dir = Path(tmp) / "nested" / "map_v000002"
            path = belief.export_snapshot(target_dir)
            self.assertEqual(Path(path), target_dir)
            metadata = json.loads((target_dir / "belief_snapshot.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["snapshot_schema"], "m3-1-belief-snapshot.1")
            self.assertEqual(metadata["map_version"], 2)
            self.assertEqual(metadata["region_profile"], "fuselage")
            self.assertEqual(metadata["n_voxels"], int(_env.target.n))
            self.assertEqual(metadata["dims"], list(_env.target.dims))
            self.assertEqual(metadata["region_grid"]["region_ids"], list(belief.region_grid.region_ids()))
            self.assertEqual(len(metadata["history"]), 2)
            self.assertEqual(metadata["array_keys"], sorted(metadata["array_keys"]))
            self.assertEqual(json.loads(json.dumps(metadata)), metadata)

    def test_fingerprint_mismatch_is_refused_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _env, belief = self._build_episode()
            path = belief.export_snapshot(Path(tmp) / "map_v000002")
            shifted = TargetEnvMap(SPEC, BOUNDS + np.array([[RES, 0.0, 0.0], [RES, 0.0, 0.0]]))
            wrong = _new_belief(shifted)
            with self.assertRaises(ValueError) as caught:
                wrong.restore_snapshot(path)
            self.assertIn("bounds_lo", str(caught.exception))
            self.assertEqual(wrong.map_version, 0)
            self.assertEqual(np.count_nonzero(shifted.target.state), 0)
            self.assertFalse(wrong.region_grid.frozen)
            self.assertEqual(wrong.get_observation_history(), ())

    def test_corrupt_counters_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _env, belief = self._build_episode()
            path = Path(belief.export_snapshot(Path(tmp) / "map_v000002"))
            meta_path = path / "belief_snapshot.json"
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            payload["n_free"] += 1
            meta_path.write_text(json.dumps(payload), encoding="utf-8")

            fresh_env = _make_env()
            wrong = _new_belief(fresh_env)
            with self.assertRaises(ValueError) as caught:
                wrong.restore_snapshot(path)
            self.assertIn("counter", str(caught.exception))
            self.assertEqual(np.count_nonzero(fresh_env.target.state), 0)
            self.assertEqual(wrong.map_version, 0)

    def test_wrong_profile_and_missing_snapshot_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _env, belief = self._build_episode()
            path = belief.export_snapshot(Path(tmp) / "map_v000002")
            generic = _new_belief(_make_env(), profile="generic")
            with self.assertRaises(ValueError) as caught:
                generic.restore_snapshot(path)
            self.assertIn("region profile", str(caught.exception))
            missing = _new_belief(_make_env())
            with self.assertRaises(FileNotFoundError):
                missing.restore_snapshot(Path(tmp) / "missing_snapshot")

    def test_restore_accepts_json_and_npz_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _env, belief = self._build_episode()
            path = Path(belief.export_snapshot(Path(tmp) / "map_v000002"))
            for snapshot_path in (path / "belief_snapshot.json", path / "belief_voxels.npz"):
                fresh = _new_belief(_make_env())
                self.assertEqual(fresh.restore_snapshot(snapshot_path), 2)
                self.assertEqual(
                    fresh.get_observation_history(), belief.get_observation_history()
                )


if __name__ == "__main__":
    unittest.main()
