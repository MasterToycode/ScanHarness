"""Planning-side keep-out for the chassis shoulder column and the arm links.

Two 2026-11-30 incidents on the aircraft_full scene drove this file:

* a stand under a low overhang put the chassis shoulder 9 cm *inside* the wing
  at 1.91 cm of shoulder-centre clearance -- the XY clearance push never looks
  above the deck, and the camera-only safety filter never looks at the shoulder;
* the same run's forearm crossed the wing surface (verified offline against the
  GT mesh: 0.7 mm from the axis), which no joint-origin check can see because
  both endpoints were 13-30 cm clear.

So the chassis stand gets a 3D shoulder-column test and the planner gets a
whole-arm capsule test.  Both are object-agnostic: only observed voxels and
observer constants enter.  These tests pin the predicates, the pool plumbing and
the planner veto, including the "skip, never change the verdict" fallback.
"""

from __future__ import annotations

import types
import unittest
from unittest import mock

import numpy as np

from agent_harness.candidates import (
    CandidateGenerationConfig,
    GlobalCandidateProvider,
    _column_blocked_by_surface,
)
from agent_harness.evidence.contracts import ReconstructionEvidenceSnapshot
from agent_harness.motion_wiring import (
    IsaacPlannerConfig,
    IsaacPosePlanner,
    LINK_CAPSULES,
    LINK_RADII_M,
    _link_frame_positions,
    arm_link_collision,
)
from m2b.mapping.voxel_map import SURFACE, VoxelMap
from rgbd_recon.robot.camera_mount import tool_from_camera_optical
from rgbd_recon.robot.urdf_chain import load_ur10e_chain
from rgbd_recon.transforms import Transform


BASE_Z_M = 0.30
ARM_MOUNT_M = (0.05, 0.0, 0.42)
FORWARD_ARM_Q = np.array([0.0, -1.4, 1.1, -1.2, -1.57, 0.0], dtype=np.float64)


def _empty_snapshot() -> ReconstructionEvidenceSnapshot:
    return ReconstructionEvidenceSnapshot(
        schema_version="m3-2.1",
        map_version=1,
        observation_id="obs_arm_clearance",
        decision_step=1,
        episode_id="ep",
        run_id="run",
        created_utc="2026-01-01T00:00:00Z",
        patch_count=0,
        patch_size_m=0.15,
        patches=(),
        aggregates={},
        surface_frontiers=(),
        unknown_frontiers=(),
        unexplored_view_directions=(),
        candidate_potentials=(),
        unavailable_metrics=(),
        metric_provenance={},
        computation_time_s=0.0,
        computation_cost={},
        frame_fingerprint="synthetic",
    )


def _map_with_points(points: np.ndarray, *, margin: float = 0.6) -> VoxelMap:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    lo = points.min(axis=0) - margin
    hi = points.max(axis=0) + margin
    world = VoxelMap(bounds=[list(lo), list(hi)])
    flat, inside = world._flat(points)
    world.state[np.asarray(flat)[np.asarray(inside)]] = SURFACE
    world.dirs[np.asarray(flat)[np.asarray(inside)]] = 0b1
    world._recount()
    return world


def _map_with_box(half: tuple[float, float, float]) -> VoxelMap:
    center = (0.8, 0.3, 0.25)
    pad = 0.6
    lo = np.asarray(center) - np.asarray(half) - pad
    hi = np.asarray(center) + np.asarray(half) + pad
    world = VoxelMap(bounds=[list(lo), list(hi)])
    index_lo = [int((center[i] - half[i] - world.lo[i]) / world.res) for i in range(3)]
    index_hi = [int((center[i] + half[i] - world.lo[i]) / world.res) for i in range(3)]
    for ix in range(index_lo[0], index_hi[0] + 1):
        for iy in range(index_lo[1], index_hi[1] + 1):
            for iz in range(index_lo[2], index_hi[2] + 1):
                flat = np.ravel_multi_index((ix, iy, iz), world.dims)
                world.state[flat] = SURFACE
                world.dirs[flat] = 0b1
    world._recount()
    return world


def _base_transform(x: float, y: float = 0.0) -> Transform:
    matrix = np.eye(4)
    matrix[:3, 3] = [float(x), float(y), BASE_Z_M]
    return Transform.from_matrix(matrix, from_frame="mobile_base", to_frame="world")


def _base_from_arm() -> Transform:
    matrix = np.eye(4)
    matrix[:3, 3] = list(ARM_MOUNT_M)
    return Transform.from_matrix(matrix, from_frame="base_link", to_frame="mobile_base")


def _arm_sim(*, map_with_points: VoxelMap, base_x: float = 1.60) -> types.SimpleNamespace:
    chain = load_ur10e_chain()
    robot = types.SimpleNamespace(
        chain=chain,
        read_joint_positions=lambda: np.array(FORWARD_ARM_Q, dtype=np.float64),
        world_from_base=lambda: _base_transform(base_x),
        base_from_arm=_base_from_arm,
    )
    target_env = types.SimpleNamespace(occupancy_map=lambda: map_with_points)
    return types.SimpleNamespace(robot=robot, target_env=target_env, _safety=None)


def _camera_pose_for(q: np.ndarray, base_x: float = 1.60) -> Transform:
    """The camera pose a perfect executor would reach for joint values ``q``."""

    chain = load_ur10e_chain()
    world_from_base = _base_transform(base_x)
    world_from_arm = world_from_base.compose(_base_from_arm())
    world_from_tool = world_from_arm.compose(chain.fk(q))
    return world_from_tool.compose(tool_from_camera_optical())


class ColumnPredicateTest(unittest.TestCase):
    """(a)/(b): the shoulder column is a vertical box anchored to the stand."""

    def test_a_surface_under_the_column_blocks_the_stand(self) -> None:
        base_xy = np.array([1.20, 0.00])
        # A low overhang 3 cm from the stand's axis, at wing height: the chassis
        # can be 0.30 m clear in XY and still put its shoulder inside this.
        surface = np.array([[1.20, 0.03, 0.55]])
        blocked, nearest = _column_blocked_by_surface(surface, base_xy, BASE_Z_M, 0.15, 0.62)
        self.assertTrue(blocked)
        self.assertAlmostEqual(float(nearest), 0.03, places=6)

    def test_b_surface_above_the_column_height_does_not_block(self) -> None:
        base_xy = np.array([1.20, 0.00])
        band_top = BASE_Z_M + 0.62
        # Just above the column top: the arm can pass, the shoulder cannot be there.
        high = np.array([[1.20, 0.00, band_top + 0.02]])
        blocked, _ = _column_blocked_by_surface(high, base_xy, BASE_Z_M, 0.15, 0.62)
        self.assertFalse(blocked)
        # Below the deck is not part of the column either (the chassis body, not
        # the shoulder, would be the thing to model there).
        low = np.array([[1.20, 0.00, BASE_Z_M - 0.05]])
        blocked_low, _ = _column_blocked_by_surface(low, base_xy, BASE_Z_M, 0.15, 0.62)
        self.assertFalse(blocked_low)

    def test_no_surface_observed_is_not_a_block(self) -> None:
        blocked, nearest = _column_blocked_by_surface(
            np.zeros((0, 3)), np.array([1.20, 0.0]), BASE_Z_M, 0.15, 0.62
        )
        self.assertFalse(blocked)
        self.assertIsNone(nearest)
        self.assertFalse(_column_blocked_by_surface(None, np.array([1.2, 0.0]), BASE_Z_M, 0.15, 0.62)[0])


class PoolBlockedSeatTest(unittest.TestCase):
    """The pool keeps the stand but must never call it feasible."""

    def _generate(self):
        cfg = CandidateGenerationConfig(max_candidates=96, max_seeds_per_target=64)
        return cfg, GlobalCandidateProvider(cfg).generate(
            evidence=_empty_snapshot(), target_map=_map_with_box((0.35, 0.55, 0.20))
        )

    def test_blocked_stand_is_infeasible_and_counted_but_not_dropped(self) -> None:
        cfg, baseline = self._generate()
        self.assertGreater(len(baseline.candidates), 4)
        seat = np.asarray(baseline.candidates[len(baseline.candidates) // 2].base_pose_world)[:2, 3]
        real_predicate = _column_blocked_by_surface

        def fake(surface_points_xyz, base_xy, base_z_m, radius_m, height_m):
            if np.allclose(np.asarray(base_xy, dtype=np.float64)[:2], seat, atol=1e-9):
                return True, 0.0
            return real_predicate(surface_points_xyz, base_xy, base_z_m, radius_m, height_m)

        with mock.patch("agent_harness.candidates._column_blocked_by_surface", new=fake):
            _, patched = self._generate()

        self.assertEqual(
            len(patched.candidates), len(baseline.candidates), "no candidate may be dropped"
        )
        blocked = [
            c for c in patched.candidates if bool(c.metadata.get("base_column_blocked", False))
        ]
        self.assertGreaterEqual(len(blocked), 1)
        for candidate in blocked:
            self.assertIs(candidate.feasible, False)
            self.assertEqual(candidate.feasibility_reason, "base_column_blocked")
        self.assertEqual(patched.diagnostics["column_blocked_count"], len(blocked))
        self.assertTrue(patched.diagnostics["column_blocked"])
        # Nothing else changed shape: every unblocked seat keeps its old verdict.
        self.assertEqual(
            sum(1 for c in patched.candidates if c.feasible is None) + len(blocked),
            sum(1 for c in baseline.candidates if c.feasible is None),
        )


class PlannerArmCapsuleTest(unittest.TestCase):
    """(c)/(d): the whole arm is a capsule chain against observed voxels."""

    def _planner(self, sim) -> IsaacPosePlanner:
        # No standoff fallbacks: the goal's own chassis pose is the only base
        # considered, which is the pose the arm-collision question is about.
        return IsaacPosePlanner(
            sim,
            config=IsaacPlannerConfig(
                require_path=False, base_z_m=BASE_Z_M, standoff_trials_m=()
            ),
        )

    def _goal(self, camera: Transform):
        from agent_harness.motion_backend import CameraPoseGoal

        return CameraPoseGoal(
            candidate_id="unit",
            pose_world_optical=tuple(tuple(float(v) for v in row) for row in camera.matrix()),
            base_pose_world=tuple(
                tuple(float(v) for v in row) for row in _base_transform(1.60).matrix()
            ),
            # ``None`` keeps the planner on the given chassis pose alone: any
            # standoff value would add a second, base-recomputed trial.
            standoff_m=None,
        )

    def _forearm_midpoint_world(self) -> np.ndarray:
        chain = load_ur10e_chain()
        frames = _link_frame_positions(chain, FORWARD_ARM_Q)
        world_from_arm = _base_transform(1.60).compose(_base_from_arm())
        start = world_from_arm.matrix() @ np.append(frames["forearm_link"], 1.0)
        end = world_from_arm.matrix() @ np.append(frames["wrist_1_link"], 1.0)
        return 0.5 * (start[:3] + end[:3])

    def test_c_link_axis_through_voxels_is_infeasible(self) -> None:
        voxel = self._forearm_midpoint_world()
        sim = _arm_sim(map_with_points=_map_with_points(np.asarray([voxel])))
        verdict = self._planner(sim)(self._goal(_camera_pose_for(FORWARD_ARM_Q)))
        self.assertFalse(verdict.feasible)
        self.assertEqual(verdict.reason, "arm_link_collision")
        attempt = verdict.detail["attempts"][-1]
        self.assertEqual(attempt["reason"], "arm_link_collision")
        self.assertEqual(attempt["arm_check"], "checked")
        self.assertIn("forearm_link->wrist_1_link", attempt["arm_blocked_links"])
        self.assertLess(float(attempt["arm_min_clearance_m"]), 0.0)

    def test_the_same_plan_is_feasible_without_that_voxel(self) -> None:
        # Control: same goal, same base, voxel moved well clear of every capsule.
        far = self._forearm_midpoint_world() + np.array([0.0, 0.0, 1.2])
        sim = _arm_sim(map_with_points=_map_with_points(np.asarray([far])))
        verdict = self._planner(sim)(self._goal(_camera_pose_for(FORWARD_ARM_Q)))
        self.assertTrue(verdict.feasible, verdict.reason)
        self.assertEqual(verdict.detail["attempts"][-1]["arm_check"], "checked")

    def test_d_no_occupied_voxels_skips_and_keeps_the_verdict(self) -> None:
        sim = _arm_sim(map_with_points=VoxelMap(bounds=[[-1.0, -1.0, -1.0], [2.0, 2.0, 1.5]]))
        verdict = self._planner(sim)(self._goal(_camera_pose_for(FORWARD_ARM_Q)))
        self.assertTrue(verdict.feasible, verdict.reason)
        self.assertEqual(
            verdict.detail["attempts"][-1]["arm_check"], "skipped:no_occupied_voxels"
        )

    def test_d_fk_failure_skips_and_keeps_the_verdict(self) -> None:
        voxel = self._forearm_midpoint_world()
        sim = _arm_sim(map_with_points=_map_with_points(np.asarray([voxel])))
        with mock.patch(
            "agent_harness.motion_wiring._link_frame_positions",
            side_effect=RuntimeError("broken chain"),
        ):
            verdict = self._planner(sim)(self._goal(_camera_pose_for(FORWARD_ARM_Q)))
        self.assertTrue(verdict.feasible, verdict.reason)
        self.assertTrue(
            verdict.detail["attempts"][-1]["arm_check"].startswith("skipped:fk_failed")
        )

    def test_direct_helper_reports_skips_without_blocking(self) -> None:
        blocked, detail = arm_link_collision(
            object(), FORWARD_ARM_Q, _base_from_arm(), None
        )
        self.assertFalse(blocked)
        self.assertEqual(detail["arm_check"], "skipped:no_occupied_voxels")
        blocked, detail = arm_link_collision(
            object(), FORWARD_ARM_Q, _base_from_arm(), np.zeros((1, 3))
        )
        self.assertFalse(blocked)
        self.assertEqual(detail["arm_check"], "skipped:fk_failed:AttributeError")

    def test_capsule_radii_are_the_audited_shells(self) -> None:
        from m2b.platform import physics_audit

        # One table, not a copy: the planner's shells come from the physical
        # audit module so the two can never drift.
        self.assertIs(LINK_RADII_M, physics_audit.LINK_RADII_M)
        self.assertEqual(physics_audit.LINK_RADII_M["shoulder"], 0.11)
        self.assertEqual(physics_audit.LINK_RADII_M["forearm"], 0.055)
        for _, _, key in LINK_CAPSULES:
            self.assertIn(key, physics_audit.LINK_RADII_M)


if __name__ == "__main__":
    unittest.main()
