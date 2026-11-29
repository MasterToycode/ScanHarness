"""M5 safety semantics: occlusion and clutter are hints, never collision vetoes.

Regression context (2026-11-29): the shared safety filter refused *every* legal
0.55 m standoff view (5/5) because the look-at segment crossed the target's own
observed shell, and it refused small objects because a 2 m six-axis probe always
hit something.  Both were wrong: looking through the object is an
occlusion-prediction question for the gain/quality layer, and a clutter hit count
is not evidence that the camera body is in a collision.

These tests pin the corrected contract, using synthetic occupancy grids only --
no object names, no per-object constants:

* a view whose look-at segment crosses the target is allowed;
* ``camera_enclosed_by_surface`` can no longer be returned at all;
* the enclosure count survives as ``detail["enclosure_hits"]`` /
  ``detail["enclosure_probes"]`` / ``detail["enclosure_flagged"]``;
* ``camera_inside_surface``, clearance, work distance and base occupancy still
  reject;
* ``CameraPoseGoal.look_at_world`` reaches ``RobotAction.look_at_world``.
"""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agent_harness.executor import OUTCOME_EXECUTED_OK, DecisionExecutor
from agent_harness.motion_backend import (
    CameraPoseGoal,
    ExecutionResult,
    MotionPlan,
    PoseFeasibility,
)
from agent_harness.motion_wiring import HonestExecutionConfig, IsaacMotionBackend
from agent_harness.vlm_contracts import ScanAction
from m2b.mapping.voxel_map import SURFACE, MapSpec, VoxelMap
from m2b.platform import safety as safety_module
from m2b.platform.safety import ViewSafetyConfig, ViewSafetyValidator
from rgbd_recon.transforms import Transform
from tests.test_m3_2_batch2_executor import _context, _decision

RES_M = 0.02
MUG_EXTENT = (0.30, 0.30, 0.30)
IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def _shell_grid(shells, eyes, *, res: float = RES_M) -> VoxelMap:
    """Occupancy grid holding the SURFACE shells of hollow boxes.

    ``shells`` is a sequence of ``(extent_m, centre_m)``; only wall voxels are
    SURFACE, the interior stays UNKNOWN -- this is what the sensor really
    produces.  ``eyes`` widens the bounds so the camera under test is inside the
    grid instead of being treated as out-of-bounds.
    """

    corners = []
    for extent, centre in shells:
        half = np.asarray(extent, dtype=np.float64) / 2.0
        corners.append(np.asarray(centre, dtype=np.float64) - half)
        corners.append(np.asarray(centre, dtype=np.float64) + half)
    corners.extend(np.asarray(point, dtype=np.float64) for point in eyes)
    stacked = np.vstack(corners)
    margin = 2.0 * res
    grid = VoxelMap(MapSpec(res=res, pad=0.0), bounds=(stacked.min(0) - margin, stacked.max(0) + margin))
    dz = int(grid.dims[2])
    dny = int(grid.dims[1]) * dz

    for extent, centre in shells:
        half = np.asarray(extent, dtype=np.float64) / 2.0
        corner = np.asarray(centre, dtype=np.float64)
        lo_i = np.maximum(np.floor((corner - half - 2.0 * res - grid.lo) / res).astype(np.int64), 0)
        hi_i = np.minimum(np.ceil((corner + half + 2.0 * res - grid.lo) / res).astype(np.int64), grid.dims - 1)
        axes = [np.arange(int(lo_i[k]), int(hi_i[k]) + 1) for k in range(3)]
        ijk = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        rel = grid.lo + (ijk + 0.5) * res - corner
        # ``tol`` absorbs the float error of ``lo + (i + 0.5) * res`` so a wall
        # exactly on a voxel centre is still marked.
        tol = res * 0.5 + 1e-9
        inside = np.all(np.abs(rel) <= half + tol, axis=-1)
        on_wall = np.any(np.abs(np.abs(rel) - half) <= tol, axis=-1)
        selected = ijk[inside & on_wall]
        grid.state[selected[:, 0] * dny + selected[:, 1] * dz + selected[:, 2]] = SURFACE

    grid._recount()
    return grid


def _camera(eye) -> Transform:
    return Transform.from_translation(eye, "camera_optical", "world")


def _base(position) -> Transform:
    return Transform.from_translation(position, "mobile_base", "world")


def _validator(**overrides) -> ViewSafetyValidator:
    return ViewSafetyValidator(ViewSafetyConfig(enabled=True, **overrides))


class SafetySemanticsTest(unittest.TestCase):
    """Every case is object-agnostic: the code sees voxels, not chairs."""

    EYE_STANDOFF = np.array([0.0, -(MUG_EXTENT[1] / 2.0 + 0.55), 0.0])

    def _mug(self, *, extra_shells=()) -> VoxelMap:
        shells = [(MUG_EXTENT, (0.0, 0.0, 0.0)), *extra_shells]
        return _shell_grid(shells, [self.EYE_STANDOFF])

    # ------------------------------------------------------------------ task 1
    def test_look_through_target_at_working_standoff_is_allowed(self) -> None:
        """0.55 m outside a 0.3 m shell, aiming at its centre: allowed."""

        grid = self._mug()
        result = _validator().validate_camera(
            _camera(self.EYE_STANDOFF),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.0),
            occupancy=grid,
        )
        self.assertTrue(result.ok, msg=f"rejected: {result.reason}")
        self.assertIsNone(result.reason)
        self.assertNotIn("view_blocked", str(result.detail))
        self.assertAlmostEqual(result.work_distance_m or 0.0, MUG_EXTENT[1] / 2.0 + 0.55, places=6)
        self.assertLess(int(result.detail["enclosure_hits"]), 5)

    def test_enclosure_is_a_hint_even_with_many_hits(self) -> None:
        """Surfaces all around the observer must not veto the view."""

        cell = ((1.0, 1.0, 1.0), tuple(float(v) for v in self.EYE_STANDOFF))
        grid = self._mug(extra_shells=[cell])
        result = _validator().validate_camera(
            _camera(self.EYE_STANDOFF),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.0),
            occupancy=grid,
        )
        self.assertEqual(int(result.detail["enclosure_probes"]), 6)
        self.assertGreaterEqual(int(result.detail["enclosure_hits"]), 5)
        self.assertTrue(result.detail["enclosure_flagged"])
        self.assertTrue(result.ok, msg=f"rejected: {result.reason}")
        self.assertIsNone(result.reason)

    # ------------------------------------------------------------------ task 1b
    def test_camera_within_clearance_of_shell_is_rejected(self) -> None:
        eye = np.array([0.0, -(MUG_EXTENT[1] / 2.0 + 0.05), 0.0])
        grid = self._mug()
        result = _validator().validate_camera(
            _camera(eye),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.0),
            occupancy=grid,
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "camera_too_close")
        self.assertLess(result.clearance_m or 1.0, 0.12)

    def test_camera_voxel_marked_surface_is_rejected(self) -> None:
        eye = np.array([0.0, -MUG_EXTENT[1] / 2.0, 0.0])
        grid = self._mug()
        result = _validator().validate_camera(
            _camera(eye),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.0),
            occupancy=grid,
        )
        self.assertEqual(int(result.detail["eye_voxel_state"]), int(SURFACE))
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "camera_inside_surface")

    # --------------------------------------------------------------- task 3
    def test_camera_inside_planned_base_is_rejected(self) -> None:
        grid = self._mug()
        near_base = _base(self.EYE_STANDOFF)
        rejected = _validator().validate_camera(
            _camera(self.EYE_STANDOFF),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.0),
            base_pose=near_base,
            occupancy=grid,
        )
        self.assertFalse(rejected.ok)
        self.assertEqual(rejected.reason, "camera_inside_base")

        far_base = _base(np.array([0.0, -self.EYE_STANDOFF[1] - 2.0, 0.0]))
        accepted = _validator().validate_camera(
            _camera(self.EYE_STANDOFF),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.0),
            base_pose=far_base,
            occupancy=grid,
        )
        self.assertTrue(accepted.ok, msg=f"rejected: {accepted.reason}")

    # --------------------------------------------------------------- task 1b
    def test_work_distance_out_of_range_is_rejected(self) -> None:
        grid = self._mug()
        far_eye = np.array([0.0, -(MUG_EXTENT[1] / 2.0 + 2.50), 0.0])
        too_far = _validator().validate_camera(
            _camera(far_eye),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.0),
        )
        self.assertFalse(too_far.ok)
        self.assertEqual(too_far.reason, "target_too_far")

        close_eye = np.array([0.0, -0.25, 0.0])
        too_close = _validator().validate_camera(
            _camera(close_eye),
            target_world=(0.0, -0.15, 0.0),
        )
        self.assertFalse(too_close.ok)
        self.assertEqual(too_close.reason, "target_too_close")

    # --------------------------------------------------------------- task 4
    def test_goal_look_at_reaches_the_robot_action(self) -> None:
        simulator = _RecordingSimulator()
        backend = IsaacMotionBackend(
            simulator,
            planner=_FeasiblePlanner(),
            execution_config=HonestExecutionConfig(),
        )
        goal = CameraPoseGoal(
            pose_world_optical=IDENTITY,
            candidate_id="cand_a",
            standoff_m=0.55,
            look_at_world=(0.1, 0.2, 0.3),
        )
        result = backend.execute(backend.plan(goal))
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(simulator.actions), 1)
        self.assertEqual(simulator.actions[0].look_at_world, (0.1, 0.2, 0.3))
        self.assertEqual(simulator.actions[0].standoff_m, 0.55)

    def test_executor_fills_look_at_from_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            candidate = _executor_candidate(target_point_world=(0.25, 0.35, 0.45))
            backend = _RecordingBackend()
            pool = SimpleNamespace(candidates=[candidate], feasible=[candidate])
            decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
            outcome = DecisionExecutor(
                backend, decision_log_dir=Path(tmp) / "decisions"
            ).execute(
                decision,
                context=_context(5, [candidate]),
                pool=pool,
                remaining_steps=5,
            )
            self.assertEqual(outcome.status, OUTCOME_EXECUTED_OK)
            self.assertEqual(backend.goals[0].look_at_world, (0.25, 0.35, 0.45))

        with tempfile.TemporaryDirectory() as tmp:
            candidate = _executor_candidate(target_point_world=None)
            backend = _RecordingBackend()
            pool = SimpleNamespace(candidates=[candidate], feasible=[candidate])
            decision = _decision(ScanAction.SELECT_VIEW, 5, candidate_id="cand_a")
            DecisionExecutor(backend, decision_log_dir=Path(tmp) / "decisions").execute(
                decision,
                context=_context(5, [candidate]),
                pool=pool,
                remaining_steps=5,
            )
            self.assertIsNone(backend.goals[0].look_at_world)

    # --------------------------------------------------------------- task 2b
    def test_enclosure_veto_token_is_gone(self) -> None:
        """Neither the token nor the segment helper may survive anywhere."""

        grid = self._mug()
        centred = _validator().validate_camera(
            _camera(np.zeros(3)),
            obstacle_points=grid.surface_points(),
            target_world=(0.0, 0.0, 0.30),
            occupancy=grid,
        )
        self.assertTrue(centred.ok, msg=f"rejected: {centred.reason}")
        self.assertEqual(int(centred.detail["enclosure_hits"]), 6)
        self.assertTrue(centred.detail["enclosure_flagged"])

        for result in (centred,):
            self.assertNotEqual(result.reason, "camera_enclosed_by_surface")
            self.assertNotIn("view_blocked", str(result.reason))

        source = inspect.getsource(safety_module)
        self.assertNotIn('"camera_enclosed_by_surface"', source)
        self.assertNotIn('"view_blocked_by_surface"', source)
        self.assertFalse(hasattr(safety_module, "_segment_hits_surface"))


# --------------------------------------------------------------------- fakes
def _pose_at(dx: float) -> Transform:
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 3] = float(dx)
    return Transform.from_matrix(matrix, from_frame="camera_optical", to_frame="world")


class _RecordingSimulator:
    """Same shape as ``tests/test_m3_2_batch2_motion.py::FakeSimulator``."""

    def __init__(self) -> None:
        self.actions = []

    def execute(self, action):
        self.actions.append(action)
        return SimpleNamespace(
            execution_status="OK",
            detail={"arm_reached": True},
            observation_valid=True,
            actual_camera_pose=_pose_at(0.01),
        )


class _FeasiblePlanner:
    def __call__(self, goal: CameraPoseGoal) -> PoseFeasibility:
        return PoseFeasibility(feasible=True, reason="ok", ik_ok=True)


class _RecordingBackend:
    def __init__(self) -> None:
        self.goals: list[CameraPoseGoal] = []
        self.last_result = SimpleNamespace(action_id="fake")

    def plan(self, goal: CameraPoseGoal) -> MotionPlan:
        self.goals.append(goal)
        return MotionPlan(
            plan_id=f"plan_{len(self.goals):04d}",
            goal=goal,
            feasibility=PoseFeasibility(feasible=True, reason="ok", ik_ok=True),
        )

    def execute(self, plan: MotionPlan) -> ExecutionResult:
        return ExecutionResult(plan_id=plan.plan_id, status="ok", position_error_m=0.01)


def _executor_candidate(*, target_point_world) -> SimpleNamespace:
    return SimpleNamespace(
        candidate_id="cand_a",
        target_patch_ids=("p_0_0_0",),
        target_frontier_ids=(),
        camera_pose_world_optical=IDENTITY,
        base_pose_world=None,
        standoff_m=0.55,
        predicted_total_gain=10.0,
        feasible=True,
        feasibility_reason="ok",
        source="under_sampled_fill",
        target_point_world=target_point_world,
    )


if __name__ == "__main__":
    unittest.main()
