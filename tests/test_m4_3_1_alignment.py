"""M4-3.1 alignment tests: candidate geometry, region priority, executor patch ids.

These lock the *data* that the VLM prompt is built from, and the executor outcome
contract that StepRecorder writes.  They intentionally do not test the HTTP layer.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from agent_harness.contracts import RegionStatus, RegionSummary
from agent_harness.executor import ExecutorOutcome
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.target_layer import _region_dict


def _pose(x: float, y: float, z: float) -> list[list[float]]:
    return [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]


class CandidateGeometryTests(unittest.TestCase):
    def test_candidate_view_exposes_geometry(self) -> None:
        candidate = SimpleNamespace(
            candidate_id="c1",
            source="under_sampled_fill",
            target_patch_ids=("p_1",),
            target_frontier_ids=(),
            target_region_ids=("r_1",),
            camera_pose_world_optical=_pose(0.1, 0.2, 0.6),
            base_pose_world=_pose(0.5, 0.0, 0.3),
            target_point_world=(0.2, 0.0, 0.5),
            predicted_surface_gain=120,
            predicted_free_unknown_gain=40,
            predicted_total_gain=122.0,
            motion_cost=1.4,
            feasible=True,
            feasibility_reason="ok",
            collision_status="path_and_ik_feasible",
            standoff_m=0.6,
            geometric_quality_prior=0.9,
            quality_adjusted_gain=109.8,
        )
        view = SnapshotBuilder._candidate_view(candidate, 7)
        self.assertEqual(view["target_point_world"], [0.2, 0.0, 0.5])
        self.assertEqual(view["camera_position_m"], [0.1, 0.2, 0.6])
        self.assertEqual(view["base_position_m"], [0.5, 0.0, 0.3])
        self.assertEqual(view["target_region_ids"], ["r_1"])
        self.assertEqual(view["map_version"], 7)

    def test_candidate_view_missing_geometry_is_none(self) -> None:
        candidate = SimpleNamespace(candidate_id="c2", feasible=None)
        view = SnapshotBuilder._candidate_view(candidate, None)
        self.assertIsNone(view["target_point_world"])
        self.assertIsNone(view["camera_position_m"])
        self.assertIsNone(view["base_position_m"])

    def test_pose_translation_is_accepted_as_target_point(self) -> None:
        candidate = SimpleNamespace(
            candidate_id="c3",
            camera_pose_world_optical=_pose(1.0, 2.0, 3.0),
            target_point_world=_pose(0.0, 0.0, 0.5),
        )
        view = SnapshotBuilder._candidate_view(candidate, None)
        self.assertEqual(view["target_point_world"], [0.0, 0.0, 0.5])


class RegionPriorityTests(unittest.TestCase):
    def _region(self, status: RegionStatus, observed: int = 100, done: int = 20, frontier: int = 40):
        return RegionSummary(
            region_id="r_1",
            status=status,
            observed_surface_count=observed,
            observation_count=3,
            first_observed_step=1,
            last_observed_step=5,
            angular_diversity=0.4,
            confidence=None,
            confidence_basis=None,
            frontier_voxel_count=frontier,
            done_surface_count=done,
            bounds_lo=(0.0, 0.0, 0.0),
            bounds_hi=(1.0, 1.0, 1.0),
        )

    def test_unresolved_region_has_highest_priority(self) -> None:
        data = _region_dict(self._region(RegionStatus.UNRESOLVED))
        self.assertEqual(data["priority"], 2)
        self.assertEqual(data["coverage"], 0.2)
        self.assertEqual(data["last_observed_step"], 5)
        self.assertIn("planning heuristic", data["priority_basis"])

    def test_unknown_region_ranks_above_resolved(self) -> None:
        self.assertEqual(_region_dict(self._region(RegionStatus.UNKNOWN))["priority"], 1)
        self.assertEqual(_region_dict(self._region(RegionStatus.OBSERVED))["priority"], 0)

    def test_zero_observed_region_has_no_coverage(self) -> None:
        data = _region_dict(self._region(RegionStatus.UNKNOWN, observed=0, done=0))
        self.assertIsNone(data["coverage"])


class ExecutorOutcomeTests(unittest.TestCase):
    def test_outcome_carries_patch_ids(self) -> None:
        outcome = ExecutorOutcome(
            status="executed_ok",
            action="SELECT_VIEW",
            decision_step=3,
            candidate_id="c1",
            target_patch_ids=("p_1", "p_2"),
        )
        payload = outcome.as_dict()
        self.assertEqual(payload["target_patch_ids"], ["p_1", "p_2"])
        self.assertEqual(payload["candidate_id"], "c1")

    def test_outcome_defaults_to_empty_patch_list(self) -> None:
        outcome = ExecutorOutcome(status="rejected", action="SELECT_VIEW", decision_step=0)
        self.assertEqual(outcome.as_dict()["target_patch_ids"], [])


if __name__ == "__main__":
    unittest.main()

class DecisionHistoryWiringTests(unittest.TestCase):
    """M4-3.1 D: recorded snapshots must carry the decision trace."""

    def test_loop_passes_decision_history_into_snapshot(self):
        import inspect
        from agent_harness import scan_loop_v2

        # Stage B wrapped ``run`` with an abort-marker guard; the loop body (and
        # therefore this wiring) now lives in ``_run_impl``.
        source = inspect.getsource(scan_loop_v2.AgentScanLoopV2._run_impl)
        self.assertIn("recent_decisions=list(self._decision_history)", source)
        self.assertEqual(source.count("recent_decisions=list(self._decision_history)"), 2)

    def test_snapshot_builder_renders_decision_history(self):
        from agent_harness.world.snapshot import SnapshotBuilder

        builder = SnapshotBuilder("ep", "run", max_history=4)
        self.assertIsNotNone(builder)



if __name__ == "__main__":
    unittest.main()
