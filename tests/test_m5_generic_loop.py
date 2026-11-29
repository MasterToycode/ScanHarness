"""M5 integration tests: generic spatial state wired into the v2 scan loop."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from dataclasses import dataclass

from agent_harness.coarse_to_fine_policy import CoarseToFineConfig, CoarseToFinePolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2, LoopResultV2


@dataclass(frozen=True)
class _Candidate:
    candidate_id: str
    target_region_ids: tuple[str, ...] = ()
    target_point_world: tuple[float, float, float] | None = None
    predicted_surface_gain: int = 0
    predicted_free_unknown_gain: int = 0
    predicted_total_gain: float = 0.0


@dataclass(frozen=True)
class _CandidatePool:
    candidates: tuple = ()


class _GenericGrid:
    region_ids = ("obj_a_l0_0_0_0",)

    def assign(self, points):
        return np.zeros(len(points), dtype=np.int64)


class _TargetMap:
    """Smallest map that satisfies the loop's generic-state and done-point reads."""

    def __init__(self, points: np.ndarray) -> None:
        self.points = points
        self.res = 0.02
        self.lo = np.array([-1.0, -1.0, -0.5])
        self.dims = np.array([100, 100, 50])
        self.state = np.zeros((100, 100, 50), dtype=np.int8)
        self.done = np.zeros((100, 100, 50), dtype=np.int8)

    def surface_points(self) -> np.ndarray:
        return self.points


def _mug_points() -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    body = np.stack(
        [0.13 * np.cos(angles), 0.13 * np.sin(angles), np.linspace(0.38, 0.68, 48)],
        axis=1,
    )
    handle = np.array([[0.18, 0.0, 0.55], [0.24, 0.0, 0.48], [0.18, 0.0, 0.42]])
    return np.vstack([body, handle])


def _loop() -> AgentScanLoopV2:
    loop = AgentScanLoopV2.__new__(AgentScanLoopV2)
    loop.config = LoopConfigV2(generic_spatial_enabled=True, generic_cell_m=0.1)
    loop._generic_frame = None
    loop._generic_rows = ()
    loop._generic_views = ()
    loop._generic_grid = None
    loop._generic_state = None
    loop._generic_extent_history = []
    loop._generic_observation_counts = {}
    loop._generic_captures = 0
    loop._generic_last_valid = 0
    loop._generic_stage_reports = []
    loop._last_pool_for_history = None
    loop._completion_v2_reports = []
    loop._log = lambda _message: None
    loop._done_points = lambda _target: np.zeros((0, 3), dtype=np.float64)
    return loop


class TestGenericLoopState(unittest.TestCase):
    def test_generic_state_uses_cell_ids_not_fuselage_ids(self) -> None:
        loop = _loop()
        harness = SimpleNamespace(
            belief=SimpleNamespace(target_map=_TargetMap(_mug_points())),
            valid_observation_count=1,
            episode_id="t",
        )
        state = loop._generic_step(harness)
        self.assertIsNotNone(state)
        rows = loop._generic_region_rows()
        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertTrue(str(row["region_id"]).startswith("obj_t_l0_"))
            self.assertNotIn("fus_", str(row["region_id"]))
            self.assertIn("expected_presence", row)
            self.assertIn("cell", row)
        self.assertEqual(len(rows), int(np.prod(state["grid"].bins)))

    def test_generic_region_rows_are_not_ready_on_one_capture(self) -> None:
        loop = _loop()
        harness = SimpleNamespace(
            belief=SimpleNamespace(target_map=_TargetMap(_mug_points())),
            valid_observation_count=1,
            episode_id="t",
        )
        state = loop._generic_step(harness)
        self.assertFalse(state["ready"])
        self.assertTrue(any("insufficient_captures" in reason for reason in state["reasons"]))

    def test_no_pool_assumes_no_reachable_direction(self) -> None:
        loop = _loop()
        harness = SimpleNamespace(
            belief=SimpleNamespace(target_map=_TargetMap(_mug_points())),
            valid_observation_count=0,
            episode_id="t",
        )
        state = loop._generic_step(harness)
        self.assertEqual(sum(1 for view in state["views"] if view.feasible), 0)
        self.assertTrue(any("no_feasible_directions" in reason for reason in state["reasons"]))

    def test_reachability_comes_from_motion_layer_verdict(self) -> None:
        loop = _loop()
        camera = SimpleNamespace(
            camera_pose_world_optical=(
                (1.0, 0.0, 0.0, 1.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.5),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        loop._last_pool_for_history = SimpleNamespace(feasible=(camera,))
        harness = SimpleNamespace(
            belief=SimpleNamespace(target_map=_TargetMap(_mug_points())),
            valid_observation_count=0,
            episode_id="t",
        )
        state = loop._generic_step(harness)
        feasible = [view for view in state["views"] if view.feasible]
        # One verified camera pose reaches the view it looks from, not all 12.
        self.assertEqual(len(feasible), 1)
        self.assertEqual(state["metrics"]["reachable_direction_count"], 1)

    def test_stage_report_is_persisted_for_audit(self) -> None:
        loop = _loop()
        harness = SimpleNamespace(
            belief=SimpleNamespace(target_map=_TargetMap(_mug_points())),
            valid_observation_count=1,
            episode_id="t",
        )
        loop._generic_step(harness)
        self.assertEqual(len(loop._generic_stage_reports), 1)
        report = loop._generic_stage_reports[0]
        for key in (
            "ready",
            "reasons",
            "extent",
            "extent_stability",
            "direction_coverage",
            "reachable_direction_count",
            "covered_direction_count",
            "captures",
        ):
            self.assertIn(key, report)

    def test_band_coverage_is_uniform_on_uniform_evidence(self) -> None:
        rows = [
            {"cell": [0, 0, 0], "observed_surface_count": 5},
            {"cell": [1, 0, 0], "observed_surface_count": 5},
        ]
        bands = AgentScanLoopV2._band_coverage(rows)
        self.assertEqual(sorted(bands), ["x0", "x1"])
        for value in bands.values():
            self.assertAlmostEqual(value, 1.0)


class _Inner:
    name = "inner"

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, snapshot):
        self.calls += 1
        return SimpleNamespace(kind="inner_decision")


class TestGenericPolicyStages(unittest.TestCase):
    def test_ready_metadata_switches_policy_to_fine(self) -> None:
        inner = _Inner()
        policy = CoarseToFinePolicy(inner, config=CoarseToFineConfig())
        snapshot = {
            "metadata": {
                "coarse_readiness": {"ready": True, "reasons": []},
                "coarse_model": {"captures": 6},
                "region_index": [],
            },
            "candidate_views": {"candidate_list": []},
            "robot_state": {},
        }
        policy.decide(snapshot)
        self.assertEqual(policy.stage, "FINE")
        self.assertEqual(inner.calls, 1)

    def test_fine_expands_coarse_when_readiness_regressed(self) -> None:
        inner = _Inner()
        policy = CoarseToFinePolicy(inner, config=CoarseToFineConfig())
        policy._stage = "FINE"
        policy._fine_decisions = 5
        snapshot = {
            "metadata": {
                "coarse_readiness": {"ready": False, "reasons": ["insufficient_region_coverage:1/4"]},
                "region_coverage_fraction": 0.4,
                "region_index": [
                    {
                        "region_id": "obj_t_l0_0_0_0",
                        "cell": [0, 0, 0],
                        "observed_surface_count": 1,
                    }
                ],
            },
            "candidate_views": {"candidate_list": []},
            "robot_state": {},
        }
        self.assertTrue(policy._maybe_expand(snapshot))
        self.assertEqual(policy.stage, "COARSE")
        self.assertEqual(policy._expansions, 1)
        self.assertFalse(policy._maybe_expand(snapshot))  # only once per fine run

    def test_expansion_is_bounded(self) -> None:
        policy = CoarseToFinePolicy(_Inner(), config=CoarseToFineConfig(max_coarse_expansions=1))
        policy._stage = "FINE"
        policy._fine_decisions = 5
        policy._expansions = 1
        snapshot = {
            "metadata": {
                "coarse_readiness": {"ready": False, "reasons": ["x"]},
                "region_coverage_fraction": 0.1,
            },
            "candidate_views": {"candidate_list": []},
            "robot_state": {},
        }
        self.assertFalse(policy._maybe_expand(snapshot))


class TestGenericCandidateRegionBinding(unittest.TestCase):
    def test_generic_grid_replaces_legacy_provider_ids(self) -> None:
        loop = _loop()
        loop._generic_grid = _GenericGrid()
        pool = _CandidatePool(
            candidates=(
                _Candidate("c0", ("fus_x1_yp",), (0.0, 0.0, 0.0)),
                _Candidate("c1", ("obj_a_l0_0_0_0",), (0.0, 0.0, 0.0)),
            )
        )
        bound = loop._annotate_candidate_regions(pool, SimpleNamespace())
        # One authoritative namespace: the generic grid overrides legacy ids.
        self.assertEqual(bound.candidates[0].target_region_ids, ("obj_a_l0_0_0_0",))
        self.assertEqual(bound.candidates[1].target_region_ids, ("obj_a_l0_0_0_0",))

    def test_gain_feedback_penalizes_measured_zero_candidates(self) -> None:
        loop = _loop()
        loop._candidate_zero_streak = {"c0": 2, "c1": 1}
        pool = _CandidatePool(
            candidates=(
                _Candidate("c0", predicted_surface_gain=50, predicted_free_unknown_gain=5, predicted_total_gain=55),
                _Candidate("c1", predicted_surface_gain=50, predicted_free_unknown_gain=5, predicted_total_gain=55),
                _Candidate("c2", predicted_surface_gain=50, predicted_free_unknown_gain=5, predicted_total_gain=55),
            )
        )
        updated = loop._apply_gain_feedback(pool)
        self.assertEqual(updated.candidates[0].predicted_surface_gain, 0)
        self.assertEqual(updated.candidates[0].predicted_total_gain, 0.0)
        self.assertEqual(updated.candidates[1].predicted_surface_gain, 25)
        # Free space keeps the provider's 0.05 weight and cap; the old
        # `surface + free` total inflated free-unknown candidates 20x.
        self.assertEqual(updated.candidates[1].predicted_total_gain, 25.125)
        self.assertEqual(updated.candidates[2].predicted_surface_gain, 50)


class TestRegionReachabilityPublication(unittest.TestCase):
    """``region_index`` must not claim every region is unreachable.

    ``RegionRow.feasible_candidate_count`` defaulted to 0 and nothing assigned
    it, while the prompt calls ``region_index`` the authoritative table.  On
    m5_reach_fix24 that published 787 unobserved-region rows, all with 0, while
    the pool carried 30-40 feasible candidates per round.
    """

    @staticmethod
    def _candidate(targets: tuple[str, ...], feasible: bool) -> Any:
        return SimpleNamespace(feasible=feasible, target_region_ids=targets)

    def test_feasible_candidates_fill_the_region_counts(self) -> None:
        loop = _loop()
        loop._last_pool_for_history = SimpleNamespace(
            candidates=[
                self._candidate(("r_a",), True),
                self._candidate(("r_a", "r_b"), True),
                self._candidate(("r_b",), False),
                self._candidate(("r_b",), None),
            ]
        )
        rows = [{"region_id": "r_a"}, {"region_id": "r_b"}, {"region_id": "r_c"}]
        patched = loop._with_region_reachability(rows)
        self.assertEqual([r["feasible_candidate_count"] for r in patched], [2, 1, 0])
        # The input rows are not mutated in place.
        self.assertNotIn("feasible_candidate_count", rows[0])

    def test_no_pool_reports_zero_not_a_guess(self) -> None:
        loop = _loop()
        rows = [{"region_id": "r_a", "status": "UNOBSERVED"}]
        patched = loop._with_region_reachability(rows)
        self.assertEqual(patched[0]["feasible_candidate_count"], 0)
        self.assertEqual(patched[0]["status"], "UNOBSERVED")

    def test_unknown_region_ids_are_not_credited(self) -> None:
        loop = _loop()
        loop._last_pool_for_history = SimpleNamespace(
            candidates=[self._candidate(("r_missing",), True)]
        )
        patched = loop._with_region_reachability([{"region_id": "r_a"}])
        self.assertEqual(patched[0]["feasible_candidate_count"], 0)


class TestLoopResultSerialization(unittest.TestCase):
    def test_generic_stage_reports_reach_the_artifact_dict(self) -> None:
        result = LoopResultV2(termination={"code": "STOP_UNCERTAIN"})
        self.assertIn("generic_stage_reports", result.as_dict())


if __name__ == "__main__":
    unittest.main()
