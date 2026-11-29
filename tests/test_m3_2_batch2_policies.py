"""Tests for the M3-2 batch-2 deterministic decision policies.

Every decision produced in these tests is checked with
``validate_decision(decision, context) == []`` so the policy layer cannot drift
away from the frozen VLM contract.  Contexts are built directly (no Isaac, no
GT, no file IO) with candidate ids and ``region_hint["patch_ids"]`` consistent.
"""

from __future__ import annotations

import json
import unittest

from agent_harness.policies import (
    COMPLETENESS_DEFECT_SCORE,
    DECISION_PRIORITY,
    MAX_TARGET_PATCHES,
    RELIABILITY_DEFECT_SCORE,
    REQUIRED_STOP_METRICS,
    UNRELIABLE_PATCH_FRACTION_THRESHOLD,
    DecisionPolicy,
    LegacyGreedyPolicy,
    MockGlobalAgent,
    UtilityWeights,
    make_policy,
)
from agent_harness.vlm_contracts import (
    FORBIDDEN_CONTROL_FIELDS,
    VLM_CONTRACT_VERSION,
    CandidateProposal,
    EvidenceFamily,
    EvidenceSummary,
    ObservationRef,
    ScanAction,
    ScanContext,
    validate_context,
    validate_decision,
)

MAP_VERSION = 7


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def entry(value, unit="ratio", availability="available"):
    return {"value": value, "unit": unit, "availability": availability}


def pose(translation=(0.0, 0.0, 0.0)):
    x, y, z = (float(value) for value in translation)
    return (
        (1.0, 0.0, 0.0, x),
        (0.0, 1.0, 0.0, y),
        (0.0, 0.0, 1.0, z),
        (0.0, 0.0, 0.0, 1.0),
    )


def make_candidate(
    candidate_id,
    *,
    total_gain=10.0,
    surface_gain=10,
    translation=(0.0, 0.0, 1.0),
    target_patch_ids=(),
    frontier_ids=(),
    feasible=True,
):
    return CandidateProposal(
        candidate_id=candidate_id,
        camera_pose_world_optical=pose(translation),
        predicted_surface_gain=int(surface_gain),
        predicted_free_unknown_gain=0,
        predicted_total_gain=float(total_gain),
        target_patch_ids=tuple(target_patch_ids),
        frontier_ids=tuple(frontier_ids),
        feasible=feasible,
    )


GOOD_COMPLETENESS = {"completeness_score": entry(0.90)}
GOOD_RELIABILITY = {"reliability_score": entry(0.85), "unreliable_patch_fraction": entry(0.0)}
GOOD_EXPLORATION = {
    "undone_surface_fraction": entry(0.02),
    "surface_frontier_voxels": entry(0, "count"),
    "unexplored_direction_fraction": entry(0.0),
    "free_unknown_frontier_voxels": entry(0, "count"),
}


def exploration_aggregates(
    *,
    undone=0.02,
    surface_frontier=0,
    unexplored=0.0,
    free_unknown=0,
):
    return {
        "undone_surface_fraction": entry(undone),
        "surface_frontier_voxels": entry(surface_frontier, "count"),
        "unexplored_direction_fraction": entry(unexplored),
        "free_unknown_frontier_voxels": entry(free_unknown, "count"),
    }


def make_context(
    *,
    map_version=MAP_VERSION,
    completeness=None,
    reliability=None,
    exploration=None,
    worst_patches=None,
    unavailable=None,
    candidates=(),
    patch_ids=(),
    frontier_ids=(),
    camera_translation=(0.0, 0.0, 0.0),
):
    worst_patches = dict(worst_patches or {})
    unavailable = dict(unavailable or {})

    def summary(family, aggregates):
        return EvidenceSummary(
            family=family,
            aggregates=dict(aggregates),
            worst_patches=tuple(worst_patches.get(family.value, ())),
            unavailable_metrics=tuple(unavailable.get(family.value, ())),
        )

    return ScanContext(
        contract_version=VLM_CONTRACT_VERSION,
        episode_id="ep_test",
        run_id="run_test",
        decision_step=3,
        map_version=int(map_version),
        observation=ObservationRef(
            observation_id="obs_000003",
            simulation_frame_id=33,
            depth_artifact="episodes/ep_test/observations/obs_000003/arrays.npz",
        ),
        camera_pose_world_optical={"matrix": pose(camera_translation)},
        robot_state={},
        accumulated_cloud_ref=None,
        accumulated_point_count=128,
        render_refs=(),
        evidence={
            "completeness": summary(
                EvidenceFamily.COMPLETENESS,
                GOOD_COMPLETENESS if completeness is None else completeness,
            ),
            "reliability": summary(
                EvidenceFamily.RELIABILITY,
                GOOD_RELIABILITY if reliability is None else reliability,
            ),
            "exploration": summary(
                EvidenceFamily.EXPLORATION,
                GOOD_EXPLORATION if exploration is None else exploration,
            ),
        },
        candidate_proposals=tuple(candidates),
        observation_history=(),
        region_hint={"patch_ids": tuple(patch_ids), "frontier_ids": tuple(frontier_ids)},
    )


def assert_valid(test, decision, context):
    errors = validate_decision(decision, context)
    test.assertEqual(errors, [], msg=f"{decision.action.value} rejected: {errors}")
    test.assertEqual(decision.based_on_map_version, context.map_version)


def assert_no_control_wording(test, decision):
    text = json.dumps(decision.as_dict(), sort_keys=True).lower()
    hits = [fragment for fragment in FORBIDDEN_CONTROL_FIELDS if fragment in text]
    test.assertEqual(hits, [], msg=f"decision leaks control-like wording: {hits}")


def aggregate_lookup(context, name):
    for summary in context.evidence.values():
        if name in summary.aggregates:
            payload = summary.aggregates[name]
            if isinstance(payload, dict):
                return payload.get("value")
            return payload
    raise AssertionError(f"aggregate {name!r} not in context")


def branch_contexts():
    """One context per priority branch plus the two no-candidate outcomes."""

    reliability_defect = make_context(
        completeness={"completeness_score": entry(0.40)},
        worst_patches={"reliability": ({"patch_id": "p001", "reliability_score": 0.30},)},
        patch_ids=("p001", "p002"),
        candidates=(make_candidate("cand_target", target_patch_ids=("p001",)),),
    )
    completeness_defect = make_context(
        completeness={"completeness_score": entry(0.55)},
        exploration=exploration_aggregates(undone=0.30),
        worst_patches={
            "completeness": (
                {"patch_id": "p010", "status": "under_sampled", "completeness_score": 0.35},
            )
        },
        patch_ids=("p010",),
        candidates=(make_candidate("cand_high", surface_gain=50, total_gain=60),),
    )
    exploration = make_context(
        reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
        exploration=exploration_aggregates(undone=0.02, surface_frontier=120, unexplored=0.20),
        candidates=(make_candidate("cand_big", total_gain=40),),
    )
    utility = make_context(
        reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
        candidates=(make_candidate("cand_near", translation=(1.0, 0.0, 0.0)),),
    )
    complete_stop = make_context(candidates=(make_candidate("cand_a"),))
    incomplete = make_context(
        completeness={"completeness_score": entry(0.40)},
        exploration=exploration_aggregates(undone=0.55),
        candidates=(),
    )
    return {
        "reliability_defect": reliability_defect,
        "completeness_defect": completeness_defect,
        "exploration": exploration,
        "utility": utility,
        "complete_stop": complete_stop,
        "incomplete": incomplete,
    }


# ---------------------------------------------------------------------------
# utility
# ---------------------------------------------------------------------------


class TestUtilityWeights(unittest.TestCase):
    def test_linear_formula_exact(self):
        weights = UtilityWeights()
        candidate = make_candidate("cand_a")
        score = weights.utility_score(
            candidate,
            quality_priority=0.5,
            normalized_gain=0.4,
            normalized_motion_cost=0.2,
            execution_risk=0.1,
        )
        # 1*0.4 + 2*0.5 - 0.5*0.2 - 0.5*0.1 = 1.25
        self.assertAlmostEqual(score, 1.25, places=12)

    def test_feature_signs(self):
        weights = UtilityWeights()
        candidate = make_candidate("cand_a")
        base = dict(
            quality_priority=0.2,
            normalized_gain=0.5,
            normalized_motion_cost=0.5,
            execution_risk=0.5,
        )
        baseline = weights.utility_score(candidate, **base)
        self.assertGreater(
            weights.utility_score(candidate, **{**base, "normalized_gain": 0.9}), baseline
        )
        self.assertGreater(
            weights.utility_score(candidate, **{**base, "quality_priority": 0.9}), baseline
        )
        self.assertLess(
            weights.utility_score(candidate, **{**base, "normalized_motion_cost": 0.9}), baseline
        )
        self.assertLess(
            weights.utility_score(candidate, **{**base, "execution_risk": 0.9}), baseline
        )

    def test_documented_default_values(self):
        weights = UtilityWeights()
        self.assertEqual(
            (
                weights.surface_gain_weight,
                weights.quality_priority_weight,
                weights.motion_cost_weight,
                weights.risk_weight,
                weights.min_total_gain,
            ),
            (1.0, 2.0, 0.5, 0.5, 1.0),
        )

    def test_non_finite_weight_rejected(self):
        with self.assertRaises(ValueError):
            UtilityWeights(risk_weight=float("nan"))


# ---------------------------------------------------------------------------
# priority branches
# ---------------------------------------------------------------------------


class TestMockGlobalAgentBranches(unittest.TestCase):
    def setUp(self):
        self.agent = MockGlobalAgent()

    def test_priority_a_verify_region_for_reliability_defect(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            reliability={"reliability_score": entry(0.80), "unreliable_patch_fraction": entry(0.02)},
            worst_patches={
                "reliability": (
                    {"patch_id": "p001", "status": "unreliable", "reliability_score": 0.30},
                )
            },
            patch_ids=("p001", "p002"),
            candidates=(make_candidate("cand_other", target_patch_ids=("p002",)),),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.VERIFY_REGION)
        self.assertEqual(decision.target_patch_ids, ("p001",))
        assert_valid(self, decision, context)

    def test_priority_a_select_view_for_candidate_targeting_defect(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            worst_patches={
                "reliability": ({"patch_id": "p001", "reliability_score": 0.30},)
            },
            patch_ids=("p001", "p002"),
            candidates=(
                make_candidate("cand_target", target_patch_ids=("p001",)),
                make_candidate("cand_higher_gain", total_gain=99.0, surface_gain=99),
            ),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.SELECT_VIEW)
        self.assertEqual(decision.candidate_id, "cand_target")
        self.assertEqual(decision.target_patch_ids, ("p001",))
        assert_valid(self, decision, context)

    def test_priority_a_unreliable_fraction_triggers_verification(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            reliability={"reliability_score": entry(0.70), "unreliable_patch_fraction": entry(0.25)},
            worst_patches={
                "reliability": (
                    {"patch_id": "p003", "status": "well_observed", "reliability_score": 0.55},
                )
            },
            patch_ids=("p003",),
            candidates=(make_candidate("cand_a"),),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.VERIFY_REGION)
        self.assertEqual(decision.target_patch_ids, ("p003",))
        assert_valid(self, decision, context)

    def test_priority_a_wins_over_completeness(self):
        context = make_context(
            completeness={"completeness_score": entry(0.30)},
            worst_patches={
                "reliability": ({"patch_id": "p001", "reliability_score": 0.20},),
                "completeness": (
                    {"patch_id": "p010", "status": "under_sampled", "completeness_score": 0.20},
                ),
            },
            patch_ids=("p001", "p010"),
            candidates=(make_candidate("cand_a", target_patch_ids=("p010",)),),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.VERIFY_REGION)
        self.assertEqual(decision.target_patch_ids, ("p001",))
        assert_valid(self, decision, context)

    def test_priority_b_under_sampled_picks_highest_surface_gain(self):
        context = make_context(
            completeness={"completeness_score": entry(0.55)},
            exploration=exploration_aggregates(undone=0.30),
            worst_patches={
                "completeness": (
                    {"patch_id": "p010", "status": "under_sampled", "completeness_score": 0.35},
                )
            },
            patch_ids=("p010",),
            candidates=(
                make_candidate("cand_low", surface_gain=5, total_gain=6),
                make_candidate("cand_high", surface_gain=50, total_gain=60),
            ),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.SELECT_VIEW)
        self.assertEqual(decision.candidate_id, "cand_high")
        assert_valid(self, decision, context)

    def test_priority_b_prefers_candidate_targeting_defect(self):
        context = make_context(
            completeness={"completeness_score": entry(0.55)},
            exploration=exploration_aggregates(undone=0.30),
            worst_patches={
                "completeness": (
                    {"patch_id": "p010", "status": "under_sampled", "completeness_score": 0.35},
                )
            },
            patch_ids=("p010",),
            candidates=(
                make_candidate("cand_high", surface_gain=50, total_gain=60),
                make_candidate("cand_target", surface_gain=5, total_gain=6, target_patch_ids=("p010",)),
            ),
        )
        decision = self.agent.decide(context)
        self.assertEqual(decision.candidate_id, "cand_target")
        self.assertEqual(decision.target_patch_ids, ("p010",))
        assert_valid(self, decision, context)

    def test_priority_b_aggregate_gap_without_patch_defects(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            exploration=exploration_aggregates(undone=0.55),
            candidates=(
                make_candidate("cand_low", surface_gain=5, total_gain=6),
                make_candidate("cand_high", surface_gain=50, total_gain=60),
            ),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.SELECT_VIEW)
        self.assertEqual(decision.candidate_id, "cand_high")
        assert_valid(self, decision, context)

    def test_priority_c_unexplored_frontier_picks_largest_total_gain(self):
        context = make_context(
            reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
            exploration=exploration_aggregates(
                undone=0.02, surface_frontier=120, unexplored=0.20, free_unknown=5
            ),
            candidates=(
                make_candidate("cand_small", total_gain=5, surface_gain=5),
                make_candidate("cand_big", total_gain=40, surface_gain=1),
            ),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.SELECT_VIEW)
        self.assertEqual(decision.candidate_id, "cand_big")
        assert_valid(self, decision, context)

    def test_priority_d_utility_prefers_near_candidate(self):
        context = make_context(
            reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
            candidates=(
                make_candidate("cand_far", translation=(10.0, 0.0, 0.0)),
                make_candidate("cand_near", translation=(1.0, 0.0, 0.0)),
            ),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.SELECT_VIEW)
        self.assertEqual(decision.candidate_id, "cand_near")
        assert_valid(self, decision, context)

    def test_priority_d_risk_penalty_breaks_tie(self):
        context = make_context(
            reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
            candidates=(
                # Lexicographically smaller, but feasibility is unknown -> risk 0.5.
                make_candidate("cand_a_unknown", feasible=None),
                make_candidate("cand_b_ok", feasible=True),
            ),
        )
        decision = self.agent.decide(context)
        self.assertEqual(decision.candidate_id, "cand_b_ok")
        assert_valid(self, decision, context)

    def test_tie_break_is_candidate_id_ascending(self):
        context = make_context(
            reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
            candidates=(make_candidate("cand_b"), make_candidate("cand_a")),
        )
        first = self.agent.decide(context)
        second = self.agent.decide(make_context(
            reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
            candidates=(make_candidate("cand_a"), make_candidate("cand_b")),
        ))
        self.assertEqual(first.candidate_id, "cand_a")
        self.assertEqual(second.candidate_id, "cand_a")
        assert_valid(self, first, context)

    def test_candidate_order_does_not_change_decision(self):
        aggregates = {
            "reliability": {"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)}
        }
        candidates = (make_candidate("cand_b"), make_candidate("cand_a"))
        forward = self.agent.decide(make_context(candidates=candidates, **aggregates))
        backward = self.agent.decide(make_context(candidates=tuple(reversed(candidates)), **aggregates))
        self.assertEqual(forward.as_dict(), backward.as_dict())


# ---------------------------------------------------------------------------
# stop / uncertain
# ---------------------------------------------------------------------------


class TestStopAndUncertain(unittest.TestCase):
    def setUp(self):
        self.agent = MockGlobalAgent()

    def test_stop_when_targets_met_even_with_candidates(self):
        context = make_context(candidates=(make_candidate("cand_a", total_gain=100.0),))
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.STOP_PROPOSED)
        self.assertIsNotNone(decision.stop_evidence)
        self.assertEqual(decision.stop_evidence.blocking_conditions, ())
        self.assertAlmostEqual(decision.stop_evidence.remaining_undone_fraction, 0.02)
        self.assertEqual(decision.stop_evidence.remaining_unknown_frontier_count, 0)
        assert_valid(self, decision, context)

    def test_no_candidates_complete_stop(self):
        context = make_context(candidates=())
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.STOP_PROPOSED)
        self.assertEqual(decision.stop_evidence.blocking_conditions, ())
        assert_valid(self, decision, context)

    def test_no_candidates_incomplete_uncertain(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            exploration=exploration_aggregates(undone=0.55),
            candidates=(),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.UNCERTAIN)
        self.assertIn("completeness_score", decision.uncertainty_reason)
        self.assertTrue(decision.uncertainty_reason)
        assert_valid(self, decision, context)

    def test_no_candidates_missing_evidence_uncertain(self):
        context = make_context(completeness={}, reliability={}, exploration={}, candidates=())
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.UNCERTAIN)
        for name in REQUIRED_STOP_METRICS:
            self.assertIn(name, decision.uncertainty_reason)
        assert_valid(self, decision, context)

    def test_threshold_boundary_exact_values_stop(self):
        context = make_context(
            completeness={"completeness_score": entry(0.75)},
            reliability={
                "reliability_score": entry(0.60),
                "unreliable_patch_fraction": entry(UNRELIABLE_PATCH_FRACTION_THRESHOLD),
            },
            exploration=exploration_aggregates(undone=0.10),
            candidates=(),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.STOP_PROPOSED)
        assert_valid(self, decision, context)

    def test_threshold_boundary_just_below_does_not_stop(self):
        just_below = make_context(
            completeness={"completeness_score": entry(0.7499)},
            candidates=(),
        )
        decision = self.agent.decide(just_below)
        self.assertIsNot(decision.action, ScanAction.STOP_PROPOSED)
        self.assertIs(decision.action, ScanAction.UNCERTAIN)
        assert_valid(self, decision, just_below)

    def test_low_gain_candidates_yield_uncertain(self):
        context = make_context(
            reliability={"reliability_score": entry(0.50), "unreliable_patch_fraction": entry(0.0)},
            candidates=(make_candidate("cand_tiny", total_gain=0.5),),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.UNCERTAIN)
        self.assertIn("min_total_gain", decision.uncertainty_reason)
        assert_valid(self, decision, context)

    def test_partial_evidence_does_not_raise(self):
        context = make_context(
            completeness={"completeness_score": entry(0.90)},
            reliability={},
            exploration={},
            candidates=(),
        )
        decision = self.agent.decide(context)
        self.assertIs(decision.action, ScanAction.UNCERTAIN)
        assert_valid(self, decision, context)


# ---------------------------------------------------------------------------
# claims, versions and vocab discipline
# ---------------------------------------------------------------------------


class TestDecisionEvidence(unittest.TestCase):
    def setUp(self):
        self.agent = MockGlobalAgent()

    def test_fixture_context_is_contract_valid(self):
        context = make_context(candidates=(make_candidate("cand_a"),))
        self.assertEqual(validate_context(context), [])

    def test_claims_cite_real_aggregate_values(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            exploration=exploration_aggregates(undone=0.55),
            candidates=(make_candidate("cand_a", surface_gain=20),),
        )
        decision = self.agent.decide(context)
        self.assertTrue(decision.claims)
        for claim in decision.claims:
            self.assertEqual(claim.source, "evidence_snapshot")
            self.assertAlmostEqual(
                claim.value, aggregate_lookup(context, claim.metric_id), places=12
            )
            self.assertIsNotNone(claim.threshold)
        assert_valid(self, decision, context)

    def test_based_on_map_version_tracks_context(self):
        for map_version in (0, 3, 42):
            context = make_context(
                map_version=map_version, candidates=(make_candidate("cand_a"),)
            )
            decision = self.agent.decide(context)
            self.assertEqual(decision.based_on_map_version, map_version)
            assert_valid(self, decision, context)

    def test_ids_always_come_from_context(self):
        for label, context in branch_contexts().items():
            decision = self.agent.decide(context)
            known_candidates = {candidate.candidate_id for candidate in context.candidate_proposals}
            known_patches = set(context.region_hint.get("patch_ids") or ())
            if decision.candidate_id is not None:
                self.assertIn(decision.candidate_id, known_candidates, msg=label)
            for patch_id in decision.target_patch_ids:
                self.assertIn(patch_id, known_patches, msg=label)
            assert_valid(self, decision, context)

    def test_no_control_like_wording(self):
        for label, context in branch_contexts().items():
            decision = self.agent.decide(context)
            assert_no_control_wording(self, decision)

    def test_context_is_not_mutated(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            candidates=(make_candidate("cand_a", target_patch_ids=("p1",)),),
            patch_ids=("p1",),
        )
        before = context.as_dict()
        self.agent.decide(context)
        self.assertEqual(before, context.as_dict())

    def test_repeat_is_bit_identical(self):
        context = make_context(candidates=(make_candidate("cand_a"),))
        first = self.agent.decide(context).as_dict()
        second = self.agent.decide(context).as_dict()
        self.assertEqual(first, second)


# ---------------------------------------------------------------------------
# legacy adapter + factory
# ---------------------------------------------------------------------------


class TestLegacyGreedyPolicy(unittest.TestCase):
    def test_pose_path_selects_view(self):
        seen = []

        def planner(context):
            seen.append(context)
            return pose((1.0, 2.0, 3.0)), {"note": "ok"}

        policy = LegacyGreedyPolicy(planner)
        context = make_context()
        decision = policy.decide(context)
        self.assertIs(decision.action, ScanAction.SELECT_VIEW)
        self.assertIsNone(decision.candidate_id)
        self.assertEqual(decision.suggested_camera_pose_world_optical, pose((1.0, 2.0, 3.0)))
        self.assertEqual(decision.rationale, "legacy local greedy planner")
        self.assertTrue(decision.claims)
        self.assertIs(seen[0], context)
        assert_valid(self, decision, context)

    def test_none_path_uncertain(self):
        policy = LegacyGreedyPolicy(lambda context: (None, {"reason": "no improvement"}))
        context = make_context()
        decision = policy.decide(context)
        self.assertIs(decision.action, ScanAction.UNCERTAIN)
        self.assertEqual(decision.uncertainty_reason, "legacy planner returned no view")
        assert_valid(self, decision, context)

    def test_numpy_like_pose_is_converted(self):
        class ArrayLike:
            def tolist(self):
                return [[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

        decision = LegacyGreedyPolicy(lambda context: (ArrayLike(), {})).decide(make_context())
        self.assertEqual(decision.suggested_camera_pose_world_optical[0][3], 0.5)
        assert_valid(self, decision, make_context())

    def test_malformed_planner_output_rejected(self):
        policy = LegacyGreedyPolicy(lambda context: (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), {}))
        with self.assertRaises(ValueError):
            policy.decide(make_context())
        with self.assertRaises(TypeError):
            LegacyGreedyPolicy("not callable")

    def test_factory(self):
        mock = make_policy("mock")
        self.assertIsInstance(mock, MockGlobalAgent)
        self.assertIsInstance(mock, DecisionPolicy)
        legacy = make_policy("legacy", planner=lambda context: (pose(), {}))
        self.assertIsInstance(legacy, LegacyGreedyPolicy)
        with self.assertRaises(ValueError):
            make_policy("unknown")
        with self.assertRaises(ValueError):
            make_policy("legacy")


# ---------------------------------------------------------------------------
# malformed evidence
# ---------------------------------------------------------------------------


class TestMalformedEvidence(unittest.TestCase):
    def test_nested_patch_metric_shape_is_accepted(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            worst_patches={
                "reliability": (
                    {
                        "patch_id": "p001",
                        "status": "unreliable",
                        "reliability": {
                            "reliability_score": entry(0.2),
                        },
                    },
                )
            },
            patch_ids=("p001",),
            candidates=(make_candidate("cand_other"),),
        )
        decision = MockGlobalAgent().decide(context)
        self.assertIs(decision.action, ScanAction.VERIFY_REGION)
        self.assertEqual(decision.target_patch_ids, ("p001",))
        assert_valid(self, decision, context)

    def test_junk_worst_patch_entries_are_ignored(self):
        context = make_context(
            completeness={"completeness_score": entry(0.40)},
            worst_patches={"reliability": ({"oops": 1}, "junk", 42, None)},
            candidates=(make_candidate("cand_a"),),
        )
        decision = MockGlobalAgent().decide(context)
        self.assertIs(decision.action, ScanAction.SELECT_VIEW)
        assert_valid(self, decision, context)

    def test_raw_numeric_aggregates_are_accepted(self):
        context = make_context(
            completeness={"completeness_score": 0.90},
            reliability={"reliability_score": 0.85},
            exploration={"undone_surface_fraction": 0.02},
            candidates=(),
        )
        decision = MockGlobalAgent().decide(context)
        self.assertIs(decision.action, ScanAction.STOP_PROPOSED)
        assert_valid(self, decision, context)

    def test_bad_agent_configuration_rejected(self):
        with self.assertRaises(ValueError):
            MockGlobalAgent(stop_min_completeness=1.5)
        with self.assertRaises(ValueError):
            MockGlobalAgent(stop_max_undone=float("inf"))


class TestDecisionMatrixSweep(unittest.TestCase):
    """Cross-product of evidence states: every answer must still be contract-valid."""

    def test_every_combination_is_contract_valid(self):
        agent = MockGlobalAgent()
        aggregate_options = (
            ({"completeness_score": entry(0.90)}, GOOD_RELIABILITY, GOOD_EXPLORATION),
            ({"completeness_score": entry(0.40)}, GOOD_RELIABILITY, exploration_aggregates(undone=0.55)),
            ({}, {}, {}),
            (
                {"completeness_score": entry(0.75)},
                {"reliability_score": entry(0.60), "unreliable_patch_fraction": entry(0.0)},
                exploration_aggregates(undone=0.10),
            ),
        )
        patch_options = (
            {},
            {"reliability": ({"patch_id": "p001", "reliability_score": 0.2},)},
            {
                "completeness": (
                    {"patch_id": "p002", "status": "under_sampled", "completeness_score": 0.2},
                )
            },
        )
        candidate_options = (
            (),
            (make_candidate("cand_a"),),
            (
                make_candidate("cand_a", target_patch_ids=("p001",)),
                make_candidate("cand_b", total_gain=30.0),
            ),
            (
                make_candidate("cand_far", translation=(5.0, 0.0, 0.0)),
                make_candidate("cand_near", translation=(1.0, 0.0, 0.0)),
            ),
        )
        checked = 0
        for completeness, reliability, exploration in aggregate_options:
            for worst_patches in patch_options:
                for candidates in candidate_options:
                    for patch_ids in ((), ("p001", "p002")):
                        context = make_context(
                            completeness=completeness,
                            reliability=reliability,
                            exploration=exploration,
                            worst_patches=worst_patches,
                            candidates=candidates,
                            patch_ids=patch_ids,
                            frontier_ids=("f001",),
                        )
                        decision = agent.decide(context)
                        assert_valid(self, decision, context)
                        assert_no_control_wording(self, decision)
                        checked += 1
        self.assertEqual(checked, 4 * 3 * 4 * 2)


class TestModuleMetadata(unittest.TestCase):
    def test_priority_table_documented(self):
        self.assertEqual(DECISION_PRIORITY[0], "reliability_defect")
        self.assertIn("stop_or_uncertain", DECISION_PRIORITY)

    def test_thresholds_are_sane(self):
        self.assertLess(RELIABILITY_DEFECT_SCORE, 1.0)
        self.assertLess(COMPLETENESS_DEFECT_SCORE, 1.0)
        self.assertGreaterEqual(UNRELIABLE_PATCH_FRACTION_THRESHOLD, 0.0)
        self.assertGreaterEqual(MAX_TARGET_PATCHES, 1)


if __name__ == "__main__":
    unittest.main()
