"""Tests for :mod:`agent_harness.stop_guard` (M3-2 batch 2).

No Isaac, no simulator, no ground truth: every context is a plain
:class:`ScanContext` built in-process, exactly as a context builder would hand
it to the guard.  Coverage map (label -> test class):

(a) rule 1 budget is not completion ........... TestRuleOneBudget
(b) rule 2 execution-failure window ........... TestRuleTwoExecutionFailure
(c) rule 3 no feasible view ................... TestRuleThreeNoFeasibleView
(d) rule 4 missing evidence -> uncertain ...... TestRuleFourUncertain
(e) rule 5 completion + boundaries ............ TestCompletion
(f) rule 6 continue names blockers ............ TestCompletion
(g) malformed evidence never raises ........... TestMalformedEvidence
(h) aggregate dict / raw / MetricValue forms .. TestAggregateForms
(i) report shape, determinism, no GT .......... TestReportShape
(j) config defaults + overrides ............... TestConfig

Run::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest discover -s tests -p "test_m3_2_batch2_stop_guard.py" -t .
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import unittest

from agent_harness import stop_guard
from agent_harness.evidence.contracts import Availability, MetricValue
from agent_harness.stop_guard import StopGuard, StopGuardConfig, StopStatus
from agent_harness.vlm_contracts import (
    VLM_CONTRACT_VERSION,
    EvidenceFamily,
    EvidenceSummary,
    ObservationRef,
    ScanContext,
    validate_context,
)

FAMILY_ORDER = ("completeness", "reliability", "exploration")

FAMILY_OF = {
    "completeness_score": "completeness",
    "reliability_score": "reliability",
    "unreliable_patch_fraction": "reliability",
    "undone_surface_fraction": "exploration",
    "unexplored_direction_fraction": "exploration",
    "surface_frontier_voxels": "exploration",
    "free_unknown_frontier_voxels": "exploration",
}

COUNT_METRICS = {"surface_frontier_voxels", "free_unknown_frontier_voxels"}

GOOD_VALUES = {
    "completeness_score": 0.80,
    "reliability_score": 0.70,
    "undone_surface_fraction": 0.05,
    "unexplored_direction_fraction": 0.10,
    "unreliable_patch_fraction": 0.05,
    "surface_frontier_voxels": 100.0,
    "free_unknown_frontier_voxels": 1000.0,
}


def _unit(metric: str) -> str:
    return "count" if metric in COUNT_METRICS else "ratio"


def _entry(metric: str, value: float | None, form: str):
    """One aggregate entry in the requested input form."""

    if form == "raw":
        return None if value is None else float(value)
    if form == "metric":
        if value is None:
            return MetricValue(
                name=metric, value=None, unit=_unit(metric), valid_range=(0.0, None),
                availability=Availability.UNAVAILABLE, provenance="test.metric.v1",
                unavailable_reason="synthetic unavailable metric",
            )
        return MetricValue(
            name=metric, value=float(value), unit=_unit(metric), valid_range=(0.0, None),
            availability=Availability.AVAILABLE, provenance="test.metric.v1",
        )
    availability = Availability.AVAILABLE if value is not None else Availability.UNAVAILABLE
    if form == "enum":
        return {"value": None if value is None else float(value), "unit": _unit(metric),
                "availability": availability}
    return {
        "value": None if value is None else float(value),
        "unit": _unit(metric),
        "availability": availability.value,
    }


def _context(evidence, *, gt_present: bool = False) -> ScanContext:
    return ScanContext(
        contract_version=VLM_CONTRACT_VERSION,
        episode_id="ep_test",
        run_id="run_test",
        decision_step=3,
        map_version=7,
        observation=ObservationRef(
            observation_id="obs_0003",
            simulation_frame_id=42,
            depth_artifact="frames/0003/sensor.npz",
        ),
        camera_pose_world_optical={"position_m": [0.0, 0.0, 1.0]},
        robot_state={"base_pose": [0.0, 0.0, 0.0]},
        accumulated_cloud_ref=None,
        accumulated_point_count=1234,
        render_refs=(),
        evidence=evidence,
        candidate_proposals=(),
        observation_history=(),
        gt_present=gt_present,
    )


def build_context(
    values: dict[str, float | None] | None = None,
    *,
    form: str = "dict",
    declared_unavailable: dict[str, tuple[str, ...]] | None = None,
    gt_present: bool = False,
) -> ScanContext:
    """Build a valid ScanContext from the given metric values (defaults are good)."""

    values = dict(GOOD_VALUES if values is None else values)
    aggregates: dict[str, dict[str, object]] = {family: {} for family in FAMILY_ORDER}
    for metric, value in values.items():
        aggregates[FAMILY_OF[metric]][metric] = _entry(metric, value, form)
    declared = declared_unavailable or {}
    evidence = {
        family: EvidenceSummary(
            family=EvidenceFamily(family),
            aggregates=aggregates[family],
            unavailable_metrics=tuple(declared.get(family, ())),
        )
        for family in FAMILY_ORDER
    }
    return _context(evidence, gt_present=gt_present)


def build_mapping_context(values: dict[str, float] | None = None) -> ScanContext:
    """Evidence summaries as plain mappings (not EvidenceSummary objects)."""

    values = dict(GOOD_VALUES if values is None else values)
    aggregates: dict[str, dict[str, object]] = {family: {} for family in FAMILY_ORDER}
    for metric, value in values.items():
        aggregates[FAMILY_OF[metric]][metric] = _entry(metric, value, "dict")
    evidence = {family: {"aggregates": aggregates[family]} for family in FAMILY_ORDER}
    return _context(evidence)


class StopGuardTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = StopGuard()

    def evaluate(self, context, **overrides):
        kwargs = dict(
            remaining_steps=5,
            feasible_candidate_count=3,
            best_candidate_gain=1.0,
            recent_execution_failures=0,
        )
        kwargs.update(overrides)
        return self.guard.evaluate(context, **kwargs)


class TestRuleOneBudget(StopGuardTestCase):
    def test_budget_exhausted_is_not_completion(self) -> None:
        report = self.evaluate(build_context(), budget_exhausted=True)
        self.assertIs(report.status, StopStatus.STOP_BUDGET)
        self.assertFalse(report.allowed)
        self.assertIn("NOT completion", report.summary)
        self.assertIn("not_completion", report.reasons)

    def test_zero_remaining_steps_counts_as_budget(self) -> None:
        report = self.evaluate(build_context(), remaining_steps=0)
        self.assertIs(report.status, StopStatus.STOP_BUDGET)
        self.assertFalse(report.allowed)

    def test_budget_precedes_every_other_rule(self) -> None:
        report = self.evaluate(
            build_context(),
            remaining_steps=0,
            budget_exhausted=True,
            recent_execution_failures=9,
            feasible_candidate_count=0,
            no_feasible_candidates=True,
        )
        self.assertIs(report.status, StopStatus.STOP_BUDGET)

    def test_budget_ending_never_sets_allowed(self) -> None:
        report = self.evaluate(build_context(), budget_exhausted=True, best_candidate_gain=None)
        self.assertFalse(report.allowed)


class TestRuleTwoExecutionFailure(StopGuardTestCase):
    def test_failure_threshold_stops(self) -> None:
        report = self.evaluate(build_context(), recent_execution_failures=2)
        self.assertIs(report.status, StopStatus.STOP_EXECUTION_FAILURE)
        self.assertFalse(report.allowed)
        self.assertIn("not a completion claim", report.summary)

    def test_below_failure_threshold_does_not_stop(self) -> None:
        report = self.evaluate(build_context(), recent_execution_failures=1)
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)
        self.assertTrue(report.allowed)

    def test_failure_precedes_no_feasible_view(self) -> None:
        report = self.evaluate(
            build_context(),
            recent_execution_failures=2,
            feasible_candidate_count=0,
            no_feasible_candidates=True,
        )
        self.assertIs(report.status, StopStatus.STOP_EXECUTION_FAILURE)


class TestRuleThreeNoFeasibleView(StopGuardTestCase):
    def test_flag_stops(self) -> None:
        report = self.evaluate(build_context(), no_feasible_candidates=True, feasible_candidate_count=4)
        self.assertIs(report.status, StopStatus.STOP_NO_FEASIBLE_VIEW)
        self.assertFalse(report.allowed)
        self.assertIn("not a completion claim", report.summary)

    def test_zero_feasible_count_stops(self) -> None:
        report = self.evaluate(build_context(), feasible_candidate_count=0)
        self.assertIs(report.status, StopStatus.STOP_NO_FEASIBLE_VIEW)

    def test_positive_feasible_count_allows_completion(self) -> None:
        report = self.evaluate(build_context(), feasible_candidate_count=1)
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)

    def test_no_view_precedes_missing_evidence(self) -> None:
        report = self.guard.evaluate(
            None,
            remaining_steps=4,
            feasible_candidate_count=0,
            best_candidate_gain=None,
            recent_execution_failures=0,
            no_feasible_candidates=True,
        )
        self.assertIs(report.status, StopStatus.STOP_NO_FEASIBLE_VIEW)


class TestRuleFourUncertain(StopGuardTestCase):
    def test_missing_quality_metric_is_uncertain_not_complete(self) -> None:
        values = dict(GOOD_VALUES)
        values.pop("completeness_score")
        report = self.evaluate(build_context(values))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        self.assertFalse(report.allowed)
        self.assertIn("completeness_score", report.unavailable_metrics)
        self.assertIn("refusing to claim completion", report.summary)
        self.assertIsNone(report.metrics_used["completeness_score"])
        self.assertTrue(any("completeness_score" in item for item in report.blocking_conditions))

    def test_all_metrics_missing_lists_all_seven(self) -> None:
        report = self.evaluate(build_context({}))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        for metric in FAMILY_OF:
            self.assertIn(metric, report.unavailable_metrics)
            self.assertIsNone(report.metrics_used[metric])

    def test_unavailable_aggregate_is_missing(self) -> None:
        report = self.evaluate(build_context(dict(GOOD_VALUES, reliability_score=None)))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        self.assertIn("reliability_score", report.unavailable_metrics)

    def test_declared_unavailable_overrides_numeric_aggregate(self) -> None:
        context = build_context(
            declared_unavailable={"completeness": ("completeness.completeness_score",)}
        )
        report = self.evaluate(context)
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        self.assertIn("completeness.completeness_score", report.unavailable_metrics)

    def test_context_none_does_not_raise(self) -> None:
        report = self.guard.evaluate(
            None,
            remaining_steps=3,
            feasible_candidate_count=2,
            best_candidate_gain=1.0,
            recent_execution_failures=0,
        )
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        self.assertTrue(report.evidence)
        self.assertTrue(any("evidence missing" in line for line in report.evidence))


class TestCompletion(StopGuardTestCase):
    def test_all_thresholds_pass(self) -> None:
        report = self.evaluate(build_context())
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)
        self.assertTrue(report.allowed)
        self.assertEqual(report.blocking_conditions, ())
        self.assertAlmostEqual(report.metrics_used["completeness_score"], 0.80)
        self.assertAlmostEqual(report.metrics_used["best_candidate_gain"], 1.0)
        self.assertEqual(
            set(report.metrics_used),
            set(FAMILY_OF) | {"best_candidate_gain"},
        )

    def test_exact_min_boundaries_pass(self) -> None:
        values = dict(GOOD_VALUES, completeness_score=0.75, reliability_score=0.60)
        report = self.evaluate(build_context(values))
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)
        self.assertTrue(report.allowed)

    def test_exact_max_boundaries_pass(self) -> None:
        values = dict(
            GOOD_VALUES,
            undone_surface_fraction=0.10,
            unexplored_direction_fraction=0.15,
            unreliable_patch_fraction=0.10,
            surface_frontier_voxels=200.0,
            free_unknown_frontier_voxels=5000.0,
        )
        report = self.evaluate(build_context(values))
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)
        self.assertTrue(report.allowed)

    def test_below_min_completeness_continues(self) -> None:
        report = self.evaluate(build_context(dict(GOOD_VALUES, completeness_score=0.7499)))
        self.assertIs(report.status, StopStatus.CONTINUE)
        self.assertFalse(report.allowed)
        self.assertIn("completion_thresholds_not_met", report.reasons)
        self.assertTrue(any("completeness_score" in item for item in report.blocking_conditions))

    def test_above_max_frontier_continues(self) -> None:
        report = self.evaluate(build_context(dict(GOOD_VALUES, free_unknown_frontier_voxels=5000.5)))
        self.assertIs(report.status, StopStatus.CONTINUE)
        self.assertTrue(any("free_unknown_frontier_voxels" in item for item in report.blocking_conditions))

    def test_high_best_candidate_gain_blocks_completion(self) -> None:
        report = self.evaluate(build_context(), best_candidate_gain=5.0)
        self.assertIs(report.status, StopStatus.CONTINUE)
        self.assertTrue(any("best_candidate_gain" in item for item in report.blocking_conditions))

    def test_gain_just_below_threshold_completes(self) -> None:
        report = self.evaluate(build_context(), best_candidate_gain=4.999)
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)

    def test_unknown_best_candidate_gain_completes(self) -> None:
        report = self.evaluate(build_context(), best_candidate_gain=None)
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)
        self.assertIsNone(report.metrics_used["best_candidate_gain"])

    def test_auxiliary_unavailable_metric_does_not_block(self) -> None:
        context = build_context(
            declared_unavailable={"completeness": ("completeness.sample_density",)}
        )
        report = self.evaluate(context)
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)
        self.assertTrue(report.allowed)
        self.assertIn("completeness.sample_density", report.unavailable_metrics)

    def test_degraded_availability_is_usable(self) -> None:
        context = build_context()
        context.evidence["completeness"].aggregates["completeness_score"]["availability"] = "degraded"
        report = self.evaluate(context)
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)


class TestMalformedEvidence(StopGuardTestCase):
    def test_malformed_entries_are_missing_not_errors(self) -> None:
        evidence = {
            "completeness": {"aggregates": {"completeness_score": {"value": "high"}}},
            "reliability": {
                "aggregates": {
                    "reliability_score": {"value": [0.7]},
                    "unreliable_patch_fraction": {"value": 0.05, "availability": "bogus"},
                }
            },
            "exploration": {
                "aggregates": {
                    "undone_surface_fraction": {"value": float("nan")},
                    "unexplored_direction_fraction": None,
                    "surface_frontier_voxels": True,
                    "free_unknown_frontier_voxels": {"value": float("inf")},
                }
            },
        }
        report = self.evaluate(_context(evidence))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        for metric in FAMILY_OF:
            self.assertIsNone(report.metrics_used[metric])
        self.assertTrue(any(line.startswith("note:") for line in report.evidence))

    def test_aggregates_not_a_mapping_is_noted(self) -> None:
        evidence = {
            "completeness": {"aggregates": [("completeness_score", 0.9)]},
            "reliability": {"aggregates": {}},
            "exploration": {"aggregates": {}},
        }
        report = self.evaluate(_context(evidence))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        self.assertTrue(any("aggregates unreadable: completeness" in line for line in report.evidence))

    def test_empty_evidence_mapping_is_uncertain(self) -> None:
        report = self.evaluate(_context({}))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        self.assertTrue(any("evidence family absent" in line for line in report.evidence))

    def test_evidence_family_value_is_not_a_summary(self) -> None:
        report = self.evaluate(_context({"completeness": object(), "reliability": {}, "exploration": {}}))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)

    def test_malformed_counters_are_coerced_not_raised(self) -> None:
        report = self.guard.evaluate(
            build_context(),
            remaining_steps=None,
            feasible_candidate_count="many",
            best_candidate_gain="high",
            recent_execution_failures=None,
        )
        self.assertIs(report.status, StopStatus.STOP_BUDGET)  # remaining_steps -> 0
        self.assertTrue(any("coerced" in line for line in report.evidence))


class TestAggregateForms(StopGuardTestCase):
    def test_raw_number_aggregates(self) -> None:
        report = self.evaluate(build_context(form="raw"))
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)

    def test_metric_value_aggregates(self) -> None:
        report = self.evaluate(build_context(form="metric"))
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)

    def test_enum_availability_in_mapping(self) -> None:
        report = self.evaluate(build_context(form="enum"))
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)

    def test_plain_mapping_summaries_are_accepted(self) -> None:
        report = self.evaluate(build_mapping_context())
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)

    def test_metric_value_unavailable_is_missing(self) -> None:
        report = self.evaluate(build_context(dict(GOOD_VALUES, completeness_score=None), form="metric"))
        self.assertIs(report.status, StopStatus.STOP_UNCERTAIN)
        self.assertIn("completeness_score", report.unavailable_metrics)


class TestReportShape(StopGuardTestCase):
    def test_report_is_frozen(self) -> None:
        report = self.evaluate(build_context())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.allowed = False

    def test_status_enum_has_six_contract_values(self) -> None:
        self.assertEqual(
            {status.value for status in StopStatus},
            {
                "CONTINUE",
                "OPERATIONALLY_COMPLETE",
                "STOP_BUDGET",
                "STOP_NO_FEASIBLE_VIEW",
                "STOP_EXECUTION_FAILURE",
                "STOP_UNCERTAIN",
            },
        )

    def test_evidence_is_non_empty_and_deterministic(self) -> None:
        context = build_context()
        first = self.evaluate(context)
        second = self.evaluate(context)
        self.assertEqual(first.as_dict(), second.as_dict())
        self.assertTrue(first.evidence)
        for line in first.evidence:
            self.assertTrue(line.strip())
        self.assertTrue(first.summary.strip())

    def test_no_ground_truth_field_touched(self) -> None:
        context = build_context()
        self.assertFalse(context.gt_present)
        self.assertEqual(validate_context(context), [])
        report = self.evaluate(context)
        payload = report.as_dict()
        for key in payload:
            self.assertNotIn("gt", key.lower())
            self.assertNotIn("ground_truth", key.lower())
        self.assertNotIn("ground_truth", json.dumps(payload).lower())
        self.assertNotIn("ground_truth", inspect.getsource(stop_guard).lower())

    def test_every_allowed_stop_is_a_completion(self) -> None:
        allowed_statuses = {
            self.evaluate(build_context()).status,
            self.evaluate(build_context(), budget_exhausted=True).status,
            self.evaluate(build_context(), recent_execution_failures=5).status,
            self.evaluate(build_context(), feasible_candidate_count=0).status,
            self.evaluate(build_context({})).status,
            self.evaluate(build_context(dict(GOOD_VALUES, completeness_score=0.1))).status,
        }
        allowed = {status for status in allowed_statuses if status is StopStatus.OPERATIONALLY_COMPLETE}
        self.assertEqual(allowed, {StopStatus.OPERATIONALLY_COMPLETE})
        self.assertTrue(StopStatus.OPERATIONALLY_COMPLETE in allowed_statuses)


class TestConfig(StopGuardTestCase):
    def test_defaults_match_documented_initial_values(self) -> None:
        config = StopGuardConfig()
        self.assertEqual(config.min_completeness_score, 0.75)
        self.assertEqual(config.min_reliability_score, 0.60)
        self.assertEqual(config.max_undone_surface_fraction, 0.10)
        self.assertEqual(config.max_unexplored_direction_fraction, 0.15)
        self.assertEqual(config.max_unreliable_patch_fraction, 0.10)
        self.assertEqual(config.max_surface_frontier_voxels, 200.0)
        self.assertEqual(config.max_free_unknown_frontier_voxels, 5000.0)
        self.assertEqual(config.max_best_candidate_gain_below, 5.0)
        self.assertEqual(config.recent_failure_window, 5)
        self.assertEqual(config.max_recent_failures, 2)

    def test_custom_thresholds_are_honoured(self) -> None:
        values = dict(GOOD_VALUES, completeness_score=0.55)
        context = build_context(values)
        self.assertIs(self.evaluate(context).status, StopStatus.CONTINUE)
        relaxed = StopGuard(StopGuardConfig(min_completeness_score=0.50))
        report = relaxed.evaluate(
            context,
            remaining_steps=5,
            feasible_candidate_count=3,
            best_candidate_gain=1.0,
            recent_execution_failures=0,
        )
        self.assertIs(report.status, StopStatus.OPERATIONALLY_COMPLETE)
        self.assertTrue(report.allowed)

    def test_non_finite_config_value_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StopGuardConfig(min_completeness_score=float("nan"))
        with self.assertRaises(ValueError):
            StopGuardConfig(recent_failure_window=0)


if __name__ == "__main__":
    unittest.main()
