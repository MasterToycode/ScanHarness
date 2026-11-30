"""Tests for the M5 evidence-fusion completion gate (v2).

Standard library ``unittest`` only; no Isaac, no GT, no network, no filesystem.
The project Python is ``D:\\isaac\\sim62\\Scripts\\python.exe`` (no pytest).
"""

import json
import unittest
from dataclasses import FrozenInstanceError

from agent_harness.completion_gate_v2 import (
    EVIDENCE_FAIL,
    EVIDENCE_PASS,
    EVIDENCE_UNKNOWN,
    GATE_VERSION,
    VERDICT_BLOCKED,
    VERDICT_COMPLETE,
    VERDICT_INCOMPLETE,
    VERDICT_NO_PROGRESS,
    VERDICT_STOP_BUDGET,
    VERDICT_STOP_EXECUTION_FAILURE,
    VERDICT_SATURATED,
    VERDICT_UNCERTAIN,
    CompletionGateV2,
    CompletionGateV2Config,
    CompletionVerdictV2,
    ConsistencyEvidence,
    CoverageEvidence,
    QualityEvidence,
    ResidualValueEvidence,
    StructuralEvidence,
    _region_stats,
    evaluate_from_snapshot,
)


# --------------------------------------------------------------------------- #
# fixtures: one metric set per evidence class, just inside every threshold
# --------------------------------------------------------------------------- #
def _coverage_metrics():
    return {
        "surface_voxel_count": 900.0,
        "undone_surface_fraction": 0.10,
        "directional_coverage": 0.80,
        "band_coverage": {"axis0_0": 0.90, "axis0_1": 0.70},
        "unobserved_region_count": 3.0,
        "high_value_unobserved_count": 0.0,
    }


def _quality_metrics():
    return {
        "well_observed_patch_fraction": 0.80,
        "sampling_adequacy": 0.90,
        "boundary_fraction": 0.10,
        "median_support_observations": 6.0,
        "local_plane_stability_m": 0.01,
    }


def _consistency_metrics():
    return {
        "cross_view_residual_m": 0.01,
        "point_to_plane_residual_m": 0.01,
        "overlap_ratio": 0.50,
        "pose_drift_proxy_m": 0.01,
        "depth_valid_ratio": 0.80,
    }


def _residual_metrics():
    return {
        "feasible_candidate_count": 5.0,
        "best_feasible_surface_gain": 10.0,
        "remaining_surface_voxels": 500.0,
        "recent_surface_growth_voxels": 5.0,
        "growth_window": 2.0,
        "recent_failure_count": 0.0,
    }


def _structural_metrics():
    return {
        "hypotheses": (("axis0_panel", 0.8, True),),
        "region_coverage_fraction": 0.90,
        "underside_like_unresolved": False,
    }


def _evidence(evidence_cls, metrics, **overrides):
    data = dict(metrics)
    data.update(overrides)
    return evidence_cls.from_metrics(data)


def _coverage(**overrides):
    return _evidence(CoverageEvidence, _coverage_metrics(), **overrides)


def _quality(**overrides):
    return _evidence(QualityEvidence, _quality_metrics(), **overrides)


def _consistency(**overrides):
    return _evidence(ConsistencyEvidence, _consistency_metrics(), **overrides)


def _residual(**overrides):
    return _evidence(ResidualValueEvidence, _residual_metrics(), **overrides)


def _structural(**overrides):
    return _evidence(StructuralEvidence, _structural_metrics(), **overrides)


def _strict_config():
    """The pre-2026-11 hard-coverage mode; an explicit opt-in, never the default."""

    return CompletionGateV2Config(strict_coverage_gate=True)


def _coverage_strict(**overrides):
    data = _coverage_metrics()
    data.update(overrides)
    return CoverageEvidence.from_metrics(data, config=_strict_config())


def _structural_strict(**overrides):
    data = _structural_metrics()
    data.update(overrides)
    return StructuralEvidence.from_metrics(data, config=_strict_config())


def _coverage_with_pending_work(**overrides):
    """Coverage that still has worthwhile unobserved surface (high-value > max).

    A failing class alone does not make a scan *saturated*: saturation also
    requires that no high-value unobserved region is left.  Tests about
    ``INCOMPLETE`` therefore keep a real target pending, which is what separates
    "keep scanning" from "stopping adds nothing".
    """

    data = _coverage_metrics()
    data["high_value_unobserved_count"] = 6.0
    data.update(overrides)
    return CoverageEvidence.from_metrics(data)


def _all_pass():
    return dict(
        coverage=_coverage(),
        quality=_quality(),
        consistency=_consistency(),
        residual=_residual(),
        structural=_structural(),
    )


def _evaluate(gate, step=12, **overrides):
    evidence = _all_pass()
    evidence.update(overrides)
    return gate.evaluate(decision_step=step, **evidence)


def _snapshot(**overrides):
    """A self-consistent snapshot whose every v2 class is PASS."""

    def metric(value):
        return {"value": value, "availability": "available"}

    snapshot = {
        "metadata": {
            "decision_step": 12,
            "band_coverage": {"axis0_0": 0.90, "axis0_1": 0.80},
            "region_index": [
                {"region_id": "axis0_0", "status": "WELL_RECONSTRUCTED",
                 "observed_surface_count": 30, "expected_presence": 0.9},
                {"region_id": "axis0_1", "status": "WELL_RECONSTRUCTED",
                 "observed_surface_count": 25, "expected_presence": 0.9},
            ],
        },
        "target_map": {"surface_voxels": 1000.0, "done_voxels": 400.0},
        "reconstruction_evidence": {
            "completeness": {
                "available": True,
                "surface_voxel_count": metric(1000.0),
                "direction_coverage": metric(0.80),
                "well_observed_patch_fraction": metric(0.80),
                "boundary_fraction": metric(0.10),
                "sampling_adequacy": metric(0.90),
                "support_observations": metric(6.0),
            },
            "exploration": {
                "available": True,
                "undone_surface_fraction": metric(0.10),
            },
            "reliability": {
                "available": True,
                "cross_view_depth_residual_m": metric(0.01),
                "point_to_plane_residual_m": metric(0.01),
                "overlap_ratio": metric(0.50),
                "pose_drift_proxy_m": metric(0.01),
                "depth_valid_ratio": metric(0.80),
                "local_plane_stability_m": metric(0.01),
            },
        },
        "candidate_views": {
            "candidate_list": [
                {"candidate_id": "cand_1", "feasible": True, "predicted_surface_gain": 0.0},
                {"candidate_id": "cand_2", "feasible": True, "predicted_surface_gain": 0.0},
            ],
        },
        "agent_history": {
            "recent_decisions": [
                {"actual_new_surface_voxels": 6.0},
                {"actual_new_surface_voxels": 4.0},
            ],
            "failed_candidates": [],
        },
        "task_state": {"remaining_budget": 5},
    }
    for key, value in overrides.items():
        snapshot[key] = value
    return snapshot


# --------------------------------------------------------------------------- #
# constants and config
# --------------------------------------------------------------------------- #
class TestConstants(unittest.TestCase):
    def test_gate_version(self):
        self.assertEqual(GATE_VERSION, "m5.completion.v2")

    def test_status_vocabularies(self):
        self.assertEqual(
            {EVIDENCE_PASS, EVIDENCE_FAIL, EVIDENCE_UNKNOWN},
            {"PASS", "FAIL", "UNKNOWN"},
        )
        self.assertNotIn(VERDICT_COMPLETE, (VERDICT_UNCERTAIN, VERDICT_BLOCKED))

    def test_defaults_are_engineering_starting_values(self):
        cfg = CompletionGateV2Config()
        self.assertEqual(cfg.min_surface_voxels, 200.0)
        self.assertEqual(cfg.max_undone, 0.25)
        self.assertEqual(cfg.min_band_coverage, 0.45)
        self.assertEqual(cfg.min_directional_coverage, 0.55)
        self.assertEqual(cfg.max_high_value_unobserved, 2)
        self.assertEqual(cfg.max_plane_stability_m, 0.03)
        self.assertEqual(cfg.max_point_to_plane_m, 0.02)
        self.assertEqual(cfg.max_recent_growth, 40.0)
        self.assertEqual(cfg.high_confidence, 0.6)
        self.assertEqual(cfg.min_decision_steps, 12)
        self.assertEqual(cfg.stable_rounds, 2)
        self.assertFalse(cfg.strict_coverage_gate)
        self.assertEqual(cfg.failure_window_steps, 5)
        self.assertEqual(cfg.version, GATE_VERSION)

    def test_calibrated_stop_constants(self):
        """Constants come from scripts/calibrate_stop_rule.py, not from feel."""

        cfg = CompletionGateV2Config()
        self.assertEqual(cfg.best_gain_relative_fraction, 0.0765)
        self.assertEqual(cfg.best_gain_baseline_window, 3)
        self.assertEqual(cfg.growth_window_steps, 2)
        self.assertEqual(cfg.max_frontier_shrink_fraction, 0.05)
        self.assertEqual(cfg.no_progress_window, 4)
        self.assertEqual(cfg.no_progress_fraction, 0.02)
        self.assertEqual(cfg.no_progress_initial_window, 3)
        self.assertEqual(cfg.prediction_discount_window, 5)
        self.assertEqual(cfg.prediction_discount_ratio, 10.0)
        # 0.02 m voxel edge + 0.025 m measured pose-drift floor.
        self.assertEqual(cfg.max_cross_view_residual_m, 0.045)

    def test_config_is_frozen(self):
        cfg = CompletionGateV2Config()
        with self.assertRaises(FrozenInstanceError):
            cfg.min_band_coverage = 0.1

    def test_config_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            CompletionGateV2Config(min_band_coverage=1.5)
        with self.assertRaises(ValueError):
            CompletionGateV2Config(stable_rounds=0)
        with self.assertRaises(ValueError):
            CompletionGateV2Config(min_surface_voxels=-1.0)
        with self.assertRaises(ValueError):
            CompletionGateV2Config(failure_window_steps=-1)
        with self.assertRaises(ValueError):
            CompletionGateV2Config(strict_coverage_gate="yes")

    def test_config_as_dict_is_json_safe(self):
        payload = CompletionGateV2Config().as_dict()
        self.assertEqual(payload["version"], GATE_VERSION)
        json.dumps(payload, allow_nan=False)


# --------------------------------------------------------------------------- #
# coverage
# --------------------------------------------------------------------------- #
class TestCoverageEvidence(unittest.TestCase):
    def test_pass(self):
        evidence = _coverage()
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertEqual(evidence.reasons, ())

    def test_fail_surface_voxels(self):
        evidence = _coverage(surface_voxel_count=10.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("surface_voxels_below_min:10.0", evidence.reasons)

    def test_fail_undone(self):
        evidence = _coverage(undone_surface_fraction=0.6)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("undone_surface_above_max:0.600", evidence.reasons)

    def test_directional_coverage_is_diagnostic_by_default(self):
        # A one-sided scan cannot reach the far viewing directions (see the
        # config docstring), so the threshold reports instead of vetoing.
        evidence = _coverage(directional_coverage=0.2)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("non_veto:directional_coverage_below_min:0.200",
                      evidence.reasons)

    def test_directional_coverage_vetoes_under_strict_gate(self):
        evidence = _coverage_strict(directional_coverage=0.2)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("directional_coverage_below_min:0.200", evidence.reasons)

    def test_fail_high_value_unobserved(self):
        evidence = _coverage(high_value_unobserved_count=7.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("high_value_unobserved_above_max:7", evidence.reasons)

    def test_missing_metric_is_unknown_not_pass(self):
        metrics = _coverage_metrics()
        del metrics["undone_surface_fraction"]
        evidence = CoverageEvidence.from_metrics(metrics)
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:undone_surface_fraction", evidence.reasons)

    def test_absent_band_coverage_is_unknown(self):
        metrics = _coverage_metrics()
        del metrics["band_coverage"]
        evidence = CoverageEvidence.from_metrics(metrics)
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:band_coverage", evidence.reasons)

    def test_single_band_below_min_is_diagnostic_by_default(self):
        # The live3/live4 lesson: one uncovered axial band is worth reporting.
        # Whether it also vetoes is a policy switch, not a measurement.
        evidence = _coverage(band_coverage={"axis0_0": 0.90, "axis0_1": 0.40})
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("non_veto:band_below_min:axis0_1:0.400", evidence.reasons)

    def test_single_band_below_min_vetoes_under_strict_gate(self):
        evidence = _coverage_strict(band_coverage={"axis0_0": 0.90, "axis0_1": 0.40})
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("band_below_min:axis0_1:0.400", evidence.reasons)

    def test_unavailable_band_value_is_unknown(self):
        evidence = _coverage(band_coverage={"axis0_0": 0.90, "axis0_1": None})
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("band_coverage_unavailable:axis0_1", evidence.reasons)

    def test_metrics_include_band_mapping(self):
        metrics = _coverage().metrics
        self.assertEqual(metrics["band_coverage"], {"axis0_0": 0.9, "axis0_1": 0.7})
        json.dumps(metrics, allow_nan=False)


# --------------------------------------------------------------------------- #
# quality
# --------------------------------------------------------------------------- #
class TestQualityEvidence(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(_quality().status, EVIDENCE_PASS)

    def test_fail_boundary(self):
        evidence = _quality(boundary_fraction=0.5)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("boundary_above_max:0.500", evidence.reasons)

    def test_fail_well_observed(self):
        evidence = _quality(well_observed_patch_fraction=0.1)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("well_observed_below_min:0.100", evidence.reasons)

    def test_missing_metric_is_unknown(self):
        metrics = _quality_metrics()
        del metrics["local_plane_stability_m"]
        evidence = QualityEvidence.from_metrics(metrics)
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:local_plane_stability_m", evidence.reasons)

    def test_median_support_is_context_not_a_gate(self):
        evidence = _quality(median_support_observations=None)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIsNone(evidence.metrics["median_support_observations"])


# --------------------------------------------------------------------------- #
# consistency
# --------------------------------------------------------------------------- #
class TestConsistencyEvidence(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(_consistency().status, EVIDENCE_PASS)

    def test_fail_cross_view_residual(self):
        evidence = _consistency(cross_view_residual_m=0.2)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("cross_view_residual_above_max:0.2000", evidence.reasons)

    def test_fail_overlap(self):
        evidence = _consistency(overlap_ratio=0.01)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("overlap_ratio_below_min:0.010", evidence.reasons)

    def test_missing_metric_is_unknown(self):
        metrics = _consistency_metrics()
        del metrics["depth_valid_ratio"]
        evidence = ConsistencyEvidence.from_metrics(metrics)
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:depth_valid_ratio", evidence.reasons)


# --------------------------------------------------------------------------- #
# residual value
# --------------------------------------------------------------------------- #
class TestResidualValueEvidence(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(_residual().status, EVIDENCE_PASS)

    def test_zero_feasible_is_fail(self):
        evidence = _residual(feasible_candidate_count=0.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("no_feasible_candidate", evidence.reasons)

    def test_excessive_growth_is_fail(self):
        evidence = _residual(recent_surface_growth_voxels=120.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("surface_growth_above_max:120.0", evidence.reasons)

    def test_missing_growth_is_unknown_while_surface_remains(self):
        metrics = _residual_metrics()
        del metrics["recent_surface_growth_voxels"]
        evidence = ResidualValueEvidence.from_metrics(metrics)
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:recent_surface_growth_voxels", evidence.reasons)

    def test_no_remaining_surface_passes_without_growth_metrics(self):
        metrics = {"feasible_candidate_count": 0.0, "remaining_surface_voxels": 0.0}
        evidence = ResidualValueEvidence.from_metrics(metrics)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("no_remaining_surface", evidence.reasons)

    def test_missing_feasible_count_is_unknown(self):
        evidence = ResidualValueEvidence.from_metrics(
            {"remaining_surface_voxels": 500.0})
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:feasible_candidate_count", evidence.reasons)


# --------------------------------------------------------------------------- #
# structural
# --------------------------------------------------------------------------- #
class TestStructuralEvidence(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(_structural().status, EVIDENCE_PASS)

    def test_region_coverage_is_diagnostic_by_default(self):
        evidence = _structural(region_coverage_fraction=0.2)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("non_veto:region_coverage_low:0.200", evidence.reasons)

    def test_region_coverage_vetoes_under_strict_gate(self):
        evidence = _structural_strict(region_coverage_fraction=0.2)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("region_coverage_low:0.200", evidence.reasons)

    def test_unresolved_high_confidence_hypothesis_fails(self):
        evidence = _structural(hypotheses=(("underside_panel", 0.9, False),))
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("unresolved_high_confidence:underside_panel", evidence.reasons)

    def test_unobserved_high_confidence_hypothesis_fails(self):
        evidence = _structural(hypotheses=(("underside_panel", 0.9, None),))
        self.assertEqual(evidence.status, EVIDENCE_FAIL)

    def test_low_confidence_negative_hypothesis_does_not_fail(self):
        evidence = _structural(hypotheses=(("axis0_panel", 0.5, False),))
        self.assertEqual(evidence.status, EVIDENCE_PASS)

    def test_underside_flag_fails(self):
        evidence = _structural(underside_like_unresolved=True)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("underside_like_unresolved", evidence.reasons)

    def test_missing_region_coverage_is_unknown(self):
        evidence = StructuralEvidence.from_metrics(
            {"hypotheses": (), "underside_like_unresolved": False})
        self.assertEqual(evidence.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:region_coverage_fraction", evidence.reasons)


# --------------------------------------------------------------------------- #
# gate precedence
# --------------------------------------------------------------------------- #
class TestGatePrecedence(unittest.TestCase):
    def test_all_pass_first_call_is_not_yet_complete(self):
        verdict = _evaluate(CompletionGateV2())
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.stable_count, 1)

    def test_single_band_failure_prevents_completion_under_strict_gate(self):
        # Aggregate coverage passes, but one band stays uncovered: under the
        # strict gate that is a hard fail, never COMPLETE.  A high-value region
        # is still pending, so this is INCOMPLETE rather than STOP_SATURATED.
        gate = CompletionGateV2(_strict_config())
        bad = _coverage_strict(band_coverage={"axis0_0": 0.90, "axis0_1": 0.40},
                               high_value_unobserved_count=6.0)
        for _ in range(3):
            verdict = _evaluate(gate, coverage=bad)
            self.assertNotEqual(verdict.status, VERDICT_COMPLETE)
            self.assertFalse(verdict.allowed)
            self.assertIn("band_below_min:axis0_1:0.400", verdict.reasons)
        self.assertEqual(gate.stable_count, 0)

    def test_all_pass_second_call_is_complete(self):
        gate = CompletionGateV2()
        _evaluate(gate)
        verdict = _evaluate(gate)
        self.assertEqual(verdict.status, VERDICT_COMPLETE)
        self.assertTrue(verdict.allowed)
        self.assertEqual(verdict.stable_count, 2)

    def test_budget_stops_and_is_never_complete(self):
        gate = CompletionGateV2()
        _evaluate(gate)
        verdict = gate.evaluate(decision_step=12, budget_exhausted=True, **_all_pass())
        self.assertEqual(verdict.status, VERDICT_STOP_BUDGET)
        self.assertFalse(verdict.allowed)
        self.assertEqual(verdict.stable_count, 0)

    def test_execution_failure_stops_and_is_never_complete(self):
        gate = CompletionGateV2()
        _evaluate(gate)
        verdict = gate.evaluate(decision_step=12, execution_failed=True, **_all_pass())
        self.assertEqual(verdict.status, VERDICT_STOP_EXECUTION_FAILURE)
        self.assertFalse(verdict.allowed)

    def test_budget_outranks_every_failure(self):
        gate = CompletionGateV2()
        verdict = gate.evaluate(
            decision_step=99, budget_exhausted=True, execution_failed=True,
            coverage=None, quality=None, consistency=None, residual=None,
            structural=None,
        )
        self.assertEqual(verdict.status, VERDICT_STOP_BUDGET)

    def test_unknown_outranks_fail(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate,
            coverage=_coverage(surface_voxel_count=1.0),
            consistency=ConsistencyEvidence.from_metrics({}),
        )
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        self.assertIn("evidence_unknown:consistency", verdict.reasons)

    def test_missing_evidence_defaults_to_unknown(self):
        gate = CompletionGateV2()
        verdict = gate.evaluate(
            coverage=None, quality=None, consistency=None, residual=None,
            structural=None, decision_step=12,
        )
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        self.assertFalse(verdict.allowed)

    def test_failed_class_with_feasible_candidates_is_incomplete(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate,
            coverage=_coverage_with_pending_work(undone_surface_fraction=0.9))
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertIn("evidence_failed:coverage", verdict.reasons)
        self.assertFalse(verdict.allowed)

    def test_failed_class_without_feasible_candidate_is_blocked(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate,
            coverage=_coverage(undone_surface_fraction=0.9),
            residual=_residual(feasible_candidate_count=0.0),
        )
        self.assertEqual(verdict.status, VERDICT_BLOCKED)
        self.assertIn("blocked_no_feasible_candidate", verdict.reasons)
        self.assertFalse(verdict.allowed)

    def test_no_feasible_candidate_alone_is_blocked(self):
        gate = CompletionGateV2()
        verdict = _evaluate(gate, residual=_residual(feasible_candidate_count=0.0))
        self.assertEqual(verdict.status, VERDICT_BLOCKED)
        self.assertFalse(verdict.allowed)

    def test_unresolved_structural_hypothesis_is_incomplete_when_feasible(self):
        gate = CompletionGateV2()
        structural = _structural(hypotheses=(("underside_panel", 0.9, False),))
        verdict = _evaluate(gate, coverage=_coverage_with_pending_work(),
                            structural=structural)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertIn("evidence_failed:structural", verdict.reasons)

    def test_unresolved_structural_hypothesis_is_blocked_without_feasible(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate,
            structural=_structural(hypotheses=(("underside_panel", 0.9, False),)),
            residual=_residual(feasible_candidate_count=0.0),
        )
        self.assertEqual(verdict.status, VERDICT_BLOCKED)

    def test_producer_cannot_forge_pass(self):
        forged = CoverageEvidence(
            status=EVIDENCE_PASS,
            **{**_coverage_metrics(), "surface_voxel_count": 10.0,
               "high_value_unobserved_count": 6.0},
        )
        gate = CompletionGateV2()
        verdict = _evaluate(gate, coverage=forged)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertIn("evidence_failed:coverage", verdict.reasons)

    def test_wrong_evidence_type_is_rejected(self):
        gate = CompletionGateV2()
        with self.assertRaises(TypeError):
            _evaluate(gate, coverage=_quality())


# --------------------------------------------------------------------------- #
# stable confirmation
# --------------------------------------------------------------------------- #
class TestStableConfirmation(unittest.TestCase):
    def test_unstable_round_resets_streak(self):
        gate = CompletionGateV2()
        _evaluate(gate)
        self.assertEqual(gate.stable_count, 1)
        verdict = _evaluate(gate, quality=_quality(boundary_fraction=0.9),
                            coverage=_coverage_with_pending_work())
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertEqual(gate.stable_count, 0)

    def test_reset_clears_streak(self):
        gate = CompletionGateV2()
        _evaluate(gate)
        _evaluate(gate)
        self.assertEqual(gate.stable_count, 2)
        gate.reset()
        self.assertEqual(gate.stable_count, 0)
        self.assertEqual(_evaluate(gate).status, VERDICT_INCOMPLETE)

    def test_stable_rounds_config_is_honoured(self):
        gate = CompletionGateV2(CompletionGateV2Config(stable_rounds=3))
        self.assertEqual(_evaluate(gate).status, VERDICT_INCOMPLETE)
        self.assertEqual(_evaluate(gate).status, VERDICT_INCOMPLETE)
        self.assertEqual(_evaluate(gate).status, VERDICT_COMPLETE)


# --------------------------------------------------------------------------- #
# decision-step gate and threshold boundaries
# --------------------------------------------------------------------------- #
class TestDecisionStepAndBoundaries(unittest.TestCase):
    def test_decision_step_below_min_never_completes(self):
        gate = CompletionGateV2()
        for _ in range(2):
            verdict = _evaluate(gate, step=11)
            self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
            self.assertIn("decision_step_below_min:11", verdict.reasons)
        self.assertEqual(gate.stable_count, 0)

    def test_decision_step_at_min_completes(self):
        gate = CompletionGateV2()
        self.assertEqual(_evaluate(gate, step=12).status, VERDICT_INCOMPLETE)
        self.assertEqual(_evaluate(gate, step=12).status, VERDICT_COMPLETE)

        self.assertEqual(_coverage(surface_voxel_count=200.0).status, EVIDENCE_PASS)
        self.assertEqual(_coverage(surface_voxel_count=199.9).status, EVIDENCE_FAIL)

    def test_undone_boundary(self):
        self.assertEqual(_coverage(undone_surface_fraction=0.25).status, EVIDENCE_PASS)
        self.assertEqual(_coverage(undone_surface_fraction=0.2501).status, EVIDENCE_FAIL)

    def test_band_boundary(self):
        self.assertEqual(
            _coverage(band_coverage={"axis0_0": 0.45}).status, EVIDENCE_PASS)
        # 0.4499 is reported but does not veto unless the strict gate is on.
        self.assertEqual(
            _coverage(band_coverage={"axis0_0": 0.4499}).status, EVIDENCE_PASS)
        self.assertEqual(
            _coverage_strict(band_coverage={"axis0_0": 0.4499}).status,
            EVIDENCE_FAIL)

    def test_quality_boundaries(self):
        self.assertEqual(_quality(well_observed_patch_fraction=0.55).status, EVIDENCE_PASS)
        self.assertEqual(_quality(boundary_fraction=0.20).status, EVIDENCE_PASS)
        self.assertEqual(_quality(boundary_fraction=0.2001).status, EVIDENCE_FAIL)

    def test_consistency_boundaries(self):
        self.assertEqual(_consistency(depth_valid_ratio=0.55).status, EVIDENCE_PASS)
        self.assertEqual(_consistency(overlap_ratio=0.25).status, EVIDENCE_PASS)
        self.assertEqual(_consistency(overlap_ratio=0.2499).status, EVIDENCE_FAIL)

    def test_residual_boundaries(self):
        self.assertEqual(_residual(recent_surface_growth_voxels=40.0).status, EVIDENCE_PASS)
        self.assertEqual(_residual(recent_failure_count=2.0).status, EVIDENCE_PASS)
        self.assertEqual(_residual(recent_failure_count=3.0).status, EVIDENCE_FAIL)
        self.assertEqual(_residual(best_feasible_surface_gain=40.0).status, EVIDENCE_PASS)


# --------------------------------------------------------------------------- #
# verdict serialization and determinism
# --------------------------------------------------------------------------- #
class TestVerdictSerialization(unittest.TestCase):
    def test_allowed_forced_false_outside_complete(self):
        verdict = CompletionVerdictV2(
            status=VERDICT_UNCERTAIN, allowed=True, evidence=())
        self.assertFalse(verdict.allowed)
        # STOP_SATURATED is a legal stop (the run may end) but never completion.
        saturated = CompletionVerdictV2(
            status=VERDICT_SATURATED, allowed=True, evidence=())
        self.assertTrue(saturated.allowed)
        self.assertNotEqual(saturated.status, VERDICT_COMPLETE)
        self.assertFalse(CompletionVerdictV2(
            status=VERDICT_SATURATED, allowed=False, evidence=()).allowed)

    def test_as_dict_is_json_safe(self):
        gate = CompletionGateV2()
        verdict = _evaluate(gate, coverage=_coverage_with_pending_work(),
                            structural=_structural(
                                hypotheses=(("underside_panel", 0.9, False),)))
        payload = verdict.as_dict()
        text = json.dumps(payload, allow_nan=False)
        self.assertIn("m5.completion.v2", text)
        self.assertEqual(payload["status"], VERDICT_INCOMPLETE)
        self.assertFalse(payload["allowed"])

    def test_reasons_are_deterministic(self):
        gate = CompletionGateV2()
        first = _evaluate(gate, coverage=_coverage(undone_surface_fraction=0.9))
        second = _evaluate(gate, coverage=_coverage(undone_surface_fraction=0.9))
        self.assertEqual(first.reasons, second.reasons)
        self.assertEqual(first.as_dict()["evidence"], second.as_dict()["evidence"])

    def test_reasons_are_tuple_of_strings(self):
        verdict = _evaluate(CompletionGateV2())
        self.assertIsInstance(verdict.reasons, tuple)
        self.assertTrue(all(isinstance(item, str) for item in verdict.reasons))


# --------------------------------------------------------------------------- #
# snapshot adapter
# --------------------------------------------------------------------------- #
class TestSnapshotAdapter(unittest.TestCase):
    def test_full_snapshot_first_call_is_incomplete_then_complete(self):
        gate = CompletionGateV2()
        first = evaluate_from_snapshot(_snapshot(), gate=gate)
        self.assertEqual(first.status, VERDICT_INCOMPLETE)
        self.assertIn("awaiting_stable_rounds:1/2", first.reasons)
        # The second round's predicted gain must have fallen below this run's own
        # 7.65% opening fraction; COMPLETE is a stronger claim than a stop.
        depleted = _snapshot()
        depleted["candidate_views"]["candidate_list"] = [
            {"candidate_id": "cand_1", "feasible": True, "predicted_surface_gain": 0.5}]
        second = evaluate_from_snapshot(depleted, gate=gate)
        self.assertEqual(second.status, VERDICT_COMPLETE)
        self.assertTrue(second.allowed)

    def test_fresh_gate_snapshot_cannot_complete(self):
        verdict = evaluate_from_snapshot(_snapshot())
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)

    def test_empty_snapshot_is_uncertain(self):
        verdict = evaluate_from_snapshot({})
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        self.assertIn("evidence_unknown:coverage", verdict.reasons)

    def test_absent_band_coverage_is_uncertain_not_pass(self):
        snapshot = _snapshot()
        del snapshot["metadata"]["band_coverage"]
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        coverage = verdict.as_dict()["evidence"][0]
        self.assertEqual(coverage["status"], EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:band_coverage", coverage["reasons"])

    def test_unavailable_metric_stays_none_never_zero(self):
        snapshot = _snapshot()
        snapshot["reconstruction_evidence"]["completeness"]["surface_voxel_count"] = {
            "value": None, "availability": "unavailable",
            "unavailable_reason": "map unavailable",
        }
        snapshot["target_map"] = {}
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        coverage = verdict.as_dict()["evidence"][0]
        self.assertIsNone(coverage["metrics"]["surface_voxel_count"])

    def test_snapshot_without_feasible_candidates_is_blocked(self):
        snapshot = _snapshot()
        snapshot["candidate_views"] = {"candidate_list": [
            {"candidate_id": "cand_1", "feasible": False, "predicted_surface_gain": 30.0},
        ]}
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_BLOCKED)
        self.assertFalse(verdict.allowed)

    def test_exhausted_budget_is_stop_budget(self):
        snapshot = _snapshot()
        snapshot["task_state"] = {"remaining_budget": 0}
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_STOP_BUDGET)
        self.assertFalse(verdict.allowed)

    def test_decision_step_comes_from_metadata(self):
        snapshot = _snapshot()
        snapshot["metadata"]["decision_step"] = 3
        verdict = evaluate_from_snapshot(snapshot)
        self.assertIn("decision_step_below_min:3", verdict.reasons)

    def test_explicit_decision_step_overrides_metadata(self):
        snapshot = _snapshot()
        snapshot["metadata"]["decision_step"] = 3
        verdict = evaluate_from_snapshot(snapshot, decision_step=12)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertNotIn("decision_step_below_min:3", verdict.reasons)

    def test_region_rows_drive_unobserved_count(self):
        snapshot = _snapshot()
        snapshot["metadata"]["region_index"] = [
            {"region_id": "axis0_0", "status": "WELL_RECONSTRUCTED",
             "observed_surface_count": 30, "expected_presence": 0.9},
            {"region_id": "axis0_1", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9},
            {"region_id": "axis1_0", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9},
            {"region_id": "axis1_1", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9},
        ]
        verdict = evaluate_from_snapshot(snapshot)
        coverage = verdict.as_dict()["evidence"][0]
        self.assertEqual(coverage["status"], EVIDENCE_FAIL)
        self.assertIn("high_value_unobserved_above_max:3", coverage["reasons"])

    def test_structural_hypotheses_from_metadata(self):
        snapshot = _snapshot()
        snapshot["metadata"]["structural_hypotheses"] = [
            {"hypothesis_id": "underside_panel", "confidence": 0.9, "supported": False},
        ]
        snapshot["metadata"]["high_value_unobserved_count"] = 6.0
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertIn("evidence_failed:structural", verdict.reasons)

    def test_snapshot_adapter_accepts_as_dict_object(self):
        class Snapshot:
            def as_dict(self):
                return _snapshot()

        verdict = evaluate_from_snapshot(Snapshot())
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)


# --------------------------------------------------------------------------- #
# relative residual value (fix for max_best_gain comparing a prediction)
# --------------------------------------------------------------------------- #
class TestRelativeResidualValue(unittest.TestCase):
    def test_relative_gain_is_diagnostic_without_measured_discount(self):
        # Legacy snapshots carry no measured prediction discount; the ratio is
        # unverified there, so it must not veto (aircraft_s3 / mug / chair_r2).
        evidence = _residual(best_feasible_surface_gain=150.0,
                             first_feasible_surface_gain=700.0,
                             frontier_shrink_fraction=0.02, frontier_window=3.0)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("gain_unmeasured_prediction:diagnostic", evidence.reasons)

    def test_measured_relative_gain_below_fraction_passes_above_absolute(self):
        evidence = _residual(best_feasible_surface_gain=50.0,
                             first_feasible_surface_gain=700.0,
                             measured_gain_discount=2.0,
                             frontier_shrink_fraction=0.02, frontier_window=3.0)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("gain_relative_depleted", evidence.reasons)

    def test_measured_relative_gain_above_fraction_fails(self):
        evidence = _residual(best_feasible_surface_gain=150.0,
                             first_feasible_surface_gain=700.0,
                             measured_gain_discount=2.0,
                             frontier_shrink_fraction=0.02, frontier_window=3.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("best_gain_above_relative:150.0", evidence.reasons)
        self.assertNotIn("best_gain_above_max:150.0", evidence.reasons)

    def test_absolute_cap_is_legacy_only(self):
        # Only a snapshot with no frontier field at all may consult the old cap.
        self.assertEqual(
            _residual(best_feasible_surface_gain=39.0,
                      first_feasible_surface_gain=None).status, EVIDENCE_PASS)
        evidence = _residual(best_feasible_surface_gain=41.0,
                             first_feasible_surface_gain=None)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("legacy_absolute_fallback:best_gain", evidence.reasons)

    def test_absolute_cap_is_ignored_when_the_frontier_is_present(self):
        evidence = _residual(best_feasible_surface_gain=150.0,
                             first_feasible_surface_gain=700.0,
                             frontier_shrink_fraction=0.02, frontier_window=3.0,
                             measured_gain_discount=2.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("best_gain_above_relative:150.0", evidence.reasons)
        self.assertNotIn("best_gain_above_max:150.0", evidence.reasons)


# --------------------------------------------------------------------------- #
# growth -> unobserved-frontier contraction
# --------------------------------------------------------------------------- #
class TestFrontierProgress(unittest.TestCase):
    def test_shrinking_frontier_fails_even_when_voxel_growth_is_small(self):
        evidence = _residual(frontier_shrink_fraction=0.20, frontier_window=3.0,
                             recent_surface_growth_voxels=1.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("frontier_still_shrinking:0.200", evidence.reasons)

    def test_frontier_growth_also_counts_as_progress(self):
        # Symmetric: a growing frontier is not "flat", so a stop is premature.
        evidence = _residual(frontier_shrink_fraction=-0.20, frontier_window=3.0)
        self.assertEqual(evidence.status, EVIDENCE_FAIL)
        self.assertIn("frontier_still_shrinking:-0.200", evidence.reasons)

    def test_flat_frontier_passes_even_when_raw_growth_is_large(self):
        # The old max_recent_growth vetoed any productive view; a flat frontier
        # means the map is finished regardless of how many noise voxels landed.
        evidence = _residual(frontier_shrink_fraction=0.02, frontier_window=3.0,
                             recent_surface_growth_voxels=500.0)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("frontier_flat:0.020", evidence.reasons)

    def test_legacy_growth_fallback_without_a_frontier(self):
        self.assertEqual(
            _residual(recent_surface_growth_voxels=39.0).status, EVIDENCE_PASS)
        self.assertEqual(
            _residual(recent_surface_growth_voxels=41.0).status, EVIDENCE_FAIL)


# --------------------------------------------------------------------------- #
# STOP_NO_PROGRESS
# --------------------------------------------------------------------------- #
def _no_progress_residual(**overrides):
    data = dict(
        best_feasible_surface_gain=200.0,
        first_feasible_surface_gain=700.0,
        no_progress_streak=4.0,
        no_progress_epsilon=16.0,
        no_progress_frontier_shrink_fraction=0.01,
        measured_gain_discount=2.0,
    )
    data.update(overrides)
    return _residual(**data)


class TestNoProgressStop(unittest.TestCase):
    def test_plateau_is_a_stop_with_unmet_coverage(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate, step=20,
            coverage=_coverage(undone_surface_fraction=0.10,
                               high_value_unobserved_count=6.0),
            residual=_no_progress_residual())
        self.assertEqual(verdict.status, VERDICT_NO_PROGRESS)
        self.assertTrue(verdict.allowed)
        self.assertIn("no_progress_streak:4>=4", verdict.reasons)
        self.assertIn("no_progress_not_completion", verdict.reasons)
        self.assertNotEqual(verdict.status, VERDICT_COMPLETE)

    def test_streak_below_the_window_keeps_scanning(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate, step=20,
            coverage=_coverage(undone_surface_fraction=0.10,
                               high_value_unobserved_count=6.0),
            residual=_no_progress_residual(no_progress_streak=3.0))
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)

    def test_frontier_still_shrinking_blocks_the_no_progress_stop(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate, step=20,
            coverage=_coverage(undone_surface_fraction=0.10,
                               high_value_unobserved_count=6.0),
            residual=_no_progress_residual(no_progress_frontier_shrink_fraction=0.2))
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)

    def test_step_floor_blocks_the_no_progress_stop(self):
        gate = CompletionGateV2()
        verdict = _evaluate(
            gate, step=11,
            coverage=_coverage(undone_surface_fraction=0.10,
                               high_value_unobserved_count=6.0),
            residual=_no_progress_residual())
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertNotEqual(verdict.status, VERDICT_NO_PROGRESS)

    def test_snapshot_replay_reaches_no_progress_and_never_complete(self):
        gate = CompletionGateV2()

        def snapshot(step, new_surface):
            payload = _snapshot()
            payload["metadata"]["decision_step"] = step
            payload["metadata"]["band_coverage"] = {"axis0_0": 0.90, "axis0_1": 0.80}
            payload["reconstruction_evidence"]["exploration"][
                "undone_surface_fraction"] = {
                    "value": 0.10, "availability": "available"}
            payload["metadata"]["region_index"] = [
                {"region_id": "r0", "status": "WELL_RECONSTRUCTED",
                 "observed_surface_count": 30, "expected_presence": 0.9,
                 "feasible_candidate_count": 1}] + [
                {"region_id": f"r{i}", "status": "UNOBSERVED",
                 "observed_surface_count": 0, "expected_presence": 0.9,
                 "feasible_candidate_count": 1}
                for i in range(1, 4)
            ]
            payload["reconstruction_evidence"]["exploration"][
                "surface_frontier_voxels"] = {
                    "value": 1000.0, "availability": "available"}
            payload["candidate_views"]["candidate_list"] = [
                {"candidate_id": "cand_1", "feasible": True,
                 "predicted_surface_gain": 100.0 if step < 3 else 0.5}]
            payload["agent_history"]["recent_decisions"] = [
                {"actual_new_surface_voxels": float(new_surface),
                 "predicted_new_surface_voxels": 200.0},
                {"actual_new_surface_voxels": float(new_surface),
                 "predicted_new_surface_voxels": 200.0},
            ]
            return payload

        statuses = []
        for step in range(0, 21):
            new_surface = 5.0 if step < 3 else 0.0
            statuses.append(evaluate_from_snapshot(snapshot(step, new_surface),
                                                   gate=gate).status)
        self.assertNotIn(VERDICT_COMPLETE, statuses)
        self.assertIn(VERDICT_NO_PROGRESS, statuses)
        first = statuses.index(VERDICT_NO_PROGRESS)
        self.assertGreaterEqual(first, 12)


# --------------------------------------------------------------------------- #
# reachability: unreachable residue is diagnostic, reachable residue vetoes
# --------------------------------------------------------------------------- #
class TestCoverageReachability(unittest.TestCase):
    def test_unreachable_only_undo_become_a_diagnostic(self):
        evidence = _coverage(undone_surface_fraction=0.60,
                             undone_is_unreachable_only=True)
        self.assertEqual(evidence.status, EVIDENCE_PASS)
        self.assertIn("non_veto:undone_unreachable_only:0.600", evidence.reasons)
        self.assertEqual(
            _coverage(undone_surface_fraction=0.60).status, EVIDENCE_FAIL)

    def test_region_stats_split_all_from_reachable(self):
        config = CompletionGateV2Config()
        rows = [
            {"region_id": "a", "status": "WELL_RECONSTRUCTED",
             "observed_surface_count": 10, "expected_presence": 0.9,
             "feasible_candidate_count": 2},
            {"region_id": "b", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.8,
             "feasible_candidate_count": 0},
            {"region_id": "c", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9,
             "feasible_candidate_count": 3},
        ]
        stats = _region_stats({"region_index": rows}, config)
        self.assertEqual(stats[0], 2.0)   # unobserved
        self.assertEqual(stats[1], 2.0)   # high-value anywhere
        self.assertEqual(stats[2], 1.0)   # high-value reachable
        self.assertTrue(stats[4])

    def test_reachability_evidence_keeps_only_reachable_high_value(self):
        snapshot = _snapshot()
        snapshot["metadata"]["high_value_unobserved_count"] = 4.0
        snapshot["metadata"]["region_index"] = [
            {"region_id": "a", "status": "WELL_RECONSTRUCTED",
             "observed_surface_count": 10, "expected_presence": 0.9,
             "feasible_candidate_count": 2},
            {"region_id": "b", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9,
             "feasible_candidate_count": 0},
            {"region_id": "c", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9,
             "feasible_candidate_count": 0},
            {"region_id": "d", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9,
             "feasible_candidate_count": 0},
        ]
        verdict = evaluate_from_snapshot(snapshot)
        coverage = verdict.as_dict()["evidence"][0]
        self.assertEqual(coverage["status"], EVIDENCE_PASS)
        self.assertIn("non_veto:unreachable_high_value_excluded:4", coverage["reasons"])

    def test_reachable_high_value_vetoes(self):
        snapshot = _snapshot()
        snapshot["metadata"]["region_index"] = [
            {"region_id": "a", "status": "WELL_RECONSTRUCTED",
             "observed_surface_count": 10, "expected_presence": 0.9,
             "feasible_candidate_count": 2},
        ] + [
            {"region_id": f"u{i}", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9,
             "feasible_candidate_count": 1}
            for i in range(3)
        ]
        verdict = evaluate_from_snapshot(snapshot)
        coverage = verdict.as_dict()["evidence"][0]
        self.assertEqual(coverage["status"], EVIDENCE_FAIL)
        self.assertIn("high_value_unobserved_above_max:3", coverage["reasons"])


if __name__ == "__main__":
    unittest.main()
