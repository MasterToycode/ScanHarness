"""Structural evidence / coverage-contract regression tests for gate v2.

Standard library ``unittest`` only; no Isaac, no GT, no network, no API.  The
project Python is ``D:\\isaac\\sim62\\Scripts\\python.exe`` (no pytest).

These tests lock the gate-side contract behind the real4 repair::

* ``unobserved_region_count`` is mandatory presence evidence (missing means
  ``UNKNOWN``, never a silent pass) and has no threshold knob of its own;
* ``region_coverage_fraction`` is judged by ``min_region_coverage``: reported as
  a ``non_veto:*`` diagnostic by default, a hard fail only under
  ``strict_coverage_gate`` (the default cannot judge a one-sided scan);
* an empty scene (no surface voxels) can never PASS;
* the real4 measured combination fails under the default config *and* under
  ``configs/completion_gate_v2_saturated.json``;
* an all-present, all-passing set still reaches ``COMPLETE`` (the gate is not
  welded shut).
"""

import unittest
from pathlib import Path

from agent_harness.completion_gate_v2 import (
    EVIDENCE_FAIL,
    EVIDENCE_PASS,
    EVIDENCE_UNKNOWN,
    VERDICT_COMPLETE,
    VERDICT_INCOMPLETE,
    VERDICT_UNCERTAIN,
    CompletionGateV2,
    CompletionGateV2Config,
    ConsistencyEvidence,
    CoverageEvidence,
    QualityEvidence,
    ResidualValueEvidence,
    StructuralEvidence,
    load_completion_gate_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SATURATED_CONFIG_PATH = REPO_ROOT / "configs" / "completion_gate_v2_saturated.json"

# real4 final V2 report (measured, see task background).
REAL4_SURFACE_VOXELS = 3674.0
REAL4_UNDONE = 0.238432
REAL4_DIRECTIONAL = 0.373833
REAL4_HIGH_VALUE_UNOBSERVED = 11.0
REAL4_UNOBSERVED_REGIONS = 11.0
REAL4_BANDS = {"x0": 0.3511, "x1": 0.5961, "x2": 0.8655,
               "x3": 1.0, "x4": 1.0, "x5": 1.0}
REAL4_REGION_COVERAGE = 43.0 / 54.0


# --------------------------------------------------------------------------- #
# fixtures: the four non-coverage classes, just inside every threshold
# --------------------------------------------------------------------------- #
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


def _structural_metrics(region_coverage_fraction=0.90):
    return {
        "hypotheses": (),
        "region_coverage_fraction": region_coverage_fraction,
        "underside_like_unresolved": False,
    }


def _real4_coverage_metrics():
    return {
        "surface_voxel_count": REAL4_SURFACE_VOXELS,
        "undone_surface_fraction": REAL4_UNDONE,
        "directional_coverage": REAL4_DIRECTIONAL,
        "band_coverage": dict(REAL4_BANDS),
        "unobserved_region_count": REAL4_UNOBSERVED_REGIONS,
        "high_value_unobserved_count": REAL4_HIGH_VALUE_UNOBSERVED,
    }


def _strict_config():
    """Pre-2026-11 hard-coverage mode: the three relative ratios veto again."""

    return CompletionGateV2Config(strict_coverage_gate=True)


def _evidence_set(config, *, coverage, structural):
    """Non-coverage classes as PASS; the two under test are passed in."""

    def build(cls, metrics):
        return cls.from_metrics(metrics, config=config)

    return dict(
        coverage=coverage,
        quality=build(QualityEvidence, _quality_metrics()),
        consistency=build(ConsistencyEvidence, _consistency_metrics()),
        residual=build(ResidualValueEvidence, _residual_metrics()),
        structural=structural,
    )


def _verdict(config, *, coverage, structural, step=20):
    gate = CompletionGateV2(config)
    return gate.evaluate(decision_step=step,
                         **_evidence_set(config, coverage=coverage,
                                         structural=structural))


# --------------------------------------------------------------------------- #
# 1. 54 regions, only 1 observed -> region coverage ~1/54 must FAIL
# --------------------------------------------------------------------------- #
class TestRegionCoverageOneOfFiftyFour(unittest.TestCase):
    def test_structural_check_reports_region_coverage_low_without_veto(self):
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(1.0 / 54.0))
        self.assertEqual(structural.status, EVIDENCE_PASS)
        self.assertIn("non_veto:region_coverage_low:0.019",
                      structural.reasons)

    def test_structural_check_fails_region_coverage_low_under_strict_gate(self):
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(1.0 / 54.0), config=_strict_config())
        self.assertEqual(structural.status, EVIDENCE_FAIL)
        self.assertIn("region_coverage_low:0.019", structural.reasons)

    def test_gate_verdict_cannot_pass_with_one_of_fifty_four_regions(self):
        # Strict gate: the 1/54 region table must still veto.
        cfg = _strict_config()
        coverage = CoverageEvidence.from_metrics(
            _real4_coverage_metrics(), config=cfg)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(1.0 / 54.0), config=cfg)
        verdict = _verdict(cfg, coverage=coverage, structural=structural)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("evidence_failed:structural", verdict.reasons)
        self.assertIn("region_coverage_low:0.019", verdict.reasons)


# --------------------------------------------------------------------------- #
# 2. unobserved_region_count is mandatory presence evidence, not a threshold
# --------------------------------------------------------------------------- #
class TestUnobservedRegionCountIsMandatory(unittest.TestCase):
    def test_metric_is_declared_but_not_a_threshold_knob(self):
        self.assertIn("unobserved_region_count", CoverageEvidence._METRIC_FIELDS)
        self.assertFalse(hasattr(CompletionGateV2Config(),
                                 "max_unobserved_regions"))

    def test_missing_metric_is_unknown(self):
        metrics = _real4_coverage_metrics()
        del metrics["unobserved_region_count"]
        coverage = CoverageEvidence.from_metrics(metrics)
        self.assertEqual(coverage.status, EVIDENCE_UNKNOWN)
        self.assertIn("missing_metric:unobserved_region_count", coverage.reasons)

    def test_missing_metric_makes_the_gate_uncertain_not_complete(self):
        cfg = CompletionGateV2Config()
        metrics = _real4_coverage_metrics()
        del metrics["unobserved_region_count"]
        coverage = CoverageEvidence.from_metrics(metrics, config=cfg)
        self.assertEqual(coverage.status, EVIDENCE_UNKNOWN)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(0.90), config=cfg)
        verdict = _verdict(cfg, coverage=coverage, structural=structural)
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        self.assertFalse(verdict.allowed)
        self.assertIn("evidence_unknown:coverage", verdict.reasons)
        self.assertIn("missing_metric:unobserved_region_count", verdict.reasons)

    def test_present_count_is_reported_and_not_thresholded(self):
        # 11 unobserved regions are allowed to be *reported*; the failure in
        # real4 comes from high-value count and coverage fraction, not here.
        coverage = CoverageEvidence.from_metrics({
            "surface_voxel_count": 900.0,
            "undone_surface_fraction": 0.10,
            "directional_coverage": 0.80,
            "band_coverage": {"x0": 0.90},
            "unobserved_region_count": 11.0,
            "high_value_unobserved_count": 0.0,
        })
        self.assertEqual(coverage.status, EVIDENCE_PASS)
        self.assertEqual(coverage.metrics["unobserved_region_count"], 11.0)


# --------------------------------------------------------------------------- #
# 3. empty scene: no surface voxels can never PASS
# --------------------------------------------------------------------------- #
class TestEmptySceneNeverPasses(unittest.TestCase):
    def test_zero_surface_fails_coverage_even_if_every_aggregate_is_full(self):
        coverage = CoverageEvidence.from_metrics({
            "surface_voxel_count": 0.0,
            "undone_surface_fraction": 0.0,
            "directional_coverage": 1.0,
            "band_coverage": {f"x{i}": 1.0 for i in range(6)},
            "unobserved_region_count": 54.0,
            "high_value_unobserved_count": 0.0,
        })
        self.assertEqual(coverage.status, EVIDENCE_FAIL)
        self.assertIn("surface_voxels_below_min:0.0", coverage.reasons)

    def test_gate_with_empty_scene_is_incomplete(self):
        cfg = CompletionGateV2Config()
        coverage = CoverageEvidence.from_metrics({
            "surface_voxel_count": 0.0,
            "undone_surface_fraction": 0.0,
            "directional_coverage": 0.0,
            "band_coverage": {"x0": 0.0},
            "unobserved_region_count": 54.0,
            "high_value_unobserved_count": 0.0,
        }, config=cfg)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(0.0), config=cfg)
        verdict = _verdict(cfg, coverage=coverage, structural=structural)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("evidence_failed:coverage", verdict.reasons)
        self.assertIn("surface_voxels_below_min:0.0", verdict.reasons)
        # Structural passes, so its diagnostic lives on the evidence record
        # (a passing class contributes no top-level failure reason).
        structural_payload = verdict.as_dict()["evidence"][4]
        self.assertEqual(structural_payload["status"], EVIDENCE_PASS)
        self.assertIn("non_veto:region_coverage_low:0.000",
                      structural_payload["reasons"])

    def test_gate_with_unknown_region_coverage_is_uncertain(self):
        cfg = CompletionGateV2Config()
        coverage = CoverageEvidence.from_metrics({
            "surface_voxel_count": 0.0,
            "undone_surface_fraction": 0.0,
            "directional_coverage": 0.0,
            "band_coverage": {"x0": 0.0},
            "unobserved_region_count": 54.0,
            "high_value_unobserved_count": 0.0,
        }, config=cfg)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(None), config=cfg)
        verdict = _verdict(cfg, coverage=coverage, structural=structural)
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        self.assertFalse(verdict.allowed)
        self.assertIn("missing_metric:region_coverage_fraction", verdict.reasons)


# --------------------------------------------------------------------------- #
# 4. real4 measured combination: FAIL under default and saturated configs
# --------------------------------------------------------------------------- #
class TestReal4MeasuredCombinationFails(unittest.TestCase):
    def test_default_config_fails_on_high_value_and_reports_coverage(self):
        # Default (non-strict): directional / band / region are diagnostics, so
        # the failure that still vetoes is the high-value unobserved count.
        cfg = CompletionGateV2Config()
        coverage = CoverageEvidence.from_metrics(
            _real4_coverage_metrics(), config=cfg)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(REAL4_REGION_COVERAGE), config=cfg)
        verdict = _verdict(cfg, coverage=coverage, structural=structural)

        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("evidence_failed:coverage", verdict.reasons)
        self.assertIn("high_value_unobserved_above_max:11", verdict.reasons)
        # The measured ratios are still recorded, marked as non-vetoing.
        self.assertIn("non_veto:directional_coverage_below_min:0.374",
                      verdict.reasons)
        self.assertIn("non_veto:band_below_min:x0:0.351", verdict.reasons)
        structural_payload = verdict.as_dict()["evidence"][4]
        self.assertEqual(structural_payload["status"], EVIDENCE_PASS)
        self.assertIn("non_veto:region_coverage_low:0.796",
                      structural_payload["reasons"])
        # unobserved_region_count is present, so nothing is missing.
        self.assertNotIn("missing_metric:unobserved_region_count",
                         verdict.reasons)

    def test_strict_gate_reproduces_the_old_hard_fails(self):
        # strict_coverage_gate=True is the pre-2026-11 behaviour: all three
        # relative coverage ratios fail the run as well.
        cfg = _strict_config()
        coverage = CoverageEvidence.from_metrics(
            _real4_coverage_metrics(), config=cfg)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(REAL4_REGION_COVERAGE), config=cfg)
        verdict = _verdict(cfg, coverage=coverage, structural=structural)

        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("evidence_failed:coverage", verdict.reasons)
        self.assertIn("evidence_failed:structural", verdict.reasons)
        self.assertIn("region_coverage_low:0.796", verdict.reasons)
        self.assertIn("high_value_unobserved_above_max:11", verdict.reasons)
        self.assertIn("directional_coverage_below_min:0.374", verdict.reasons)
        self.assertIn("band_below_min:x0:0.351", verdict.reasons)

    def test_saturated_config_fails_on_high_value_only(self):
        cfg = load_completion_gate_v2(SATURATED_CONFIG_PATH)
        coverage = CoverageEvidence.from_metrics(
            _real4_coverage_metrics(), config=cfg)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(REAL4_REGION_COVERAGE), config=cfg)
        self.assertEqual(structural.status, EVIDENCE_PASS)
        verdict = _verdict(cfg, coverage=coverage, structural=structural)

        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("evidence_failed:coverage", verdict.reasons)
        self.assertIn("high_value_unobserved_above_max:11", verdict.reasons)
        # Saturated thresholds: every band passes (min_band_coverage=0.2),
        # region coverage 0.796 passes (min 0.75), directional 0.374 passes.
        self.assertFalse(any(reason.startswith("band_below_min")
                             for reason in verdict.reasons))
        self.assertNotIn("region_coverage_low:0.796", verdict.reasons)
        self.assertNotIn("directional_coverage_below_min:0.374",
                         verdict.reasons)


# --------------------------------------------------------------------------- #
# 5. all metrics present and passing -> the gate can still say COMPLETE
# --------------------------------------------------------------------------- #
class TestAllMetricsPresentCanPass(unittest.TestCase):
    def test_each_class_passes_and_gate_reaches_complete(self):
        cfg = CompletionGateV2Config()
        coverage = CoverageEvidence.from_metrics({
            "surface_voxel_count": 900.0,
            "undone_surface_fraction": 0.10,
            "directional_coverage": 0.80,
            "band_coverage": {"x0": 0.90, "x1": 0.70},
            "unobserved_region_count": 3.0,
            "high_value_unobserved_count": 0.0,
        }, config=cfg)
        structural = StructuralEvidence.from_metrics(
            _structural_metrics(0.90), config=cfg)
        self.assertEqual(coverage.status, EVIDENCE_PASS)
        self.assertEqual(structural.status, EVIDENCE_PASS)

        gate = CompletionGateV2(cfg)
        first = gate.evaluate(decision_step=12,
                              **_evidence_set(cfg, coverage=coverage,
                                              structural=structural))
        self.assertEqual(first.status, VERDICT_INCOMPLETE)
        self.assertIn("awaiting_stable_rounds:1/2", first.reasons)
        second = gate.evaluate(decision_step=12,
                               **_evidence_set(cfg, coverage=coverage,
                                               structural=structural))
        self.assertEqual(second.status, VERDICT_COMPLETE)
        self.assertTrue(second.allowed)


if __name__ == "__main__":
    unittest.main()
