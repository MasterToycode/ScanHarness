"""M5 coarse-to-fine completion: three independent judgements, one verdict.

The module under test adds global structure (region table, BELLY hypothesis)
and exploration saturation on top of the calibrated local quality checks, and
combines the three with a documented precedence.  These tests pin the failure
directions that matter operationally -- unavailable evidence never passes, an
empty candidate pool is never completion, budget is never completion -- plus
the JSON contract.  No Isaac, no network, no ground truth.
"""

from __future__ import annotations

import json
import unittest

from agent_harness.coarse_to_fine_completion import (
    COMPLETION_VERSION,
    CompletionConfig,
    CompletionVerdict,
    GatePart,
    combine_parts,
    evaluate_completion,
    evaluate_exploration_saturation,
    evaluate_global_structure,
    evaluate_local_quality,
)


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _metric(value, availability="available"):
    return {"value": value, "availability": availability}


def _local_metrics(**overrides):
    metrics = {
        "completeness_score": _metric(0.75),
        "undone_surface_fraction": _metric(0.20),
        "boundary_fraction": _metric(0.10),
        "well_observed_patch_fraction": _metric(0.70),
        "surface_voxel_count": _metric(1200.0),
    }
    metrics.update(overrides)
    return metrics


def _region(region_id, role, status, observed, presence=0.0, confidence=0.0):
    return {
        "region_id": region_id,
        "role": role,
        "status": status,
        "expected_presence": presence,
        "expected_confidence": confidence,
        "observed_surface_count": observed,
        "fine_support_ratio": 1.0 if observed else 0.0,
    }


def _good_regions():
    return [
        _region("r_top_0", "TOP", "WELL_RECONSTRUCTED", 120, 0.9, 0.9),
        _region("r_belly_0", "BELLY", "WELL_RECONSTRUCTED", 80, 0.9, 0.9),
    ]


def _pass_local(feasible=3):
    return GatePart(
        name="local",
        status="PASS",
        metrics={"feasible_candidate_count": float(feasible)},
    )


def _pass_structure():
    return GatePart(name="structure", status="PASS")


def _pass_saturation():
    return GatePart(name="saturation", status="PASS")


def _fail_local(feasible, reason="completeness_below_min:0.500"):
    return GatePart(
        name="local",
        status="FAIL",
        reasons=(reason,),
        metrics={"feasible_candidate_count": float(feasible)},
    )


def _fail_structure(reason="unresolved_hypothesis:r_belly_0:BELLY"):
    return GatePart(name="structure", status="FAIL", reasons=(reason,))


# --------------------------------------------------------------------------- #
# local quality
# --------------------------------------------------------------------------- #
class LocalQualityTest(unittest.TestCase):
    def test_01_local_pass(self):
        part = evaluate_local_quality(_local_metrics(), feasible_candidate_count=3)
        self.assertEqual(part.status, "PASS")
        self.assertEqual(part.name, "local")
        self.assertEqual(part.reasons, ())
        self.assertEqual(part.metrics["feasible_candidate_count"], 3.0)

    def test_02_missing_metric_is_unknown_never_pass(self):
        metrics = _local_metrics()
        del metrics["boundary_fraction"]
        part = evaluate_local_quality(metrics, feasible_candidate_count=3)
        self.assertEqual(part.status, "UNKNOWN")
        self.assertIn("missing_metric:boundary_fraction", part.reasons)
        self.assertIsNone(part.metrics["boundary_fraction"])

        unavailable = _local_metrics(completeness_score=_metric(None, "unavailable"))
        part = evaluate_local_quality(unavailable, feasible_candidate_count=3)
        self.assertEqual(part.status, "UNKNOWN")
        self.assertIn("missing_metric:completeness_score", part.reasons)

    def test_03_low_completeness_fails(self):
        part = evaluate_local_quality(
            _local_metrics(completeness_score=_metric(0.50)),
            feasible_candidate_count=3,
        )
        self.assertEqual(part.status, "FAIL")
        self.assertTrue(
            any(reason.startswith("completeness_below_min:") for reason in part.reasons),
            part.reasons,
        )

    def test_04_high_undone_surface_fails(self):
        part = evaluate_local_quality(
            _local_metrics(undone_surface_fraction=_metric(0.40)),
            feasible_candidate_count=3,
        )
        self.assertEqual(part.status, "FAIL")
        self.assertTrue(
            any(reason.startswith("undone_surface_above_max:") for reason in part.reasons),
            part.reasons,
        )

    def test_05_execution_failures_fail(self):
        part = evaluate_local_quality(
            _local_metrics(),
            feasible_candidate_count=3,
            recent_execution_failures=2,
        )
        self.assertEqual(part.status, "FAIL")
        self.assertIn("execution_failures", part.reasons)
        self.assertEqual(part.metrics["recent_execution_failures"], 2.0)

        tolerated = evaluate_local_quality(
            _local_metrics(),
            feasible_candidate_count=3,
            recent_execution_failures=1,
        )
        self.assertEqual(tolerated.status, "PASS")

    def test_06_no_feasible_candidate_is_not_pass(self):
        part = evaluate_local_quality(_local_metrics(), feasible_candidate_count=0)
        self.assertEqual(part.status, "FAIL")
        self.assertIn("no_feasible_candidate_remaining", part.reasons)

    def test_07_threshold_boundaries_match_calibrated_gate(self):
        exact = _local_metrics(
            completeness_score=_metric(0.69),
            undone_surface_fraction=_metric(0.27),
            boundary_fraction=_metric(0.20),
            well_observed_patch_fraction=_metric(0.55),
        )
        part = evaluate_local_quality(exact, feasible_candidate_count=1)
        self.assertEqual(part.status, "PASS", part.reasons)

        under = _local_metrics(completeness_score=_metric(0.6899))
        part = evaluate_local_quality(under, feasible_candidate_count=1)
        self.assertEqual(part.status, "FAIL")


# --------------------------------------------------------------------------- #
# global structure
# --------------------------------------------------------------------------- #
class GlobalStructureTest(unittest.TestCase):
    def test_08_structure_pass(self):
        part = evaluate_global_structure(_good_regions(), coarse_ready=True)
        self.assertEqual(part.status, "PASS")
        self.assertEqual(part.reasons, ())
        self.assertEqual(part.metrics["region_coverage"], 1.0)
        self.assertEqual(part.metrics["unresolved_high_confidence"], 0.0)

    def test_09_low_region_coverage_fails(self):
        rows = [
            _region("r0", "MID", "NEEDS_FINE_SCAN", 10, 0.1),
            _region("r1", "LOW_A", "UNOBSERVED", 0, 0.1),
            _region("r2", "LOW_B", "UNOBSERVED", 0, 0.1),
            _region("r3", "LOW_C", "UNOBSERVED", 0, 0.1),
        ]
        part = evaluate_global_structure(rows, coarse_ready=True)
        self.assertEqual(part.status, "FAIL")
        self.assertIn("region_coverage_low:0.250", part.reasons)

    def test_10_unresolved_belly_hypothesis_fails(self):
        rows = [
            _region("r_top_0", "TOP", "WELL_RECONSTRUCTED", 100, 0.9, 0.9),
            _region("r_belly_0", "BELLY", "UNOBSERVED", 0, 0.9, 0.9),
            _region("r_side_a", "SIDE_A", "COARSE_OBSERVED", 40, 0.4),
            _region("r_side_b", "SIDE_B", "COARSE_OBSERVED", 40, 0.4),
        ]
        part = evaluate_global_structure(rows, coarse_ready=True)
        self.assertEqual(part.status, "FAIL")
        self.assertIn("unresolved_hypothesis:r_belly_0:BELLY", part.reasons)
        self.assertEqual(part.metrics["unresolved_high_confidence"], 1.0)

    def test_11_top_observed_belly_unobserved_fails(self):
        rows = [
            _region("r_top_0", "TOP", "WELL_RECONSTRUCTED", 100, 0.9, 0.9),
            _region("r_side_a", "SIDE_A", "COARSE_OBSERVED", 40, 0.4),
            _region("r_side_b", "SIDE_B", "COARSE_OBSERVED", 40, 0.4),
            _region("r_belly_0", "BELLY", "UNOBSERVED", 0, 0.2, 0.2),
        ]
        part = evaluate_global_structure(rows, coarse_ready=True)
        self.assertEqual(part.status, "FAIL")
        self.assertIn("belly_hypothesis_unresolved", part.reasons)
        self.assertNotIn("unresolved_hypothesis:r_belly_0:BELLY", part.reasons)
        self.assertEqual(part.metrics["belly_observed"], 0.0)
        self.assertEqual(part.metrics["top_observed"], 1.0)

    def test_12_coarse_not_ready_fails(self):
        part = evaluate_global_structure(_good_regions(), coarse_ready=False)
        self.assertEqual(part.status, "FAIL")
        self.assertIn("coarse_stage_not_ready", part.reasons)

    def test_13_no_region_table_is_unknown(self):
        part = evaluate_global_structure((), coarse_ready=True)
        self.assertEqual(part.status, "UNKNOWN")
        self.assertIn("no_region_table", part.reasons)
        self.assertIsNone(part.metrics["region_coverage"])

    def test_14_coarse_readiness_unknown_is_not_a_failure(self):
        part = evaluate_global_structure(_good_regions(), coarse_ready=None)
        self.assertEqual(part.status, "PASS")
        self.assertIn("coarse_readiness_unknown", part.reasons)
        self.assertIsNone(part.metrics["coarse_ready"])


# --------------------------------------------------------------------------- #
# exploration saturation
# --------------------------------------------------------------------------- #
class SaturationTest(unittest.TestCase):
    def _saturation(self, **overrides):
        kwargs = {
            "surface_growth_voxels": 10.0,
            "growth_window": 2,
            "growth_max_voxels": 150.0,
            "best_feasible_surface_gain": 2.0,
            "remaining_surface_voxels": 100.0,
            "feasible_candidate_count": 3,
        }
        kwargs.update(overrides)
        return evaluate_exploration_saturation(**kwargs)

    def test_15_saturation_pass(self):
        part = self._saturation()
        self.assertEqual(part.status, "PASS")
        self.assertAlmostEqual(part.metrics["predicted_gain_fraction"], 0.02)

    def test_16_growth_unavailable_is_unknown(self):
        part = self._saturation(surface_growth_voxels=None)
        self.assertEqual(part.status, "UNKNOWN")
        self.assertIn("growth_unavailable", part.reasons)

    def test_17_high_gain_fraction_fails(self):
        part = self._saturation(best_feasible_surface_gain=30.0)
        self.assertEqual(part.status, "FAIL")
        self.assertIn("predicted_gain_fraction:0.300", part.reasons)

    def test_18_gain_unavailable_is_unknown(self):
        part = self._saturation(best_feasible_surface_gain=None)
        self.assertEqual(part.status, "UNKNOWN")
        self.assertIn("gain_unavailable", part.reasons)

    def test_19_no_remaining_surface_passes(self):
        part = self._saturation(remaining_surface_voxels=0.0)
        self.assertEqual(part.status, "PASS")
        self.assertIn("no_remaining_surface", part.reasons)

    def test_20_no_feasible_candidate_fails_saturation(self):
        part = self._saturation(feasible_candidate_count=0)
        self.assertEqual(part.status, "FAIL")
        self.assertIn("no_feasible_candidate", part.reasons)

    def test_21_growth_above_calibrated_max_fails(self):
        part = self._saturation(surface_growth_voxels=200.0)
        self.assertEqual(part.status, "FAIL")
        self.assertTrue(
            any(reason.startswith("growth_above_floor:") for reason in part.reasons),
            part.reasons,
        )

    def test_22_growth_between_floor_and_max_fails_saturation(self):
        part = self._saturation(surface_growth_voxels=100.0)
        self.assertEqual(part.status, "FAIL")
        self.assertTrue(
            any(reason.startswith("growth_above_saturation_floor:") for reason in part.reasons),
            part.reasons,
        )


# --------------------------------------------------------------------------- #
# combination
# --------------------------------------------------------------------------- #
class CombineTest(unittest.TestCase):
    def test_23_all_pass_is_complete(self):
        verdict = combine_parts(_pass_local(), _pass_structure(), _pass_saturation())
        self.assertEqual(verdict.status, "COMPLETE")
        self.assertTrue(verdict.allowed)
        self.assertEqual(len(verdict.parts), 3)
        self.assertEqual(verdict.version, COMPLETION_VERSION)

    def test_24_any_unknown_is_uncertain(self):
        unknown = GatePart(
            name="structure",
            status="UNKNOWN",
            reasons=("no_region_table",),
        )
        verdict = combine_parts(_pass_local(), unknown, _pass_saturation())
        self.assertEqual(verdict.status, "UNCERTAIN")
        self.assertFalse(verdict.allowed)
        self.assertIn("part_unknown:structure", verdict.reasons)

    def test_25_no_feasible_candidate_structure_fail_is_blocked(self):
        verdict = combine_parts(
            _fail_local(feasible=0),
            _fail_structure(),
            _pass_saturation(),
        )
        self.assertEqual(verdict.status, "BLOCKED")
        self.assertFalse(verdict.allowed)
        self.assertIn("structure_unresolved_no_feasible_candidate", verdict.reasons)

    def test_26_budget_is_stop_budget_not_completion(self):
        verdict = combine_parts(
            _pass_local(),
            _pass_structure(),
            _pass_saturation(),
            budget_exhausted=True,
        )
        self.assertEqual(verdict.status, "STOP_BUDGET")
        self.assertFalse(verdict.allowed)
        self.assertIn("budget_exhausted_not_completion", verdict.reasons)

        # The invariant is enforced even if a caller passes allowed=True.
        forced = CompletionVerdict(
            status="STOP_BUDGET",
            allowed=True,
            parts=(_pass_local(), _pass_structure(), _pass_saturation()),
        )
        self.assertFalse(forced.allowed)

    def test_27_local_fail_with_feasible_candidates_is_incomplete(self):
        verdict = combine_parts(
            _fail_local(feasible=3),
            _pass_structure(),
            _pass_saturation(),
        )
        self.assertEqual(verdict.status, "INCOMPLETE")
        self.assertFalse(verdict.allowed)
        self.assertIn("completeness_below_min:0.500", verdict.reasons)

    def test_28_saturation_fail_only_is_incomplete_not_blocked(self):
        saturation = GatePart(
            name="saturation",
            status="FAIL",
            reasons=("predicted_gain_fraction:0.300",),
            metrics={"feasible_candidate_count": 3.0},
        )
        verdict = combine_parts(_pass_local(), _pass_structure(), saturation)
        self.assertEqual(verdict.status, "INCOMPLETE")
        self.assertIn("exploration_still_useful", verdict.reasons)

    def test_29_local_fail_without_feasible_is_blocked(self):
        verdict = combine_parts(
            _fail_local(feasible=0),
            _pass_structure(),
            _pass_saturation(),
        )
        self.assertEqual(verdict.status, "BLOCKED")
        self.assertIn("blocked_no_feasible_candidate", verdict.reasons)


# --------------------------------------------------------------------------- #
# end-to-end + JSON contract
# --------------------------------------------------------------------------- #
class EvaluateCompletionTest(unittest.TestCase):
    def _evaluate(self, **overrides):
        kwargs = {
            "metrics": _local_metrics(),
            "region_rows": _good_regions(),
            "feasible_candidate_count": 3,
            "best_feasible_surface_gain": 2.0,
            "surface_growth_voxels": 10.0,
            "remaining_surface_voxels": 100.0,
            "recent_execution_failures": 0,
            "budget_exhausted": False,
            "coarse_ready": True,
        }
        kwargs.update(overrides)
        return evaluate_completion(**kwargs)

    def test_30_all_evidence_good_is_complete(self):
        verdict = self._evaluate()
        self.assertEqual(verdict.status, "COMPLETE")
        self.assertTrue(verdict.allowed)
        local = verdict.parts[0]
        self.assertEqual(local.name, "local")
        self.assertEqual(local.metrics["feasible_candidate_count"], 3.0)
        self.assertEqual(local.metrics["recent_execution_failures"], 0.0)

    def test_31_budget_wins_over_passing_evidence(self):
        verdict = self._evaluate(budget_exhausted=True)
        self.assertEqual(verdict.status, "STOP_BUDGET")
        self.assertFalse(verdict.allowed)

    def test_32_missing_metric_becomes_uncertain(self):
        metrics = _local_metrics()
        del metrics["surface_voxel_count"]
        verdict = self._evaluate(metrics=metrics)
        self.assertEqual(verdict.status, "UNCERTAIN")
        self.assertIn("part_unknown:local", verdict.reasons)
        self.assertIn("missing_metric:surface_voxel_count", verdict.reasons)

    def test_33_belly_unobserved_end_to_end_is_incomplete(self):
        rows = [
            _region("r_top_0", "TOP", "WELL_RECONSTRUCTED", 100, 0.9, 0.9),
            _region("r_side_a", "SIDE_A", "COARSE_OBSERVED", 40, 0.4),
            _region("r_side_b", "SIDE_B", "COARSE_OBSERVED", 40, 0.4),
            _region("r_belly_0", "BELLY", "UNOBSERVED", 0, 0.2, 0.2),
        ]
        verdict = self._evaluate(region_rows=rows)
        self.assertEqual(verdict.status, "INCOMPLETE")
        self.assertIn("belly_hypothesis_unresolved", verdict.reasons)

    def test_34_as_dict_is_json_safe(self):
        verdict = self._evaluate()
        payload = verdict.as_dict()
        text = json.dumps(payload)  # raises if anything is not JSON-safe
        decoded = json.loads(text)
        self.assertEqual(decoded["status"], "COMPLETE")
        self.assertEqual(decoded["version"], COMPLETION_VERSION)
        self.assertTrue(decoded["allowed"])
        self.assertEqual(len(decoded["parts"]), 3)
        for part in decoded["parts"]:
            self.assertIn(part["status"], ("PASS", "FAIL", "UNKNOWN"))
            for value in part["metrics"].values():
                self.assertTrue(value is None or isinstance(value, float), value)

        unknown = evaluate_global_structure(())
        self.assertEqual(json.loads(json.dumps(unknown.as_dict()))["status"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
