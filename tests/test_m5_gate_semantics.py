"""Semantic regression tests for the M5 completion gate v2 (2026-11 gate fix).

Standard library ``unittest`` only; no Isaac, no GT, no model API, no network.
The project Python is ``D:\\isaac\\sim62\\Scripts\\python.exe`` (no pytest).

These tests pin the four semantics added after the H-arm runs never reached
``COMPLETE``:

1. a single-sided scan can complete -- the three relative coverage ratios report
   but do not veto by default, and ``strict_coverage_gate`` re-enables the veto;
2. "nothing more is worth shooting" is ``STOP_SATURATED``: an allowed stop that
   is explicitly *not* completion;
3. ``recent_failure_count`` is a sliding window over the last
   ``failure_window_steps`` decision steps, not an episode total;
4. ``metadata.budget_exhausted`` is pooled into ``STOP_BUDGET``, and budget
   exhaustion is never completion.
"""

import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.completion_gate_v2 import (
    EVIDENCE_FAIL,
    EVIDENCE_PASS,
    VERDICT_BLOCKED,
    VERDICT_COMPLETE,
    VERDICT_INCOMPLETE,
    VERDICT_SATURATED,
    VERDICT_STOP_BUDGET,
    VERDICT_UNCERTAIN,
    CompletionGateV2,
    CompletionGateV2Config,
    ConsistencyEvidence,
    CoverageEvidence,
    QualityEvidence,
    ResidualValueEvidence,
    StructuralEvidence,
    evaluate_from_snapshot,
    load_completion_gate_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_CONFIG_PATH = REPO_ROOT / "configs" / "completion_gate_v2_main.json"


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _metric(value):
    return {"value": value, "availability": "available"}


def _one_sided_snapshot(*, undone=0.10, directional=0.40, region_coverage=0.30,
                        boundary=0.10, high_value=None, best_gain=0.0, growth=0.0,
                        decision_step=12, failed_candidates=None,
                        budget_exhausted=None):
    """A wrist-camera scan of one side: full quality, partial coverage.

    Defaults are the acceptance scenario: ``undone`` passes, two of three axial
    bands are missing, directional coverage is 0.40 (a one-sided scan's ceiling
    is ~0.50), region coverage is 0.30 (free air counted in the denominator),
    and no further view promises surface (best gain 0, growth 0, no high-value
    unobserved region).
    """

    metadata = {
        "decision_step": decision_step,
        # Two of three axial bands below min_band_coverage=0.45.
        "band_coverage": {"axis0_0": 0.90, "axis0_1": 0.0, "axis0_2": 0.0},
        "region_coverage_fraction": region_coverage,
        "region_index": [
            {"region_id": "axis0_0", "status": "WELL_RECONSTRUCTED",
             "observed_surface_count": 30, "expected_presence": 0.9,
             "feasible_candidate_count": 1},
            {"region_id": "axis0_1", "status": "WELL_RECONSTRUCTED",
             "observed_surface_count": 25, "expected_presence": 0.9,
             "feasible_candidate_count": 1},
        ],
    }
    if high_value is not None:
        metadata["high_value_unobserved_count"] = high_value
    if budget_exhausted is not None:
        metadata["budget_exhausted"] = budget_exhausted
    half = growth / 2.0
    return {
        "metadata": metadata,
        "target_map": {"surface_voxels": 1000.0, "done_voxels": 400.0},
        "reconstruction_evidence": {
            "completeness": {
                "available": True,
                "surface_voxel_count": _metric(1000.0),
                "direction_coverage": _metric(directional),
                "well_observed_patch_fraction": _metric(0.80),
                "boundary_fraction": _metric(boundary),
                "sampling_adequacy": _metric(0.90),
                "support_observations": _metric(6.0),
            },
            "exploration": {
                "available": True,
                "undone_surface_fraction": _metric(undone),
            },
            "reliability": {
                "available": True,
                "cross_view_depth_residual_m": _metric(0.01),
                "point_to_plane_residual_m": _metric(0.01),
                "overlap_ratio": _metric(0.50),
                "pose_drift_proxy_m": _metric(0.01),
                "depth_valid_ratio": _metric(0.80),
                "local_plane_stability_m": _metric(0.01),
            },
        },
        "candidate_views": {
            "candidate_list": [
                {"candidate_id": "cand_1", "feasible": True,
                 "predicted_surface_gain": best_gain},
            ],
        },
        "agent_history": {
            "recent_decisions": [
                {"actual_new_surface_voxels": half},
                {"actual_new_surface_voxels": half},
            ],
            "failed_candidates": list(failed_candidates or ()),
        },
        "task_state": {"remaining_budget": 5},
    }


def _strict_config():
    return CompletionGateV2Config(strict_coverage_gate=True)


# --------------------------------------------------------------------------- #
# 1. a single-sided scan can complete
# --------------------------------------------------------------------------- #
class TestSingleSidedScanCanComplete(unittest.TestCase):
    def test_single_sided_snapshot_reaches_complete(self):
        gate = CompletionGateV2()
        first = evaluate_from_snapshot(_one_sided_snapshot(), gate=gate)
        second = evaluate_from_snapshot(_one_sided_snapshot(), gate=gate)
        self.assertEqual(first.status, VERDICT_INCOMPLETE)
        self.assertIn("awaiting_stable_rounds:1/2", first.reasons)
        self.assertEqual(second.status, VERDICT_COMPLETE)
        self.assertTrue(second.allowed)

    def test_the_ratios_are_still_reported_as_diagnostics(self):
        verdict = evaluate_from_snapshot(_one_sided_snapshot())
        coverage = verdict.as_dict()["evidence"][0]
        self.assertEqual(coverage["status"], EVIDENCE_PASS)
        self.assertIn("non_veto:directional_coverage_below_min:0.400",
                      coverage["reasons"])
        self.assertIn("non_veto:band_below_min:axis0_1:0.000",
                      coverage["reasons"])
        self.assertIn("non_veto:band_below_min:axis0_2:0.000",
                      coverage["reasons"])
        structural = verdict.as_dict()["evidence"][4]
        self.assertEqual(structural["status"], EVIDENCE_PASS)
        self.assertIn("non_veto:region_coverage_low:0.300",
                      structural["reasons"])

    def test_strict_gate_vetoes_the_same_snapshot(self):
        verdict = evaluate_from_snapshot(_one_sided_snapshot(),
                                         config=_strict_config())
        self.assertNotEqual(verdict.status, VERDICT_COMPLETE)
        self.assertIn("evidence_failed:coverage", verdict.reasons)
        coverage = verdict.as_dict()["evidence"][0]
        self.assertEqual(coverage["status"], EVIDENCE_FAIL)
        self.assertIn("directional_coverage_below_min:0.400", verdict.reasons)
        self.assertIn("band_below_min:axis0_1:0.000", verdict.reasons)
        self.assertIn("band_below_min:axis0_2:0.000", verdict.reasons)
        self.assertIn("evidence_failed:structural", verdict.reasons)
        self.assertIn("region_coverage_low:0.300", verdict.reasons)


# --------------------------------------------------------------------------- #
# 2. saturation is a stop, never completion
# --------------------------------------------------------------------------- #
class TestSaturationIsAStopNotCompletion(unittest.TestCase):
    def test_unfinished_snapshot_does_not_saturate_on_raw_undone(self):
        # Even with reachability evidence (the residue looks unreachable-only),
        # a raw undone of 0.60 is not a stop authority: the exemption is a proxy,
        # not a denominator repair, and STOP_NO_PROGRESS is the separate
        # capability-exhaustion channel.
        verdict = evaluate_from_snapshot(
            _one_sided_snapshot(undone=0.60, boundary=0.30))
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("evidence_failed:quality", verdict.reasons)

    def test_valueless_snapshot_with_clean_undone_stops_saturated(self):
        verdict = evaluate_from_snapshot(
            _one_sided_snapshot(undone=0.10, boundary=0.30))
        self.assertEqual(verdict.status, VERDICT_SATURATED)
        self.assertNotEqual(verdict.status, VERDICT_COMPLETE)
        self.assertTrue(verdict.allowed)
        self.assertIn("saturated_not_completion", verdict.reasons)
        self.assertIn("saturated_high_value_unobserved:0", verdict.reasons)
        self.assertIn("Saturation is not completion", verdict.summary)
        self.assertIn("STOP_SATURATED", verdict.summary)

    def test_saturation_needs_no_stable_rounds(self):
        verdict = evaluate_from_snapshot(
            _one_sided_snapshot(undone=0.10, boundary=0.30))
        self.assertEqual(verdict.stable_count, 0)

    def test_missing_evidence_outranks_saturation(self):
        snapshot = _one_sided_snapshot(undone=0.60)
        del snapshot["reconstruction_evidence"]["reliability"]["depth_valid_ratio"]
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_UNCERTAIN)
        self.assertFalse(verdict.allowed)

    def test_no_feasible_candidate_is_blocked_not_saturated(self):
        snapshot = _one_sided_snapshot(undone=0.60)
        snapshot["candidate_views"] = {"candidate_list": [
            {"candidate_id": "cand_1", "feasible": False,
             "predicted_surface_gain": 0.0},
        ]}
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_BLOCKED)
        self.assertFalse(verdict.allowed)

    def test_pending_high_value_region_keeps_the_run_incomplete(self):
        snapshot = _one_sided_snapshot(undone=0.60, high_value=3.0)
        snapshot["metadata"]["region_index"] += [
            {"region_id": f"hv{i}", "status": "UNOBSERVED",
             "observed_surface_count": 0, "expected_presence": 0.9,
             "feasible_candidate_count": 1}
            for i in range(3)
        ]
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("high_value_unobserved_above_max:3", verdict.reasons)

    def test_high_best_gain_keeps_the_run_incomplete(self):
        verdict = evaluate_from_snapshot(
            _one_sided_snapshot(undone=0.60, best_gain=80.0))
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertFalse(verdict.allowed)
        self.assertIn("best_gain_above_max:80.0", verdict.reasons)

    def test_empty_map_is_incomplete_not_saturated(self):
        snapshot = _one_sided_snapshot(undone=0.60)
        snapshot["reconstruction_evidence"]["completeness"][
            "surface_voxel_count"] = _metric(0.0)
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_INCOMPLETE)
        self.assertIn("surface_voxels_below_min:0.0", verdict.reasons)

    def test_budget_outranks_saturation(self):
        verdict = evaluate_from_snapshot(
            _one_sided_snapshot(undone=0.60, budget_exhausted=True))
        self.assertEqual(verdict.status, VERDICT_STOP_BUDGET)


# --------------------------------------------------------------------------- #
# 3. failure count slides with the decision step
# --------------------------------------------------------------------------- #
class TestFailureWindow(unittest.TestCase):
    @staticmethod
    def _failed(steps):
        return [
            {"candidate_id": f"cand_{index}", "reason": "unreachable",
             "step": step}
            for index, step in enumerate(steps)
        ]

    def test_old_failures_outside_the_window_do_not_pin_the_gate(self):
        # 10 failures in the episode, only one inside the last 5 steps
        # (decision_step 20 -> window [15, 20]).
        snapshot = _one_sided_snapshot(
            decision_step=20, failed_candidates=self._failed(
                list(range(1, 10)) + [18]))
        gate = CompletionGateV2()
        evaluate_from_snapshot(snapshot, gate=gate)
        verdict = evaluate_from_snapshot(snapshot, gate=gate)
        self.assertEqual(verdict.status, VERDICT_COMPLETE)
        self.assertTrue(verdict.allowed)
        self.assertFalse(any(reason.startswith("recent_failures_above_max")
                             for reason in verdict.reasons))

    def test_three_failures_inside_the_window_are_over_the_limit(self):
        snapshot = _one_sided_snapshot(
            decision_step=20, failed_candidates=self._failed(
                list(range(1, 8)) + [17, 18, 19]))
        verdict = evaluate_from_snapshot(snapshot)
        self.assertNotEqual(verdict.status, VERDICT_COMPLETE)
        self.assertIn("evidence_failed:residual", verdict.reasons)
        self.assertIn("recent_failures_above_max:3", verdict.reasons)

    def test_entries_without_step_degrade_to_the_episode_total(self):
        entries = [{"candidate_id": f"cand_{index}", "reason": "unreachable"}
                   for index in range(3)]
        snapshot = _one_sided_snapshot(decision_step=20,
                                       failed_candidates=entries)
        verdict = evaluate_from_snapshot(snapshot)
        self.assertIn("recent_failures_above_max:3", verdict.reasons)
        self.assertTrue(any(
            reason.startswith("failure_window_degraded:missing_step")
            for reason in verdict.reasons))

    def test_unknown_decision_step_degrades_to_the_episode_total(self):
        snapshot = _one_sided_snapshot(
            decision_step=None,
            failed_candidates=self._failed(range(1, 4)))
        verdict = evaluate_from_snapshot(snapshot)
        self.assertIn("recent_failures_above_max:3", verdict.reasons)
        self.assertTrue(any(
            reason.startswith("failure_window_degraded:unknown_decision_step")
            for reason in verdict.reasons))

    def test_window_is_measured_backwards_from_the_decision_step(self):
        # step 16 is inside [15, 20]; the two step-14 entries are outside, so the
        # windowed count is 1 even though the episode holds 3 failures.
        snapshot = _one_sided_snapshot(
            decision_step=20, failed_candidates=self._failed([14, 14, 16]))
        verdict = evaluate_from_snapshot(snapshot)
        residual = verdict.as_dict()["evidence"][3]
        self.assertEqual(residual["status"], EVIDENCE_PASS)
        self.assertEqual(residual["metrics"]["recent_failure_count"], 1.0)


# --------------------------------------------------------------------------- #
# 4. budget exhaustion is a stop, never completion
# --------------------------------------------------------------------------- #
class TestBudgetIsNeverCompletion(unittest.TestCase):
    def test_metadata_budget_exhausted_is_stop_budget(self):
        snapshot = _one_sided_snapshot(budget_exhausted=True)
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_STOP_BUDGET)
        self.assertFalse(verdict.allowed)
        self.assertIn("not completion", verdict.summary.lower())

    def test_task_state_budget_still_stops(self):
        snapshot = _one_sided_snapshot()
        snapshot["task_state"] = {"remaining_budget": 0}
        verdict = evaluate_from_snapshot(snapshot)
        self.assertEqual(verdict.status, VERDICT_STOP_BUDGET)
        self.assertFalse(verdict.allowed)

    def test_budget_exhausted_false_does_not_stop(self):
        snapshot = _one_sided_snapshot(budget_exhausted=False)
        gate = CompletionGateV2()
        evaluate_from_snapshot(snapshot, gate=gate)
        verdict = evaluate_from_snapshot(snapshot, gate=gate)
        self.assertEqual(verdict.status, VERDICT_COMPLETE)


# --------------------------------------------------------------------------- #
# 5. the pre-existing public API still works
# --------------------------------------------------------------------------- #
def _legacy_evidence():
    coverage = CoverageEvidence.from_metrics({
        "surface_voxel_count": 900.0,
        "undone_surface_fraction": 0.10,
        "directional_coverage": 0.80,
        "band_coverage": {"axis0_0": 0.90, "axis0_1": 0.70},
        "unobserved_region_count": 3.0,
        "high_value_unobserved_count": 0.0,
    })
    quality = QualityEvidence.from_metrics({
        "well_observed_patch_fraction": 0.80,
        "sampling_adequacy": 0.90,
        "boundary_fraction": 0.10,
        "median_support_observations": 6.0,
        "local_plane_stability_m": 0.01,
    })
    consistency = ConsistencyEvidence.from_metrics({
        "cross_view_residual_m": 0.01,
        "point_to_plane_residual_m": 0.01,
        "overlap_ratio": 0.50,
        "pose_drift_proxy_m": 0.01,
        "depth_valid_ratio": 0.80,
    })
    residual = ResidualValueEvidence.from_metrics({
        "feasible_candidate_count": 5.0,
        "best_feasible_surface_gain": 10.0,
        "remaining_surface_voxels": 500.0,
        "recent_surface_growth_voxels": 5.0,
        "growth_window": 2.0,
        "recent_failure_count": 0.0,
    })
    structural = StructuralEvidence.from_metrics({
        "hypotheses": (("axis0_panel", 0.8, True),),
        "region_coverage_fraction": 0.90,
        "underside_like_unresolved": False,
    })
    return dict(coverage=coverage, quality=quality, consistency=consistency,
                residual=residual, structural=structural)


class TestLegacyApiStillWorks(unittest.TestCase):
    def test_evaluate_keyword_api_unchanged(self):
        gate = CompletionGateV2()
        first = gate.evaluate(decision_step=12, **_legacy_evidence())
        second = gate.evaluate(decision_step=12, **_legacy_evidence())
        self.assertEqual(first.status, VERDICT_INCOMPLETE)
        self.assertEqual(second.status, VERDICT_COMPLETE)
        self.assertTrue(second.allowed)

    def test_evaluate_from_snapshot_old_call_shape(self):
        first = evaluate_from_snapshot(_one_sided_snapshot())
        self.assertEqual(first.status, VERDICT_INCOMPLETE)
        second = evaluate_from_snapshot(_one_sided_snapshot(), decision_step=12)
        self.assertEqual(second.status, VERDICT_INCOMPLETE)  # fresh gate

    def test_verdict_dict_shape_is_stable(self):
        payload = evaluate_from_snapshot(_one_sided_snapshot()).as_dict()
        self.assertEqual(
            set(payload),
            {"version", "status", "allowed", "stable_count", "summary",
             "reasons", "evidence"})
        json.dumps(payload, allow_nan=False)

    def test_main_config_loads_with_the_new_keys(self):
        cfg = load_completion_gate_v2(MAIN_CONFIG_PATH)
        self.assertFalse(cfg.strict_coverage_gate)
        self.assertEqual(cfg.failure_window_steps, 5)
        # Every pre-existing threshold is untouched.
        self.assertEqual(cfg.min_directional_coverage, 0.55)
        self.assertEqual(cfg.min_band_coverage, 0.45)
        self.assertEqual(cfg.max_undone, 0.25)
        self.assertEqual(cfg.max_high_value_unobserved, 2)
        self.assertEqual(cfg.min_region_coverage, 0.85)
        self.assertEqual(cfg.max_best_gain, 40.0)
        self.assertEqual(cfg.max_recent_growth, 40.0)
        self.assertEqual(cfg.max_recent_failures, 2)
        self.assertEqual(cfg.min_decision_steps, 12)
        self.assertEqual(cfg.stable_rounds, 2)

    def test_old_config_file_without_new_keys_uses_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "completion_gate_v2_old.json"
            path.write_text(json.dumps({"max_undone": 0.30}), encoding="utf-8")
            cfg = load_completion_gate_v2(path)
        self.assertFalse(cfg.strict_coverage_gate)
        self.assertEqual(cfg.failure_window_steps, 5)
        self.assertEqual(cfg.max_undone, 0.30)

    def test_unknown_config_key_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "completion_gate_v2_bad.json"
            path.write_text(json.dumps({"strict_coverage_veto": True}),
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                load_completion_gate_v2(path)


if __name__ == "__main__":
    unittest.main()
