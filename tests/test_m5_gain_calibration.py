"""Unit tests for the M5 online per-source discovery-gain ledger.

Pure Python: the ledger and the pool re-ranking helper never touch Isaac, the
simulator or the network.
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from agent_harness.gain_calibration import SourceCalibration
from agent_harness.scan_loop_v2 import AgentScanLoopV2


@dataclass(frozen=True)
class _Candidate:
    candidate_id: str
    source: str
    predicted_total_gain: float
    feasible: bool = True


@dataclass(frozen=True)
class _Pool:
    candidates: tuple[_Candidate, ...]

    @property
    def feasible(self) -> tuple[_Candidate, ...]:
        return tuple(c for c in self.candidates if c.feasible)


def _loop() -> AgentScanLoopV2:
    """A loop instance with only the state the ranking helper touches."""

    loop = AgentScanLoopV2.__new__(AgentScanLoopV2)
    loop._gain_calibration = SourceCalibration()
    loop._calibration_applied = {}
    loop._log = lambda *_: None
    return loop


class TestSourceCalibration(unittest.TestCase):
    def test_factor_is_one_until_min_samples(self) -> None:
        ledger = SourceCalibration(alpha=0.4, prior=0.6, min_samples=2)
        self.assertEqual(ledger.factor("region_probe"), 1.0)
        self.assertEqual(ledger.record("region_probe", 100.0, 50.0), 1.0)
        self.assertEqual(ledger.factor("region_probe"), 1.0)
        ledger.record("region_probe", 100.0, 50.0)
        self.assertNotEqual(ledger.factor("region_probe"), 1.0)

    def test_ewma_converges_to_a_constant_half_ratio(self) -> None:
        ledger = SourceCalibration(alpha=0.4, prior=0.6, min_samples=2)
        for _ in range(200):
            ledger.record("frontier_expand", 100.0, 50.0)
        # The factor is the EWMA itself, not its inverse: a source that delivers
        # half its promise lands on 0.5 and keeps its rank scaled by that.
        self.assertAlmostEqual(ledger.factor("frontier_expand"), 0.5, places=3)
        entry = ledger.as_dict()["frontier_expand"]
        self.assertAlmostEqual(float(entry["ewma"]), 0.5, places=3)
        self.assertEqual(entry["samples"], 200)
        self.assertAlmostEqual(float(entry["predicted_sum"]), 20000.0, places=3)
        self.assertAlmostEqual(float(entry["actual_sum"]), 10000.0, places=3)

    def test_non_positive_prediction_is_excluded_not_smoothed(self) -> None:
        ledger = SourceCalibration(alpha=0.4, prior=0.6, min_samples=2)
        ledger.record("direction_gap", 100.0, 50.0)
        ledger.record("direction_gap", 100.0, 50.0)
        before = ledger.factor("direction_gap")
        self.assertEqual(ledger.record("direction_gap", 0.0, 999.0), before)
        self.assertEqual(ledger.record("direction_gap", -5.0, 999.0), before)
        entry = ledger.as_dict()["direction_gap"]
        self.assertEqual(entry["samples"], 2)
        self.assertEqual(entry["excluded"], 2)
        self.assertNotIn("nonsense", ledger.as_dict())

    def test_ratio_is_clipped_before_smoothing(self) -> None:
        ledger = SourceCalibration(alpha=1.0, prior=0.6, min_samples=1)
        # One lucky frame promising 10 and delivering 1000 is clipped to 4.0,
        # then the ceiling clips the published factor to 2.0.
        ledger.record("reliability_review", 10.0, 1000.0)
        entry = ledger.as_dict()["reliability_review"]
        self.assertAlmostEqual(float(entry["ewma"]), 4.0, places=6)
        self.assertAlmostEqual(ledger.factor("reliability_review"), 2.0, places=6)

    def test_floor_clips_a_dead_source(self) -> None:
        ledger = SourceCalibration(alpha=1.0, prior=0.6, min_samples=1)
        ledger.record("dead_source", 100.0, 0.0)
        self.assertAlmostEqual(ledger.factor("dead_source"), 0.001, places=6)

    def test_bad_sources_stay_distinguishable_above_the_floor(self) -> None:
        # Measured on the chair (2026-11-28): one source promised 2,472 and
        # delivered 10 (ratio 0.004), another promised 1,642 and delivered 337
        # (ratio 0.205).  The old 0.05 floor collapsed the first onto the second's
        # neighbourhood and made the ledger uninformative.
        ledger = SourceCalibration(alpha=1.0, prior=0.6, min_samples=1)
        ledger.record("catastrophic", 2472.0, 10.0)
        ledger.record("mild", 1642.0, 337.0)
        catastrophic = ledger.factor("catastrophic")
        mild = ledger.factor("mild")
        self.assertAlmostEqual(catastrophic, 10.0 / 2472.0, places=6)
        self.assertGreater(mild / catastrophic, 20.0, (mild, catastrophic))

    def test_demotion_needs_four_consecutive_near_zero_samples(self) -> None:
        ledger = SourceCalibration(demote_below=0.2, demote_after=4)
        for _ in range(3):
            ledger.record("region_probe", 100.0, 1.0)
        self.assertFalse(ledger.is_demoted("region_probe"))
        ledger.record("region_probe", 100.0, 1.0)
        self.assertTrue(ledger.is_demoted("region_probe"))
        # One honest frame clears the streak: demotion is about the recent tail.
        ledger.record("region_probe", 100.0, 100.0)
        self.assertFalse(ledger.is_demoted("region_probe"))

    def test_demotion_ignores_unknown_sources(self) -> None:
        ledger = SourceCalibration()
        self.assertFalse(ledger.is_demoted("never_seen"))
        self.assertEqual(ledger.factor("never_seen"), 1.0)

    def test_as_dict_round_trips_the_numbers(self) -> None:
        ledger = SourceCalibration(alpha=0.4, prior=0.6, min_samples=2)
        ledger.record("frontier_expand", 100.0, 40.0)
        ledger.record("frontier_expand", 100.0, 40.0)
        ledger.record("region_probe", 0.0, 5.0)
        payload = ledger.as_dict()
        self.assertEqual(sorted(payload), ["frontier_expand", "region_probe"])
        entry = payload["frontier_expand"]
        self.assertEqual(entry["samples"], 2)
        self.assertEqual(entry["excluded"], 0)
        self.assertAlmostEqual(float(entry["factor"]), ledger.factor("frontier_expand"))
        self.assertAlmostEqual(float(entry["ewma"]), ledger.factor("frontier_expand"))
        self.assertIs(entry["demoted"], False)
        self.assertIsInstance(entry["samples"], int)
        self.assertEqual(payload["region_probe"]["samples"], 0)
        self.assertEqual(payload["region_probe"]["excluded"], 1)
        self.assertEqual(payload["region_probe"]["factor"], 1.0)


class TestPoolReranking(unittest.TestCase):
    def test_empty_ledger_returns_the_pool_untouched(self) -> None:
        loop = _loop()
        pool = _Pool(
            (
                _Candidate("a", "region_probe", 100.0),
                _Candidate("b", "frontier_expand", 10.0),
            )
        )
        self.assertIs(loop._apply_source_calibration(pool), pool)
        self.assertEqual(loop._calibration_applied, {})

    def test_low_yield_source_loses_rank_but_stays_in_the_pool(self) -> None:
        loop = _loop()
        for _ in range(4):
            loop._gain_calibration.record("frontier_expand", 100.0, 5.0)
        pool = _Pool(
            (
                _Candidate("a", "frontier_expand", 100.0),
                _Candidate("b", "region_probe", 50.0),
            )
        )
        ranked = loop._apply_source_calibration(pool)
        self.assertEqual([c.candidate_id for c in ranked.candidates], ["b", "a"])
        self.assertEqual(len(ranked.candidates), 2)
        self.assertIs(ranked.candidates[0], pool.candidates[1])
        # The raw prediction is never rewritten: the ledger must not measure its
        # own correction, and the prediction error stays comparable.
        self.assertEqual(pool.candidates[0].predicted_total_gain, 100.0)
        self.assertLess(loop._calibration_applied["a"]["factor"], 1.0)
        self.assertAlmostEqual(
            loop._calibration_applied["a"]["rank_key"],
            100.0 * loop._calibration_applied["a"]["factor"],
        )

    def test_demoted_source_goes_last_even_with_the_largest_promise(self) -> None:
        loop = _loop()
        for _ in range(4):
            loop._gain_calibration.record("frontier_expand", 100.0, 0.0)
        self.assertTrue(loop._gain_calibration.is_demoted("frontier_expand"))
        pool = _Pool(
            (
                _Candidate("a", "frontier_expand", 1000.0),
                _Candidate("b", "region_probe", 1.0),
            )
        )
        ranked = loop._apply_source_calibration(pool)
        # 1000 * 0.005 = 5 would still outrank 1.0; demotion forces it last.
        self.assertEqual([c.candidate_id for c in ranked.candidates], ["b", "a"])
        self.assertTrue(loop._calibration_applied["a"]["demoted"])
        self.assertFalse(loop._calibration_applied["b"]["demoted"])

    def test_equal_factors_keep_the_provider_order(self) -> None:
        loop = _loop()
        loop._gain_calibration.record("a_source", 100.0, 100.0)
        loop._gain_calibration.record("a_source", 100.0, 100.0)
        loop._gain_calibration.record("b_source", 100.0, 100.0)
        loop._gain_calibration.record("b_source", 100.0, 100.0)
        pool = _Pool(
            (
                _Candidate("first", "a_source", 10.0),
                _Candidate("second", "b_source", 10.0),
            )
        )
        ranked = loop._apply_source_calibration(pool)
        self.assertEqual([c.candidate_id for c in ranked.candidates], ["first", "second"])

    def test_infeasible_candidates_are_re_ranked_but_never_executed(self) -> None:
        loop = _loop()
        for _ in range(4):
            loop._gain_calibration.record("frontier_expand", 100.0, 0.0)
        pool = _Pool(
            (
                _Candidate("dead", "frontier_expand", 900.0, feasible=False),
                _Candidate("live", "region_probe", 1.0),
            )
        )
        ranked = loop._apply_source_calibration(pool)
        self.assertEqual([c.candidate_id for c in ranked.candidates], ["live", "dead"])
        self.assertEqual([c.candidate_id for c in ranked.feasible], ["live"])


if __name__ == "__main__":
    unittest.main()
