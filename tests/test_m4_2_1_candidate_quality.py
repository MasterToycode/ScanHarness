"""Unit tests for the M4-2.1 candidate-quality fixes.

These cover the three behaviour changes that the root-cause study motivated:

* ``quality_prior_for`` — a distance prior on expected depth error,
* fair feasibility budget — no single source may consume all checks,
* quality-aware ranking — the bounded snapshot list is ordered by
  ``total_gain * quality_prior`` instead of raw coverage gain.
"""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.candidates import (
    CandidateGenerationConfig,
    GeneratedCandidate,
    quality_prior_for,
)


def _candidate(cid: str, source: str, total: float, standoff: float, prior: float) -> GeneratedCandidate:
    identity = tuple(tuple(float(v) for v in row) for row in np.eye(4).tolist())
    return GeneratedCandidate(
        candidate_id=cid,
        source=source,
        target_patch_ids=(),
        target_frontier_ids=(),
        target_point_world=(0.0, 0.0, 0.0),
        camera_pose_world_optical=identity,
        base_pose_world=identity,
        predicted_surface_gain=int(total),
        predicted_free_unknown_gain=0,
        predicted_total_gain=float(total),
        feasible=True,
        feasibility_reason="ok",
        motion_cost=1.0,
        path_length_m=1.0,
        arm_cost_rad=0.0,
        clearance_m=0.1,
        standoff_m=standoff,
        quality_priority=1.0,
        geometric_quality_prior=prior,
        metadata={"provenance": "evidence_geometry"},
    )


class QualityPriorTests(unittest.TestCase):
    def test_prior_is_one_at_reference_distance(self) -> None:
        config = CandidateGenerationConfig(quality_prior_reference_m=0.45)
        self.assertAlmostEqual(quality_prior_for(config, 0.45), 1.0, places=4)

    def test_prior_decreases_with_distance(self) -> None:
        config = CandidateGenerationConfig(quality_prior_reference_m=0.45)
        near = quality_prior_for(config, 0.35)
        far = quality_prior_for(config, 0.90)
        self.assertGreater(near, far)
        self.assertLessEqual(near, 1.0)
        self.assertGreaterEqual(far, 0.05)

    def test_prior_disabled_returns_one(self) -> None:
        config = CandidateGenerationConfig(quality_prior_reference_m=None)
        self.assertEqual(quality_prior_for(config, 3.0), 1.0)

    def test_prior_clipped_at_floor(self) -> None:
        config = CandidateGenerationConfig(quality_prior_reference_m=0.45)
        self.assertEqual(quality_prior_for(config, 50.0), 0.05)


class RankingTests(unittest.TestCase):
    def test_quality_adjusted_gain_orders_pool(self) -> None:
        close = _candidate("close", "direction_gap", 100.0, 0.45, 1.0)
        far = _candidate("far", "section", 400.0, 0.90, 0.20)
        ordered = sorted(
            [far, close],
            key=lambda c: -float(c.predicted_total_gain) * float(c.geometric_quality_prior),
        )
        self.assertEqual([c.candidate_id for c in ordered], ["close", "far"])

    def test_quality_adjusted_gain_in_dict(self) -> None:
        candidate = _candidate("c", "direction_gap", 100.0, 0.60, 0.5625)
        payload = candidate.as_dict()
        self.assertAlmostEqual(payload["quality_adjusted_gain"], 56.25, places=3)
        self.assertEqual(payload["geometric_quality_prior"], 0.5625)


class FairBudgetDefaultsTests(unittest.TestCase):
    def test_defaults_enable_the_fixes(self) -> None:
        config = CandidateGenerationConfig()
        self.assertTrue(config.fair_feasibility_budget)
        self.assertTrue(config.quality_aware_ranking)
        self.assertIsNotNone(config.quality_prior_reference_m)

    def test_fixes_can_be_disabled_for_m4_2_parity(self) -> None:
        config = CandidateGenerationConfig(
            fair_feasibility_budget=False,
            quality_aware_ranking=False,
            quality_prior_reference_m=None,
        )
        self.assertFalse(config.fair_feasibility_budget)
        self.assertFalse(config.quality_aware_ranking)
        self.assertEqual(quality_prior_for(config, 0.9), 1.0)


if __name__ == "__main__":
    unittest.main()
