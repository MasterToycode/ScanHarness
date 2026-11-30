"""STOP_NO_PROGRESS must not depend on the raw undone fraction.

Regression for the 2026-11-30 hole: `_no_progress_reasons` used to return
``None`` whenever ``undone_surface_fraction > max_undone``.  A surface with more
than a quarter of its area permanently self-occluded therefore never reached
either stop channel, and the episode could only end when an external budget ran
out — the exact failure mode this gate exists to prevent.  Capability exhaustion
is orthogonal to completeness: the raw fraction is recorded, not vetoed, and
COMPLETE keeps its own hard ``max_undone`` gate.
"""

from __future__ import annotations

import unittest

from agent_harness.completion_gate_v2 import (
    CompletionGateV2Config,
    CoverageEvidence,
    ResidualValueEvidence,
    _no_progress_reasons,
)


def _config() -> CompletionGateV2Config:
    return CompletionGateV2Config(
        min_surface_voxels=200,
        min_decision_steps=12,
        max_undone=0.25,
        no_progress_window=4,
        max_frontier_shrink_fraction=0.05,
        strict_coverage_gate=False,
    )


def _evidence(*, undone: float, streak: float, shrink: float,
              surface: float = 1000.0, feasible: float = 3.0):
    config = _config()
    coverage = CoverageEvidence.from_metrics(
        {
            "surface_voxel_count": surface,
            "undone_surface_fraction": undone,
            "high_value_unobserved_count": 0.0,
        },
        config=config,
    )
    residual = ResidualValueEvidence.from_metrics(
        {
            "feasible_candidate_count": feasible,
            "no_progress_streak": streak,
            "no_progress_epsilon": 5.0,
            "no_progress_frontier_shrink_fraction": shrink,
        },
        config=config,
    )
    return config, [coverage, None, None, residual]


class TestNoProgressIgnoresUndone(unittest.TestCase):
    def test_high_undone_still_permits_a_capability_exhaustion_stop(self) -> None:
        config, evidence = _evidence(undone=0.45, streak=6.0, shrink=0.01)
        reasons = _no_progress_reasons(evidence, config, 30)
        self.assertIsNotNone(reasons)
        assert reasons is not None
        # The remaining surface is reported, not used as a veto.
        self.assertTrue(
            any(r.startswith("no_progress_undone_left:0.450") for r in reasons),
            reasons,
        )

    def test_low_undone_also_stops(self) -> None:
        config, evidence = _evidence(undone=0.10, streak=6.0, shrink=0.01)
        reasons = _no_progress_reasons(evidence, config, 30)
        self.assertIsNotNone(reasons)
        assert reasons is not None
        self.assertTrue(any(r.startswith("no_progress_undone_left:0.100") for r in reasons))

    def test_a_short_streak_is_not_exhaustion(self) -> None:
        config, evidence = _evidence(undone=0.45, streak=2.0, shrink=0.01)
        self.assertIsNone(_no_progress_reasons(evidence, config, 30))

    def test_a_shrinking_frontier_is_still_progress(self) -> None:
        config, evidence = _evidence(undone=0.45, streak=6.0, shrink=0.30)
        self.assertIsNone(_no_progress_reasons(evidence, config, 30))

    def test_the_step_floor_still_applies(self) -> None:
        config, evidence = _evidence(undone=0.45, streak=6.0, shrink=0.01)
        self.assertIsNone(_no_progress_reasons(evidence, config, 5))

    def test_a_trivial_map_still_needs_more_scanning(self) -> None:
        config, evidence = _evidence(undone=0.45, streak=6.0, shrink=0.01, surface=50.0)
        self.assertIsNone(_no_progress_reasons(evidence, config, 30))

    def test_an_empty_candidate_pool_is_blocked_not_exhausted(self) -> None:
        config, evidence = _evidence(undone=0.45, streak=6.0, shrink=0.01, feasible=0.0)
        self.assertIsNone(_no_progress_reasons(evidence, config, 30))


if __name__ == "__main__":
    unittest.main()
