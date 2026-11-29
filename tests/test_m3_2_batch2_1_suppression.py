"""Batch 2.1: opt-in suppression of candidates that already failed to execute.

Batch 2 re-selected the same highest-gain candidate after a motion failure until
the consecutive-failure guard ended the episode.  The ablation needs the loop to
try the next candidate instead, so ``LoopConfig.suppress_failed_candidates``
hides failed ids from subsequent rounds.  The switch defaults to off: Batch 2
behaviour stays byte-identical when it is disabled.
"""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.candidates import CandidatePool, GeneratedCandidate
from agent_harness.scan_loop import LoopConfig, suppress_failed


def _candidate(candidate_id: str, gain: float = 10.0) -> GeneratedCandidate:
    pose = tuple(tuple(float(v) for v in row) for row in np.eye(4))
    return GeneratedCandidate(
        candidate_id=candidate_id,
        source="reliability_review",
        target_patch_ids=("p_0_0_0",),
        target_frontier_ids=(),
        target_point_world=(0.0, 0.0, 0.2),
        camera_pose_world_optical=pose,
        base_pose_world=pose,
        predicted_surface_gain=int(gain),
        predicted_free_unknown_gain=0,
        predicted_total_gain=gain,
        feasible=True,
        feasibility_reason="ok",
        motion_cost=1.0,
        path_length_m=1.0,
        arm_cost_rad=0.1,
        clearance_m=0.3,
        standoff_m=0.55,
        quality_priority=1.0,
        metadata={"provenance": "evidence_geometry"},
    )


def _pool(*ids: str) -> CandidatePool:
    return CandidatePool(
        observation_id="obs_000001",
        map_version=1,
        patch_ids=("p_0_0_0",),
        frontier_ids=(),
        candidates=tuple(_candidate(name) for name in ids),
        diagnostics={"by_provenance": {"evidence_geometry": len(ids)}},
    )


class TestSuppressFailed(unittest.TestCase):
    def test_failed_candidate_is_hidden(self) -> None:
        pool = _pool("a", "b", "c")
        filtered = suppress_failed(pool, {"b"})
        self.assertEqual([c.candidate_id for c in filtered.candidates], ["a", "c"])
        self.assertEqual(filtered.diagnostics["suppressed_count"], 1)
        self.assertEqual(filtered.diagnostics["suppressed_candidates"], ["b"])

    def test_no_failures_returns_same_pool_object(self) -> None:
        pool = _pool("a", "b")
        self.assertIs(suppress_failed(pool, set()), pool)

    def test_unknown_failure_id_changes_nothing(self) -> None:
        pool = _pool("a", "b")
        self.assertIs(suppress_failed(pool, {"zzz"}), pool)

    def test_accumulated_suppressions_are_recorded(self) -> None:
        filtered = suppress_failed(_pool("a", "b", "c"), {"a"})
        filtered = suppress_failed(filtered, {"c"})
        self.assertEqual([c.candidate_id for c in filtered.candidates], ["b"])
        self.assertEqual(filtered.diagnostics["suppressed_candidates"], ["a", "c"])

    def test_switch_defaults_to_off(self) -> None:
        self.assertFalse(LoopConfig().suppress_failed_candidates)
        self.assertTrue(LoopConfig(suppress_failed_candidates=True).suppress_failed_candidates)


if __name__ == "__main__":
    unittest.main()
