"""The scan-context bridge must mirror the validator's failed-candidate window.

``DecisionValidator`` rejects ``SELECT_VIEW`` of a candidate that failed within
the last ``_FAILED_CANDIDATE_COOLDOWN_STEPS`` decisions and accepts the same id
again afterwards.  The bridge that builds ``ScanContext`` is what the VLM and
the legacy policies read, so it has to drop exactly the same ids: hiding a
failed candidate forever (the pre-fix behaviour) made the pool's retry after the
cooldown unreachable — the candidate was offered by the pool, missing from the
context, and then rejected by the validator.
"""

from __future__ import annotations

import unittest

from agent_harness.contracts import EpisodeStatus
from agent_harness.decisions import _FAILED_CANDIDATE_COOLDOWN_STEPS
from agent_harness.scan_context_bridge import snapshot_to_scan_context
from agent_harness.state import _TERMINATION_STATUS

_IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def _candidate(candidate_id: str) -> dict:
    return {
        "candidate_id": candidate_id,
        "camera_pose_world_optical": [list(row) for row in _IDENTITY],
        "expected_information_gain": {"surface_voxels": 10, "free_unknown_voxels": 2, "total": 12},
        "motion_feasibility": {"feasible": True, "reason": "ok"},
        "target_patch_ids": ["p1"],
    }


def _snapshot(step: int | None, failures: list[dict]) -> dict:
    metadata: dict = {"snapshot_id": "snap_t", "map_version": 3, "evidence_version": 3}
    if step is not None:
        metadata["decision_step"] = step
    return {
        "metadata": metadata,
        "candidate_views": {"candidate_list": [_candidate("A"), _candidate("B")]},
        "agent_history": {"failed_candidates": failures},
        "reconstruction_evidence": {},
        "target_map": {},
        "task_state": {},
    }


def _offered(snapshot: dict) -> set[str]:
    context = snapshot_to_scan_context(snapshot)
    return {proposal.candidate_id for proposal in context.candidate_proposals}


class TestFailedCandidateWindowInContext(unittest.TestCase):
    def test_cooling_candidate_is_hidden(self) -> None:
        self.assertEqual(
            _offered(_snapshot(7, [{"candidate_id": "A", "reason": "pose_error", "step": 5}])),
            {"B"},
        )

    def test_last_step_of_the_window_is_still_hidden(self) -> None:
        last = 5 + _FAILED_CANDIDATE_COOLDOWN_STEPS
        self.assertEqual(
            _offered(_snapshot(last, [{"candidate_id": "A", "reason": "x", "step": 5}])),
            {"B"},
        )

    def test_candidate_returns_after_the_window(self) -> None:
        after = 5 + _FAILED_CANDIDATE_COOLDOWN_STEPS + 1
        self.assertEqual(
            _offered(_snapshot(after, [{"candidate_id": "A", "reason": "x", "step": 5}])),
            {"A", "B"},
        )

    def test_failure_without_a_step_stays_hidden(self) -> None:
        # Legacy snapshots carry no step; their failures cannot be windowed and
        # must keep the old permanent behaviour.
        self.assertEqual(
            _offered(_snapshot(20, [{"candidate_id": "A", "reason": "x"}])),
            {"B"},
        )

    def test_snapshot_without_a_step_hides_any_failed_candidate(self) -> None:
        self.assertEqual(
            _offered(_snapshot(None, [{"candidate_id": "A", "reason": "x", "step": 5}])),
            {"B"},
        )

    def test_repeated_failure_moves_the_window(self) -> None:
        failures = [
            {"candidate_id": "A", "reason": "x", "step": 5},
            {"candidate_id": "A", "reason": "x", "step": 6},
        ]
        self.assertEqual(_offered(_snapshot(9, failures)), {"B"})
        self.assertEqual(_offered(_snapshot(10, failures)), {"A", "B"})


class TestSaturatedTerminationMapping(unittest.TestCase):
    def test_saturated_is_a_stop_not_a_completion(self) -> None:
        status = _TERMINATION_STATUS["STOP_SATURATED"]
        self.assertIs(status, EpisodeStatus.STOP_NO_PROGRESS)
        self.assertIsNot(status, EpisodeStatus.STOP_COMPLETE)


if __name__ == "__main__":
    unittest.main()
