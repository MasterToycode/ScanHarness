"""M4-3.1 A-baseline: the legacy live policy must stay inside the shared contract.

These tests pin the three bugs found while running the A0 baseline on Isaac:

1. the legacy policy read ``candidate_views`` with ``getattr`` on a **dict** and saw
   zero candidates;
2. its fallback picked candidates the snapshot marked infeasible;
3. its STOP_BLOCKED decisions lacked the audit fields the validator requires.
"""

from __future__ import annotations

import unittest

import numpy as np

from scripts.run_m4_2_live_scan import _LegacyLivePolicy


def _matrix(x: float = 0.0) -> list[list[float]]:
    matrix = np.eye(4)
    matrix[0, 3] = x
    return matrix.tolist()


def _snapshot(candidates):
    return {
        "metadata": {
            "snapshot_id": "snap_test",
            "map_version": 1,
            "environment_version": 1,
            "state_version": 1,
            "evidence_version": 1,
            "decision_step": 0,
        },
        "task_state": {"remaining_budget": 4},
        "candidate_views": {"candidate_list": candidates},
        "reconstruction_evidence": {},
    }


def _candidate(candidate_id, *, x=0.0, feasible=True, gain=10.0, cost=1.0):
    return {
        "candidate_id": candidate_id,
        "camera_pose_world_optical": _matrix(x),
        "feasible": feasible,
        "predicted_total_gain": gain,
        "motion_cost": cost,
    }


class _Planner:
    def __init__(self, pose):
        self.pose = pose

    def __call__(self, observation):  # noqa: ARG002
        return self.pose, {}


class LegacyPolicyContractTests(unittest.TestCase):
    def _policy(self, pose):
        policy = _LegacyLivePolicy(_Planner(pose))
        policy.bind_live_context({"observation": object(), "pool": None})
        return policy

    def test_dict_snapshot_candidates_are_visible(self):
        snap = _snapshot([_candidate("c1", x=0.0, gain=20.0), _candidate("c2", x=0.5, gain=5.0)])
        policy = self._policy(np.eye(4))
        decision = policy.decide(snap)
        self.assertEqual(decision.action.kind.value, "SELECT_VIEW")
        self.assertEqual(decision.action.candidate_id, "c1")

    def test_infeasible_candidates_are_never_selected(self):
        snap = _snapshot([
            _candidate("bad", x=0.0, feasible=False, gain=999.0),
            _candidate("good", x=0.5, feasible=True, gain=1.0),
        ])
        policy = self._policy(np.eye(4))
        for _ in range(2):
            decision = policy.decide(snap)
            self.assertEqual(decision.action.candidate_id, "good",
                             "an infeasible candidate was selected")

    def test_blocked_decision_carries_auditable_recovery(self):
        snap = _snapshot([_candidate("only", x=0.5, feasible=False)])
        policy = self._policy(np.eye(4))
        decision = policy.decide(snap)
        self.assertEqual(decision.action.kind.value, "STOP_BLOCKED")
        self.assertTrue(decision.action.recovery_conditions)
        self.assertTrue(decision.action.blocked_reason)


if __name__ == "__main__":
    unittest.main()
