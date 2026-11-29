"""M2-B4 termination and recovery accounting tests (no Isaac)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from m2b.platform.action import ActionType, ActionResult, RobotAction
from m2b.platform.policy import PolicyDecision
from m2b.platform.runner import run_scan_episode


class _StopPolicy:
    def reset(self, task=None):
        pass

    def act(self, observation):
        return PolicyDecision(
            RobotAction("stop", ActionType.STOP),
            reason="no feasible view",
            diagnostics={"stop_reason": "no_feasible_view"},
        )

    def update(self, result):
        pass


class _WaitPolicy:
    def reset(self, task=None):
        pass

    def act(self, observation):
        return PolicyDecision(RobotAction("wait", ActionType.CAPTURE_RGBD), reason="capture")

    def update(self, result):
        pass


class _FakeSim:
    def __init__(self):
        self.n = 0

    def reset(self, task):
        self.n = 0

    def observation(self):
        self.n += 1
        return SimpleNamespace(n=self.n)

    def execute(self, action):
        return ActionResult(action.action_id, "OK", observation_valid=True)

    def update(self, observation, result):
        pass

    def terminated(self):
        return False

    def evaluate(self):
        return {}


class TerminationAccountingTests(unittest.TestCase):
    def test_policy_stop_is_not_a_failure_and_is_classified(self):
        summary = run_scan_episode(
            simulator=_FakeSim(),
            policy=_StopPolicy(),
            task={},
            episode_id="stop",
            max_steps=10,
            max_consecutive_failures=2,
        )
        self.assertEqual(summary["terminated_reason"], "STOP_NO_FEASIBLE_VIEW")
        self.assertEqual(summary["termination"]["decision_steps"], 1)
        self.assertEqual(summary["termination"]["successful_actions"], 1)
        self.assertEqual(summary["termination"]["consecutive_failures"], 0)
        self.assertFalse(summary["termination"]["budget_exhausted"])

    def test_budget_exhaustion_is_distinct(self):
        summary = run_scan_episode(
            simulator=_FakeSim(),
            policy=_WaitPolicy(),
            task={},
            episode_id="budget",
            max_steps=3,
        )
        self.assertEqual(summary["terminated_reason"], "STOP_BUDGET")
        self.assertEqual(summary["termination"]["decision_steps"], 3)
        self.assertEqual(summary["termination"]["action_attempts"], 3)
        self.assertTrue(summary["termination"]["budget_exhausted"])

    def test_counters_are_consistent(self):
        summary = run_scan_episode(
            simulator=_FakeSim(),
            policy=_WaitPolicy(),
            task={},
            episode_id="counters",
            max_steps=2,
        )
        self.assertEqual(
            summary["termination"]["decision_steps"],
            summary["termination"]["action_attempts"],
        )
        self.assertEqual(summary["termination"]["valid_scan_captures"], 2)
        self.assertEqual(summary["termination"]["invalid_scan_captures"], 0)


if __name__ == "__main__":
    unittest.main()
