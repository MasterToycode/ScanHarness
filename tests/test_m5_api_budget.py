"""Model-call budget: ``STOP_API_BUDGET`` distinguishes "out of calls" from
"scan finished".  Measured 2026-11-29: after saturation the loop spent a third of
the 5-hour window for 0.03 coverage, and the run could only be stopped by hand.
"""

from __future__ import annotations

import unittest

class ApiBudgetTests(unittest.TestCase):
    """A model-call budget is a budget stop, never a completion claim."""

    def test_stop_api_budget_code_is_distinct(self) -> None:
        from agent_harness.scan_loop_v2 import (
            _TERMINAL_API_BUDGET,
            _TERMINAL_BUDGET,
            _TERMINAL_QUOTA,
        )

        self.assertEqual(_TERMINAL_API_BUDGET, "STOP_API_BUDGET")
        self.assertNotEqual(_TERMINAL_API_BUDGET, _TERMINAL_BUDGET)
        self.assertNotEqual(_TERMINAL_API_BUDGET, _TERMINAL_QUOTA)

    def test_loop_config_exposes_the_limit(self) -> None:
        from agent_harness.scan_loop_v2 import LoopConfigV2

        self.assertEqual(int(LoopConfigV2().max_api_calls), 0)
        self.assertEqual(int(LoopConfigV2(max_api_calls=7).max_api_calls), 7)

