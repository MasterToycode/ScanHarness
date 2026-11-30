"""The loop must consume every gate verdict that ends a run without completing.

Regression for the integration gap found on 2026-11-30: the gate learned
``STOP_NO_PROGRESS`` but the v2 enforce branch only matched ``STOP_SATURATED``,
so a verdict the gate could emit would never end a live episode.
"""

from __future__ import annotations

import unittest

from agent_harness.scan_loop_v2 import (
    _GATE_NO_PROGRESS_STATUS,
    _GATE_SATURATED_STATUS,
    _GATE_STOP_VERDICTS,
    _gate_saturation_termination,
)
from agent_harness.state import _TERMINATION_STATUS


class TestStopVerdictsAreWired(unittest.TestCase):
    def test_both_stop_verdicts_are_registered(self) -> None:
        self.assertEqual(_GATE_SATURATED_STATUS, "STOP_SATURATED")
        self.assertEqual(_GATE_NO_PROGRESS_STATUS, "STOP_NO_PROGRESS")
        self.assertEqual(
            set(_GATE_STOP_VERDICTS), {"STOP_SATURATED", "STOP_NO_PROGRESS"}
        )

    def test_saturated_termination_is_a_stop_not_a_completion(self) -> None:
        payload = _gate_saturation_termination(
            _GATE_SATURATED_STATUS, step=7, stop_report=None, snapshot=None, failures=0
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload["code"], "STOP_SATURATED")
        self.assertFalse(payload["completed"])
        self.assertIn("not a completion", payload["reason"])

    def test_no_progress_termination_is_a_stop_not_a_completion(self) -> None:
        payload = _gate_saturation_termination(
            _GATE_NO_PROGRESS_STATUS, step=9, stop_report=None, snapshot=None, failures=0
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        # The code must stay distinguishable: a report that lumps every stop into
        # one bucket cannot explain why an episode ended.
        self.assertEqual(payload["code"], "STOP_NO_PROGRESS")
        self.assertFalse(payload["completed"])
        self.assertIn("frontier stayed flat", payload["reason"])

    def test_complete_and_other_verdicts_do_not_terminate_here(self) -> None:
        for status in ("COMPLETE", "INCOMPLETE", "UNCERTAIN", "BLOCKED", "", None):
            with self.subTest(status=status):
                self.assertIsNone(
                    _gate_saturation_termination(
                        status, step=1, stop_report=None, snapshot=None, failures=0
                    )
                )

    def test_state_mapping_never_calls_a_stop_complete(self) -> None:
        for code in _GATE_STOP_VERDICTS:
            with self.subTest(code=code):
                mapped = _TERMINATION_STATUS.get(code)
                self.assertIsNotNone(mapped)
                self.assertNotEqual(str(mapped), "STOP_COMPLETE")


if __name__ == "__main__":
    unittest.main()
