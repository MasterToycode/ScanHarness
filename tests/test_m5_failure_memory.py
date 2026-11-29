"""M5 failure memory: a candidate that just failed is not re-picked for N steps.

The chair re-test picked the same candidate three times, each execution failed,
and the episode died on its consecutive-failure budget.  Three pieces close that
loop and are covered here:

* the pool filter (``scan_loop_v2._apply_failed_candidate_cooldown``) that the
  loop applies once, before every consumer sees the pool;
* the validator rule (``candidate_known_failed``) that keeps reporting the
  cooldown even after the candidate left the snapshot's candidate list;
* the completion-gate ``STOP_SATURATED`` map, whose termination is a stop and
  never a completion.

No Isaac, no model API: everything is a pure function or a ``__new__`` loop.
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from agent_harness.candidates import CandidatePool
from agent_harness.decisions import (
    DecisionValidator,
    _FAILED_CANDIDATE_COOLDOWN_STEPS as VALIDATOR_COOLDOWN_STEPS,
    _decision_step,
    make_decision,
)
from agent_harness.scan_loop_v2 import (
    AgentScanLoopV2,
    LoopConfigV2,
    _FAILED_CANDIDATE_COOLDOWN_KEY,
    _FAILED_CANDIDATE_COOLDOWN_STEPS,
    _apply_failed_candidate_cooldown,
    _cooling_failed_candidates,
    _gate_saturation_termination,
    _termination_payload,
)


@dataclass(frozen=True)
class _Candidate:
    """The subset of ``GeneratedCandidate`` the cooldown and NBV read."""

    candidate_id: str
    feasible: bool | None = True
    predicted_surface_gain: int = 0
    predicted_total_gain: float = 0.0


def _pool(*candidates: _Candidate) -> CandidatePool:
    # Real CandidatePool (candidates.py) so the filter is tested against the
    # production dataclass rather than a look-alike.
    return CandidatePool(
        observation_id="obs_test",
        map_version=1,
        patch_ids=(),
        frontier_ids=(),
        candidates=tuple(candidates),
    )


def _failures(*entries: tuple[str, int | None]) -> list[dict[str, Any]]:
    return [
        {"candidate_id": candidate_id, "reason": "base_tilt_exceeded", "step": step}
        for candidate_id, step in entries
    ]


def _ids(pool: Any) -> list[str]:
    return [str(candidate.candidate_id) for candidate in pool.candidates]


def _snapshot(*, step: int | None, candidate_ids: tuple[str, ...]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "metadata": {"snapshot_id": "snap_test", "map_version": 1, "evidence_version": 1},
        "candidate_views": {
            "candidate_list": [
                {
                    "candidate_id": candidate_id,
                    "feasible": True,
                    "target_patch_ids": ["p1"],
                    "motion_feasibility": {"feasible": True, "reason": "ok"},
                }
                for candidate_id in candidate_ids
            ],
            "candidate_count": len(candidate_ids),
        },
        "agent_history": {"failed_candidates": _failures(("A", 5))},
        "reconstruction_evidence": {"evidence_index": {}},
        "task_state": {},
        "target_map": {"patches": [{"patch_id": "p1"}]},
    }
    if step is not None:
        snapshot["metadata"]["decision_step"] = step
    return snapshot


def _select(snapshot: dict[str, Any], candidate_id: str):
    return make_decision(
        decision_id="dec_test",
        snapshot=snapshot,
        action={"kind": "select_view", "candidate_id": candidate_id},
        evidence_refs=(),
        reason="retry the same view",
        agent_name="unit",
    )


class TestFailedCandidateCooldown(unittest.TestCase):
    """Window semantics of the pure pool filter."""

    def test_failed_candidate_is_dropped_for_three_steps_then_returns(self) -> None:
        pool = _pool(_Candidate("A", predicted_surface_gain=99), _Candidate("B"), _Candidate("C"))
        failed = _failures(("A", 5))
        for step in (6, 7, 8):
            filtered = _apply_failed_candidate_cooldown(pool, failed, step)
            self.assertEqual(_ids(filtered), ["B", "C"], step)
            self.assertNotIn("A", _ids(filtered), step)
        for step in (9, 12):
            restored = _apply_failed_candidate_cooldown(pool, failed, step)
            self.assertEqual(_ids(restored), ["A", "B", "C"], step)
        # The failure step itself is not blocked: the record only exists after
        # that step decided, so replaying step 5 must not hide A.
        self.assertEqual(_ids(_apply_failed_candidate_cooldown(pool, failed, 5)), ["A", "B", "C"])

    def test_survivors_keep_order_and_feasibility_flags(self) -> None:
        pool = _pool(
            _Candidate("A"),
            _Candidate("B", feasible=False),
            _Candidate("C", feasible=None),
            _Candidate("D", feasible=True),
        )
        filtered = _apply_failed_candidate_cooldown(pool, _failures(("A", 5)), 6)
        self.assertEqual(_ids(filtered), ["B", "C", "D"])
        self.assertEqual(
            [(c.candidate_id, c.feasible) for c in filtered.candidates],
            [("B", False), ("C", None), ("D", True)],
        )
        # Same candidate objects, same order: the filter evicts, it does not copy.
        self.assertIs(filtered.candidates[0], pool.candidates[1])
        self.assertIs(filtered.candidates[1], pool.candidates[2])

    def test_input_pool_is_not_mutated(self) -> None:
        pool = _pool(_Candidate("A"), _Candidate("B"))
        filtered = _apply_failed_candidate_cooldown(pool, _failures(("A", 5)), 6)
        self.assertEqual(_ids(pool), ["A", "B"])
        self.assertEqual(pool.diagnostics, {})
        self.assertIsNot(filtered, pool)

    def test_empty_pool_and_missing_failures_do_not_crash(self) -> None:
        empty = _pool()
        self.assertIs(_apply_failed_candidate_cooldown(empty, _failures(("A", 5)), 6), empty)
        self.assertIs(_apply_failed_candidate_cooldown(None, _failures(("A", 5)), 6), None)
        pool = _pool(_Candidate("A"), _Candidate("B"))
        self.assertIs(_apply_failed_candidate_cooldown(pool, [], 6), pool)
        # An unknown current step cannot be windowed; fall back to the legacy
        # "keep blocking" behaviour instead of silently making A retryable.
        no_step = _apply_failed_candidate_cooldown(pool, _failures(("A", 5)), None)
        self.assertEqual(_ids(no_step), ["B"])

    def test_repeated_failure_restarts_the_window(self) -> None:
        pool = _pool(_Candidate("A"), _Candidate("B"), _Candidate("C"))
        failed = _failures(("A", 5), ("A", 6))
        for step in (7, 8, 9):
            self.assertNotIn("A", _ids(_apply_failed_candidate_cooldown(pool, failed, step)), step)
        self.assertIn("A", _ids(_apply_failed_candidate_cooldown(pool, failed, 10)))
        # The later record wins, not the first one: had step 5 won, step 9 would
        # already be free.
        self.assertEqual(
            _cooling_failed_candidates(failed, 9)["A"]["step"],
            6,
        )

    def test_failure_without_step_stays_blocked(self) -> None:
        # Legacy snapshots carry no step; they must keep the old "never retry"
        # behaviour instead of silently becoming retryable.
        pool = _pool(_Candidate("A"), _Candidate("B"))
        legacy = [{"candidate_id": "A", "reason": "old record"}]
        self.assertNotIn("A", _ids(_apply_failed_candidate_cooldown(pool, legacy, 99)))
        self.assertNotIn("A", _ids(_apply_failed_candidate_cooldown(pool, ["A"], 99)))

    def test_diagnostics_record_the_eviction(self) -> None:
        pool = _pool(_Candidate("A"), _Candidate("B"))
        filtered = _apply_failed_candidate_cooldown(pool, _failures(("A", 5)), 6)
        record = filtered.diagnostics[_FAILED_CANDIDATE_COOLDOWN_KEY]
        self.assertEqual(record["current_step"], 6)
        self.assertEqual(record["cooldown_steps"], _FAILED_CANDIDATE_COOLDOWN_STEPS)
        self.assertEqual(record["dropped_count"], 1)
        self.assertEqual(
            record["dropped"][0]["candidate_id"],
            "A",
        )
        self.assertEqual(record["dropped"][0]["failed_step"], 5)
        self.assertEqual(record["dropped"][0]["reason"], "base_tilt_exceeded")

    def test_local_nbv_cannot_pick_a_cooled_candidate(self) -> None:
        # _local_nbv_decision is the consumer that used to pick straight out of
        # ``pool.feasible``; it must only ever see the filtered pool.
        loop = AgentScanLoopV2.__new__(AgentScanLoopV2)
        pool = _pool(
            _Candidate("A", predicted_surface_gain=99),
            _Candidate("B", predicted_surface_gain=10),
            _Candidate("C", predicted_surface_gain=5),
        )
        snapshot = _snapshot(step=6, candidate_ids=("A", "B", "C"))
        filtered = _apply_failed_candidate_cooldown(pool, _failures(("A", 5)), 6)
        decision = loop._local_nbv_decision(
            snapshot,
            filtered,
            decision_prefix="nbv_test",
            reason="local NBV",
            agent_name="local_nbv",
        )
        self.assertIsNotNone(decision)
        self.assertEqual(decision.action.candidate_id, "B")

    def test_commit_pool_filters_once_before_every_consumer(self) -> None:
        # _commit_pool is the single wiring point: whatever it returns is what
        # the snapshot builder, the policy, the executor and pool history see.
        loop = AgentScanLoopV2.__new__(AgentScanLoopV2)
        loop.config = LoopConfigV2()
        loop._candidate_zero_streak = {}
        loop._last_pool_for_history = None
        loop._log = lambda message: None
        pool = _pool(_Candidate("A", predicted_surface_gain=99), _Candidate("B"), _Candidate("C"))
        filtered = loop._commit_pool(
            SimpleNamespace(episode_id="ep_test"),
            pool,
            failed_candidates=_failures(("A", 5)),
            step=6,
        )
        self.assertEqual(_ids(filtered), ["B", "C"])
        self.assertEqual(_ids(loop._last_pool_for_history), ["B", "C"])
        self.assertIn(_FAILED_CANDIDATE_COOLDOWN_KEY, filtered.diagnostics)

    def test_cooldown_constants_agree_across_modules(self) -> None:
        # The loop owns the pool filter; the validator mirrors the window.  A
        # silent divergence would reject (or allow) picks the pool disagrees on.
        self.assertEqual(_FAILED_CANDIDATE_COOLDOWN_STEPS, VALIDATOR_COOLDOWN_STEPS)


class TestValidatorKnownFailed(unittest.TestCase):
    """``candidate_known_failed`` must follow the same window as the pool."""

    def _codes(self, snapshot: dict[str, Any], candidate_id: str) -> set[str]:
        result = DecisionValidator(snapshot).validate(_select(snapshot, candidate_id))
        return {issue.code for issue in result.issues}

    def test_cooled_candidate_is_rejected(self) -> None:
        snapshot = _snapshot(step=6, candidate_ids=("A", "B"))
        self.assertIn("candidate_known_failed", self._codes(snapshot, "A"))

    def test_expired_candidate_is_accepted(self) -> None:
        snapshot = _snapshot(step=9, candidate_ids=("A", "B"))
        self.assertNotIn("candidate_known_failed", self._codes(snapshot, "A"))

    def test_rejected_even_after_the_pool_already_dropped_it(self) -> None:
        # The loop filters A out of the pool, so the snapshot no longer lists it;
        # the failure cause must still win over "unknown_candidate".
        snapshot = _snapshot(step=6, candidate_ids=("B",))
        codes = self._codes(snapshot, "A")
        self.assertIn("candidate_known_failed", codes)
        self.assertNotIn("unknown_candidate", codes)

    def test_unknown_candidate_still_reported_when_never_failed(self) -> None:
        snapshot = _snapshot(step=6, candidate_ids=("B",))
        self.assertIn("unknown_candidate", self._codes(snapshot, "Z"))

    def test_legacy_snapshot_without_step_keeps_permanent_rejection(self) -> None:
        snapshot = {
            "metadata": {"snapshot_id": "snap_test", "map_version": 1, "evidence_version": 1},
            "candidate_views": {
                "candidate_list": [
                    {
                        "candidate_id": "c1",
                        "feasible": True,
                        "target_patch_ids": ["p1"],
                        "motion_feasibility": {"feasible": True, "reason": "ok"},
                    }
                ],
                "candidate_count": 1,
            },
            "agent_history": {"failed_candidates": [{"candidate_id": "c1", "reason": "x"}]},
            "reconstruction_evidence": {"evidence_index": {}},
            "task_state": {},
            "target_map": {"patches": [{"patch_id": "p1"}]},
        }
        self.assertIsNone(_decision_step(snapshot))
        self.assertIn("candidate_known_failed", self._codes(snapshot, "c1"))

    def test_decision_step_falls_back_to_task_state(self) -> None:
        step = _decision_step({"metadata": {}, "task_state": {"completed_steps": 7}})
        self.assertEqual(step, 7)


class TestStopSaturatedTermination(unittest.TestCase):
    """``STOP_SATURATED`` stops the episode and is never a completion."""

    def _report(self, status: str) -> SimpleNamespace:
        return SimpleNamespace(
            status=status,
            allowed=False,
            reasons=("gain flat for 4 steps",),
            blocking_conditions=("no_high_value_free_region",),
            metrics_used={"map_version": 3},
            unavailable_metrics=(),
        )

    def test_saturated_status_maps_to_its_own_non_complete_termination(self) -> None:
        payload = _gate_saturation_termination(
            "STOP_SATURATED",
            step=7,
            stop_report=self._report("STOP_SATURATED"),
            snapshot=None,
            failures=0,
        )
        self.assertIsNotNone(payload)
        self.assertEqual(payload["code"], "STOP_SATURATED")
        self.assertIs(payload["completed"], False)
        self.assertEqual(payload["decision_steps"], 7)
        self.assertEqual(payload["stop_status"], "STOP_SATURATED")
        self.assertEqual(payload["stop_report"]["blocking_conditions"], ["no_high_value_free_region"])

    def test_other_gate_statuses_are_left_to_the_existing_branches(self) -> None:
        for status in ("OPERATIONALLY_COMPLETE", "STOP_BLOCKED", "", None, "COMPLETE"):
            self.assertIsNone(
                _gate_saturation_termination(
                    status,
                    step=7,
                    stop_report=self._report(str(status)),
                    snapshot=None,
                    failures=0,
                ),
                status,
            )

    def test_complete_termination_payload_is_not_labelled_not_complete(self) -> None:
        # ``completed`` is reserved for the saturated stop; the OK path must not
        # silently gain ``completed: False``.
        payload = _termination_payload(
            "STOP_COMPLETE", "done", step=3, stop_report=None, snapshot=None, failures=0
        )
        self.assertNotIn("completed", payload)

    def test_snapshot_aggregates_survive_the_shared_payload(self) -> None:
        snapshot = {
            "metadata": {"map_version": 4, "snapshot_id": "snap_x"},
            "reconstruction_evidence": {
                "completeness": {"completeness_score": {"value": 0.62, "available": True}}
            },
        }
        payload = _gate_saturation_termination(
            "STOP_SATURATED",
            step=2,
            stop_report=None,
            snapshot=snapshot,
            failures=1,
        )
        self.assertEqual(payload["map_version"], 4)
        self.assertEqual(payload["snapshot_id"], "snap_x")
        self.assertEqual(payload["aggregates"]["completeness"]["completeness_score"], 0.62)
        self.assertEqual(payload["consecutive_failures"], 1)


if __name__ == "__main__":
    unittest.main()
