"""M3-2.2 Test C2: the loop survives rejected decisions.

The live loop must degrade (request regeneration -> fallback policy) instead of
crashing when a policy emits a contract-invalid decision.
"""

from __future__ import annotations

import unittest

from agent_harness.decisions import DecisionValidator, make_decision
from agent_harness.executor import DecisionExecutor
from agent_harness.policies_v2 import MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.world.env_map import EnvironmentMapAdapter
from agent_harness.world.session import ScanSession
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.world_state import WorldModel, WorldModelConfig
from tests.test_m3_2_2_loop import FakeMotionBackend, StubViewpointManager, _WorldCase


class _RaisingPolicy:
    """Raises on every call (a live policy does this on contract/HTTP errors)."""

    name = "raising"

    def __init__(self, message: str = "a structural hypothesis must name a region") -> None:
        self.message = message
        self.calls = 0

    def decide(self, snapshot):
        self.calls += 1
        raise ValueError(self.message)


class _RejectingPolicy:
    """Returns a structurally invalid decision (unknown candidate) every time."""

    name = "rejecting"

    def decide(self, snapshot):
        return make_decision(
            decision_id="decision_bad",
            snapshot=snapshot,
            action={"kind": "select_view", "candidate_id": "does_not_exist"},
            reason="intentionally invalid",
            agent_name="rejecting",
        )


def _loop_with(
    case: _WorldCase, *, policy, fallback, max_steps: int = 2, backend=None, **cfg
):
    backend = FakeMotionBackend(simulator=case.sim) if backend is None else backend
    guard = StopGuard(StopGuardConfig())
    executor = DecisionExecutor(
        backend, decision_log_dir=case.root / "decisions", stop_guard=guard
    )
    session = ScanSession(case.root / "session", episode_id="ep_test", run_id="run_test")
    loop = AgentScanLoopV2(
        case.wrapped,
        policy=policy,
        viewpoint_manager=StubViewpointManager(),
        executor=executor,
        stop_guard=guard,
        world_model=lambda sim: WorldModel(
            episode_id="ep_test",
            run_id="run_test",
            belief=sim.harness.belief,
            env_adapter=EnvironmentMapAdapter(sim.target_env),
            chain=None,
            config=WorldModelConfig(max_regions=4, max_frontiers=4, max_patches=8),
        ),
        snapshot_builder=SnapshotBuilder(
            "ep_test",
            "run_test",
            max_patches=12,
            max_frontiers=8,
            max_candidates=8,
            max_history=4,
        ),
        session=session,
        fallback_policy=fallback,
        config=LoopConfigV2(max_steps=max_steps, **cfg),
        log=lambda *_: None,
    )
    return loop.run("integration")


class TestRejectedDecisionPath(_WorldCase):
    """A rejected decision must degrade safely, never crash the loop."""

    def test_invalid_primary_falls_back_to_valid_policy(self) -> None:
        result = _loop_with(self, policy=_RejectingPolicy(), fallback=MockVLMPolicy())
        self.assertGreaterEqual(len(result.steps), 1)

    def test_all_invalid_falls_back_to_local_nbv_and_ends_on_budget(self) -> None:
        # 2026-11-28: repeated validator rejections no longer end the episode.
        # After ``validator_fallback_after`` rejections the loop decides locally
        # from the calibrated pool, so the run is bounded by its step budget
        # instead of by a model contract failure.  Readable errors are still
        # reported.
        result = _loop_with(
            self, policy=_RejectingPolicy(), fallback=_RejectingPolicy(), max_steps=6
        )
        self.assertNotEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        self.assertTrue(
            any(bool(getattr(step, "fallback_used", False)) for step in result.steps),
            "the local-NBV fallback must be recorded on the step it decided",
        )
        text = " ".join(str(item) for item in result.termination.get("errors", ()))
        if text:
            self.assertIn("candidate", text)

    def test_fallback_can_be_disabled_for_reproducing_old_behaviour(self) -> None:
        # ``validator_fallback_after=0`` restores the pre-2026-11-28 contract so a
        # historical episode can still be replayed with its own termination path.
        result = _loop_with(
            self,
            policy=_RejectingPolicy(),
            fallback=_RejectingPolicy(),
            max_steps=6,
            validator_fallback_after=0,
        )
        self.assertEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertFalse(
            any(bool(getattr(step, "fallback_used", False)) for step in result.steps)
        )

    def test_raising_policy_is_recovered_by_the_local_fallback(self) -> None:
        # The failure that actually killed two live runs on 2026-11-28 was the
        # policy *raising* (contract violation, HTTP error), not the validator
        # rejecting a decision.  Both must be recoverable while a feasible pool
        # exists.
        policy = _RaisingPolicy()
        result = _loop_with(
            self, policy=policy, fallback=_RaisingPolicy(), max_steps=4
        )
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        recovered = [
            step for step in result.steps if bool(getattr(step, "fallback_used", False))
        ]
        self.assertTrue(recovered, "a raising policy must not end the episode")
        self.assertTrue(
            all(str(step.fallback_reason or "").startswith("policy_errors_") for step in recovered),
            [step.fallback_reason for step in recovered],
        )
        # The model is still asked (it is not permanently muted), so the run
        # keeps paying for calls it can also recover from.
        self.assertGreaterEqual(policy.calls, 1)


class TestFailedCandidateSuppression(_WorldCase):
    """A candidate that failed execution must not be retried indefinitely."""

    def test_failed_candidate_is_not_selected_again(self) -> None:
        # fail_after=0 -> every execute fails, so every executed candidate is
        # recorded in agent_history.failed_candidates and must be filtered.
        backend = FakeMotionBackend(simulator=self.sim, fail_after=0)
        result = _loop_with(
            self, policy=MockVLMPolicy(), fallback=MockVLMPolicy(), max_steps=6,
            backend=backend,
        )
        chosen = [str(step.candidate_id) for step in result.steps if step.candidate_id]
        self.assertGreaterEqual(len(chosen), 2, result.termination)
        self.assertEqual(len(chosen), len(set(chosen)), chosen)
        detail = " ".join(str(item) for item in result.termination.get("detail", ()) or ())
        self.assertTrue(detail or result.termination.get("code"))

    def test_validator_flags_known_failed_candidate(self) -> None:
        snapshot = {
            "metadata": {"snapshot_id": "snap_test", "map_version": 1, "evidence_version": 1},
            "candidate_views": {
                "candidate_list": [
                    {"candidate_id": "c1", "feasible": True, "target_patch_ids": ["p1"],
                     "motion_feasibility": {"feasible": True, "reason": "ok"}}
                ],
                "candidate_count": 1,
            },
            "agent_history": {"failed_candidates": [{"candidate_id": "c1", "reason": "x"}]},
            "reconstruction_evidence": {"evidence_index": {}},
            "task_state": {},
            "target_map": {"patches": [{"patch_id": "p1"}]},
        }
        decision = make_decision(
            decision_id="d1",
            snapshot=snapshot,
            action={"kind": "select_view", "candidate_id": "c1"},
            evidence_refs=(),
            reason="retry",
            agent_name="unit",
        )
        result = DecisionValidator(snapshot).validate(decision)
        self.assertFalse(result.ok)
        self.assertIn("candidate_known_failed", {issue.code for issue in result.issues})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
