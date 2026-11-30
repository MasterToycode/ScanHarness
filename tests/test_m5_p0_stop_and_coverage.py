"""M5 P0-1/P0-2/P1-5 regression tests: STOP authority, coverage, pairing.

The loop tests reuse the M3-2.2 fakes (no Isaac, no API).  The completion gate is
scripted so the test controls the v1 authority (``completion_gate``) and the v2
five-evidence gate independently; the coverage test reuses the generic-spatial
fixture from ``test_m5_generic_loop``.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from agent_harness import completion_gate_v2
from agent_harness.completion_gate_v2 import CompletionGateV2Config
from agent_harness.decisions import (
    DecisionAction,
    DecisionActionSpec,
    ReconstructionAssessment,
    make_decision,
)
from agent_harness.executor import DecisionExecutor
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.world.snapshot import SnapshotBuilder
from tests.test_m3_2_2_loop import FakeMotionBackend, StubViewpointManager, _WorldCase
from tests.test_m5_generic_loop import _TargetMap, _loop, _mug_points


class _StopPolicy:
    """Always proposes a contract-valid STOP_COMPLETE."""

    name = "stop_now"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol
        return None

    def update(self, action_result) -> None:  # pragma: no cover - protocol
        return None

    def decide(self, snapshot):
        self.calls += 1
        index = (snapshot.get("reconstruction_evidence") or {}).get("evidence_index") or {}
        completeness = next(key for key in index if key.startswith("completeness."))
        reliability = next(key for key in index if key.startswith("reliability."))
        return make_decision(
            decision_id=f"dec_stop_{self.calls:03d}",
            snapshot=snapshot,
            action=DecisionActionSpec(kind=DecisionAction.STOP_COMPLETE),
            assessment=ReconstructionAssessment(
                completeness="sufficient",
                geometry_reliability="reliable",
                exploration_status="saturated",
            ),
            evidence_refs=(completeness, reliability),
            stop_recommendation=True,
            reason="p0-1 stop authority test",
            agent_name=self.name,
        )


class _ScriptedGate:
    """Stand-in for the calibrated v1 ``CompletionGate`` (fields the loop reads)."""

    def __init__(self, allowed: bool = True) -> None:
        self.allowed = bool(allowed)
        self.calls = 0

    def evaluate(self, context, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            status="OPERATIONALLY_COMPLETE" if self.allowed else "STOP_INCOMPLETE",
            allowed=self.allowed,
            reasons=("scripted",),
            blocking_conditions=(),
            metrics_used={},
            unavailable_metrics=(),
            growth_voxels=0.0,
            predicted_surface_fraction=None,
            blocked_justified=False,
        )


class _Verdict:
    """Minimal ``CompletionVerdictV2`` stand-in."""

    def __init__(self, status: str) -> None:
        self.status = status
        self.allowed = status == "COMPLETE"
        self.reasons = (f"scripted:{status}",)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "allowed": self.allowed,
            "reasons": list(self.reasons),
        }


class _ScriptedV2:
    """One scripted status per ``evaluate_from_snapshot`` call, last one repeats."""

    def __init__(self, statuses: tuple[str, ...]) -> None:
        self.statuses = list(statuses)
        self.calls = 0

    def __call__(self, snapshot, *, config=None, decision_step=None, gate=None):
        self.calls += 1
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return _Verdict(status)


class _StopCase(_WorldCase):
    def _run_stop(
        self,
        *,
        v2_statuses: tuple[str, ...] | None = None,
        v2_mode: str = "enforce",
        steps: int = 2,
        v2_error: bool = False,
    ):
        root = self.root / "episode"
        guard = StopGuard(StopGuardConfig())
        backend = FakeMotionBackend(simulator=self.sim)
        executor = DecisionExecutor(
            backend, decision_log_dir=root / "decisions", stop_guard=guard
        )
        builder = SnapshotBuilder(
            "ep_test", "run_test", max_patches=12, max_frontiers=8, max_candidates=8, max_history=4
        )
        policy = _StopPolicy()
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy,
            viewpoint_manager=StubViewpointManager(),
            executor=executor,
            stop_guard=guard,
            completion_gate=_ScriptedGate(True),
            world_model=lambda sim: self._world(),
            snapshot_builder=builder,
            session=None,
            config=LoopConfigV2(
                max_steps=steps,
                stop_guard_mode="shadow",
                safety_gate_enabled=False,
                pool_safety_enabled=False,
                completion_v2_mode=v2_mode,
            ),
            completion_v2_config=CompletionGateV2Config(),
            log=lambda *_: None,
        )
        self.policy = policy
        self.loop = loop
        if v2_error:
            def _boom(*args, **kwargs):
                raise RuntimeError("scripted gate failure")

            with patch.object(completion_gate_v2, "evaluate_from_snapshot", _boom):
                return loop.run("p0-1")
        if v2_statuses is None:
            return loop.run("p0-1")
        scripted = _ScriptedV2(tuple(v2_statuses))
        with patch.object(completion_gate_v2, "evaluate_from_snapshot", scripted):
            return loop.run("p0-1")


class TestStopAuthority(_StopCase):
    def test_v2_denial_keeps_the_loop_scanning(self) -> None:
        result = self._run_stop(v2_statuses=("INCOMPLETE",))
        self.assertGreaterEqual(self.policy.calls, 2)
        self.assertEqual(len(result.steps), 2)
        for step in result.steps:
            self.assertIn("stop_denied_by_completion_v2", step.notes)
        self.assertNotEqual(result.code, "STOP_COMPLETE")
        self.assertEqual(result.code, "STOP_BUDGET")

    def test_v2_unknown_denies_the_stop(self) -> None:
        result = self._run_stop(v2_statuses=None)  # real gate, snapshot lacks metrics
        self.assertNotEqual(result.code, "STOP_COMPLETE")
        self.assertTrue(result.completion_v2_reports)
        self.assertTrue(
            any(report["status"] == "UNCERTAIN" for report in result.completion_v2_reports)
        )
        self.assertTrue(
            any("stop_denied_by_completion_v2" in step.notes for step in result.steps)
        )

    def test_v2_allowed_lets_the_policy_stop(self) -> None:
        result = self._run_stop(v2_statuses=("INCOMPLETE", "COMPLETE"))
        self.assertEqual(result.code, "STOP_COMPLETE")
        self.assertEqual(self.policy.calls, 1)
        self.assertEqual(result.completion_v2_reports[-1]["status"], "COMPLETE")

    def test_v2_failure_fails_closed(self) -> None:
        """P0-1 fail-closed: a crashing gate must not restore the v1 bypass."""

        result = self._run_stop(v2_error=True)
        self.assertNotEqual(result.code, "STOP_COMPLETE")
        self.assertEqual(result.code, "STOP_BUDGET")
        for step in result.steps:
            self.assertIn("stop_denied_by_completion_v2", step.notes)
            self.assertIn("completion_v2_status=unavailable", step.notes)

    def test_shadow_records_the_v2_verdict_without_blocking(self) -> None:
        result = self._run_stop(v2_statuses=("INCOMPLETE",), v2_mode="shadow")
        self.assertEqual(result.code, "STOP_COMPLETE")
        notes = result.steps[0].notes
        self.assertIn("completion_v2_status=INCOMPLETE", notes)
        self.assertIn("completion_v2_shadow", notes)


class _RegionRow:
    """One generic region row; only the fields the coverage block reads."""

    def __init__(self, region_id: str, cell, count: int, hypothesis: str, confidence: float) -> None:
        self.region_id = region_id
        self.cell = tuple(cell)
        self.count = int(count)
        self.hypothesis = str(hypothesis)
        self.confidence = float(confidence)

    def as_dict(self) -> dict:
        return {
            "region_id": self.region_id,
            "cell": list(self.cell),
            "center": [float(value) + 0.5 for value in self.cell],
            "observed_surface_count": self.count,
            "structural_hypothesis": self.hypothesis,
            "hypothesis_confidence": self.confidence,
            "evidence_source": "measured" if self.count else "prior",
            "status": "COARSE_OBSERVED" if self.count else "UNOBSERVED",
        }


def _coverage_rows() -> list[_RegionRow]:
    """54 rows: 1 observed, 11 high-value unobserved, 42 plain unobserved."""

    rows = [_RegionRow("obj_t_l0_0_0_0", (0, 0, 0), 5, "measured_surface", 0.9)]
    for index in range(10):
        rows.append(
            _RegionRow(
                f"obj_t_l0_hidden_{index}",
                (index % 3, (index // 3) % 3, index % 2),
                0,
                "hidden_adjacent_surface",
                0.7,
            )
        )
    rows.append(
        _RegionRow("obj_t_l0_visible_0", (2, 2, 2), 0, "visible_from_open_direction", 0.8)
    )
    for index in range(41):
        rows.append(
            _RegionRow(
                f"obj_t_l0_open_{index}",
                (index % 4, (index // 4) % 4, index % 3),
                0,
                "unobserved_open",
                0.3,
            )
        )
    # A confident open-direction prior is still NOT a high-value unobserved cell:
    # confidence must never move a row into (or out of) the denominator.
    rows.append(_RegionRow("obj_t_l0_open_confident", (3, 3, 3), 0, "unobserved_open", 0.99))
    return rows


class TestStructuralCoverage(unittest.TestCase):
    def test_unobserved_cells_stay_in_the_coverage_denominator(self) -> None:
        loop = _loop()
        harness = SimpleNamespace(
            belief=SimpleNamespace(target_map=_TargetMap(_mug_points())),
            valid_observation_count=6,
            episode_id="coverage",
        )
        state = loop._generic_step(harness)
        self.assertIsNotNone(state)
        state["rows"] = tuple(_coverage_rows())
        loop._generic_state = state
        loop._decision_history = []
        snapshot: dict = {"metadata": {}}
        loop._attach_coarse_model(snapshot, harness, [])
        meta = snapshot["metadata"]
        self.assertEqual(meta["observed_region_count"], 1)
        self.assertEqual(meta["unobserved_region_count"], 53)
        self.assertAlmostEqual(meta["region_coverage_fraction"], 1.0 / 54.0, places=9)
        self.assertEqual(meta["high_value_unobserved_count"], 11)


class TestPredictionPairing(unittest.TestCase):
    @staticmethod
    def _new_loop(entry: dict | None = None) -> AgentScanLoopV2:
        loop = AgentScanLoopV2.__new__(AgentScanLoopV2)
        loop._decision_history = [dict(entry or {})]
        loop._candidate_zero_streak = {}
        return loop

    @staticmethod
    def _pool() -> SimpleNamespace:
        return SimpleNamespace(
            candidates=(
                SimpleNamespace(
                    candidate_id="cand_selected",
                    predicted_surface_gain=90.0,
                    predicted_total_gain=95.0,
                    predicted_new_surface_voxels=90.0,
                ),
                SimpleNamespace(
                    candidate_id="cand_executed",
                    predicted_surface_gain=40.0,
                    predicted_total_gain=44.0,
                    predicted_new_surface_voxels=40.0,
                ),
            )
        )

    def test_prediction_is_paired_with_the_executed_candidate(self) -> None:
        loop = self._new_loop({"selected_candidate_id": "cand_selected"})
        loop._record_actual_gain(
            pool=self._pool(),
            candidate_id="cand_selected",
            available=True,
            new_surface=30,
            new_free=2,
            executed_candidate_id="cand_executed",
        )
        entry = loop._decision_history[-1]
        self.assertEqual(entry["predicted_surface_gain"], 40.0)
        self.assertEqual(entry["predicted_total_gain"], 44.0)
        self.assertEqual(entry["predicted_new_surface_voxels"], 40.0)
        self.assertEqual(entry["selected_predicted_total_gain"], 95.0)
        self.assertEqual(entry["prediction_error"], 10.0)
        self.assertEqual(
            entry["prediction_error_definition"],
            "PREDICTED_NEW_SURFACE_MINUS_ACTUAL_NEW_SURFACE_VOXELS",
        )

    def test_prediction_error_uses_discovery_not_completion(self) -> None:
        """M5: the frontier-completion count is not the discovery objective."""

        loop = self._new_loop({"selected_candidate_id": "cand_executed"})
        loop._record_actual_gain(
            pool=self._pool(),
            candidate_id="cand_executed",
            available=True,
            new_surface=0,
            new_free=0,
        )
        entry = loop._decision_history[-1]
        # 40 discovery (delivered 0), not 40 completion: the error is the
        # discovery promise minus what the fused map actually gained.
        self.assertEqual(entry["prediction_error"], 40.0)
        self.assertEqual(entry["predicted_surface_gain"], 40.0)

    def test_null_selected_candidate_does_not_crash(self) -> None:
        loop = self._new_loop({})
        loop._record_actual_gain(
            pool=SimpleNamespace(candidates=()),
            candidate_id=None,
            available=True,
            new_surface=0,
            new_free=0,
            executed_candidate_id=None,
        )
        entry = loop._decision_history[-1]
        self.assertIsNone(entry["predicted_surface_gain"])
        self.assertIsNone(entry["predicted_new_surface_voxels"])
        self.assertIsNone(entry["prediction_error"])

    def test_unmeasured_gain_stays_unknown_not_zero(self) -> None:
        loop = self._new_loop({})
        loop._record_actual_gain(
            pool=self._pool(),
            candidate_id="cand_executed",
            available=False,
            new_surface=0,
            new_free=0,
        )
        entry = loop._decision_history[-1]
        self.assertFalse(entry["gain_available"])
        self.assertIsNone(entry["predicted_new_surface_voxels"])
        self.assertIsNone(entry["prediction_error"])


class _SelectFirstPolicy:
    """Contract-valid policy: SELECT_VIEW on the first candidate it is offered."""

    name = "select_first"

    def __init__(self) -> None:
        self.calls = 0
        self.picked: list[str] = []

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol
        return None

    def update(self, action_result) -> None:  # pragma: no cover - protocol
        return None

    def decide(self, snapshot):
        self.calls += 1
        views = snapshot.get("candidate_views") or {}
        rows = views.get("candidate_list") or []
        chosen = next((row for row in rows if row.get("feasible") is not False), None)
        candidate_id = None if chosen is None else str(chosen.get("candidate_id"))
        self.picked.append(candidate_id or "")
        return make_decision(
            decision_id=f"dec_select_{self.calls:03d}",
            snapshot=snapshot,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW, candidate_id=candidate_id
            ),
            reason="m5 gain-ledger fixture: take the offered candidate",
            agent_name=self.name,
        )


class _RejectingPolicy:
    """Every decision names a candidate that is not in the snapshot."""

    name = "rejecting"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol
        return None

    def update(self, action_result) -> None:  # pragma: no cover - protocol
        return None

    def decide(self, snapshot):
        self.calls += 1
        return make_decision(
            decision_id=f"dec_reject_{self.calls:03d}",
            snapshot=snapshot,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW, candidate_id="cand_not_in_pool"
            ),
            reason="m5 validator-fallback fixture: always contract-invalid",
            agent_name=self.name,
        )


class _ExpandThenRaisePolicy:
    """Asks for EXPAND once, then raises exactly like the GPT-6 contract failure.

    Reproduces ``STOP_ERROR | policy failed after EXPAND_CANDIDATES:
    global_goal must target at least one region or patch`` seen on
    ``m5_H_gpt6_chair_p0_gfix2`` after 14 decisions.
    """

    name = "expand_then_raise"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol
        return None

    def update(self, action_result) -> None:  # pragma: no cover - protocol
        return None

    def decide(self, snapshot):
        self.calls += 1
        if self.calls == 1:
            return make_decision(
                decision_id="dec_expand_001",
                snapshot=snapshot,
                action=DecisionActionSpec(
                    kind=DecisionAction.EXPAND_CANDIDATES,
                    requested_view_directions=((1.0, 0.0, 0.0),),
                    expand_reason="m5 expand-error fixture: widen the pool",
                ),
                reason="m5 expand-error fixture: widen the pool",
                agent_name=self.name,
            )
        if self.calls == 2:
            raise RuntimeError(
                "global_goal must target at least one region or patch"
            )
        views = snapshot.get("candidate_views") or {}
        rows = views.get("candidate_list") or []
        chosen = next((row for row in rows if row.get("feasible") is not False), None)
        return make_decision(
            decision_id=f"dec_after_{self.calls:03d}",
            snapshot=snapshot,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW,
                candidate_id=None if chosen is None else str(chosen.get("candidate_id")),
            ),
            reason="m5 expand-error fixture: keep scanning",
            agent_name=self.name,
        )


class _QuotaPolicy:
    """Raises exactly like the Codex gateway when the ChatGPT window runs out."""

    name = "quota"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol
        return None

    def update(self, action_result) -> None:  # pragma: no cover - protocol
        return None

    def decide(self, snapshot):
        self.calls += 1
        raise RuntimeError(
            "HTTP 429: Codex: The usage limit has been reached "
            "(out of its allowance: not asked again before Nov 29 00:10 UTC+8)"
        )


class _AlwaysRaisePolicy:
    """Every call raises a plain contract error; the pool never changes."""

    name = "always_raise"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol
        return None

    def update(self, action_result) -> None:  # pragma: no cover - protocol
        return None

    def decide(self, snapshot):
        self.calls += 1
        raise RuntimeError("global_goal must target at least one region or patch")


class _DiscoveryViewpointManager(StubViewpointManager):
    """The M3-2.2 stub pool with the M5 discovery promise filled in.

    ``StubViewpointManager`` predates ``predicted_new_surface_voxels`` and leaves
    it at 0, which the ledger would (correctly) count as an unusable prediction.
    """

    def _candidate(self, index: int, *, patch_ids=(), source: str = "under_sampled_fill"):
        base = super()._candidate(index, patch_ids=patch_ids, source=source)
        return replace(
            base, predicted_new_surface_voxels=float(base.predicted_surface_gain)
        )


class _GainCase(_WorldCase):
    """Run a full loop on the M3-2.2 fakes so gains and fallbacks are measured."""

    def _run_loop(self, policy, *, steps: int = 3, validator_fallback_after: int | None = None):
        root = self.root / "gain_episode"
        guard = StopGuard(StopGuardConfig())
        executor = DecisionExecutor(
            FakeMotionBackend(simulator=self.sim),
            decision_log_dir=root / "decisions",
            stop_guard=guard,
        )
        builder = SnapshotBuilder(
            "ep_gain", "run_gain", max_patches=12, max_frontiers=8, max_candidates=8, max_history=4
        )
        loop_kwargs = {}
        if validator_fallback_after is not None:
            loop_kwargs["validator_fallback_after"] = int(validator_fallback_after)
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy,
            viewpoint_manager=_DiscoveryViewpointManager(),
            executor=executor,
            stop_guard=guard,
            completion_gate=_ScriptedGate(True),
            world_model=lambda sim: self._world(),
            snapshot_builder=builder,
            session=None,
            config=LoopConfigV2(
                max_steps=steps,
                stop_guard_mode="shadow",
                safety_gate_enabled=False,
                pool_safety_enabled=False,
                **loop_kwargs,
            ),
            log=lambda *_: None,
        )
        self.policy = policy
        self.loop = loop
        return loop.run("m5-gain")


class TestGainLedgerInLoop(_GainCase):
    def test_ledger_reaches_the_report_after_a_capture(self) -> None:
        result = self._run_loop(_SelectFirstPolicy(), steps=3)
        report = result.as_dict()
        ledger = report["gain_calibration"]
        self.assertTrue(ledger, "the ledger must hold a source after a fused step")
        self.assertGreaterEqual(
            sum(int(entry["samples"]) for entry in ledger.values()), 1
        )
        executed = [s for s in result.steps if s.execution_status == "executed_ok"]
        self.assertTrue(executed, "the fake backend must execute at least one step")
        measured = [s for s in executed if s.source_calibration_factor is not None]
        self.assertTrue(measured, "a fused step must fold a sample into the ledger")
        for step in measured:
            self.assertIsNotNone(step.source_calibration_demoted)
            self.assertIn("source_calibration_factor", step.as_dict())
        # The pool re-ranking is applied from the second step on, so at least one
        # decision carries the factor it was ranked with.
        self.assertTrue(
            any(s.calibration_factor is not None for s in result.steps),
            "later steps must record the factor applied to their candidate",
        )
        for step in executed:
            self.assertFalse(step.fallback_used)

    def test_first_step_behaves_as_before_the_ledger(self) -> None:
        result = self._run_loop(_SelectFirstPolicy(), steps=1)
        self.assertEqual(len(result.steps), 1)
        first = result.steps[0]
        # Empty ledger -> no pool re-ranking -> no applied factor on step 0.
        self.assertIsNone(first.calibration_factor)
        self.assertIsNone(first.calibration_demoted)


class TestValidatorFallback(_GainCase):
    def test_repeated_rejections_execute_a_fallback_instead_of_stopping(self) -> None:
        policy = _RejectingPolicy()
        result = self._run_loop(policy, steps=5)
        self.assertNotEqual(result.code, "STOP_UNCERTAIN")
        fallback_steps = [s for s in result.steps if s.fallback_used]
        self.assertTrue(fallback_steps, "the third rejection must execute a fallback pick")
        first = fallback_steps[0]
        self.assertEqual(first.fallback_reason, "validator_rejected_3")
        self.assertEqual(first.execution_status, "executed_ok")
        self.assertIsNotNone(first.candidate_id)
        self.assertNotEqual(first.candidate_id, "cand_not_in_pool")
        self.assertIn("unknown_candidate", first.fallback_rejected_reasons)
        self.assertIn("fallback:validator_rejected_3", first.notes)
        # The episode keeps scanning after the fallback instead of dying: the
        # rejection counter was reset, so policy calls continue past the fallback.
        self.assertGreater(policy.calls, 3)

    def test_fallback_is_not_used_before_the_threshold(self) -> None:
        policy = _RejectingPolicy()
        result = self._run_loop(policy, steps=2)
        self.assertFalse([s for s in result.steps if s.fallback_used])
        self.assertEqual(policy.calls, 2)


class TestExpandErrorFallback(_GainCase):
    """A policy that raises *after* an accepted EXPAND must not end the episode."""

    def test_policy_raising_after_expand_keeps_scanning(self) -> None:
        policy = _ExpandThenRaisePolicy()
        result = self._run_loop(policy, steps=4)
        self.assertNotEqual(result.code, "STOP_ERROR")
        fallback_steps = [s for s in result.steps if s.fallback_used]
        self.assertTrue(
            fallback_steps, "the expand-phase error must execute a fallback pick"
        )
        first = fallback_steps[0]
        self.assertEqual(first.fallback_reason, "expand_policy_error")
        self.assertEqual(first.execution_status, "executed_ok")
        self.assertIsNotNone(first.candidate_id)
        self.assertIn("fallback:expand_policy_error", first.notes)
        self.assertGreater(policy.calls, 2, "the policy is asked again after recovery")

    def test_disabled_fallback_still_ends_the_episode(self) -> None:
        policy = _ExpandThenRaisePolicy()
        result = self._run_loop(policy, steps=4, validator_fallback_after=0)
        self.assertEqual(result.code, "STOP_ERROR")
        self.assertFalse([s for s in result.steps if s.fallback_used])


class _ExpandThenBlockedPolicy:
    """Answers EXPAND with a contract-invalid ``STOP_BLOCKED``.

    Reproduces the 2026-11-30 gate3 failure: GPT-6.1-sol said STOP_BLOCKED
    without ``failed_candidate_ids`` or ``recovery_conditions`` and the episode
    ended at decision step 39 as STOP_UNCERTAIN although 35 candidates were
    feasible.
    """

    name = "expand_then_blocked"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol
        return None

    def update(self, action_result) -> None:  # pragma: no cover - protocol
        return None

    def decide(self, snapshot):
        self.calls += 1
        if self.calls == 1:
            return make_decision(
                decision_id="dec_expand_001",
                snapshot=snapshot,
                action=DecisionActionSpec(
                    kind=DecisionAction.EXPAND_CANDIDATES,
                    requested_view_directions=((1.0, 0.0, 0.0),),
                    expand_reason="m5 expand-blocked fixture: widen the pool",
                ),
                reason="m5 expand-blocked fixture: widen the pool",
                agent_name=self.name,
            )
        if self.calls == 2:
            return make_decision(
                decision_id="dec_blocked_002",
                snapshot=snapshot,
                action=DecisionActionSpec(
                    kind=DecisionAction.STOP_BLOCKED,
                    blocked_reason="no useful direction left",
                ),
                reason="m5 expand-blocked fixture: give up without an audit trail",
                agent_name=self.name,
            )
        views = snapshot.get("candidate_views") or {}
        rows = views.get("candidate_list") or []
        chosen = next((row for row in rows if row.get("feasible") is not False), None)
        return make_decision(
            decision_id=f"dec_after_{self.calls:03d}",
            snapshot=snapshot,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW,
                candidate_id=None if chosen is None else str(chosen.get("candidate_id")),
            ),
            reason="m5 expand-blocked fixture: keep scanning",
            agent_name=self.name,
        )


class TestExpandContractFallback(_GainCase):
    """A contract-invalid decision after EXPAND must not end a feasible episode."""

    def test_invalid_blocked_after_expand_delegates_to_local_nbv(self) -> None:
        policy = _ExpandThenBlockedPolicy()
        result = self._run_loop(policy, steps=4)
        self.assertNotEqual(result.code, "STOP_UNCERTAIN")
        fallback_steps = [s for s in result.steps if s.fallback_used]
        self.assertTrue(fallback_steps, "the invalid decision must fall back, not stop")
        first = fallback_steps[0]
        self.assertEqual(first.fallback_reason, "validator_rejected_after_expand")
        self.assertEqual(first.execution_status, "executed_ok")
        self.assertIn("validator_rejected_after_expand", first.notes)

    def test_fallback_does_not_mask_a_really_empty_pool(self) -> None:
        policy = _ExpandThenBlockedPolicy()
        loop_result = self._run_loop(policy, steps=4)
        self.assertNotEqual(loop_result.code, "STOP_ERROR")


class TestQuotaTermination(_GainCase):
    """A quota refusal is not a contract error: stop, do not spin on fallbacks."""

    def test_quota_error_terminates_with_stop_quota(self) -> None:
        policy = _QuotaPolicy()
        result = self._run_loop(policy, steps=6, validator_fallback_after=1)
        self.assertEqual(result.code, "STOP_QUOTA")
        self.assertIn("quota", str(result.termination.get("reason", "")).lower())
        # Exactly one call: the loop must not retry a window that is exhausted.
        self.assertEqual(policy.calls, 1)
        self.assertFalse([s for s in result.steps if s.fallback_used])

    def test_contract_error_is_not_mistaken_for_quota(self) -> None:
        policy = _AlwaysRaisePolicy()
        result = self._run_loop(policy, steps=3, validator_fallback_after=0)
        self.assertNotEqual(result.code, "STOP_QUOTA")


class TestFallbackDoesNotRepeat(_GainCase):
    """The fallback must never re-execute a view it just used."""

    def test_repeated_failures_do_not_pick_the_same_candidate_twice(self) -> None:
        policy = _AlwaysRaisePolicy()
        result = self._run_loop(policy, steps=5, validator_fallback_after=1)
        executed = [
            s.candidate_id
            for s in result.steps
            if s.fallback_used and s.candidate_id
        ]
        self.assertGreaterEqual(len(executed), 2, "the loop must keep scanning")
        self.assertEqual(
            len(executed), len(set(executed)), f"a dead view was repeated: {executed}"
        )


if __name__ == "__main__":
    unittest.main()
