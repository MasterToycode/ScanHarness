"""M4-3.2 Batch 0.1: EXPAND wiring, missing-evidence counter, historical gains.

The fakes from ``tests.test_m3_2_2_loop`` stand in for the simulator, the motion
backend and the viewpoint manager; the real ``AgentHarness``, ``WorldModel``,
``SnapshotBuilder``, ``DecisionValidator``, ``DecisionExecutor`` and the loop
itself still run.  No test needs Isaac Sim.

Three data-chain defects are pinned here:

* ``EXPAND_CANDIDATES`` used four kwargs that ``GlobalViewpointManager.expand``
  does not accept (``requested_*`` / ``current=``), so the ``TypeError`` was
  swallowed and the episode died as ``STOP_NO_FEASIBLE_VIEW``.
* the missing-evidence branch used ``unseen`` instead of ``unseen_steps``, so it
  raised ``NameError`` and never counted anything.
* nothing wrote measured gains back to ``_decision_history``.
"""

from __future__ import annotations

import inspect
import unittest
from typing import Any

from agent_harness.decisions import make_decision
from agent_harness.executor import DecisionExecutor
from agent_harness.policies_v2 import GreedySnapshotPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.viewpoint_manager import GlobalViewpointManager, ViewCandidateSet
from agent_harness.world.env_map import EnvironmentMapAdapter
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.world_state import WorldModel, WorldModelConfig
from tests.test_m3_2_2_loop import FakeMotionBackend, StubViewpointManager, _WorldCase

#: Kwargs the old (broken) call site sent to ``expand``.
_OLD_KWARGS = ("requested_patch_ids", "requested_frontier_ids", "requested_view_directions", "current")


def _bind_real_expand(**kwargs: Any) -> inspect.BoundArguments:
    """Bind kwargs against the production ``expand`` signature (``self`` dropped)."""

    signature = inspect.signature(GlobalViewpointManager.expand)
    parameters = [param for name, param in signature.parameters.items() if name != "self"]
    return inspect.Signature(parameters).bind(**kwargs)


class _Report:
    """Stand-in for ``StopGuardReport`` (only the fields the loop reads)."""

    def __init__(self, status: str, *, allowed: bool = False) -> None:
        self.status = status
        self.allowed = bool(allowed)
        self.reasons = (status,)
        self.blocking_conditions = ()
        self.metrics_used = {}
        self.unavailable_metrics = ()


class ScriptedGuard:
    """Returns one scripted status per call, then ``default`` forever."""

    def __init__(self, statuses: tuple[str, ...] = (), *, default: str = "CONTINUE") -> None:
        self.statuses = list(statuses)
        self.default = default
        self.calls = 0
        self.budget_calls = 0

    def evaluate(self, context: Any, **kwargs: Any) -> _Report:
        self.calls += 1
        if kwargs.get("budget_exhausted"):
            self.budget_calls += 1
        status = self.statuses.pop(0) if self.statuses else self.default
        return _Report(status, allowed=(status == "OPERATIONALLY_COMPLETE"))


class _GateReport:
    """Stand-in for ``CompletionGateReport`` (fields the loop reads)."""

    def __init__(
        self,
        status: str,
        *,
        allowed: bool = False,
        blocked_justified: bool = False,
    ) -> None:
        self.status = status
        self.allowed = bool(allowed)
        self.blocked_justified = bool(blocked_justified)
        self.reasons = (status,)
        self.blocking_conditions = (() if allowed else (f"status={status}",))
        self.metrics_used = {"map_version": 1.0}
        self.unavailable_metrics = ()
        self.growth_voxels = None if status != "OPERATIONALLY_COMPLETE" else 0.0
        self.predicted_surface_fraction = None
        self.gate_version = "test"


class ScriptedGate:
    """Returns one scripted completion verdict per call, then ``default``."""

    def __init__(
        self,
        statuses: tuple[str, ...] = (),
        *,
        default: str = "CONTINUE",
        blocked_justified: bool = False,
    ) -> None:
        self.statuses = list(statuses)
        self.default = default
        self.blocked_justified = bool(blocked_justified)
        self.calls = 0

    def evaluate(self, context: Any, **kwargs: Any) -> _GateReport:
        self.calls += 1
        status = self.statuses.pop(0) if self.statuses else self.default
        return _GateReport(
            status,
            allowed=(status == "OPERATIONALLY_COMPLETE"),
            blocked_justified=(status == "STOP_BLOCKED" and self.blocked_justified),
        )


class RecordingExpandManager(StubViewpointManager):
    """Records the exact kwargs the loop sends to ``expand``.

    The recorded dict is bound to the real ``GlobalViewpointManager.expand``
    signature, so a name drift shows up as a failed assertion instead of a
    swallowed ``TypeError`` inside the loop.
    """

    def __init__(self, *, raise_error: Exception | None = None) -> None:
        super().__init__(limit=3, expand_extra=2)
        self.expand_kwargs: list[dict[str, Any]] = []
        self.bind_error: TypeError | None = None
        self.raise_error = raise_error

    def expand(self, **kwargs: Any) -> ViewCandidateSet:
        self.expand_calls += 1
        self.expand_kwargs.append(dict(kwargs))
        try:
            _bind_real_expand(**kwargs)
        except TypeError as exc:
            self.bind_error = exc
        if self.raise_error is not None:
            raise self.raise_error
        base = kwargs.get("base")
        existing = tuple(getattr(base, "candidates", ()) or ())
        extra = tuple(
            self._candidate(100 + i, source="frontier_expand") for i in range(self.expand_extra)
        )
        return ViewCandidateSet(
            candidates=existing + extra,
            observation_id=kwargs.get("observation_id"),
            map_version=int(kwargs.get("map_version", 0) or 0),
        )


class ExpandThenSelectPolicy:
    """EXPAND once, then select the newest candidate the expansion produced."""

    name = "expand_then_select"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol only
        self.calls = 0

    def update(self, action_result: Any) -> None:  # pragma: no cover - protocol only
        return None

    @staticmethod
    def _newest(snapshot: Any) -> str:
        views = snapshot.get("candidate_views") or {}
        items = tuple(views.get("candidate_list") or ())
        if not items:
            raise AssertionError("snapshot exposed no candidates")
        return str(items[-1]["candidate_id"])

    def decide(self, snapshot: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            return make_decision(
                decision_id="dec_b01_expand",
                snapshot=snapshot,
                action={
                    "kind": "EXPAND_CANDIDATES",
                    "target_frontier_ids": ("fr_b01_0001",),
                    "target_region_ids": ("rg_b01_0001",),
                    "expand_reason": "frontier gap",
                },
                reason="frontier gap",
                agent_name=self.name,
            )
        return make_decision(
            decision_id="dec_b01_select",
            snapshot=snapshot,
            action={"kind": "SELECT_VIEW", "candidate_id": self._newest(snapshot)},
            reason="newest expanded candidate",
            agent_name=self.name,
        )


class RepeatedExpandPolicy:
    """Ask to EXPAND on every decision (the M5 real-VLM failure mode)."""

    name = "repeated_expand"

    def __init__(self) -> None:
        self.calls = 0

    def reset(self, task: dict | None = None) -> None:  # pragma: no cover - protocol only
        self.calls = 0

    def update(self, action_result: Any) -> None:  # pragma: no cover - protocol only
        return None

    def decide(self, snapshot: Any) -> Any:
        self.calls += 1
        return make_decision(
            decision_id=f"dec_b01_expand_{self.calls}",
            snapshot=snapshot,
            action={
                "kind": "EXPAND_CANDIDATES",
                "target_frontier_ids": ("fr_b01_0001",),
                "target_region_ids": ("rg_b01_0001",),
                "expand_reason": "still no candidate in the requested region",
            },
            reason="still no candidate in the requested region",
            agent_name=self.name,
        )


class _LoopCase(_WorldCase):
    def _run(
        self,
        *,
        policy: Any,
        manager: Any = None,
        backend: Any = None,
        guard: Any = None,
        completion_gate: Any = None,
        max_steps: int = 2,
        **cfg_kwargs: Any,
    ) -> tuple[AgentScanLoopV2, Any]:
        guard = guard if guard is not None else ScriptedGuard()
        backend = backend if backend is not None else FakeMotionBackend(simulator=self.sim)
        executor = DecisionExecutor(
            backend, decision_log_dir=self.root / "decisions", stop_guard=guard
        )
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy,
            viewpoint_manager=manager if manager is not None else StubViewpointManager(),
            executor=executor,
            stop_guard=guard,
            completion_gate=completion_gate,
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
                max_candidates=32,
                max_history=8,
            ),
            session=None,
            config=LoopConfigV2(
                max_steps=int(max_steps), stop_guard_mode="enforce", **cfg_kwargs
            ),
            log=lambda *_: None,
        )
        return loop, loop.run("b01")


class TestRepeatedExpandFallback(_LoopCase):
    """M5: a second EXPAND in one step delegates to the local NBV, not a crash."""

    def test_repeated_expand_delegates_to_local_nbv(self) -> None:
        _, result = self._run(
            policy=RepeatedExpandPolicy(),
            manager=RecordingExpandManager(),
            max_steps=1,
        )
        self.assertEqual(len(result.steps), 1, result.errors)
        record = result.steps[0]
        self.assertEqual(record.action, "SELECT_VIEW")
        self.assertEqual(record.execution_status, "executed_ok")
        self.assertTrue(
            any(note.startswith("expand_repeat_denied:") for note in record.notes),
            record.notes,
        )
        self.assertIn("local_nbv_after_expand", record.notes)
        self.assertNotIn("unsupported action", str(result.termination.get("reason", "")))


class TestExpandKwargs(_LoopCase):
    """P0-1: EXPAND must call the real signature, and failures must be visible."""
    def test_expand_kwargs_bind_to_real_signature(self) -> None:
        manager = RecordingExpandManager()
        _, result = self._run(policy=ExpandThenSelectPolicy(), manager=manager)

        self.assertEqual(len(manager.expand_kwargs), 1, result.errors)
        captured = manager.expand_kwargs[0]
        # The recorded call binds cleanly against the production signature.
        self.assertIsNone(manager.bind_error, str(manager.bind_error))
        _bind_real_expand(**captured)
        self.assertIn("base", captured)
        self.assertIn("evidence", captured)
        self.assertIn("target_map", captured)
        for stale in _OLD_KWARGS:
            self.assertNotIn(stale, captured, f"loop still sends the stale kwarg {stale!r}")

    def test_expand_forwards_decision_targets_and_adds_candidates(self) -> None:
        manager = RecordingExpandManager()
        loop, result = self._run(policy=ExpandThenSelectPolicy(), manager=manager)

        self.assertEqual(manager.expand_calls, 1)
        captured = manager.expand_kwargs[0]
        self.assertEqual(tuple(captured["target_patch_ids"]), ())
        self.assertEqual(tuple(captured["target_frontier_ids"]), ("fr_b01_0001",))
        self.assertEqual(tuple(captured["view_directions"]), ())
        self.assertEqual(len(captured["base"].candidates), 3)
        self.assertEqual(captured["map_version"], result.steps[0].map_version_before)

        # The decision was re-made on the expanded pool and executed there.
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        first = result.steps[0]
        self.assertIn("expanded_candidates", first.notes)
        self.assertEqual(first.action, "SELECT_VIEW")
        # Only the expanded pool contains ``stub_101``; base candidates are stub_000-002.
        self.assertEqual(first.candidate_id, "stub_101")
        # The history entry follows the action that actually ran.
        self.assertEqual(loop._decision_history[0]["action"], "SELECT_VIEW")
        self.assertEqual(loop._decision_history[0]["candidate_id"], "stub_101")

    def test_expand_error_is_reported_not_swallowed(self) -> None:
        manager = RecordingExpandManager(raise_error=ValueError("boom"))
        _, result = self._run(policy=ExpandThenSelectPolicy(), manager=manager, max_steps=1)

        self.assertEqual(result.termination["code"], "STOP_NO_FEASIBLE_VIEW")
        self.assertIn("ValueError", result.termination["reason"])
        self.assertIn("boom", result.termination["reason"])
        self.assertTrue(
            any("ValueError: boom" in message for message in result.errors), result.errors
        )
        self.assertEqual(len(result.steps), 1)
        notes = result.steps[0].notes
        self.assertIn("expand_error:ValueError", notes)
        self.assertIn("expand_failed", notes)


class TestMissingEvidenceCounter(_LoopCase):
    """P0-2: STOP_UNCERTAIN steps count consecutively and never raise NameError."""

    def test_missing_evidence_does_not_abort_loop(self) -> None:
        # "Normal": the guard reports normal statuses, so nothing is counted.
        guard = ScriptedGuard(default="CONTINUE")
        _, result = self._run(policy=GreedySnapshotPolicy(), guard=guard, max_steps=2)
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        self.assertEqual(len(result.steps), 2)
        self.assertFalse(any("NameError" in message for message in result.errors))

    def test_three_consecutive_missing_steps_block(self) -> None:
        guard = ScriptedGuard(("STOP_UNCERTAIN",) * 3, default="CONTINUE")
        _, result = self._run(policy=GreedySnapshotPolicy(), guard=guard, max_steps=5)
        self.assertEqual(result.termination["code"], "STOP_BLOCKED")
        self.assertIn("3 steps", result.termination["reason"])
        # The blocked step stops before a decision, so only steps 0 and 1 ran.
        self.assertEqual(len(result.steps), 2)

    def test_recovered_step_resets_missing_counter(self) -> None:
        # U U C U U: without the reset the 4th missing step would already block.
        guard = ScriptedGuard(("STOP_UNCERTAIN", "STOP_UNCERTAIN", "CONTINUE", "STOP_UNCERTAIN", "STOP_UNCERTAIN"))
        _, result = self._run(policy=GreedySnapshotPolicy(), guard=guard, max_steps=5)
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        self.assertEqual(len(result.steps), 5)
        self.assertNotEqual(result.termination["code"], "STOP_BLOCKED")

    def test_budget_wins_over_missing_evidence(self) -> None:
        guard = ScriptedGuard(("STOP_UNCERTAIN",) * 2, default="CONTINUE")
        _, result = self._run(policy=GreedySnapshotPolicy(), guard=guard, max_steps=2)
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        self.assertEqual(guard.budget_calls, 1)
        self.assertNotEqual(result.termination["code"], "STOP_BLOCKED")


class TestHistoricalGains(_LoopCase):
    """Historical gain backfill contract (consumed by ``vlm_live`` rendering)."""

    GAIN_KEYS = (
        "gain_available",
        "actual_new_surface_voxels",
        "actual_new_free_voxels",
        "predicted_surface_gain",
        "predicted_total_gain",
    )

    def test_history_backfills_measured_gains(self) -> None:
        loop, result = self._run(policy=GreedySnapshotPolicy(), max_steps=2)
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(len(loop._decision_history), 2)
        for record, entry in zip(result.steps, loop._decision_history):
            self.assertEqual(record.execution_status, "executed_ok")
            for key in self.GAIN_KEYS:
                self.assertIn(key, entry)
            self.assertTrue(entry["gain_available"], entry)
            self.assertIsInstance(entry["actual_new_surface_voxels"], int)
            self.assertGreaterEqual(entry["actual_new_surface_voxels"], 0)
            self.assertIsInstance(entry["actual_new_free_voxels"], int)
            index = int(str(entry["candidate_id"]).split("_")[-1])
            self.assertEqual(entry["predicted_surface_gain"], float(40 - index))
            self.assertEqual(entry["predicted_total_gain"], float(40 - index))

    def test_failed_execution_reports_gain_unavailable(self) -> None:
        backend = FakeMotionBackend(simulator=self.sim, fail_after=0)
        loop, result = self._run(
            policy=GreedySnapshotPolicy(), backend=backend, max_steps=3
        )
        self.assertEqual(result.termination["code"], "STOP_EXECUTION_FAILURE")
        self.assertTrue(loop._decision_history)
        for entry in loop._decision_history:
            for key in self.GAIN_KEYS:
                self.assertIn(key, entry)
            self.assertFalse(entry["gain_available"], entry)
            self.assertIsNone(entry["actual_new_surface_voxels"])
            self.assertIsNone(entry["actual_new_free_voxels"])
            self.assertIsNone(entry["predicted_surface_gain"])
            self.assertIsNone(entry["predicted_total_gain"])


class TestCompletionGateWiring(_LoopCase):
    """M5: the calibrated gate is the completion authority inside the loop."""

    def test_gate_complete_terminates_as_stop_complete(self) -> None:
        gate = ScriptedGate(("OPERATIONALLY_COMPLETE",))
        _, result = self._run(
            policy=GreedySnapshotPolicy(),
            completion_gate=gate,
            max_steps=4,
            completion_gate_mode="enforce",
        )
        self.assertEqual(result.termination["code"], "STOP_COMPLETE")
        self.assertGreaterEqual(gate.calls, 1)
        self.assertTrue(result.completion_reports)
        self.assertEqual(
            result.completion_reports[0]["status"], "OPERATIONALLY_COMPLETE"
        )

    def test_gate_requires_consecutive_blocked_before_terminating(self) -> None:
        gate = ScriptedGate(
            ("STOP_BLOCKED", "STOP_BLOCKED", "STOP_BLOCKED"),
            blocked_justified=True,
        )
        _, result = self._run(
            policy=GreedySnapshotPolicy(),
            completion_gate=gate,
            max_steps=6,
            completion_gate_mode="enforce",
        )
        self.assertEqual(result.termination["code"], "STOP_BLOCKED")
        self.assertEqual(len(result.completion_reports), 2)
        self.assertEqual(result.termination["stop_status"], "STOP_BLOCKED")

    def test_shadow_gate_never_terminates(self) -> None:
        gate = ScriptedGate(("OPERATIONALLY_COMPLETE",))
        _, result = self._run(
            policy=GreedySnapshotPolicy(),
            completion_gate=gate,
            max_steps=2,
            completion_gate_mode="shadow",
        )
        self.assertNotEqual(result.termination["code"], "STOP_COMPLETE")
        self.assertGreaterEqual(gate.calls, 1)


if __name__ == "__main__":
    unittest.main()
