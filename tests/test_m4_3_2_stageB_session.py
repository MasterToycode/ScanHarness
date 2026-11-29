"""Stage B: session persistence and reference integrity.

These tests drive the real ``AgentScanLoopV2`` against the fake simulator with
per-step recording enabled, then verify every reference by opening the files on
disk.  They cover the normal loop, a safety stop, rejected decision attempts, a
failed snapshot commit, a mid-run exception and a session reload.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from agent_harness.decisions import DecisionValidator
from agent_harness.executor import DecisionExecutor
from agent_harness.policies_v2 import GreedySnapshotPolicy, MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.world.session import ScanSession
from agent_harness.world.snapshot import SnapshotBuilder

from tests.test_m3_2_2_loop import FakeMotionBackend, StubViewpointManager, _WorldCase


class _SessionCase(_WorldCase):
    def _loop(
        self,
        *,
        policy=None,
        backend=None,
        steps: int = 2,
        record_steps: bool = True,
        integrity: bool = True,
        fallback=None,
        **loop_kwargs,
    ):
        root = self.root / "episode"
        session = ScanSession(root, episode_id="ep_test", run_id="run_rec")
        guard = StopGuard(StopGuardConfig())
        backend = backend or FakeMotionBackend(simulator=self.sim)
        executor = DecisionExecutor(
            backend, decision_log_dir=root / "decisions", stop_guard=guard
        )
        builder = SnapshotBuilder(
            "ep_test",
            "run_rec",
            max_patches=12,
            max_frontiers=8,
            max_candidates=8,
            max_history=4,
        )
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy or MockVLMPolicy(),
            viewpoint_manager=StubViewpointManager(),
            executor=executor,
            stop_guard=guard,
            world_model=lambda sim: self._world(),
            snapshot_builder=builder,
            session=session,
            fallback_policy=fallback,
            config=LoopConfigV2(
                max_steps=steps,
                record_steps=record_steps,
                integrity_check=integrity,
                recording_checkpoint_every=2,
                **loop_kwargs,
            ),
            log=lambda *_: None,
        )
        self.session = session
        self.session_root = session.session_dir()
        self.backend = backend
        return loop.run("stage-b")

    # ------------------------------------------------------------- helpers
    def _load(self, path: Path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def _assert_session_refs(self) -> None:
        """Every reference in manifest/decisions/executions resolves."""

        root = self.session_root
        manifest = self._load(root / "manifest.json")
        links = manifest.get("steps") or []
        self.assertEqual(len({int(l["step"]) for l in links}), len(links))
        for link in links:
            snapshot = root / "snapshots" / f"{link['snapshot_id']}.json"
            decision = root / "decisions" / f"{link['decision_id']}.json"
            self.assertTrue(snapshot.is_file(), snapshot)
            self.assertTrue(decision.is_file(), decision)
            payload = self._load(snapshot)
            self.assertEqual(payload["metadata"]["snapshot_id"], link["snapshot_id"])
            dec = self._load(decision)
            self.assertEqual(dec["based_on"]["snapshot_id"], link["snapshot_id"])
            self.assertEqual(dec["decision_id"], link["decision_id"])
            if link.get("execution_id"):
                execution = root / "execution_results" / f"{link['execution_id']}.json"
                self.assertTrue(execution.is_file(), execution)
                exec_payload = self._load(execution)
                self.assertEqual(exec_payload["decision_id"], link["decision_id"])

        # StepRecorder's own decision copies must reference this step's snapshot.
        for step_dir in sorted((root / "steps").glob("step_*")):
            step_payload = self._load(step_dir / "step.json")
            sid = step_payload.get("snapshot")
            self.assertTrue(sid is None or (root / "snapshots" / f"{sid}.json").is_file())
            for attempt in sorted((step_dir / "decisions").glob("attempt_*")):
                decision = self._load(attempt / "decision.json")
                ref = (decision.get("based_on") or {}).get("snapshot_id")
                if ref:
                    self.assertTrue((root / "snapshots" / f"{ref}.json").is_file(), ref)


class TestNormalPersistence(_SessionCase):
    def test_two_steps_persist_all_refs_and_integrity_complete(self) -> None:
        result = self._loop(steps=2, fallback=GreedySnapshotPolicy())
        self.assertGreaterEqual(len(result.steps), 1)
        self._assert_session_refs()
        report = self._load(self.session_root / "session_integrity_report.json")
        self.assertEqual(report["status"], "COMPLETE", report.get("issues"))
        persistence = self._load(self.session_root / "session_persistence_report.json")
        self.assertEqual(persistence["session_errors"], [])
        self.assertEqual(persistence["step_links"], len(result.steps))
        self.assertFalse(persistence["crash_recovery_supported"])

    def test_link_rows_are_upserted_not_duplicated(self) -> None:
        self._loop(steps=2, fallback=GreedySnapshotPolicy())
        manifest = self._load(self.session_root / "manifest.json")
        steps = [int(link["step"]) for link in manifest["steps"]]
        self.assertEqual(len(steps), len(set(steps)))
        self.assertEqual(steps, sorted(steps))

    def test_reload_session_and_verify_links(self) -> None:
        self._loop(steps=2, fallback=GreedySnapshotPolicy())
        reloaded = ScanSession(self.session_root, episode_id="ep_test", run_id="run_rec")
        report = reloaded.link_report()
        self.assertTrue(report["ok"], report)
        for link in reloaded.iter_step_links():
            self.assertIsNotNone(reloaded.load_snapshot(link["snapshot_id"]))
            self.assertIsNotNone(reloaded.load_decision(link["decision_id"]))
            if link.get("execution_id"):
                self.assertIsNotNone(reloaded.load_execution(link["execution_id"]))


class _DriftBackend(FakeMotionBackend):
    """Normal execution that also reports an unsafe arm-window drift."""

    def execute(self, plan):
        result = super().execute(plan)
        result.detail["base_attitude_drift"] = {
            "unsafe": True,
            "reason": "tilt_drift_exceeded",
            "tilt_before_deg": 0.2,
            "tilt_after_deg": 4.2,
            "tilt_delta_deg": 4.0,
            "tilt_tolerance_deg": 3.0,
            "max_tilt_deg": 4.2,
        }
        return result


class TestSafetyStopPersistence(_SessionCase):
    def test_safety_stop_persists_snapshot_decision_and_execution(self) -> None:
        result = self._loop(
            steps=2, backend=_DriftBackend(simulator=self.sim), fallback=GreedySnapshotPolicy()
        )
        self.assertEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertTrue(any(s.execution_status == "safety_stopped" for s in result.steps))
        self._assert_session_refs()
        report = self._load(self.session_root / "session_integrity_report.json")
        self.assertEqual(report["status"], "COMPLETE", report.get("issues"))
        manifest = self._load(self.session_root / "manifest.json")
        last = manifest["steps"][-1]
        self.assertEqual(last["status"], "safety_stopped")
        self.assertIsNotNone(last.get("execution_id"))

    def test_safety_stop_does_not_charge_failure_budget(self) -> None:
        result = self._loop(
            steps=2, backend=_DriftBackend(simulator=self.sim), fallback=GreedySnapshotPolicy()
        )
        self.assertEqual(result.termination.get("consecutive_failures"), 0)


class TestRejectedAttempts(_SessionCase):
    def test_rejected_attempts_still_reference_a_persisted_snapshot(self) -> None:
        class InvalidThenFallback:
            name = "invalid_then_fallback"
            last_audit = None

            def __init__(self):
                self._valid = MockVLMPolicy()

            def decide(self, snapshot):
                decision = self._valid.decide(snapshot)
                bad = replace(decision.action, candidate_id="definitely_not_in_pool")
                return replace(decision, action=bad)

        result = self._loop(
            steps=1,
            policy=InvalidThenFallback(),
            fallback=GreedySnapshotPolicy(),
        )
        self.assertGreaterEqual(len(result.steps), 1)
        self._assert_session_refs()
        attempts = list((self.session_root / "steps").glob("step_*/decisions/attempt_*"))
        self.assertGreaterEqual(len(attempts), 1)
        report = self._load(self.session_root / "session_integrity_report.json")
        self.assertEqual(report["status"], "COMPLETE", report.get("issues"))

    def test_no_valid_decision_has_no_dangling_attempt_refs(self) -> None:
        class AlwaysInvalid:
            name = "always_invalid"
            last_audit = None

            def __init__(self):
                self._valid = MockVLMPolicy()

            def decide(self, snapshot):
                decision = self._valid.decide(snapshot)
                stale = replace(
                    decision.based_on, map_version=decision.based_on.map_version + 1
                )
                return replace(decision, based_on=stale)

        result = self._loop(
            steps=1, policy=AlwaysInvalid(), fallback=None, max_policy_errors=1
        )
        # 2026-11-28: a structurally invalid policy now degrades to the local NBV
        # pick instead of ending the episode, so a single-step run ends on its
        # budget.  The point of this test — attempt references must not dangle —
        # is unchanged.
        self.assertNotEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertEqual(result.termination["code"], "STOP_BUDGET")
        self._assert_session_refs()
        report = self._load(self.session_root / "session_integrity_report.json")
        self.assertNotIn(
            "decision_ref", {issue["code"] for issue in report.get("issues", [])}
        )


class TestSnapshotCommitFailure(_SessionCase):
    def test_failed_snapshot_commit_is_reported_and_not_referenced(self) -> None:
        def failing(self, snapshot):
            raise RuntimeError("injected snapshot commit failure")

        with mock.patch.object(ScanSession, "record_snapshot", failing):
            result = self._loop(steps=1, fallback=GreedySnapshotPolicy())
        root_session = self.session_root

        self.assertGreaterEqual(len(result.steps), 1)
        persistence = self._load(root_session / "session_persistence_report.json")
        self.assertTrue(any("snapshot" in item["error"] for item in persistence["session_errors"]))
        # A decision referencing the missing snapshot must not exist.
        for decision in (root_session / "decisions").glob("*.json"):
            payload = self._load(decision)
            self.assertFalse((root_session / "snapshots" / f"{payload['based_on']['snapshot_id']}.json").exists())
        report = self._load(root_session / "session_integrity_report.json")
        self.assertNotEqual(report["status"], "COMPLETE")


class TestFusionFailure(_SessionCase):
    def test_fusion_failure_is_not_reported_as_success(self) -> None:
        with mock.patch.object(
            self.wrapped, "update", side_effect=RuntimeError("injected fusion failure")
        ):
            result = self._loop(steps=1, fallback=GreedySnapshotPolicy())
        self.assertGreaterEqual(len(result.steps), 1)
        record = result.steps[0]
        notes = tuple(record.notes)
        self.assertTrue(any(n.startswith("fusion_failed:") for n in notes), notes)
        self.assertFalse(any(n.startswith("fused_map_v") for n in notes), notes)
        # No map growth may be claimed when the fusion did not happen.
        self.assertEqual(int(record.new_surface_voxels or 0), 0)
        self.assertEqual(int(record.new_free_voxels or 0), 0)
        self._assert_session_refs()
        report = self._load(self.session_root / "session_integrity_report.json")
        self.assertEqual(report["status"], "COMPLETE", report.get("issues"))


class TestObservationNotGenerated(_SessionCase):
    def test_observation_failure_writes_abort_and_keeps_prior_refs(self) -> None:
        calls = {"n": 0}
        original = self.wrapped.observation

        def flaky(*args, **kwargs):
            calls["n"] += 1
            # setUp already consumed one observation; the loop's second step
            # starts at the fourth call (step 0 start, fusion, step 1 start).
            if calls["n"] >= 4:
                raise RuntimeError("injected observation failure")
            return original(*args, **kwargs)

        with mock.patch.object(self.wrapped, "observation", side_effect=flaky):
            with self.assertRaises(RuntimeError):
                self._loop(steps=3, fallback=GreedySnapshotPolicy())

        marker = self._load(self.session_root / "session_abort.json")
        self.assertGreaterEqual(marker["step"], 1)
        self.assertFalse(marker["recovery_supported"])
        self.assertIn("injected observation failure", marker["error"])
        links = self._load(self.session_root / "manifest.json")["steps"]
        self.assertGreaterEqual(len(links), 1)
        for link in links:
            self.assertTrue(
                (self.session_root / "snapshots" / f"{link['snapshot_id']}.json").is_file()
            )
            self.assertTrue(
                (self.session_root / "decisions" / f"{link['decision_id']}.json").is_file()
            )


class TestMidRunException(_SessionCase):
    def test_exception_writes_abort_marker_and_keeps_prior_refs(self) -> None:
        class ExplodingBackend(FakeMotionBackend):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.calls_made = 0

            def execute(self, plan):
                self.calls_made += 1
                if self.calls_made >= 2:
                    raise RuntimeError("injected mid-run failure")
                return super().execute(plan)

        with self.assertRaises(RuntimeError):
            self._loop(
                steps=3,
                backend=ExplodingBackend(simulator=self.sim),
                fallback=GreedySnapshotPolicy(),
            )
        marker = self._load(self.session_root / "session_abort.json")
        self.assertEqual(marker["step"], 1)
        self.assertFalse(marker["recovery_supported"])
        self.assertIn("injected mid-run failure", marker["error"])
        # Step 0 must still be complete and reference-resolvable.
        links = self._load(self.session_root / "manifest.json")["steps"]
        self.assertGreaterEqual(len(links), 1)
        for link in links:
            self.assertTrue(
                (self.session_root / "snapshots" / f"{link['snapshot_id']}.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
