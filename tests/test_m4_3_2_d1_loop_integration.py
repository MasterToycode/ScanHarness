"""D1 end-to-end loop tests (fake simulator; no Isaac, no API).

These tests exercise the *switch on* paths only: region binding, candidate
identity, the strict feasibility gate, observation linkage, prediction-error
persistence and the experience ledger.  The default (switch off) path is
covered by the pre-existing loop/session tests, which must keep passing
byte-for-byte.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from agent_harness.decisions import DecisionAction, DecisionActionSpec
from agent_harness.experience_ledger import load_summary
from agent_harness.policies_v2 import GreedySnapshotPolicy, MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.world.session import ScanSession
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.viewpoint_manager import ViewCandidate, ViewCandidateSet

from tests.test_m3_2_2_loop import (
    FakeMotionBackend,
    StubViewpointManager,
    _WorldCase,
)
from tests.test_m4_3_2_stageB_session import _SessionCase


class _RegionManager(StubViewpointManager):
    """Annotate every candidate with a region id taken from the loop mapping."""

    def generate(self, *, evidence, target_map=None, region_ids=None, **kwargs) -> ViewCandidateSet:
        pool = super().generate(evidence=evidence, target_map=target_map, **kwargs)
        mapping = dict(region_ids or {})
        annotated = []
        for candidate in pool.candidates:
            region = None
            for patch_id in candidate.target_patch_ids:
                for region_id, patches in mapping.items():
                    if patch_id in patches:
                        region = region_id
                        break
                if region is not None:
                    break
            if region is None and mapping:
                # The fake world carries no patch geometry, so bind to a real
                # region to exercise the propagation path itself.
                region = sorted(mapping)[0]
            annotated.append(
                ViewCandidate(
                    **{
                        **candidate.__dict__,
                        "target_region_ids": (region,) if region is not None else (),
                    }
                )
            )
        return ViewCandidateSet(
            candidates=tuple(annotated),
            observation_id=pool.observation_id,
            map_version=pool.map_version,
            diagnostics=dict(pool.diagnostics),
        )


class _NullManager(StubViewpointManager):
    """A pool whose only candidate is unchecked (feasible None)."""

    def generate(self, *, evidence, target_map=None, **kwargs) -> ViewCandidateSet:
        base = self._candidate(0)
        unchecked = ViewCandidate(
            **{
                **base.__dict__,
                "candidate_id": "unchecked_000",
                "feasible": None,
                "feasibility_reason": None,
                "collision_status": "not_checked",
            }
        )
        return ViewCandidateSet(candidates=(unchecked,), observation_id=None, map_version=0)


class _PicksCandidate(MockVLMPolicy):
    """Mock policy that always asks for one specific SELECT_VIEW candidate."""

    def __init__(self, candidate_id: str) -> None:
        super().__init__()
        self.candidate_id = candidate_id

    def decide(self, snapshot):
        decision = super().decide(snapshot)
        action = DecisionActionSpec(kind=DecisionAction.SELECT_VIEW, candidate_id=self.candidate_id)
        return replace(decision, action=action, reason="d1 test picks a candidate")


class _TwoCandidateManager(StubViewpointManager):
    """One feasible candidate plus one whose feasibility was never checked."""

    def generate(self, *, evidence, target_map=None, **kwargs):
        self.generate_calls += 1
        base = self._candidate(0, source="d1")
        unchecked = replace(
            base,
            candidate_id="unchecked_000",
            feasible=None,
            feasibility_reason=None,
            collision_status="not_checked",
        )
        return ViewCandidateSet(candidates=(base, unchecked), observation_id=None, map_version=0)


class _D1Case(_SessionCase):
    def _run_d1(self, *, policy, manager, steps=3, ledger_dir=None, fallback=None, region_map=None, **cfg):
        root = self.root / "episode"
        session = ScanSession(root, episode_id="ep_test", run_id="run_d1")
        from agent_harness.stop_guard import StopGuard, StopGuardConfig
        from agent_harness.executor import DecisionExecutor

        guard = StopGuard(StopGuardConfig())
        backend = FakeMotionBackend(simulator=self.sim)
        executor = DecisionExecutor(backend, decision_log_dir=root / "decisions", stop_guard=guard)
        builder = SnapshotBuilder(
            "ep_test", "run_d1", max_patches=24, max_frontiers=8, max_candidates=16, max_history=4
        )
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy,
            viewpoint_manager=manager,
            executor=executor,
            stop_guard=guard,
            world_model=lambda sim: self._world(),
            snapshot_builder=builder,
            session=session,
            fallback_policy=fallback,
            config=LoopConfigV2(
                max_steps=int(steps),
                record_steps=True,
                integrity_check=True,
                recording_checkpoint_every=2,
                stop_guard_mode="shadow",
                safety_gate_enabled=False,
                pool_safety_enabled=False,
                experience_ledger_enabled=ledger_dir is not None,
                experience_ledger_dir=None if ledger_dir is None else str(ledger_dir),
                **cfg,
            ),
            log=lambda *_: None,
        )
        if region_map is not None:
            # Fake worlds carry no SurfacePatchIndex; inject the mapping the
            # real provider would have produced so the plumbing is testable.
            loop._region_patch_map = lambda *_: (dict(region_map), 0)
        self.session = session
        self.session_root = session.session_dir()
        self.backend = backend
        return loop.run("d1")


class TestRegionBinding(_D1Case):
    def test_region_ids_reach_candidates_decisions_and_snapshot(self) -> None:
        result = self._run_d1(
            policy=MockVLMPolicy(),
            manager=_RegionManager(),
            region_binding_enabled=True,
            region_map={"region_0": ["p0"]},
        )
        self.assertGreaterEqual(len(result.steps), 1)
        snapshots = sorted((self.session_root / "snapshots").glob("*.json"))
        self.assertTrue(snapshots)
        payload = json.loads(snapshots[0].read_text(encoding="utf-8"))
        region_index = payload["metadata"]["region_index"]
        grid = self.wrapped.harness.belief.region_grid
        self.assertEqual(len(region_index), len(grid.region_ids()))
        self.assertEqual(payload["metadata"]["region_index_derivation"], "SNAPSHOT_CENTROID_ASSIGN")
        self.assertEqual(
            payload["metadata"]["region_index_count"], len(region_index)
        )
        views = payload["candidate_views"]["candidate_list"]
        self.assertTrue(any(v["target_region_ids"] for v in views))
        decisions = sorted((self.session_root / "decisions").glob("*.json"))
        decision = json.loads(decisions[0].read_text(encoding="utf-8"))
        self.assertTrue(decision["action"].get("target_region_ids"))

    def test_region_index_absent_when_switch_off(self) -> None:
        self._run_d1(policy=MockVLMPolicy(), manager=StubViewpointManager())
        payload = json.loads(
            sorted((self.session_root / "snapshots").glob("*.json"))[0].read_text(encoding="utf-8")
        )
        self.assertNotIn("region_index", payload["metadata"])


class TestCandidateIdentity(_D1Case):
    def test_geometry_hash_and_pool_version_in_snapshot_and_decision(self) -> None:
        self._run_d1(
            policy=MockVLMPolicy(),
            manager=StubViewpointManager(),
            candidate_identity_enabled=True,
        )
        payload = json.loads(
            sorted((self.session_root / "snapshots").glob("*.json"))[0].read_text(encoding="utf-8")
        )
        views = payload["candidate_views"]["candidate_list"]
        self.assertTrue(views)
        self.assertTrue(all(v.get("geometry_hash") for v in views))
        self.assertTrue(all(isinstance(v.get("pool_version"), int) for v in views))
        decision = json.loads(
            sorted((self.session_root / "decisions").glob("*.json"))[0].read_text(encoding="utf-8")
        )
        identity = decision.get("candidate_identity") or {}
        self.assertEqual(identity.get("candidate_id"), decision["action"]["candidate_id"])
        self.assertTrue(identity.get("geometry_hash"))


class TestFeasibilityGate(_D1Case):
    def test_unchecked_only_pool_blocks_without_motion(self) -> None:
        result = self._run_d1(
            policy=_PicksCandidate("unchecked_000"),
            manager=_NullManager(),
            steps=3,
        )
        self.assertEqual(result.code, "STOP_BLOCKED")
        self.assertIn("no_feasible_candidate", str(result.termination.get("reason", "")))
        self.assertEqual(self.backend.calls, [])
        self.assertEqual(self.sim.executions, 0)

    def test_unchecked_primary_rejected_fallback_executes_feasible(self) -> None:
        result = self._run_d1(
            policy=_PicksCandidate("unchecked_000"),
            manager=StubViewpointManager(),
            steps=1,
            fallback=GreedySnapshotPolicy(),
        )
        self.assertGreaterEqual(len(result.steps), 1)
        self.assertEqual(result.steps[0].execution_status, "executed_ok")
        self.assertEqual(self.backend.calls.count("execute"), 1)


class TestObservationAndPrediction(_D1Case):
    def test_execution_link_and_prediction_error_are_persisted(self) -> None:
        result = self._run_d1(policy=MockVLMPolicy(), manager=StubViewpointManager(), steps=2)
        manifest = json.loads((self.session_root / "manifest.json").read_text(encoding="utf-8"))
        links = [l for l in manifest.get("steps") or [] if l.get("execution_id")]
        self.assertTrue(links)
        for link in links:
            self.assertTrue(link.get("observation_id"))
            execution = json.loads(
                (
                    self.session_root / "execution_results" / f"{link['execution_id']}.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(execution.get("observation_id"), link["observation_id"])
        executed = [s for s in result.steps if s.execution_status == "executed_ok"]
        self.assertTrue(executed)
        step = executed[0]
        self.assertIsNotNone(step.executed_candidate_id)
        self.assertIsNotNone(step.prediction_error)
        self.assertEqual(
            step.prediction_error_definition,
            "PREDICTED_NEW_SURFACE_MINUS_ACTUAL_NEW_SURFACE_VOXELS",
        )
        # The persisted sign is predicted - actual, not the reverse, and the
        # prediction used is *discovery*, not frontier completion: those are two
        # different objectives (2026-11-28).
        predicted = (
            step.predicted_new_surface_voxels
            if step.predicted_new_surface_voxels is not None
            else step.predicted_surface_gain
        )
        self.assertAlmostEqual(
            step.prediction_error,
            float(predicted) - float(step.new_surface_voxels),
            places=6,
        )


class TestExperienceLedger(_D1Case):
    def test_ledger_writes_schema_valid_entries_and_no_files_when_off(self) -> None:
        off_dir = self.root / "ledger_off"
        self._run_d1(policy=MockVLMPolicy(), manager=StubViewpointManager(), steps=2)
        self.assertFalse(off_dir.exists())

        on_dir = self.root / "ledger_on"
        result = self._run_d1(
            policy=MockVLMPolicy(),
            manager=StubViewpointManager(),
            steps=2,
            ledger_dir=on_dir,
        )
        lines = (on_dir / "experience_ledger.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(result.steps))
        entry = json.loads(lines[0])
        self.assertEqual(entry["identity"]["episode_id"], "ep_test")
        self.assertRegex(entry["identity"]["execution_id"], r"^exe_")
        self.assertEqual(entry["comparison"]["status"], "DEFERRED")
        self.assertIsNone(entry["comparison"]["prediction_error"])
        summary = load_summary(on_dir, "ep_test")
        self.assertEqual(summary["entries"], len(result.steps))
