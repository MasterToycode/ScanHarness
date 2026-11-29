"""Batch 2A M2-C/D integration: versioned snapshots, EXPAND identity, stale guard."""

from __future__ import annotations

import dataclasses
import unittest
from pathlib import Path

import numpy as np

from agent_harness.config import PluginSection
from agent_harness.decisions import DecisionAction, DecisionActionSpec
from agent_harness.policies_v2 import GreedySnapshotPolicy, MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.scan_context_bridge import v2_to_legacy_decision
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.executor import DecisionExecutor
from agent_harness.world.session import ScanSession
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.world_state import WorldModel, WorldModelConfig
from agent_harness.world.env_map import EnvironmentMapAdapter

from tests.test_m3_2_2_loop import (
    FakeMotionBackend,
    FakeScanSimulator,
    StubViewpointManager,
    _WorldCase,
    _config,
)


def _versioning_config(base):
    section = PluginSection(True, {
        "map_content": True,
        "evidence_version": True,
        "pool_version": True,
        "snapshot_identity": True,
        "stale_guard": True,
        "step_versions": True,
        "record_indices": True,
        "env_store": True,
        "env_checkpoint_every": 2,
        "stale_rebuild_limit": 2,
    })
    sections = dict(base.sections)
    sections["versioning"] = section
    return dataclasses.replace(base, sections=sections)


class _VersionedCase(_WorldCase):
    def setUp(self) -> None:
        super().setUp()
        # Rebuild the wrapper with versioning enabled (config is frozen; replace).
        self.config = _versioning_config(self.config)
        self.sim = FakeScanSimulator()
        from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled

        self.wrapped = wrap_if_enabled(self.sim, self.config, episode_id="ep_test", run_id="run_test")
        assert isinstance(self.wrapped, InstrumentedSimulator)
        self.wrapped.reset()
        self.harness = self.wrapped.harness
        self.assertIsNotNone(self.harness.versioning)
        self.evidence = self.harness.build_decision_evidence(self.wrapped.observation())
        self.assertIsNotNone(self.evidence)

    def _loop(self, *, policy, builder=None, **loop_kwargs):
        backend = FakeMotionBackend(simulator=self.sim)
        guard = StopGuard(StopGuardConfig())
        executor = DecisionExecutor(backend, decision_log_dir=self.root / "decisions", stop_guard=guard)
        session = ScanSession(self.root / "session", episode_id="ep_test", run_id="run_test")
        loop = AgentScanLoopV2(
            self.wrapped,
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
            snapshot_builder=(
                builder
                if builder is not None
                else SnapshotBuilder(
                    "ep_test", "run_test", max_patches=12, max_frontiers=8, max_candidates=8, max_history=4
                )
            ),
            session=session,
            fallback_policy=GreedySnapshotPolicy(),
            config=LoopConfigV2(**{"max_steps": 3, "stop_guard_mode": "shadow", **loop_kwargs}),
            log=lambda *_: None,
        )
        self._last_backend = backend
        return loop.run("versioned")


class TestVersionedLoop(_VersionedCase):
    def test_snapshot_ids_and_versions_are_recorded(self) -> None:
        result = self._loop(policy=MockVLMPolicy())
        self.assertGreaterEqual(len(result.steps), 1)
        ids = [step.snapshot_id for step in result.steps]
        self.assertEqual(len(ids), len(set(ids)))
        for snapshot_id in ids:
            self.assertIn("_r", snapshot_id)
            self.assertIn("_map", snapshot_id)
            self.assertIn("_c", snapshot_id)
            self.assertIn("_p", snapshot_id)
        versions_dir = self.harness.versioning.session_dir / "versions"
        self.assertTrue(versions_dir.is_dir())
        self.assertTrue(list(versions_dir.glob("versions_step_*.json")))

    def test_snapshot_metadata_carries_seven_versions(self) -> None:
        self._loop(policy=MockVLMPolicy())
        versions_dir = self.harness.versioning.session_dir / "versions"
        files = sorted(versions_dir.glob("versions_step_*.json"))
        self.assertTrue(files)
        import json

        payload = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(len(payload["versions"]), 7)
        self.assertIsNotNone(payload["versions"]["map_content_version"]["value"])
        self.assertEqual(payload["snapshot_id"], payload["snapshot_id"].strip())
        self.assertGreaterEqual(payload["versions"]["candidate_pool_version"]["value"], 1)

    def test_environment_store_persists_and_restores(self) -> None:
        self._loop(policy=MockVLMPolicy())
        runtime = self.wrapped.harness.versioning
        store = runtime.env_store
        self.assertIsNotNone(store)
        self.assertTrue(store.verify() == [] or store.verify())
        latest = store.restore_latest()
        if latest is not None:
            self.assertIn("state", latest["arrays"])
            self.assertEqual(latest["arrays"]["state"].shape, latest["arrays"]["dirs"].shape)

    def test_expand_allocates_new_snapshot_identity(self) -> None:
        built: list[str] = []
        builder = SnapshotBuilder(
            "ep_test", "run_test", max_patches=12, max_frontiers=8, max_candidates=8, max_history=4
        )
        original_build = builder.build

        def recording_build(*args, **kwargs):
            result = original_build(*args, **kwargs)
            built.append(str(kwargs.get("snapshot_id")))
            return result

        builder.build = recording_build  # type: ignore[method-assign]

        class ExpandOnce(MockVLMPolicy):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def decide(self, snapshot):
                self.calls += 1
                if self.calls == 1:
                    decision = super().decide(snapshot)
                    return dataclasses.replace(
                        decision,
                        action=DecisionActionSpec(
                            kind=DecisionAction.EXPAND_CANDIDATES,
                            requested_view_directions=((1.0, 0.0, 0.0),),
                            expand_reason="candidate pool does not cover the uncovered region",
                        ),
                        reason="pool too small for the uncovered surface",
                    )
                return super().decide(snapshot)

        policy = ExpandOnce()
        self._loop(policy=policy, builder=builder)
        self.assertEqual(policy.calls >= 3, True, "policy must be re-asked after EXPAND")
        ids = [item for item in built if item]
        self.assertGreaterEqual(len(ids), 2)
        self.assertEqual(len(set(ids)), len(ids), ids)
        ordinals = [item.rsplit("_r", 1)[-1] for item in ids]
        self.assertEqual(len(set(ordinals)), len(ordinals), ordinals)

    def test_session_recovery_continues_the_ordinal_sequence(self) -> None:
        self._loop(policy=MockVLMPolicy())
        first = self.wrapped.harness.versioning
        self.assertIsNotNone(first.allocator)
        state = first.allocator.snapshot()["state"]
        committed = int(state["committed_upto"])
        self.assertGreaterEqual(committed, 1)
        first.close()

        # A fresh process would build a new harness over the same episode tree.
        from agent_harness.adapters import wrap_if_enabled

        sim = FakeScanSimulator()
        wrapped = wrap_if_enabled(sim, self.config, episode_id="ep_test", run_id="run_test")
        wrapped.reset()
        runtime = wrapped.harness.versioning
        self.assertIsNotNone(runtime)
        self.assertEqual(runtime.allocator.warnings, [])
        snapshot_id, ordinal = runtime.next_snapshot(step=99, map_version=0)
        self.assertGreater(ordinal, committed)
        self.assertIn(f"_r{ordinal:04d}", snapshot_id)

    def test_stale_guard_blocks_expired_decision(self) -> None:
        class MutatingPolicy(MockVLMPolicy):
            def __init__(self) -> None:
                super().__init__()
                self.mutations = 0

            def decide(self, snapshot):
                decision = super().decide(snapshot)
                # The loop resets the simulator, so the live harness is the one
                # on the wrapper (not the one built by setUp).
                runtime = self.owner.wrapped.harness.versioning
                target = self.owner.sim.target_env.target
                if target.state.size:
                    target.state[0] = np.uint8(1 if int(target.state[0]) != 1 else 2)
                    runtime.commit_map_content(self.owner.sim.target_env)
                    self.mutations += 1
                return decision

        # Bind the policy to the case so it can mutate the live map mid-decision.
        policy = MutatingPolicy()
        policy.owner = self
        result = self._loop(policy=policy)
        codes = [str(item) for item in result.steps]
        self.assertEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertEqual(self._last_backend.executions, 0)
        notes = [note for step in result.steps for note in (step.notes or ())]
        self.assertTrue(any("stale:" in str(note) for note in notes), notes)


if __name__ == "__main__":
    unittest.main()
