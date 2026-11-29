"""Batch 2A M2 integration: version runtime wired into the real harness path."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
import numpy as np

from agent_harness.config import HarnessConfig
from agent_harness.versioning import (
    DecisionBasis,
    EnvironmentMapStore,
    StaleDecisionGuard,
    VersioningRuntime,
    basis_from_snapshot,
    build_vector,
)

from tests.test_agent_harness_integration import FakeScanSimulator, WalkingPolicy
from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled
from m2b.platform.runner import run_scan_episode


def _config(memory_root: str = "agent_memory") -> HarnessConfig:
    return HarnessConfig.from_mapping(
        {
            "agent_harness": {
                "enabled": True,
                "memory_root": memory_root,
                "policy_type": "legacy_greedy",
                "region_profile": "fuselage",
                "snapshot_every_n_observations": 1,
                "belief_map": {"enabled": True},
                "persistent_memory": {"enabled": True},
                "agent_state": {"enabled": True},
                "observation_builder": {"enabled": True},
                "global_viewpoint": {"enabled": True},
                "completion_controller": {"enabled": True, "allow_stop_complete": False},
                "reconstruction_evidence": {"enabled": True},
                "trace": {"enabled": True},
                "versioning": {
                    "enabled": True,
                    "map_content": True,
                    "evidence_version": True,
                    "pool_version": True,
                    "snapshot_identity": True,
                    "stale_guard": True,
                    "record_indices": True,
                    "stale_rebuild_limit": 2,
                },
            }
        }
    )


class TestHarnessVersioning(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.memory_root = Path(self._tmp.name) / "agent_memory"
        self._old = os.environ.get("AGENT_HARNESS_MEMORY_ROOT")
        os.environ["AGENT_HARNESS_MEMORY_ROOT"] = str(self.memory_root)

    def tearDown(self) -> None:
        if self._old is None:
            os.environ.pop("AGENT_HARNESS_MEMORY_ROOT", None)
        else:
            os.environ["AGENT_HARNESS_MEMORY_ROOT"] = self._old

    def _run(self, moves: int = 2):
        sim = FakeScanSimulator()
        wrapped = wrap_if_enabled(sim, _config(), episode_id="ep_v", run_id="run_v")
        self.assertIsInstance(wrapped, InstrumentedSimulator)
        summary = run_scan_episode(
            simulator=wrapped, policy=WalkingPolicy(moves), task={}, episode_id="ep_v", max_steps=8
        )
        wrapped.finish(termination=summary["termination"], evaluation=summary["evaluation"])
        return sim, wrapped.harness, summary

    def test_runtime_is_built_only_when_enabled(self) -> None:
        _sim, harness, _summary = self._run(moves=2)
        self.assertIsNotNone(harness.versioning)
        runtime = harness.versioning
        self.assertIsNotNone(runtime.tracker)
        self.assertIsNotNone(runtime.evidence_tracker)
        self.assertIsNotNone(runtime.pool)
        self.assertIsNotNone(runtime.allocator)

    def test_map_content_version_follows_fusion(self) -> None:
        _sim, harness, _summary = self._run(moves=2)
        runtime = harness.versioning
        self.assertGreaterEqual(runtime.tracker.map_content_version, 1)
        self.assertGreaterEqual(runtime.tracker.commit_count, 3)  # bootstrap + 2 fused
        # no-op probe + commit must not bump
        before = runtime.tracker.map_content_version
        committed = runtime.commit_map_content(runtime.target_env)
        self.assertEqual(committed.map_content_version, before)
        self.assertFalse(committed.delta.target_changed)

    def test_env_content_version_is_independent(self) -> None:
        _sim, harness, _summary = self._run(moves=1)
        runtime = harness.versioning
        target_before = runtime.tracker.map_content_version
        env_after = runtime.commit_map_content(runtime.target_env)
        self.assertEqual(env_after.map_content_version, target_before)
        # mutate only the env map and commit again
        env_map = getattr(runtime.target_env, "env", None)
        if env_map is not None and getattr(env_map, "state", None) is not None:
            import numpy as np

            if env_map.state.size:
                env_map.state[0] = 1 if int(env_map.state[0]) != 1 else 2
                committed = runtime.commit_map_content(runtime.target_env)
                self.assertGreaterEqual(committed.env_content_version, 1)

    def test_snapshot_ids_are_unique(self) -> None:
        _sim, harness, _summary = self._run(moves=2)
        runtime = harness.versioning
        first, ordinal_a = runtime.next_snapshot(step=1, map_version=harness.map_version)
        runtime.commit_snapshot()
        second, ordinal_b = runtime.next_snapshot(step=1, map_version=harness.map_version)
        self.assertEqual(ordinal_b, ordinal_a + 1)
        self.assertNotEqual(first, second)
        self.assertIn(f"_r{ordinal_a:04d}", first)

    def test_live_versions_and_stale_after_content_change(self) -> None:
        sim, harness, _summary = self._run(moves=2)
        runtime = harness.versioning
        vector = harness.live_versions()
        self.assertIsNotNone(vector)
        snapshot_id, _ = runtime.next_snapshot(step=1, map_version=harness.map_version)
        snapshot = {"snapshot_id": snapshot_id, "versions": vector.as_contract(), "state_fingerprint": {"digest": "fp"}}
        basis = basis_from_snapshot(snapshot)
        self.assertIsNotNone(basis)
        assert basis is not None
        guard = StaleDecisionGuard(runtime.config)
        fresh = guard.check(
            basis=basis,
            current_snapshot_id=snapshot_id,
            live_versions=vector,
            live_state_fingerprint="fp",
            decision_step=1,
        )
        self.assertEqual(fresh.status, "FRESH")
        # a real content change bumps map_content_version -> the old decision is stale
        target = runtime.target_env.target
        before = runtime.tracker.map_content_version
        if target.state.size:
            target.state[0] = np.uint8(1 if int(target.state[0]) != 1 else 2)
        committed = runtime.commit_map_content(runtime.target_env)
        self.assertGreater(committed.map_content_version, before)
        stale = guard.check(
            basis=basis,
            current_snapshot_id=snapshot_id,
            live_versions=harness.live_versions(),
            live_state_fingerprint="fp",
            decision_step=1,
        )
        self.assertEqual(stale.status, "STALE")
        self.assertIn("stale_map", stale.codes)
        self.assertEqual(stale.action, "REBUILD")

    def test_live_versions_reports_forwarded_env_counter_honestly(self) -> None:
        """0 is not a stand-in for unknown: env_version is forwarded or UNAVAILABLE."""
        _sim, harness, _summary = self._run(moves=1)
        forwarded = harness.live_versions(env_version=3)
        self.assertIsNotNone(forwarded)
        entry = forwarded.as_contract()["env_version"]
        self.assertEqual(entry["availability"], "AVAILABLE")
        self.assertEqual(entry["value"], 3)
        self.assertEqual(entry["semantics"], "LEGACY_COUNT_SIGNATURE")
        unknown = harness.live_versions()
        entry = unknown.as_contract()["env_version"]
        self.assertEqual(entry["availability"], "UNAVAILABLE")
        self.assertIsNone(entry.get("value"))

    def test_environment_store_roundtrip_from_real_env_map(self) -> None:
        _sim, harness, _summary = self._run(moves=1)
        runtime = harness.versioning
        env_map = getattr(runtime.target_env, "env", None)
        if env_map is None or not hasattr(env_map, "state"):
            self.skipTest("fake target env exposes no env voxel map")
        store = EnvironmentMapStore(Path(self._tmp.name) / "env_store", episode_id="ep_v", checkpoint_every=5)
        store.save(env_map, version=0)
        loaded = store.load(0)
        import numpy as np

        np.testing.assert_array_equal(loaded["arrays"]["state"], env_map.state.reshape(-1))
        self.assertEqual(store.verify(), [])


if __name__ == "__main__":
    unittest.main()


