"""M4-2.2A integration: the live loop records every step and verifies it.

This test drives the *real* ``AgentScanLoopV2`` against the existing fake
simulator from ``tests.test_m3_2_2_loop`` with recording enabled, then checks:

* one directory per loop step with the expected A–F artefacts,
* server-side ids (episode tag + step + attempt) instead of policy-chosen ids,
* episode-scoped versioned map store (checkpoints + deltas),
* the content-level integrity report (COMPLETE, zero errors),
* no ground truth anywhere in the recorded tree.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.decisions import DecisionValidator
from agent_harness.policies_v2 import GreedySnapshotPolicy, MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.world.session import ScanSession

from tests.test_m3_2_2_loop import FakeMotionBackend, StubViewpointManager, _WorldCase
from agent_harness.executor import DecisionExecutor


class RecordingLoopTests(_WorldCase):
    """Test A/B/C: ids, episode isolation, version chain, integrity."""

    def _recorded_loop(self, *, steps: int = 2, episode_id: str = "ep_test"):
        # The wrapper (and therefore the harness) owns the episode id; the
        # session must use the same one so recording and session agree.
        root = self.root / "episode"
        session = ScanSession(root, episode_id=episode_id, run_id="run_rec")
        guard = StopGuard(StopGuardConfig())
        backend = FakeMotionBackend(simulator=self.sim)
        executor = DecisionExecutor(backend, decision_log_dir=root / "decisions", stop_guard=guard)
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=MockVLMPolicy(),
            viewpoint_manager=StubViewpointManager(),
            executor=executor,
            stop_guard=guard,
            world_model=lambda sim: self._world(),
            snapshot_builder=self._builder(),
            session=session,
            validator_factory=DecisionValidator,
            fallback_policy=GreedySnapshotPolicy(),
            config=LoopConfigV2(
                max_steps=steps,
                record_steps=True,
                integrity_check=True,
                recording_checkpoint_every=2,
            ),
            log=lambda *_: None,
        )
        result = loop.run("recording integration")
        recorded = Path(result.recording_dir) if result.recording_dir else root
        return session, recorded, result

    def _builder(self):
        from agent_harness.world.snapshot import SnapshotBuilder

        return SnapshotBuilder(
            "ep_test",
            "run_rec",
            max_patches=12,
            max_frontiers=8,
            max_candidates=8,
            max_history=4,
        )

    def test_steps_are_recorded_with_server_ids(self) -> None:
        session, root, result = self._recorded_loop(steps=2)
        self.assertTrue(root.is_dir(), root)
        self.assertGreaterEqual(len(result.steps), 1)
        step_dirs = sorted((root / "steps").glob("step_*"))
        self.assertEqual(len(step_dirs), len(result.steps))
        for step_dir in step_dirs:
            index = json.loads((step_dir / "step.json").read_text(encoding="utf-8"))
            self.assertEqual(index["episode_id"], "ep_test")
            self.assertEqual(index["schema_version"], "m4-2.2a.step-record.1")
            self.assertTrue(index["ids"]["decision_ids"])
            self.assertTrue(index["ids"]["snapshot"])
            decision_id = index["ids"]["decision_ids"][0]
            self.assertTrue(decision_id.startswith("dec_"), decision_id)
            self.assertIn("_s0", decision_id)
            self.assertTrue((step_dir / "sensor" / "observation.npz").is_file())
            self.assertTrue((step_dir / "decisions").is_dir())

    def test_integrity_report_is_complete(self) -> None:
        session, root, result = self._recorded_loop(steps=2)
        report_path = root / "session_integrity_report.json"
        self.assertTrue(report_path.is_file())
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "COMPLETE", report.get("issues"))
        self.assertEqual(result.integrity["status"], "COMPLETE")

    def test_episode_map_store_versions(self) -> None:
        session, root, result = self._recorded_loop(steps=2)
        maps = root / "maps"
        self.assertTrue(maps.is_dir())
        index_file = next(maps.rglob("index.json"), None)
        self.assertIsNotNone(index_file, "map store index missing")
        index = json.loads(index_file.read_text(encoding="utf-8"))
        records = index.get("records") or index.get("versions") or []
        self.assertTrue(records, index)
        versions = {int(r["version"]) for r in records if r.get("kind") in ("target", None)}
        self.assertTrue(versions)

    def test_recorded_tree_has_no_ground_truth(self) -> None:
        session, root, result = self._recorded_loop(steps=1)
        hits = []
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".txt"):
                text = path.read_text(encoding="utf-8", errors="ignore")
                if "ground_truth" in text or '"gt_' in text:
                    hits.append(path.relative_to(root).as_posix())
        self.assertEqual(hits, [], f"ground truth leaked into recording: {hits}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
