"""Batch 2A M2-A/C: per-step version record and snapshot identity helpers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.versioning import (
    CommittedVersions,
    StagedDelta,
    build_step_versions,
    build_vector,
    compose_snapshot_id,
    parse_snapshot_id,
    read_step_versions,
    write_step_versions,
)


class TestSnapshotId(unittest.TestCase):
    def test_roundtrip(self) -> None:
        snapshot_id = compose_snapshot_id(
            step=3,
            map_version=12,
            map_content_version=7,
            candidate_pool_version=2,
            ordinal=5,
        )
        self.assertEqual(snapshot_id, "snap_s0003_map0012_c0007_p0002_r0005")
        self.assertEqual(
            parse_snapshot_id(snapshot_id),
            {"step": 3, "map": 12, "content": 7, "pool": 2, "ordinal": 5},
        )

    def test_rejects_other_ids(self) -> None:
        for value in ("", "snap_0001", "snap_s1_map2_c3_p4_r5", None):
            self.assertIsNone(parse_snapshot_id(value))


class TestBuildVector(unittest.TestCase):
    def test_all_values_and_semantics(self) -> None:
        vector = build_vector(
            map_version=1,
            map_content_version=2,
            env_version=3,
            env_content_version=4,
            state_version=5,
            evidence_version=6,
            candidate_pool_version=7,
        )
        self.assertEqual(
            vector.values(),
            {
                "map_version": 1,
                "map_content_version": 2,
                "env_version": 3,
                "env_content_version": 4,
                "state_version": 5,
                "evidence_version": 6,
                "candidate_pool_version": 7,
            },
        )
        contract = vector.as_contract()
        self.assertEqual(contract["map_version"]["semantics"], "ACCEPTED_OBSERVATION_COUNT")
        self.assertEqual(contract["map_content_version"]["semantics"], "CONTENT_VERSION")
        self.assertEqual(contract["env_version"]["semantics"], "LEGACY_COUNT_SIGNATURE")
        self.assertEqual(contract["state_version"]["semantics"], "CALL_COUNT")
        self.assertEqual(contract["evidence_version"]["semantics"], "EVIDENCE_STATE_VERSION")
        self.assertEqual(contract["candidate_pool_version"]["semantics"], "POOL_SIGNATURE_VERSION")
        self.assertFalse(vector.any_unavailable())

    def test_unavailable_evidence_and_pool(self) -> None:
        vector = build_vector(
            map_version=1,
            map_content_version=2,
            env_version=3,
            env_content_version=4,
            state_version=5,
            evidence_version=None,
            candidate_pool_version=7,
            pool_available=False,
        )
        self.assertTrue(vector.any_unavailable())
        self.assertIsNone(vector.evidence_version.value)
        self.assertEqual(vector.evidence_version.availability, "UNAVAILABLE")
        self.assertEqual(vector.candidate_pool_version.availability, "UNAVAILABLE")


class TestStepVersions(unittest.TestCase):
    def _payload(self, step: int = 3) -> dict:
        vector = build_vector(
            map_version=3,
            map_content_version=2,
            env_version=1,
            env_content_version=1,
            state_version=3,
            evidence_version=2,
            candidate_pool_version=1,
        )
        committed = CommittedVersions(
            map_content_version=2,
            env_content_version=1,
            delta=StagedDelta(target_changed=True, env_changed=False, target_counts={"state": 4}, indices_available=False),
        )
        return build_step_versions(
            episode_id="ep1",
            run_id="run1",
            step=step,
            snapshot_id=compose_snapshot_id(
                step=step, map_version=3, map_content_version=2, candidate_pool_version=1, ordinal=step
            ),
            ordinal=step,
            versions=vector,
            committed=committed,
            state_fingerprint={"status": "AVAILABLE", "digest": "abc"},
            freshness={"status": "FRESH", "method": "BUILD_TIME"},
            evidence={"version": 2, "signature": "sig"},
            candidate_pool={"candidate_pool_version": 1, "closure_status": "CLOSED"},
            environment={"env_version": 1, "content_version": 1},
            stale={"status": "FRESH"},
        )

    def test_payload_shape(self) -> None:
        payload = self._payload()
        self.assertEqual(payload["schema_version"], "m4-3.2.b2a.step_versions.1")
        self.assertEqual(payload["snapshot_id"], "snap_s0003_map0003_c0002_p0001_r0003")
        self.assertFalse(payload["any_unavailable"])
        self.assertEqual(set(payload["versions_available"].values()), {"AVAILABLE"})
        self.assertEqual(payload["map_delta"]["map_content_version"], 2)
        self.assertFalse(payload["map_delta"]["delta"]["indices_available"])
        self.assertEqual(payload["state_fingerprint"]["digest"], "abc")
        self.assertIn("written_utc", payload)

    def test_write_is_atomic_and_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_step_versions(Path(tmp), self._payload(4))
            self.assertEqual(path.name, "versions_step_0004.json")
            self.assertTrue(path.exists())
            self.assertFalse(path.with_suffix(".json.tmp").exists())
            loaded = read_step_versions(path)
            self.assertEqual(loaded["step"], 4)
            json.dumps(loaded)


if __name__ == "__main__":
    unittest.main()
