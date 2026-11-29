"""Batch 2A M2-C: three candidate identities, immutable revisions, pool versions."""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field

import numpy as np

from agent_harness.versioning import (
    PoolRevisionManager,
    VersioningConfig,
    geometry_hash,
    logical_target_key,
    payload_signature,
    pool_signature,
)


@dataclass
class StubCandidate:
    candidate_id: str
    camera_pose_world_optical: tuple = field(default_factory=lambda: tuple(tuple(x) for x in np.eye(4)))
    target_point_world: tuple = (1.0, 0.0, 1.0)
    target_patch_ids: tuple = ("p_0_0_0",)
    target_frontier_ids: tuple = ()
    target_region_ids: tuple = ()
    predicted_surface_gain: float = 10.0
    predicted_free_unknown_gain: float = 1.0
    predicted_total_gain: float = 11.0
    feasible: bool | None = True
    motion_cost: float = 1.5
    standoff_m: float = 0.5
    path_length_m: float = 2.0
    standoff_delta_m: float = 0.0


def _pose(x: float = 0.0) -> tuple:
    matrix = np.eye(4)
    matrix[0, 3] = x
    return tuple(tuple(float(v) for v in row) for row in matrix)


class TestCandidateIdentities(unittest.TestCase):
    def test_geometry_ignores_gains(self) -> None:
        a = StubCandidate("c1")
        b = StubCandidate("c1", predicted_surface_gain=99.0, predicted_total_gain=100.0, feasible=False)
        self.assertEqual(geometry_hash(a), geometry_hash(b))
        self.assertNotEqual(payload_signature(a), payload_signature(b))

    def test_geometry_changes_with_pose(self) -> None:
        self.assertNotEqual(geometry_hash(StubCandidate("c1")), geometry_hash(StubCandidate("c1", camera_pose_world_optical=_pose(1.0))))

    def test_logical_key_ignores_pose(self) -> None:
        a = StubCandidate("c1")
        b = StubCandidate("c1", camera_pose_world_optical=_pose(2.0))
        self.assertEqual(logical_target_key(a), logical_target_key(b))

    def test_pool_signature_is_order_and_duplicate_insensitive(self) -> None:
        a = StubCandidate("c1")
        b = StubCandidate("c2")
        self.assertEqual(pool_signature([a, b]), pool_signature([b, a]))


class TestPoolRevisionManager(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = PoolRevisionManager(VersioningConfig(enabled=True), episode_id="ep")

    def test_first_commit_is_version_one(self) -> None:
        result = self.manager.commit([StubCandidate("c1"), StubCandidate("c2")])
        self.assertTrue(result.changed)
        self.assertEqual(result.version, 1)
        self.assertEqual(result.revisions, {"c1": 1, "c2": 1})
        self.assertEqual(result.added_ids, ("c1", "c2"))

    def test_same_pool_does_not_bump(self) -> None:
        self.manager.commit([StubCandidate("c1")])
        second = self.manager.commit([StubCandidate("c1")])
        self.assertFalse(second.changed)
        self.assertEqual(second.version, 1)
        self.assertEqual(second.revisions, {"c1": 1})

    def test_gain_change_bumps_version_not_revision(self) -> None:
        self.manager.commit([StubCandidate("c1")])
        result = self.manager.commit([StubCandidate("c1", predicted_surface_gain=50.0)])
        self.assertTrue(result.changed)
        self.assertEqual(result.version, 2)
        self.assertEqual(result.revisions, {"c1": 1})
        self.assertEqual(result.superseded, ())

    def test_pose_change_supersedes_revision(self) -> None:
        self.manager.commit([StubCandidate("c1")])
        result = self.manager.commit([StubCandidate("c1", camera_pose_world_optical=_pose(1.0))])
        self.assertEqual(result.version, 2)
        self.assertEqual(result.revisions, {"c1": 2})
        self.assertEqual(result.superseded, ("c1",))
        # history is immutable: revision 1 geometry is still known
        self.assertEqual(self.manager.revision("c1"), 2)

    def test_retired_ids(self) -> None:
        self.manager.commit([StubCandidate("c1"), StubCandidate("c2")])
        result = self.manager.commit([StubCandidate("c1")])
        self.assertEqual(result.retired_ids, ("c2",))

    def test_same_id_new_logical_target_is_collision(self) -> None:
        self.manager.commit([StubCandidate("c1", target_patch_ids=("p_0_0_0",))])
        result = self.manager.commit([StubCandidate("c1", target_patch_ids=("p_9_9_9",))])
        self.assertEqual(result.collisions, ("c1",))
        self.assertEqual(result.availability, "DEGRADED")
        self.assertNotIn("c1", [identity.candidate_id for identity in result.identities])
        # a collision may not rewrite history: geometry revision stays pinned
        self.assertEqual(self.manager.revision("c1"), 1)
        self.assertEqual(result.superseded, ())

    def test_reference_set_closed_and_broken(self) -> None:
        self.manager.commit([StubCandidate("c1"), StubCandidate("c2")])
        closed = self.manager.reference_set(["c1"])
        self.assertEqual(closed["closure_status"], "CLOSED")
        self.assertEqual(closed["candidate_pool_version"], 1)
        self.assertEqual(closed["candidate_revisions"], {"c1": 1})
        broken = self.manager.reference_set(["c1", "nope"])
        self.assertEqual(broken["closure_status"], "BROKEN")

    def test_entry_snapshot(self) -> None:
        self.manager.commit([StubCandidate("c1")])
        entry = self.manager.entry()
        self.assertEqual(entry.value, 1)
        self.assertEqual(entry.semantics, "POOL_SIGNATURE_VERSION")
        snap = self.manager.snapshot()
        self.assertEqual(snap["pool_version"], 1)
        self.assertEqual(snap["active_ids"], ["c1"])


if __name__ == "__main__":
    unittest.main()
