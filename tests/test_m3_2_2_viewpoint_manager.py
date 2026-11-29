"""M3-2.2 Test B2: the real GlobalViewpointManager contract.

The live loop tests use a stub manager; this file exercises the real
``GlobalCandidateProvider`` path (candidate generation, region tagging, expand
de-duplication) without Isaac.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from tests.test_m3_2_2_loop import _WorldCase  # noqa: F401  (reused fixture)


class TestViewpointManagerContract(_WorldCase):
    """The manager must build candidates from evidence, never from GT."""

    def _manager(self, *, limit: int = 16, expand_limit: int = 32):
        from agent_harness.viewpoint_manager import GlobalViewpointManager

        return GlobalViewpointManager(limit=limit, expand_limit=expand_limit)

    def test_generate_returns_typed_candidates(self) -> None:
        manager = self._manager()
        pool = manager.generate(
            evidence=self.evidence,
            target_map=self.harness.belief.target_map,
            map_version=int(self.harness.map_version),
        )
        self.assertGreaterEqual(len(pool.candidates), 1)
        self.assertEqual(len(pool.candidates), len(pool.as_dict()["candidate_list"]))
        first = pool.candidates[0]
        self.assertIsInstance(first.target_region_ids, tuple)
        self.assertIn(
            first.collision_status,
            {"path_and_ik_feasible", "rejected", "not_checked"},
        )
        payload = pool.as_dict()
        self.assertNotIn("ground_truth", json.dumps(payload))
        self.assertTrue(all("gt_" not in key for key in payload))

    def test_region_lookup_tags_candidates(self) -> None:
        manager = self._manager()
        first = manager.generate(
            evidence=self.evidence,
            target_map=self.harness.belief.target_map,
            map_version=int(self.harness.map_version),
        )
        tagged_patch = next(
            (pid for c in first.candidates for pid in c.target_patch_ids),
            None,
        )
        if tagged_patch is None:
            self.skipTest("no candidate targets a patch on this synthetic frame")
        pool = manager.generate(
            evidence=self.evidence,
            target_map=self.harness.belief.target_map,
            region_ids={"region_test": (tagged_patch,)},
            map_version=int(self.harness.map_version),
        )
        tagged = [c for c in pool.candidates if "region_test" in c.target_region_ids]
        self.assertTrue(tagged, "region lookup did not tag any candidate")

    def test_expand_is_a_superset(self) -> None:
        manager = self._manager()
        base = manager.generate(
            evidence=self.evidence,
            target_map=self.harness.belief.target_map,
            map_version=int(self.harness.map_version),
        )
        widened = manager.expand(
            base=base,
            evidence=self.evidence,
            target_map=self.harness.belief.target_map,
            target_patch_ids=tuple(p.patch_id for p in self.evidence.patches[:2]),
            map_version=int(self.harness.map_version),
        )
        ids = {c.candidate_id for c in widened.candidates}
        for candidate in base.candidates:
            self.assertIn(candidate.candidate_id, ids)
        self.assertGreaterEqual(len(widened.candidates), len(base.candidates))

    def test_world_state_is_untouched_by_generation(self) -> None:
        manager = self._manager()
        before = int(self.harness.map_version)
        manager.generate(
            evidence=self.evidence,
            target_map=self.harness.belief.target_map,
            map_version=before,
        )
        self.assertEqual(int(self.harness.map_version), before)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
