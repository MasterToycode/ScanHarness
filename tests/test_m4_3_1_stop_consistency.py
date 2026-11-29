"""M4-3.1 stop-consistency variant builder (no API, no Isaac)."""

from __future__ import annotations

import copy
import unittest

from scripts.run_m4_3_1_stop_consistency import build_variants

SNAPSHOT = {
    "metadata": {"snapshot_id": "snap_000_map0001", "map_version": 1, "decision_step": 0},
    "target_map": {
        "est_coverage": 0.3,
        "frontier_voxels": 100,
        "patches": [
            {"patch_id": f"p_{i}", "status": "under_sampled", "reliability_score": 0.4,
             "completeness_score": 0.3, "undone_fraction": 1.0}
            for i in range(6)
        ],
        "observed_regions": [
            {"region_id": f"r{i}", "status": "UNRESOLVED", "observation_count": 1,
             "observed_surface_count": 5, "done_surface_count": 0, "frontier_voxel_count": 3}
            for i in range(4)
        ],
        "unknown_regions": [
            {"region_id": f"u{i}", "status": "UNKNOWN", "observation_count": 0,
             "observed_surface_count": 0, "done_surface_count": 0, "frontier_voxel_count": 0}
            for i in range(4)
        ],
    },
    "reconstruction_evidence": {
        "completeness": {"completeness_score": {"value": 0.3, "availability": "available"}},
        "exploration": {"undone_surface_fraction": {"value": 0.9, "availability": "available"}},
    },
    "candidate_views": {
        "candidate_list": [
            {"candidate_id": "c1", "feasible": True},
            {"candidate_id": "c2", "feasible": True},
        ]
    },
    "agent_history": {"recent_decisions": [], "failed_candidates": []},
    "task_state": {"remaining_budget": 5, "budget_available": True},
    "robot_state": {"execution": {"status": "ok"}},
}


class StopConsistencyVariantTests(unittest.TestCase):
    def test_builds_six_variants_and_does_not_mutate_input(self):
        before = copy.deepcopy(SNAPSHOT)
        variants = build_variants(SNAPSHOT)
        self.assertEqual(
            sorted(variants),
            sorted([
                "coverage_gap", "quality_conflict", "unobserved_region",
                "satisfied", "blocked", "budget_exhausted",
            ]),
        )
        self.assertEqual(SNAPSHOT, before)

    def test_satisfied_has_no_unknown_regions_and_no_frontier(self):
        variants = build_variants(SNAPSHOT)
        s = variants["satisfied"]
        self.assertEqual(s["target_map"]["unknown_regions"], [])
        self.assertEqual(s["target_map"]["frontier_voxels"], 0)
        self.assertAlmostEqual(
            s["reconstruction_evidence"]["completeness"]["completeness_score"]["value"], 0.94)
        self.assertTrue(all(p["status"] == "well_observed" for p in s["target_map"]["patches"]))

    def test_blocked_marks_candidates_and_budget_zero(self):
        variants = build_variants(SNAPSHOT)
        blocked = variants["blocked"]
        self.assertTrue(all(not c["feasible"] for c in blocked["candidate_views"]["candidate_list"]))
        self.assertEqual(blocked["robot_state"]["execution"]["status"], "failed")
        exhausted = variants["budget_exhausted"]
        self.assertEqual(exhausted["task_state"]["remaining_budget"], 0)
        self.assertFalse(exhausted["task_state"]["budget_available"])

    def test_variants_contain_no_gt_keys(self):
        variants = build_variants(SNAPSHOT)
        for name, snap in variants.items():
            text = repr(snap).lower()
            for banned in ("ground_truth", "gt_mesh", "gt_coverage"):
                self.assertNotIn(banned, text, f"{name} leaked {banned}")


if __name__ == "__main__":
    unittest.main()
