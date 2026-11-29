"""Targeted tests for the coarse-to-fine stage policy (no Isaac, no API)."""

from __future__ import annotations

import unittest

from agent_harness.coarse_to_fine_policy import CoarseToFineConfig, CoarseToFinePolicy


def _candidate(candidate_id: str, gain: float, regions: tuple[str, ...] = (), feasible: bool = True):
    return {
        "candidate_id": candidate_id,
        "motion_feasibility": {"feasible": feasible},
        "expected_information_gain": {"surface": gain, "total": gain + 10.0},
        "target_region_ids": list(regions),
    }


def _snapshot(step: int, *, candidates=None, observed_regions=0, bands=("x3",)) -> dict:
    rows = []
    sectors = ("zp", "yp", "yn", "yp_zp", "yn_zp", "zp_yp", "zn_yp", "zn_yn")
    for band in bands:
        for sector in sectors:
            rows.append(
                {
                    "region_id": f"fus_{band}_{sector}",
                    "status": "OBSERVED" if len(rows) < observed_regions else "UNKNOWN",
                    "observed_surface_count": 10 if len(rows) < observed_regions else 0,
                    "frontier_voxel_count": 0,
                    "done_surface_count": 0,
                    "bounds_lo": [-0.1, -0.1, -0.1],
                    "bounds_hi": [0.1, 0.1, 0.1],
                }
            )
    return {
        "metadata": {
            "snapshot_id": f"snap_{step:03d}",
            "map_version": step,
            "evidence_version": step,
            "decision_step": step,
            "region_index": rows,
        },
        "candidate_views": {
            "candidate_list": list(candidates or []),
            "total_candidates": len(candidates or []),
        },
    }


class _RecordingInner:
    name = "inner"

    def __init__(self) -> None:
        self.calls = 0

    def decide(self, snapshot):
        self.calls += 1
        return ("inner", snapshot.get("metadata", {}).get("scan_stage"))


class TestCoarseToFinePolicy(unittest.TestCase):
    def test_coarse_stage_never_calls_inner(self):
        inner = _RecordingInner()
        policy = CoarseToFinePolicy(
            inner,
            config=CoarseToFineConfig(
                min_coarse_captures=3,
                min_coarse_regions=2,
                min_coarse_bands=1,
                max_coarse_steps=8,
            ),
        )
        snapshot = _snapshot(
            0,
            candidates=[_candidate("c0", 100.0), _candidate("c1", 50.0)],
            observed_regions=2,
        )
        for step in range(3):
            decision = policy.decide(snapshot)
            self.assertEqual(decision.action.kind.value, "SELECT_VIEW")
            self.assertFalse(str(decision.decision_id).startswith("inner"))
        self.assertEqual(inner.calls, 0)
        self.assertEqual(policy.stage, "COARSE")

    def test_switches_after_coarse_evidence_and_tags_stage(self):
        inner = _RecordingInner()
        policy = CoarseToFinePolicy(
            inner,
            config=CoarseToFineConfig(
                min_coarse_captures=2,
                min_coarse_regions=2,
                min_coarse_bands=1,
                max_coarse_steps=8,
            ),
        )
        snapshot = _snapshot(
            0,
            candidates=[_candidate("c0", 100.0)],
            observed_regions=5,
            bands=("x3",),
        )
        policy.decide(snapshot)
        policy.decide(snapshot)
        result = policy.decide(snapshot)
        self.assertEqual(result, ("inner", "FINE"))
        self.assertEqual(policy.stage, "FINE")
        self.assertEqual(inner.calls, 1)

    def test_novel_region_candidate_wins_over_higher_gain_repeat(self):
        inner = _RecordingInner()
        policy = CoarseToFinePolicy(inner, config=CoarseToFineConfig(min_coarse_captures=10))
        first = _snapshot(
            0,
            candidates=[
                _candidate("repeat", 999.0, regions=("fus_x3_zp",)),
                _candidate("novel", 1.0, regions=("fus_x4_zn",)),
            ],
        )
        policy.decide(first)
        chosen = policy.decide(
            _snapshot(
                1,
                candidates=[
                    _candidate("repeat2", 999.0, regions=("fus_x3_zp",)),
                    _candidate("novel2", 1.0, regions=("fus_x4_zn",)),
                ],
            )
        )
        self.assertEqual(chosen.action.candidate_id, "novel2")

    def test_no_feasible_candidate_switches_to_inner(self):
        inner = _RecordingInner()
        policy = CoarseToFinePolicy(inner)
        result = policy.decide(
            _snapshot(0, candidates=[_candidate("bad", 1.0, feasible=False)])
        )
        self.assertEqual(result, ("inner", "FINE"))
        self.assertEqual(policy.stage, "FINE")

    def test_budget_only_readiness_does_not_expand(self):
        policy = CoarseToFinePolicy(
            _RecordingInner(),
            config=CoarseToFineConfig(min_fine_steps_before_expand=1),
        )
        policy._fine_decisions = 2
        snapshot = {
            "metadata": {
                "coarse_readiness": {
                    "ready": False,
                    "reasons": ["coarse_budget_exhausted:14/12"],
                },
                "region_coverage_fraction": 0.5,
            }
        }
        self.assertFalse(policy._maybe_expand(snapshot))
        self.assertEqual(policy._expansions, 0)

    def test_structural_readiness_reason_still_expands(self):
        policy = CoarseToFinePolicy(
            _RecordingInner(),
            config=CoarseToFineConfig(min_fine_steps_before_expand=1),
        )
        policy._fine_decisions = 2
        snapshot = {
            "metadata": {
                "coarse_readiness": {
                    "ready": False,
                    "reasons": ["high_value_unobserved:7"],
                },
                "region_coverage_fraction": 0.5,
            }
        }
        self.assertTrue(policy._maybe_expand(snapshot))
        self.assertEqual(policy._expansions, 1)

    def test_extent_growth_alone_does_not_expand(self):
        """Extent growth is discovery, not missing structure.

        Measured 2026-11-27 on m5_reach_fix24: the object measuring larger
        (1.515 -> 1.738 m) flipped readiness to False via ``extent_unstable``
        and cost ~3 decisions in a COARSE re-entry that changed nothing.
        """

        policy = CoarseToFinePolicy(
            _RecordingInner(),
            config=CoarseToFineConfig(min_fine_steps_before_expand=1),
        )
        policy._fine_decisions = 2
        snapshot = {
            "metadata": {
                "coarse_readiness": {
                    "ready": False,
                    "reasons": ["extent_unstable:0.853/0.900"],
                },
                "region_coverage_fraction": 0.5,
            }
        }
        self.assertFalse(policy._maybe_expand(snapshot))
        self.assertEqual(policy._expansions, 0)

    def test_extent_growth_plus_structural_reason_still_expands(self):
        policy = CoarseToFinePolicy(
            _RecordingInner(),
            config=CoarseToFineConfig(min_fine_steps_before_expand=1),
        )
        policy._fine_decisions = 2
        snapshot = {
            "metadata": {
                "coarse_readiness": {
                    "ready": False,
                    "reasons": ["extent_unstable:0.853/0.900", "high_value_unobserved:7"],
                },
                "region_coverage_fraction": 0.5,
            }
        }
        self.assertTrue(policy._maybe_expand(snapshot))
        self.assertEqual(policy._expansions, 1)


class TestRegionProbes(unittest.TestCase):
    def test_unknown_belly_gets_downward_probe(self):
        from agent_harness.scan_loop_v2 import AgentScanLoopV2

        rows = [
            {
                "region_id": "fus_x3_zp",
                "status": "OBSERVED",
                "observed_surface_count": 50,
                "frontier_voxel_count": 0,
                "bounds_lo": [-0.3, -0.2, 0.0],
                "bounds_hi": [0.3, 0.2, 0.3],
            },
            {
                "region_id": "fus_x3_zn",
                "status": "UNKNOWN",
                "observed_surface_count": 0,
                "frontier_voxel_count": 120,
                "bounds_lo": [-0.3, -0.2, -0.3],
                "bounds_hi": [0.3, 0.2, 0.0],
            },
        ]
        probes = AgentScanLoopV2._region_probes(None, rows)
        self.assertEqual(len(probes), 1)
        self.assertEqual(probes[0].region_id, "fus_x3_zn")
        self.assertEqual(probes[0].directions, ((0.0, 0.0, -1.0),))
        self.assertAlmostEqual(probes[0].point_world[2], -0.15)

    def test_observed_fully_resolved_regions_are_skipped(self):
        from agent_harness.scan_loop_v2 import AgentScanLoopV2

        rows = [
            {
                "region_id": "fus_x3_zp",
                "status": "OBSERVED",
                "observed_surface_count": 50,
                "frontier_voxel_count": 0,
                "bounds_lo": [-0.3, -0.2, 0.0],
                "bounds_hi": [0.3, 0.2, 0.3],
            }
        ]
        self.assertEqual(AgentScanLoopV2._region_probes(None, rows), ())


if __name__ == "__main__":
    unittest.main()
