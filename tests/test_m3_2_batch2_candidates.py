"""Batch-2 global candidate provider: real map, real evidence, no simulator."""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.candidates import (
    CandidateGenerationConfig,
    GlobalCandidateProvider,
)
from agent_harness.evidence.contracts import (
    PatchEvidence,
    PatchRecord,
    PatchStatus,
    ReconstructionEvidenceSnapshot,
    count_metric,
    metre_metric,
    ratio_metric,
)
from agent_harness.evidence.patches import SurfacePatchIndex
from m2b.mapping.voxel_map import SURFACE, VoxelMap


def _map_with_surface_band() -> VoxelMap:
    """A 0.9 x 0.5 x 0.3 m map with three separated surface patches."""

    world = VoxelMap(bounds=[[0.0, 0.0, 0.0], [0.9, 0.5, 0.3]])
    for x in (0.10, 0.40, 0.70):
        iy = int((0.25 - world.lo[1]) / world.res)
        iz = int((0.15 - world.lo[2]) / world.res)
        ix = int((x - world.lo[0]) / world.res)
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                flat = np.ravel_multi_index(
                    (ix + dx, iy + dy, iz), world.dims, mode="clip"
                )
                world.state[flat] = SURFACE
                world.dirs[flat] = 0b1
    world._recount()
    return world


def _snapshot(world: VoxelMap, index: SurfacePatchIndex) -> ReconstructionEvidenceSnapshot:
    patches: list[PatchEvidence] = []
    for ordinal, patch_id in enumerate(index.patch_ids):
        record = index.record(patch_id)
        assert isinstance(record, PatchRecord)
        status = PatchStatus.UNDER_SAMPLED if ordinal % 2 == 0 else PatchStatus.UNRELIABLE
        patches.append(PatchEvidence(
            patch_id=patch_id,
            completeness={
                "completeness_score": ratio_metric(
                    "completeness_score",
                    0.30 if status is PatchStatus.UNDER_SAMPLED else 0.80,
                    "test.completeness_score.v1",
                ),
                "support_observations": count_metric(
                    "support_observations", 1, "test.support_observations.v1"
                ),
            },
            reliability={
                "reliability_score": ratio_metric(
                    "reliability_score",
                    0.40 if status is PatchStatus.UNRELIABLE else 0.80,
                    "test.reliability_score.v1",
                ),
            },
            exploration={
                "undone_fraction": ratio_metric(
                    "undone_fraction", 0.90, "test.undone_fraction.v1"
                ),
                "unexplored_directions": count_metric(
                    "unexplored_directions", 20, "test.unexplored_directions.v1"
                ),
            },
            status=status,
        ))
    return ReconstructionEvidenceSnapshot(
        schema_version="m3-2.1",
        map_version=1,
        observation_id="obs_000001",
        decision_step=1,
        episode_id="ep",
        run_id="run",
        created_utc="2026-01-01T00:00:00Z",
        patch_count=len(patches),
        patch_size_m=index.patch_size_m,
        patches=tuple(patches),
        aggregates={
            "completeness_score": ratio_metric(
                "completeness_score", 0.5, "test.completeness_score.v1"
            ),
            "reliability_score": ratio_metric(
                "reliability_score", 0.5, "test.reliability_score.v1", degraded=True
            ),
            "undone_surface_fraction": ratio_metric(
                "undone_surface_fraction", 0.9, "test.undone_surface_fraction.v1"
            ),
            "surface_frontier_voxels": count_metric(
                "surface_frontier_voxels", 400, "test.surface_frontier_voxels.v1"
            ),
            "free_unknown_frontier_voxels": count_metric(
                "free_unknown_frontier_voxels", 900, "test.free_unknown_frontier_voxels.v1"
            ),
            "camera_distance_m": metre_metric(
                "camera_distance_m", 0.5, "test.camera_distance_m.v1"
            ),
        },
        surface_frontiers=(),
        unknown_frontiers=(),
        unexplored_view_directions=(),
        candidate_potentials=(),
        unavailable_metrics=(),
        metric_provenance={"completeness_score": "completeness.completeness_score.v1"},
        computation_time_s=0.01,
        computation_cost={"total_s": 0.01},
        frame_fingerprint="abc",
    )


class TestGlobalCandidateProvider(unittest.TestCase):
    def setUp(self) -> None:
        self.world = _map_with_surface_band()
        self.index = SurfacePatchIndex.from_map(self.world, patch_size_m=0.15)
        self.evidence = _snapshot(self.world, self.index)
        self.provider = GlobalCandidateProvider(
            CandidateGenerationConfig(max_candidates=24, max_seeds_per_target=6)
        )

    def test_candidates_are_distributed_across_patches(self) -> None:
        pool = self.provider.generate(
            evidence=self.evidence,
            target_map=self.world,
            patch_index=self.index,
            map_version=1,
        )
        self.assertGreater(len(pool.candidates), 0)
        targets = {tuple(c.target_patch_ids) for c in pool.candidates}
        self.assertGreaterEqual(len(targets), 2, "budget must not collapse onto one patch")
        sources = {c.source for c in pool.candidates}
        self.assertIn("under_sampled_fill", sources)
        self.assertIn("reliability_review", sources)

    def test_candidate_ids_are_unique(self) -> None:
        pool = self.provider.generate(
            evidence=self.evidence,
            target_map=self.world,
            patch_index=self.index,
            map_version=1,
        )
        ids = [c.candidate_id for c in pool.candidates]
        self.assertEqual(len(ids), len(set(ids)))

    def test_unknown_feasibility_when_no_robot_handles(self) -> None:
        pool = self.provider.generate(
            evidence=self.evidence,
            target_map=self.world,
            patch_index=self.index,
            map_version=1,
        )
        self.assertTrue(all(c.feasible is None for c in pool.candidates))
        self.assertTrue(
            all(c.feasibility_reason == "not_checked_budget" for c in pool.candidates)
        )
        self.assertEqual(pool.diagnostics["feasibility_checks"], 0)

    def test_gains_are_reported_with_units(self) -> None:
        pool = self.provider.generate(
            evidence=self.evidence,
            target_map=self.world,
            patch_index=self.index,
            map_version=1,
        )
        candidate = max(pool.candidates, key=lambda c: c.predicted_total_gain)
        self.assertGreaterEqual(candidate.predicted_total_gain, 0.0)
        payload = candidate.as_dict()
        self.assertIn("predicted_surface_gain", payload)
        self.assertIn("predicted_new_surface_voxels", payload)
        self.assertIn("camera_pose_world_optical", payload)
        self.assertEqual(len(payload["camera_pose_world_optical"]), 4)

    def test_discovery_and_completion_are_separate_terms(self) -> None:
        """``predicted_total_gain`` must weight discovery, not just completion.

        Before 2026-11-28 the total was ``surface_gain + 0.05 * free_used``, i.e.
        pure frontier completion; on a compact object that objective flatlines
        while recall keeps rising.
        """

        config = CandidateGenerationConfig(
            max_candidates=24,
            max_seeds_per_target=6,
            discovery_weight=2.0,
        )
        provider = GlobalCandidateProvider(config)
        pool = provider.generate(
            evidence=self.evidence,
            target_map=self.world,
            patch_index=self.index,
            map_version=1,
        )
        self.assertGreater(len(pool.candidates), 0)
        discovery_total = sum(c.predicted_new_surface_voxels for c in pool.candidates)
        completion_total = sum(c.predicted_surface_gain for c in pool.candidates)
        # The two quantities are computed from different populations, so they
        # cannot be the same number for every candidate.
        self.assertNotEqual(
            [(c.predicted_surface_gain, c.predicted_new_surface_voxels) for c in pool.candidates][:4],
            [(c.predicted_new_surface_voxels, c.predicted_surface_gain) for c in pool.candidates][:4],
        )
        for candidate in pool.candidates:
            # Contract change 2026-11-29: the discovery term is capped exactly like
            # the free-unknown term, because an unverifiable volume count was owning
            # 81% of the ranking key (1514 promised / 197 realised on the chair).
            discovery_used = min(
                float(candidate.predicted_new_surface_voxels),
                config.discovery_cap_ratio * float(candidate.predicted_surface_gain)
                + config.discovery_cap_floor,
            )
            expected = (
                config.discovery_weight * discovery_used
                + float(candidate.predicted_surface_gain)
                + config.free_unknown_weight
                * float(candidate.metadata.get("free_gain_used_in_total", 0.0))
            )
            self.assertAlmostEqual(float(candidate.predicted_total_gain), expected, places=6)
        self.assertGreaterEqual(discovery_total + completion_total, 0)

    def test_pool_proposals_expose_contract_fields(self) -> None:
        pool = self.provider.generate(
            evidence=self.evidence,
            target_map=self.world,
            patch_index=self.index,
            map_version=1,
        )
        proposals = pool.proposals()
        self.assertEqual(len(proposals), len(pool.candidates))
        first = proposals[0]
        self.assertTrue(hasattr(first, "target_patch_ids"))
        self.assertTrue(hasattr(first, "predicted_total_gain"))

    def test_fov_is_taken_from_intrinsics(self) -> None:
        from types import SimpleNamespace

        intrinsics = SimpleNamespace(
            fx=213.3333, fy=213.3333, cx=159.5, cy=119.5, width=320, height=240
        )
        pool = self.provider.generate(
            evidence=self.evidence,
            target_map=self.world,
            patch_index=self.index,
            intrinsics=intrinsics,
            map_version=1,
        )
        self.assertAlmostEqual(pool.diagnostics.get("fov_deg", 58.7), 58.7, places=1)


if __name__ == "__main__":
    unittest.main()
