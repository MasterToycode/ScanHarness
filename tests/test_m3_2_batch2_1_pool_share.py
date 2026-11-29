"""Batch 2.1: the legacy-pool share must be an exact, auditable budget split.

These tests pin the ablation semantics that the A/B/C/D study relies on:

* ``pool_share == 0`` disables the legacy M2-B4 pool *entirely* (no single-seed
  floor hidden behind ``max(1, share)``) and does not even call the pool;
* the remaining budget is filled with evidence-geometry seeds;
* when the pool returns fewer seeds than requested, the split shrinks instead
  of fabricating seeds, and ``pool_share_effective`` reports the truth;
* every candidate carries its provenance so downstream analysis can attribute
  selections to "legacy_pool" vs "evidence_geometry".
"""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from agent_harness.candidates import (
    CandidateGenerationConfig,
    GlobalCandidateProvider,
    _Seed,
)
from agent_harness.evidence.patches import SurfacePatchIndex
from rgbd_recon.transforms import Transform
from tests.test_m3_2_batch2_candidates import _map_with_surface_band, _snapshot


def _pose(index: int) -> tuple[Transform, Transform]:
    """A mirrored camera/base pose pair, one metre apart, one per seed."""

    angle = 2.0 * np.pi * (index % 8) / 8.0
    radius = 1.2
    x = radius * float(np.cos(angle))
    y = radius * float(np.sin(angle))
    camera = Transform.from_translation(
        (x, y, 0.55), from_frame="camera_optical", to_frame="world"
    )
    base = Transform.from_translation((x, y, 0.30), from_frame="mobile_base", to_frame="world")
    return camera, base


def _fake_pool(count: int) -> list[_Seed]:
    seeds: list[_Seed] = []
    for index in range(count):
        camera, base = _pose(index)
        seeds.append(
            _Seed(
                candidate_id=f"gc_pool_fake_{index:03d}",
                source="frontier_expand",
                camera_pose=camera,
                base_pose=base,
                target_point_world=(0.0, 0.0, 0.15),
                target_patch_ids=(),
                target_frontier_ids=(),
                standoff_m=0.55,
                metadata={"provider": "legacy_view_pool", "provenance": "legacy_pool"},
            )
        )
    return seeds


class TestPoolShareAblation(unittest.TestCase):
    def setUp(self) -> None:
        self.world = _map_with_surface_band()
        self.index = SurfacePatchIndex.from_map(self.world, patch_size_m=0.15)
        self.evidence = _snapshot(self.world, self.index)

    def _generate(self, *, share: float, pool: list[_Seed], limit: int = 24, use_pool: bool = True):
        provider = GlobalCandidateProvider(
            CandidateGenerationConfig(
                max_candidates=limit,
                max_seeds_per_target=6,
                use_legacy_view_pool=use_pool,
                pool_share=share,
            )
        )
        with mock.patch.object(provider, "_legacy_pool_seeds", return_value=pool):
            return provider.generate(
                evidence=self.evidence,
                target_map=self.world,
                patch_index=self.index,
                map_version=1,
            )

    def test_zero_share_disables_the_pool_entirely(self) -> None:
        with mock.patch.object(
            GlobalCandidateProvider,
            "_legacy_pool_seeds",
            side_effect=AssertionError("the legacy pool must not be called at share=0"),
        ):
            provider = GlobalCandidateProvider(
                CandidateGenerationConfig(
                    max_candidates=24,
                    max_seeds_per_target=6,
                    use_legacy_view_pool=True,
                    pool_share=0.0,
                )
            )
            pool = provider.generate(
                evidence=self.evidence,
                target_map=self.world,
                patch_index=self.index,
                map_version=1,
            )
        diagnostics = pool.diagnostics
        self.assertFalse(diagnostics["legacy_pool_enabled"])
        self.assertEqual(diagnostics["legacy_pool_seeds_used"], 0)
        self.assertEqual(diagnostics["geometry_seeds_used"], len(pool.candidates))
        self.assertNotIn("legacy_pool", diagnostics["by_provenance"])
        self.assertGreater(diagnostics["by_provenance"].get("evidence_geometry", 0), 0)

    def test_default_disable_switch_wins_over_share(self) -> None:
        pool = self._generate(share=0.55, pool=_fake_pool(200), use_pool=False)
        self.assertFalse(pool.diagnostics["legacy_pool_enabled"])
        self.assertEqual(pool.diagnostics["legacy_pool_seeds_used"], 0)

    def test_share_splits_the_budget_exactly(self) -> None:
        for share, expected_pool in ((0.30, 7), (0.55, 13), (0.80, 19)):
            with self.subTest(share=share):
                pool = self._generate(share=share, pool=_fake_pool(200))
                diagnostics = pool.diagnostics
                self.assertEqual(diagnostics["legacy_pool_seeds_used"], expected_pool)
                self.assertEqual(
                    diagnostics["legacy_pool_seeds_used"]
                    + diagnostics["geometry_seeds_used"],
                    24,
                )
                self.assertAlmostEqual(diagnostics["pool_share_effective"], expected_pool / 24.0)

    def test_small_pool_shrinks_the_split_instead_of_faking_seeds(self) -> None:
        pool = self._generate(share=0.80, pool=_fake_pool(3))
        diagnostics = pool.diagnostics
        self.assertEqual(diagnostics["legacy_pool_seeds_used"], 3)
        self.assertEqual(diagnostics["geometry_seeds_used"], 21)
        self.assertAlmostEqual(diagnostics["pool_share_effective"], 3.0 / 24.0)

    def test_provenance_is_recorded_for_both_sources(self) -> None:
        pool = self._generate(share=0.55, pool=_fake_pool(200))
        provenances = [c.metadata.get("provenance") for c in pool.candidates]
        self.assertIn("legacy_pool", provenances)
        self.assertIn("evidence_geometry", provenances)
        self.assertEqual(set(provenances), {"legacy_pool", "evidence_geometry"})
        counts = pool.diagnostics["by_provenance"]
        self.assertEqual(counts["legacy_pool"] + counts["evidence_geometry"], len(pool.candidates))

    def test_pool_error_is_reported_without_dropping_geometry(self) -> None:
        provider = GlobalCandidateProvider(
            CandidateGenerationConfig(
                max_candidates=24,
                max_seeds_per_target=6,
                use_legacy_view_pool=True,
                pool_share=0.55,
            )
        )
        with mock.patch.object(
            provider, "_legacy_pool_seeds", side_effect=RuntimeError("pool exploded")
        ):
            pool = provider.generate(
                evidence=self.evidence,
                target_map=self.world,
                patch_index=self.index,
                map_version=1,
            )
        diagnostics = pool.diagnostics
        self.assertEqual(diagnostics["legacy_pool_seeds_used"], 0)
        self.assertIn("pool exploded", str(diagnostics["legacy_pool_error"]))
        self.assertGreater(diagnostics["geometry_seeds_used"], 0)


if __name__ == "__main__":
    unittest.main()
