"""M5: candidate generation must generalise across objects, not across cases.

Every assertion here is offline and synthetic: a map, an empty evidence
snapshot, no simulator, no chain, no model.  The constants that may appear are
observer properties (FOV, work distance, safe ring, clearance) or values derived
from the observed surface itself -- never a fuselage/chair/mug size, axis or
heading.
"""

from __future__ import annotations

import math
import unittest
from unittest import mock

import numpy as np

from agent_harness.candidates import (
    SOURCE_FALLBACK_SCAN,
    SOURCE_RELIABILITY_REVIEW,
    CandidateGenerationConfig,
    GlobalCandidateProvider,
    _base_xy_with_clearance,
    _feasibility_rank_key,
    _focal_lengths_px,
    _gain_terms,
    _standoff_schedule,
)
from agent_harness.evidence.contracts import ReconstructionEvidenceSnapshot
from m2b.mapping.voxel_map import SURFACE, VoxelMap
from m2b.nbv.candidates import ViewCandidate
from rgbd_recon.transforms import Transform


def _empty_snapshot() -> ReconstructionEvidenceSnapshot:
    """No patches and no frontiers: the provider must fall back to the map."""

    return ReconstructionEvidenceSnapshot(
        schema_version="m3-2.1",
        map_version=1,
        observation_id="obs_generalisation",
        decision_step=1,
        episode_id="ep",
        run_id="run",
        created_utc="2026-01-01T00:00:00Z",
        patch_count=0,
        patch_size_m=0.15,
        patches=(),
        aggregates={},
        surface_frontiers=(),
        unknown_frontiers=(),
        unexplored_view_directions=(),
        candidate_potentials=(),
        unavailable_metrics=(),
        metric_provenance={},
        computation_time_s=0.0,
        computation_cost={},
        frame_fingerprint="synthetic",
    )


def _map_with_box(
    center: tuple[float, float, float],
    half: tuple[float, float, float],
    pad_m: float = 0.6,
) -> VoxelMap:
    """A dense SURFACE box; no object-specific shape is encoded anywhere else."""

    lo = np.asarray(center, dtype=np.float64) - np.asarray(half, dtype=np.float64) - pad_m
    hi = np.asarray(center, dtype=np.float64) + np.asarray(half, dtype=np.float64) + pad_m
    world = VoxelMap(bounds=[list(lo), list(hi)])
    index_lo = [
        int((center[i] - half[i] - world.lo[i]) / world.res) for i in range(3)
    ]
    index_hi = [
        int((center[i] + half[i] - world.lo[i]) / world.res) for i in range(3)
    ]
    for ix in range(index_lo[0], index_hi[0] + 1):
        for iy in range(index_lo[1], index_hi[1] + 1):
            for iz in range(index_lo[2], index_hi[2] + 1):
                flat = np.ravel_multi_index((ix, iy, iz), world.dims)
                world.state[flat] = SURFACE
                world.dirs[flat] = 0b1
    world._recount()
    return world


def _map_with_two_clusters() -> VoxelMap:
    """Two separated SURFACE blobs; their centroid sits in empty space."""

    world = VoxelMap(bounds=[[0.0, 0.0, 0.0], [1.6, 0.8, 0.5]])
    for center in ((0.50, 0.20, 0.25), (1.10, 0.60, 0.25)):
        ix = int((center[0] - world.lo[0]) / world.res)
        iy = int((center[1] - world.lo[1]) / world.res)
        iz = int((center[2] - world.lo[2]) / world.res)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                for dz in range(-2, 3):
                    flat = np.ravel_multi_index(
                        (ix + dx, iy + dy, iz + dz), world.dims
                    )
                    world.state[flat] = SURFACE
                    world.dirs[flat] = 0b1
    world._recount()
    return world


def _base_xy(candidate) -> np.ndarray:
    return np.asarray(candidate.base_pose_world, dtype=np.float64)[:2, 3]


class TestCandidateGeneralisation(unittest.TestCase):
    def test_ring_follows_observed_object_not_world_origin(self) -> None:
        center = np.array([0.8, 0.3, 0.2], dtype=np.float64)
        world = _map_with_box(tuple(center), (0.06, 0.06, 0.06))
        cfg = CandidateGenerationConfig(max_candidates=96, max_seeds_per_target=64)
        provider = GlobalCandidateProvider(cfg)
        pool = provider.generate(evidence=_empty_snapshot(), target_map=world)

        self.assertGreater(len(pool.candidates), 8)
        centroid = np.asarray(world.surface_points(), dtype=np.float64).mean(axis=0)
        np.testing.assert_allclose(
            pool.diagnostics["base_ring_center_xy_m"], centroid[:2], atol=1e-6
        )
        distances = np.array(
            [float(np.linalg.norm(_base_xy(c) - centroid[:2])) for c in pool.candidates]
        )
        self.assertGreaterEqual(float(distances.min()), float(cfg.base_ring_min_m) - 1e-6)
        self.assertLessEqual(float(distances.max()), float(cfg.base_ring_max_m) + 1e-6)
        # A ring around the world origin could never put a stand at 0.44 m while
        # the object sits 0.85 m away; a ring around the object can.
        origin_distances = np.array(
            [float(np.linalg.norm(_base_xy(c))) for c in pool.candidates]
        )
        self.assertLess(float(origin_distances.min()), 1.0)

    def test_base_clearance_is_met_or_explicitly_flagged(self) -> None:
        # A fuselage-length object makes some stands land inside 0.45 m of the
        # observed surface, so the push-out path is actually exercised.
        world = _map_with_box((0.8, 0.3, 0.2), (0.86, 0.15, 0.15))
        cfg = CandidateGenerationConfig(max_candidates=96, max_seeds_per_target=64)
        provider = GlobalCandidateProvider(cfg)
        pool = provider.generate(evidence=_empty_snapshot(), target_map=world)
        self.assertGreater(len(pool.candidates), 8)
        surface_xy = np.asarray(world.surface_points(), dtype=np.float64)[:, :2]
        required = float(cfg.base_min_object_clearance_m)
        for candidate in pool.candidates:
            distance = float(np.min(np.linalg.norm(surface_xy - _base_xy(candidate), axis=1)))
            satisfied = candidate.metadata.get("base_clearance_satisfied")
            self.assertIn(satisfied, (True, False))
            self.assertTrue(
                distance >= required - 1e-6 or satisfied is False,
                f"{candidate.candidate_id} is {distance:.3f} m from the object "
                "without being flagged",
            )
            self.assertIsNotNone(candidate.metadata.get("base_clearance_m"))

        # When the safe ring wins, the stand stays too close but is flagged.
        pushed_xy, measured, satisfied = _base_xy_with_clearance(
            np.array([1.15, 0.0]),
            np.array([0.0, 0.0]),
            np.array([[1.20, 0.0]]),
            0.45,
            1.15,
            1.45,
        )
        self.assertFalse(satisfied)
        self.assertLess(measured, 0.45)
        self.assertAlmostEqual(float(np.linalg.norm(pushed_xy)), 1.15, places=6)

    def test_standoff_schedule_matches_fov_framing(self) -> None:
        cfg = CandidateGenerationConfig()
        fov_tan = math.tan(math.radians(cfg.fov_deg) * 0.5)
        for largest in (0.3, 1.72):
            near = min(max(cfg.standoff_relative_k * largest, cfg.standoff_min_m), cfg.standoff_max_m)
            far = min(
                max(cfg.standoff_framing_factor * largest / (2.0 * fov_tan), cfg.standoff_min_m),
                cfg.standoff_max_m,
            )
            expected = [near] if abs(far - near) < 0.05 else [near, far]
            schedule = _standoff_schedule(cfg, (largest, 0.3, 0.3))
            self.assertEqual(len(schedule), len(expected), f"L={largest}: {schedule}")
            for value, want in zip(schedule, expected):
                self.assertAlmostEqual(value, want, places=6)
                self.assertGreaterEqual(value, cfg.standoff_min_m)
                self.assertLessEqual(value, cfg.standoff_max_m)
        # L = 1.72 m is long enough for the framing stand to differ from near.
        self.assertEqual(len(_standoff_schedule(cfg, (1.72, 0.3, 0.3))), 2)

    def test_focal_lengths_use_vertical_fov(self) -> None:
        fy, fx = _focal_lengths_px(58.7, 240)
        self.assertAlmostEqual(fy, 213.4, delta=1.0)
        self.assertEqual(fx, fy)

        world = _map_with_box((0.8, 0.3, 0.2), (0.06, 0.06, 0.06))
        provider = GlobalCandidateProvider(CandidateGenerationConfig(max_candidates=8))
        with mock.patch(
            "agent_harness.candidates.count_free_unknown_in_frustum",
            return_value=0,
        ) as counter:
            provider.generate(evidence=_empty_snapshot(), target_map=world)
        self.assertGreater(len(counter.call_args_list), 0)
        for call in counter.call_args_list:
            self.assertEqual(call.kwargs["fx"], call.kwargs["fy"])
            self.assertAlmostEqual(call.kwargs["fy"], fy, delta=1e-6)

    def test_fallback_target_snaps_to_surface(self) -> None:
        world = _map_with_two_clusters()
        provider = GlobalCandidateProvider(CandidateGenerationConfig())
        pool = provider.generate(evidence=_empty_snapshot(), target_map=world)
        self.assertGreater(len(pool.candidates), 0)
        surface = np.asarray(world.surface_points(), dtype=np.float64)
        centroid = surface.mean(axis=0)
        targets = {tuple(round(float(v), 6) for v in c.target_point_world) for c in pool.candidates}
        self.assertEqual(len(targets), 1, "one fallback target expected")
        target = np.asarray(next(iter(targets)), dtype=np.float64)
        nearest = float(np.min(np.linalg.norm(surface - target, axis=1)))
        self.assertLessEqual(nearest, 1.5 * float(world.res))
        self.assertGreater(float(np.linalg.norm(target - centroid)), 1.5 * float(world.res))

    def test_feasibility_order_puts_total_before_source_priority(self) -> None:
        cfg = CandidateGenerationConfig()
        # A: lots of raw discovery, little real surface -> cap 2*10+100 = 120.
        free_a, discovery_a, total_a = _gain_terms(cfg, 10.0, 5000.0, 0.0)
        self.assertEqual(discovery_a, 120.0)
        self.assertEqual(total_a, cfg.discovery_weight * 120.0 + 10.0)
        self.assertEqual(free_a, 0.0)
        # B: real surface, no discovery -> 300.
        _, discovery_b, total_b = _gain_terms(cfg, 300.0, 0.0, 0.0)
        self.assertEqual(discovery_b, 0.0)
        self.assertEqual(total_b, 300.0)
        self.assertGreater(total_b, total_a)

        source_a = SOURCE_RELIABILITY_REVIEW  # priority 1.0, the old first key
        source_b = SOURCE_FALLBACK_SCAN  # priority 0.3
        ordered = sorted(
            ("A", "B"),
            key=lambda cid: _feasibility_rank_key(
                total_a if cid == "A" else total_b,
                5000.0 if cid == "A" else 0.0,
                source_a if cid == "A" else source_b,
                cid,
            ),
        )
        self.assertEqual(ordered, ["B", "A"])

    def test_plateau_is_broken_by_the_uncapped_discovery_count(self) -> None:
        # Both totals sit on the cap plateau (equal surface gain, discovery
        # clamped), so only the raw discovery count can order them.  Ties used
        # to fall through to source priority / candidate id -- arbitrary.
        cfg = CandidateGenerationConfig()
        _, _, total_small = _gain_terms(cfg, 40.0, 300.0, 0.0)
        _, _, total_big = _gain_terms(cfg, 40.0, 5000.0, 0.0)
        self.assertEqual(total_small, total_big)  # the collapse under test
        ordered = sorted(
            ("small", "big"),
            key=lambda cid: _feasibility_rank_key(
                total_big,
                300.0 if cid == "small" else 5000.0,
                SOURCE_RELIABILITY_REVIEW if cid == "small" else SOURCE_FALLBACK_SCAN,
                cid,
            ),
        )
        self.assertEqual(ordered, ["big", "small"])

    def test_defaults_disable_legacy_pool(self) -> None:
        cfg = CandidateGenerationConfig()
        self.assertIs(cfg.use_legacy_view_pool, False)
        self.assertEqual(cfg.pool_share, 0.0)

        world = _map_with_box((0.8, 0.3, 0.2), (0.06, 0.06, 0.06))
        provider = GlobalCandidateProvider(CandidateGenerationConfig(max_candidates=24))
        pool = provider.generate(evidence=_empty_snapshot(), target_map=world)
        self.assertGreater(len(pool.candidates), 0)
        self.assertFalse(any(c.candidate_id.startswith("gc_pool_") for c in pool.candidates))
        self.assertFalse(pool.diagnostics["legacy_pool_enabled"])
        self.assertEqual(pool.diagnostics["legacy_pool_seeds_used"], 0)

    def test_explicit_legacy_pool_is_still_reproducible(self) -> None:
        world = _map_with_box((0.8, 0.3, 0.2), (0.06, 0.06, 0.06))
        target = np.array([0.8, 0.3, 0.2], dtype=np.float64)
        views = []
        for index, offset in enumerate(((0.7, 0.0, 0.2), (0.0, 0.7, 0.2), (-0.7, 0.0, 0.2), (0.0, -0.7, 0.2))):
            camera = Transform.from_translation(
                tuple(target + np.asarray(offset)), from_frame="camera_optical", to_frame="world"
            )
            base = Transform.from_translation(
                (float(target[0] + offset[0]), float(target[1] + offset[1]), 0.30),
                from_frame="mobile_base",
                to_frame="world",
            )
            views.append(
                ViewCandidate(
                    candidate_id=f"fake_{index}",
                    base_pose=base,
                    camera_pose=camera,
                    target_world=target.copy(),
                    kind="frontier",
                )
            )
        provider = GlobalCandidateProvider(
            CandidateGenerationConfig(
                max_candidates=24,
                max_seeds_per_target=6,
                use_legacy_view_pool=True,
                pool_share=0.5,
            )
        )
        with mock.patch("m2b.nbv.view_pool.generate_view_pool", return_value=views):
            pool = provider.generate(evidence=_empty_snapshot(), target_map=world)
        legacy = [c for c in pool.candidates if c.candidate_id.startswith("gc_pool_")]
        self.assertGreater(len(legacy), 0)
        self.assertTrue(pool.diagnostics["legacy_pool_enabled"])
        for candidate in legacy:
            self.assertEqual(candidate.metadata["standoff_source"], "measured")
            matrix = np.asarray(candidate.camera_pose_world_optical, dtype=np.float64)
            measured = float(np.linalg.norm(matrix[:3, 3] - target))
            self.assertAlmostEqual(float(candidate.standoff_m), measured, places=6)


if __name__ == "__main__":
    unittest.main()
