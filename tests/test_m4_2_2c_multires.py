"""Unit tests for the M4-2.2C multi-resolution map.

Everything here is synthetic: world points are placed at coarse/fine voxel
centres, so the expected coordinates, counts and frontier cells are analytic.
No simulator, no recorded episode and no ground-truth mesh is involved.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.multires import (
    ALLOCATION_COARSE_ONLY,
    ALLOCATION_FINE,
    ALLOCATION_NONE,
    MULTIRES_SCHEMA_VERSION,
    CoarseRegion,
    MultiResolutionMap,
    RegionAllocation,
    WorldGrid,
    rank_region_scores,
    score_region,
)

# 1.12 m per axis: 14 coarse cells (8 cm) and 56 fine cells (2 cm), ratio 4.
BOUNDS_LO = (0.8, 0.8, 0.8)
BOUNDS_HI = (1.92, 1.92, 1.92)
COARSE_DIMS = (14, 14, 14)
FINE_DIMS = (56, 56, 56)
RATIO = 4


def make_map(**kwargs) -> MultiResolutionMap:
    kwargs.setdefault("bounds", (BOUNDS_LO, BOUNDS_HI))
    kwargs.setdefault("range_origin_m", BOUNDS_LO)
    return MultiResolutionMap(**kwargs)


def coarse_centres(indices, target: MultiResolutionMap) -> np.ndarray:
    return target.coarse_grid.centres(np.asarray(indices, dtype=np.int64))


def fine_centres(indices, target: MultiResolutionMap) -> np.ndarray:
    return target.fine_grid.centres(np.asarray(indices, dtype=np.int64))


def _keys(payload) -> list[str]:
    found: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            found.append(str(key))
            found.extend(_keys(value))
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            found.extend(_keys(item))
    return found


class FakeReliability:
    def snapshot(self):
        return {"snapshot": True}

    def query(self, patch_id):
        return {"patch": str(patch_id)}


# --------------------------------------------------------------------------- #
# grid
# --------------------------------------------------------------------------- #


class WorldGridTests(unittest.TestCase):
    def test_index_centres_and_flat_roundtrip(self) -> None:
        grid = WorldGrid(lo=(0.0, 0.0, 0.0), res=0.5, dims=(4, 5, 6))
        indices = np.stack(
            np.meshgrid(
                np.arange(4), np.arange(5), np.arange(6), indexing="ij"
            ),
            axis=-1,
        ).reshape(-1, 3)
        points = grid.centres(indices)
        recovered, ok = grid.index_of(points)
        self.assertTrue(bool(np.all(ok)))
        self.assertTrue(np.array_equal(recovered, indices))
        flat = grid.flat(indices)
        self.assertTrue(
            np.array_equal(
                flat,
                indices[:, 0] * 5 * 6 + indices[:, 1] * 6 + indices[:, 2],
            )
        )
        self.assertTrue(np.array_equal(grid.ijk_of_flat(flat), indices))
        self.assertTrue(np.allclose(grid.centres(grid.ijk_of_flat(flat)), points))

    def test_from_bounds_rounds_up_and_expand_bounds(self) -> None:
        grid = WorldGrid.from_bounds((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 0.08)
        self.assertEqual(tuple(int(v) for v in grid.dims), (13, 13, 13))
        self.assertTrue(np.allclose(grid.hi, (1.04, 1.04, 1.04)))
        low, high = WorldGrid.expand_bounds((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 0.1)
        self.assertTrue(np.allclose(low, (-0.1, -0.1, -0.1)))
        self.assertTrue(np.allclose(high, (1.1, 1.1, 1.1)))
        with self.assertRaises(ValueError):
            WorldGrid.expand_bounds((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), -0.1)
        with self.assertRaises(ValueError):
            WorldGrid.from_bounds((1.0, 0.0, 0.0), (0.0, 1.0, 1.0), 0.1)

    def test_outside_and_nonfinite_points_are_flagged(self) -> None:
        grid = WorldGrid(lo=(0.0, 0.0, 0.0), res=0.5, dims=(2, 2, 2))
        points = np.array(
            [
                [0.1, 0.1, 0.1],       # inside
                [1.0, 0.1, 0.1],       # exactly on the far corner -> outside
                [-0.5, 0.1, 0.1],      # below
                [np.nan, 0.1, 0.1],    # non-finite
            ]
        )
        indices, ok = grid.index_of(points)
        self.assertEqual(ok.tolist(), [True, False, False, False])
        self.assertTrue(np.all(indices >= 0))
        self.assertTrue(np.all(indices < np.asarray(grid.dims)))
        with self.assertRaises(ValueError):
            grid.flat(np.array([[2, 0, 0]]))
        with self.assertRaises(ValueError):
            grid.centres(np.array([[0, 0, -1]]))
        with self.assertRaises(ValueError):
            grid.ijk_of_flat(np.array([8]))

    def test_payload_roundtrip_and_validation(self) -> None:
        grid = WorldGrid(lo=(1.0, 2.0, 3.0), res=0.25, dims=(4, 5, 6))
        restored = WorldGrid.from_dict(grid.as_dict())
        self.assertTrue(np.allclose(restored.lo, grid.lo))
        self.assertEqual(tuple(int(v) for v in restored.dims), (4, 5, 6))
        self.assertEqual(restored.n, grid.n)
        payload = grid.as_dict()
        payload["n"] = 1
        with self.assertRaises(ValueError):
            WorldGrid.from_dict(payload)


# --------------------------------------------------------------------------- #
# contracts / coordinate alignment
# --------------------------------------------------------------------------- #


class ContractAndAlignmentTests(unittest.TestCase):
    def test_contracts_reject_invalid_values(self) -> None:
        bounds = ((0.0, 0.0, 0.0), (0.08, 0.08, 0.08))
        with self.assertRaises(ValueError):
            CoarseRegion(
                ix=0,
                iy=0,
                iz=0,
                bounds_world_m=bounds,
                surface_count=1,
                free_count=0,
                unknown_count=0,
                observed_fraction=1.0,
                allocation="fine_grained",
            )
        with self.assertRaises(ValueError):
            RegionAllocation(
                ix=0,
                iy=0,
                iz=0,
                bounds_world_m=bounds,
                allocation=ALLOCATION_FINE,
                score=float("nan"),
            )
        region = CoarseRegion(
            ix=1,
            iy=2,
            iz=3,
            bounds_world_m=bounds,
            surface_count=1,
            free_count=0,
            unknown_count=0,
            observed_fraction=1.0,
            allocation=ALLOCATION_COARSE_ONLY,
        )
        self.assertEqual(region.key, (1, 2, 3))
        self.assertEqual(region.as_dict()["allocation"], ALLOCATION_COARSE_ONLY)

    def test_coarse_cell_contains_its_fine_cells(self) -> None:
        target = make_map()
        self.assertEqual(tuple(int(v) for v in target.coarse_grid.dims), COARSE_DIMS)
        self.assertEqual(tuple(int(v) for v in target.fine_grid.dims), FINE_DIMS)
        coarse_key = (2, 3, 4)
        base = np.asarray(coarse_key) * RATIO
        fine_indices = np.stack(
            np.meshgrid(
                base[0] + np.arange(RATIO),
                base[1] + np.arange(RATIO),
                base[2] + np.arange(RATIO),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        centres = fine_centres(fine_indices, target)
        recovered, ok = target.coarse_grid.index_of(centres)
        self.assertTrue(bool(np.all(ok)))
        self.assertTrue(np.all(recovered == np.asarray(coarse_key)))
        low, high = target._region_bounds(coarse_key)
        self.assertTrue(np.all(centres >= np.asarray(low)))
        self.assertTrue(np.all(centres < np.asarray(high)))

    def test_initial_state_is_unknown_not_free(self) -> None:
        target = make_map()
        summary = target.summary()
        self.assertEqual(summary.surface_count, 0)
        self.assertEqual(summary.free_count, 0)
        self.assertEqual(summary.unknown_count, target.coarse_grid.n)
        self.assertEqual(summary.coarse_cells, 0)
        self.assertEqual(summary.fine_cells, 0)
        self.assertTrue(np.all(target.coarse_state() == 0))
        self.assertFalse(np.any(target.coarse_state() == 1))


# --------------------------------------------------------------------------- #
# integration
# --------------------------------------------------------------------------- #


class IntegrationTests(unittest.TestCase):
    def test_integration_promotes_surface_in_both_layers(self) -> None:
        target = make_map()
        points = coarse_centres([[1, 1, 1], [2, 2, 2]], target)
        delta = target.integrate_observation(points, map_version=3)
        self.assertEqual(delta["coarse_new"], 2)
        self.assertEqual(delta["fine_new"], 2)
        self.assertEqual(delta["skipped_duplicate"], 0)
        summary = target.summary()
        self.assertEqual(summary.surface_count, 2)
        self.assertEqual(summary.coarse_cells, 2)
        self.assertEqual(summary.fine_surface_count, 2)
        self.assertEqual(summary.versions["map"], 3)
        self.assertEqual(summary.n_observations, 1)
        self.assertEqual(target.query_global_region((1, 1, 1)).surface_count, 1)

    def test_duplicate_points_and_versions_do_not_accumulate(self) -> None:
        target = make_map()
        point = coarse_centres([[2, 2, 2]], target)
        first = target.integrate_observation(np.repeat(point, 5, axis=0), map_version=1)
        self.assertEqual(first["coarse_new"], 1)
        self.assertEqual(first["skipped_duplicate"], 4)
        second = target.integrate_observation(np.repeat(point, 3, axis=0), map_version=2)
        self.assertEqual(second["coarse_new"], 0)
        self.assertEqual(second["skipped_duplicate"], 3)
        self.assertEqual(target.summary().surface_count, 1)
        again = target.integrate_observation(point, map_version=2)
        self.assertTrue(again["skipped_version"])
        self.assertEqual(target.summary().surface_count, 1)
        self.assertEqual(target.summary().n_observations, 2)

    def test_invalid_and_empty_observations_are_harmless(self) -> None:
        target = make_map()
        points = coarse_centres([[1, 1, 1]], target)
        skipped = target.integrate_observation(points, map_version=1, valid=False)
        self.assertFalse(skipped["valid"])
        self.assertEqual(target.summary().surface_count, 0)
        self.assertEqual(target.summary().n_observations, 0)
        empty = target.integrate_observation(np.zeros((0, 3)), map_version=2)
        self.assertEqual(empty["n_points"], 0)
        self.assertEqual(target.summary().surface_count, 0)
        self.assertEqual(target.summary().n_observations, 1)

    def test_out_of_bounds_nonfinite_and_range_gate(self) -> None:
        target = make_map()
        points = np.array(
            [
                [5.0, 5.0, 5.0],       # outside the grid
                [np.inf, 0.9, 0.9],    # non-finite
                [0.8, 0.8, 0.8],       # inside but at range_origin -> range rejected
                [1.0, 1.0, 1.0],       # accepted
            ]
        )
        delta = target.integrate_observation(points, map_version=1)
        self.assertEqual(delta["n_invalid"], 1)
        self.assertEqual(delta["n_range_rejected"], 1)
        self.assertEqual(delta["n_outside"], 1)
        self.assertEqual(delta["coarse_new"], 1)
        self.assertEqual(target.summary().surface_count, 1)

    def test_mark_free_never_promotes_surface_and_is_idempotent(self) -> None:
        target = make_map()
        cell = coarse_centres([[1, 1, 1]], target)
        target.mark_free(cell, map_version=1)
        summary = target.summary()
        self.assertEqual(summary.free_count, 1)
        self.assertEqual(summary.surface_count, 0)
        self.assertEqual(summary.coarse_cells, 1)
        self.assertEqual(target.query_global_region((1, 1, 1)).free_count, 1)
        again = target.mark_free(cell, map_version=2)
        self.assertEqual(again["coarse_free_new"], 0)
        self.assertEqual(target.summary().free_count, 1)
        self.assertEqual(target.summary().versions["map"], 2)

    def test_fine_layer_only_grows_where_allocated(self) -> None:
        target = make_map()
        keys = [(1, 1, 1), (2, 2, 2), (3, 3, 3)]
        points = coarse_centres(keys, target)
        first = target.integrate_observation(
            points, map_version=1, fine_allowed=np.zeros(len(keys), dtype=bool)
        )
        self.assertEqual(first["fine_new"], 0)
        self.assertEqual(target.summary().fine_cells, 0)
        target.allocate_fine_regions(complexity={(1, 1, 1): 1.0}, limit=1)
        allowed = target.fine_allowed_mask(points)
        self.assertEqual(allowed.tolist(), [True, False, False])
        second = target.integrate_observation(
            points, map_version=2, fine_allowed=allowed
        )
        self.assertEqual(second["fine_new"], 1)
        self.assertEqual(second["fine_skipped_not_allowed"], 2)
        self.assertEqual(target.summary().fine_cells, 1)
        self.assertEqual(target.summary().allocated_regions, 1)

    def test_fine_layer_does_not_collapse_the_coarse_layer(self) -> None:
        target = make_map()
        base = np.asarray([2, 3, 4]) * RATIO
        fine_indices = np.stack(
            np.meshgrid(
                base[0] + np.arange(RATIO),
                base[1] + np.arange(RATIO),
                base[2] + np.arange(RATIO),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        points = fine_centres(fine_indices, target)
        target.integrate_observation(points, map_version=1)
        summary = target.summary()
        self.assertEqual(summary.surface_count, 1)     # one coarse vote
        self.assertEqual(summary.coarse_cells, 1)
        self.assertEqual(summary.fine_surface_count, RATIO ** 3)  # fine detail kept
        self.assertEqual(target.query_global_region((2, 3, 4)).surface_count, 1)

    def test_patch_ids_are_remembered_per_coarse_cell(self) -> None:
        target = make_map()
        points = coarse_centres([[1, 1, 1], [2, 2, 2]], target)
        target.integrate_observation(
            points, map_version=1, patch_ids=["p_1_1_1", "p_2_2_2"]
        )
        allocations = target.allocate_fine_regions(limit=1)
        patch_ids = {item.patch_id for item in allocations}
        self.assertEqual(patch_ids, {"p_1_1_1", "p_2_2_2"})


# --------------------------------------------------------------------------- #
# adaptive allocation
# --------------------------------------------------------------------------- #


class AdaptiveAllocationTests(unittest.TestCase):
    def test_score_terms_and_reasons(self) -> None:
        bounds = ((0.0, 0.0, 0.0), (0.08, 0.08, 0.08))
        unknown_only = score_region(
            (0, 0, 0),
            bounds_world_m=bounds,
            complexity=0.0,
            boundary_fraction=0.0,
            unknown_fraction=1.0,
        )
        self.assertAlmostEqual(unknown_only.score, 0.20, places=12)
        complete = score_region(
            (0, 0, 0),
            bounds_world_m=bounds,
            complexity=1.0,
            boundary_fraction=1.0,
            unknown_fraction=1.0,
        )
        self.assertAlmostEqual(complete.score, 1.0, places=12)
        unavailable = score_region(
            (0, 0, 0), bounds_world_m=bounds, complexity=None, boundary_fraction=None
        )
        self.assertIn("complexity_unavailable", unavailable.reason)
        no_surface = score_region(
            (0, 0, 0), bounds_world_m=bounds, has_surface=False, unknown_fraction=1.0
        )
        self.assertEqual(no_surface.score, 0.0)
        self.assertIn("not_surface", no_surface.reason)

    def test_allocation_is_deterministic_and_limited(self) -> None:
        target = make_map()
        keys = [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4)]
        target.integrate_observation(coarse_centres(keys, target), map_version=1)
        complexity = {(1, 1, 1): 0.1, (2, 2, 2): 0.9, (3, 3, 3): 0.5, (4, 4, 4): 0.7}
        first = target.allocate_fine_regions(complexity=complexity, limit=2)
        second = target.allocate_fine_regions(complexity=complexity, limit=2)
        self.assertEqual([item.key for item in first], [item.key for item in second])
        fine_keys = [item.key for item in first if item.allocation == ALLOCATION_FINE]
        self.assertEqual(len(fine_keys), 2)
        self.assertIn((2, 2, 2), fine_keys)
        self.assertIn((4, 4, 4), fine_keys)
        coarse_only = [
            item.key for item in first if item.allocation == ALLOCATION_COARSE_ONLY
        ]
        self.assertEqual(len(coarse_only), 2)
        self.assertEqual(target.summary().allocated_regions, 2)

    def test_limit_is_clamped_to_max_fine_patches(self) -> None:
        target = make_map(max_fine_patches=1)
        keys = [(1, 1, 1), (2, 2, 2), (3, 3, 3)]
        target.integrate_observation(coarse_centres(keys, target), map_version=1)
        allocations = target.allocate_fine_regions(limit=99)
        self.assertEqual(
            sum(1 for item in allocations if item.allocation == ALLOCATION_FINE), 1
        )
        self.assertEqual(target.summary().allocated_regions, 1)

    def test_explicit_boundary_prior_changes_the_winner(self) -> None:
        target = make_map()
        keys = [(1, 1, 1), (2, 2, 2)]
        target.integrate_observation(coarse_centres(keys, target), map_version=1)
        allocations = target.allocate_fine_regions(
            boundary_fraction={(1, 1, 1): 0.0, (2, 2, 2): 1.0}, limit=1
        )
        winner = [item for item in allocations if item.allocation == ALLOCATION_FINE]
        self.assertEqual(len(winner), 1)
        self.assertEqual(winner[0].key, (2, 2, 2))
        self.assertAlmostEqual(winner[0].components["boundary"], 1.0)
        loser = [item for item in allocations if item.key == (1, 1, 1)][0]
        self.assertEqual(loser.allocation, ALLOCATION_COARSE_ONLY)

    def test_reliability_is_annotation_only(self) -> None:
        target = make_map()
        keys = [(1, 1, 1), (2, 2, 2)]
        target.integrate_observation(coarse_centres(keys, target), map_version=1)
        with_reliability = target.allocate_fine_regions(
            complexity={(1, 1, 1): 1.0}, reliability=FakeReliability(), limit=1
        )
        without_reliability = target.allocate_fine_regions(
            complexity={(1, 1, 1): 1.0}, limit=1
        )
        self.assertEqual(
            [item.score for item in with_reliability],
            [item.score for item in without_reliability],
        )
        self.assertTrue(
            all("reliability_annotation_only" in item.reason for item in with_reliability)
        )
        self.assertTrue(
            all("reliability_annotation_only" not in item.reason for item in without_reliability)
        )

    def test_patch_stats_mapping_and_flat_keys(self) -> None:
        target = make_map()
        target.integrate_observation(coarse_centres([[1, 1, 1]], target), map_version=1)
        flat = int(target.coarse_grid.flat(np.array([1, 1, 1])))
        allocations = target.allocate_fine_regions(
            {"p_1_1_1": {"complexity": 1.0}}, limit=1
        )
        self.assertEqual(len(allocations), 1)
        self.assertEqual(allocations[0].allocation, ALLOCATION_FINE)
        self.assertEqual(allocations[0].patch_id, "p_1_1_1")
        self.assertAlmostEqual(allocations[0].components["complexity"], 1.0)
        by_flat = target.allocate_fine_regions({flat: {"complexity": 1.0}}, limit=1)
        self.assertEqual(by_flat[0].key, (1, 1, 1))

    def test_non_adaptive_map_disables_allocation(self) -> None:
        target = make_map(adaptive=False)
        target.integrate_observation(coarse_centres([[1, 1, 1]], target), map_version=1)
        self.assertEqual(target.allocate_fine_regions(limit=1), ())
        self.assertEqual(target.summary().allocated_regions, 0)


# --------------------------------------------------------------------------- #
# queries
# --------------------------------------------------------------------------- #


class QueryTests(unittest.TestCase):
    def test_unknown_frontier_requires_known_free_neighbour(self) -> None:
        target = make_map()
        cell = (1, 1, 1)
        centre = coarse_centres([cell], target)
        target.mark_free(centre, map_version=1)
        frontier = target.query_unknown_frontiers(limit=8)
        self.assertEqual(frontier.shape, (1, 3))
        self.assertTrue(np.allclose(frontier[0], centre[0]))
        # A surface cell is not a frontier (frontier is defined on FREE cells).
        target2 = make_map()
        target2.integrate_observation(
            coarse_centres([(2, 2, 2)], target2), map_version=1
        )
        self.assertEqual(target2.query_unknown_frontiers(limit=8).shape, (0, 3))

    def test_frontier_is_empty_when_everything_is_free(self) -> None:
        target = make_map()
        flat = np.arange(target.coarse_grid.n, dtype=np.int64)
        points = target.coarse_grid.centres(target.coarse_grid.ijk_of_flat(flat))
        target.mark_free(points, map_version=1)
        self.assertEqual(target.summary().free_count, target.coarse_grid.n)
        self.assertEqual(target.query_unknown_frontiers(limit=16).shape, (0, 3))

    def test_frontier_limit_is_a_deterministic_prefix(self) -> None:
        target = make_map()
        cells = [(1, 1, 1), (5, 5, 5)]
        target.mark_free(coarse_centres(cells, target), map_version=1)
        self.assertEqual(target.query_unknown_frontiers(limit=16).shape, (2, 3))
        capped = target.query_unknown_frontiers(limit=1)
        self.assertEqual(capped.shape, (1, 3))
        self.assertTrue(
            np.allclose(
                capped[0],
                target.query_unknown_frontiers(limit=16)[0],
            )
        )

    def test_global_region_by_key_and_by_bounds(self) -> None:
        target = make_map()
        target.integrate_observation(
            coarse_centres([(1, 1, 1)], target), map_version=1
        )
        target.mark_free(coarse_centres([(2, 1, 1)], target), map_version=2)
        key_region = target.query_global_region((1, 1, 1))
        self.assertEqual(key_region.surface_count, 1)
        self.assertEqual(key_region.observed_fraction, 1.0)
        self.assertEqual(key_region.allocation, ALLOCATION_COARSE_ONLY)
        self.assertEqual(key_region.n_cells, 1)

        grid = target.coarse_grid
        low = grid.lo + np.array([1, 1, 1]) * grid.res
        high = grid.lo + np.array([3, 2, 2]) * grid.res
        box_region = target.query_global_region(np.stack([low, high]))
        self.assertEqual(box_region.n_cells, 2)
        self.assertEqual(box_region.surface_count, 1)
        self.assertEqual(box_region.free_count, 1)
        self.assertEqual(box_region.unknown_count, 0)
        self.assertEqual(box_region.observed_fraction, 1.0)
        self.assertEqual(box_region.allocation, ALLOCATION_COARSE_ONLY)
        self.assertEqual(box_region.key, (1, 1, 1))

    def test_empty_and_invalid_region_queries(self) -> None:
        target = make_map()
        outside = target.coarse_grid.hi + 1.0
        empty = target.query_global_region(
            np.stack([outside, outside + 0.5])
        )
        self.assertEqual(empty.n_cells, 0)
        self.assertEqual(empty.reason, "empty_query")
        with self.assertRaises(ValueError):
            target.query_global_region((99, 0, 0))
        with self.assertRaises(ValueError):
            target.query_global_region(np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3]]))

    def test_local_surface_returns_capped_fine_centres(self) -> None:
        target = make_map()
        base = np.asarray([2, 3, 4]) * RATIO
        fine_indices = np.stack(
            np.meshgrid(
                base[0] + np.arange(RATIO),
                base[1] + np.arange(RATIO),
                base[2] + np.arange(RATIO),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        points = fine_centres(fine_indices, target)
        target.integrate_observation(points, map_version=1)
        centre = coarse_centres([(2, 3, 4)], target)[0]
        box = np.stack([centre - 0.04, centre + 0.04])
        local = target.query_local_surface(box, max_points=1000)
        self.assertEqual(local.shape, (RATIO ** 3, 3))
        capped = target.query_local_surface(box, max_points=5)
        self.assertEqual(capped.shape, (5, 3))
        self.assertTrue(np.allclose(capped, local[:5]))
        self.assertEqual(
            target.query_local_surface(box, max_points=0).shape, (0, 3)
        )
        outside = np.stack([centre + 1.0, centre + 1.1])
        self.assertEqual(
            target.query_local_surface(outside, max_points=10).shape, (0, 3)
        )

    def test_reliability_forwarding(self) -> None:
        target = make_map()
        self.assertIsNone(target.query_reliability())
        target.attach_reliability(FakeReliability())
        self.assertEqual(target.query_reliability(), {"snapshot": True})
        self.assertEqual(target.query_reliability("p_1_1_1"), {"patch": "p_1_1_1"})


# --------------------------------------------------------------------------- #
# summary / persistence
# --------------------------------------------------------------------------- #


class SummaryAndPersistenceTests(unittest.TestCase):
    def test_summary_reports_memory_and_allocation(self) -> None:
        small = MultiResolutionMap(
            bounds=((0.0, 0.0, 0.0), (0.8, 0.8, 0.8)),
            range_origin_m=(0.0, 0.0, 0.0),
        )
        large = make_map()
        self.assertGreater(small.memory_bytes(), 0)
        self.assertGreater(large.memory_bytes(), small.memory_bytes())
        self.assertEqual(large.summary().memory_bytes, large.memory_bytes())
        large.integrate_observation(
            coarse_centres([[1, 1, 1], [2, 2, 2]], large), map_version=4
        )
        large.allocate_fine_regions(limit=1)
        summary = large.summary()
        self.assertEqual(summary.allocated_regions, 1)
        self.assertEqual(summary.versions["map"], 4)
        self.assertEqual(summary.as_dict()["schema_version"], MULTIRES_SCHEMA_VERSION)

    def _rich_map(self) -> MultiResolutionMap:
        target = make_map(episode_id="ep_multires")
        keys = [(1, 1, 1), (2, 2, 2), (3, 1, 4)]
        target.integrate_observation(
            coarse_centres(keys, target),
            map_version=7,
            patch_ids=["p_1_1_1", "p_2_2_2", "p_3_1_4"],
        )
        target.mark_free(coarse_centres([(5, 5, 5)], target), map_version=8)
        target.allocate_fine_regions(complexity={(1, 1, 1): 0.9}, limit=2)
        return target

    def test_serialize_restore_roundtrip(self) -> None:
        target = self._rich_map()
        payload = target.serialize()
        restored = MultiResolutionMap.restore(payload)
        self.assertEqual(restored.serialize(), payload)
        self.assertEqual(restored.summary().as_dict(), target.summary().as_dict())
        self.assertEqual(
            restored.query_global_region((1, 1, 1)).as_dict(),
            target.query_global_region((1, 1, 1)).as_dict(),
        )
        with self.assertRaises(ValueError):
            MultiResolutionMap.restore({"schema": "wrong"})

    def test_npz_roundtrip_is_atomic_and_has_arrays(self) -> None:
        target = self._rich_map()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "multires.npz"
            target.to_npz(path)
            self.assertTrue(path.exists())
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
            with np.load(path, allow_pickle=False) as data:
                for key in (
                    "coarse_ijk",
                    "coarse_keys",
                    "coarse_counts",
                    "fine_ijk",
                    "fine_keys",
                    "fine_counts",
                ):
                    self.assertIn(key, data)
            restored = MultiResolutionMap.from_npz(path)
        self.assertEqual(restored.serialize(), target.serialize())
        self.assertEqual(restored.summary().as_dict(), target.summary().as_dict())

    def test_payload_has_no_ground_truth_or_absolute_paths(self) -> None:
        payload = self._rich_map().serialize()
        for key in _keys(payload):
            lowered = key.lower()
            self.assertNotIn("gt", lowered)
            self.assertNotIn("ground_truth", lowered)
        text = json.dumps(payload)
        self.assertNotIn(":\\", text)
        self.assertNotIn("/home/", text)

    def test_two_maps_are_isolated(self) -> None:
        first = make_map(episode_id="a")
        second = make_map(episode_id="b")
        first.integrate_observation(
            coarse_centres([(1, 1, 1)], first), map_version=1
        )
        self.assertEqual(second.summary().surface_count, 0)
        self.assertEqual(second.summary().n_observations, 0)
        second.integrate_observation(
            coarse_centres([(2, 2, 2)], second), map_version=1
        )
        self.assertEqual(first.summary().surface_count, 1)
        self.assertEqual(second.summary().surface_count, 1)
        self.assertEqual(first.query_global_region((2, 2, 2)).surface_count, 0)
        first.allocate_fine_regions(limit=1)
        self.assertEqual(second.summary().allocated_regions, 0)


if __name__ == "__main__":
    unittest.main()
