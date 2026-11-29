"""Tests for the read-only coarse map view."""

from __future__ import annotations

import json
import unittest

import numpy as np

from agent_harness.coarse_map_view import (
    COARSE_VIEW_VERSION,
    aggregate_coarse_map,
    coarse_map_from_arrays,
)
from m2b.mapping.voxel_map import FREE, SURFACE, UNKNOWN


class _Map:
    def __init__(self, state, done, lo, res):
        self.state = state
        self.done = done
        self.lo = np.asarray(lo, dtype=float)
        self.res = float(res)


class TestCoarseMapView(unittest.TestCase):
    def test_surface_wins_over_free_and_unknown(self) -> None:
        state = np.zeros((4, 4, 4), dtype=np.int8)
        done = np.zeros_like(state)
        state[0, 0, 0] = FREE
        state[1, 0, 0] = FREE
        state[0, 1, 0] = SURFACE
        done[0, 1, 0] = 3
        view = coarse_map_from_arrays(state, done, np.array([0.0, 0.0, 0.0]), 0.02, coarse_res_m=0.08)
        self.assertEqual(view.surface_cells, 1)
        self.assertEqual(view.free_cells, 0)
        self.assertEqual(view.fine_surface_voxels, 1)
        self.assertEqual(view.fine_done_surface_voxels, 1)
        self.assertAlmostEqual(view.fine_done_ratio, 1.0)

    def test_unknown_never_collapses_to_free(self) -> None:
        state = np.zeros((10, 10, 10), dtype=np.int8)
        done = np.zeros_like(state)
        state[0, 0, 0] = FREE
        state[8, 0, 0] = SURFACE
        view = coarse_map_from_arrays(state, done, np.array([0.0, 0.0, 0.0]), 0.02, coarse_res_m=0.08)
        self.assertEqual(view.surface_cells, 1)
        # 1 FREE + 63 UNKNOWN block stays UNKNOWN (P1-3)
        self.assertEqual(view.free_cells, 0)
        # cell(0,0,0)=1 FREE+63 UNKNOWN -> UNKNOWN; cell(1,0,0) all-UNKNOWN -> UNKNOWN (P1-3)
        self.assertEqual(view.unknown_cells, 2)
        self.assertLess(view.observed_fraction, 1.0)

    def test_empty_map_is_zero_not_error(self) -> None:
        state = np.zeros((3, 3, 3), dtype=np.int8)
        view = coarse_map_from_arrays(state, np.zeros_like(state), np.zeros(3), 0.02)
        self.assertEqual(view.dims, (0, 0, 0))
        self.assertEqual(view.surface_cells, 0)
        json.dumps(view.as_dict())

    def test_adapter_accepts_voxel_map_like_object(self) -> None:
        state = np.zeros((5, 5, 5), dtype=np.int8)
        done = np.zeros_like(state)
        state[2, 2, 2] = SURFACE
        done[2, 2, 2] = 2
        view = aggregate_coarse_map(_Map(state, done, [-0.1, -0.1, -0.1], 0.02))
        self.assertEqual(view.version, COARSE_VIEW_VERSION)
        self.assertEqual(view.coarse_res_m, 0.08)
        self.assertEqual(view.surface_cells, 1)

    def test_flat_voxel_map_state_uses_dims(self) -> None:
        state = np.zeros(5 * 5 * 5, dtype=np.uint8)
        done = np.zeros_like(state)
        state[2 * 25 + 2 * 5 + 2] = SURFACE
        view = coarse_map_from_arrays(
            state, done, [-0.1, -0.1, -0.1], 0.02, dims=(5, 5, 5)
        )
        self.assertEqual(view.surface_cells, 1)
        with self.assertRaises(ValueError):
            coarse_map_from_arrays(state, done, [-0.1, -0.1, -0.1], 0.02)

    def test_one_free_voxel_in_an_unknown_block_stays_unknown(self) -> None:
        # A coarse 0.08 m block = 4x4x4 fine 0.02 m voxels.  One observed FREE
        # voxel must not turn the block FREE nor make it look fully observed.
        state = np.zeros((4, 4, 4), dtype=np.int8)
        done = np.zeros_like(state)
        state[0, 0, 0] = FREE
        view = coarse_map_from_arrays(state, done, np.zeros(3), 0.02, coarse_res_m=0.08)
        self.assertEqual(view.dims, (1, 1, 1))
        self.assertEqual(view.surface_cells, 0)
        self.assertEqual(view.free_cells, 0)
        self.assertEqual(view.unknown_cells, 1)
        self.assertAlmostEqual(view.observed_fraction, 1.0 / 64.0, places=12)

    def test_fully_free_block_is_free_and_fully_observed(self) -> None:
        state = np.full((4, 4, 4), FREE, dtype=np.int8)
        view = coarse_map_from_arrays(
            state, np.zeros_like(state), np.zeros(3), 0.02, coarse_res_m=0.08
        )
        self.assertEqual(view.surface_cells, 0)
        self.assertEqual(view.free_cells, 1)
        self.assertEqual(view.unknown_cells, 0)
        self.assertAlmostEqual(view.observed_fraction, 1.0)

    def test_rejects_bad_resolution_and_shape(self) -> None:
        state = np.zeros((2, 2, 2), dtype=np.int8)
        with self.assertRaises(ValueError):
            coarse_map_from_arrays(state, state, np.zeros(3), 0.02, coarse_res_m=0.0)
        with self.assertRaises(ValueError):
            coarse_map_from_arrays(state, np.zeros((2, 2, 1)), np.zeros(3), 0.02)


if __name__ == "__main__":
    unittest.main()
