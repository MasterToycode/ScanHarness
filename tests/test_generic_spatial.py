"""Object-agnostic spatial representation: geometry, ids, evidence, readiness.

These tests pin the failure directions that matter operationally: ids are
geometric and stable, an unobserved cell is never promoted to reconstructed,
a zero-SURFACE cell is still probeable, and coarse readiness is a combination of
evidence rather than a capture count.  No Isaac, no network, no ground truth.
"""

from __future__ import annotations

import json
import math
import re
import unittest
from dataclasses import replace

import numpy as np

from agent_harness.generic_spatial import (
    DEFAULT_FRAME_ID,
    FRAME_VERSION,
    HIGH_VALUE_PRIORITY,
    REGION_TABLE_VERSION,
    STATUS_BLOCKED,
    STATUS_COARSE_OBSERVED,
    STATUS_NEEDS_FINE_SCAN,
    STATUS_UNOBSERVED,
    STATUS_WELL_RECONSTRUCTED,
    STATUSES,
    DirectionalViewRegion,
    GenericGrid,
    GenericProbe,
    GenericRegion,
    ObjectFrameV2,
    build_generic_grid,
    build_generic_region_rows,
    build_view_regions,
    estimate_object_frame_v2,
    fibonacci_directions,
    generic_coarse_model,
    generic_coarse_ready,
    generic_region_probe_specs,
    rotation_deg_between,
    stable_update,
)

REGION_ID_RE = re.compile(r"^obj_[A-Za-z0-9_.-]+_l\d+(_\d+){3}$")
AIRCRAFT_TOKENS = ("fuselage", "fus_", "top", "belly", "nose", "tail", "wing", "band")


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _frame(
    angle_deg: float = 0.0,
    extent=(0.4, 0.3, 0.2),
    *,
    frame_id: str = DEFAULT_FRAME_ID,
    version: int = 0,
    source: str = "pca",
    confidence: float = 0.5,
    origin=(0.0, 0.0, 0.0),
) -> ObjectFrameV2:
    theta = math.radians(angle_deg)
    cos, sin = math.cos(theta), math.sin(theta)
    axes = ((cos, -sin, 0.0), (sin, cos, 0.0), (0.0, 0.0, 1.0))
    return ObjectFrameV2(
        origin=origin,
        axes=axes,
        extent=extent,
        confidence=confidence,
        source=source,
        frame_id=frame_id,
        version=version,
    )


def _ellipsoid(a=0.5, b=0.1, c=0.125, n_u=24, n_v=12) -> np.ndarray:
    """Deterministic lattice on an ellipsoid surface (no RNG)."""
    points = []
    for i in range(n_u):
        u = 2.0 * math.pi * i / n_u
        for j in range(n_v):
            v = math.pi * (j + 1) / (n_v + 1)
            points.append(
                (a * math.cos(u) * math.sin(v), b * math.sin(u) * math.sin(v), c * math.cos(v))
            )
    return np.asarray(points)


def _cell_points(grid: GenericGrid, region_id: str, per_axis: int = 3, face_only: bool = False) -> np.ndarray:
    """Points at ``per_axis^3`` sub-cell centres of one region's bounds."""
    region = next(region for region in grid.regions if region.region_id == region_id)
    low = np.asarray(region.bounds_lo)
    high = np.asarray(region.bounds_hi)
    points = []
    for a in range(per_axis):
        for b in range(per_axis):
            for c in range(per_axis):
                if face_only and a != 0:
                    continue
                points.append(low + (np.asarray((a, b, c)) + 0.5) / per_axis * (high - low))
    return np.asarray(points)


def _observed_row(region: GenericRegion) -> GenericRegion:
    return replace(
        region,
        status=STATUS_NEEDS_FINE_SCAN,
        observed_surface_count=10,
        observed_fraction=0.3,
        structural_hypothesis="observed_surface",
        hypothesis_confidence=0.75,
        evidence_source="coarse_observation",
    )


def _rows_with(grid: GenericGrid, observed_ids) -> tuple[GenericRegion, ...]:
    wanted = set(observed_ids)
    return tuple(
        _observed_row(region) if region.region_id in wanted else region for region in grid.regions
    )


def _view(index: int, vector, targets, *, feasible=True, observed=True, count=1):
    return DirectionalViewRegion(
        direction_id=f"dir_o0_{index:02d}",
        direction_vector=vector,
        target_region_ids=tuple(targets),
        feasible=feasible,
        observed=observed,
        observation_count=count,
    )


def _full_views(count: int = 6, per_view: int = 2, targets=()):
    vectors = fibonacci_directions(count)
    return tuple(_view(index, vectors[index], targets, count=per_view) for index in range(count))


# --------------------------------------------------------------------------- #
# object frame
# --------------------------------------------------------------------------- #
class ObjectFrameTests(unittest.TestCase):
    def test_version_constants(self):
        self.assertEqual(FRAME_VERSION, "m5.generic.frame.1")
        self.assertEqual(REGION_TABLE_VERSION, "m5.generic.regions.1")

    def test_estimate_accepts_elongated_cloud(self):
        frame = estimate_object_frame_v2(_ellipsoid())
        self.assertEqual(frame.source, "pca")
        self.assertGreater(frame.confidence, 0.0)
        self.assertLessEqual(frame.confidence, 1.0)
        self.assertEqual(frame.version, 0)
        self.assertEqual(frame.frame_id, DEFAULT_FRAME_ID)

    def test_estimate_axes_are_orthonormal_and_right_handed(self):
        axes = np.asarray(estimate_object_frame_v2(_ellipsoid()).axes)
        for index in range(3):
            self.assertAlmostEqual(float(np.linalg.norm(axes[index])), 1.0, places=9)
        for first in range(3):
            for second in range(first + 1, 3):
                self.assertAlmostEqual(float(axes[first] @ axes[second]), 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.det(axes)), 1.0, places=9)

    def test_estimate_sign_convention_is_deterministic(self):
        points = _ellipsoid()
        first = estimate_object_frame_v2(points)
        second = estimate_object_frame_v2(points[::-1])
        for row_first, row_second in zip(first.axes, second.axes):
            for value, other in zip(row_first, row_second):
                self.assertAlmostEqual(value, other, places=9)
        for axis in first.axes[:2]:
            dominant = int(np.argmax(np.abs(axis)))
            self.assertGreater(axis[dominant], 0.0)

    def test_estimate_origin_and_extent_bound_every_point(self):
        points = _ellipsoid()
        frame = estimate_object_frame_v2(points)
        local = (points - np.asarray(frame.origin)) @ np.asarray(frame.axes).T
        half = 0.5 * np.asarray(frame.extent)
        self.assertTrue(np.all(local <= half + 1e-9))
        self.assertTrue(np.all(local >= -half - 1e-9))

    def test_estimate_too_few_points_falls_back_to_world(self):
        points = _ellipsoid(n_u=4, n_v=4)  # 16 points < 50
        frame = estimate_object_frame_v2(points)
        self.assertEqual(frame.source, "world")
        self.assertEqual(frame.confidence, 0.0)
        self.assertEqual(tuple(tuple(row) for row in frame.axes), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        for value, mean in zip(frame.origin, points.mean(axis=0)):
            self.assertAlmostEqual(value, float(mean), places=12)

    def test_estimate_collinear_cloud_falls_back_to_world(self):
        axis = np.linspace(-0.5, 0.5, 60)
        points = np.stack([axis, np.zeros_like(axis), np.zeros_like(axis)], axis=1)
        frame = estimate_object_frame_v2(points)
        self.assertEqual(frame.source, "world")
        self.assertEqual(frame.confidence, 0.0)

    def test_estimate_gravity_up_orients_the_fallback(self):
        points = _ellipsoid(n_u=4, n_v=4)
        frame = estimate_object_frame_v2(points, gravity_up=(0.0, 1.0, 0.0))
        self.assertEqual(frame.source, "world")
        for value, expected in zip(frame.axes[2], (0.0, 1.0, 0.0)):
            self.assertAlmostEqual(value, expected, places=9)
        self.assertAlmostEqual(float(np.linalg.det(np.asarray(frame.axes))), 1.0, places=9)

    def test_estimate_rejects_bad_arguments(self):
        points = _ellipsoid()
        with self.assertRaises(ValueError):
            estimate_object_frame_v2(points, min_pca_ratio=0.5)
        with self.assertRaises(ValueError):
            estimate_object_frame_v2(points, gravity_up=(0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            estimate_object_frame_v2(np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            estimate_object_frame_v2(np.zeros((3,)))
        with self.assertRaises(ValueError):
            estimate_object_frame_v2(np.full((60, 3), np.nan))

    def test_frame_validation_rejects_bad_tables(self):
        with self.assertRaises(ValueError):
            _frame(extent=(-0.1, 0.2, 0.3))
        with self.assertRaises(ValueError):
            ObjectFrameV2(
                origin=(0.0, 0.0, 0.0),
                axes=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
                extent=(0.1, 0.1, 0.1),
                confidence=0.5,
                source="pca",
                frame_id="o0",
                version=0,
            )
        with self.assertRaises(ValueError):
            ObjectFrameV2(
                origin=(0.0, 0.0, 0.0),
                axes=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                extent=(0.1, 0.1, 0.1),
                confidence=0.5,
                source="magic",
                frame_id="o0",
                version=0,
            )

    def test_frame_dict_roundtrip_is_json_safe(self):
        frame = _frame(12.0, frame_id="fus-a.2")
        restored = ObjectFrameV2.from_dict(json.loads(json.dumps(frame.as_dict())))
        self.assertEqual(restored, frame)
        self.assertTrue(restored.as_dict()["world_aligned"] is False)


class StableUpdateTests(unittest.TestCase):
    def test_rotation_of_identical_frames_is_zero(self):
        frame = _frame(0.0)
        self.assertAlmostEqual(rotation_deg_between(frame, frame), 0.0, places=9)

    def test_rotation_recovers_a_known_angle(self):
        self.assertAlmostEqual(rotation_deg_between(_frame(0.0), _frame(40.0)), 40.0, places=6)

    def test_rotation_ignores_proper_axis_flips(self):
        flipped = ObjectFrameV2(
            origin=(0.0, 0.0, 0.0),
            axes=((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
            extent=(0.4, 0.3, 0.2),
            confidence=0.5,
            source="pca",
            frame_id="o0",
            version=0,
        )
        self.assertAlmostEqual(rotation_deg_between(_frame(0.0), flipped), 0.0, places=6)

    def test_rotation_counts_axis_reordering_as_large(self):
        reordered = ObjectFrameV2(
            origin=(0.0, 0.0, 0.0),
            axes=((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            extent=(0.4, 0.3, 0.2),
            confidence=0.5,
            source="pca",
            frame_id="o0",
            version=0,
        )
        self.assertAlmostEqual(rotation_deg_between(_frame(0.0), reordered), 120.0, places=6)

    def test_stable_update_accepts_a_small_change(self):
        previous = _frame(0.0, version=3)
        updated = stable_update(previous, _frame(10.0))
        self.assertIsNot(updated, previous)
        self.assertEqual(updated.version, 4)
        self.assertEqual(updated.frame_id, previous.frame_id)
        self.assertEqual(updated.source, "pca")

    def test_stable_update_holds_on_large_rotation(self):
        previous = _frame(0.0, version=3)
        self.assertIs(stable_update(previous, _frame(40.0)), previous)

    def test_stable_update_holds_on_extent_change(self):
        previous = _frame(0.0, version=3)
        self.assertIs(stable_update(previous, _frame(0.0, extent=(0.6, 0.3, 0.2))), previous)

    def test_stable_update_holds_on_extent_change_from_flat_axis(self):
        previous = _frame(0.0, extent=(0.4, 0.0, 0.2), version=2)
        self.assertIs(stable_update(previous, _frame(0.0, extent=(0.4, 0.5, 0.2))), previous)

    def test_stable_update_does_not_relabel_a_fallback_as_pca(self):
        # The spec's "source=pca" applies to accepted PCA estimates; a degenerate
        # estimate that is accepted must keep saying it is a world fallback.
        previous = _frame(0.0, version=2)
        fallback = _frame(0.0, source="world", confidence=0.0)
        updated = stable_update(previous, fallback)
        self.assertEqual(updated.source, "world")
        self.assertEqual(updated.confidence, 0.0)
        self.assertEqual(updated.version, 3)

    def test_stable_update_rejects_cross_object_comparison(self):
        with self.assertRaises(ValueError):
            stable_update(_frame(0.0), _frame(0.0, frame_id="other"))
        with self.assertRaises(ValueError):
            stable_update(_frame(0.0), _frame(0.0), max_rotation_deg=-1.0)


# --------------------------------------------------------------------------- #
# grid and region ids
# --------------------------------------------------------------------------- #
class GridTests(unittest.TestCase):
    def test_region_ids_are_geometric_and_aircraft_free(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        self.assertEqual(len(grid.region_ids), 4)
        for region_id in grid.region_ids:
            self.assertRegex(region_id, REGION_ID_RE)
            lowered = region_id.lower()
            for token in AIRCRAFT_TOKENS:
                self.assertNotIn(token, lowered)

    def test_region_ids_are_stable_across_rebuilds(self):
        frame = _frame(0.0, extent=(1.0, 0.2, 0.25))
        first = build_generic_grid(frame)
        second = build_generic_grid(frame)
        self.assertEqual(first.region_ids, second.region_ids)
        restored = GenericGrid.from_dict(json.loads(json.dumps(first.to_dict())))
        self.assertEqual(restored.region_ids, first.region_ids)
        for region_id in first.region_ids:
            self.assertEqual(restored.region_bounds(region_id), first.region_bounds(region_id))

    def test_bins_adapt_to_elongated_versus_compact(self):
        elongated = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        compact = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        self.assertEqual(elongated.bins, (4, 1, 1))
        self.assertEqual(len(elongated.regions), 4)
        self.assertEqual(compact.bins, (4, 4, 4))
        self.assertEqual(len(compact.regions), 64)
        # The cell is sized from the object, so the elongated body gets 4 long
        # cells whose narrow axis is a single cell of height 0.2 while the
        # normalised x axis is 0.25 -> cells are never assumed cubic.
        self.assertNotEqual(elongated.cell_size[0], elongated.cell_size[1])
        self.assertAlmostEqual(elongated.cell_size[1], 0.2, places=9)
        self.assertAlmostEqual(elongated.cell_size[2], 0.25, places=9)

    def test_max_cells_and_resolution_floor_are_respected(self):
        capped = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)), max_cells_per_axis=2)
        self.assertEqual(capped.bins, (2, 1, 1))
        coarse = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)), resolution_m=0.5)
        self.assertEqual(coarse.bins, (1, 1, 1))
        with self.assertRaises(ValueError):
            build_generic_grid(_frame(0.0), max_cells_per_axis=0)
        with self.assertRaises(ValueError):
            build_generic_grid(_frame(0.0), resolution_m=0.0)

    def test_target_cell_m_pins_the_partition(self):
        pinned = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)), target_cell_m=0.5)
        self.assertEqual(pinned.bins, (2, 1, 1))
        with self.assertRaises(ValueError):
            build_generic_grid(_frame(0.0), target_cell_m=0.0)

    def test_assign_maps_a_cell_centre_to_its_own_index(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        centres = np.asarray([region.center for region in grid.regions])
        self.assertEqual(
            tuple(int(v) for v in grid.assign(centres)), tuple(range(len(grid.regions)))
        )

    def test_assign_clips_outside_points_and_drops_non_finite(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        far = np.asarray([[5.0, 5.0, 5.0], [-5.0, -5.0, -5.0], [np.nan, 0.0, 0.0]])
        self.assertEqual(tuple(int(v) for v in grid.assign(far)), (3, 0, -1))
        self.assertEqual(grid.assign(np.zeros((0, 3))).shape, (0,))

    def test_region_bounds_contain_the_centre_and_tile_the_extent(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        for region in grid.regions:
            low, high = np.asarray(region.bounds_lo), np.asarray(region.bounds_hi)
            centre = np.asarray(region.center)
            self.assertTrue(np.all(low <= centre) and np.all(centre <= high))
            self.assertTrue(np.all(high - low > 0.0))
        first_low = np.asarray(grid.regions[0].bounds_lo)
        last_high = np.asarray(grid.regions[-1].bounds_hi)
        self.assertAlmostEqual(first_low[0], -0.5, places=9)
        self.assertAlmostEqual(last_high[0], 0.5, places=9)

    def test_unknown_region_id_raises(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        with self.assertRaises(KeyError):
            grid.region_bounds("obj_o0_l0_9_9_9")

    def test_grid_rejects_inconsistent_regions(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        with self.assertRaises(ValueError):
            GenericGrid(
                frame=grid.frame,
                extent=grid.extent,
                bins=grid.bins,
                regions=grid.regions[:-1],
                resolution_m=grid.resolution_m,
                nominal_cell_m=grid.nominal_cell_m,
            )
        with self.assertRaises(TypeError):
            build_generic_grid("not a frame")
        data = grid.to_dict()
        data["region_table_version"] = "m5.generic.regions.0"
        with self.assertRaises(ValueError):
            GenericGrid.from_dict(data)

    def test_region_validation_rejects_mismatched_identity(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        row = grid.regions[0]
        with self.assertRaises(ValueError):
            replace(row, cell=(1, 0, 0))
        with self.assertRaises(ValueError):
            replace(row, status="NOT_A_STATUS")


# --------------------------------------------------------------------------- #
# evidence rows
# --------------------------------------------------------------------------- #
class RegionRowTests(unittest.TestCase):
    def test_no_points_means_all_unobserved(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        rows = build_generic_region_rows(grid)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row.status, STATUS_UNOBSERVED)
            self.assertEqual(row.observed_surface_count, 0)
            self.assertEqual(row.observed_fraction, 0.0)
            self.assertEqual(row.evidence_source, "structural_hypothesis")
            # Zero-surface cells carry a prior, never a high-confidence "part".
        self.assertGreater(row.hypothesis_confidence, 0.0)
        self.assertLess(row.hypothesis_confidence, 0.6)

    def test_fine_points_alone_never_promote_a_cell(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[2]
        rows = build_generic_region_rows(grid, fine_points_xyz=_cell_points(grid, region_id))
        row = next(item for item in rows if item.region_id == region_id)
        self.assertEqual(row.status, STATUS_UNOBSERVED)
        self.assertEqual(row.fine_support_ratio, 0.0)

    def test_thin_observation_is_only_coarse_observed(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[1]
        rows = build_generic_region_rows(grid, _cell_points(grid, region_id)[:1])
        row = next(item for item in rows if item.region_id == region_id)
        self.assertEqual(row.status, STATUS_COARSE_OBSERVED)
        self.assertLess(row.observed_fraction, 0.15)

    def test_dense_observation_without_fine_support_needs_fine_scan(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[1]
        rows = build_generic_region_rows(grid, _cell_points(grid, region_id))
        row = next(item for item in rows if item.region_id == region_id)
        self.assertEqual(row.status, STATUS_NEEDS_FINE_SCAN)
        self.assertAlmostEqual(row.observed_fraction, 1.0, places=9)
        self.assertEqual(row.fine_support_ratio, 0.0)

    def test_surface_plane_clears_the_occupancy_threshold(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[0]
        rows = build_generic_region_rows(grid, _cell_points(grid, region_id, face_only=True))
        row = next(item for item in rows if item.region_id == region_id)
        self.assertAlmostEqual(row.observed_fraction, 9.0 / 27.0, places=9)
        self.assertEqual(row.status, STATUS_NEEDS_FINE_SCAN)

    def test_fine_support_promotes_to_well_reconstructed(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[1]
        points = _cell_points(grid, region_id)
        rows = build_generic_region_rows(grid, points, fine_points_xyz=points)
        row = next(item for item in rows if item.region_id == region_id)
        self.assertEqual(row.status, STATUS_WELL_RECONSTRUCTED)
        self.assertAlmostEqual(row.fine_support_ratio, 1.0, places=9)
        self.assertEqual(row.evidence_source, "coarse_observation")

    def test_min_observed_blocks_promotion(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[1]
        points = _cell_points(grid, region_id)
        rows = build_generic_region_rows(grid, points, fine_points_xyz=points, min_observed=28)
        row = next(item for item in rows if item.region_id == region_id)
        self.assertEqual(row.status, STATUS_COARSE_OBSERVED)
        with self.assertRaises(ValueError):
            build_generic_region_rows(grid, points, min_observed=0)

    def test_previous_rows_carry_feasibility_and_revisit_state(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[1]
        previous = tuple(
            replace(
                region,
                feasible_candidate_count=3,
                rejected_candidate_count=2,
                revisit_count=1,
                last_visited_version=7,
            )
            if region.region_id == region_id
            else region
            for region in grid.regions
        )
        rows = build_generic_region_rows(grid, previous=previous)
        row = next(item for item in rows if item.region_id == region_id)
        self.assertEqual(row.feasible_candidate_count, 3)
        self.assertEqual(row.rejected_candidate_count, 2)
        self.assertEqual(row.revisit_count, 1)
        self.assertEqual(row.last_visited_version, 7)

    def test_blocked_status_survives_rebuilds(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        region_id = grid.region_ids[2]
        previous = tuple(
            replace(region, status=STATUS_BLOCKED) if region.region_id == region_id else region
            for region in grid.regions
        )
        without_points = build_generic_region_rows(grid, previous=previous)
        self.assertEqual(
            next(row for row in without_points if row.region_id == region_id).status, STATUS_BLOCKED
        )
        with_points = build_generic_region_rows(
            grid, _cell_points(grid, region_id), fine_points_xyz=_cell_points(grid, region_id), previous=previous
        )
        self.assertEqual(
            next(row for row in with_points if row.region_id == region_id).status, STATUS_BLOCKED
        )

    def test_rows_keep_the_grid_identity(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        rows = build_generic_region_rows(grid, _cell_points(grid, grid.region_ids[0]))
        self.assertEqual(tuple(row.region_id for row in rows), grid.region_ids)
        for row, template in zip(rows, grid.regions):
            self.assertEqual(row.cell, template.cell)
            self.assertEqual(row.center, template.center)
            self.assertEqual(row.bounds_lo, template.bounds_lo)
            self.assertEqual(row.level, 0)
            self.assertIsNone(row.parent_region_id)

    def test_duplicate_previous_ids_are_rejected(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        with self.assertRaises(ValueError):
            build_generic_region_rows(grid, previous=(grid.regions[0], grid.regions[0]))


# --------------------------------------------------------------------------- #
# probe specs
# --------------------------------------------------------------------------- #
class ProbeSpecTests(unittest.TestCase):
    def test_zero_surface_region_is_still_probeable(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        rows = build_generic_region_rows(grid)
        probes = generic_region_probe_specs(rows)
        self.assertEqual(len(probes), 4)
        for probe in probes:
            region = next(row for row in rows if row.region_id == probe.region_id)
            self.assertEqual(region.observed_surface_count, 0)
            self.assertGreaterEqual(len(probe.directions), 2)
            self.assertLessEqual(len(probe.directions), 4)
            for vector in probe.directions:
                self.assertAlmostEqual(math.hypot(*vector), 1.0, places=9)
            self.assertAlmostEqual(
                probe.priority,
                0.6 * (1.0 - region.observed_fraction)
                + 0.3 * region.hypothesis_confidence
                + 0.1 * (1.0 - region.fine_support_ratio),
                places=9,
            )

    def test_probe_order_is_deterministic_and_sorted(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        rows = build_generic_region_rows(grid)
        first = generic_region_probe_specs(rows, max_regions=8)
        second = generic_region_probe_specs(rows, max_regions=8)
        self.assertEqual([probe.region_id for probe in first], [probe.region_id for probe in second])
        keys = [(-probe.priority, probe.region_id) for probe in first]
        self.assertEqual(keys, sorted(keys))

    def test_probe_cap_and_empty_cap(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        rows = build_generic_region_rows(grid)
        self.assertEqual(len(generic_region_probe_specs(rows, max_regions=3)), 3)
        self.assertEqual(generic_region_probe_specs(rows, max_regions=0), ())
        with self.assertRaises(ValueError):
            generic_region_probe_specs(rows, max_regions=-1)

    def test_probe_skips_reconstructed_and_blocked_cells(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        rows = (
            replace(grid.regions[0], status=STATUS_WELL_RECONSTRUCTED, observed_surface_count=20),
            replace(grid.regions[1], status=STATUS_BLOCKED),
            grid.regions[2],
            grid.regions[3],
        )
        probes = generic_region_probe_specs(rows)
        ids = {probe.region_id for probe in probes}
        self.assertEqual(ids, {grid.region_ids[2], grid.region_ids[3]})

    def test_probe_directions_come_from_view_regions(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        rows = build_generic_region_rows(grid)
        target = grid.region_ids[0]
        views = (_view(0, (0.0, 1.0, 0.0), (target,)),)
        probe = next(
            item for item in generic_region_probe_specs(rows, views) if item.region_id == target
        )
        self.assertTrue(
            any(abs(float(np.dot(vector, (0.0, 1.0, 0.0)))) > 0.99 for vector in probe.directions)
        )

    def test_zero_surface_probe_is_not_filtered_by_prior_floor(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        rows = build_generic_region_rows(grid)
        # A high floor must not remove the cells with no surface yet: looking
        # there is the whole purpose of the probe.
        self.assertTrue(generic_region_probe_specs(rows, min_hypothesis=0.9))

    def test_probe_ignores_duplicate_view_directions(self):
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        rows = build_generic_region_rows(grid)
        target = grid.region_ids[1]
        views = (
            _view(0, (1.0, 0.0, 0.0), (target,)),
            _view(1, (0.0, 1.0, 0.0), (target,)),
            _view(2, (0.0, 1.0, 0.0), (target,)),
        )
        probe = next(
            item for item in generic_region_probe_specs(rows, views) if item.region_id == target
        )
        self.assertLessEqual(len(probe.directions), 4)
        for index, first in enumerate(probe.directions):
            for second in probe.directions[index + 1 :]:
                self.assertLess(abs(float(np.dot(first, second))), 1.0 - 1e-9)


# --------------------------------------------------------------------------- #
# coarse readiness
# --------------------------------------------------------------------------- #
class CoarseReadyTests(unittest.TestCase):
    def _compact(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        return grid, grid.region_ids

    def test_not_ready_without_any_feasible_direction(self):
        _, ids = self._compact()
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        rows = _rows_with(grid, ids[:62])
        views = tuple(_view(index, vector, ()) for index, vector in enumerate(fibonacci_directions(6)))
        views = tuple(replace(view, feasible=False) for view in views)
        ready, reasons, metrics = generic_coarse_ready(rows, views)
        self.assertFalse(ready)
        self.assertIn("no_feasible_directions", reasons)
        self.assertTrue(reasons)
        self.assertEqual(metrics["reachable_direction_count"], 0)

    def test_not_ready_with_low_direction_coverage(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:62])
        views = _full_views(6)
        views = tuple(replace(view, observed=False, observation_count=0) for view in views)
        ready, reasons, metrics = generic_coarse_ready(rows, views)
        self.assertFalse(ready)
        self.assertTrue(any(reason.startswith("insufficient_direction_coverage") for reason in reasons))
        self.assertEqual(metrics["direction_coverage"], 0.0)

    def test_low_confidence_unobserved_do_not_block_readiness(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:50])
        ready, reasons, metrics = generic_coarse_ready(rows, _full_views(6), extent_stability=0.95)
        # Zero-surface cells carry a capped prior; only measured/validated
        # structural gaps count as high value.
        self.assertEqual(metrics["high_value_unobserved_count"], 0)
        self.assertTrue(ready)
        self.assertEqual(reasons, ())

    def test_not_ready_with_insufficient_captures(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:62])
        ready, reasons, _ = generic_coarse_ready(rows, _full_views(5, per_view=1), extent_stability=0.95)
        self.assertFalse(ready)
        self.assertTrue(any(reason.startswith("insufficient_captures") for reason in reasons))

    def test_not_ready_with_unstable_extent(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:62])
        ready, reasons, _ = generic_coarse_ready(rows, _full_views(6), extent_stability=0.4)
        self.assertFalse(ready)
        self.assertTrue(any(reason.startswith("extent_unstable") for reason in reasons))

    def test_not_ready_when_over_budget(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:62])
        ready, reasons, metrics = generic_coarse_ready(rows, _full_views(6, per_view=3), extent_stability=0.95)
        self.assertFalse(ready)
        self.assertTrue(any(reason.startswith("coarse_budget_exhausted") for reason in reasons))
        self.assertEqual(metrics["captures_remaining"], 0)

    def test_ready_when_every_condition_is_met(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:62])
        ready, reasons, metrics = generic_coarse_ready(rows, _full_views(6), extent_stability=0.95)
        self.assertTrue(ready)
        self.assertEqual(reasons, ())
        self.assertTrue(all(metrics["conditions"].values()))
        self.assertEqual(metrics["captures"], 12)
        self.assertEqual(metrics["high_value_unobserved_count"], 0)

    def test_blocked_cells_are_excluded_from_coverage(self):
        grid, ids = self._compact()
        rows = list(_rows_with(grid, ids[:16]))
        for index in range(16, 20):
            rows[index] = replace(rows[index], status=STATUS_BLOCKED)
        ready, reasons, metrics = generic_coarse_ready(tuple(rows), _full_views(6), extent_stability=0.95)
        # 64 cells, 4 blocked -> 60 eligible, 16 observed; still not ready.
        self.assertFalse(ready)
        self.assertEqual(metrics["eligible_region_count"], 60)
        self.assertAlmostEqual(metrics["region_coverage"], 16.0 / 60.0, places=9)
        self.assertIn("insufficient_region_coverage:16/60", reasons)

    def test_metrics_and_reasons_are_json_safe(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:62])
        _, reasons, metrics = generic_coarse_ready(rows, _full_views(6), extent_stability=0.95)
        payload = json.dumps({"reasons": list(reasons), "metrics": metrics}, allow_nan=False)
        self.assertEqual(json.loads(payload)["metrics"]["region_count"], 64)

    def test_ready_rejects_bad_thresholds_and_types(self):
        grid, ids = self._compact()
        rows = _rows_with(grid, ids[:62])
        with self.assertRaises(ValueError):
            generic_coarse_ready(rows, _full_views(6), min_direction_coverage=1.5)
        with self.assertRaises(ValueError):
            generic_coarse_ready(rows, _full_views(6), max_remaining_high_value=-1)
        with self.assertRaises(TypeError):
            generic_coarse_ready(("not a row",), _full_views(6))


# --------------------------------------------------------------------------- #
# view regions
# --------------------------------------------------------------------------- #
class ViewRegionTests(unittest.TestCase):
    def test_fibonacci_directions_are_unit_and_deterministic(self):
        for count in (12, 16, 24):
            directions = fibonacci_directions(count)
            self.assertEqual(len(directions), count)
            self.assertEqual(directions, fibonacci_directions(count))
            for vector in directions:
                self.assertAlmostEqual(math.hypot(*vector), 1.0, places=12)
                self.assertLessEqual(abs(vector[2]), 1.0)
            self.assertLess(min(vector[2] for vector in directions), -0.5)
            self.assertGreater(max(vector[2] for vector in directions), 0.5)
        with self.assertRaises(ValueError):
            fibonacci_directions(0)
        with self.assertRaises(ValueError):
            fibonacci_directions(10_000)

    def test_view_regions_have_ids_and_targets(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        views = build_view_regions(grid, fibonacci_directions(12))
        self.assertEqual(len(views), 12)
        self.assertEqual(views[0].direction_id, "dir_o0_00")
        self.assertEqual(views[11].direction_id, "dir_o0_11")
        for view in views:
            self.assertTrue(view.target_region_ids)
            self.assertFalse(view.feasible)
            self.assertFalse(view.observed)
            self.assertEqual(view.observation_count, 0)

    def test_outward_side_rule_uses_the_cosine_threshold(self):
        # 4 x 1 x 1: only +x / -x directions see anything.
        grid = build_generic_grid(_frame(0.0, extent=(1.0, 0.2, 0.25)))
        views = build_view_regions(grid, ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
        plus_x = set(views[0].target_region_ids)
        minus_x = set(views[1].target_region_ids)
        self.assertEqual(plus_x, {grid.region_ids[2], grid.region_ids[3]})
        self.assertEqual(minus_x, {grid.region_ids[0], grid.region_ids[1]})
        self.assertEqual(views[2].target_region_ids, ())

    def test_origin_cell_is_visible_from_every_direction(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)), max_cells_per_axis=1)
        views = build_view_regions(grid, fibonacci_directions(12))
        for view in views:
            self.assertEqual(view.target_region_ids, grid.region_ids)

    def test_view_region_validation(self):
        with self.assertRaises(ValueError):
            DirectionalViewRegion(direction_id="d", direction_vector=(0.0, 0.0, 0.0), target_region_ids=())
        with self.assertRaises(ValueError):
            DirectionalViewRegion(
                direction_id="d", direction_vector=(1.0, 0.0, 0.0), target_region_ids=(), observation_count=-1
            )
        view = DirectionalViewRegion(
            direction_id="d", direction_vector=(2.0, 0.0, 0.0), target_region_ids=("a",)
        )
        self.assertEqual(view.direction_vector, (1.0, 0.0, 0.0))
        self.assertEqual(json.loads(json.dumps(view.as_dict()))["target_region_ids"], ["a"])


# --------------------------------------------------------------------------- #
# coarse model
# --------------------------------------------------------------------------- #
class CoarseModelTests(unittest.TestCase):
    def test_model_reports_frame_regions_and_readiness(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        rows = _rows_with(grid, grid.region_ids[:62])
        views = _full_views(6)
        payload = generic_coarse_model(
            grid.frame, rows, views, captures=12, extent_history=[grid.frame.extent, grid.frame.extent]
        )
        self.assertEqual(payload["frame_version"], FRAME_VERSION)
        self.assertEqual(payload["region_table_version"], REGION_TABLE_VERSION)
        self.assertEqual(payload["frame_id"], DEFAULT_FRAME_ID)
        self.assertEqual(payload["region_count"], 64)
        self.assertEqual(sum(payload["counts_by_status"].values()), 64)
        self.assertEqual(len(payload["unobserved_region_ids"]), 2)
        self.assertEqual(payload["blocked_region_ids"], [])
        self.assertTrue(payload["ready"])
        self.assertEqual(payload["ready_reasons"], [])
        self.assertTrue(payload["extent_stability_measured"])
        self.assertEqual(json.loads(json.dumps(payload, allow_nan=False))["origin"], payload["origin"])

    def test_model_records_that_stability_was_not_measured(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        payload = generic_coarse_model(grid.frame, build_generic_region_rows(grid), (), captures=0)
        self.assertFalse(payload["extent_stability_measured"])
        self.assertEqual(payload["extent_history_length"], 0)
        self.assertEqual(payload["extent_stability"], 1.0)
        self.assertFalse(payload["ready"])
        self.assertTrue(payload["ready_reasons"])

    def test_model_uses_the_extent_history_for_stability(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        rows = _rows_with(grid, grid.region_ids[:62])
        payload = generic_coarse_model(
            grid.frame,
            rows,
            _full_views(6),
            captures=12,
            extent_history=[(0.3, 0.3, 0.3), (0.6, 0.3, 0.3)],
        )
        self.assertFalse(payload["ready"])
        self.assertTrue(any(reason.startswith("extent_unstable") for reason in payload["ready_reasons"]))
        self.assertEqual(payload["extent_stability"], 0.0)

    def test_model_is_json_safe_for_a_degenerate_object(self):
        points = np.zeros((60, 3))
        frame = estimate_object_frame_v2(points)
        self.assertEqual(frame.source, "world")
        grid = build_generic_grid(frame)
        rows = build_generic_region_rows(grid, points)
        payload = generic_coarse_model(frame, rows, (), captures=2, extent_history=[frame.extent])
        text = json.dumps(payload, allow_nan=False)
        self.assertNotIn("NaN", text)
        self.assertEqual(payload["region_count"], 1)

    def test_model_rejects_bad_types(self):
        grid = build_generic_grid(_frame(0.0, extent=(0.3, 0.3, 0.3)))
        with self.assertRaises(TypeError):
            generic_coarse_model("not a frame", (), (), captures=0)
        with self.assertRaises(ValueError):
            generic_coarse_model(grid.frame, (), (), captures=-1)


if __name__ == "__main__":
    unittest.main()
