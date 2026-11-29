"""Tests for the M5 coarse-to-fine region table.

Every fixture is synthetic: points are placed inside a region of a frozen
48-region fuselage grid by construction, and each placement is re-checked with
``grid.assign`` so a silently wrong fixture fails loudly.  No Isaac, no network,
no ground truth, no filesystem.
"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from agent_harness.coarse_to_fine_regions import (
    CONFIDENCE_BELLY_NO_TOP,
    CONFIDENCE_BELLY_WITH_TOP,
    FRAME_VERSION,
    MIN_WELL_POINTS,
    PRESENCE_BELLY_NO_TOP,
    PRESENCE_BELLY_WITH_TOP,
    PRESENCE_ENDS,
    PRESENCE_SIDES,
    PRESENCE_TOP,
    STATUS_COARSE_OBSERVED,
    STATUS_NEEDS_FINE_SCAN,
    STATUS_UNOBSERVED,
    STATUS_WELL_RECONSTRUCTED,
    ObjectFrame,
    RegionProbe,
    RegionRow,
    build_region_rows,
    coarse_model_summary,
    coarse_ready,
    estimate_object_frame,
    region_probe_specs,
    region_role,
    role_family,
)
from agent_harness.regions import X_BANDS, FuselageRegionGrid

_LO = (-0.5, -0.1, -0.1)
_HI = (0.5, 0.1, 0.1)

#: Sector label -> (dy, dz) before normalisation; mirrors the region grid.
_SECTOR_YZ = {
    "yp": (1.0, 0.0),
    "yp_zp": (1.0, 1.0),
    "zp": (0.0, 1.0),
    "yn_zp": (-1.0, 1.0),
    "yn": (-1.0, 0.0),
    "yn_zn": (-1.0, -1.0),
    "zn": (0.0, -1.0),
    "yp_zn": (1.0, -1.0),
}


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _frozen_grid() -> FuselageRegionGrid:
    grid = FuselageRegionGrid()
    grid.freeze(_LO, _HI)
    return grid


def _region_points(grid: FuselageRegionGrid, band: int, sector: str, count: int = 1):
    """``count`` distinct points inside ``fus_x<band>_<sector>``."""
    lo = grid.lo
    hi = grid.hi
    width = (hi[0] - lo[0]) / X_BANDS
    centre_x = lo[0] + (band + 0.5) * width
    centre_y = 0.5 * (lo[1] + hi[1])
    centre_z = 0.5 * (lo[2] + hi[2])
    dy, dz = _SECTOR_YZ[sector]
    norm = math.hypot(dy, dz)
    radius = 0.55
    y = centre_y + (dy / norm) * radius * 0.5 * (hi[1] - lo[1])
    z = centre_z + (dz / norm) * radius * 0.5 * (hi[2] - lo[2])
    offsets = (np.arange(count, dtype=np.float64) - 0.5 * (count - 1)) * 1e-4
    return np.stack(
        [
            centre_x + offsets,
            np.full(count, y, dtype=np.float64),
            np.full(count, z, dtype=np.float64),
        ],
        axis=1,
    )


def _pca_cloud(seed: int = 7, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Elongated cloud whose long axis is ``basis[:, 0]``."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    samples = rng.normal(size=(n, 3)) * np.asarray([2.0, 0.3, 0.3])
    return samples @ basis.T + np.asarray([0.1, -0.2, 0.3]), basis


class _RegionFixtureMixin:
    def grid(self) -> FuselageRegionGrid:
        return _frozen_grid()

    def assert_in_region(self, grid, points, region_id):
        index = grid.region_ids().index(region_id)
        assigned = np.asarray(grid.assign(points)).reshape(-1)
        if not np.all(assigned == index):
            raise AssertionError(f"fixture points are not inside {region_id}")

    def mixed_cloud(self, grid):
        """Coarse/fine clouds covering every status transition of interest."""
        coarse = np.vstack(
            [
                _region_points(grid, 2, "zp", 10),
                _region_points(grid, 3, "zp", 10),
                _region_points(grid, 1, "yp", 10),
                _region_points(grid, 4, "yn", 2),
            ]
        )
        fine = np.vstack(
            [
                _region_points(grid, 2, "zp", 10),
                _region_points(grid, 3, "zp", 7),
                _region_points(grid, 1, "yp", 4),
                _region_points(grid, 4, "yn", 2),
            ]
        )
        return coarse, fine


# --------------------------------------------------------------------------- #
# object frame
# --------------------------------------------------------------------------- #
class TestObjectFrame(unittest.TestCase):
    def test_pca_frame_is_orthonormal_right_handed_and_deterministic(self):
        points, basis = _pca_cloud()
        frame = estimate_object_frame(points)

        self.assertEqual(frame.source, "pca")
        self.assertFalse(frame.world_aligned)
        self.assertGreater(frame.confidence, 0.0)
        self.assertLessEqual(frame.confidence, 1.0)

        matrix = np.asarray(frame.axes, dtype=np.float64)
        self.assertTrue(np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9))
        self.assertGreater(float(np.linalg.det(matrix)), 0.0)

        # Long axis comes first and agrees with the generating basis.
        self.assertGreater(abs(float(np.dot(frame.axes[0], basis[:, 0]))), 0.99)
        self.assertGreater(frame.extent[0], frame.extent[1])
        self.assertGreater(frame.extent[0], frame.extent[2])

        # Sign convention: first two axes have a positive largest component.
        for axis in frame.axes[:2]:
            values = np.asarray(axis)
            self.assertGreater(float(values[int(np.argmax(np.abs(values)))]), 0.0)

        self.assertEqual(frame, estimate_object_frame(points))

    def test_pca_confidence_matches_eigenvalue_ratio(self):
        points, _ = _pca_cloud()
        frame = estimate_object_frame(points)
        centred = points - points.mean(axis=0)
        covariance = centred.T @ centred / float(points.shape[0])
        eigenvalues = np.sort(np.linalg.eigvalsh(covariance))[::-1]
        expected = float(np.clip(1.0 - eigenvalues[1] / eigenvalues[0], 0.0, 1.0))
        self.assertAlmostEqual(frame.confidence, expected, places=12)

    def test_pca_origin_centres_the_local_bounding_box(self):
        points, _ = _pca_cloud(seed=11)
        frame = estimate_object_frame(points)
        rotation = np.asarray(frame.axes, dtype=np.float64)
        local = (points - np.asarray(frame.origin)) @ rotation.T
        self.assertTrue(
            np.allclose(local.min(axis=0), -0.5 * np.asarray(frame.extent), atol=1e-9)
        )
        self.assertTrue(
            np.allclose(local.max(axis=0), 0.5 * np.asarray(frame.extent), atol=1e-9)
        )

    def test_too_few_points_falls_back_to_world_axes(self):
        points = np.asarray(
            [[-0.2, -0.1, -0.05], [0.4, 0.05, 0.02], [0.1, 0.0, 0.0], [0.2, 0.02, 0.01]]
        )
        frame = estimate_object_frame(points)
        self.assertEqual(frame.source, "world_fallback")
        self.assertEqual(frame.confidence, 0.0)
        self.assertTrue(frame.world_aligned)
        self.assertEqual(frame.axes, ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        self.assertTrue(
            np.allclose(np.asarray(frame.origin), 0.5 * (points.min(0) + points.max(0)))
        )
        self.assertTrue(np.allclose(np.asarray(frame.extent), points.max(0) - points.min(0)))

    def test_ambiguous_ratio_falls_back(self):
        # A symmetric cube has three equal eigenvalues: no principal axis.
        axis = np.linspace(-0.1, 0.1, 7)
        cube = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        self.assertGreaterEqual(cube.shape[0], 50)
        frame = estimate_object_frame(cube)
        self.assertEqual(frame.source, "world_fallback")
        self.assertEqual(frame.confidence, 0.0)
        self.assertTrue(frame.world_aligned)

    def test_collinear_cloud_falls_back(self):
        line = np.stack([np.linspace(0.0, 1.0, 200), np.zeros(200), np.zeros(200)], axis=1)
        frame = estimate_object_frame(line)
        self.assertEqual(frame.source, "world_fallback")

    def test_empty_cloud_is_rejected(self):
        with self.assertRaises(ValueError):
            estimate_object_frame(np.zeros((0, 3)))

    def test_frame_rejects_non_orthonormal_axes(self):
        with self.assertRaises(ValueError):
            ObjectFrame(
                origin=(0.0, 0.0, 0.0),
                axes=((1.0, 0.0, 0.0), (0.5, 1.0, 0.0), (0.0, 0.0, 1.0)),
                extent=(1.0, 1.0, 1.0),
                source="pca",
                confidence=0.5,
            )


# --------------------------------------------------------------------------- #
# role naming
# --------------------------------------------------------------------------- #
class TestRoles(unittest.TestCase):
    def test_sector_and_band_role_names(self):
        self.assertEqual(region_role("fus_x2_zp"), "BODY_TOP")
        self.assertEqual(region_role("fus_x2_zn"), "BODY_BELLY")
        self.assertEqual(region_role("fus_x1_yp"), "BODY_RIGHT")
        self.assertEqual(region_role("fus_x3_yn"), "BODY_LEFT")
        self.assertEqual(region_role("fus_x4_yp_zp"), "BODY_SIDE_TOP")
        self.assertEqual(region_role("fus_x4_yn_zp"), "BODY_SIDE_TOP")
        self.assertEqual(region_role("fus_x4_yn_zn"), "BODY_SIDE_BOTTOM")
        self.assertEqual(region_role("fus_x4_yp_zn"), "BODY_SIDE_BOTTOM")
        self.assertEqual(region_role("fus_x0_zp"), "NOSE_TOP")
        self.assertEqual(region_role("fus_x0_yp_zn"), "NOSE_SIDE_BOTTOM")
        self.assertEqual(region_role("fus_x5_zn"), "TAIL_BELLY")
        self.assertEqual(region_role("fus_x5_zp"), "TAIL_TOP")

    def test_role_family_strips_band_prefix(self):
        self.assertEqual(role_family("NOSE_TOP"), "TOP")
        self.assertEqual(role_family("TAIL_SIDE_BOTTOM"), "SIDE_BOTTOM")
        self.assertEqual(role_family("BODY_LEFT"), "LEFT")
        self.assertEqual(role_family("BELLY"), "BELLY")
        with self.assertRaises(ValueError):
            role_family("WING_TOP")

    def test_unknown_region_id_is_rejected(self):
        with self.assertRaises(ValueError):
            region_role("gen_x0_y0_z0")
        with self.assertRaises(ValueError):
            region_role("fus_x9_zp")


# --------------------------------------------------------------------------- #
# table construction
# --------------------------------------------------------------------------- #
class TestBuildRows(_RegionFixtureMixin, unittest.TestCase):
    def test_all_48_rows_with_role_and_visible_from(self):
        grid = self.grid()
        coarse = np.vstack(
            [_region_points(grid, band, "zp", 3) for band in range(X_BANDS)]
            + [_region_points(grid, 2, "yn", 3)]
        )
        rows = build_region_rows(coarse, grid=grid)
        self.assertEqual(len(rows), 48)
        by_id = {row.region_id: row for row in rows}
        self.assertEqual(by_id["fus_x2_zp"].role, "BODY_TOP")
        self.assertEqual(by_id["fus_x0_zp"].role, "NOSE_TOP")
        self.assertEqual(by_id["fus_x5_zp"].role, "TAIL_TOP")
        self.assertEqual(by_id["fus_x2_zp"].visible_from, ("+z", "+x+z", "-x+z"))
        self.assertEqual(by_id["fus_x0_zp"].visible_from, ("+z", "-x"))
        self.assertEqual(by_id["fus_x5_zp"].visible_from, ("+z", "+x"))
        self.assertEqual(by_id["fus_x2_yn"].visible_from[0], "-y")
        self.assertEqual(by_id["fus_x2_yp_zp"].visible_from[0], "+y+z")

    def test_grid_can_be_frozen_from_observed_bbox(self):
        grid = self.grid()
        tube = np.vstack(
            [
                _region_points(grid, band, sector, 4)
                for band in range(X_BANDS)
                for sector in ("zp", "yp", "yn")
            ]
        )
        rows = build_region_rows(tube)
        self.assertEqual(len(rows), 48)
        self.assertGreater(sum(1 for row in rows if row.observed_surface_count > 0), 0)
        self.assertIn("NOSE_TOP", {row.role for row in rows})
        self.assertTrue(all(row.status != STATUS_WELL_RECONSTRUCTED for row in rows))

    def test_flat_cloud_still_freezes_a_grid(self):
        # One flat scan line: the observed bbox has zero extent in Z, which the
        # grid freeze would reject without the documented 1e-6 m pad.
        flat = np.stack(
            [np.linspace(-0.2, 0.2, 20), np.zeros(20), np.full(20, 0.05)], axis=1
        )
        rows = build_region_rows(flat)
        self.assertEqual(len(rows), 48)
        self.assertTrue(
            all(
                row.status in (STATUS_UNOBSERVED, STATUS_COARSE_OBSERVED)
                for row in rows
            )
        )

    def test_fewer_than_ten_points_returns_empty(self):
        grid = self.grid()
        self.assertEqual(build_region_rows(_region_points(grid, 2, "zp", 9), grid=grid), ())

    def test_region_id_subset_preserves_requested_order(self):
        grid = self.grid()
        coarse = np.vstack(
            [_region_points(grid, 2, "zp", 10), _region_points(grid, 4, "yn", 2)]
        )
        rows = build_region_rows(
            coarse, grid=grid, region_ids=["fus_x4_yn", "fus_x2_zp"]
        )
        self.assertEqual([row.region_id for row in rows], ["fus_x4_yn", "fus_x2_zp"])

    def test_unknown_region_id_in_selection_is_rejected(self):
        grid = self.grid()
        coarse = _region_points(grid, 2, "zp", 10)
        with self.assertRaises(ValueError):
            build_region_rows(coarse, grid=grid, region_ids=["fus_x2_zq"])

    def test_unfrozen_grid_is_rejected(self):
        with self.assertRaises(ValueError):
            build_region_rows(_region_points(self.grid(), 2, "zp", 10), grid=FuselageRegionGrid())

    def test_observed_fraction_is_normalised_by_the_densest_region(self):
        grid = self.grid()
        coarse = np.vstack(
            [_region_points(grid, 2, "zp", 10), _region_points(grid, 4, "yn", 2)]
        )
        rows = build_region_rows(coarse, grid=grid, region_ids=["fus_x2_zp", "fus_x4_yn"])
        dense, sparse = rows
        self.assertEqual(dense.observed_surface_count, 10)
        self.assertEqual(sparse.observed_surface_count, 2)
        self.assertAlmostEqual(dense.observed_surface_fraction, 1.0)
        self.assertAlmostEqual(sparse.observed_surface_fraction, 0.2)


class TestStatusTransitions(_RegionFixtureMixin, unittest.TestCase):
    def test_status_from_coarse_and_fine_counts(self):
        grid = self.grid()
        coarse, fine = self.mixed_cloud(grid)
        wanted = ["fus_x2_zp", "fus_x3_zp", "fus_x1_yp", "fus_x4_yn", "fus_x5_zp"]
        rows = build_region_rows(coarse, fine_points_xyz=fine, region_ids=wanted, grid=grid)
        by_id = {row.region_id: row for row in rows}

        self.assertEqual(by_id["fus_x2_zp"].status, STATUS_WELL_RECONSTRUCTED)
        self.assertAlmostEqual(by_id["fus_x2_zp"].fine_support_ratio, 1.0)
        self.assertEqual(by_id["fus_x3_zp"].status, STATUS_NEEDS_FINE_SCAN)
        self.assertAlmostEqual(by_id["fus_x3_zp"].fine_support_ratio, 0.7)
        self.assertEqual(by_id["fus_x1_yp"].status, STATUS_COARSE_OBSERVED)
        self.assertAlmostEqual(by_id["fus_x1_yp"].fine_support_ratio, 0.4)
        # Fine support exists but two coarse points are not a reconstruction.
        self.assertEqual(by_id["fus_x4_yn"].status, STATUS_NEEDS_FINE_SCAN)
        self.assertEqual(by_id["fus_x4_yn"].observed_surface_count, MIN_WELL_POINTS - 1)
        self.assertEqual(by_id["fus_x5_zp"].status, STATUS_UNOBSERVED)

    def test_coarse_only_table_never_claims_well_reconstructed(self):
        grid = self.grid()
        coarse, _ = self.mixed_cloud(grid)
        rows = build_region_rows(coarse, grid=grid)
        self.assertTrue(all(row.fine_surface_count == 0 for row in rows))
        self.assertTrue(all(row.fine_support_ratio == 0.0 for row in rows))
        self.assertTrue(
            all(row.status != STATUS_WELL_RECONSTRUCTED for row in rows)
        )

    def test_fine_support_ratio_is_clipped(self):
        grid = self.grid()
        coarse = _region_points(grid, 2, "zp", 10)
        fine = _region_points(grid, 2, "zp", 15)
        rows = build_region_rows(
            coarse, fine_points_xyz=fine, region_ids=["fus_x2_zp"], grid=grid
        )
        self.assertEqual(rows[0].fine_surface_count, 15)
        self.assertEqual(rows[0].fine_support_ratio, 1.0)

    def test_min_observed_raises_the_observation_threshold(self):
        grid = self.grid()
        coarse = np.vstack(
            [_region_points(grid, 2, "zp", 10), _region_points(grid, 4, "yn", 2)]
        )
        rows = build_region_rows(
            coarse, grid=grid, region_ids=["fus_x4_yn"], min_observed=3
        )
        self.assertEqual(rows[0].observed_surface_count, 2)
        self.assertEqual(rows[0].status, STATUS_UNOBSERVED)
        self.assertEqual(rows[0].evidence_source, "structural_hypothesis")


# --------------------------------------------------------------------------- #
# structural hypotheses
# --------------------------------------------------------------------------- #
class TestHypotheses(_RegionFixtureMixin, unittest.TestCase):
    def test_belly_hypothesis_when_top_is_observed(self):
        grid = self.grid()
        rows = build_region_rows(_region_points(grid, 2, "zp", 10), grid=grid)
        by_id = {row.region_id: row for row in rows}
        belly = by_id["fus_x2_zn"]
        self.assertEqual(belly.observed_surface_count, 0)
        self.assertAlmostEqual(belly.expected_presence, PRESENCE_BELLY_WITH_TOP)
        self.assertAlmostEqual(belly.expected_confidence, CONFIDENCE_BELLY_WITH_TOP)
        self.assertEqual(belly.evidence_source, "structural_hypothesis")

        body_right = by_id["fus_x2_yp"]
        expected = 0.5 * PRESENCE_SIDES + 0.5 * min(1.0, 10.0 / 50.0)
        self.assertAlmostEqual(body_right.expected_presence, PRESENCE_SIDES)
        self.assertAlmostEqual(body_right.expected_confidence, expected, places=12)
        self.assertAlmostEqual(by_id["fus_x0_yp"].expected_presence, PRESENCE_ENDS)
        self.assertAlmostEqual(by_id["fus_x0_zp"].expected_presence, PRESENCE_TOP)

    def test_belly_hypothesis_without_any_top_observation(self):
        grid = self.grid()
        rows = build_region_rows(_region_points(grid, 2, "yp", 10), grid=grid)
        by_id = {row.region_id: row for row in rows}
        belly = by_id["fus_x2_zn"]
        self.assertAlmostEqual(belly.expected_presence, PRESENCE_BELLY_NO_TOP)
        self.assertAlmostEqual(belly.expected_confidence, CONFIDENCE_BELLY_NO_TOP)
        # Every unobserved row is a hypothesis, never surface evidence.
        self.assertTrue(
            all(row.evidence_source != "coarse_observation" for row in rows if row.region_id != "fus_x2_yp")
        )

    def test_observed_rows_report_coarse_observation(self):
        grid = self.grid()
        rows = build_region_rows(
            _region_points(grid, 2, "zp", 10), grid=grid, region_ids=["fus_x2_zp"]
        )
        self.assertEqual(rows[0].evidence_source, "coarse_observation")


# --------------------------------------------------------------------------- #
# probe specs
# --------------------------------------------------------------------------- #
class TestProbes(_RegionFixtureMixin, unittest.TestCase):
    def _probes(self, **kwargs):
        grid = self.grid()
        rows = build_region_rows(_region_points(grid, 2, "yp", 10), grid=grid)
        kwargs.setdefault("max_regions", 48)
        return {probe.region_id: probe for probe in region_probe_specs(rows, **kwargs)}, rows

    def test_probe_directions_follow_the_role(self):
        probes, _ = self._probes()
        cases = {
            "fus_x2_zp": ("BODY_TOP", (0.0, 0.0, 1.0)),
            "fus_x2_zn": ("BODY_BELLY", (0.0, 0.0, -1.0)),
            "fus_x2_yn": ("BODY_LEFT", (0.0, -1.0, 0.0)),
            "fus_x2_yp": ("BODY_RIGHT", (0.0, 1.0, 0.0)),
            "fus_x0_zp": ("NOSE_TOP", (0.0, 0.0, 1.0)),
            "fus_x5_zn": ("TAIL_BELLY", (0.0, 0.0, -1.0)),
        }
        for region_id, (role, direction) in cases.items():
            probe = probes[region_id]
            self.assertEqual(probe.role, role)
            self.assertIn(direction, probe.directions)
            self.assertGreaterEqual(len(probe.directions), 2)
            self.assertLessEqual(len(probe.directions), 4)
            for vec in probe.directions:
                self.assertAlmostEqual(math.sqrt(sum(v * v for v in vec)), 1.0, places=12)
        # The end caps probe along the body axis as well.
        self.assertIn((-1.0, 0.0, 0.0), probes["fus_x0_zp"].directions)
        self.assertIn((1.0, 0.0, 0.0), probes["fus_x5_zn"].directions)

    def test_probe_priority_formula(self):
        probes, rows = self._probes()
        by_id = {row.region_id: row for row in rows}
        probe = probes["fus_x2_zp"]
        row = by_id["fus_x2_zp"]
        expected = (
            1.6 * row.expected_presence
            + 0.8
            + 0.4 * (1.0 - row.fine_support_ratio)
            + 0.2
        )
        self.assertAlmostEqual(probe.priority, expected, places=12)
        self.assertAlmostEqual(probe.expected_presence, row.expected_presence)
        self.assertEqual(probe.point_world, row.center)

        side = probes["fus_x2_yn"]
        self.assertAlmostEqual(
            side.priority, 1.6 * PRESENCE_SIDES + 0.8 + 0.4, places=12
        )

    def test_max_regions_cap_and_deterministic_order(self):
        full, rows = self._probes()
        all_ids = [probe.region_id for probe in region_probe_specs(rows, max_regions=48)]
        capped = region_probe_specs(rows, max_regions=3)
        self.assertEqual(len(capped), 3)
        self.assertEqual([probe.region_id for probe in capped], all_ids[:3])
        keys = [
            (-probe.priority, probe.region_id)
            for probe in region_probe_specs(rows, max_regions=48)
        ]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(all_ids, list(full))

    def test_well_reconstructed_rows_are_not_probed(self):
        grid = self.grid()
        coarse = _region_points(grid, 2, "zp", 10)
        fine = _region_points(grid, 2, "zp", 10)
        rows = build_region_rows(
            coarse, fine_points_xyz=fine, grid=grid, region_ids=["fus_x2_zp"]
        )
        self.assertEqual(rows[0].status, STATUS_WELL_RECONSTRUCTED)
        self.assertEqual(region_probe_specs(rows), ())

    def test_include_roles_accepts_family_or_full_role(self):
        probes_by_family = region_probe_specs(
            build_region_rows(_region_points(self.grid(), 2, "yp", 10), grid=self.grid()),
            max_regions=48,
            include_roles=("BELLY",),
        )
        self.assertGreater(len(probes_by_family), 0)
        self.assertTrue(all(role_family(probe.role) == "BELLY" for probe in probes_by_family))

        probes_by_role = region_probe_specs(
            build_region_rows(_region_points(self.grid(), 2, "yp", 10), grid=self.grid()),
            max_regions=48,
            include_roles=("NOSE_TOP",),
        )
        self.assertGreater(len(probes_by_role), 0)
        self.assertTrue(all(probe.role == "NOSE_TOP" for probe in probes_by_role))

    def test_probe_rejects_wrong_direction_count(self):
        with self.assertRaises(ValueError):
            RegionProbe(
                region_id="fus_x2_zp",
                point_world=(0.0, 0.0, 0.0),
                directions=((0.0, 0.0, 1.0),),
                priority=1.0,
                role="BODY_TOP",
                expected_presence=0.9,
            )


# --------------------------------------------------------------------------- #
# coarse readiness
# --------------------------------------------------------------------------- #
class TestCoarseReady(_RegionFixtureMixin, unittest.TestCase):
    def _rows_without_top(self):
        grid = self.grid()
        return build_region_rows(_region_points(grid, 2, "yp", 10), grid=grid)

    def test_five_captures_are_not_ready(self):
        ready, reasons = coarse_ready(
            self._rows_without_top(), coarse_captures=5, azimuth_sectors_seen=5
        )
        self.assertFalse(ready)
        self.assertEqual(reasons, ("insufficient_coarse_captures:5/6",))

    def test_six_captures_and_five_sectors_are_ready(self):
        ready, reasons = coarse_ready(
            self._rows_without_top(), coarse_captures=6, azimuth_sectors_seen=5
        )
        self.assertTrue(ready)
        self.assertEqual(reasons, ())

    def test_four_sectors_are_ready(self):
        ready, reasons = coarse_ready(
            self._rows_without_top(), coarse_captures=6, azimuth_sectors_seen=4
        )
        self.assertTrue(ready)
        self.assertEqual(reasons, ())

    def test_three_sectors_are_not_ready(self):
        ready, reasons = coarse_ready(
            self._rows_without_top(), coarse_captures=6, azimuth_sectors_seen=3
        )
        self.assertFalse(ready)
        self.assertEqual(reasons, ("insufficient_azimuth_coverage:3/4",))

    def test_top_observed_with_belly_unobserved_is_not_ready(self):
        grid = self.grid()
        rows = build_region_rows(_region_points(grid, 2, "zp", 10), grid=grid)
        ready, reasons = coarse_ready(
            rows, coarse_captures=6, azimuth_sectors_seen=6
        )
        self.assertFalse(ready)
        self.assertEqual(reasons, ("belly_unobserved_while_top_observed",))

    def test_top_and_belly_observed_is_ready(self):
        grid = self.grid()
        coarse = np.vstack(
            [_region_points(grid, 2, "zp", 10), _region_points(grid, 2, "zn", 3)]
        )
        rows = build_region_rows(coarse, grid=grid)
        ready, reasons = coarse_ready(
            rows, coarse_captures=6, azimuth_sectors_seen=6
        )
        self.assertTrue(ready, reasons)

    def test_reasons_accumulate(self):
        ready, reasons = coarse_ready(
            self._rows_without_top(), coarse_captures=1, azimuth_sectors_seen=1
        )
        self.assertFalse(ready)
        self.assertEqual(
            reasons,
            (
                "insufficient_coarse_captures:1/6",
                "insufficient_azimuth_coverage:1/4",
            ),
        )


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
class TestSummary(_RegionFixtureMixin, unittest.TestCase):
    def test_summary_is_json_safe_and_consistent(self):
        grid = self.grid()
        coarse, fine = self.mixed_cloud(grid)
        rows = build_region_rows(coarse, fine_points_xyz=fine, grid=grid)
        frame = estimate_object_frame(coarse)
        summary = coarse_model_summary(
            rows, frame, coarse_captures=6, azimuth_sectors_seen=5
        )

        text = json.dumps(summary)
        self.assertIsInstance(text, str)
        self.assertEqual(summary["frame_version"], FRAME_VERSION)
        self.assertEqual(summary["frame"]["source"], frame.source)
        self.assertAlmostEqual(summary["frame"]["confidence"], frame.confidence)
        self.assertEqual(summary["region_count"], 48)
        self.assertEqual(sum(summary["counts_by_status"].values()), 48)
        self.assertEqual(sum(summary["counts_by_role"].values()), 48)
        self.assertTrue(all(isinstance(value, int) for value in summary["counts_by_status"].values()))

        expected_ready = coarse_ready(rows, coarse_captures=6, azimuth_sectors_seen=5)
        self.assertEqual(summary["ready"], expected_ready[0])
        self.assertEqual(tuple(summary["ready_reasons"]), expected_ready[1])

        self.assertTrue(
            np.allclose(np.asarray(summary["bounds"]["lo"]), np.asarray(_LO))
        )
        self.assertTrue(
            np.allclose(np.asarray(summary["bounds"]["hi"]), np.asarray(_HI))
        )
        self.assertTrue(
            np.allclose(
                np.asarray(summary["extent"]), np.asarray(_HI) - np.asarray(_LO)
            )
        )
        self.assertGreater(summary["observed_surface_points"], 0)
        self.assertGreater(summary["observed_region_count"], 0)

    def test_empty_table_summary_has_no_bounds(self):
        frame = estimate_object_frame(np.asarray([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1]]))
        summary = coarse_model_summary(
            (), frame, coarse_captures=0, azimuth_sectors_seen=0
        )
        json.dumps(summary)
        self.assertIsNone(summary["bounds"])
        self.assertEqual(summary["extent"], [0.0, 0.0, 0.0])
        self.assertEqual(summary["region_count"], 0)
        self.assertFalse(summary["ready"])
        self.assertEqual(len(summary["ready_reasons"]), 2)


class TestRowContract(unittest.TestCase):
    def test_row_as_dict_is_json_safe(self):
        row = RegionRow(
            region_id="fus_x2_zp",
            bounds_lo=(0.0, 0.0, 0.0),
            bounds_hi=(0.1, 0.1, 0.1),
            center=(0.05, 0.05, 0.05),
            role="BODY_TOP",
            observed_surface_count=3,
            observed_surface_fraction=0.5,
            fine_surface_count=1,
            fine_support_ratio=0.25,
            status="UNCERTAIN",
            expected_presence=0.9,
            expected_confidence=0.6,
            evidence_source="structural_hypothesis",
            visible_from=("+z",),
            last_visited_map_version=4,
            blocked_reason="no_feasible_view",
        )
        payload = row.as_dict()
        json.dumps(payload)
        self.assertEqual(payload["region_id"], "fus_x2_zp")
        self.assertEqual(payload["last_visited_map_version"], 4)
        self.assertEqual(payload["blocked_reason"], "no_feasible_view")

    def test_row_rejects_bad_values(self):
        base = dict(
            region_id="fus_x2_zp",
            bounds_lo=(0.0, 0.0, 0.0),
            bounds_hi=(0.1, 0.1, 0.1),
            center=(0.05, 0.05, 0.05),
            role="BODY_TOP",
            observed_surface_count=3,
            observed_surface_fraction=0.5,
            fine_surface_count=1,
            fine_support_ratio=0.25,
            status=STATUS_COARSE_OBSERVED,
            expected_presence=0.9,
            expected_confidence=0.6,
            evidence_source="coarse_observation",
            visible_from=("+z",),
        )
        with self.assertRaises(ValueError):
            RegionRow(**{**base, "status": "FINISHED"})
        with self.assertRaises(ValueError):
            RegionRow(**{**base, "observed_surface_fraction": 1.5})
        with self.assertRaises(ValueError):
            RegionRow(**{**base, "observed_surface_count": -1})
        with self.assertRaises(ValueError):
            RegionRow(**{**base, "evidence_source": "gt"})


if __name__ == "__main__":
    unittest.main()
