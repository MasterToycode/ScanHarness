"""Unit tests for the M4-2.2B per-frame geometric quality estimator.

All scenes are synthetic pinhole renders (a plane, a sphere, a noisy plane and
a collinear point set), so the expected numbers are analytic and no simulator,
map or ground-truth mesh is involved.
"""

from __future__ import annotations

import json
import unittest

import numpy as np

from agent_harness.quality.contracts import (
    AVAILABLE,
    DEGRADED,
    UNAVAILABLE,
    QualityConfig,
)
from agent_harness.quality.geometric import (
    _incidence_deg,
    assess_geometric_quality,
)

WIDTH, HEIGHT = 160, 120
FX = FY = 200.0
CX = (WIDTH - 1) / 2.0
CY = (HEIGHT - 1) / 2.0
DEPTH_M = 0.5

METRIC_FIELDS = (
    "density_per_m2",
    "mean_spacing_m",
    "incidence_deg_median",
    "incidence_deg_p10",
    "plane_residual_rms_m",
    "curvature",
    "outlier_ratio",
)


# --------------------------------------------------------------------------- #
# synthetic frame helpers
# --------------------------------------------------------------------------- #


def _rays(width=WIDTH, height=HEIGHT, fx=FX, fy=FY, cx=CX, cy=CY) -> np.ndarray:
    """``(H, W, 3)`` rays with ``z == 1``; depth is the ray parameter ``t``."""

    u, v = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    return np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)), axis=-1)


def _intrinsics(width=WIDTH, height=HEIGHT, fx=FX, fy=FY, cx=CX, cy=CY) -> dict:
    return {
        "width": int(width),
        "height": int(height),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
    }


def _render_plane(point, normal, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Depth + validity of an infinite plane seen by the pinhole camera."""

    rays = _rays(**kwargs)
    normal = np.asarray(normal, dtype=np.float64)
    denom = rays @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        t = float(np.dot(normal, np.asarray(point, dtype=np.float64))) / denom
    valid = np.isfinite(t) & (t > 0.0)
    return np.where(valid, t, np.nan).astype(np.float32), valid


def _render_sphere(center, radius, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Depth + validity of the near hemisphere of a sphere."""

    rays = _rays(**kwargs)
    center = np.asarray(center, dtype=np.float64)
    # Rays are not unit length (z == 1), so divide the quadratic by |d|^2.
    squared_norm = np.einsum("...i,...i->...", rays, rays)
    b = rays @ center
    c = float(center @ center) - float(radius) ** 2
    discriminant = b * b - squared_norm * c
    t = (b - np.sqrt(np.maximum(discriminant, 0.0))) / squared_norm
    valid = (discriminant > 0.0) & (t > 0.0)
    return np.where(valid, t, np.nan).astype(np.float32), valid


def _config(**overrides) -> QualityConfig:
    """Config used by most tests: no accidental cap, small density radius."""

    base = {
        "sample_stride": 4,
        "max_points": 30000,
        "k_neighbors": 16,
        "density_radius_m": 0.02,
    }
    base.update(overrides)
    return QualityConfig(**base)


def _pose(rotation=None, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    if rotation is not None:
        matrix[:3, :3] = np.asarray(rotation, dtype=np.float64)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


def _clean_plane(**kwargs):
    return _render_plane(point=(0.0, 0.0, DEPTH_M), normal=(0.0, 0.0, -1.0), **kwargs)


class _MatrixPose:
    """Duck-typed stand-in for ``rgbd_recon.transforms.Transform``."""

    def __init__(self, matrix: np.ndarray) -> None:
        self._matrix = np.asarray(matrix, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        return self._matrix


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


class GeometricQualityUnavailableTests(unittest.TestCase):
    def test_empty_mask_is_unavailable(self) -> None:
        depth, _ = _clean_plane()
        mask = np.zeros(depth.shape, dtype=bool)

        report = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=_config())

        self.assertEqual(report.sample_count, 0)
        self.assertEqual(report.status, UNAVAILABLE)
        self.assertEqual(set(report.unavailable), set(METRIC_FIELDS))
        for name in METRIC_FIELDS:
            self.assertIsNone(getattr(report, name), name)

    def test_all_invalid_depth_is_unavailable(self) -> None:
        depth = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
        mask = np.ones(depth.shape, dtype=bool)

        report = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=_config())

        self.assertEqual(report.sample_count, 0)
        self.assertEqual(report.status, UNAVAILABLE)
        self.assertEqual(set(report.unavailable), set(METRIC_FIELDS))

    def test_below_min_points_is_unavailable(self) -> None:
        depth, _ = _clean_plane()
        mask = np.zeros(depth.shape, dtype=bool)
        mask[50:55, 50:55] = True  # 25 pixels, ~7 after stride 4

        report = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=_config())

        self.assertGreater(report.sample_count, 0)
        self.assertLess(report.sample_count, 200)
        self.assertEqual(report.status, UNAVAILABLE)
        self.assertEqual(set(report.unavailable), set(METRIC_FIELDS))
        for name in METRIC_FIELDS:
            self.assertIsNone(getattr(report, name), name)

    def test_partial_availability_never_claims_unknown_values(self) -> None:
        # k_neighbors < 3 makes a local plane unidentifiable while the sample
        # itself is large enough; the four PCA-derived fields must be absent.
        depth, mask = _clean_plane()
        report = assess_geometric_quality(
            depth, mask, _intrinsics(), np.eye(4), config=_config(k_neighbors=2)
        )

        self.assertEqual(report.sample_count, 4800)
        for name in ("density_per_m2", "mean_spacing_m"):
            self.assertIsNotNone(getattr(report, name), name)
        for name in (
            "incidence_deg_median",
            "incidence_deg_p10",
            "plane_residual_rms_m",
            "curvature",
            "outlier_ratio",
        ):
            self.assertIsNone(getattr(report, name), name)
        self.assertEqual(
            set(report.unavailable),
            {
                "incidence_deg_median",
                "incidence_deg_p10",
                "plane_residual_rms_m",
                "curvature",
                "outlier_ratio",
            },
        )


class GeometricQualityPlaneTests(unittest.TestCase):
    def test_clean_fronto_parallel_plane_is_available_and_flat(self) -> None:
        depth, mask = _clean_plane()

        report = assess_geometric_quality(
            depth, mask, _intrinsics(), np.eye(4), config=_config()
        )

        self.assertEqual(report.status, AVAILABLE)
        self.assertEqual(report.sample_count, 4800)
        self.assertEqual(report.unavailable, ())
        # 160 % 4 == 0 -> stride 4 keeps every column, so the nearest
        # neighbour is the pixel directly below: spacing == depth / fy.
        self.assertAlmostEqual(report.mean_spacing_m, DEPTH_M / FY, delta=0.03 * DEPTH_M / FY)
        self.assertLess(report.plane_residual_rms_m, 1e-6)
        self.assertLess(report.curvature, 1e-6)
        self.assertEqual(report.outlier_ratio, 0.0)
        self.assertGreater(report.incidence_deg_median, 0.0)
        self.assertLessEqual(report.incidence_deg_p10, report.incidence_deg_median)
        self.assertLess(report.incidence_deg_median, 30.0)

    def test_density_agrees_with_the_sampling_lattice(self) -> None:
        depth, mask = _clean_plane()

        report = assess_geometric_quality(
            depth, mask, _intrinsics(), np.eye(4), config=_config()
        )

        # A fronto-parallel plane at z = d sampled every 4 columns and every
        # row is a lattice with 4*(d/fx) x (d/fy) cells -> ~1/(4 s^2) points
        # per m^2.  The estimator is a sampling proxy, so allow a wide band.
        spacing = DEPTH_M / FX
        expected = 1.0 / (4.0 * spacing**2)
        self.assertGreater(report.density_per_m2, 0.6 * expected)
        self.assertLess(report.density_per_m2, 1.35 * expected)

    def test_sphere_curvature_exceeds_plane_curvature(self) -> None:
        width, height, focal = 240, 240, 300.0
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        plane_depth, plane_mask = _render_plane(
            point=(0.0, 0.0, 0.6),
            normal=(0.0, 0.0, -1.0),
            width=width,
            height=height,
            fx=focal,
            fy=focal,
            cx=cx,
            cy=cy,
        )
        sphere_depth, sphere_mask = _render_sphere(
            center=(0.0, 0.0, 0.6),
            radius=0.1,
            width=width,
            height=height,
            fx=focal,
            fy=focal,
            cx=cx,
            cy=cy,
        )
        intrinsics = _intrinsics(
            width=width, height=height, fx=focal, fy=focal, cx=cx, cy=cy
        )
        config = _config()

        plane = assess_geometric_quality(plane_depth, plane_mask, intrinsics, np.eye(4), config=config)
        sphere = assess_geometric_quality(
            sphere_depth, sphere_mask, intrinsics, np.eye(4), config=config
        )

        self.assertEqual(sphere.status, AVAILABLE)
        self.assertGreater(sphere.sample_count, 200)
        # Locally the sphere cap is still almost planar: the residual is the
        # second-order sag over a 16-neighbour patch, ~ (0.005 m)^2 / (2*0.1 m).
        self.assertLess(sphere.plane_residual_rms_m, 2e-4)
        self.assertGreater(sphere.plane_residual_rms_m, 10.0 * plane.plane_residual_rms_m)
        self.assertGreater(sphere.curvature, 1e-5)
        self.assertGreater(sphere.curvature, 10.0 * plane.curvature + 1e-9)


class GeometricQualityViewTests(unittest.TestCase):
    def test_mirrored_view_keeps_density_and_incidence(self) -> None:
        # The same plane seen from the other side is an isometry of the point
        # set, so density/spacing must be identical and |cos| incidence too.
        depth, mask = _clean_plane()
        config = _config()

        front = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=config)
        back_pose = _pose(
            rotation=np.diag([-1.0, 1.0, -1.0]), translation=(0.0, 0.0, 2.0 * DEPTH_M)
        )
        back = assess_geometric_quality(depth, mask, _intrinsics(), back_pose, config=config)

        self.assertAlmostEqual(
            front.density_per_m2, back.density_per_m2, delta=1e-6 * front.density_per_m2
        )
        self.assertAlmostEqual(front.mean_spacing_m, back.mean_spacing_m, places=9)
        self.assertAlmostEqual(
            front.incidence_deg_median, back.incidence_deg_median, places=6
        )
        self.assertAlmostEqual(
            front.plane_residual_rms_m, back.plane_residual_rms_m, places=9
        )

    def test_incidence_is_sign_agnostic(self) -> None:
        rng = np.random.default_rng(11)
        points = np.column_stack(
            (rng.uniform(-0.2, 0.2, 64), rng.uniform(-0.2, 0.2, 64), np.full(64, 0.5))
        )
        normals = np.tile(np.array([0.0, 0.0, -1.0]), (points.shape[0], 1))
        origin = np.zeros(3)

        median_a, p10_a = _incidence_deg(points, normals, origin)
        median_b, p10_b = _incidence_deg(points, -normals, origin)

        self.assertEqual(median_a, median_b)
        self.assertEqual(p10_a, p10_b)
        self.assertGreaterEqual(p10_a, 0.0)
        self.assertLessEqual(median_a, 90.0)


class GeometricQualityThresholdTests(unittest.TestCase):
    def test_incidence_over_threshold_degrades_without_clipping(self) -> None:
        # 45 deg tilted plane: the median incidence is ~45 deg.
        depth, mask = _render_plane(
            point=(0.0, 0.0, DEPTH_M),
            normal=(np.sin(np.pi / 4.0), 0.0, -np.cos(np.pi / 4.0)),
        )

        strict = assess_geometric_quality(
            depth, mask, _intrinsics(), np.eye(4), config=_config(max_incidence_deg=20.0)
        )
        loose = assess_geometric_quality(
            depth, mask, _intrinsics(), np.eye(4), config=_config(max_incidence_deg=70.0)
        )

        self.assertEqual(strict.status, DEGRADED)
        self.assertEqual(loose.status, AVAILABLE)
        # Same data, only the status differs: nothing is dropped or clamped.
        self.assertAlmostEqual(
            strict.incidence_deg_median, loose.incidence_deg_median, places=9
        )
        self.assertGreater(strict.incidence_deg_median, 30.0)
        self.assertLess(strict.incidence_deg_median, 60.0)
        self.assertEqual(strict.sample_count, loose.sample_count)

    def test_plane_residual_above_threshold_degrades(self) -> None:
        depth, mask = _clean_plane()
        rng = np.random.default_rng(23)
        noisy = depth + rng.normal(0.0, 1e-4, size=depth.shape).astype(np.float32)

        strict = assess_geometric_quality(
            noisy, mask, _intrinsics(), np.eye(4), config=_config(residual_outlier_m=1e-5)
        )
        loose = assess_geometric_quality(
            noisy, mask, _intrinsics(), np.eye(4), config=_config(residual_outlier_m=1e-3)
        )

        self.assertEqual(strict.status, DEGRADED)
        self.assertEqual(loose.status, AVAILABLE)
        self.assertGreater(strict.plane_residual_rms_m, 1e-5)
        self.assertLess(strict.plane_residual_rms_m, 1e-3)

    def test_noise_raises_residual_and_outlier_ratio(self) -> None:
        depth, mask = _clean_plane()
        rng = np.random.default_rng(31)
        noisy = depth + rng.normal(0.0, 0.02, size=depth.shape).astype(np.float32)
        config = _config(residual_outlier_m=0.005)

        clean = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=config)
        degraded = assess_geometric_quality(noisy, mask, _intrinsics(), np.eye(4), config=config)

        self.assertLess(clean.plane_residual_rms_m, 1e-6)
        self.assertEqual(clean.outlier_ratio, 0.0)
        self.assertGreater(degraded.plane_residual_rms_m, 20.0 * clean.plane_residual_rms_m)
        self.assertGreater(degraded.outlier_ratio, 0.2)
        self.assertEqual(degraded.status, DEGRADED)


class GeometricQualitySamplingTests(unittest.TestCase):
    def test_sample_cap_is_applied_and_deterministic(self) -> None:
        depth, mask = _clean_plane()
        config = _config(max_points=300)

        first = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=config)
        second = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=config)

        self.assertEqual(first.sample_count, 300)
        self.assertEqual(first.as_dict(), second.as_dict())

    def test_stride_reduces_sample_count_and_density(self) -> None:
        depth, mask = _clean_plane()

        dense = assess_geometric_quality(
            depth, mask, _intrinsics(), np.eye(4), config=_config(sample_stride=1)
        )
        sparse = assess_geometric_quality(
            depth, mask, _intrinsics(), np.eye(4), config=_config(sample_stride=4)
        )

        self.assertEqual(dense.sample_count, WIDTH * HEIGHT)
        self.assertEqual(sparse.sample_count, WIDTH * HEIGHT // 4)
        ratio = sparse.density_per_m2 / dense.density_per_m2
        self.assertGreater(ratio, 0.15)
        self.assertLess(ratio, 0.40)

    def test_collinear_points_do_not_crash(self) -> None:
        depth, _ = _render_plane(
            point=(0.0, 0.0, DEPTH_M),
            normal=(0.0, 0.0, -1.0),
            height=240,
            cy=(240 - 1) / 2.0,
        )
        mask = np.zeros(depth.shape, dtype=bool)
        mask[:, 40] = True  # one column: all points collinear

        report = assess_geometric_quality(
            depth, mask, _intrinsics(height=240, cy=(240 - 1) / 2.0), np.eye(4), config=_config(sample_stride=1)
        )

        self.assertEqual(report.sample_count, 240)
        self.assertIn(report.status, (AVAILABLE, DEGRADED))
        for name in METRIC_FIELDS:
            value = getattr(report, name)
            if value is not None:
                self.assertTrue(np.isfinite(value), name)

    def test_default_camera_origin_equals_pose_translation(self) -> None:
        depth, mask = _render_plane(
            point=(0.0, 0.0, DEPTH_M),
            normal=(np.sin(np.pi / 4.0), 0.0, -np.cos(np.pi / 4.0)),
        )
        pose = _pose(translation=(0.05, -0.02, 0.0))

        implicit = assess_geometric_quality(depth, mask, _intrinsics(), pose, config=_config())
        explicit = assess_geometric_quality(
            depth,
            mask,
            _intrinsics(),
            pose,
            camera_origin_world=pose[:3, 3],
            config=_config(),
        )
        elsewhere = assess_geometric_quality(
            depth,
            mask,
            _intrinsics(),
            pose,
            camera_origin_world=(0.0, 0.0, 1.2),
            config=_config(),
        )

        self.assertEqual(implicit.as_dict(), explicit.as_dict())
        self.assertNotAlmostEqual(
            implicit.incidence_deg_median, elsewhere.incidence_deg_median, places=2
        )


class GeometricQualityContractTests(unittest.TestCase):
    def _assert_unavailable_invariant(self, report) -> None:
        none_fields = {name for name in METRIC_FIELDS if getattr(report, name) is None}
        self.assertEqual(set(report.unavailable), none_fields)

    def test_unavailable_is_exactly_the_none_fields(self) -> None:
        depth, mask = _clean_plane()
        valid = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=_config())
        self._assert_unavailable_invariant(valid)
        self.assertEqual(valid.unavailable, ())

        empty = assess_geometric_quality(
            depth, np.zeros(depth.shape, dtype=bool), _intrinsics(), np.eye(4), config=_config()
        )
        self._assert_unavailable_invariant(empty)

    def test_report_serialises_without_nan_or_ground_truth(self) -> None:
        depth, mask = _clean_plane()
        report = assess_geometric_quality(depth, mask, _intrinsics(), np.eye(4), config=_config())

        payload = report.as_dict()
        text = json.dumps(payload, allow_nan=False)
        self.assertIsInstance(text, str)
        self.assertNotIn("gt", " ".join(payload.keys()).lower())
        self.assertNotIn("ground_truth", text)

    def test_accepts_transform_like_pose_and_mapping_intrinsics(self) -> None:
        depth, mask = _clean_plane()
        pose = _pose(translation=(0.0, 0.0, 0.0))

        with_wrappers = assess_geometric_quality(
            depth, mask, _intrinsics(), _MatrixPose(pose), config=_config()
        )
        plain = assess_geometric_quality(depth, mask, _intrinsics(), pose, config=_config())
        self.assertEqual(with_wrappers.as_dict(), plain.as_dict())

        # ``target_mask=None`` means "the whole image is target".
        whole_image = assess_geometric_quality(
            depth, None, _intrinsics(), pose, config=_config()
        )
        self.assertEqual(whole_image.as_dict(), plain.as_dict())

    def test_input_validation(self) -> None:
        depth, mask = _clean_plane()
        config = _config()

        with self.assertRaises(ValueError):
            assess_geometric_quality(depth[None, ...], mask, _intrinsics(), np.eye(4), config=config)
        with self.assertRaises(TypeError):
            assess_geometric_quality(
                (depth * 1000).astype(np.uint16), mask, _intrinsics(), np.eye(4), config=config
            )
        with self.assertRaises(ValueError):
            assess_geometric_quality(
                depth, mask[:-1], _intrinsics(), np.eye(4), config=config
            )
        with self.assertRaises(ValueError):
            assess_geometric_quality(depth, mask, _intrinsics(), np.eye(3), config=config)
        with self.assertRaises(ValueError):
            assess_geometric_quality(
                depth, mask, {"fx": FX, "fy": FY, "cx": CX}, np.eye(4), config=config
            )
        with self.assertRaises(ValueError):
            assess_geometric_quality(
                depth,
                mask,
                _intrinsics(width=WIDTH * 2),
                np.eye(4),
                config=config,
            )
        with self.assertRaises(ValueError):
            assess_geometric_quality(
                depth, mask, _intrinsics(fx=0.0), np.eye(4), config=config
            )


if __name__ == "__main__":
    unittest.main()
