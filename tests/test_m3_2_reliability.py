"""Unit tests for the M3-2 geometric reliability family.

The scene is analytic: a pinhole camera looks at a plane ``z = PLANE_Z``, so
every depth pixel has a closed-form value and the expected residuals are known
exactly.  The plane sits on a voxel-centre layer of the test map (``res = 0.05``,
``PLANE_Z = 0.025``) so that back-projected plane points do not land on a voxel
boundary.

No Isaac, no ground-truth mesh, no network: the whole module is NumPy plus the
project's own map/patch classes.
"""

from __future__ import annotations

import unittest

import numpy as np

from m2b.mapping.voxel_map import SURFACE, MapSpec, VoxelMap

from agent_harness.evidence import reliability as reliability_mod
from agent_harness.evidence.contracts import (
    UNIT_COUNT,
    UNIT_DEGREE,
    UNIT_METRE,
    UNIT_RATIO,
    Availability,
)
from agent_harness.evidence.patches import SurfacePatchIndex
from agent_harness.evidence.reliability import (
    HistoricalObservation,
    Intrinsics,
    ReliabilityConfig,
    compute,
)

WIDTH = 96
HEIGHT = 72
FX = FY = 80.0
CX = 47.5
CY = 35.5

PATCH_SIZE_M = 0.25
PLANE_Z = 0.025
BOUNDS = ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))

#: Voxel centres of the test slab: 14 columns x 10 rows, all on ``PLANE_Z``.
XS = np.round(np.arange(-0.325, 0.3251, 0.05), 6)
YS = np.round(np.arange(-0.225, 0.2251, 0.05), 6)

PATCH_METRIC_KEYS = (
    "cross_view_depth_residual_m",
    "point_to_plane_residual_m",
    "depth_valid_ratio",
    "incidence_deg",
    "camera_distance_m",
    "local_plane_stability_m",
    "reliability_score",
)
AGGREGATE_KEYS = (
    "reliability_score",
    "cross_view_depth_residual_m",
    "point_to_plane_residual_m",
    "depth_valid_ratio",
    "unreliable_patch_fraction",
    "patch_count",
    "scored_patch_count",
    "historical_observation_count",
    "surface_voxel_count",
)
UNIT_BY_KEY = {
    "cross_view_depth_residual_m": UNIT_METRE,
    "point_to_plane_residual_m": UNIT_METRE,
    "depth_valid_ratio": UNIT_RATIO,
    "incidence_deg": UNIT_DEGREE,
    "camera_distance_m": UNIT_METRE,
    "local_plane_stability_m": UNIT_METRE,
    "reliability_score": UNIT_RATIO,
    "unreliable_patch_fraction": UNIT_RATIO,
    "patch_count": UNIT_COUNT,
    "scored_patch_count": UNIT_COUNT,
    "historical_observation_count": UNIT_COUNT,
    "surface_voxel_count": UNIT_COUNT,
}

# History: one fronto-parallel and one oblique view of the plane, oldest first.
HISTORY_EYES = ((0.0, 0.0, 1.025), (0.08, 0.05, 1.025))
CURRENT_EYE = (0.05, 0.03, 1.025)


# ------------------------------------------------------------------ scene tools
def _intrinsics() -> Intrinsics:
    """The pinhole model shared by every frame of the test scene."""

    return Intrinsics(fx=FX, fy=FY, cx=CX, cy=CY, width=WIDTH, height=HEIGHT)


def _look_at(eye, target, up_hint=(0.0, 1.0, 0.0)) -> np.ndarray:
    """``world_from_optical`` for a camera at ``eye`` aimed at ``target``."""

    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up_hint, dtype=np.float64))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.stack((right, down, forward), axis=1)
    transform[:3, 3] = eye
    return transform


def _render_depth(world_from_optical: np.ndarray, plane_z: float = PLANE_Z) -> np.ndarray:
    """Analytic ``depth_m`` of the plane ``z = plane_z`` for one camera pose.

    Returns optical-axis depth in metres (``0.0`` where the plane is behind the
    camera or the ray is parallel to it).
    """

    intrinsics = _intrinsics()
    columns, rows = np.meshgrid(
        np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64)
    )
    rays = np.stack(
        (
            (columns - intrinsics.cx) / intrinsics.fx,
            (rows - intrinsics.cy) / intrinsics.fy,
            np.ones_like(columns),
        ),
        axis=-1,
    )
    directions = rays @ world_from_optical[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (plane_z - world_from_optical[2, 3]) / directions[..., 2]
    depth = np.where(np.isfinite(distance) & (distance > 0.0), distance, 0.0)
    return depth.astype(np.float32)


def _observation(observation_id: str, world_from_optical: np.ndarray) -> HistoricalObservation:
    """One analytic historical depth frame for the plane scene."""

    return HistoricalObservation(
        observation_id=observation_id,
        depth_m=_render_depth(world_from_optical),
        intrinsics=_intrinsics(),
        world_from_optical=world_from_optical,
    )


def _default_history() -> tuple[HistoricalObservation, ...]:
    """The two historical frames used by most tests (oldest first)."""

    return tuple(
        _observation(f"hist_{index}", _look_at(eye, (0.0, 0.0, 0.0)))
        for index, eye in enumerate(HISTORY_EYES)
    )


def _current_pose() -> np.ndarray:
    """The current (not yet fused) camera pose: straight down at the plane."""

    return _look_at(CURRENT_EYE, (CURRENT_EYE[0], CURRENT_EYE[1], 0.0))


def _current_depth() -> np.ndarray:
    """The current depth frame: exactly ``1.0 m`` on the whole plane."""

    return _render_depth(_current_pose())


def _empty_map(res: float = 0.05) -> VoxelMap:
    """A map with the test grid but no surface voxels."""

    return VoxelMap(spec=MapSpec(res=res, min_dirs=2, min_angle_deg=35.0), bounds=list(BOUNDS))


def _set_surface(voxel_map: VoxelMap, points: np.ndarray) -> np.ndarray:
    """Mark the voxels containing ``points`` as SURFACE and recount.

    The quantisation is the map's own formula (``VoxelMap._flat_q``)::

        q = floor((p - lo) / res)
        flat = qx * dims_y * dims_z + qy * dims_z + qz
    """

    lo = np.asarray(voxel_map.lo, dtype=np.float64)
    dims = np.asarray(voxel_map.dims, dtype=np.int64)
    res = float(voxel_map.res)
    quantised = np.floor((np.asarray(points, dtype=np.float64) - lo) / res).astype(np.int64)
    flat = (quantised[:, 0] * dims[1] + quantised[:, 1]) * dims[2] + quantised[:, 2]
    voxel_map.state[flat] = SURFACE
    voxel_map._recount()
    return flat


def _slab_map(xs=XS, ys=YS, z: float = PLANE_Z, res: float = 0.05) -> VoxelMap:
    """The main test map: one layer of surface voxels on ``z``."""

    voxel_map = _empty_map(res=res)
    points = np.array([[x, y, z] for x in xs for y in ys], dtype=np.float64)
    _set_surface(voxel_map, points)
    return voxel_map


def _patch_index(voxel_map: VoxelMap) -> SurfacePatchIndex:
    """Patch index matching ``voxel_map`` with the test patch size."""

    return SurfacePatchIndex.from_map(voxel_map, patch_size_m=PATCH_SIZE_M)


def _run(
    voxel_map: VoxelMap,
    patch_index: SurfacePatchIndex,
    *,
    depth: np.ndarray,
    pose: np.ndarray,
    historical,
    current_observation_id: str | None = None,
    voxel_history=None,
    config: ReliabilityConfig | None = None,
):
    """Call ``compute`` with the shared intrinsics/scene conventions."""

    return compute(
        target_map=voxel_map,
        patch_index=patch_index,
        voxel_history={} if voxel_history is None else voxel_history,
        current_depth_m=depth,
        current_intrinsics=_intrinsics(),
        current_world_from_optical=pose,
        historical=historical,
        current_observation_id=current_observation_id,
        config=config,
    )


def _snapshot(result) -> tuple:
    """JSON-safe snapshot of a result for exact comparison."""

    return (
        {patch_id: {name: metric.as_dict() for name, metric in metrics.items()}
         for patch_id, metrics in result.patches.items()},
        {name: metric.as_dict() for name, metric in result.aggregates.items()},
        result.unavailable,
    )


def _centroid(patch_index: SurfacePatchIndex, patch_id: str) -> np.ndarray:
    """Patch centroid in world metres (from the patch index, not the result)."""

    record = patch_index.record(patch_id)
    assert record is not None
    return np.asarray(record.centroid_world_m, dtype=np.float64)


# ---------------------------------------------------------------------- tests
class ReliabilitySceneTest(unittest.TestCase):
    """Reliability evidence on a synthetic plane scene."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.voxel_map = _slab_map()
        cls.index = _patch_index(cls.voxel_map)
        cls.history = _default_history()
        cls.pose = _current_pose()
        cls.depth = _current_depth()
        cls.clean = _run(cls.voxel_map, cls.index, depth=cls.depth, pose=cls.pose,
                         historical=cls.history, current_observation_id="current")

    # -- 1. the camera model itself -------------------------------------
    def test_projection_round_trip_and_no_clipping(self) -> None:
        intrinsics = _intrinsics()
        points = np.array(
            [[0.0, 0.0, 1.0], [0.1, -0.05, 2.0], [10.0, 10.0, 1.0], [0.0, 0.0, -1.0]]
        )
        u, v, z = intrinsics.project(points)
        np.testing.assert_allclose(z, points[:, 2])
        np.testing.assert_allclose(u[:2], (points[:2, 0] * FX / z[:2]) + CX)
        np.testing.assert_allclose(v[:2], (points[:2, 1] * FY / z[:2]) + CY)
        # The principal axis maps to the principal point.
        self.assertAlmostEqual(float(u[0]), CX)
        self.assertAlmostEqual(float(v[0]), CY)
        # Pixels outside the image are reported, never clipped.
        self.assertGreater(float(u[2]), float(WIDTH))
        self.assertGreater(float(v[2]), float(HEIGHT))
        # A point behind the camera is flagged by its negative depth.
        self.assertLess(float(z[3]), 0.0)
        # Unprojection is the exact inverse for points in front of the camera.
        back = np.stack(
            ((u - CX) / FX * z, (v - CY) / FY * z, z), axis=-1
        )
        np.testing.assert_allclose(back[:2], points[:2], atol=1e-12)
        matrix = intrinsics.K
        self.assertEqual(matrix.shape, (3, 3))
        np.testing.assert_allclose(matrix, [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])

    # -- 2. case (a): consistent history and current frame --------------
    def test_consistent_history_gives_zero_residual_and_full_score(self) -> None:
        self.assertEqual(len(self.clean.patches), len(self.index.patch_ids))
        self.assertEqual(self.clean.unavailable, ())
        for patch_id, metrics in self.clean.patches.items():
            self.assertEqual(set(metrics), set(PATCH_METRIC_KEYS), patch_id)
            cross_view = metrics["cross_view_depth_residual_m"]
            self.assertIs(cross_view.availability, Availability.AVAILABLE, patch_id)
            self.assertLess(cross_view.value, 1e-6, patch_id)
            point_to_plane = metrics["point_to_plane_residual_m"]
            self.assertIs(point_to_plane.availability, Availability.AVAILABLE, patch_id)
            self.assertLess(point_to_plane.value, 1e-6, patch_id)
            self.assertAlmostEqual(metrics["depth_valid_ratio"].value, 1.0, places=12)
            self.assertLess(metrics["local_plane_stability_m"].value, 1e-6, patch_id)
            self.assertGreater(metrics["reliability_score"].value, 0.999, patch_id)
        aggregates = self.clean.aggregates
        self.assertLess(aggregates["cross_view_depth_residual_m"].value, 1e-6)
        self.assertLess(aggregates["point_to_plane_residual_m"].value, 1e-6)
        self.assertGreater(aggregates["reliability_score"].value, 0.999)
        self.assertEqual(aggregates["unreliable_patch_fraction"].value, 0.0)
        self.assertEqual(aggregates["patch_count"].value, len(self.index.patch_ids))
        self.assertEqual(aggregates["historical_observation_count"].value, len(self.history))

    # -- 3. case (b): a known +5 mm bias -------------------------------
    def test_five_millimetre_bias_is_reported_in_metres(self) -> None:
        biased = (self.depth + np.float32(0.005)).astype(np.float32)
        result = _run(self.voxel_map, self.index, depth=biased, pose=self.pose,
                      historical=self.history, current_observation_id="current")
        for patch_id, metrics in result.patches.items():
            residual = metrics["cross_view_depth_residual_m"]
            self.assertIs(residual.availability, Availability.AVAILABLE, patch_id)
            self.assertGreater(residual.value, 0.004, patch_id)
            self.assertLess(residual.value, 0.006, patch_id)
            # The biased points sit 5 mm above the historical plane.
            self.assertAlmostEqual(metrics["point_to_plane_residual_m"].value, 0.005, places=6)
            # 0.45*(1-0.005/0.02) + 0.35*(1-0.005/0.02) + 0.2*1 = 0.8
            self.assertAlmostEqual(metrics["reliability_score"].value, 0.8, places=6)

    # -- 4. case (c): random depth noise -------------------------------
    def test_depth_noise_grows_residuals_and_lowers_score(self) -> None:
        rng = np.random.default_rng(7)
        noisy = np.where(
            self.depth > 0.0,
            self.depth + rng.normal(0.0, 0.002, size=self.depth.shape),
            self.depth,
        ).astype(np.float32)
        result = _run(self.voxel_map, self.index, depth=noisy, pose=self.pose,
                      historical=self.history, current_observation_id="current")
        for patch_id, metrics in result.patches.items():
            cross_view = metrics["cross_view_depth_residual_m"]
            self.assertIs(cross_view.availability, Availability.AVAILABLE, patch_id)
            # Median of |N(0, 2 mm)| is ~1.35 mm; the band is deliberately wide.
            self.assertGreater(cross_view.value, 8e-4, patch_id)
            self.assertLess(cross_view.value, 2.5e-3, patch_id)
            point_to_plane = metrics["point_to_plane_residual_m"]
            self.assertGreater(point_to_plane.value, 5e-4, patch_id)
            self.assertLess(point_to_plane.value, 4e-3, patch_id)
            clean_score = self.clean.patches[patch_id]["reliability_score"].value
            self.assertLess(metrics["reliability_score"].value, clean_score, patch_id)
            self.assertGreater(metrics["reliability_score"].value, 0.9, patch_id)

    # -- 5. case (d): a 30 mm anomaly on a sub-region ------------------
    def test_subregion_depth_perturbation_is_detected(self) -> None:
        perturbed = self.depth.copy()
        perturbed[:, 48:] += np.float32(0.03)
        result = _run(self.voxel_map, self.index, depth=perturbed, pose=self.pose,
                      historical=self.history, current_observation_id="current")
        right = [pid for pid in self.index.patch_ids if _centroid(self.index, pid)[0] > 0.2]
        left = [pid for pid in self.index.patch_ids if _centroid(self.index, pid)[0] < -0.2]
        self.assertTrue(right)
        self.assertTrue(left)
        for patch_id in right:
            metrics = result.patches[patch_id]
            self.assertGreater(metrics["cross_view_depth_residual_m"].value, 0.028, patch_id)
            self.assertLess(metrics["cross_view_depth_residual_m"].value, 0.032, patch_id)
            # The fully perturbed patches cannot reach 0.5 any more.
            self.assertLess(metrics["reliability_score"].value, 0.5, patch_id)
        for patch_id in left:
            self.assertLess(
                result.patches[patch_id]["cross_view_depth_residual_m"].value, 1e-6, patch_id
            )
            self.assertGreater(
                result.patches[patch_id]["reliability_score"].value, 0.99, patch_id
            )
        fraction = result.aggregates["unreliable_patch_fraction"]
        low = sum(
            1 for metrics in result.patches.values()
            if metrics["reliability_score"].value is not None
            and metrics["reliability_score"].value < 0.5
        )
        self.assertAlmostEqual(fraction.value, low / len(self.index.patch_ids), places=12)
        self.assertGreater(fraction.value, 0.0)
        self.assertLess(fraction.value, 1.0)

    # -- 6. case (e): sparse history cannot fabricate a residual ------
    def test_sparse_history_reports_insufficient_samples(self) -> None:
        sparse_map = _slab_map(xs=(-0.325, -0.275), ys=(-0.225, -0.175))
        index = _patch_index(sparse_map)
        self.assertEqual(len(index.patch_ids), 1)
        result = _run(sparse_map, index, depth=self.depth, pose=self.pose,
                      historical=self.history[:1], current_observation_id="current")
        (patch_id,) = index.patch_ids
        metrics = result.patches[patch_id]
        cross_view = metrics["cross_view_depth_residual_m"]
        self.assertIs(cross_view.availability, Availability.UNAVAILABLE)
        self.assertEqual(cross_view.unavailable_reason, "insufficient_samples")
        self.assertIsNone(cross_view.value)
        # Four voxels are below min_samples (8) but enough for a PCA plane.
        self.assertEqual(cross_view.sample_count, 4)
        self.assertIs(metrics["point_to_plane_residual_m"].availability, Availability.AVAILABLE)
        self.assertIn("reliability.cross_view_depth_residual_m", result.unavailable)
        # A partial score is flagged DEGRADED, never silently AVAILABLE.
        self.assertIs(metrics["reliability_score"].availability, Availability.DEGRADED)

    # -- 7. case (f): a two-voxel patch has no plane -------------------
    def test_tiny_patch_plane_metrics_are_unavailable(self) -> None:
        tiny_map = _slab_map(xs=(-0.325, -0.275), ys=(-0.225,))
        index = _patch_index(tiny_map)
        result = _run(tiny_map, index, depth=self.depth, pose=self.pose,
                      historical=self.history, current_observation_id="current")
        (patch_id,) = index.patch_ids
        metrics = result.patches[patch_id]
        for name in (
            "point_to_plane_residual_m",
            "local_plane_stability_m",
            "incidence_deg",
        ):
            metric = metrics[name]
            self.assertIs(metric.availability, Availability.UNAVAILABLE, name)
            self.assertEqual(metric.unavailable_reason, "patch_too_small", name)
            self.assertIsNone(metric.value, name)
        score = metrics["reliability_score"]
        self.assertIs(score.availability, Availability.UNAVAILABLE)
        self.assertEqual(score.unavailable_reason, "no_residual_metrics")
        self.assertIn("reliability.reliability_score", result.unavailable)

    # -- 8. case (g): the current frame is never its own history -------
    def test_current_observation_is_excluded_from_history(self) -> None:
        current = HistoricalObservation(
            observation_id="current",
            depth_m=self.depth.copy(),
            intrinsics=_intrinsics(),
            world_from_optical=self.pose,
        )
        without = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                       historical=self.history, current_observation_id="current")
        with_current = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                            historical=tuple(self.history) + (current,),
                            current_observation_id="current")
        self.assertEqual(_snapshot(without), _snapshot(with_current))
        self.assertEqual(without.aggregates["historical_observation_count"].value,
                         len(self.history))
        self.assertEqual(with_current.aggregates["historical_observation_count"].value,
                         len(self.history))

    # -- 9. case (h): incidence angle ---------------------------------
    def test_incidence_angle_head_on_and_grazing(self) -> None:
        head_on = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                       historical=self.history, current_observation_id="current")
        angles = [
            metrics["incidence_deg"].value
            for metrics in head_on.patches.values()
            if metrics["incidence_deg"].value is not None
        ]
        self.assertTrue(angles)
        self.assertLess(min(angles), 10.0)
        self.assertTrue(all(0.0 <= angle <= 90.0 for angle in angles))

        patch_id = min(
            self.index.patch_ids,
            key=lambda pid: float(np.linalg.norm(_centroid(self.index, pid)[:2])),
        )
        target = _centroid(self.index, patch_id)
        grazing_pose = _look_at(target + np.array([1.5, 0.0, 0.10]), target)
        grazing = _run(self.voxel_map, self.index,
                       depth=_render_depth(grazing_pose), pose=grazing_pose,
                       historical=self.history, current_observation_id="current")
        angle = grazing.patches[patch_id]["incidence_deg"]
        self.assertIs(angle.availability, Availability.AVAILABLE)
        self.assertGreater(angle.value, 80.0)
        self.assertLess(angle.value, 90.0)

    # -- 10. case (i): camera distance --------------------------------
    def test_camera_distance_matches_known_geometry(self) -> None:
        eye = np.array([1.5, 0.10, 0.5])
        pose = _look_at(eye, eye + np.array([0.0, 0.0, -1.0]))
        result = _run(self.voxel_map, self.index, depth=_render_depth(pose), pose=pose,
                      historical=self.history, current_observation_id="current")
        for patch_id in sorted(self.index.patch_ids)[:3]:
            distance = result.patches[patch_id]["camera_distance_m"]
            self.assertIs(distance.availability, Availability.AVAILABLE)
            expected = float(np.linalg.norm(_centroid(self.index, patch_id) - eye))
            self.assertLess(abs(distance.value - expected), 0.06, patch_id)
            # The value is Euclidean range, not the ~0.475 m optical depth.
            self.assertGreater(distance.value, 1.4)

    # -- 11. case (j): contract invariants ---------------------------
    def test_metrics_satisfy_contract_invariants(self) -> None:
        result = self.clean
        self.assertEqual(set(result.aggregates), set(AGGREGATE_KEYS))
        for patch_id, metrics in result.patches.items():
            self.assertEqual(set(metrics), set(PATCH_METRIC_KEYS), patch_id)
            for name, metric in metrics.items():
                self._check_metric(metric, name)
        for name, metric in result.aggregates.items():
            self._check_metric(metric, name)
        expected_unavailable = sorted(
            {f"reliability.{name}" for metrics in result.patches.values()
             for name, metric in metrics.items()
             if metric.availability is Availability.UNAVAILABLE}
            | {f"reliability.{name}" for name, metric in result.aggregates.items()
               if metric.availability is Availability.UNAVAILABLE}
        )
        self.assertEqual(list(result.unavailable), expected_unavailable)
        aggregates = result.aggregates
        self.assertEqual(aggregates["patch_count"].value, len(result.patches))
        self.assertEqual(
            aggregates["scored_patch_count"].value,
            sum(1 for metrics in result.patches.values()
                if metrics["reliability_score"].value is not None),
        )
        self.assertEqual(
            aggregates["surface_voxel_count"].value, int(self.voxel_map.n_surface)
        )

    def _check_metric(self, metric, name: str) -> None:
        """Field-level invariants every ``MetricValue`` must satisfy."""

        self.assertEqual(metric.name, name)
        self.assertEqual(metric.unit, UNIT_BY_KEY[name])
        self.assertIsInstance(metric.provenance, str)
        self.assertTrue(metric.provenance)
        self.assertIsInstance(metric.sample_count, int)
        self.assertGreaterEqual(metric.sample_count, 0)
        self.assertEqual(len(metric.valid_range), 2)
        # ``None`` marks an unbounded end of the range.
        low, high = metric.valid_range
        low = -np.inf if low is None else low
        high = np.inf if high is None else high
        self.assertLessEqual(low, high)
        if metric.availability is Availability.UNAVAILABLE:
            self.assertIsNone(metric.value)
            self.assertIsInstance(metric.unavailable_reason, str)
            self.assertTrue(metric.unavailable_reason)
        else:
            self.assertIsNotNone(metric.value)
            self.assertTrue(np.isfinite(metric.value))
            self.assertGreaterEqual(metric.value, low - 1e-12)
            self.assertLessEqual(metric.value, high + 1e-12)
            self.assertIsNone(metric.unavailable_reason)

    # -- 12. case (k): determinism ------------------------------------
    def test_compute_is_deterministic(self) -> None:
        again = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                     historical=self.history, current_observation_id="current")
        self.assertEqual(_snapshot(self.clean), _snapshot(again))
        capped = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                      historical=self.history, current_observation_id="current",
                      config=ReliabilityConfig(max_points_per_patch=12))
        capped_again = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                            historical=self.history, current_observation_id="current",
                            config=ReliabilityConfig(max_points_per_patch=12))
        self.assertEqual(_snapshot(capped), _snapshot(capped_again))
        for metrics in capped.patches.values():
            self.assertLessEqual(metrics["cross_view_depth_residual_m"].sample_count, 12)

    # -- 13. empty map -------------------------------------------------
    def test_empty_map_returns_no_patches(self) -> None:
        empty = _empty_map()
        result = _run(empty, _patch_index(empty), depth=self.depth, pose=self.pose,
                      historical=self.history, current_observation_id="current")
        self.assertEqual(result.patches, {})
        self.assertEqual(result.aggregates["patch_count"].value, 0.0)
        self.assertEqual(result.aggregates["surface_voxel_count"].value, 0.0)
        self.assertIs(result.aggregates["reliability_score"].availability,
                      Availability.UNAVAILABLE)
        self.assertEqual(result.aggregates["reliability_score"].unavailable_reason,
                         "no_patch_scores")
        self.assertIn("reliability.reliability_score", result.unavailable)

    # -- 14. historical-only gating via the belief history -------------
    def test_voxel_history_gate_limits_surface_to_historical_voxels(self) -> None:
        counts = np.zeros(self.voxel_map.n, dtype=np.int32)
        surface = np.flatnonzero(np.asarray(self.voxel_map.state) == np.uint8(SURFACE))
        lo = np.asarray(self.voxel_map.lo, dtype=np.float64)
        dims = np.asarray(self.voxel_map.dims, dtype=np.int64)
        centres = lo + (np.stack(np.unravel_index(surface, tuple(dims)), axis=-1) + 0.5) * float(
            self.voxel_map.res
        )
        counts[surface[centres[:, 0] < 0.0]] = 1
        result = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                      historical=self.history, current_observation_id="current",
                      voxel_history={"obs_count": counts})
        left = [pid for pid in self.index.patch_ids if _centroid(self.index, pid)[0] < 0.0]
        right = [pid for pid in self.index.patch_ids if _centroid(self.index, pid)[0] > 0.0]
        self.assertTrue(left)
        self.assertTrue(right)
        for patch_id in left:
            self.assertIs(result.patches[patch_id]["cross_view_depth_residual_m"].availability,
                          Availability.AVAILABLE, patch_id)
        for patch_id in right:
            metric = result.patches[patch_id]["cross_view_depth_residual_m"]
            self.assertIs(metric.availability, Availability.UNAVAILABLE, patch_id)
            self.assertEqual(metric.unavailable_reason, "no_historical_surface", patch_id)
        self.assertLess(
            result.aggregates["surface_voxel_count"].value, float(self.voxel_map.n_surface)
        )

    # -- 15. history limit and the no-history fallback -----------------
    def test_history_limit_and_missing_history_fallback(self) -> None:
        third = _observation("hist_2", _look_at((0.10, 0.02, 1.025), (0.0, 0.0, 0.0)))
        history = tuple(self.history) + (third,)
        limited = _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                       historical=history, current_observation_id="current",
                       config=ReliabilityConfig(max_history_observations=1))
        self.assertEqual(limited.aggregates["historical_observation_count"].value, 1.0)
        self.assertAlmostEqual(limited.aggregates["cross_view_depth_residual_m"].value, 0.0,
                               places=6)

        # Without history the voxel centres themselves are the surface estimate:
        # they are a full voxel (25 mm) off the plane, so the residual is 25 mm
        # and the metric is DEGRADED rather than silently trusted.
        above = PLANE_Z + 0.025
        pose = _look_at((CURRENT_EYE[0], CURRENT_EYE[1], CURRENT_EYE[2] + 0.025),
                        (CURRENT_EYE[0], CURRENT_EYE[1], 0.0))
        no_history = _run(self.voxel_map, self.index, depth=_render_depth(pose, above),
                          pose=pose, historical=(), current_observation_id="current")
        self.assertEqual(no_history.aggregates["historical_observation_count"].value, 0.0)
        for patch_id, metrics in no_history.patches.items():
            cross_view = metrics["cross_view_depth_residual_m"]
            self.assertGreater(cross_view.value, 0.024, patch_id)
            self.assertLess(cross_view.value, 0.026, patch_id)
            self.assertIs(cross_view.availability, Availability.DEGRADED, patch_id)
            self.assertLess(metrics["reliability_score"].value, 0.5, patch_id)

    # -- 16. invalid inputs -------------------------------------------
    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _run(self.voxel_map, self.index, depth=self.depth[:-1], pose=self.pose,
                 historical=self.history)
        with self.assertRaises(TypeError):
            compute(
                target_map=self.voxel_map,
                patch_index=self.index,
                voxel_history={},
                current_depth_m=self.depth,
                current_intrinsics=(FX, FY, CX, CY, WIDTH, HEIGHT),
                current_world_from_optical=self.pose,
                historical=self.history,
            )
        with self.assertRaises(TypeError):
            _run(self.voxel_map, self.index, depth=self.depth, pose=self.pose,
                 historical=self.history, config={"min_samples": 4})
        bad_pose = self.pose.copy()
        bad_pose[3] = (0.0, 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            _run(self.voxel_map, self.index, depth=self.depth, pose=bad_pose,
                 historical=self.history)
        with self.assertRaises(ValueError):
            HistoricalObservation(
                observation_id="bad",
                depth_m=self.depth[:-1],
                intrinsics=_intrinsics(),
                world_from_optical=self.pose,
            )

    # -- 17. quantisation parity with the map -------------------------
    def test_flat_quantisation_matches_voxel_map(self) -> None:
        lo = np.asarray(self.voxel_map.lo, dtype=np.float64)
        dims = np.asarray(self.voxel_map.dims, dtype=np.int64)
        inv_res = 1.0 / float(self.voxel_map.res)
        points = self.voxel_map.surface_points()
        flat, inside = reliability_mod._voxel_flat(points, lo, dims, inv_res)
        flat = np.asarray(flat)[np.asarray(inside)]
        self.assertEqual(flat.size, points.shape[0])
        centres = reliability_mod._centres_from_flat(
            flat, lo, dims, float(self.voxel_map.res)
        )
        np.testing.assert_allclose(centres, points, atol=1e-12)
        np.testing.assert_allclose(
            np.sort(centres, axis=0)[:, 0], np.sort(points, axis=0)[:, 0]
        )


if __name__ == "__main__":
    unittest.main()
