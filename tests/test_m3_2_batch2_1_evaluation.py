"""Tests for :mod:`offline_eval.metrics` (M3-2.1 bidirectional evaluation).

No Isaac, no simulator.  Every assertion is a real number computed from a
synthetic mesh whose geometry is known analytically, plus one end-to-end run on
the real M3 GT asset.  Coverage map (label -> test class):

(a) perfect plane: P/R/F1 = 1 ................ TestPerfectPlane
(b) schema, SI keys, JSON round trip ......... TestPerfectPlane
(c) precision uses true triangles, not samples TestPerfectPlane
(d) 2 cm plane offset at tau 1 cm / 4 cm ..... TestOffsetPlane
(e) sphere quantisation precision ............ TestSphere
(f) empty cloud -> literal None, no raise .... TestEmptyCloud
(g) box closest point hand-checked (0.1 m) ... TestClosestPoints
(h) chamfer hand-computed, definition ........ TestChamfer
(i) tolerance monotonicity ................... TestToleranceMonotonicity
(j) normals 0 / 45 / 180 deg, estimated ..... TestNormals
(k) deterministic sampling + cache reuse ..... TestGtSampling
(l) load_gt_mesh lift ........................ TestGtMeshLoading
(m) real GT asset 1.8464 m^2, perfect cloud .. TestRealGtAsset
(n) GT never enters the online path .......... TestGtIsolation
(o) degraded small-sample + input validation . TestDegradedAndValidation

Run::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest tests.test_m3_2_batch2_1_evaluation -v
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from agent_harness.vlm_contracts import ScanContext
from offline_eval import metrics as em

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_GT_ASSET = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
REAL_GT_AREA_M2 = 1.8464


# --------------------------------------------------------------------------- #
# analytic fixtures
# --------------------------------------------------------------------------- #
def plane_mesh(size: float = 1.0):
    """Flat z = 0 rectangle triangulated into two faces (area = size^2)."""
    half = 0.5 * float(size)
    vertices = np.array(
        [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def grid_points(count: int = 10, size: float = 0.9, z: float = 0.0) -> np.ndarray:
    lin = np.linspace(-0.5 * size, 0.5 * size, count)
    xx, yy = np.meshgrid(lin, lin)
    return np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, float(z))])


def rotated_about_x(angle_rad: float) -> np.ndarray:
    return np.array([0.0, -np.sin(angle_rad), np.cos(angle_rad)], dtype=np.float64)


# --------------------------------------------------------------------------- #
# (a)-(c) perfect plane, schema, true-triangle precision
# --------------------------------------------------------------------------- #
class TestPerfectPlane(unittest.TestCase):
    def test_perfect_plane_precision_recall_f1_are_one(self) -> None:
        mesh = plane_mesh()
        samples = grid_points(10)
        points = grid_points(10)

        result = em.evaluate_cloud(points, mesh=mesh, samples=samples)

        self.assertEqual(result["point_count"], 100)
        self.assertEqual(result["gt_sample_count"], 100)
        self.assertAlmostEqual(result["gt_area_m2"], 1.0, places=12)
        for label in ("0.01m", "0.02m", "0.04m"):
            self.assertEqual(result["recall"][label], 1.0)
            self.assertEqual(result["precision"][label], 1.0)
            self.assertEqual(result["f1"][label], 1.0)
            self.assertEqual(result["counts"]["recall"][label], 100)
            self.assertEqual(result["counts"]["precision"][label], 100)
        self.assertLess(result["chamfer"]["l1_m"], 1e-12)
        self.assertLess(result["chamfer"]["l2_m2"], 1e-20)
        self.assertEqual(result["density"]["surface_points_per_m2"], 100.0)

    def test_schema_keys_units_and_json_round_trip(self) -> None:
        result = em.evaluate_cloud(grid_points(6), mesh=plane_mesh(), samples=grid_points(6))

        required = {
            "schema_version",
            "point_count",
            "gt_sample_count",
            "gt_area_m2",
            "tolerances_m",
            "recall",
            "precision",
            "f1",
            "distance",
            "chamfer",
            "density",
            "normals",
            "availability",
            "notes",
        }
        self.assertEqual(required - set(result), set())
        self.assertEqual(em.SCHEMA_VERSION, "m3-2.1.eval.1")
        self.assertEqual(result["schema_version"], em.SCHEMA_VERSION)
        self.assertEqual(em.DEFAULT_TOLERANCES_M, (0.01, 0.02, 0.04))
        self.assertEqual(result["tolerances_m"], [0.01, 0.02, 0.04])
        self.assertIsInstance(result["tolerances_m"][0], float)
        self.assertEqual(set(result["availability"].values()) - {"available", "degraded", "unavailable"}, set())
        self.assertEqual(set(result["distance"]), {"gt_to_recon", "recon_to_gt"})
        for summary in result["distance"].values():
            self.assertEqual(set(summary), {"count", "mean_m", "median_m", "p90_m"})
        self.assertEqual(set(result["chamfer"]), {"l1_m", "l2_m2", "definition"})
        self.assertTrue(result["chamfer"]["definition"])
        self.assertTrue(result["notes"])
        json.dumps(result)  # must be JSON-safe (no tuples/NaN/Path)

    def test_precision_uses_true_triangles_not_gt_sample_positions(self) -> None:
        # A single GT sample sits at the origin; the cloud is spread over the
        # whole plane.  Sample-based precision would collapse to ~0, but every
        # cloud point is exactly on the mesh, so true-triangle precision is 1.
        mesh = plane_mesh()
        samples = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        points = grid_points(10)

        result = em.evaluate_cloud(points, mesh=mesh, samples=samples)

        self.assertEqual(result["precision"]["0.01m"], 1.0)
        self.assertEqual(result["recall"]["0.01m"], 0.0)


# --------------------------------------------------------------------------- #
# (d) 2 cm rigid offset
# --------------------------------------------------------------------------- #
class TestOffsetPlane(unittest.TestCase):
    def test_two_centimetre_offset_at_one_and_four_centimetre_tolerances(self) -> None:
        mesh = plane_mesh()
        samples = grid_points(10)
        points = grid_points(10, z=0.02)

        result = em.evaluate_cloud(points, mesh=mesh, samples=samples, tolerances=(0.01, 0.04))

        self.assertEqual(result["recall"]["0.01m"], 0.0)
        self.assertEqual(result["precision"]["0.01m"], 0.0)
        self.assertIsNone(result["f1"]["0.01m"])  # P + R == 0 -> None by contract

        self.assertEqual(result["recall"]["0.04m"], 1.0)
        self.assertEqual(result["precision"]["0.04m"], 1.0)
        self.assertEqual(result["f1"]["0.04m"], 1.0)

        self.assertAlmostEqual(result["distance"]["gt_to_recon"]["mean_m"], 0.02, places=9)
        self.assertAlmostEqual(result["distance"]["recon_to_gt"]["mean_m"], 0.02, places=9)
        self.assertAlmostEqual(result["distance"]["gt_to_recon"]["median_m"], 0.02, places=9)
        self.assertAlmostEqual(result["distance"]["gt_to_recon"]["p90_m"], 0.02, places=9)
        self.assertAlmostEqual(result["chamfer"]["l1_m"], 0.02, places=9)
        self.assertAlmostEqual(result["chamfer"]["l2_m2"], 4.0e-4, places=12)


# --------------------------------------------------------------------------- #
# (e) sphere quantisation
# --------------------------------------------------------------------------- #
class TestSphere(unittest.TestCase):
    def test_sphere_surface_cloud_is_within_one_centimetre(self) -> None:
        radius = 0.5
        sphere = trimesh.creation.uv_sphere(count=[64, 32], radius=radius)
        rng = np.random.default_rng(7)
        directions = rng.normal(size=(2000, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        points = directions * radius

        result = em.evaluate_cloud(points, mesh=sphere, samples=points)

        self.assertEqual(result["precision"]["0.01m"], 1.0)
        # Faceted icosphere/uv-sphere chord error only: a few tenths of a mm.
        self.assertLess(result["distance"]["recon_to_gt"]["p90_m"], 0.005)
        self.assertGreater(result["distance"]["recon_to_gt"]["mean_m"], 0.0)
        self.assertLess(result["distance"]["recon_to_gt"]["mean_m"], 2.0e-3)
        self.assertAlmostEqual(result["density"]["surface_points_per_m2"], 2000.0 / sphere.area, places=9)


# --------------------------------------------------------------------------- #
# (f) empty cloud
# --------------------------------------------------------------------------- #
class TestEmptyCloud(unittest.TestCase):
    def test_empty_cloud_returns_none_metrics_without_raising(self) -> None:
        result = em.evaluate_cloud(np.empty((0, 3)), mesh=plane_mesh(), samples=grid_points(5))

        self.assertEqual(result["point_count"], 0)
        self.assertEqual(result["gt_sample_count"], 25)
        for key in ("recall", "precision", "f1", "chamfer"):
            self.assertIsNone(result[key])
        for metric in ("recall", "precision", "f1", "chamfer", "density", "normals"):
            self.assertEqual(result["availability"][metric], "unavailable")
        self.assertEqual(result["distance"]["gt_to_recon"]["count"], 0)
        self.assertIsNone(result["distance"]["gt_to_recon"]["mean_m"])
        self.assertIsNone(result["distance"]["recon_to_gt"]["p90_m"])
        self.assertIsNone(result["density"]["surface_points_per_m2"])
        self.assertFalse(result["normals"]["available"])
        self.assertTrue(result["normals"]["reason"])
        self.assertTrue(any("empty" in note for note in result["notes"]))
        json.dumps(result)


# --------------------------------------------------------------------------- #
# (g) closest-point primitives
# --------------------------------------------------------------------------- #
class TestClosestPoints(unittest.TestCase):
    def test_box_closest_points_hand_checked(self) -> None:
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        points = np.array(
            [[0.6, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            dtype=np.float64,
        )

        distances, closest, face_ids = em.closest_points_on_mesh(box, points)

        self.assertAlmostEqual(float(distances[0]), 0.1, places=12)  # 0.6 -> face x = 0.5
        self.assertAlmostEqual(float(distances[1]), 1.5, places=12)  # 2.0 -> face x = 0.5
        self.assertAlmostEqual(float(distances[2]), 0.5, places=12)  # centre -> nearest face
        self.assertAlmostEqual(float(distances[3]), 0.0, places=12)  # exactly on a corner
        np.testing.assert_allclose(closest[0], [0.5, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(closest[1], [0.5, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(closest[3], [0.5, 0.5, 0.5], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(closest[2])), 0.5, places=12)
        self.assertEqual(face_ids.dtype, np.int64)
        self.assertTrue(np.all(face_ids >= 0) and np.all(face_ids < len(box.faces)))

    def test_empty_queries_and_sample_distances(self) -> None:
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        distances, closest, face_ids = em.closest_points_on_mesh(box, np.empty((0, 3)))
        self.assertEqual(distances.shape, (0,))
        self.assertEqual(closest.shape, (0, 3))
        self.assertEqual(face_ids.shape, (0,))

        samples = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        np.testing.assert_allclose(em.closest_distance_to_samples(points, samples), [0.0, 1.0])
        self.assertEqual(em.closest_distance_to_samples(np.empty((0, 3)), samples).shape, (0,))


# --------------------------------------------------------------------------- #
# (h) chamfer, hand-computed
# --------------------------------------------------------------------------- #
class TestChamfer(unittest.TestCase):
    def test_chamfer_hand_computed_for_uniform_1cm_offset(self) -> None:
        # 4 GT samples on z = 0; 4 cloud points directly above them at z = 1 cm.
        # gt->recon = 0.01 in every direction; recon->GT mesh = 0.01 as well.
        samples = np.array(
            [[0.1, 0.1, 0.0], [-0.1, 0.1, 0.0], [0.1, -0.1, 0.0], [-0.1, -0.1, 0.0]],
            dtype=np.float64,
        )
        points = samples + np.array([0.0, 0.0, 0.01])
        result = em.evaluate_cloud(points, mesh=plane_mesh(2.0), samples=samples)

        self.assertAlmostEqual(result["distance"]["gt_to_recon"]["mean_m"], 0.01, places=12)
        self.assertAlmostEqual(result["distance"]["recon_to_gt"]["mean_m"], 0.01, places=12)
        self.assertAlmostEqual(result["chamfer"]["l1_m"], 0.01, places=12)
        self.assertAlmostEqual(result["chamfer"]["l2_m2"], 1.0e-4, places=15)

    def test_chamfer_matches_reported_directional_means(self) -> None:
        result = em.evaluate_cloud(
            grid_points(10, z=0.015), mesh=plane_mesh(), samples=grid_points(10)
        )
        expected_l1 = 0.5 * (
            result["distance"]["gt_to_recon"]["mean_m"] + result["distance"]["recon_to_gt"]["mean_m"]
        )
        self.assertAlmostEqual(result["chamfer"]["l1_m"], expected_l1, places=15)
        # Every distance in both directions is 1.5 cm here, so l2 is exactly
        # the squared offset (up to one ulp of the distance computation).
        self.assertAlmostEqual(result["chamfer"]["l2_m2"], 0.015 ** 2, delta=1e-18)
        definition = result["chamfer"]["definition"]
        self.assertIn("l1_m", definition)
        self.assertIn("l2_m2", definition)
        self.assertIn("nearest", definition)


# --------------------------------------------------------------------------- #
# (i) tolerance monotonicity
# --------------------------------------------------------------------------- #
class TestToleranceMonotonicity(unittest.TestCase):
    def test_precision_and_recall_are_monotone_in_tolerance(self) -> None:
        mesh = plane_mesh()
        samples = grid_points(10)
        points = np.concatenate(
            [grid_points(10, z=0.0), grid_points(10, z=0.015), grid_points(10, z=0.03)], axis=0
        )

        result = em.evaluate_cloud(points, mesh=mesh, samples=samples, tolerances=(0.01, 0.02, 0.04))
        labels = ("0.01m", "0.02m", "0.04m")
        recall = [result["recall"][label] for label in labels]
        precision = [result["precision"][label] for label in labels]

        self.assertEqual(recall, [1.0, 1.0, 1.0])  # the z = 0 copy covers every sample
        self.assertAlmostEqual(precision[0], 1.0 / 3.0, places=12)
        self.assertAlmostEqual(precision[1], 2.0 / 3.0, places=12)
        self.assertEqual(precision[2], 1.0)
        for lower, higher in zip(precision, precision[1:]):
            self.assertLessEqual(lower, higher)
        for lower, higher in zip(recall, recall[1:]):
            self.assertLessEqual(lower, higher)


# --------------------------------------------------------------------------- #
# (j) normals
# --------------------------------------------------------------------------- #
class TestNormals(unittest.TestCase):
    def setUp(self) -> None:
        self.mesh = plane_mesh()
        self.points = grid_points(10)
        self.samples = grid_points(10)

    def _evaluate(self, normals):
        return em.evaluate_cloud(
            self.points, mesh=self.mesh, samples=self.samples, normals=normals
        )

    def test_parallel_normals_are_zero_degrees(self) -> None:
        result = self._evaluate(np.tile([0.0, 0.0, 1.0], (self.points.shape[0], 1)))
        block = result["normals"]

        self.assertTrue(block["available"])
        self.assertTrue(block["estimated"])
        self.assertAlmostEqual(block["angle_mean_deg"], 0.0, places=9)
        self.assertAlmostEqual(block["angle_median_deg"], 0.0, places=9)
        self.assertEqual(block["angle_within_30deg_fraction"], 1.0)
        self.assertAlmostEqual(block["point_to_plane_distance_median_m"], 0.0, places=12)
        self.assertEqual(result["availability"]["normals"], "available")

    def test_tilted_normals_are_45_degrees(self) -> None:
        tilted = rotated_about_x(np.pi / 4.0)
        result = self._evaluate(np.tile(tilted, (self.points.shape[0], 1)))
        block = result["normals"]

        self.assertAlmostEqual(block["angle_mean_deg"], 45.0, places=6)
        self.assertAlmostEqual(block["angle_median_deg"], 45.0, places=6)
        self.assertEqual(block["angle_within_30deg_fraction"], 0.0)

    def test_flipped_normals_are_unoriented(self) -> None:
        # PCA normals are sign-ambiguous: a flipped normal still points along the
        # same axis, so the angle uses |cos| and must read 0 deg, not 180 deg.
        result = self._evaluate(np.tile([0.0, 0.0, -1.0], (self.points.shape[0], 1)))
        block = result["normals"]

        self.assertAlmostEqual(block["angle_mean_deg"], 0.0, places=6)
        self.assertAlmostEqual(block["angle_median_deg"], 0.0, places=6)
        self.assertEqual(block["angle_within_30deg_fraction"], 1.0)

    def test_absent_normals_mark_metric_unavailable(self) -> None:
        result = em.evaluate_cloud(self.points, mesh=self.mesh, samples=self.samples)
        block = result["normals"]

        self.assertFalse(block["available"])
        self.assertFalse(block["estimated"])
        self.assertIn("reason", block)
        self.assertTrue(block["reason"])
        self.assertEqual(result["availability"]["normals"], "unavailable")

    def test_non_unit_normals_are_normalised_before_comparison(self) -> None:
        result = self._evaluate(np.tile([0.0, 0.0, 5.0], (self.points.shape[0], 1)))
        self.assertAlmostEqual(result["normals"]["angle_mean_deg"], 0.0, places=6)

        with self.assertRaises(ValueError):
            self._evaluate(np.zeros((self.points.shape[0], 3)))


# --------------------------------------------------------------------------- #
# (k) sampling determinism + cache
# --------------------------------------------------------------------------- #
class TestGtSampling(unittest.TestCase):
    def test_surface_sampling_is_deterministic(self) -> None:
        mesh = plane_mesh(2.0)
        first, first_meta = em.sample_gt_surface(mesh, count=257)
        second, second_meta = em.sample_gt_surface(mesh, count=257)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (257, 3))
        self.assertEqual(first.dtype, np.float64)
        self.assertEqual(first_meta["source"], "sampled")
        self.assertEqual(first_meta["count"], 257)
        self.assertEqual(first_meta["seed"], em.DEFAULT_SAMPLE_SEED)
        self.assertEqual(second_meta["source"], "sampled")
        np.testing.assert_allclose(first[:, 2], 0.0, atol=0.0)  # plane z = 0
        self.assertAlmostEqual(first_meta["mesh_area_m2"], 4.0, places=12)

    def test_cache_round_trip_reuses_exact_samples(self) -> None:
        mesh = plane_mesh(2.0)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "nested" / "gt_samples.npy"
            self.assertFalse(cache.exists())

            sampled, sampled_meta = em.sample_gt_surface(mesh, count=300, cache_path=cache)
            self.assertTrue(cache.is_file())
            self.assertEqual(sampled_meta["source"], "sampled")
            self.assertEqual(np.load(cache).shape, (300, 3))

            reused, reused_meta = em.sample_gt_surface(mesh, count=9999, cache_path=cache)
            np.testing.assert_array_equal(sampled, reused)  # bitwise identical
            self.assertEqual(reused_meta["source"], "cache")
            self.assertEqual(reused_meta["count"], 300)
            self.assertEqual(reused_meta["requested_count"], 9999)
            self.assertEqual(reused_meta["cache_path"], str(cache))

            again = em.evaluate_cloud(
                grid_points(5), mesh=mesh, samples=sampled, tolerances=(0.01,)
            )
            self.assertEqual(again["gt_sample_count"], 300)


# --------------------------------------------------------------------------- #
# (l) mesh loading
# --------------------------------------------------------------------------- #
class TestGtMeshLoading(unittest.TestCase):
    def test_load_gt_mesh_applies_lift_in_z(self) -> None:
        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "box.obj"
            box.export(str(path))

            lifted = em.load_gt_mesh(path, lift_m=0.45)
            self.assertAlmostEqual(float(lifted.bounds[0][2]), -0.05, places=6)
            self.assertAlmostEqual(float(lifted.bounds[1][2]), 0.95, places=6)
            self.assertAlmostEqual(float(lifted.bounds[0][0]), -0.5, places=6)
            self.assertAlmostEqual(float(lifted.area), 6.0, places=6)

            unshifted = em.load_gt_mesh(path)
            self.assertAlmostEqual(float(unshifted.bounds[0][2]), -0.5, places=6)


# --------------------------------------------------------------------------- #
# (m) real GT asset
# --------------------------------------------------------------------------- #
class TestRealGtAsset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REAL_GT_ASSET.is_file():
            raise unittest.SkipTest(f"missing GT asset: {REAL_GT_ASSET}")
        cls.mesh = em.load_gt_mesh(REAL_GT_ASSET, lift_m=0.45)
        cls.samples, cls.sample_meta = em.sample_gt_surface(cls.mesh, count=4000)

    def test_gt_asset_area_and_lift(self) -> None:
        self.assertAlmostEqual(float(self.mesh.area), REAL_GT_AREA_M2, places=3)
        self.assertAlmostEqual(float(self.mesh.bounds[0][2]), 0.45, places=3)
        self.assertEqual(self.sample_meta["source"], "sampled")
        self.assertEqual(self.sample_meta["count"], 4000)

    def test_cloud_equal_to_gt_samples_scores_perfectly(self) -> None:
        result = em.evaluate_cloud(self.samples, mesh=self.mesh, samples=self.samples)

        self.assertEqual(result["gt_sample_count"], 4000)
        self.assertAlmostEqual(result["gt_area_m2"], REAL_GT_AREA_M2, places=3)
        for label in ("0.01m", "0.02m", "0.04m"):
            self.assertEqual(result["recall"][label], 1.0)
            self.assertEqual(result["precision"][label], 1.0)
            self.assertEqual(result["f1"][label], 1.0)
        # Points were sampled on triangles, so the exact mesh distance is ~0.
        self.assertLess(result["distance"]["recon_to_gt"]["mean_m"], 1e-6)
        self.assertLess(result["chamfer"]["l1_m"], 1e-6)
        self.assertEqual(result["availability"]["precision"], "available")
        self.assertEqual(result["availability"]["recall"], "available")


# --------------------------------------------------------------------------- #
# (n) GT isolation
# --------------------------------------------------------------------------- #
class TestGtIsolation(unittest.TestCase):
    def test_scan_context_defaults_to_no_ground_truth(self) -> None:
        fields = {field.name: field for field in dataclasses.fields(ScanContext)}
        self.assertIn("gt_present", fields)
        self.assertIs(fields["gt_present"].default, False)

    def test_online_harness_never_imports_offline_eval_or_trimesh(self) -> None:
        harness_dir = PROJECT_ROOT / "agent_harness"
        files = sorted(harness_dir.rglob("*.py"))
        self.assertGreaterEqual(len(files), 20, "agent_harness scan found too few files")
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(
                "offline_eval", text, msg=f"{path.name} references offline_eval"
            )
            self.assertNotIn("trimesh", text, msg=f"{path.name} references trimesh")


# --------------------------------------------------------------------------- #
# (o) degraded availability + validation
# --------------------------------------------------------------------------- #
class TestDegradedAndValidation(unittest.TestCase):
    def test_small_gt_sample_count_is_degraded_not_available(self) -> None:
        result = em.evaluate_cloud(
            grid_points(10), mesh=plane_mesh(), samples=grid_points(5)
        )
        self.assertEqual(result["gt_sample_count"], 25)
        self.assertEqual(result["availability"]["recall"], "degraded")
        self.assertEqual(result["availability"]["f1"], "degraded")
        self.assertEqual(result["availability"]["chamfer"], "degraded")
        self.assertEqual(result["availability"]["distance.gt_to_recon"], "degraded")
        self.assertEqual(result["availability"]["precision"], "available")
        self.assertTrue(any("degraded" in note for note in result["notes"]))

    def test_invalid_inputs_raise_clearly(self) -> None:
        mesh = plane_mesh()
        samples = grid_points(3)

        with self.assertRaises(ValueError):
            em.evaluate_cloud(np.zeros((4, 2)), mesh=mesh, samples=samples)
        with self.assertRaises(ValueError):
            em.evaluate_cloud(np.array([[np.nan, 0.0, 0.0]]), mesh=mesh, samples=samples)
        with self.assertRaises(ValueError):
            em.evaluate_cloud(grid_points(3), mesh=mesh, samples=np.empty((0, 3)))
        with self.assertRaises(TypeError):
            em.evaluate_cloud(grid_points(3), mesh=object(), samples=samples)
        with self.assertRaises(ValueError):
            em.evaluate_cloud(grid_points(3), mesh=mesh, samples=samples, tolerances=())
        with self.assertRaises(ValueError):
            em.evaluate_cloud(grid_points(3), mesh=mesh, samples=samples, tolerances=(0.0,))
        with self.assertRaises(ValueError):
            em.sample_gt_surface(mesh, count=0)


if __name__ == "__main__":
    unittest.main()
