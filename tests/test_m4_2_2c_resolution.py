"""Unit tests for the M4-2.2C offline resolution-sweep experiment.

Everything here is synthetic: a pinhole camera rendering a plane, a two-triangle
GT plane and hand-built rows.  No Isaac, no recorded episode and no long run.
"""

from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.run_m4_2_2c_resolution_experiment as resexp  # noqa: E402

try:
    import trimesh
except Exception:  # pragma: no cover - trimesh is installed on this machine
    trimesh = None

WIDTH, HEIGHT = 64, 48
FX = FY = 100.0
CX = (WIDTH - 1) / 2.0
CY = (HEIGHT - 1) / 2.0
PLANE_DEPTH_M = 1.0
# z = 1.0 falls on a voxel centre at 0.04 m (lo_z = 0.9) but not at 0.08 m.
BOUNDS = ((-0.4, -0.3, 0.9), (0.4, 0.3, 1.1))
X_HALF = CX / FX  # 0.315 m
Y_HALF = CY / FY  # 0.235 m


def _intrinsics() -> dict[str, float]:
    return {
        "width": int(WIDTH),
        "height": int(HEIGHT),
        "fx": float(FX),
        "fy": float(FY),
        "cx": float(CX),
        "cy": float(CY),
    }


def _plane_frame(index: int = 0, *, depth_m: float = PLANE_DEPTH_M) -> resexp.Frame:
    return resexp.Frame(
        episode_id="synthetic",
        observation_id=f"obs_{index:06d}",
        index=int(index),
        depth=np.full((HEIGHT, WIDTH), float(depth_m), dtype=np.float32),
        target_mask=np.ones((HEIGHT, WIDTH), dtype=bool),
        intrinsics=_intrinsics(),
        world_from_camera=np.eye(4, dtype=np.float64),
        step=int(index),
        map_version=int(index) + 1,
    )


def _plane_mesh():
    vertices = np.array(
        [
            [-X_HALF, -Y_HALF, PLANE_DEPTH_M],
            [X_HALF, -Y_HALF, PLANE_DEPTH_M],
            [X_HALF, Y_HALF, PLANE_DEPTH_M],
            [-X_HALF, Y_HALF, PLANE_DEPTH_M],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _plane_points(resolution: float, *, bounds=BOUNDS) -> np.ndarray:
    voxel_map, _timings = resexp.fuse_frames([_plane_frame()], resolution, bounds)
    return voxel_map.surface_points()


def _fabricated_stats(resolution: float, *, n_frames: int = 3) -> dict:
    return {
        "resolution_m": float(resolution),
        "resolution_mm": float(resolution) * 1000.0,
        "n_frames": int(n_frames),
        "n_voxels": 1000,
        "surface_voxels": 40,
        "surface_points": 40,
        "map_bytes": 6000,
        "map_mib": 6000.0 / (1024.0 * 1024.0),
        "fusion_median_ms": 1.5,
        "fusion_total_ms": 4.5,
    }


def _fabricated_gt(offset: float = 0.0) -> dict:
    return {
        "recall": {"0.01m": 0.1 + offset, "0.02m": 0.2 + offset, "0.04m": 0.3 + offset},
        "precision": {"0.01m": 0.4 + offset, "0.02m": 0.5 + offset, "0.04m": 0.6 + offset},
        "f1": {"0.01m": 0.1, "0.02m": 0.25 + offset, "0.04m": 0.4},
        "distance": {
            "gt_to_recon": {"count": 800, "median_m": 0.001, "p90_m": 0.002},
            "recon_to_gt": {"count": 40, "median_m": 0.003, "p90_m": 0.004},
        },
        "chamfer": {"l1_m": 0.002, "l2_m2": 1.0e-5},
    }


class ResolutionParsingTests(unittest.TestCase):
    def test_parse_resolutions_order_and_dedupe(self) -> None:
        self.assertEqual(
            resexp.parse_resolutions("0.08, 0.04,0.02;0.01,0.08"),
            (0.08, 0.04, 0.02, 0.01),
        )
        self.assertEqual(resexp.parse_resolutions(" 0.02 "), (0.02,))

    def test_parse_resolutions_rejects_bad_values(self) -> None:
        for text in ("", "   ", "0.08,0", "-0.02", "nan", "0.04,abc"):
            with self.assertRaises(ValueError, msg=text):
                resexp.parse_resolutions(text)

    def test_resolution_label(self) -> None:
        self.assertEqual(resexp.resolution_label(0.08), "0.08")
        self.assertEqual(resexp.resolution_label(0.01), "0.01")


class MemoryEstimateTests(unittest.TestCase):
    def test_estimate_matches_actual_map_arrays(self) -> None:
        lo, hi = BOUNDS
        for resolution in (0.08, 0.04, 0.02):
            voxel_map, _timings = resexp.fuse_frames([], resolution, (lo, hi))
            self.assertEqual(
                resexp.map_memory_bytes(voxel_map),
                resexp.estimate_map_memory_bytes((lo, hi), resolution),
                msg=f"resolution {resolution}",
            )

    def test_estimate_grows_for_finer_resolution(self) -> None:
        coarse = resexp.estimate_map_memory_bytes(BOUNDS, 0.04)
        fine = resexp.estimate_map_memory_bytes(BOUNDS, 0.02)
        self.assertGreater(fine, 2 * coarse)  # ~8x in 3-D, definitely > 2x


class FusionTests(unittest.TestCase):
    def test_fuse_frames_never_takes_ground_truth(self) -> None:
        signature = inspect.signature(resexp.fuse_frames)
        self.assertEqual(list(signature.parameters), ["frames", "resolution", "bounds"])
        lowered = inspect.getsource(resexp.fuse_frames).lower()
        for token in ("gt", "mesh", "closest_points_on_mesh", "sample_gt_surface"):
            self.assertNotIn(token, lowered, msg=f"fuse_frames references {token!r}")

    def test_fuse_frames_drops_points_outside_bounds(self) -> None:
        tight = ((-0.1, -0.3, 0.9), (0.1, 0.3, 1.1))
        tight_map, _timings = resexp.fuse_frames([_plane_frame()], 0.04, tight)
        tight_points = tight_map.surface_points()
        self.assertGreater(tight_points.shape[0], 0)
        lo, hi = np.asarray(tight, dtype=float)
        self.assertTrue(np.all(tight_points >= lo - 1e-12))
        self.assertTrue(np.all(tight_points <= hi + 1e-12))

        wide_map, _timings = resexp.fuse_frames([_plane_frame()], 0.04, BOUNDS)
        self.assertGreater(wide_map.surface_points().shape[0], tight_points.shape[0])

    def test_fuse_frames_empty_batch(self) -> None:
        voxel_map, timings = resexp.fuse_frames([], 0.04, BOUNDS)
        self.assertEqual(timings, [])
        self.assertEqual(voxel_map.n_frames, 0)
        self.assertEqual(voxel_map.n_surface, 0)
        points = voxel_map.surface_points()
        self.assertEqual(points.shape, (0, 3))

    def test_fuse_one_resolution_stats(self) -> None:
        item = resexp.fuse_one_resolution([_plane_frame()], 0.04, BOUNDS)
        stats = item["stats"]
        self.assertEqual(stats["n_frames"], 1)
        self.assertGreater(stats["surface_voxels"], 0)
        self.assertEqual(stats["surface_points"], stats["surface_voxels"])
        self.assertEqual(stats["surface_points"], item["surface_points"].shape[0])
        self.assertEqual(stats["n_voxels"], int(np.prod(stats["dims"])))
        self.assertEqual(stats["dims"][:2], [20, 15])
        self.assertAlmostEqual(stats["quantisation_upper_bound_m"], 0.5 * np.sqrt(3.0) * 0.04)
        self.assertIsNotNone(stats["fusion_median_ms"])
        self.assertIsNotNone(stats["fusion_total_ms"])


class GtEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        if trimesh is None:  # pragma: no cover
            self.skipTest("trimesh is not installed")

    def test_empty_cloud_reports_none_not_zero(self) -> None:
        mesh = _plane_mesh()
        samples, _meta = resexp.sample_gt_surface(mesh, count=200)
        result = resexp.evaluate_against_gt(np.empty((0, 3)), gt_mesh=mesh, gt_samples=samples)
        self.assertEqual(result["point_count"], 0)
        for block in ("recall", "precision", "f1"):
            self.assertTrue(all(value is None for value in result[block].values()))
        self.assertIsNone(result["chamfer"])
        self.assertEqual(result["availability"], "unavailable")

    def test_metrics_match_offline_eval_evaluate_cloud(self) -> None:
        from offline_eval.metrics import evaluate_cloud, sample_gt_surface

        mesh = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
        samples, _meta = sample_gt_surface(mesh, count=800)
        surface, _face_ids = trimesh.sample.sample_surface(mesh, 96, seed=7)
        rng = np.random.default_rng(3)
        points = surface + rng.normal(scale=0.008, size=surface.shape)

        ours = resexp.evaluate_against_gt(
            points, gt_mesh=mesh, gt_samples=samples, tolerances=resexp.TOLERANCES_M
        )
        reference = evaluate_cloud(
            points, mesh=mesh, samples=samples, tolerances=resexp.TOLERANCES_M
        )
        for label in ("0.01m", "0.02m", "0.04m"):
            self.assertAlmostEqual(ours["recall"][label], reference["recall"][label], places=12)
            self.assertAlmostEqual(
                ours["precision"][label], reference["precision"][label], places=12
            )
            self.assertAlmostEqual(ours["f1"][label], reference["f1"][label], places=12)
        self.assertAlmostEqual(
            ours["chamfer"]["l1_m"], reference["chamfer"]["l1_m"], places=12
        )
        self.assertAlmostEqual(
            ours["chamfer"]["l2_m2"], reference["chamfer"]["l2_m2"], places=12
        )
        self.assertAlmostEqual(
            ours["distance"]["recon_to_gt"]["median_m"],
            reference["distance"]["recon_to_gt"]["median_m"],
            places=12,
        )

    def test_finer_resolution_does_not_hurt_plane_metrics(self) -> None:
        mesh = _plane_mesh()
        samples, _meta = resexp.sample_gt_surface(mesh, count=800)
        coarse = resexp.evaluate_against_gt(
            _plane_points(0.08), gt_mesh=mesh, gt_samples=samples
        )
        fine = resexp.evaluate_against_gt(
            _plane_points(0.04), gt_mesh=mesh, gt_samples=samples
        )
        self.assertGreaterEqual(fine["precision"]["0.01m"], coarse["precision"]["0.01m"])
        self.assertGreater(fine["precision"]["0.01m"], coarse["precision"]["0.01m"])
        self.assertLessEqual(
            fine["distance"]["recon_to_gt"]["median_m"],
            coarse["distance"]["recon_to_gt"]["median_m"] + 1e-12,
        )
        self.assertGreaterEqual(
            fine["recall"]["0.04m"], coarse["recall"]["0.04m"] - 1e-9
        )


class TableTests(unittest.TestCase):
    def test_build_row_flattens_metrics(self) -> None:
        row = resexp.build_row(
            "ep_a",
            {"stats": _fabricated_stats(0.02), "gt": _fabricated_gt()},
        )
        self.assertEqual(row["episode_id"], "ep_a")
        self.assertEqual(row["resolution_mm"], 20.0)
        self.assertAlmostEqual(row["recall_0.02m"], 0.2)
        self.assertAlmostEqual(row["precision_0.04m"], 0.6)
        self.assertAlmostEqual(row["f1_0.02m"], 0.25)
        self.assertAlmostEqual(row["distance_recon_to_gt_median_m"], 0.003)
        self.assertAlmostEqual(row["chamfer_l1_m"], 0.002)

    def test_aggregate_rows_mean_and_median(self) -> None:
        rows = [
            {"resolution_m": 0.02, "recall_0.02m": 0.5, "precision_0.02m": 0.8},
            {"resolution_m": 0.02, "recall_0.02m": 0.7, "precision_0.02m": 0.6},
            {"resolution_m": 0.04, "recall_0.02m": 0.3, "precision_0.02m": None},
        ]
        aggregate = resexp.aggregate_rows(rows)
        self.assertEqual(aggregate["0.02"]["episodes"], 2)
        self.assertAlmostEqual(aggregate["0.02"]["recall_0.02m"]["median"], 0.6)
        self.assertAlmostEqual(aggregate["0.02"]["recall_0.02m"]["mean"], 0.6)
        self.assertAlmostEqual(aggregate["0.02"]["precision_0.02m"]["median"], 0.7)
        self.assertEqual(aggregate["0.04"]["precision_0.02m"]["n"], 0)
        self.assertIsNone(aggregate["0.04"]["precision_0.02m"]["median"])
        self.assertIsNotNone(aggregate["0.04"]["recall_0.02m"]["mean"])
        self.assertAlmostEqual(aggregate["0.04"]["recall_0.02m"]["median"], 0.3)

    def test_csv_row_count_and_header(self) -> None:
        rows = [
            resexp.build_row("ep_a", {"stats": _fabricated_stats(0.08), "gt": _fabricated_gt()}),
            resexp.build_row("ep_a", {"stats": _fabricated_stats(0.02), "gt": _fabricated_gt(0.1)}),
            resexp.build_row("ep_b", {"stats": _fabricated_stats(0.02), "gt": _fabricated_gt(0.2)}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "per_resolution.csv"
            resexp._write_csv(path, rows)
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(rows) + 1)
        header = lines[0].split(",")
        self.assertEqual(tuple(header), resexp.CSV_FIELDS)
        self.assertIn("recall_0.02m", header)
        self.assertEqual(len(lines[1].split(",")), len(resexp.CSV_FIELDS))

    def test_make_figures_writes_four_pngs(self) -> None:
        rows = [
            resexp.build_row("ep_a", {"stats": _fabricated_stats(0.08), "gt": _fabricated_gt()}),
            resexp.build_row("ep_a", {"stats": _fabricated_stats(0.02), "gt": _fabricated_gt(0.1)}),
        ]
        aggregate = resexp.aggregate_rows(rows)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            paths = resexp.make_figures(out_dir, resexp.figure_series(aggregate))
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            names = {path.name for path in paths}
        self.assertEqual(
            names,
            {
                "recall_precision_2cm.png",
                "distance_median_p90.png",
                "memory.png",
                "runtime.png",
            },
        )
        self.assertEqual(resexp.MODE_NOTE, "固定观测离线重建（不是在线扫描）")


if __name__ == "__main__":
    unittest.main()
