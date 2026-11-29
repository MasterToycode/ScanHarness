"""Tests for the standalone live point-cloud viewer/publisher.

No Open3D window is ever opened here: the rendering path is exercised through
``apply_frame_to_cloud`` on a plain ``o3d.geometry.PointCloud``.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import live_cloud_viewer as viewer  # noqa: E402
import publish_live_cloud as publisher  # noqa: E402

FIELD_NAMES = (
    "points",
    "colors_rgb",
    "colors_depth",
    "colors_normal",
    "frame_id",
    "timestamp",
    "view_id",
    "mode",
)


def gradient_colors(n: int, offset: int = 0) -> np.ndarray:
    """Per-point distinct colours (never a single block colour)."""
    ramp = np.linspace(0, 255, num=max(n, 1)).astype(np.uint8)
    colors = np.stack(
        [ramp, np.roll(ramp, 17), ((np.arange(max(n, 1)) * 7 + offset) % 256).astype(np.uint8)],
        axis=1,
    )
    return colors[:n]


def sample_points(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, 3)) * 0.1).astype(np.float32)


def read_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


class PublishFrameTests(unittest.TestCase):
    def test_roundtrip_writes_every_contract_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            points = sample_points(6)
            rgb = gradient_colors(6)
            path = publisher.publish_frame(
                out,
                points,
                colors_rgb=rgb,
                colors_depth=gradient_colors(6, 31),
                colors_normal=gradient_colors(6, 63),
                frame_id=7,
                view_id="view_002_top",
                mode="depth",
                timestamp=1234.5,
            )
            self.assertEqual(path, out / viewer.CLOUD_FILENAME)
            self.assertTrue(path.is_file())
            self.assertFalse((out / (viewer.CLOUD_FILENAME + ".tmp")).exists())
            raw = read_npz(path)
            self.assertEqual(set(raw), set(FIELD_NAMES))
            np.testing.assert_array_equal(raw["points"], points)
            np.testing.assert_array_equal(raw["colors_rgb"], rgb)
            self.assertEqual(int(raw["frame_id"]), 7)
            self.assertAlmostEqual(float(raw["timestamp"]), 1234.5, places=6)
            self.assertEqual(str(raw["view_id"]), "view_002_top")
            self.assertEqual(str(raw["mode"]), "depth")

    def test_missing_depth_and_normal_colours_default_to_grey(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = publisher.publish_frame(Path(tmp), sample_points(4), colors_rgb=gradient_colors(4), frame_id=0)
            raw = read_npz(path)
            np.testing.assert_array_equal(raw["colors_depth"], np.full((4, 3), 128, dtype=np.uint8))
            np.testing.assert_array_equal(raw["colors_normal"], np.full((4, 3), 128, dtype=np.uint8))

    def test_new_frame_replaces_previous_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            publisher.publish_frame(out, sample_points(3), colors_rgb=gradient_colors(3), frame_id=0)
            first_sig = viewer.frame_signature(out / viewer.CLOUD_FILENAME)
            path = publisher.publish_frame(out, sample_points(11), colors_rgb=gradient_colors(11), frame_id=1)
            frame = viewer.load_live_cloud(path)
            self.assertEqual(frame.frame_id, 1)
            self.assertEqual(frame.n_points, 11)
            self.assertNotEqual(viewer.frame_signature(path), first_sig)

    def test_empty_cloud_is_publishable(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = np.zeros((0, 3), dtype=np.float32)
            path = publisher.publish_frame(Path(tmp), empty, colors_rgb=np.zeros((0, 3), dtype=np.uint8), frame_id=3)
            frame = viewer.load_live_cloud(path)
            self.assertEqual(frame.n_points, 0)
            self.assertEqual(frame.frame_id, 3)

    def test_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                publisher.publish_frame(out, sample_points(3)[:, :2], colors_rgb=gradient_colors(3), frame_id=0)
            with self.assertRaises(ValueError):
                publisher.publish_frame(out, sample_points(3), colors_rgb=gradient_colors(4), frame_id=0)
            with self.assertRaises(ValueError):
                publisher.publish_frame(out, sample_points(3), colors_rgb=gradient_colors(3) / 255.0, frame_id=0)
            with self.assertRaises(ValueError):
                publisher.publish_frame(out, sample_points(3), colors_rgb=gradient_colors(3), frame_id=0, mode="turbo")


class AtomicWriteTests(unittest.TestCase):
    def test_successful_write_leaves_no_tmp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "latest_cloud.npz"
            payload = {"points": np.zeros((1, 3), dtype=np.float32)}
            publisher.write_npz_atomic(target, payload)
            self.assertTrue(target.is_file())
            self.assertFalse(target.with_name(target.name + ".tmp").exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows blocks replacing an open destination")
    def test_locked_destination_retries_then_cleans_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "latest_cloud.npz"
            publisher.write_npz_atomic(target, {"frame_id": np.asarray(0)})
            tmp_path = target.with_name(target.name + ".tmp")
            with open(target, "rb"):
                with self.assertRaises(PermissionError):
                    publisher.write_npz_atomic(
                        target, {"frame_id": np.asarray(1)}, retries=2, retry_delay=0.01
                    )
            self.assertFalse(tmp_path.exists())
            self.assertEqual(int(read_npz(target)["frame_id"]), 0)


class LoadValidationTests(unittest.TestCase):
    def _write(self, tmp: str, **overrides) -> Path:
        points = sample_points(4)
        payload = {
            "points": points,
            "colors_rgb": gradient_colors(4),
            "colors_depth": gradient_colors(4, 11),
            "colors_normal": gradient_colors(4, 22),
            "frame_id": np.asarray(5, dtype=np.int64),
            "timestamp": np.asarray(1.5, dtype=np.float64),
            "view_id": np.asarray("view_000_left"),
            "mode": np.asarray("rgb"),
        }
        payload.update(overrides)
        path = Path(tmp) / viewer.CLOUD_FILENAME
        with open(path, "wb") as handle:
            np.savez(handle, **payload)
        return path

    def test_missing_field_names_the_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload_path = self._write(tmp)
            with np.load(payload_path) as data:
                arrays = {name: data[name] for name in data.files if name != "colors_normal"}
            with open(payload_path, "wb") as handle:
                np.savez(handle, **arrays)
            with self.assertRaises(ValueError) as ctx:
                viewer.load_live_cloud(payload_path)
            self.assertIn("colors_normal", str(ctx.exception))

    def test_bad_shapes_and_dtypes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, points=sample_points(4)[:, :2])
            with self.assertRaises(ValueError) as ctx:
                viewer.load_live_cloud(path)
            self.assertIn("(N, 3)", str(ctx.exception))

            path = self._write(tmp, points=np.zeros((4, 3), dtype=np.int32))
            with self.assertRaises(ValueError) as ctx:
                viewer.load_live_cloud(path)
            self.assertIn("dtype", str(ctx.exception))

            path = self._write(tmp, colors_rgb=gradient_colors(5))
            with self.assertRaises(ValueError) as ctx:
                viewer.load_live_cloud(path)
            self.assertIn("colors_rgb", str(ctx.exception))

            path = self._write(tmp, colors_rgb=gradient_colors(4) / 255.0)
            with self.assertRaises(ValueError) as ctx:
                viewer.load_live_cloud(path)
            self.assertIn("dtype", str(ctx.exception))

            path = self._write(tmp, points=np.array([[np.nan, 0.0, 0.0]] * 4, dtype=np.float32))
            with self.assertRaises(ValueError) as ctx:
                viewer.load_live_cloud(path)
            self.assertIn("non-finite", str(ctx.exception))

    def test_scalar_fields_are_normalised(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp,
                frame_id=np.asarray(9, dtype=np.int32),
                timestamp=np.asarray(2.25, dtype=np.float32),
                view_id=np.asarray(b"view_007_right"),
                mode=np.asarray("  DePtH "),
            )
            frame = viewer.load_live_cloud(path)
            self.assertEqual(frame.frame_id, 9)
            self.assertAlmostEqual(frame.timestamp, 2.25, places=5)
            self.assertEqual(frame.view_id, "view_007_right")
            self.assertEqual(frame.mode, "depth")

    def test_unknown_mode_falls_back_to_rgb(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, mode=np.asarray("turbo"))
            frame = viewer.load_live_cloud(path)
            self.assertEqual(frame.mode, "rgb")

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            viewer.load_live_cloud(Path(tempfile.gettempdir()) / "definitely-missing-live-cloud.npz")


class ColourSelectionTests(unittest.TestCase):
    def _frame(self, n: int = 8) -> viewer.LiveCloudFrame:
        points = sample_points(n)
        return viewer.LiveCloudFrame(
            points=points.astype(np.float64),
            colors={
                "rgb": gradient_colors(n),
                "depth": gradient_colors(n, 40),
                "normal": gradient_colors(n, 80),
            },
            frame_id=1,
            timestamp=0.0,
            view_id="view_001",
            mode="rgb",
        )

    def test_each_mode_returns_its_own_per_point_array(self):
        frame = self._frame()
        for mode in viewer.MODES:
            colors = viewer.select_colors(frame, mode)
            self.assertEqual(colors.shape, (8, 3))
            self.assertEqual(colors.dtype, np.uint8)
            np.testing.assert_array_equal(colors, frame.colors[mode])
            self.assertGreater(len(np.unique(colors, axis=0)), 1, f"{mode} looks like one block colour")
        self.assertFalse(np.array_equal(frame.colors["rgb"], frame.colors["depth"]))
        self.assertFalse(np.array_equal(frame.colors["depth"], frame.colors["normal"]))

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            viewer.select_colors(self._frame(), "turbo")

    def test_apply_frame_updates_cloud_without_losing_colours(self):
        import open3d as o3d

        cloud = o3d.geometry.PointCloud()
        frame_a = self._frame(6)
        frame_b = viewer.LiveCloudFrame(
            points=sample_points(3, seed=3).astype(np.float64),
            colors={
                "rgb": gradient_colors(3, 9),
                "depth": gradient_colors(3, 29),
                "normal": gradient_colors(3, 49),
            },
            frame_id=2,
            timestamp=1.0,
            view_id="view_002",
            mode="depth",
        )

        viewer.apply_frame_to_cloud(cloud, frame_a, "rgb")
        np.testing.assert_array_equal(np.asarray(cloud.points), frame_a.points)
        np.testing.assert_array_equal(np.rint(np.asarray(cloud.colors) * 255.0), frame_a.colors["rgb"])

        viewer.apply_frame_to_cloud(cloud, frame_b, "depth")
        self.assertEqual(len(cloud.points), 3)
        np.testing.assert_array_equal(np.rint(np.asarray(cloud.colors) * 255.0), frame_b.colors["depth"])

        viewer.apply_frame_to_cloud(cloud, frame_a, "normal")
        self.assertEqual(len(cloud.points), 6)
        np.testing.assert_array_equal(np.rint(np.asarray(cloud.colors) * 255.0), frame_a.colors["normal"])

    def test_title_shows_view_points_and_mode(self):
        frame = self._frame(12)
        title = viewer.format_title(frame, "normal")
        self.assertIn("view_001", title)
        self.assertIn("12", title)
        self.assertIn("NORMAL", title)
        self.assertIn(viewer.WINDOW_TITLE_BASE, title)
        self.assertIn(viewer.CLOUD_FILENAME, viewer.format_waiting_title("runs/live_cloud/latest_cloud.npz"))


class DerivedColourTests(unittest.TestCase):
    def test_depth_colours_vary_with_distance(self):
        points = np.zeros((12, 3), dtype=np.float32)
        points[:, 0] = np.linspace(0.0, 1.2, 12)
        colors = publisher.depth_colors(points, eye=(0.0, 0.0, 0.0))
        self.assertEqual(colors.shape, (12, 3))
        self.assertEqual(colors.dtype, np.uint8)
        self.assertGreater(len(np.unique(colors, axis=0)), 1)

    def test_normal_colours_are_per_point_indices(self):
        rng = np.random.default_rng(0)
        directions = rng.normal(size=(400, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        points = (0.1 * directions).astype(np.float32)
        colors = publisher.normal_colors(points, eye=(0.0, -1.0, 0.0))
        self.assertEqual(colors.shape, (400, 3))
        self.assertEqual(colors.dtype, np.uint8)
        self.assertGreater(len(np.unique(colors, axis=0)), 10)


class PublishPlanTests(unittest.TestCase):
    def test_plan_roundtrip_has_overlay_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = publisher.publish_plan(
                out,
                iteration=3,
                candidate_xy=np.asarray([[1.0, 0.2], [1.1, -0.3]], dtype=np.float32),
                path_xy=np.asarray([[0.0, 0.0], [0.5, 0.2], [1.0, 0.2]], dtype=np.float32),
                selected_xy=np.asarray([1.0, 0.2], dtype=np.float32),
                base_xy=np.asarray([0.0, 0.0], dtype=np.float32),
                camera_xyz=np.asarray([[0.8, 0.2, 0.5]], dtype=np.float32),
                gain=42.0,
                score=17.5,
                feasible_count=2,
                selected_id="c3",
            )
            self.assertTrue(path.is_file())
            data = read_npz(path)
            self.assertEqual(int(data["iteration"]), 3)
            self.assertEqual(data["candidate_xy"].shape, (2, 2))
            self.assertEqual(data["path_xy"].shape, (3, 2))
            self.assertEqual(data["selected_xy"].shape, (2,))
            self.assertEqual(data["camera_xyz"].shape, (1, 3))
            self.assertEqual(str(data["selected_id"]), "c3")
            self.assertAlmostEqual(float(data["gain"]), 42.0)
            self.assertEqual(list(out.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
