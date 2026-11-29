"""Tests for IO (run directories, JSON, PNG/NPY, binary PLY)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rgbd_recon.geometry import reconstruct_frame
from rgbd_recon.io import (
    create_run_dir,
    read_ply_binary,
    save_depth_npy,
    save_depth_vis_png,
    save_rgb_png,
    update_run_metadata,
    write_json,
    write_ply_binary,
    write_run_bundle,
)
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
from rgbd_recon.types import (
    DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE,
    CameraIntrinsics,
    RGBDFrame,
)


def make_frame() -> RGBDFrame:
    width, height = 8, 6
    rgb = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
    depth = np.full((height, width), 2.0, dtype=np.float32)
    intrinsics = CameraIntrinsics(
        width=width, height=height, fx=10.0, fy=12.0, cx=3.5, cy=2.5
    )
    pose = Transform.from_translation([1.0, 2.0, 3.0], CAMERA_OPTICAL_FRAME, WORLD_FRAME)
    return RGBDFrame(
        rgb=rgb,
        depth=depth,
        intrinsics=intrinsics,
        camera_pose=pose,
        timestamp=1_700_000_000.0,
        frame_id="io_test",
        depth_type=DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE,
    )


class RunDirectoryTests(unittest.TestCase):
    def test_run_directories_are_unique(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = create_run_dir(tmp)
            second = create_run_dir(tmp)
            self.assertTrue(first.is_dir() and second.is_dir())
            self.assertNotEqual(first, second)

    def test_existing_run_file_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = create_run_dir(tmp)
            target = run_dir / "RGB.png"
            save_rgb_png(target, np.zeros((2, 2, 3), dtype=np.uint8))
            with self.assertRaises(FileExistsError):
                save_rgb_png(target, np.ones((2, 2, 3), dtype=np.uint8))


class PlyTests(unittest.TestCase):
    def test_roundtrip_and_binary_layout(self) -> None:
        rng = np.random.default_rng(5)
        points = rng.normal(size=(123, 3)).astype(np.float32)
        colors = rng.integers(0, 256, size=(123, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.ply"
            write_ply_binary(path, points, colors, comment="unit test")
            restored_points, restored_colors = read_ply_binary(path)
            np.testing.assert_array_equal(restored_points, points)
            np.testing.assert_array_equal(restored_colors, colors)

            raw = path.read_bytes()
            offset = raw.index(b"end_header\n") + len(b"end_header\n")
            self.assertEqual(len(raw) - offset, 123 * 15)
            self.assertIn(b"format binary_little_endian 1.0", raw)
            self.assertIn(b"element vertex 123", raw)

    def test_empty_ply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.ply"
            write_ply_binary(path, np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8))
            points, colors = read_ply_binary(path)
            self.assertEqual(points.shape, (0, 3))
            self.assertEqual(colors.shape, (0, 3))

    def test_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.ply"
            points = np.zeros((1, 3), dtype=np.float32)
            colors = np.zeros((1, 3), dtype=np.uint8)
            write_ply_binary(path, points, colors)
            with self.assertRaises(FileExistsError):
                write_ply_binary(path, points, colors)


class JsonAndImageTests(unittest.TestCase):
    def test_json_serializes_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "payload.json"
            write_json(
                path,
                {
                    "array": np.arange(3, dtype=np.float32),
                    "scalar": np.float64(1.5),
                    "integer": np.int64(7),
                    "path": Path(tmp),
                },
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["array"], [0.0, 1.0, 2.0])
            self.assertEqual(payload["scalar"], 1.5)
            self.assertEqual(payload["integer"], 7)

    def test_depth_npy_and_visualisation_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            depth = np.array([[0.5, 1.0], [np.nan, 2.0]], dtype=np.float32)
            npy_path = Path(tmp) / "Depth.npy"
            save_depth_npy(npy_path, depth)
            restored = np.load(npy_path)
            np.testing.assert_array_equal(restored, depth)

            png_path = Path(tmp) / "Depth.png"
            info = save_depth_vis_png(png_path, depth)
            self.assertTrue(png_path.exists())
            self.assertAlmostEqual(info["display_min_m"], 0.5)
            self.assertAlmostEqual(info["display_max_m"], 2.0)
            from PIL import Image

            image = np.asarray(Image.open(png_path))
            self.assertEqual(image.shape, (2, 2))
            self.assertEqual(int(image[0, 0]), 0)
            self.assertEqual(int(image[1, 1]), 255)
            self.assertEqual(int(image[1, 0]), 0)

    def test_rgb_png_rejects_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_rgb_png(Path(tmp) / "bad.png", np.zeros((2, 2, 3), dtype=np.float32))


class RunBundleTests(unittest.TestCase):
    def test_required_artifacts_written(self) -> None:
        frame = make_frame()
        result = reconstruct_frame(frame)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = create_run_dir(tmp)
            paths = write_run_bundle(run_dir, frame, result, run_info={"note": "unit test"})
            expected = {
                "RGB.png",
                "Depth.npy",
                "Depth.png",
                "intrinsics.json",
                "camera_pose.json",
                "metadata.json",
                "pointcloud_camera.ply",
                "pointcloud_world.ply",
            }
            self.assertEqual(set(names for names in (Path(path).name for path in paths.values())), expected)
            for name in expected:
                self.assertTrue((run_dir / name).is_file(), name)

            metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["resolution"], {"width": 8, "height": 6})
            self.assertEqual(metadata["depth_units"], "metres")
            self.assertEqual(metadata["reconstruction"]["valid_pixels"], 48)
            self.assertEqual(metadata["camera_pose"]["from_frame"], CAMERA_OPTICAL_FRAME)
            self.assertEqual(metadata["camera_pose"]["to_frame"], WORLD_FRAME)
            self.assertEqual(metadata["run_info"], {"note": "unit test"})

            points, colors = read_ply_binary(run_dir / "pointcloud_world.ply")
            self.assertEqual(points.shape, (48, 3))
            self.assertEqual(colors.shape, (48, 3))
            np.testing.assert_allclose(points[:, 0], result.pointcloud_world.points[:, 0])

    def test_update_metadata_replaces_only_run_info(self) -> None:
        frame = make_frame()
        result = reconstruct_frame(frame)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = create_run_dir(tmp)
            paths = write_run_bundle(run_dir, frame, result, run_info={"stage": "initial"})
            metadata_path = Path(paths["metadata"])
            before = json.loads(metadata_path.read_text(encoding="utf-8"))
            update_run_metadata(run_dir, {"stage": "final", "checks": {"ok": True}})
            after = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(after["run_info"], {"stage": "final", "checks": {"ok": True}})
            self.assertEqual(after["reconstruction"], before["reconstruction"])
            self.assertEqual(after["artifacts"], before["artifacts"])


if __name__ == "__main__":
    unittest.main()
