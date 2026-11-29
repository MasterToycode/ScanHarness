"""Cross-arm cloud preprocessing: snap to voxel centres (``--snap-clouds``)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _module():
    path = ROOT / "scripts" / "evaluate_clouds.py"
    spec = importlib.util.spec_from_file_location("_evaluate_clouds_probe", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestSnapToVoxelCentres(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _module()

    def test_points_snap_to_the_centre_of_their_cell(self) -> None:
        points = np.array([[0.001, 0.004, 0.006], [0.019, 0.014, 0.011]], dtype=np.float64)
        snapped = self.mod.snap_to_voxel_centres(points, origin=(0.0, 0.0, 0.0), voxel_size=0.01)
        np.testing.assert_allclose(snapped[0], [0.005, 0.005, 0.005], atol=1e-12)
        np.testing.assert_allclose(snapped[1], [0.015, 0.015, 0.015], atol=1e-12)

    def test_origin_offsets_the_grid(self) -> None:
        snapped = self.mod.snap_to_voxel_centres(
            np.array([[0.0, 0.0, 0.0]]), origin=(-0.01, 0.0, 0.0), voxel_size=0.01
        )
        np.testing.assert_allclose(snapped[0], [0.005, 0.005, 0.005], atol=1e-12)

    def test_empty_cloud_keeps_its_shape(self) -> None:
        snapped = self.mod.snap_to_voxel_centres(
            np.zeros((0, 3)), origin=(0.0, 0.0, 0.0), voxel_size=0.01
        )
        self.assertEqual(snapped.shape, (0, 3))

    def test_snapping_is_idempotent(self) -> None:
        points = np.random.default_rng(0).uniform(0.0, 0.05, size=(64, 3))
        once = self.mod.snap_to_voxel_centres(points, origin=(0.0, 0.0, 0.0), voxel_size=0.005)
        twice = self.mod.snap_to_voxel_centres(once, origin=(0.0, 0.0, 0.0), voxel_size=0.005)
        np.testing.assert_allclose(once, twice, atol=1e-12)

    def test_ruler_records_the_preprocessing(self) -> None:
        parser = self.mod._parser()
        base = ["--episode", "e", "--object-id", "mug", "--out", "x.json"]
        default = parser.parse_args(base)
        snapped = parser.parse_args([*base, "--snap-clouds"])
        self.assertFalse(default.snap_clouds)
        self.assertTrue(snapped.snap_clouds)


if __name__ == "__main__":
    unittest.main()
