"""Online multires mirror (M4-2.2C, C1) — offline unit tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agent_harness.multires.online import OnlineMultiresMirror
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics

W, H = 32, 24


def _sensor(depth_value: float = 0.6) -> SimpleNamespace:
    depth = np.full((H, W), depth_value, dtype=np.float32)
    mask = np.ones((H, W), dtype=bool)
    intrinsics = CameraIntrinsics(width=W, height=H, fx=25.0, fy=25.0, cx=(W - 1) / 2, cy=(H - 1) / 2)
    pose = Transform.from_translation(
        (0.0, 0.0, 0.0), from_frame="camera_optical", to_frame="world"
    )
    return SimpleNamespace(
        depth=depth,
        target_mask=mask,
        intrinsics=intrinsics,
        poses=SimpleNamespace(mapping=pose, actual=pose),
        simulation_frame_id=0,
    )


class OnlineMirrorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = ([-0.5, -0.5, -0.5], [0.5, 0.5, 1.5])
        self.mirror = OnlineMultiresMirror(episode_id="ep_test", bounds=self.bounds)

    def test_integration_creates_surface_cells(self) -> None:
        delta = self.mirror.update_from_sensor(_sensor(), map_version=1, step=0)
        self.assertEqual(delta["map_version"], 1)
        self.assertGreater(delta["coarse_new"], 0)
        self.assertGreater(delta["fine_new"], 0)
        self.assertEqual(self.mirror.frames, 1)

    def test_same_version_is_not_double_counted(self) -> None:
        self.mirror.update_from_sensor(_sensor(), map_version=3, step=0)
        before = self.mirror.summary()["surface_count"]
        delta = self.mirror.update_from_sensor(_sensor(), map_version=3, step=1)
        self.assertTrue(delta["skipped_version"])
        self.assertEqual(self.mirror.summary()["surface_count"], before)

    def test_summary_and_npz_roundtrip(self) -> None:
        self.mirror.update_from_sensor(_sensor(), map_version=1, step=0)
        summary = self.mirror.summary()
        self.assertIn("coarse_res_m", summary)
        self.assertIn("memory_bytes", summary)
        self.assertGreater(summary["memory_bytes"], 0)
        text = repr(summary)
        self.assertNotIn("ground_truth", text)
        self.assertNotIn("gt_", text.lower().replace("gt_cells", "ok"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mirror.npz"
            self.mirror.save_npz(path)
            self.assertTrue(path.is_file())

    def test_empty_mask_integrates_nothing(self) -> None:
        sensor = _sensor()
        sensor.target_mask = np.zeros((H, W), dtype=bool)
        delta = self.mirror.update_from_sensor(sensor, map_version=1, step=0)
        self.assertEqual(delta["coarse_new"], 0)
        self.assertEqual(delta["fine_new"], 0)

    def test_loop_hook_accumulates_per_step_entries(self) -> None:
        from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2

        class _Map:
            lo = (-0.5, -0.5, -0.5)
            hi = (0.5, 0.5, 1.5)

        simulator = SimpleNamespace(
            harness=SimpleNamespace(belief=SimpleNamespace(target_map=_Map()))
        )
        loop = AgentScanLoopV2(
            simulator,
            policy=None,
            viewpoint_manager=None,
            executor=None,
            stop_guard=None,
            world_model=None,
            snapshot_builder=None,
            config=LoopConfigV2(multires_mirror=True),
            multires_mirror=self.mirror,
            log=lambda *_: None,
        )
        record = SimpleNamespace(notes=())
        errors: list[str] = []
        for step, version in enumerate((1, 2, 3)):
            loop._update_multires(SimpleNamespace(sensor=_sensor()), version, step, record, errors)
        self.assertEqual(errors, [])
        self.assertEqual(len(loop.multires_summary["per_step"]), 3)
        self.assertEqual(loop.multires_summary["per_step"][-1]["step"], 2)


if __name__ == "__main__":
    unittest.main()
