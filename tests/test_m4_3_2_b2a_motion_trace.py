"""R1: per-physics-tick base attitude recorder (non-frozen adapter layer)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.motion_trace import BaseAttitudeRecorder
from rgbd_recon.transforms import Transform


def _base_pose(tilt_deg: float = 25.0, yaw_deg: float = 0.0, z: float = 0.3) -> Transform:
    yaw = np.radians(yaw_deg)
    tilt = np.radians(tilt_deg)
    rz = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(tilt), -np.sin(tilt)],
            [0.0, np.sin(tilt), np.cos(tilt)],
        ]
    )
    return Transform(
        rotation=rz @ rx,
        translation=np.array([1.0, 2.0, z], dtype=np.float64),
        from_frame="mobile_base",
        to_frame="world",
    )


class _Robot:
    def __init__(self) -> None:
        self.calls = 0
        self.pose = _base_pose()

    def world_from_base(self) -> Transform:
        self.calls += 1
        return self.pose


class _App:
    def __init__(self) -> None:
        self.updates = 0

    def update(self) -> None:
        self.updates += 1


class _Sim:
    def __init__(self) -> None:
        self.app = _App()
        self.robot = _Robot()


class _SlimApp:
    """App whose ``update`` cannot be replaced on the instance."""

    __slots__ = ()

    def update(self) -> None:  # pragma: no cover - never called after fallback
        pass


class _FallbackSim:
    def __init__(self) -> None:
        self.app = _SlimApp()
        self.robot = _Robot()


class TestBaseAttitudeRecorder(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "motion_trace" / "base_attitude.csv"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_samples_once_per_app_update_including_tilt(self) -> None:
        sim = _Sim()
        recorder = BaseAttitudeRecorder(self.path)
        mode = recorder.attach(sim)
        self.assertEqual(mode, "app_update")

        sim.app.update()
        sim.app.update()
        self.assertEqual(len(recorder.rows), 2)
        self.assertEqual(sim.robot.calls, 2)

        self.assertAlmostEqual(float(recorder.rows[-1]["tilt_deg"]), 25.0, places=6)
        self.assertAlmostEqual(float(recorder.rows[-1]["z_m"]), 0.3, places=9)
        for key in ("sample", "monotonic_s", "source", "x_m", "y_m", "z_m", "yaw_deg", "tilt_deg"):
            self.assertIn(key, recorder.rows[-1])

    def test_detach_stops_sampling_and_save_writes_csv(self) -> None:
        sim = _Sim()
        recorder = BaseAttitudeRecorder(self.path, episode_id="ep_test")
        recorder.attach(sim)
        sim.app.update()
        recorder.detach()
        sim.app.update()
        self.assertEqual(len(recorder.rows), 1)

        written = recorder.save()
        self.assertEqual(written, self.path)
        text = self.path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("sample,monotonic_s,source,x_m,y_m,z_m,yaw_deg,tilt_deg"))
        self.assertEqual(len(text.strip().splitlines()), 2)

    def test_falls_back_to_world_from_base_when_app_is_not_wrappable(self) -> None:
        sim = _FallbackSim()
        recorder = BaseAttitudeRecorder(self.path)
        mode = recorder.attach(sim)
        self.assertEqual(mode, "world_from_base")

        sim.robot.pose = _base_pose(tilt_deg=3.0)
        sim.robot.world_from_base()
        self.assertEqual(len(recorder.rows), 1)
        self.assertAlmostEqual(float(recorder.rows[0]["tilt_deg"]), 3.0, places=6)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
