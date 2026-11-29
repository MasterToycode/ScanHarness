"""Tests for the M2-B3 observation quality gate and shared safety filter."""

from __future__ import annotations

import numpy as np
import unittest

from m2b.platform.action import ActionResult, ActionType, RobotAction
from m2b.platform.camera_pipeline import RawCapture, build_sensor_frame
from m2b.platform.quality import QualityConfig, assess_observation
from m2b.platform.runner import run_scan_episode
from m2b.platform.safety import ViewSafetyConfig, ViewSafetyValidator
from m2b.platform.target_mask import TargetMaskResult, TargetMaskSource
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
from rgbd_recon.types import CameraIntrinsics


class QualityTests(unittest.TestCase):
    def test_near_clip_ratio_rejects_iter06_like_frame(self) -> None:
        depth = np.full((20, 20), 0.50, dtype=np.float32)
        mask = np.zeros((20, 20), dtype=bool)
        mask[:10, :] = True
        depth[:10, :] = 0.02  # 200 target pixels, all inside 5 cm
        depth[10:, 0] = 0.50
        quality = assess_observation(
            depth,
            target_mask=mask,
            config=QualityConfig(enabled=True, min_valid_target_points=10),
        )
        self.assertEqual(quality.target_pixel_count, 200)
        self.assertEqual(quality.near_clipped_pixel_count, 200)
        self.assertAlmostEqual(quality.near_clipped_ratio, 1.0)
        self.assertEqual(quality.observation_status, "invalid")
        self.assertIn("near_clip_ratio", quality.failure_reason or "")

    def test_iter06_audit_counts_trigger_gate(self) -> None:
        """Reconstruct the audit's exact target/near counts in a synthetic frame."""
        depth = np.full((240, 320), np.inf, dtype=np.float32)
        mask = np.zeros((240, 320), dtype=bool)
        flat_mask = mask.reshape(-1)
        flat_depth = depth.reshape(-1)
        flat_mask[:60178] = True
        flat_depth[:55573] = 0.02
        flat_depth[55573:60178] = 0.50
        quality = assess_observation(
            depth,
            target_mask=mask,
            config=QualityConfig(enabled=True, min_valid_target_points=1000),
        )
        self.assertEqual(quality.target_pixel_count, 60178)
        self.assertEqual(quality.near_clipped_pixel_count, 55573)
        self.assertAlmostEqual(quality.near_clipped_ratio, 55573 / 60178)
        self.assertEqual(quality.valid_target_pixel_count, 4605)
        self.assertFalse(quality.valid)
        self.assertIn("near_clip_ratio", quality.failure_reason or "")

    def test_valid_frame_passes_quality(self) -> None:
        depth = np.full((20, 20), 0.50, dtype=np.float32)
        mask = np.zeros((20, 20), dtype=bool)
        mask[:10, :] = True
        quality = assess_observation(
            depth,
            target_mask=mask,
            config=QualityConfig(
                enabled=True,
                max_near_clip_ratio=0.30,
                min_valid_target_points=10,
            ),
        )
        self.assertTrue(quality.valid)
        self.assertEqual(quality.valid_target_pixel_count, 200)
        self.assertAlmostEqual(quality.near_clipped_ratio, 0.0)

    def test_missing_or_empty_mask_is_reported(self) -> None:
        depth = np.full((8, 8), 0.5, dtype=np.float32)
        missing = assess_observation(depth, target_mask=None, config=QualityConfig(enabled=True))
        self.assertEqual(missing.semantic_mask_status, "missing")
        self.assertFalse(missing.valid)
        empty = assess_observation(
            depth, target_mask=np.zeros((8, 8), dtype=bool), config=QualityConfig(enabled=True)
        )
        self.assertEqual(empty.semantic_mask_status, "empty")
        self.assertEqual(empty.failure_reason, "empty_target_mask")

    def test_invalid_depths_are_not_counted_as_near_clip(self) -> None:
        depth = np.array([[np.nan, 0.0, 0.02, 0.5]], dtype=np.float32)
        mask = np.ones_like(depth, dtype=bool)
        quality = assess_observation(
            depth,
            target_mask=mask,
            config=QualityConfig(enabled=True, min_valid_target_points=1),
        )
        self.assertEqual(quality.near_clipped_pixel_count, 1)
        self.assertEqual(quality.target_pixel_count, 4)
        self.assertEqual(quality.valid_target_pixel_count, 1)


class CameraPipelineQualityTests(unittest.TestCase):
    def _capture(self, depth: np.ndarray, mask: np.ndarray) -> RawCapture:
        intr = CameraIntrinsics(width=depth.shape[1], height=depth.shape[0], fx=200, fy=200, cx=3.5, cy=3.5)
        pose = Transform(np.eye(3), np.zeros(3), CAMERA_OPTICAL_FRAME, WORLD_FRAME)
        return RawCapture(
            simulation_frame_id=1,
            timestamp=1.0,
            rgb=np.zeros((*depth.shape, 3), dtype=np.uint8),
            depth=depth,
            intrinsics=intr,
            planned_pose=pose,
            actual_pose=pose,
            ground_truth_pose=pose,
        )

    def test_quality_enabled_rejects_clipped_frame(self) -> None:
        depth = np.full((8, 8), 0.02, dtype=np.float32)
        mask = np.ones((8, 8), dtype=bool)
        sensor = build_sensor_frame(
            self._capture(depth, mask),
            target_mask=TargetMaskResult(mask=mask, source=TargetMaskSource.ORACLE_SEMANTIC),
            quality_config=QualityConfig(enabled=True, min_valid_target_points=10),
        )
        self.assertFalse(sensor.observation_valid)
        self.assertIn("near_clip_ratio", sensor.invalid_reason or "")
        self.assertTrue(sensor.quality.valid == False)

    def test_quality_disabled_keeps_legacy_validity(self) -> None:
        depth = np.full((8, 8), 0.5, dtype=np.float32)
        mask = np.ones((8, 8), dtype=bool)
        sensor = build_sensor_frame(
            self._capture(depth, mask),
            target_mask=TargetMaskResult(mask=mask, source=TargetMaskSource.ORACLE_SEMANTIC),
        )
        self.assertTrue(sensor.observation_valid)
        self.assertIsNotNone(sensor.quality)


class SafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pose = Transform(np.eye(3), np.zeros(3), CAMERA_OPTICAL_FRAME, WORLD_FRAME)
        self.validator = ViewSafetyValidator(
            ViewSafetyConfig(enabled=True, clearance_m=0.12, min_work_distance_m=0.15)
        )

    def test_known_surface_too_close_rejected(self) -> None:
        pts = np.array([[0.05, 0.0, 0.0], [1.0, 1.0, 1.0]])
        result = self.validator.validate_camera(self.pose, obstacle_points=pts)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "camera_too_close")
        self.assertAlmostEqual(result.clearance_m, 0.05)

    def test_sufficient_clearance_accepted(self) -> None:
        pts = np.array([[0.30, 0.0, 0.0], [1.0, 1.0, 1.0]])
        result = self.validator.validate_camera(self.pose, obstacle_points=pts)
        self.assertTrue(result.ok)
        self.assertAlmostEqual(result.clearance_m, 0.30)

    def test_unknown_geometry_policy(self) -> None:
        permissive = self.validator.validate_camera(self.pose, obstacle_points=None)
        self.assertTrue(permissive.ok)
        strict = ViewSafetyValidator(
            ViewSafetyConfig(enabled=True, require_known_geometry=True)
        ).validate_camera(self.pose, obstacle_points=None)
        self.assertFalse(strict.ok)
        self.assertEqual(strict.reason, "no_known_geometry")

    def test_target_work_distance(self) -> None:
        result = self.validator.validate_camera(self.pose, target_world=(0.05, 0.0, 0.0))
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "target_too_close")


class _FailSimulator:
    """Minimal simulator that always fails, for the recovery loop."""

    def __init__(self) -> None:
        self.reset_called = 0

    def reset(self, task):
        self.reset_called += 1
        return None

    def observation(self):
        return None

    def execute(self, action):
        return ActionResult(
            action_id=action.action_id,
            execution_status="FAILED",
            failure_reason="fake_failure",
        )

    def update(self, obs, result):
        return None

    def terminated(self):
        return False

    def evaluate(self):
        return {}


class _FailPolicy:
    def reset(self, task):
        return None

    def act(self, obs):
        from m2b.platform.policy import PolicyDecision

        return PolicyDecision(
            RobotAction("wait", ActionType.WAIT), reason="test-wait"
        )

    def update(self, result):
        return None


class InvalidFrameMapProtectionTests(unittest.TestCase):
    def test_invalid_frame_does_not_call_map_update(self) -> None:
        from m2b.platform.isaac_sim import IsaacScanConfig, IsaacScanSimulator, _PendingCapture

        class FakeMap:
            target = type("T", (), {"n_surface": 0, "n_done": 0})()
            env = type("E", (), {"n_surface": 0, "n_done": 0})()
            n_frames = 0

            def __init__(self):
                self.calls = 0

            def update(self, *args, **kwargs):
                self.calls += 1
                return {}

            def estimated_coverage(self):
                return 0.0

        sim = object.__new__(IsaacScanSimulator)
        sim.config = IsaacScanConfig(save_views=False)
        sim._save_fused_view = lambda *args, **kwargs: None
        sim._note_view_visit = lambda *args, **kwargs: None
        sim._log = lambda *args, **kwargs: None
        sim._points = np.zeros((0, 3), dtype=np.float32)
        sim._colors = np.zeros((0, 3), dtype=np.uint8)
        sim._history = []
        sim.target_env = FakeMap()
        sim._quality_config = QualityConfig(enabled=True)
        sim._reference_views = ()
        sim._view_visits = {}

        pose = Transform(np.eye(3), np.zeros(3), CAMERA_OPTICAL_FRAME, WORLD_FRAME)
        sensor = build_sensor_frame(
            RawCapture(
                simulation_frame_id=0,
                timestamp=1.0,
                rgb=np.zeros((8, 8, 3), dtype=np.uint8),
                depth=np.full((8, 8), 0.02, dtype=np.float32),
                intrinsics=CameraIntrinsics(8, 8, 100, 100, 3.5, 3.5),
                planned_pose=pose,
                actual_pose=pose,
                ground_truth_pose=pose,
            ),
            target_mask=TargetMaskResult(
                mask=np.ones((8, 8), dtype=bool), source=TargetMaskSource.ORACLE_SEMANTIC
            ),
            quality_config=QualityConfig(enabled=True, min_valid_target_points=10),
        )
        pending = _PendingCapture(
            sensor=sensor,
            labels=np.ones((8, 8), dtype=np.uint8),
            frame=None,
            tag="bad",
            capture_info={},
            base_pose=pose,
            joints=np.zeros(6),
            directory=None,
        )
        sim._pending = pending
        delta = sim._fuse_pending()
        self.assertTrue(delta.get("quality_rejected"))
        self.assertEqual(sim.target_env.calls, 0)
        self.assertEqual(sim._points.shape[0], 0)


class RecoveryTests(unittest.TestCase):
    def test_consecutive_failures_terminate(self) -> None:
        summary = run_scan_episode(
            simulator=_FailSimulator(),
            policy=_FailPolicy(),
            task={},
            episode_id="fail-test",
            max_steps=10,
            max_consecutive_failures=2,
        )
        self.assertEqual(summary["terminated_reason"], "STOP_EXECUTION_FAILURE")
        self.assertEqual(summary["termination"]["terminated_reason"], "STOP_EXECUTION_FAILURE")
        self.assertEqual(summary["termination"]["decision_steps"], 2)
        self.assertEqual(summary["termination"]["consecutive_failures"], 2)
        self.assertEqual(len(summary["steps"]), 2)
        self.assertTrue(all(step["failure_reason"] == "fake_failure" for step in summary["steps"]))


if __name__ == "__main__":
    unittest.main()
