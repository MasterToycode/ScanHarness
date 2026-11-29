import tempfile
import unittest
from pathlib import Path

import numpy as np

from m2b.platform.action import ActionResult, ActionType, RobotAction
from m2b.platform.camera_pipeline import RawCapture, build_sensor_frame, sensor_frame_record
from m2b.platform.target_mask import TargetMaskResult, TargetMaskSource
from m2b.platform.episode import EpisodeRecorder, EpisodeReplay
from m2b.platform.observation import CameraPoseTriplet, ObservationBundle, RobotState, SensorFrame
from m2b.platform.policies import FixedViewPolicy, MockVLMPolicy, MockView
from m2b.platform.policy import PolicyDecision
from m2b.platform.runner import run_scan_episode
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics


def _pose(x=0.0):
    return Transform.from_translation((x, 0.0, 0.0), "camera_optical", "world")


def _obs(frame_id=0, valid=True):
    intrin = CameraIntrinsics(4, 3, 10.0, 10.0, 1.5, 1.0)
    pose = _pose(0.1 * frame_id)
    sensor = SensorFrame(
        simulation_frame_id=frame_id,
        timestamp=float(frame_id),
        rgb=np.zeros((3, 4, 3), dtype=np.uint8),
        depth=np.ones((3, 4), dtype=np.float32),
        intrinsics=intrin,
        poses=CameraPoseTriplet(planned=pose, actual=pose, mapping=pose, ground_truth=pose),
        target_mask=np.ones((3, 4), dtype=bool),
        target_mask_source="oracle_semantic",
        depth_valid_pixels=12,
        target_valid_pixels=12 if valid else 0,
        observation_valid=valid,
    )
    return ObservationBundle(
        episode_id="ep",
        sensor=sensor,
        robot=RobotState(pose, pose, np.zeros(6)),
        camera_pose=pose,
        coverage_state={"view_counts": {}},
    )


class FakeSim:
    def __init__(self):
        self.reset_called = 0
        self.n = 0
        self.updates = 0

    def reset(self, task):
        self.reset_called += 1
        self.n = 0

    def terminated(self):
        return self.n >= 2

    def observation(self):
        return _obs(self.n)

    def execute(self, action):
        self.n += 1
        return ActionResult(action.action_id, "OK", actual_camera_pose=_pose(), observation_valid=True,
                            valid_target_pixels=12, valid_depth_pixels=12)

    def update(self, obs, result):
        self.updates += 1

    def map_snapshot(self):
        return {"revision": self.updates}

    def evaluate(self):
        return {"coverage": 0.0}


class TestPlatform(unittest.TestCase):
    def test_pose_triplet_errors_are_finite(self):
        obs = _obs()
        errs = obs.sensor.poses.errors()
        self.assertAlmostEqual(errs["planned_to_actual_translation_m"], 0.0)
        self.assertAlmostEqual(errs["actual_to_gt_rotation_deg"], 0.0)

    def test_fixed_policy_sequence_and_stop(self):
        policy = FixedViewPolicy([_pose(), _pose(0.2)])
        obs = _obs()
        d0 = policy.act(obs)
        d1 = policy.act(obs)
        d2 = policy.act(obs)
        self.assertEqual(d0.action.action_type, ActionType.MOVE_TO_VIEW)
        self.assertEqual(d1.action.action_id, "fixed_001")
        self.assertEqual(d2.action.action_type, ActionType.STOP)

    def test_mock_vlm_uses_coverage_hint(self):
        views = [MockView(f"v{i}", _pose(i * 0.1)) for i in range(2)]
        policy = MockVLMPolicy(views)
        obs = _obs()
        obs = ObservationBundle(
            episode_id=obs.episode_id, sensor=obs.sensor, robot=obs.robot,
            camera_pose=obs.camera_pose, coverage_state={"view_counts": {"v0": 1, "v1": 0}},
        )
        d = policy.act(obs)
        self.assertEqual(d.diagnostics["view_id"], "v1")

    def test_mock_vlm_stops_after_failures(self):
        policy = MockVLMPolicy([MockView("v", _pose())], max_replans=0)
        policy.act(_obs())
        policy.update(ActionResult("a", "FAILED", failure_reason="ik_failed"))
        d = policy.act(_obs())
        self.assertEqual(d.action.action_type, ActionType.STOP)

    def test_runner_records_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = EpisodeRecorder(tmp, "ep")
            sim = FakeSim()
            policy = FixedViewPolicy([_pose(), _pose(0.2)])
            summary = run_scan_episode(
                simulator=sim, policy=policy, task={}, episode_id="ep", recorder=rec,
            )
            self.assertEqual(summary["episode_id"], "ep")
            self.assertGreaterEqual(len(summary["steps"]), 2)
            replay = EpisodeReplay(Path(tmp) / "ep")
            self.assertGreaterEqual(len(replay), 2)
            self.assertEqual(replay.action(0)["action_type"], "MOVE_TO_VIEW")
            self.assertTrue(replay.sensor(0)["rgb"].shape == (3, 4, 3))

    def test_invalid_action_contract(self):
        with self.assertRaises(ValueError):
            RobotAction("a", ActionType.MOVE_TO_VIEW)
        with self.assertRaises(ValueError):
            ActionResult("a", "FAILED")

    def test_camera_pipeline_rejects_zero_target(self):
        intrin = CameraIntrinsics(4, 3, 10.0, 10.0, 1.5, 1.0)
        raw = RawCapture(
            0, 0.0, np.zeros((3, 4, 3), dtype=np.uint8),
            np.ones((3, 4), dtype=np.float32),
            intrin, _pose(), _pose(), _pose(),
        )
        empty = TargetMaskResult(np.zeros((3, 4), dtype=bool), TargetMaskSource.ORACLE_SEMANTIC)
        frame = build_sensor_frame(raw, target_mask=empty, min_target_pixels=10)
        self.assertFalse(frame.observation_valid)
        self.assertEqual(frame.target_valid_pixels, 0)
        self.assertEqual(frame.poses.mapping.translation.tolist(), [0.0, 0.0, 0.0])
        rec = sensor_frame_record(frame)
        self.assertEqual(rec["invalid_reason"], "target_pixels_below_10")

    def test_camera_pipeline_valid_and_near_clip(self):
        intrin = CameraIntrinsics(4, 3, 10.0, 10.0, 1.5, 1.0)
        depth = np.full((3, 4), 0.02, dtype=np.float32)
        raw = RawCapture(1, 1.0, np.zeros((3, 4, 3), dtype=np.uint8), depth,
                         intrin, _pose(), _pose(0.1), _pose(0.1))
        mask = TargetMaskResult(np.ones((3, 4), dtype=bool), TargetMaskSource.ORACLE_SEMANTIC)
        frame = build_sensor_frame(raw, target_mask=mask, min_depth_m=0.05)
        self.assertFalse(frame.observation_valid)
        self.assertEqual(frame.depth_valid_pixels, 0)


if __name__ == "__main__":
    unittest.main()
