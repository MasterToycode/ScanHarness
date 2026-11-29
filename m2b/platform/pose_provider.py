"""Camera pose provider abstraction; ideal/GT now, noisy/SLAM later."""

from __future__ import annotations

from typing import Protocol

from rgbd_recon.transforms import Transform


class CameraPoseProvider(Protocol):
    name: str

    def get_pose(self, timestamp: float) -> Transform: ...


class GroundTruthPoseProvider:
    """Ideal provider that returns the simulator's actual camera pose.

    The caller supplies a callable so this class stays independent of Isaac.
    """

    name = "ground_truth"

    def __init__(self, pose_reader) -> None:
        self._read = pose_reader

    def get_pose(self, timestamp: float) -> Transform:
        pose = self._read(timestamp)
        if pose.from_frame != "camera_optical" or pose.to_frame != "world":
            raise ValueError("pose_reader must return camera_optical -> world")
        return pose
