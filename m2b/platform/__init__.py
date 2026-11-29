"""VLM-ready modular scanning platform interfaces.

This package deliberately depends only on NumPy and the project's own data
types.  Isaac Sim objects are passed in by the runner, never imported here, so
the interfaces can be unit-tested without a simulator.
"""

from .action import ActionType, RobotAction, ActionResult
from .camera_pipeline import RawCapture, build_sensor_frame, sensor_frame_record
from .episode import EpisodeRecorder, EpisodeReplay
from .observation import (
    CameraPoseTriplet,
    ObservationBundle,
    SensorFrame,
    RobotState,
)
from .policy import PolicyDecision, ScanPolicy
from .pose_provider import CameraPoseProvider, GroundTruthPoseProvider
from .target_mask import (
    OracleSemanticMaskProvider,
    TargetMaskProvider,
    TargetMaskResult,
    TargetMaskSource,
)

__all__ = [
    "ActionType",
    "ActionResult",
    "CameraPoseProvider",
    "CameraPoseTriplet",
    "EpisodeRecorder",
    "EpisodeReplay",
    "GroundTruthPoseProvider",
    "ObservationBundle",
    "OracleSemanticMaskProvider",
    "PolicyDecision",
    "RobotAction",
    "RobotState",
    "RawCapture",
    "ScanPolicy",
    "SensorFrame",
    "build_sensor_frame",
    "sensor_frame_record",
    "TargetMaskProvider",
    "TargetMaskResult",
    "TargetMaskSource",
]
