"""Multi-view scanning: viewpoints, camera control, sequence I/O and fusion."""

from .controller import MultiViewCameraController, ViewPoseInfo
from .evaluation import MultiViewEvaluationConfig, evaluate_multiview
from .fusion import FusedCloud, FusionConfig, fuse_arrays, fuse_sequence, load_world_clouds
from .sequence import create_sequence_dir, verify_view_files, write_view
from .viewpoints import ViewSpec, ViewpointConfig, ViewpointLayout, generate_viewpoints

__all__ = [
    "FusedCloud",
    "FusionConfig",
    "MultiViewCameraController",
    "MultiViewEvaluationConfig",
    "ViewPoseInfo",
    "ViewSpec",
    "ViewpointConfig",
    "ViewpointLayout",
    "create_sequence_dir",
    "evaluate_multiview",
    "fuse_arrays",
    "fuse_sequence",
    "generate_viewpoints",
    "load_world_clouds",
    "verify_view_files",
    "write_view",
]
