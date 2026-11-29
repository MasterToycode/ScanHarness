"""Per-view writers for a multi-view scan.

Each view gets its own directory and the same eight artifacts as M1-A/M1-B0.
The writer never overwrites an existing view directory.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..io import (
    create_run_dir,
    save_camera_pose_json,
    save_depth_npy,
    save_depth_vis_png,
    save_intrinsics_json,
    save_pointcloud_ply,
    save_rgb_png,
    write_json,
)
from ..types import RGBDFrame
from ..geometry import ReconstructionResult
from .viewpoints import ViewSpec


VIEW_FILES = (
    "RGB.png",
    "Depth.npy",
    "Depth.png",
    "intrinsics.json",
    "camera_pose.json",
    "metadata.json",
    "pointcloud_camera.ply",
    "pointcloud_world.ply",
)


def create_sequence_dir(root, label: str = "m1b1") -> Path:
    """Create a fresh sequence root and its ``views/`` directory."""
    root_path = Path(root)
    sequence_dir = create_run_dir(root_path, label)
    (sequence_dir / "views").mkdir()
    return sequence_dir


def write_view(
    sequence_dir,
    view: ViewSpec,
    frame: RGBDFrame,
    result: ReconstructionResult,
    pose_info,
    capture_info: dict,
) -> dict:
    """Write one view's eight artifacts plus its metadata.

    Returns a JSON-safe record with the artifacts and the pose checks that the
    sequence script can aggregate.
    """
    sequence_dir = Path(sequence_dir)
    view_dir = sequence_dir / "views" / frame.frame_id
    if view_dir.exists():
        raise FileExistsError(f"view directory already exists: {view_dir}")
    view_dir.mkdir(parents=True)

    rgb_path = save_rgb_png(view_dir / "RGB.png", frame.rgb)
    depth_path = save_depth_npy(view_dir / "Depth.npy", frame.depth)
    depth_vis = save_depth_vis_png(view_dir / "Depth.png", frame.depth)
    intrinsics_path = save_intrinsics_json(view_dir / "intrinsics.json", frame.intrinsics)
    pose_path = save_camera_pose_json(view_dir / "camera_pose.json", frame.camera_pose)
    camera_ply = save_pointcloud_ply(view_dir / "pointcloud_camera.ply", result.pointcloud_camera)
    world_ply = save_pointcloud_ply(view_dir / "pointcloud_world.ply", result.pointcloud_world)

    pose_metadata = pose_info.as_dict() if hasattr(pose_info, "as_dict") else dict(pose_info)
    metadata = {
        "schema_version": "1.0",
        "frame_id": frame.frame_id,
        "view_id": view.view_id,
        "timestamp": float(frame.timestamp),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(frame.timestamp)),
        "view": view.as_dict(),
        "resolution_hw": [frame.height, frame.width],
        "intrinsics": frame.intrinsics.as_dict(),
        "camera_pose": frame.camera_pose.as_dict(),
        "depth_type": frame.depth_type,
        "coordinate_frames": {
            "camera": result.pointcloud_camera.coordinate_frame,
            "world": result.pointcloud_world.coordinate_frame,
        },
        "reconstruction": result.stats.as_dict(),
        "capture": capture_info.get("capture", {}) if isinstance(capture_info, dict) else {},
        "pose": pose_metadata,
        "pose_after_capture": (
            capture_info.get("pose_after_capture") if isinstance(capture_info, dict) else None
        ),
        "pose_drift_during_capture": (
            capture_info.get("pose_drift_during_capture") if isinstance(capture_info, dict) else None
        ),
        "artifacts": {
            "rgb": "RGB.png",
            "depth_npy": "Depth.npy",
            "depth_png": "Depth.png",
            "intrinsics": "intrinsics.json",
            "camera_pose": "camera_pose.json",
            "camera_ply": "pointcloud_camera.ply",
            "world_ply": "pointcloud_world.ply",
        },
        "depth_png_display": depth_vis,
    }
    metadata_path = write_json(view_dir / "metadata.json", metadata)
    return {
        "frame_id": frame.frame_id,
        "view_id": view.view_id,
        "view": view.as_dict(),
        "directory": str(view_dir),
        "metadata": str(metadata_path),
        "artifacts": {
            "rgb": str(rgb_path),
            "depth_npy": str(depth_path),
            "depth_png": str(depth_path.with_name("Depth.png")),
            "intrinsics": str(intrinsics_path),
            "camera_pose": str(pose_path),
            "camera_ply": str(camera_ply),
            "world_ply": str(world_ply),
        },
        "timestamp": float(frame.timestamp),
        "coordinate_frames": {
            "camera": result.pointcloud_camera.coordinate_frame,
            "world": result.pointcloud_world.coordinate_frame,
        },
        "valid_pixels": int(result.stats.valid_pixels),
        "world_points": int(result.pointcloud_world.size),
        "pose_actual_from_commanded": pose_metadata.get("actual_from_commanded"),
        "moved_from_previous": pose_metadata.get("moved_from_previous"),
    }


def verify_view_files(view_dir) -> dict:
    """Check that all eight required per-view artifacts exist and are non-empty."""
    view_dir = Path(view_dir)
    missing = []
    empty = []
    for name in VIEW_FILES:
        path = view_dir / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size <= 0:
            empty.append(name)
    return {"missing": missing, "empty": empty, "ok": not missing and not empty}
