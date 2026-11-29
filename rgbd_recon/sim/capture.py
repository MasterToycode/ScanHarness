"""Capture one RGB-D frame from a configured ``CameraSensor``."""

from __future__ import annotations

import time

import numpy as np

from ..types import DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE, RGBDFrame
from .camera import RGBDCamera


def _to_numpy(data) -> np.ndarray:
    if hasattr(data, "numpy"):
        return np.array(data.numpy(), copy=True)
    return np.array(data, copy=True)


def capture_frame(
    app,
    camera: RGBDCamera,
    *,
    frame_id: str = "m1a_frame_0000",
    max_updates: int = 240,
) -> tuple[RGBDFrame, dict]:
    """Advance the app until both RGB and depth are ready, then snapshot them.

    Replicator annotators warm up asynchronously; the first few ``app.update()``
    calls return ``None``.  This function loops until both payloads exist,
    checks their shape/dtype/units, and never silently accepts a partial frame.
    """
    sensor = camera.sensor
    height, width = camera.config.resolution_hw
    warmup_updates = None
    rgb = depth = None
    for update_index in range(1, max_updates + 1):
        app.update()
        rgb_data, _ = sensor.get_data("rgb")
        depth_data, _ = sensor.get_data("distance_to_image_plane")
        if rgb_data is not None and depth_data is not None:
            warmup_updates = update_index
            rgb = _to_numpy(rgb_data)
            depth = _to_numpy(depth_data)
            break

    if warmup_updates is None:
        raise RuntimeError(f"camera produced no RGB-D frame within {max_updates} app updates")

    if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
        raise RuntimeError(f"unexpected RGB payload: shape={rgb.shape}, dtype={rgb.dtype}")
    if depth.shape != (height, width, 1) or depth.dtype != np.float32:
        raise RuntimeError(f"unexpected depth payload: shape={depth.shape}, dtype={depth.dtype}")

    depth_2d = np.ascontiguousarray(depth[:, :, 0])
    if not np.isfinite(depth_2d).any():
        raise RuntimeError("depth frame contains no finite values")

    # The camera may be carried by a moving robot: read the actual world pose
    # after the frame is ready, not the pose cached when the camera was built.
    camera.refresh()

    frame = RGBDFrame(
        rgb=np.ascontiguousarray(rgb),
        depth=depth_2d,
        intrinsics=camera.intrinsics,
        camera_pose=camera.camera_pose,
        timestamp=time.time(),
        frame_id=frame_id,
        depth_type=DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE,
    )
    finite = np.isfinite(depth_2d)
    info = {
        "warmup_updates": warmup_updates,
        "updates_max": max_updates,
        "has_data": bool(sensor.has_data()),
        "rgb_shape": list(rgb.shape),
        "rgb_dtype": str(rgb.dtype),
        "depth_shape": list(depth.shape),
        "depth_dtype": str(depth.dtype),
        "depth_units": "metres",
        "depth_finite_pixels": int(np.count_nonzero(finite)),
        "depth_min_m": float(np.min(depth_2d[finite])) if finite.any() else None,
        "depth_max_m": float(np.max(depth_2d[finite])) if finite.any() else None,
    }
    return frame, info
