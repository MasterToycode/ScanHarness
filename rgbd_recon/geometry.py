"""Pure-NumPy geometry for single-frame RGB-D reconstruction.

No Isaac Sim / Open3D imports are allowed here.  The pipeline is:

1. classify invalid depth pixels (NaN, Inf, non-positive, outside range);
2. unproject valid pixels into the **camera optical** frame
   (``+X`` right, ``+Y`` down, ``+Z`` forward);
3. map the result into the frame described by ``frame.camera_pose``;
4. copy the RGB colour of every surviving pixel.

Only *distance_to_image_plane* depth is accepted.  For that depth definition
the unprojection is the standard pinhole model::

    Z = depth[v, u]
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transforms import CAMERA_OPTICAL_FRAME, Transform
from .types import (
    DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE,
    CameraIntrinsics,
    PointCloud,
    RGBDFrame,
)

DEFAULT_MIN_DEPTH_M = 0.05
DEFAULT_MAX_DEPTH_M = 20.0


@dataclass(frozen=True)
class ReconstructionStats:
    """Counts and depth statistics for one frame."""

    total_pixels: int
    valid_pixels: int
    rejected_nonfinite: int
    rejected_nonpositive: int
    rejected_out_of_range: int
    min_depth_m: float | None
    max_depth_m: float | None
    mean_depth_m: float | None
    min_depth_threshold_m: float
    max_depth_threshold_m: float

    @property
    def valid_ratio(self) -> float:
        return float(self.valid_pixels) / float(self.total_pixels) if self.total_pixels else 0.0

    def as_dict(self) -> dict:
        return {
            "total_pixels": self.total_pixels,
            "valid_pixels": self.valid_pixels,
            "valid_ratio": self.valid_ratio,
            "rejected_nonfinite": self.rejected_nonfinite,
            "rejected_nonpositive": self.rejected_nonpositive,
            "rejected_out_of_range": self.rejected_out_of_range,
            "min_depth_m": self.min_depth_m,
            "max_depth_m": self.max_depth_m,
            "mean_depth_m": self.mean_depth_m,
            "min_depth_threshold_m": self.min_depth_threshold_m,
            "max_depth_threshold_m": self.max_depth_threshold_m,
        }


@dataclass(frozen=True)
class ReconstructionResult:
    """Camera-frame and target-frame clouds produced from one RGB-D frame."""

    pointcloud_camera: PointCloud
    pointcloud_world: PointCloud
    stats: ReconstructionStats


def _check_depth(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth)
    if depth.ndim != 2:
        raise ValueError(f"depth must be 2-D, got shape {depth.shape}")
    if depth.dtype != np.float32:
        raise TypeError(f"depth must be float32 metres, got {depth.dtype}")
    return depth


def depth_validity_mask(
    depth,
    min_depth_m: float = DEFAULT_MIN_DEPTH_M,
    max_depth_m: float = DEFAULT_MAX_DEPTH_M,
) -> tuple[np.ndarray, ReconstructionStats]:
    """Return a boolean valid mask and rejection statistics.

    A pixel is valid iff it is finite, strictly positive, and inside
    ``[min_depth_m, max_depth_m]`` (inclusive).
    """
    depth_arr = _check_depth(depth)
    min_depth = float(min_depth_m)
    max_depth = float(max_depth_m)
    if not (np.isfinite(min_depth) and np.isfinite(max_depth)):
        raise ValueError("depth thresholds must be finite")
    if min_depth <= 0.0:
        raise ValueError(f"min_depth_m must be positive, got {min_depth}")
    if max_depth <= min_depth:
        raise ValueError(f"max_depth_m ({max_depth}) must be greater than min_depth_m ({min_depth})")

    finite = np.isfinite(depth_arr)
    positive = depth_arr > 0.0
    nonfinite = ~finite
    nonpositive = finite & ~positive
    out_of_range = finite & positive & ((depth_arr < min_depth) | (depth_arr > max_depth))
    valid = finite & positive & ~out_of_range

    valid_values = depth_arr[valid]
    if valid_values.size:
        min_value = float(np.min(valid_values))
        max_value = float(np.max(valid_values))
        mean_value = float(np.mean(valid_values, dtype=np.float64))
    else:
        min_value = max_value = mean_value = None

    stats = ReconstructionStats(
        total_pixels=int(depth_arr.size),
        valid_pixels=int(np.count_nonzero(valid)),
        rejected_nonfinite=int(np.count_nonzero(nonfinite)),
        rejected_nonpositive=int(np.count_nonzero(nonpositive)),
        rejected_out_of_range=int(np.count_nonzero(out_of_range)),
        min_depth_m=min_value,
        max_depth_m=max_value,
        mean_depth_m=mean_value,
        min_depth_threshold_m=min_depth,
        max_depth_threshold_m=max_depth,
    )
    return valid, stats


def depth_to_camera_points(
    depth,
    intrinsics: CameraIntrinsics,
    min_depth_m: float = DEFAULT_MIN_DEPTH_M,
    max_depth_m: float = DEFAULT_MAX_DEPTH_M,
) -> tuple[np.ndarray, np.ndarray, ReconstructionStats]:
    """Unproject valid depth pixels into the camera optical frame.

    Returns
    -------
    points:
        ``(N, 3)`` float32 metres in ``camera_optical``.
    pixel_uv:
        ``(N, 2)`` int32 pixel coordinates ``(u, v)``, row-major order.
    stats:
        Counts and depth range for the frame.
    """
    if not isinstance(intrinsics, CameraIntrinsics):
        raise TypeError("intrinsics must be a CameraIntrinsics instance")
    depth_arr = _check_depth(depth)
    if depth_arr.shape != (intrinsics.height, intrinsics.width):
        raise ValueError(
            f"depth shape {depth_arr.shape} does not match intrinsics "
            f"(H={intrinsics.height}, W={intrinsics.width})"
        )

    valid, stats = depth_validity_mask(depth_arr, min_depth_m, max_depth_m)
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.int32),
            stats,
        )

    # float64 intermediates keep the arithmetic exact before the final cast.
    z = depth_arr[rows, cols].astype(np.float64)
    x = (cols.astype(np.float64) - intrinsics.cx) * z / intrinsics.fx
    y = (rows.astype(np.float64) - intrinsics.cy) * z / intrinsics.fy
    points = np.stack((x, y, z), axis=1).astype(np.float32)
    pixel_uv = np.stack((cols, rows), axis=1).astype(np.int32)
    return points, pixel_uv, stats


def colors_from_rgb(rgb, pixel_uv) -> np.ndarray:
    """Sample an ``(H, W, 3)`` uint8 image at ``(N, 2)`` integer pixel coordinates."""
    rgb_arr = np.asarray(rgb)
    uv = np.asarray(pixel_uv)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError(f"rgb must have shape (H, W, 3), got {rgb_arr.shape}")
    if rgb_arr.dtype != np.uint8:
        raise TypeError(f"rgb must be uint8, got {rgb_arr.dtype}")
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError(f"pixel_uv must have shape (N, 2), got {uv.shape}")
    if uv.dtype.kind not in "iu":
        raise TypeError(f"pixel_uv must be integer, got {uv.dtype}")
    us = uv[:, 0]
    vs = uv[:, 1]
    if us.size and (us.min() < 0 or us.max() >= rgb_arr.shape[1] or vs.min() < 0 or vs.max() >= rgb_arr.shape[0]):
        raise ValueError("pixel_uv contains coordinates outside the image")
    return rgb_arr[vs, us]


def project_camera_points(points, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Project ``(N, 3)`` camera-optical points to ``(N, 2)`` float pixel coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if not isinstance(intrinsics, CameraIntrinsics):
        raise TypeError("intrinsics must be a CameraIntrinsics instance")
    z = pts[:, 2]
    if np.any(z <= 0.0):
        raise ValueError("all points must have positive Z in the camera optical frame")
    u = intrinsics.fx * (pts[:, 0] / z) + intrinsics.cx
    v = intrinsics.fy * (pts[:, 1] / z) + intrinsics.cy
    return np.stack((u, v), axis=1)


def transform_camera_points_to_world(points_camera, camera_pose: Transform) -> np.ndarray:
    """Map ``(N, 3)`` camera-optical points into ``camera_pose.to_frame``."""
    if not isinstance(camera_pose, Transform):
        raise TypeError("camera_pose must be a Transform instance")
    if camera_pose.from_frame != CAMERA_OPTICAL_FRAME:
        raise ValueError(
            f"camera_pose.from_frame must be {CAMERA_OPTICAL_FRAME!r}, "
            f"got {camera_pose.from_frame!r}"
        )
    points = np.asarray(points_camera)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_camera must have shape (N, 3), got {points.shape}")
    return camera_pose.apply(points).astype(np.float32)


def reconstruct_frame(
    frame: RGBDFrame,
    min_depth_m: float = DEFAULT_MIN_DEPTH_M,
    max_depth_m: float = DEFAULT_MAX_DEPTH_M,
) -> ReconstructionResult:
    """Reconstruct a coloured point cloud from one RGB-D frame.

    The ground-truth geometry is **not** used anywhere in this function.
    """
    if not isinstance(frame, RGBDFrame):
        raise TypeError("frame must be an RGBDFrame instance")
    if frame.depth_type != DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE:
        raise ValueError(f"unsupported depth_type {frame.depth_type!r}")

    points_camera, pixel_uv, stats = depth_to_camera_points(
        frame.depth, frame.intrinsics, min_depth_m=min_depth_m, max_depth_m=max_depth_m
    )
    if stats.valid_pixels == 0:
        raise ValueError(
            "no valid depth pixels after filtering; "
            f"stats={stats.as_dict()}"
        )

    colors = colors_from_rgb(frame.rgb, pixel_uv)
    points_world = transform_camera_points_to_world(points_camera, frame.camera_pose)
    target_frame = frame.camera_pose.to_frame
    pointcloud_camera = PointCloud(
        points=points_camera,
        colors=colors,
        coordinate_frame=CAMERA_OPTICAL_FRAME,
        timestamp=frame.timestamp,
    )
    pointcloud_world = PointCloud(
        points=points_world,
        colors=colors,
        coordinate_frame=target_frame,
        timestamp=frame.timestamp,
    )
    return ReconstructionResult(
        pointcloud_camera=pointcloud_camera,
        pointcloud_world=pointcloud_world,
        stats=stats,
    )
