"""Camera capture validation: one frame, one timestamp, four explicit poses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics

from .observation import CameraPoseTriplet, SensorFrame
from .quality import QualityConfig, assess_observation
from .target_mask import TargetMaskResult


@dataclass(frozen=True)
class RawCapture:
    simulation_frame_id: int
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics
    planned_pose: Transform | None
    actual_pose: Transform
    ground_truth_pose: Transform | None


def build_sensor_frame(
    capture: RawCapture,
    *,
    target_mask: TargetMaskResult | None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 20.0,
    min_target_pixels: int = 50,
    quality_config: QualityConfig | None = None,
) -> SensorFrame:
    """Validate one RGB-D sample and attach the *mapping* pose = actual FK.

    The RGB/depth arrays are never silently clipped: the returned validity
    counts tell the caller whether the sample is usable.  A zero target mask
    or a zero valid-depth count makes the observation invalid.  When
    ``quality_config.enabled`` is true the near-clip / target-return gate is
    authoritative; the original invalid rules remain as a compatibility path.
    """
    if not (0.0 < min_depth_m < max_depth_m):
        raise ValueError("require 0 < min_depth_m < max_depth_m")
    depth = np.asarray(capture.depth, dtype=np.float32)
    rgb = np.asarray(capture.rgb)
    if depth.ndim != 2 or rgb.shape[:2] != depth.shape:
        raise ValueError("RGB/depth shape mismatch")
    finite = np.isfinite(depth) & (depth > 0.0)
    valid = finite & (depth >= min_depth_m) & (depth <= max_depth_m)
    depth_valid = int(np.count_nonzero(valid))
    target_valid = 0
    mask = None
    source = "none"
    if target_mask is not None:
        mask = np.asarray(target_mask.mask, dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError("target mask shape mismatch")
        target_valid = int(np.count_nonzero(mask & valid))
        source = target_mask.source.value
    quality_cfg = quality_config or QualityConfig(
        enabled=False,
        min_depth_m=float(min_depth_m),
        max_depth_m=float(max_depth_m),
    )
    quality = assess_observation(depth, target_mask=mask, config=quality_cfg)
    invalid_reason = None
    if depth_valid == 0:
        invalid_reason = "no_valid_depth"
    elif target_mask is not None and target_valid < int(min_target_pixels):
        invalid_reason = f"target_pixels_below_{int(min_target_pixels)}"
    if quality_cfg.enabled:
        # Quality gate is authoritative; do not let the legacy 50-pixel rule
        # mask a near-clip failure (or vice versa).
        invalid_reason = quality.failure_reason
        target_valid = int(quality.valid_target_pixel_count)
    poses = CameraPoseTriplet(
        planned=capture.planned_pose,
        actual=capture.actual_pose,
        mapping=capture.actual_pose,
        ground_truth=capture.ground_truth_pose,
    )
    return SensorFrame(
        simulation_frame_id=int(capture.simulation_frame_id),
        timestamp=float(capture.timestamp),
        rgb=rgb,
        depth=depth,
        intrinsics=capture.intrinsics,
        poses=poses,
        target_mask=mask,
        target_mask_source=source,
        depth_valid_pixels=depth_valid,
        target_valid_pixels=target_valid,
        observation_valid=invalid_reason is None,
        invalid_reason=invalid_reason,
        quality=quality,
    )


def sensor_frame_record(frame: SensorFrame) -> dict[str, Any]:
    """JSON-safe diagnostic payload for the camera pipeline report."""
    return {
        "simulation_frame_id": frame.simulation_frame_id,
        "timestamp": frame.timestamp,
        "target_mask_source": frame.target_mask_source,
        "depth_valid_pixels": frame.depth_valid_pixels,
        "target_valid_pixels": frame.target_valid_pixels,
        "observation_valid": frame.observation_valid,
        "invalid_reason": frame.invalid_reason,
        "quality": None if frame.quality is None else frame.quality.as_dict(),
        "poses": {
            "planned": None if frame.poses.planned is None else frame.poses.planned.as_dict(),
            "actual": frame.poses.actual.as_dict(),
            "mapping": frame.poses.mapping.as_dict(),
            "ground_truth": None if frame.poses.ground_truth is None else frame.poses.ground_truth.as_dict(),
            "errors": frame.poses.errors(),
        },
    }
