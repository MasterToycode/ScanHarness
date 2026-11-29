"""Observation quality assessment for one RGB-D / semantic frame.

The quality gate is deliberately *before* mapping: a frame that is mostly
inside the camera near field, has no target pixels, or has too few usable
target returns must not be allowed to write target surface/done/free state.
The original back-projection code is untouched; this module only classifies
the frame and returns a JSON-safe report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds for the optional observation quality gate.

    ``enabled=False`` is the compatibility default: the counts are still
    computed and saved, but validity follows the pre-existing rules.  New
    robust runs enable the gate explicitly.
    """

    enabled: bool = False
    max_near_clip_ratio: float = 0.30
    min_valid_target_points: int = 1000
    min_depth_m: float = 0.05
    max_depth_m: float = 20.0
    camera_near_plane_m: float = 0.01

    def __post_init__(self) -> None:
        if not (0.0 < self.min_depth_m < self.max_depth_m):
            raise ValueError("require 0 < min_depth_m < max_depth_m")
        if self.camera_near_plane_m < 0.0:
            raise ValueError("camera_near_plane_m must be non-negative")
        if not (0.0 <= self.max_near_clip_ratio <= 1.0):
            raise ValueError("max_near_clip_ratio must be in [0, 1]")
        if self.min_valid_target_points < 0:
            raise ValueError("min_valid_target_points must be non-negative")


@dataclass(frozen=True)
class ObservationQuality:
    target_pixel_count: int
    near_clipped_pixel_count: int
    near_clipped_ratio: float
    camera_near_clipped_pixel_count: int
    camera_near_clipped_ratio: float
    valid_depth_pixel_count: int
    valid_depth_ratio: float
    valid_target_pixel_count: int
    min_valid_depth_m: float | None
    semantic_mask_status: str
    observation_status: str
    failure_reason: str | None
    camera_near_plane_m: float
    min_depth_m: float
    max_depth_m: float

    @property
    def valid(self) -> bool:
        return self.observation_status == "valid"

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_pixel_count": int(self.target_pixel_count),
            "near_clipped_pixel_count": int(self.near_clipped_pixel_count),
            "near_clipped_ratio": float(self.near_clipped_ratio),
            "camera_near_clipped_pixel_count": int(self.camera_near_clipped_pixel_count),
            "camera_near_clipped_ratio": float(self.camera_near_clipped_ratio),
            "valid_depth_pixel_count": int(self.valid_depth_pixel_count),
            "valid_depth_ratio": float(self.valid_depth_ratio),
            "valid_target_pixel_count": int(self.valid_target_pixel_count),
            "min_valid_depth_m": (
                None if self.min_valid_depth_m is None else float(self.min_valid_depth_m)
            ),
            "semantic_mask_status": self.semantic_mask_status,
            "observation_status": self.observation_status,
            "failure_reason": self.failure_reason,
            "camera_near_plane_m": float(self.camera_near_plane_m),
            "min_depth_m": float(self.min_depth_m),
            "max_depth_m": float(self.max_depth_m),
        }


def assess_observation(
    depth: np.ndarray,
    *,
    target_mask: np.ndarray | None,
    config: QualityConfig | None = None,
    semantic_mask_status: str | None = None,
) -> ObservationQuality:
    """Classify a frame without changing its pixels.

    ``near_clipped`` means ``0 < Z < min_depth_m``.  This is the software
    threshold, not the Isaac camera near plane; both are recorded so a future
    audit can tell them apart.  Non-finite/zero/over-range depths are counted
    separately from near-clipped depths.
    """
    cfg = config or QualityConfig()
    d = np.asarray(depth)
    if d.ndim != 2:
        raise ValueError("depth must be (H, W)")
    if not np.issubdtype(d.dtype, np.floating):
        raise TypeError("depth must be a floating-point image")

    target = None
    if target_mask is not None:
        target = np.asarray(target_mask, dtype=bool)
        if target.shape != d.shape:
            raise ValueError("target_mask shape mismatch")
        status = semantic_mask_status or "present"
        if not np.any(target):
            status = "empty"
    else:
        status = semantic_mask_status or "missing"

    finite = np.isfinite(d) & (d > 0.0)
    valid = finite & (d >= cfg.min_depth_m) & (d <= cfg.max_depth_m)
    near = finite & (d < cfg.min_depth_m)
    camera_near = finite & (d < cfg.camera_near_plane_m)
    near_ratio = 0.0
    camera_near_ratio = 0.0
    if target is not None:
        target_count = int(np.count_nonzero(target))
        near_clipped = int(np.count_nonzero(target & near))
        camera_near_clipped = int(np.count_nonzero(target & camera_near))
        valid_target = int(np.count_nonzero(target & valid))
        if target_count > 0:
            near_ratio = float(near_clipped) / float(target_count)
            camera_near_ratio = float(camera_near_clipped) / float(target_count)
        min_valid = float(np.min(d[target & valid])) if valid_target > 0 else None
    else:
        target_count = 0
        near_clipped = 0
        camera_near_clipped = 0
        valid_target = 0
        min_valid = float(np.min(d[valid])) if np.any(valid) else None

    valid_ratio = float(np.count_nonzero(valid)) / float(d.size) if d.size else 0.0
    failure_reason: str | None = None
    if target is not None and target_count == 0:
        failure_reason = "empty_target_mask"
    elif target is not None and near_ratio > cfg.max_near_clip_ratio:
        failure_reason = (
            f"near_clip_ratio_{near_ratio:.4f}_above_{cfg.max_near_clip_ratio:.4f}"
        )
    elif target is not None and valid_target < int(cfg.min_valid_target_points):
        failure_reason = (
            f"valid_target_pixels_{valid_target}_below_"
            f"{int(cfg.min_valid_target_points)}"
        )
    elif target is None:
        failure_reason = "semantic_mask_missing"
    if cfg.enabled and failure_reason is None and valid_target == 0:
        failure_reason = "no_valid_target_points"

    status_str = "valid" if failure_reason is None else "invalid"
    if not cfg.enabled:
        # Keep the legacy validity rule, but never hide a hard semantic miss.
        status_str = "valid"
        if target is not None and target_count == 0:
            failure_reason = "empty_target_mask"
            status_str = "invalid"

    return ObservationQuality(
        target_pixel_count=target_count,
        near_clipped_pixel_count=near_clipped,
        near_clipped_ratio=near_ratio,
        camera_near_clipped_pixel_count=camera_near_clipped,
        camera_near_clipped_ratio=camera_near_ratio,
        valid_depth_pixel_count=int(np.count_nonzero(valid)),
        valid_depth_ratio=valid_ratio,
        valid_target_pixel_count=valid_target,
        min_valid_depth_m=min_valid,
        semantic_mask_status=status,
        observation_status=status_str,
        failure_reason=failure_reason,
        camera_near_plane_m=cfg.camera_near_plane_m,
        min_depth_m=cfg.min_depth_m,
        max_depth_m=cfg.max_depth_m,
    )
