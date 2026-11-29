"""Deterministic three-view plan derived from the target bounding box.

The plan only chooses camera poses.  Reachability is checked later by the
URDF IK; this module deliberately has no Isaac dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScanView:
    view_id: str
    eye_world_m: tuple[float, float, float]
    target_world_m: tuple[float, float, float]
    up_world_m: tuple[float, float, float]


def plan_three_views(
    bounds_min,
    bounds_max,
    *,
    side_margin_m: float = 0.55,
    top_margin_m: float = 0.45,
    side_raise_m: float = 0.25,
) -> list[ScanView]:
    """Return left/top/right views around an axis-aligned world-space target."""
    lo = np.asarray(bounds_min, dtype=np.float64)
    hi = np.asarray(bounds_max, dtype=np.float64)
    if lo.shape != (3,) or hi.shape != (3,):
        raise ValueError("bounds must be 3-vectors")
    if np.any(hi <= lo):
        raise ValueError("bounds_max must be strictly greater than bounds_min")
    for name, value in (
        ("side_margin_m", side_margin_m),
        ("top_margin_m", top_margin_m),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be positive")
    if not np.isfinite(side_raise_m) or side_raise_m < 0.0:
        raise ValueError("side_raise_m must be non-negative")

    center = (lo + hi) * 0.5
    half = (hi - lo) * 0.5
    if np.any(half < 1e-6):
        raise ValueError("target is degenerate along at least one axis")

    target = tuple(float(x) for x in center)
    left = (
        float(center[0]),
        float(center[1] - half[1] - side_margin_m),
        float(center[2] + side_raise_m),
    )
    right = (
        float(center[0]),
        float(center[1] + half[1] + side_margin_m),
        float(center[2] + side_raise_m),
    )
    top = (
        float(center[0]),
        float(center[1]),
        float(center[2] + half[2] + top_margin_m),
    )

    for name, eye in (("left", left), ("top", top), ("right", right)):
        if np.linalg.norm(np.asarray(eye) - center) < np.linalg.norm(half) + 0.05:
            raise ValueError(f"{name} view is too close to the target bbox")

    return [
        ScanView("left", left, target, (0.0, 0.0, 1.0)),
        ScanView("top", top, target, (1.0, 0.0, 0.0)),
        ScanView("right", right, target, (0.0, 0.0, 1.0)),
    ]
