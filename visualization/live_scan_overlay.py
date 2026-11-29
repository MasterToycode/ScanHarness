"""Draw the live target cloud inside Isaac's own stage (UsdGeom.Points).

Kept out of the frozen packages: this module is imported only by the M4-2 GUI
runner, after ``SimulationApp`` exists.  It reuses the point-cloud visualizer
from ``visualization/`` so the prim layout matches the M2-A.2 viewer.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def z_gradient_colours(points: np.ndarray) -> np.ndarray:
    """Map z to a blue→red uint8 ramp; deterministic, no GT involved."""

    if points.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    z = points[:, 2]
    lo = float(z.min())
    hi = float(z.max())
    span = max(hi - lo, 1e-6)
    t = np.clip((z - lo) / span, 0.0, 1.0)
    red = (255.0 * t).astype(np.uint8)
    blue = (255.0 * (1.0 - t)).astype(np.uint8)
    green = (90.0 + 120.0 * np.sin(np.pi * t)).astype(np.uint8)
    return np.stack([red, green, blue], axis=1)


class IsaacLiveCloud:
    """Wraps ``UsdPointCloudVisualizer`` for one growing target cloud prim."""

    def __init__(self, stage: Any, *, root_path: str = "/World/LiveScan", width_m: float = 0.010) -> None:
        from visualization.usd_pointcloud_visualizer import (
            PointCloudArrays,
            UsdPointCloudVisualizer,
        )

        self._arrays = PointCloudArrays
        self._visualizer = UsdPointCloudVisualizer(stage, root_path=root_path)
        self._width_m = float(width_m)
        self.last_count = 0

    def update(self, points: Sequence[Sequence[float]] | np.ndarray) -> int:
        cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        # The points sit exactly on the fuselage surface, so the shaded mesh hides
        # them at this camera distance.  Offset them a few millimetres outward for
        # visibility only; the fused map itself is untouched.
        axis = np.asarray([0.0, 0.0, 0.45], dtype=np.float64)
        radial = cloud - axis
        radial[:, 0] = 0.0
        norm = np.linalg.norm(radial, axis=1, keepdims=True)
        radial = np.divide(radial, np.maximum(norm, 1e-9))
        shown = cloud + radial * 0.004
        colours = z_gradient_colours(cloud)
        self._visualizer.update(
            "target_surface",
            self._arrays(points=shown.astype(np.float32), colors=colours),
            width_m=self._width_m,
        )
        self.last_count = int(cloud.shape[0])
        return self.last_count
