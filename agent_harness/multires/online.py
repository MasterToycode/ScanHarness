"""Online multires mirror: feed a live sensor frame into MultiResolutionMap.

This is the *C1* variant (coarse + fine, fine everywhere surface) running as a
passive observer of the same observations the primary VoxelMap receives.  It
does not touch fusion, decisions or motion; it exists to measure online memory
and per-frame cost on an identical observation stream.

C2 (adaptive allocation) is intentionally NOT wired online: M4-2.2B showed the
reliability signal cannot predict GT error, and the offline coverage ceiling of
a 64-cell allocation was 21%.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rgbd_recon.geometry import depth_to_camera_points, transform_camera_points_to_world

from .map import MultiResolutionMap


class OnlineMultiresMirror:
    """C1 mirror: integrates every valid frame's world points into coarse+fine."""

    def __init__(
        self,
        *,
        episode_id: str = "",
        coarse_res_m: float = 0.08,
        fine_res_m: float = 0.02,
        bounds=None,
        depth_min_m: float = 0.05,
        depth_max_m: float = 20.0,
    ) -> None:
        if bounds is None:
            raise ValueError("bounds is required (world [lo, hi] in metres)")
        lo = np.asarray(bounds[0], dtype=np.float64).reshape(3)
        hi = np.asarray(bounds[1], dtype=np.float64).reshape(3)
        self._map = MultiResolutionMap(
            episode_id=episode_id,
            coarse_res_m=coarse_res_m,
            fine_res_m=fine_res_m,
            adaptive=False,
            max_fine_patches=0,
            bounds=(lo, hi),
        )
        self._depth_min = float(depth_min_m)
        self._depth_max = float(depth_max_m)
        self.last_delta: dict[str, Any] = {}
        self.frames = 0
        self.points_total = 0

    # ------------------------------------------------------------------ update
    def update_from_sensor(self, sensor, *, map_version: int, step: int | None = None) -> dict:
        """Integrate one ``SensorFrame`` (target-only) into the multires map."""
        depth = np.asarray(sensor.depth, dtype=np.float32)
        mask = np.asarray(sensor.target_mask, dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError("depth and target_mask shape mismatch")
        masked = np.where(mask, depth, 0.0).astype(np.float32)
        points_camera, _valid, _stats = depth_to_camera_points(
            masked,
            sensor.intrinsics,
            min_depth_m=self._depth_min,
            max_depth_m=self._depth_max,
        )
        pose = sensor.poses.mapping if sensor.poses.mapping is not None else sensor.poses.actual
        points_world = transform_camera_points_to_world(points_camera, pose)
        delta = self._map.integrate_observation(
            points_world, map_version=int(map_version), fine_allowed=None
        )
        delta["step"] = step
        self.last_delta = delta
        self.frames += 1
        self.points_total += int(delta.get("n_points", 0))
        return delta

    @property
    def map(self) -> MultiResolutionMap:
        return self._map

    def summary(self) -> dict:
        base = self._map.summary().as_dict()
        base["frames"] = self.frames
        base["points_total"] = self.points_total
        base["last_delta"] = dict(self.last_delta)
        return base

    def save_npz(self, path) -> str:
        return self._map.to_npz(path)
