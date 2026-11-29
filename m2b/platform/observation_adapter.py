"""Convert an ObservationBundle into VLM-ready images + compact statistics."""

from __future__ import annotations

from typing import Any

import numpy as np

from .observation import ObservationBundle


class VLMObservationAdapter:
    """No raw point clouds in text: render/images + structured summary only."""

    def __init__(self, renderer=None) -> None:
        self._renderer = renderer

    def _map_images(self, points: np.ndarray | None) -> dict[str, np.ndarray]:
        if points is None or points.size == 0 or self._renderer is None:
            return {}
        return self._renderer(points)

    def build(self, observation: ObservationBundle) -> dict[str, Any]:
        sensor = observation.sensor
        points = observation.accumulated_target_cloud
        stats: dict[str, Any] = {
            "episode_id": observation.episode_id,
            "frame_id": sensor.simulation_frame_id,
            "timestamp": sensor.timestamp,
            "observation_valid": sensor.observation_valid,
            "invalid_reason": sensor.invalid_reason,
            "depth_valid_pixels": sensor.depth_valid_pixels,
            "target_valid_pixels": sensor.target_valid_pixels,
            "target_mask_source": sensor.target_mask_source,
            "base_pose": observation.robot.base_pose.as_dict(),
            "camera_pose": observation.camera_pose.as_dict(),
            "joints_rad": observation.robot.joint_positions_rad.tolist(),
            "coverage_state": observation.coverage_state,
            "previous_action": observation.previous_action,
            "previous_action_result": observation.previous_action_result,
            "accumulated_points": 0 if points is None else int(points.shape[0]),
            "task": observation.task_description,
        }
        images = {
            "rgb": sensor.rgb,
            "depth_vis": _depth_vis(sensor.depth),
            **self._map_images(points),
        }
        return {"images": images, "stats": stats, "prompt_text": _summary_text(stats)}


def _depth_vis(depth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    out = np.zeros(depth.shape, dtype=np.uint8)
    if not np.any(valid):
        return out
    lo, hi = np.percentile(depth[valid], [2, 98])
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    out[valid] = (norm[valid] * 255).astype(np.uint8)
    return out


def _summary_text(stats: dict[str, Any]) -> str:
    return (
        f"episode={stats['episode_id']} frame={stats['frame_id']} "
        f"valid={stats['observation_valid']} target_px={stats['target_valid_pixels']} "
        f"depth_px={stats['depth_valid_pixels']} points={stats['accumulated_points']} "
        f"task={stats['task']}"
    )
