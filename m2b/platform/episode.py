"""Episode recording and replay for scanning runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .observation import ObservationBundle


class EpisodeRecorder:
    """Write one directory per episode with an indexed, replayable log."""

    def __init__(self, root: str | Path, episode_id: str) -> None:
        self.root = Path(root) / episode_id
        self.root.mkdir(parents=True, exist_ok=False)
        self.episode_id = episode_id
        self._index: list[dict[str, Any]] = []
        self._frames = 0

    def record(
        self,
        observation: ObservationBundle,
        decision,
        action_result,
        *,
        map_snapshot: dict[str, Any] | None = None,
        execution: dict[str, Any] | None = None,
    ) -> None:
        frame_dir = self.root / "frames" / f"{self._frames:04d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        sensor = observation.sensor
        np.savez_compressed(
            frame_dir / "sensor.npz",
            rgb=sensor.rgb,
            depth=sensor.depth,
            target_mask=np.zeros((0, 0), dtype=bool) if sensor.target_mask is None else sensor.target_mask,
        )
        entry = {
            "frame": self._frames,
            "simulation_frame_id": sensor.simulation_frame_id,
            "timestamp": sensor.timestamp,
            "observation_valid": sensor.observation_valid,
            "invalid_reason": sensor.invalid_reason,
            "depth_valid_pixels": sensor.depth_valid_pixels,
            "target_valid_pixels": sensor.target_valid_pixels,
            "target_mask_source": sensor.target_mask_source,
            "poses": {
                "planned": None if sensor.poses.planned is None else sensor.poses.planned.as_dict(),
                "actual": sensor.poses.actual.as_dict(),
                "mapping": sensor.poses.mapping.as_dict(),
                "ground_truth": None if sensor.poses.ground_truth is None else sensor.poses.ground_truth.as_dict(),
                "errors": sensor.poses.errors(),
            },
            "robot": {
                "base_pose": observation.robot.base_pose.as_dict(),
                "camera_pose": observation.robot.camera_pose.as_dict(),
                "joint_positions_rad": observation.robot.joint_positions_rad.tolist(),
            },
            "camera_pose": observation.camera_pose.as_dict(),
            "coverage_state": observation.coverage_state,
            "environment_summary": observation.environment_summary,
            "previous_action": observation.previous_action,
            "previous_action_result": observation.previous_action_result,
            "policy": decision.as_dict() if hasattr(decision, "as_dict") else decision,
            "action_result": action_result.as_dict() if hasattr(action_result, "as_dict") else action_result,
            "map_snapshot": map_snapshot or {},
            "execution": execution or {},
        }
        with (frame_dir / "record.json").open("w", encoding="utf-8") as fh:
            json.dump(entry, fh, ensure_ascii=False, indent=2, allow_nan=False)
        self._index.append(entry)
        self._frames += 1

    def finalize(self, evaluation: dict[str, Any] | None = None, **extra: Any) -> Path:
        summary = {
            "episode_id": self.episode_id,
            "frame_count": self._frames,
            "frames": self._index,
            "evaluation": evaluation or {},
            **extra,
        }
        with (self.root / "episode.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2, allow_nan=False)
        return self.root


class EpisodeReplay:
    def __init__(self, episode_dir: str | Path) -> None:
        self.root = Path(episode_dir)
        summary = json.loads((self.root / "episode.json").read_text(encoding="utf-8"))
        self.summary = summary
        self.frames: list[dict[str, Any]] = summary["frames"]

    def __len__(self) -> int:
        return len(self.frames)

    def frame(self, index: int) -> dict[str, Any]:
        return self.frames[index]

    def sensor(self, index: int) -> dict[str, np.ndarray]:
        path = self.root / "frames" / f"{index:04d}" / "sensor.npz"
        with np.load(path) as data:
            return {k: data[k] for k in data.files}

    def action(self, index: int) -> dict[str, Any]:
        return self.frames[index]["policy"]["action"]

    def action_result(self, index: int) -> dict[str, Any]:
        return self.frames[index]["action_result"]

    def evaluate(self) -> dict[str, Any]:
        return self.summary.get("evaluation", {})
