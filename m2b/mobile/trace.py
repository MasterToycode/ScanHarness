"""Passive per-control-step trace for base motion diagnosis (M2-B4).

The tracer never commands the robot and never changes the controller output.
It only serializes fields that are already read by the base controller.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


TRACE_FIELDS = (
    "episode_id",
    "action_id",
    "control_step",
    "sim_time_s",
    "physics_dt_s",
    "controller_phase",
    "waypoint_index",
    "waypoint_x",
    "waypoint_y",
    "base_x",
    "base_y",
    "base_yaw_rad",
    "goal_x",
    "goal_y",
    "goal_yaw_rad",
    "position_error_m",
    "heading_error_rad",
    "linear_cmd_mps",
    "angular_cmd_rad_s",
    "left_wheel_cmd_rad_s",
    "right_wheel_cmd_rad_s",
    "left_wheel_actual_rad_s",
    "right_wheel_actual_rad_s",
    "path_remaining_m",
    "path_progress_m",
    "contact_state",
    "collision_state",
    "completion_predicates",
    "failure_reason",
)


class MotionTracer:
    """Collects one CSV row per `app.update()` in the base controller."""

    def __init__(self, path: str | Path, *, episode_id: str = "", action_id: str = "") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.episode_id = str(episode_id)
        self.action_id = str(action_id)
        self.rows: list[dict[str, Any]] = []
        self._step = 0

    def add(self, **fields: Any) -> None:
        row = {key: fields.get(key, "") for key in TRACE_FIELDS}
        row["episode_id"] = self.episode_id
        row["action_id"] = self.action_id
        row["control_step"] = self._step
        self._step += 1
        self.rows.append(row)

    def save(self) -> str:
        with self.path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=TRACE_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        return str(self.path)

    def summary(self) -> dict[str, Any]:
        return {
            "rows": len(self.rows),
            "path": str(self.path),
            "final_failure_reason": (
                self.rows[-1].get("failure_reason") if self.rows else None
            ),
        }
