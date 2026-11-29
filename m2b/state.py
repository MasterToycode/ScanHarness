"""Online scan state for M2-B (policy side; no ground truth)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .mapping.voxel_map import VoxelMap


@dataclass
class ObservationRecord:
    iteration: int
    view_id: str
    base_pose: Any
    camera_pose: Any
    joint_positions: np.ndarray
    depth_finite_pixels: int
    map_delta: dict
    est_coverage: float


@dataclass
class DecisionRecord:
    iteration: int
    map_revision: int
    candidate_id: str
    base_pose: Any
    camera_pose: Any
    predicted_gain: float
    base_path_length_m: float
    arm_motion_cost_rad: float
    feasibility: dict
    score: float
    selected: bool
    actual_gain: float | None = None
    execution_result: str = "pending"
    failure_reason: str | None = None


@dataclass
class ScanState:
    accumulated_points: np.ndarray
    accumulated_colors: np.ndarray
    voxel_map: VoxelMap
    current_base_pose: Any
    current_camera_pose: Any
    current_joints: np.ndarray
    iteration: int = 0
    scan_budget: int = 20
    visited_viewpoints: list[DecisionRecord] = field(default_factory=list)
    failed_viewpoints: list[DecisionRecord] = field(default_factory=list)
    observations: list[ObservationRecord] = field(default_factory=list)
    map_revision: int = 0

    def add_points(self, points: np.ndarray, colors: np.ndarray) -> None:
        if points.size == 0:
            return
        self.accumulated_points = np.concatenate([self.accumulated_points, points], axis=0)
        self.accumulated_colors = np.concatenate([self.accumulated_colors, colors], axis=0)

    @property
    def est_coverage(self) -> float:
        return float(self.voxel_map.estimated_coverage())

    def summary(self) -> dict:
        return {
            "iteration": int(self.iteration),
            "map_revision": int(self.map_revision),
            "points": int(self.accumulated_points.shape[0]),
            "est_coverage": self.est_coverage,
            "visited": len(self.visited_viewpoints),
            "failed": len(self.failed_viewpoints),
            "voxel": self.voxel_map.summary(),
        }
