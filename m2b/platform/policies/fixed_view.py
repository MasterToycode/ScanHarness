"""Fixed-view baseline policy (no NBV)."""

from __future__ import annotations

from typing import Any, Sequence

from rgbd_recon.transforms import Transform

from ..action import ActionType, RobotAction
from ..observation import ObservationBundle
from ..policy import PolicyDecision


class FixedViewPolicy:
    name = "fixed_view"

    def __init__(
        self,
        camera_poses: Sequence[Transform],
        *,
        standoff_m: float = 0.65,
        action_prefix: str = "fixed",
    ) -> None:
        if not camera_poses:
            raise ValueError("at least one camera pose is required")
        for pose in camera_poses:
            if pose.from_frame != "camera_optical" or pose.to_frame != "world":
                raise ValueError("fixed poses must be camera_optical -> world")
        self._poses = tuple(camera_poses)
        self._standoff = float(standoff_m)
        self._prefix = action_prefix
        self._index = 0

    def reset(self, task: dict[str, Any] | None = None) -> None:
        self._index = 0

    def act(self, observation: ObservationBundle) -> PolicyDecision:
        if self._index >= len(self._poses):
            return PolicyDecision(
                RobotAction(f"{self._prefix}_stop", ActionType.STOP),
                reason="all fixed viewpoints completed",
                diagnostics={"index": self._index, "total": len(self._poses)},
            )
        pose = self._poses[self._index]
        pid = self._index
        self._index += 1
        return PolicyDecision(
            RobotAction(
                f"{self._prefix}_{pid:03d}",
                ActionType.MOVE_TO_VIEW,
                target_camera_pose_world=pose,
                standoff_m=self._standoff,
            ),
            reason="fixed sequence",
            diagnostics={"index": pid, "total": len(self._poses)},
        )

    def update(self, action_result) -> None:
        # Fixed policy is open-loop; failures do not change the sequence.
        return None
