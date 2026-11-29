"""Deterministic stand-in for a future VLM policy.

This is NOT a vision-language model.  It is a scripted, state-driven policy
used only to exercise the observation/action/policy loop end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from rgbd_recon.transforms import Transform

from ..action import ActionType, RobotAction
from ..observation import ObservationBundle
from ..policy import PolicyDecision


@dataclass(frozen=True)
class MockView:
    view_id: str
    camera_pose: Transform
    base_pose: Transform | None = None
    standoff_m: float = 0.65


class MockVLMPolicy:
    name = "mock_vlm"

    def __init__(self, views: Sequence[MockView], *, max_replans: int = 2) -> None:
        if not views:
            raise ValueError("at least one view is required")
        self._views = tuple(views)
        self._max_replans = int(max_replans)
        self._index = 0
        self._failed_views = 0
        self._last_selected: str | None = None
        self._failures_by_view: dict[str, int] = {}

    def reset(self, task: dict[str, Any] | None = None) -> None:
        self._index = 0
        self._failed_views = 0
        self._last_selected = None
        self._failures_by_view = {}

    def _coverage_hint(self, observation: ObservationBundle) -> tuple[int, str]:
        """Pick the least-observed scripted view family from coverage summary."""
        counts = observation.coverage_state.get("view_counts", {})
        if not isinstance(counts, dict):
            return 0, "no coverage hint"
        for offset in range(len(self._views)):
            idx = (self._index + offset) % len(self._views)
            vid = self._views[idx].view_id
            if int(counts.get(vid, 0)) == 0:
                return idx, f"{vid} has zero observations"
        return self._index % len(self._views), "all views observed; cycle"

    def act(self, observation: ObservationBundle) -> PolicyDecision:
        if self._index >= len(self._views):
            return PolicyDecision(
                RobotAction("mock_vlm_stop", ActionType.STOP),
                reason="scripted views exhausted",
                diagnostics={"index": self._index, "total": len(self._views)},
            )
        idx, reason = self._coverage_hint(observation)
        view = self._views[idx]
        self._index += 1
        self._last_selected = view.view_id
        return PolicyDecision(
            RobotAction(
                f"mock_{idx:03d}",
                ActionType.MOVE_TO_VIEW,
                target_camera_pose_world=view.camera_pose,
                preferred_base_pose_world=view.base_pose,
                standoff_m=view.standoff_m,
            ),
            reason=reason,
            diagnostics={
                "view_id": view.view_id,
                "coverage_hint": reason,
                "failed_views": self._failed_views,
            },
        )

    def update(self, action_result) -> None:
        if action_result is None:
            return
        if action_result.execution_status in {"FAILED", "TIMEOUT"} or not action_result.observation_valid:
            self._failed_views += 1
            if self._last_selected:
                self._failures_by_view[self._last_selected] = (
                    self._failures_by_view.get(self._last_selected, 0) + 1
                )
        if self._failed_views > self._max_replans:
            self._index = len(self._views)  # stop after repeated failures
