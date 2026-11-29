"""Adapter that exposes the existing Local Greedy NBV as a ScanPolicy."""

from __future__ import annotations

from typing import Any, Callable

from ..action import ActionType, RobotAction
from ..observation import ObservationBundle
from ..policy import PolicyDecision


class LocalGreedyNBVPolicy:
    name = "local_greedy"

    def __init__(
        self,
        planner: Callable[[ObservationBundle], tuple[Any, dict[str, Any]]],
        *,
        standoff_m: float = 0.55,
        on_failure: Callable[[dict[str, Any], Any], None] | None = None,
    ) -> None:
        """``planner`` returns ``(camera_pose, diagnostics)``.

        The existing NBV stack is kept behind this callable; it may use the
        observation's map snapshot, but it must not import the simulator.
        ``on_failure`` lets the owning planner retire the exact candidate group
        after a safety/observation failure, instead of retrying it forever.
        """
        self._planner = planner
        self._standoff = float(standoff_m)
        self._last: dict[str, Any] = {}
        self._on_failure = on_failure

    def reset(self, task: dict[str, Any] | None = None) -> None:
        self._last = {}

    def act(self, observation: ObservationBundle) -> PolicyDecision:
        pose, diag = self._planner(observation)
        if pose is None:
            stop_reason = str(diag.get("reason") or "no_feasible_view")
            return PolicyDecision(
                RobotAction("local_stop", ActionType.STOP),
                reason="local planner found no executable view",
                diagnostics={**dict(diag), "stop_reason": stop_reason},
            )
        self._last = dict(diag)
        return PolicyDecision(
            RobotAction(
                f"local_{observation.sensor.simulation_frame_id:06d}",
                ActionType.MOVE_TO_VIEW,
                target_camera_pose_world=pose,
                preferred_base_pose_world=diag.get("base_pose_world"),
                standoff_m=self._standoff,
            ),
            reason="local greedy argmax",
            diagnostics=diag,
        )

    def update(self, action_result) -> None:
        if action_result is None:
            return
        failed = action_result.execution_status in {"FAILED", "TIMEOUT"} or not action_result.observation_valid
        if not failed or self._on_failure is None or not self._last:
            return
        reason = str(getattr(action_result, "failure_reason", "") or "")
        # Only viewpoint-level failures retire the candidate group.  A base or
        # arm *execution* failure is handled by the shared motion recovery first;
        # retiring the whole group here would make one transient controller
        # problem permanently remove an entire unexplored region.
        view_level = (
            reason.startswith("view_safety_rejected")
            or reason.startswith("arm_ik_failed")
            or action_result.execution_status == "INVALID_OBSERVATION"
        )
        if view_level:
            self._on_failure(dict(self._last), action_result)
