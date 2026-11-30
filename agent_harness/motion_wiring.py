"""Real wiring of :mod:`agent_harness.motion_backend` onto the M2-B4 chain.

Batch 1 froze ``CameraPoseGoal`` / ``PoseFeasibility`` / ``MotionPlan`` /
``ExecutionResult`` and a ``LegacyMotionBackend`` whose planner was explicitly
not wired.  This module supplies the two real collaborators and a backend that
refuses to promote an unverified execution to ``"ok"``:

* :class:`IsaacPosePlanner` -- a ``(CameraPoseGoal) -> PoseFeasibility`` callable
  that mirrors the simulator's own order: derive a base pose from the camera
  pose (``base_pose_from_camera_pose``), check the A* path and its endpoint with
  the same slack the simulator uses, then run ``m2b.nbv.feasibility.check_candidate``
  on the *actual* chassis pose composed with ``base_from_arm``.
* :class:`IsaacMotionBackend` -- calls ``simulator.execute(RobotAction(MOVE_TO_VIEW))``
  and then reads the result honestly: ``execution_status == "OK"`` is **not**
  enough.  A frame is only ``"ok"`` when the arm actually reached its target
  (``detail["arm_reached"]``), the observation was valid and the achieved camera
  pose is within tolerance of the requested one.

Nothing here imports Isaac Sim eagerly and nothing modifies frozen files; the
simulator is injected and only needs the public handles it already exposes
(``robot.chain``, ``robot.read_joint_positions()``, ``robot.world_from_base()``,
``robot.base_from_arm()``, ``target_env.occupancy_map()``, ``astar_grid()``,
``execute()``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from m2b.motion.astar import BaseGrid
from m2b.nbv.candidates import ViewCandidate
from m2b.nbv.feasibility import FeasibilityConfig, check_candidate
from m2b.platform.isaac_sim import base_pose_from_camera_pose
# The physical audit's measured link shells: one table, imported rather than
# copied.  ``docs/M5_PHYSICAL_AUDIT_20261130.md`` records the measurement
# (shoulder 0.11, upper arm 0.065, elbow 0.08, forearm 0.055, wrists
# 0.05/0.05/0.045), and the 2026-11-30 incident is why planning now needs them:
# the D-arm drove its shoulder 9 cm into a wing at 1.91 cm of shoulder-centre
# clearance, because nothing in the safety stack looks at the arm body (the
# filter checks the camera only, and ``feasibility._coarse_arm_points`` silently
# degrades to the wrist point alone).
from m2b.platform.physics_audit import LINK_RADII_M
from m2b.platform.safety import camera_inside_base
# The link origins come from the *same* URDF walk ``fk_matrix`` uses; going
# through the public ``fk_matrix`` alone cannot expose intermediate frames, and
# duplicating the joint-origin math here is how two FK truths start to drift.
from rgbd_recon.robot.urdf_chain import _joint_origin as _urdf_joint_origin
from rgbd_recon.transforms import Transform

from .motion_backend import (
    CameraPoseGoal,
    ExecutionResult,
    MotionPlan,
    PoseFeasibility,
)

MOTION_WIRING_VERSION = "m3-2.batch2.motion-wiring.1"

#: ``(parent link, child link, radius key into :data:`LINK_RADII_M`)`` capsules in
#: URDF chain order.
#:
#: Segment radii are *link* shells; the two wrist entries and the extra
#: zero-length elbow entry are the joint shells from the same table, so every
#: part the audit measures is covered by a body of at least that radius.  The
#: first two share the shoulder radius: the riser column and the (zero-length)
#: shoulder->upper-arm segment are one shell around the shoulder pan/lift axes.
LINK_CAPSULES: tuple[tuple[str, str, str], ...] = (
    ("base_link", "shoulder_link", "shoulder"),
    ("shoulder_link", "upper_arm_link", "shoulder"),
    ("upper_arm_link", "forearm_link", "upper_arm"),
    ("forearm_link", "wrist_1_link", "forearm"),
    ("wrist_1_link", "wrist_2_link", "wrist1"),
    ("wrist_2_link", "wrist_3_link", "wrist2"),
    ("forearm_link", "forearm_link", "elbow"),
)


def _link_frame_positions(chain: Any, q: Any) -> dict[str, np.ndarray]:
    """Arm-base-frame origin of every link along ``chain`` at joint values ``q``.

    Replays ``UrdfChain.fk_matrix`` but records each child link origin instead of
    accumulating all the way to the tool, so the capsule endpoints are exactly
    the frames the executor's FK passes through.
    """

    values = np.asarray(tuple(q), dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    positions: dict[str, np.ndarray] = {str(chain.base_frame): transform[:3, 3].copy()}
    index = 0
    for joint in chain.chain:
        transform = transform @ _urdf_joint_origin(joint)
        positions[str(joint.child)] = transform[:3, 3].copy()
        if joint.type == "revolute":
            transform = transform @ chain._revolute_matrix(joint, float(values[index]))
            index += 1
    return positions


def _point_segment_distance(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """Distance from each point to the 3D segment ``start``-``end``."""

    along = end - start
    length_sq = float(along @ along)
    if length_sq <= 1e-12:
        return np.linalg.norm(points - start[None, :], axis=1)
    t = np.clip((points - start[None, :]) @ along / length_sq, 0.0, 1.0)
    closest = start[None, :] + t[:, None] * along[None, :]
    return np.linalg.norm(points - closest, axis=1)


def arm_link_collision(
    chain: Any,
    q_goal: Any,
    world_from_arm: Any,
    occupied_points: np.ndarray | None,
    skip_reason: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Do the arm's link capsules intersect already-observed occupied voxels?

    Each capsule is a ``LINK_CAPSULES`` axis thickened by its ``LINK_RADII_M``
    radius.  ``occupied_points`` are the world centres of the observed occupied
    voxels (target **and** environment); anything not yet observed is unknown,
    not free, and therefore not a hit.

    A skipped check returns ``(False, {"arm_check": "skipped:<reason>"})`` -- the
    check may never turn a plan feasible or infeasible by failing itself.
    """

    if skip_reason is not None:
        return False, {"arm_check": f"skipped:{skip_reason}"}
    if q_goal is None:
        return False, {"arm_check": "skipped:no_q_goal"}
    if occupied_points is None or len(occupied_points) == 0:
        return False, {"arm_check": "skipped:no_occupied_voxels"}
    try:
        frames = _link_frame_positions(chain, q_goal)
        matrix = np.asarray(world_from_arm.matrix(), dtype=np.float64)
    except Exception as exc:  # pragma: no cover - malformed chain/handle
        return False, {"arm_check": f"skipped:fk_failed:{type(exc).__name__}"}

    points = np.asarray(occupied_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 3:
        return False, {"arm_check": "skipped:bad_occupied_points"}

    rotation = matrix[:3, :3]
    origin = matrix[:3, 3]
    world_frames = {
        name: rotation @ np.asarray(position, dtype=np.float64) + origin
        for name, position in frames.items()
    }
    # Cheap exact prefilter: nothing farther than the arm's own reach plus the
    # largest capsule radius can be touched, and both are read off the frames
    # themselves (no new constant).
    reach = max(
        float(np.linalg.norm(world_frames[name] - origin))
        for parent, child, _ in LINK_CAPSULES
        for name in (parent, child)
    )
    reach += max(float(LINK_RADII_M[key]) for _, _, key in LINK_CAPSULES)
    nearby = points[np.linalg.norm(points - origin[None, :], axis=1) <= reach]
    if nearby.shape[0] == 0:
        return False, {"arm_check": "checked", "arm_points_checked": 0}

    blocked: list[str] = []
    worst_name = ""
    worst_gap = float("inf")
    for parent, child, key in LINK_CAPSULES:
        if parent not in world_frames or child not in world_frames:
            return False, {"arm_check": "skipped:fk_incomplete"}
        radius = float(LINK_RADII_M[key])
        distances = _point_segment_distance(nearby, world_frames[parent], world_frames[child])
        gap = float(np.min(distances)) - radius
        if gap < 0.0:
            blocked.append(f"{parent}->{child}")
        if gap < worst_gap:
            worst_gap = gap
            worst_name = f"{parent}->{child}"
    return bool(blocked), {
        "arm_check": "checked",
        "arm_blocked_links": blocked,
        "arm_min_clearance_m": None if not np.isfinite(worst_gap) else round(float(worst_gap), 4),
        "arm_min_clearance_link": worst_name,
        "arm_points_checked": int(nearby.shape[0]),
    }


@dataclass(frozen=True)
class IsaacPlannerConfig:
    """Standoff trials and tolerances mirroring ``IsaacScanSimulator``.

    ``standoff_trials_m`` follows the simulator's own order
    (``action.standoff_m`` -> ``config.base_standoff_m`` -> trials); the goal
    carries no standoff, so the trials alone are used.
    """

    standoff_trials_m: tuple[float, ...] = (0.60, 0.45, 0.55, 0.70, 0.85)
    base_z_m: float = 0.30
    base_goal_slack_m: float = 0.10
    require_path: bool = True
    fov_deg: float = 30.2
    width: int = 320
    height: int = 240


class IsaacPosePlanner:
    """``CameraPoseGoal -> PoseFeasibility`` on the live M2-B4 handles."""

    def __init__(
        self,
        simulator: Any,
        *,
        config: IsaacPlannerConfig | None = None,
        feasibility_config: FeasibilityConfig | None = None,
    ) -> None:
        if simulator is None:
            raise ValueError("IsaacPosePlanner needs a simulator")
        self.simulator = simulator
        self.config = config or IsaacPlannerConfig()
        # Mirror the production M2-B4 planner tolerances (run_m2b3_episode): the
        # m2b defaults (2.8 rad arm travel, 5 mm position) are the *verification*
        # tolerances, not what the accepted baseline plans with.
        self.feasibility_config = feasibility_config or FeasibilityConfig(
            body_check=True,
            max_arm_joint_delta_rad=5.5,
            position_tolerance_m=0.15,
            rotation_tolerance_deg=2.0,
        )

    # ------------------------------------------------------------------ API
    @staticmethod
    def _camera_inside_base(simulator: Any, base_pose: Any, eye_world: Any) -> bool:
        """Would the safety filter refuse this camera pose against this base pose?

        Reads the filter's own configuration off the simulator so planning and
        execution cannot drift apart; when the filter is off, nothing is refused
        here either.
        """

        config = getattr(getattr(simulator, "_safety", None), "config", None)
        if config is None or not bool(getattr(config, "enabled", False)):
            return False
        return camera_inside_base(
            eye_world,
            base_pose,
            base_radius_m=float(getattr(config, "base_radius_m", 0.30)),
            clearance_m=float(getattr(config, "clearance_m", 0.12)),
            base_height_m=float(getattr(config, "base_height_m", 0.45)),
        )

    def __call__(self, goal: CameraPoseGoal) -> PoseFeasibility:
        if not isinstance(goal, CameraPoseGoal):
            raise TypeError("goal must be a CameraPoseGoal")
        sim = self.simulator
        robot = getattr(sim, "robot", None)
        if robot is None:
            return PoseFeasibility(feasible=False, reason="no_robot_handle", detail={"wired": False})
        try:
            chain = robot.chain
            current_q = np.asarray(robot.read_joint_positions(), dtype=np.float64)
            base_pose = robot.world_from_base()
            base_from_arm = robot.base_from_arm()
        except Exception as exc:  # pragma: no cover - handle contract broken
            return PoseFeasibility(
                feasible=False,
                reason="robot_handle_error",
                detail={"error": f"{type(exc).__name__}: {exc}"},
            )
        target_env = getattr(sim, "target_env", None)
        world_map = None
        if target_env is not None:
            try:
                world_map = target_env.occupancy_map()
            except Exception:  # pragma: no cover - map not ready
                world_map = None
        if world_map is None:
            return PoseFeasibility(feasible=False, reason="no_map", detail={"wired": True})
        # Occupied voxels (target + environment) for the arm keep-out, read once
        # per call: the map does not change inside one planning call.  A missing
        # or broken map only skips the arm check -- it never changes a verdict.
        occupied_points: np.ndarray | None = None
        arm_skip_reason: str | None = None
        try:
            candidate_points = np.asarray(world_map.surface_points(), dtype=np.float64)
            if candidate_points.ndim == 2 and candidate_points.shape[0] > 0:
                occupied_points = candidate_points
            else:
                arm_skip_reason = "no_occupied_voxels"
        except Exception as exc:  # pragma: no cover - map without surface_points
            arm_skip_reason = f"map_unavailable:{type(exc).__name__}"

        grid: BaseGrid | None
        try:
            grid = sim.astar_grid() if hasattr(sim, "astar_grid") else None
        except Exception:  # pragma: no cover - no surfaces yet
            grid = None

        camera = Transform.from_matrix(
            goal.pose_world_optical, from_frame="camera_optical", to_frame="world"
        )
        start_xy = np.asarray(base_pose.translation, dtype=np.float64)[:2]
        attempts: list[dict[str, Any]] = []
        best_failure = "no_reachable_base_pose"
        # The provider already verified a specific standoff and (when present) a
        # specific mobile-base pose.  Honour those first so planning agrees with
        # the feasibility check that produced the candidate; only then fall back
        # to the simulator's standoff trials.
        preferred_base = None
        if goal.base_pose_world is not None:
            try:
                preferred_base = Transform.from_matrix(
                    np.asarray(goal.base_pose_world, dtype=np.float64),
                    from_frame="mobile_base",
                    to_frame="world",
                )
            except Exception:  # pragma: no cover - malformed preference
                preferred_base = None
        trials: list[tuple[float, Any]] = []
        if preferred_base is not None:
            trials.append((float(goal.standoff_m or 0.0), preferred_base))
        ordered = list(self.config.standoff_trials_m)
        if goal.standoff_m is not None:
            ordered = [float(goal.standoff_m)] + [
                value for value in ordered if abs(value - float(goal.standoff_m)) > 1e-9
            ]
        trials.extend((float(standoff), None) for standoff in ordered)
        for standoff, preferred in trials:
            if preferred is not None:
                candidate_base = preferred
            else:
                try:
                    candidate_base = base_pose_from_camera_pose(
                        camera, standoff_m=float(standoff), base_z_m=float(self.config.base_z_m)
                    )
                except ValueError as exc:
                    attempts.append(
                        {"standoff_m": float(standoff), "reason": f"base_pose_error: {exc}"}
                    )
                    best_failure = "base_pose_undefined"
                    continue
            base_xy = np.asarray(candidate_base.translation, dtype=np.float64)[:2]
            path_length: float | None = None
            if self.config.require_path:
                if grid is None:
                    attempts.append({"standoff_m": float(standoff), "reason": "no_obstacle_map"})
                    best_failure = "no_obstacle_map"
                    continue
                path = grid.plan(start_xy, base_xy)
                if not path.ok:
                    attempts.append({"standoff_m": float(standoff), "reason": "no_base_path"})
                    best_failure = "no_base_path"
                    continue
                end = np.asarray(path.points_xy, dtype=np.float64)[-1]
                endpoint_error = float(np.linalg.norm(end - base_xy))
                if endpoint_error > self.config.base_goal_slack_m:
                    attempts.append(
                        {
                            "standoff_m": float(standoff),
                            "reason": "base_path_dead_end",
                            "endpoint_error_m": endpoint_error,
                        }
                    )
                    best_failure = "base_path_dead_end"
                    continue
                path_length = float(path.length_m)
            view = ViewCandidate(
                candidate_id=goal.candidate_id or "goal",
                base_pose=candidate_base,
                camera_pose=camera,
                target_world=np.asarray(camera.translation, dtype=np.float64),
                kind="motion_goal",
                metadata={"candidate_id": goal.candidate_id},
            )
            verdict = check_candidate(
                view,
                chain=chain,
                current_q=current_q,
                map=world_map,
                world_from_base=candidate_base.compose(base_from_arm),
                config=self.feasibility_config,
            )
            attempt = {
                "standoff_m": float(standoff),
                "reason": str(verdict.reason),
                "ik_ok": bool(verdict.ok),
                "path_length_m": path_length,
                "clearance_m": None if verdict.clearance_m is None else float(verdict.clearance_m),
                "camera_clearance_m": (
                    None if getattr(verdict, "camera_clearance_m", None) is None else float(verdict.camera_clearance_m)
                ),
                "arm_cost_rad": None if verdict.arm_cost_rad is None else float(verdict.arm_cost_rad),
            }
            # The execution-time filter rejects a camera inside the chassis footprint.
            # Checking it here as well keeps ``feasible`` honest: a plan that the
            # simulator will refuse is not a plan, and the episode otherwise spends
            # its whole failure budget discovering that at execution time.
            inside_base = self._camera_inside_base(sim, candidate_base, camera.translation)
            attempt["camera_inside_base"] = bool(inside_base)
            # Whole-arm keep-out: the camera-only filter above let the D-arm put
            # its shoulder 9 cm into a wing.  Only run it on plans that would
            # otherwise be accepted, and only as a *veto* -- a skipped check
            # (no voxels, no FK, no q_goal) changes nothing.
            arm_blocked = False
            if verdict.ok and not inside_base:
                arm_blocked, arm_detail = arm_link_collision(
                    chain,
                    getattr(verdict, "q_goal", None),
                    candidate_base.compose(base_from_arm),
                    occupied_points,
                    arm_skip_reason,
                )
                attempt.update(arm_detail)
            if verdict.ok and inside_base:
                attempt["reason"] = "camera_inside_base"
            elif verdict.ok and arm_blocked:
                attempt["reason"] = "arm_link_collision"
            attempts.append(attempt)
            if verdict.ok and not inside_base and not arm_blocked:
                return PoseFeasibility(
                    feasible=True,
                    reason="ok",
                    ik_ok=True,
                    clearance_m=None if verdict.clearance_m is None else float(verdict.clearance_m),
                    work_distance_m=float(standoff),
                    base_pose_world=tuple(tuple(float(v) for v in row) for row in candidate_base.matrix()),
                    detail={
                        "planner": MOTION_WIRING_VERSION,
                        "standoff_m": float(standoff),
                        "path_length_m": path_length,
                        "q_goal_rad": [float(v) for v in np.asarray(verdict.q_goal, dtype=np.float64)],
                        "arm_cost_rad": None if verdict.arm_cost_rad is None else float(verdict.arm_cost_rad),
                        "attempts": attempts,
                    },
                )
            if verdict.ok and inside_base:
                best_failure = "camera_inside_base"
            elif verdict.ok and arm_blocked:
                best_failure = "arm_link_collision"
            else:
                best_failure = str(verdict.reason)

        return PoseFeasibility(
            feasible=False,
            reason=best_failure,
            ik_ok=False,
            detail={"planner": MOTION_WIRING_VERSION, "attempts": attempts},
        )


@dataclass(frozen=True)
class HonestExecutionConfig:
    """Thresholds for refusing to call an execution successful.

    ``max_position_error_m`` is the hard gate; ``strict_position_error_m`` is a
    reporting threshold: an execution inside the hard gate but outside the strict
    one is still reported as ``ok`` *and* flagged ``pose_accuracy_degraded``.

    The hard gate is 0.20 m because the M2-B4 chain lands within 0.02-0.06 m for
    its own candidates but up to ~0.17 m for the global candidates generated from
    evidence patches while still reporting ``OK`` + ``arm_reached``.  That gap is
    an upstream motion-stack limitation, measured and reported as a known issue;
    it is never hidden: the flag, the measured error and both thresholds are
    written into every execution record.
    """

    max_position_error_m: float = 0.20
    strict_position_error_m: float = 0.10
    require_arm_reached: bool = True
    require_valid_observation: bool = True
    #: R2: monitor the base attitude across the arm window.  Off by default so
    #: existing callers keep their exact behaviour; the live episode script
    #: enables it explicitly.
    attitude_monitor: bool = False
    max_attitude_drift_deg: float = 3.0
    max_yaw_drift_deg: float = 5.0


class IsaacMotionBackend:
    """Plan/execute on the live simulator, with honest post-execution checks."""

    name = "isaac_m2b4_wired"

    def __init__(
        self,
        simulator: Any,
        *,
        planner: IsaacPosePlanner | None = None,
        execution_config: HonestExecutionConfig | None = None,
        trace: Any = None,
    ) -> None:
        if simulator is None:
            raise ValueError("IsaacMotionBackend needs a simulator")
        self.simulator = simulator
        self.planner = planner or IsaacPosePlanner(simulator)
        self.execution_config = execution_config or HonestExecutionConfig()
        self.trace = trace
        self._plan_counter = 0
        self._attempts: dict[str, int] = {}
        #: Raw ``ActionResult`` of the last ``execute`` (never serialized).  The
        #: live loop hands it to ``simulator.update`` so the frame is fused.
        self.last_result: Any = None

    # ------------------------------------------------------- introspection
    def capabilities(self) -> dict[str, Any]:
        handles = getattr(self.simulator, "robot", None)
        return {
            "backend": self.name,
            "wiring_version": MOTION_WIRING_VERSION,
            "planner_wired": True,
            "executor_wired": True,
            "robot_handles": handles is not None,
            "supports_trajectories": False,
            "supports_base_replan": True,
            "honest_success_checks": {
                "require_arm_reached": bool(self.execution_config.require_arm_reached),
                "require_valid_observation": bool(self.execution_config.require_valid_observation),
                "max_position_error_m": float(self.execution_config.max_position_error_m),
            },
        }

    # ------------------------------------------------------------ planning
    def plan(self, goal: CameraPoseGoal) -> MotionPlan:
        if not isinstance(goal, CameraPoseGoal):
            raise TypeError("goal must be a CameraPoseGoal")
        self._plan_counter += 1
        plan_id = f"plan_{self._plan_counter:04d}"
        feasibility = self.planner(goal)
        q_goal = None
        detail_q = feasibility.detail.get("q_goal_rad")
        if detail_q:
            q_goal = tuple(float(v) for v in detail_q)
        return MotionPlan(
            plan_id=plan_id,
            goal=goal,
            feasibility=feasibility,
            q_goal_rad=q_goal,
            base_pose_world=feasibility.base_pose_world,
            metadata={
                "backend": self.name,
                "wiring_version": MOTION_WIRING_VERSION,
                "planner_detail": dict(feasibility.detail),
            },
        )

    # ----------------------------------------------------------- execution
    def execute(self, plan: MotionPlan) -> ExecutionResult:
        if not isinstance(plan, MotionPlan):
            raise TypeError("plan must be a MotionPlan")
        if not plan.feasibility.feasible:
            return ExecutionResult(
                plan_id=plan.plan_id,
                status="aborted",
                detail={"reason": plan.feasibility.reason, "backend": self.name},
            )
        attempt = self._attempts.get(plan.plan_id, 0) + 1
        self._attempts[plan.plan_id] = attempt

        from m2b.platform.action import ActionType, RobotAction

        camera = Transform.from_matrix(
            plan.goal.pose_world_optical, from_frame="camera_optical", to_frame="world"
        )
        preferred_base = None
        if plan.goal.base_pose_world is not None:
            preferred_base = Transform.from_matrix(
                plan.goal.base_pose_world, from_frame="mobile_base", to_frame="world"
            )
        action_id = f"{plan.plan_id}_a{attempt}_move_to_view"
        action = RobotAction(
            action_id=action_id,
            action_type=ActionType.MOVE_TO_VIEW,
            target_camera_pose_world=camera,
            look_at_world=plan.goal.look_at_world,
            preferred_base_pose_world=preferred_base,
            standoff_m=plan.goal.standoff_m,
        )
        monitor = None
        install_hook = getattr(self.simulator, "set_arm_tick_hook", None)
        if self.execution_config.attitude_monitor and callable(install_hook):
            from .motion_safety import ArmWindowMonitor

            monitor = ArmWindowMonitor(
                episode_id=getattr(self, "window_episode_id", None),
                step_id=getattr(self, "window_step_id", None),
                step_index=getattr(self, "window_step_index", None),
                tilt_tolerance_deg=float(self.execution_config.max_attitude_drift_deg),
                yaw_tolerance_deg=float(self.execution_config.max_yaw_drift_deg),
            )
            self._instrument_arm_windows(action_id, monitor)
            start_pose = None
            try:
                target = getattr(self.simulator, "_inner", self.simulator)
                robot = getattr(target, "robot", None)
                if robot is not None:
                    start_pose = robot.world_from_base()
            except Exception:  # pragma: no cover - diagnostics only
                start_pose = None
            monitor.begin_action(
                action_id,
                start_pose=start_pose,
                step_id=getattr(self, "window_step_id", None),
                step_index=getattr(self, "window_step_index", None),
            )
            install_hook(self._arm_tick_hook(monitor, action_id))
        try:
            try:
                result = self.simulator.execute(action)
                self.last_result = result
            except Exception as exc:
                self.last_result = None
                # ``execute`` has no internal exception boundary: ValueError for
                # an undefined base pose, RuntimeError for a missing capture.
                # Record it instead of letting the episode crash.
                return ExecutionResult(
                    plan_id=plan.plan_id,
                    status="failed",
                    detail={
                        "backend": self.name,
                        "action_id": action_id,
                        "exception": f"{type(exc).__name__}: {exc}",
                        "attempt": attempt,
                    },
                )
        finally:
            if callable(install_hook):
                install_hook(None)

        execution_status = str(getattr(result, "execution_status", ""))
        result_detail = dict(getattr(result, "detail", {}) or {})
        observation_valid = bool(getattr(result, "observation_valid", False))
        arm_reached = result_detail.get("arm_reached")
        actual = getattr(result, "actual_camera_pose", None)
        reached = None
        position_error: float | None = None
        if actual is not None:
            try:
                reached = tuple(tuple(float(v) for v in row) for row in actual.matrix())
                goal_t = np.asarray(plan.goal.pose_world_optical, dtype=np.float64)[:3, 3]
                position_error = float(
                    np.linalg.norm(np.asarray(actual.translation, dtype=np.float64) - goal_t)
                )
            except Exception:  # pragma: no cover - unusual pose object
                reached, position_error = None, None

        failures: list[str] = []
        if execution_status != "OK":
            failures.append(f"sim_status:{execution_status}")
        if self.execution_config.require_arm_reached and arm_reached is False:
            failures.append("arm_not_reached")
        if self.execution_config.require_valid_observation and not observation_valid:
            failures.append("observation_invalid")
        if (
            position_error is not None
            and position_error > float(self.execution_config.max_position_error_m)
        ):
            failures.append("pose_error_exceeded")

        detail = dict(result_detail)
        degraded: list[str] = []
        if (
            position_error is not None
            and position_error > float(self.execution_config.strict_position_error_m)
            and position_error <= float(self.execution_config.max_position_error_m)
        ):
            degraded.append("pose_error_beyond_strict_tolerance")
        # Diagnostic: recompute the camera pose from the *measured* joint
        # positions.  ``ActionResult.actual_camera_pose`` is the simulator's own
        # FK; comparing both isolates a reporting bug from a motion bug.
        pose_diagnostics: dict[str, Any] = {}
        try:
            robot = getattr(self.simulator, "robot", None)
            q_actual = getattr(result, "actual_arm_state_rad", None)
            if robot is not None and q_actual is not None and len(q_actual) > 0:
                fk_pose = robot.camera_pose(np.asarray(q_actual, dtype=np.float64))
                pose_diagnostics["fk_from_measured_joints_m"] = [
                    float(v) for v in np.asarray(fk_pose.translation, dtype=np.float64)
                ]
                if position_error is not None and reached is not None:
                    goal_t = np.asarray(plan.goal.pose_world_optical, dtype=np.float64)[:3, 3]
                    pose_diagnostics["fk_position_error_m"] = float(
                        np.linalg.norm(np.asarray(fk_pose.translation, dtype=np.float64) - goal_t)
                    )
                    pose_diagnostics["reported_vs_fk_m"] = float(
                        np.linalg.norm(
                            np.asarray(fk_pose.translation, dtype=np.float64)
                            - np.asarray(reached, dtype=np.float64)[:3, 3]
                        )
                    )
        except Exception as exc:  # pragma: no cover - diagnostic only
            pose_diagnostics["error"] = f"{type(exc).__name__}: {exc}"
        detail["pose_diagnostics"] = pose_diagnostics
        detail.update(
            {
                "backend": self.name,
                "wiring_version": MOTION_WIRING_VERSION,
                "action_id": action_id,
                "attempt": attempt,
                "execution_status": execution_status,
                "failure_reason": getattr(result, "failure_reason", None),
                "observation_valid": observation_valid,
                "arm_reached": arm_reached,
                "position_error_m": position_error,
                "strict_position_error_m": float(self.execution_config.strict_position_error_m),
                "max_position_error_m": float(self.execution_config.max_position_error_m),
                "honest_failures": failures,
                "pose_accuracy_degraded": bool(degraded),
                "degraded_reasons": degraded,
                "goal_candidate_id": plan.goal.candidate_id,
                "goal_map_version": int(plan.goal.map_version),
            }
        )
        if monitor is not None:
            summary = monitor.summary()
            detail["arm_window"] = summary
            if summary.get("status") != "OK":
                detail["base_attitude_drift"] = monitor.drift_payload()
                if "arm_window_safety_stop" not in failures:
                    failures.append("arm_window_safety_stop")
                detail["honest_failures"] = list(failures)
            self._write_arm_window_csv(monitor, action_id)
        elif self.execution_config.attitude_monitor:
            from .motion_safety import base_attitude_drift

            drift = base_attitude_drift(
                detail,
                getattr(result, "actual_base_pose", None),
                tilt_tolerance_deg=float(self.execution_config.max_attitude_drift_deg),
                yaw_tolerance_deg=float(self.execution_config.max_yaw_drift_deg),
            )
            detail["base_attitude_drift"] = drift
            if drift.get("unsafe"):
                failures.append("base_attitude_drift_during_arm")
                detail["honest_failures"] = list(failures)
        if failures:
            return ExecutionResult(
                plan_id=plan.plan_id,
                status="failed",
                reached_camera_pose_world_optical=reached,
                position_error_m=position_error,
                detail=detail,
            )
        return ExecutionResult(
            plan_id=plan.plan_id,
            status="ok",
            reached_camera_pose_world_optical=reached,
            position_error_m=position_error,
            detail=detail,
        )

    # ------------------------------------------------------------- R2.1
    def set_window_context(
        self, *, episode_id: Any = None, step_id: Any = None, step_index: Any = None
    ) -> None:
        """Attach episode/step identity; ``step_index`` is the canonical 0-based id."""

        self.window_episode_id = None if episode_id is None else str(episode_id)
        self.window_step_id = None if step_id is None else int(step_id)
        if step_index is not None:
            self.window_step_index = int(step_index)
        elif step_id is not None:
            self.window_step_index = int(step_id) - 1
        else:
            self.window_step_index = None

    def _instrument_arm_windows(self, action_id: str, monitor: Any) -> None:
        """Give every ``_begin_arm_window`` call a unique phase-window id.

        ``m2b`` is frozen, so the id is injected at runtime: the harness wraps
        the simulator's window starter and stamps each sample with
        ``phase_window_id``.  No ``m2b`` source is modified.
        """

        simulator = getattr(self.simulator, "_inner", self.simulator)
        simulator._m4_action_id = action_id
        begin = getattr(simulator, "_begin_arm_window", None)
        if not callable(begin) or getattr(simulator, "_m4_window_wrapped", False):
            return
        original = begin

        def wrapped(phase, *args, **kwargs):
            sequence = int(getattr(simulator, "_m4_phase_window_seq", 0)) + 1
            simulator._m4_phase_window_seq = sequence
            simulator._m4_phase_window_id = (
                f"{getattr(simulator, '_m4_action_id', 'action')}:w{sequence}"
            )
            return original(phase, *args, **kwargs)

        simulator._begin_arm_window = wrapped
        simulator._m4_window_wrapped = True

    def _arm_tick_hook(self, monitor: Any, action_id: str):
        simulator = getattr(self.simulator, "_inner", self.simulator)

        def hook(sample):
            sample["action_id"] = action_id
            window_id = getattr(simulator, "_m4_phase_window_id", None)
            if window_id is not None:
                sample["phase_window_id"] = window_id
            return monitor.on_tick(sample)

        return hook

    def _write_arm_window_csv(self, monitor: Any, action_id: str) -> Any:
        episode_dir = getattr(self.simulator, "episode_dir", None)
        if episode_dir is None:
            return None
        try:
            from pathlib import Path

            path = Path(episode_dir) / "arm_windows" / f"{action_id}.csv"
            monitor.write_csv(path)
            return path
        except Exception:  # pragma: no cover - diagnostics must never break motion
            return None


def build_isaac_backend(
    simulator: Any,
    *,
    feasibility_config: FeasibilityConfig | None = None,
    planner_config: IsaacPlannerConfig | None = None,
    execution_config: HonestExecutionConfig | None = None,
    trace: Any = None,
) -> IsaacMotionBackend:
    """Convenience factory used by the live decision loop and its tests."""

    planner = IsaacPosePlanner(
        simulator, config=planner_config, feasibility_config=feasibility_config
    )
    return IsaacMotionBackend(
        simulator, planner=planner, execution_config=execution_config, trace=trace
    )


__all__ = [
    "MOTION_WIRING_VERSION",
    "IsaacPlannerConfig",
    "IsaacPosePlanner",
    "HonestExecutionConfig",
    "IsaacMotionBackend",
    "build_isaac_backend",
]
