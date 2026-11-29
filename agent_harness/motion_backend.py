"""Frozen motion-backend abstraction for the M3-2 scanning agent (batch 1).

Scope of this module: **contracts only**.  Batch 1 freezes the interface between
a decision layer (a policy, a VLM proposal or the Global Viewpoint Manager) and
the motion stack; it adds no planner, no trajectory generator and no new
collision logic.  No policy uses this backend yet, and nothing here is wired
into :func:`m2b.platform.runner.run_scan_episode`.  The validated M2-B4 motion
chain (``m2b.nbv.feasibility.check_candidate`` + the Isaac simulator executor)
is untouched.

Layering rules encoded here:

* A :class:`CameraPoseGoal` describes *where to look*, never how to move there.
  A goal may name patches/candidates and carry map-versioned quality targets,
  but it contains no joint angles, wheel speeds or timing.
* :class:`PoseFeasibility` is the honest answer of the motion layer.  ``feasible``
  is a boolean, ``reason`` is a machine-readable token and any unknown quantity
  is ``None`` -- never a guessed value.
* :class:`MotionPlan` may be *discrete* (``trajectory=()``, a goal pose only) or
  later carry a :class:`TimedPose` trajectory.  This batch never generates one.
* :class:`ExecutionResult` reports what actually happened; a status is never
  promoted to ``"ok"`` without simulator evidence.

Importing this module must not load Isaac Sim: the M2-B4 action types and the
:class:`rgbd_recon.transforms.Transform` used by
:class:`LegacyMotionBackend.execute` are imported lazily, only when a plan is
actually executed.  Both are pure NumPy modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

MOTION_BACKEND_VERSION = "m3-2.motion.1"

#: ``ExecutionResult.status`` values allowed by the contract.
EXECUTION_STATUSES: tuple[str, ...] = ("ok", "failed", "aborted", "not_executed")

#: M2-B4 ``ActionResult.execution_status`` -> :class:`ExecutionResult.status`.
#: ``INVALID_OBSERVATION`` and ``TIMEOUT`` are failures from the backend's point
#: of view; the detail dict keeps the original token for a reader.
_LEGACY_STATUS_MAP = {
    "OK": "ok",
    "FAILED": "failed",
    "INVALID_OBSERVATION": "failed",
    "TIMEOUT": "failed",
}


@dataclass(frozen=True)
class CameraPoseGoal:
    """Where the agent wants the camera to be, in world coordinates.

    ``pose_world_optical`` is a ``4x4`` homogeneous transform from the camera
    **optical** frame (``+X right, +Y down, +Z forward``) to world, i.e. the
    same convention as :meth:`m2b.mapping.VoxelMap.update` and
    :class:`rgbd_recon.transforms.Transform` with ``from_frame="camera_optical"``,
    ``to_frame="world"``.

    ``target_patch_ids`` / ``candidate_id`` are *references* to evidence the
    decision was based on (M3-2 patch ids and candidate ids), not motion
    commands.  ``quality_goal`` is a map-versioned quality target such as
    ``{"min_incidence_deg": 60.0}``; the backend may ignore it.  ``map_version``
    lets a caller reject a stale goal.
    """

    pose_world_optical: tuple[tuple[float, ...], ...]
    target_patch_ids: tuple[str, ...] = ()
    candidate_id: str | None = None
    quality_goal: dict[str, float] = field(default_factory=dict)
    map_version: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Preferred mobile-base pose (``mobile_base -> world``) the goal was checked
    #: against, and the standoff that produced it.  A backend may ignore them;
    #: ``IsaacMotionBackend`` forwards them to the M2-B4 chain so the executed
    #: base matches the one feasibility was computed for.
    base_pose_world: tuple[tuple[float, ...], ...] | None = None
    standoff_m: float | None = None
    #: World point the camera should aim at (the candidate's target point), or
    #: ``None`` when the decision named no explicit target.  The safety gate uses
    #: it for the work-distance check; a backend that cannot place the optical
    #: axis exactly there may ignore it.
    look_at_world: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        matrix = np.asarray(self.pose_world_optical, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError("pose_world_optical must be a 4x4 matrix")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("pose_world_optical contains non-finite values")
        object.__setattr__(
            self, "pose_world_optical", tuple(tuple(float(v) for v in row) for row in matrix)
        )
        if self.look_at_world is not None:
            point = np.asarray(self.look_at_world, dtype=np.float64).reshape(-1)
            if point.shape != (3,):
                raise ValueError("look_at_world must have 3 components")
            if not np.all(np.isfinite(point)):
                raise ValueError("look_at_world contains non-finite values")
            object.__setattr__(self, "look_at_world", tuple(float(v) for v in point))


@dataclass(frozen=True)
class PoseFeasibility:
    """One motion-layer verdict for a goal; unknown quantities stay ``None``.

    ``reason`` is a stable token (``"ok"``, ``"ik_failed"``,
    ``"camera_too_close"``, ``"legacy_planner_not_wired", ...``).  ``ik_ok`` is
    ``None`` when IK was not attempted, ``clearance_m`` is the coarse body/map
    clearance and ``work_distance_m`` the target working distance, both ``None``
    when unmeasured.  ``detail`` is free-form evidence for a human reader.
    """

    feasible: bool
    reason: str = "ok"
    ik_ok: bool | None = None
    clearance_m: float | None = None
    work_distance_m: float | None = None
    base_pose_world: tuple[tuple[float, ...], ...] | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TimedPose:
    """One timed sample of a future continuous trajectory (placeholder).

    This batch does not generate trajectories; a planner that later returns a
    continuous path can fill ``q_rad``/``camera_pose_world_optical`` per sample
    without changing :class:`MotionPlan`.  ``base_pose_world`` is optional so a
    fixed-base plan can leave it ``None``.
    """

    t_s: float
    q_rad: tuple[float, ...] = ()
    base_pose_world: tuple[tuple[float, ...], ...] | None = None
    camera_pose_world_optical: tuple[tuple[float, ...], ...] | None = None


@dataclass(frozen=True)
class MotionPlan:
    """A backend's answer to one :class:`CameraPoseGoal`.

    ``trajectory=()`` means "discrete goal only": the plan is the goal pose plus
    its feasibility, and execution is a single :class:`RobotAction`.  A non-empty
    trajectory is reserved for future continuous planners.  ``duration_estimate_s``
    is ``None`` when the backend cannot estimate it.
    """

    plan_id: str
    goal: CameraPoseGoal
    feasibility: PoseFeasibility
    q_goal_rad: tuple[float, ...] | None = None
    base_pose_world: tuple[tuple[float, ...], ...] | None = None
    waypoints_world: tuple[tuple[float, float, float], ...] = ()
    trajectory: tuple[TimedPose, ...] = ()
    duration_estimate_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionResult:
    """What actually happened when a plan was handed to an executor.

    ``status`` is one of :data:`EXECUTION_STATUSES`.  ``"not_executed"`` means
    no simulator was available; ``"aborted"`` means the backend refused the plan
    before touching the robot; ``"failed"`` was attempted and failed;
    ``"ok"`` was attempted and the simulator reported success.
    """

    plan_id: str
    status: str
    reached_camera_pose_world_optical: tuple[tuple[float, ...], ...] | None = None
    position_error_m: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in EXECUTION_STATUSES:
            raise ValueError(f"unknown execution status {self.status!r}")


@runtime_checkable
class MotionBackend(Protocol):
    """Minimal motion-backend interface (plan/execute, no control commands)."""

    name: str

    def capabilities(self) -> dict[str, Any]:
        """Declare what the backend can do; see :meth:`LegacyMotionBackend.capabilities`."""
        ...

    def plan(self, goal: CameraPoseGoal) -> MotionPlan:
        """Return a plan (possibly infeasible) for ``goal``."""
        ...

    def execute(self, plan: MotionPlan) -> ExecutionResult:
        """Execute a plan; never report ``"ok"`` without simulator evidence."""
        ...


class LegacyMotionBackend:
    """Adapter over the validated M2-B4 motion chain.

    Wiring points are injected by the caller so this module never imports the
    Isaac-backed simulator:

    * ``planner``: a callable ``(CameraPoseGoal) -> PoseFeasibility``.  The
      intended future wiring is a thin wrapper around
      :func:`m2b.nbv.feasibility.check_candidate` (IK + clearance + arm motion),
      which is **not** done in this batch.
    * ``simulator``: the M2-B4 simulator object, which must expose
      ``execute(RobotAction) -> ActionResult`` (e.g.
      ``m2b.platform.isaac_sim.IsaacScanSimulator``).  A fake object with the
      same method is enough for tests.
    * ``robot``: opaque placeholder for a future direct-robot adapter.  Batch 1
      accepts and reports it but never calls it.

    The backend never invents a plan id sequence from wall-clock time: plan ids
    are a deterministic counter (``plan_0001``, ...) so two runs of the same
    episode produce the same ids.  ``execute`` leaves ``LegacyMotionBackend``
    free of Isaac imports by importing the action contract and ``Transform``
    lazily.
    """

    name = "legacy_m2b4"

    def __init__(
        self,
        *,
        simulator: Any = None,
        planner: Any = None,
        robot: Any = None,
    ) -> None:
        if planner is not None and not callable(planner):
            raise TypeError("planner must be callable or None")
        if simulator is not None and not callable(getattr(simulator, "execute", None)):
            raise TypeError("simulator must expose execute(RobotAction) or be None")
        self._simulator = simulator
        self._planner = planner
        # Reserved for a future direct-robot adapter; batch 1 never touches it,
        # so it is stored opaquely and reported only as a capability flag.
        self._robot = robot
        self._plan_counter = 0

    # -- introspection ------------------------------------------------------
    def capabilities(self) -> dict[str, Any]:
        """Capability flags for a decision layer or report."""
        return {
            "backend": "legacy_m2b4",
            "planner_wired": self._planner is not None,
            "executor_wired": self._simulator is not None,
            "robot_wired": self._robot is not None,
            "supports_trajectories": False,
            "supports_base_replan": True,
        }

    # -- planning -----------------------------------------------------------
    def plan(self, goal: CameraPoseGoal) -> MotionPlan:
        """Wrap the injected planner verdict; a missing planner is not feasible."""
        if not isinstance(goal, CameraPoseGoal):
            raise TypeError("goal must be a CameraPoseGoal")
        self._plan_counter += 1
        plan_id = f"plan_{self._plan_counter:04d}"
        if self._planner is None:
            return MotionPlan(
                plan_id=plan_id,
                goal=goal,
                feasibility=PoseFeasibility(feasible=False, reason="legacy_planner_not_wired"),
                metadata={"backend": self.name, "planner_wired": False},
            )

        feasibility = self._planner(goal)
        if not isinstance(feasibility, PoseFeasibility):
            raise TypeError("planner must return a PoseFeasibility")
        return MotionPlan(
            plan_id=plan_id,
            goal=goal,
            feasibility=feasibility,
            base_pose_world=feasibility.base_pose_world,
            metadata={"backend": self.name, "planner_wired": True},
        )

    # -- execution ----------------------------------------------------------
    def execute(self, plan: MotionPlan) -> ExecutionResult:
        """Run one ``MOVE_TO_VIEW`` action; refuses infeasible plans first."""
        if not isinstance(plan, MotionPlan):
            raise TypeError("plan must be a MotionPlan")
        if self._simulator is None:
            return ExecutionResult(
                plan_id=plan.plan_id,
                status="not_executed",
                detail={"reason": "no_simulator"},
            )
        if not plan.feasibility.feasible:
            return ExecutionResult(
                plan_id=plan.plan_id,
                status="aborted",
                detail={"reason": plan.feasibility.reason},
            )

        # Lazy, pure-NumPy imports; importing this module must not pull Isaac in.
        from m2b.platform.action import ActionType, RobotAction
        from rgbd_recon.transforms import Transform

        target = Transform.from_matrix(
            plan.goal.pose_world_optical, from_frame="camera_optical", to_frame="world"
        )
        action = RobotAction(
            action_id=f"{plan.plan_id}_move_to_view",
            action_type=ActionType.MOVE_TO_VIEW,
            target_camera_pose_world=target,
            look_at_world=plan.goal.look_at_world,
        )
        result = self._simulator.execute(action)

        execution_status = str(getattr(result, "execution_status", ""))
        status = _LEGACY_STATUS_MAP.get(execution_status, "failed")
        actual = getattr(result, "actual_camera_pose", None)
        reached = None
        position_error = None
        if actual is not None:
            reached = tuple(tuple(float(v) for v in row) for row in actual.matrix())
            goal_t = np.asarray(plan.goal.pose_world_optical, dtype=np.float64)[:3, 3]
            position_error = float(np.linalg.norm(np.asarray(actual.translation, dtype=np.float64) - goal_t))
        detail = dict(getattr(result, "detail", {}) or {})
        detail.update(
            {
                "execution_status": execution_status,
                "failure_reason": getattr(result, "failure_reason", None),
                "observation_valid": bool(getattr(result, "observation_valid", False)),
            }
        )
        return ExecutionResult(
            plan_id=plan.plan_id,
            status=status,
            reached_camera_pose_world_optical=reached,
            position_error_m=position_error,
            detail=detail,
        )


__all__ = [
    "MOTION_BACKEND_VERSION",
    "EXECUTION_STATUSES",
    "CameraPoseGoal",
    "PoseFeasibility",
    "TimedPose",
    "MotionPlan",
    "ExecutionResult",
    "MotionBackend",
    "LegacyMotionBackend",
]
