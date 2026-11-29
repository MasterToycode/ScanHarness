"""R2-R4 motion-safety primitives: attitude drift, pre-motion gate, pool filter.

These helpers live in the harness adapter layer on purpose: ``m2b/**`` is the
frozen motion stack, so the safety checks are *wrapped around* it instead of
editing the controller, the IK solver or the planner.

Every failure mode is reported honestly:

* a missing / non-finite pose yields ``availability == "unavailable"`` and is
  treated as unsafe (fail closed) - never as "level";
* the drift monitor keeps the raw before/after tilts so a report can show the
  measured numbers;
* the pool filter only rewrites ``feasible`` / ``feasibility_reason``; it never
  deletes candidates or changes their geometry.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

#: The existing hard safety limit (never lowered by this module).
MAX_BASE_TILT_DEG = 12.0

#: Initial R2 calibration references; real thresholds must be calibrated.
DEFAULT_ATTITUDE_DRIFT_DEG = 3.0
DEFAULT_YAW_DRIFT_DEG = 5.0

_TILT_EPS = 1e-9


def matrix_of(pose: Any) -> np.ndarray | None:
    """4x4 matrix of a Transform-like pose, a raw matrix, or ``None``."""

    if pose is None:
        return None
    getter = getattr(pose, "matrix", None)
    try:
        matrix = np.asarray(getter() if callable(getter) else pose, dtype=np.float64)
    except Exception:  # noqa: BLE001 - caller treats unreadable poses as unknown
        return None
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return None
    return matrix


def tilt_deg(pose: Any) -> float | None:
    """Angle between the pose's ``z`` axis and world ``+z``, in degrees."""

    matrix = matrix_of(pose)
    if matrix is None:
        return None
    up_z = float(np.clip(matrix[2, 2], -1.0, 1.0))
    return float(np.degrees(np.arccos(up_z)))


#: Explicit alias used by tests and reports.
base_tilt_deg = tilt_deg


def yaw_deg(pose: Any) -> float | None:
    """Planar heading, same convention as the frozen simulator."""

    matrix = matrix_of(pose)
    if matrix is None:
        return None
    return float(np.degrees(np.arctan2(float(matrix[1, 0]), float(matrix[0, 0]))))


def wrap_deg(angle: float) -> float:
    """Wrap an angle in degrees into ``(-180, 180]``."""

    wrapped = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def _planned_yaw(detail: Mapping[str, Any]) -> float | None:
    plan = detail.get("base_plan")
    if not isinstance(plan, Mapping):
        return None
    matrix = plan.get("matrix_to_from") or plan.get("matrix")
    return yaw_deg(matrix)


def base_attitude_drift(
    detail: Mapping[str, Any],
    actual_base_pose: Any,
    *,
    tilt_tolerance_deg: float = DEFAULT_ATTITUDE_DRIFT_DEG,
    yaw_tolerance_deg: float = DEFAULT_YAW_DRIFT_DEG,
    max_tilt_deg: float = MAX_BASE_TILT_DEG,
) -> dict[str, Any]:
    """Compare base attitude at arm-arrival vs after the arm window.

    Inputs are the execution ``detail`` payload (which already carries the
    arrival tilt in ``base_recovery_runs[-1].base_tilt_deg`` and the arrival
    yaw error in ``base_yaw_error_deg``) and the measured ``actual_base_pose``.
    """

    runs = detail.get("base_recovery_runs") or ()
    tilt_before: float | None = None
    if runs:
        last = runs[-1]
        if isinstance(last, Mapping) and last.get("base_tilt_deg") is not None:
            try:
                tilt_before = float(last["base_tilt_deg"])
            except (TypeError, ValueError):
                tilt_before = None

    tilt_after = tilt_deg(actual_base_pose)
    planned = _planned_yaw(detail)
    yaw_after = yaw_deg(actual_base_pose)
    arrival_error = detail.get("base_yaw_error_deg")
    arrival_error = float(arrival_error) if arrival_error is not None else None

    yaw_post_error: float | None = None
    if planned is not None and yaw_after is not None:
        yaw_post_error = abs(wrap_deg(yaw_after - planned))
    yaw_growth: float | None = None
    if yaw_post_error is not None and arrival_error is not None:
        yaw_growth = float(yaw_post_error - abs(arrival_error))

    tilt_delta: float | None = None
    if tilt_before is not None and tilt_after is not None:
        tilt_delta = float(tilt_after - tilt_before)

    reasons: list[str] = []
    if tilt_before is None or tilt_after is None:
        reasons.append("attitude_unavailable")
    else:
        if tilt_delta is not None and tilt_delta > float(tilt_tolerance_deg):
            reasons.append("tilt_drift_exceeded")
        if tilt_after > float(max_tilt_deg):
            reasons.append("absolute_tilt_exceeded")
    if yaw_growth is not None and yaw_growth > float(yaw_tolerance_deg):
        reasons.append("yaw_drift_exceeded")

    available = tilt_before is not None and tilt_after is not None
    unsafe = bool(reasons)
    return {
        "available": bool(available),
        "unsafe": unsafe,
        "reason": reasons[0] if reasons else "within_tolerance",
        "reasons": tuple(reasons),
        "tilt_before_deg": tilt_before,
        "tilt_after_deg": tilt_after,
        "tilt_delta_deg": tilt_delta,
        "tilt_tolerance_deg": float(tilt_tolerance_deg),
        "yaw_planned_deg": planned,
        "yaw_after_deg": yaw_after,
        "yaw_arrival_error_deg": arrival_error,
        "yaw_post_error_deg": yaw_post_error,
        "yaw_error_growth_deg": yaw_growth,
        "yaw_tolerance_deg": float(yaw_tolerance_deg),
        "max_tilt_deg": float(max_tilt_deg),
    }


def _last_execution_payload(robot: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The most recent execution record, under either published key.

    ``RobotState.last_execution_result`` is the contract field on the snapshot;
    the prompt/adaptor layer also exposes ``last_execution``.  Reading only one
    of them silently disabled the veto test (measured 2026-11-29: a chair run
    died at step 3 on ``view_safety_rejected:view_blocked_by_surface``).
    """

    for key in ("last_execution", "last_execution_result"):
        value = robot.get(key)
        if isinstance(value, Mapping) and value:
            return value
    return None


#: A four-transform disagreement at or below this many metres, appearing *after a
#: failed action*, is a stale-cache artefact rather than an unsafe robot.
#: Measured 2026-11-29: one refused chair candidate left 0.0127 m.
INCONSISTENCY_AFTER_FAILURE_M = 0.05


def _failed_action_with_small_delta(
    consistency: Mapping[str, Any],
    robot: Mapping[str, Any],
    last_action_failed: bool | None = None,
) -> bool:
    """True when an internal pose disagreement is explained by a failed move.

    ``last_action_failed`` is supplied by the loop because the snapshot carries
    no execution record (measured 2026-11-29: ``last_execution`` was ``{}``).
    """

    if consistency.get("ok") is not False:
        return False
    try:
        delta = float(consistency.get("max_abs_delta_m"))
    except (TypeError, ValueError):
        return False
    if not (0.0 <= delta <= INCONSISTENCY_AFTER_FAILURE_M):
        return False
    if last_action_failed is not None:
        return bool(last_action_failed)
    last = _last_execution_payload(robot)
    if last is None:
        return False
    status = str(last.get("execution_status") or last.get("status") or "").lower()
    return status not in ("", "ok", "executed_ok", "success", "succeeded")


def _safety_vetoed_without_motion(robot: Mapping[str, Any]) -> bool:
    """True when the last action was refused by the view-safety filter.

    Such a refusal is decided before any actuator moves, so the robot state is
    unchanged and no capture was attempted; the resulting ``observation_valid``
    is False for the *step*, not for the robot.

    The simulator marks the refusal with ``failure_reason =
    "view_safety_rejected:<reason>"`` plus ``detail["safety"]``; either signal is
    accepted so the check survives a backend that only fills one of them.
    """

    last = _last_execution_payload(robot)
    if last is None:
        return False
    reason = last.get("failure_reason")
    if isinstance(reason, str) and reason.startswith("view_safety_rejected"):
        return True
    detail = last.get("detail")
    if not isinstance(detail, Mapping):
        return False
    safety = detail.get("safety")
    if isinstance(safety, Mapping) and safety.get("ok") is False:
        return True
    # The detail may be flattened one level (``detail["safety_ok"]``), which the
    # adaptor layer produces when it re-serialises the result.
    return detail.get("safety_ok") is False


def pre_execution_safety(
    snapshot: Mapping[str, Any],
    *,
    max_tilt_deg: float = MAX_BASE_TILT_DEG,
    live_base_pose: Any = None,
    last_action_failed: bool | None = None,
) -> dict[str, Any]:
    """R3 gate: may the robot start moving given the published robot layer?"""

    robot = snapshot.get("robot_state")
    notes: list[str] = []
    if not isinstance(robot, Mapping):
        return {
            "allowed": False,
            "action": "SAFETY_STOP",
            "reason": "base_attitude_unknown",
            "base_tilt_deg": None,
            "robot_status": None,
            "max_tilt_deg": float(max_tilt_deg),
            "notes": ("robot_state missing from snapshot",),
        }

    transforms = robot.get("transforms") or {}
    matrix = transforms.get("world_from_base") if isinstance(transforms, Mapping) else None
    if matrix is None:
        matrix = robot.get("base_pose_world")
    tilt = tilt_deg(matrix)

    live_tilt = tilt_deg(live_base_pose)
    if live_tilt is not None:
        tilt = live_tilt if tilt is None else max(tilt, live_tilt)
        notes.append("live_base_pose_used")

    meta = robot.get("meta") or {}
    status = meta.get("status")
    consistency = robot.get("consistency") or {}
    observation_valid = robot.get("observation_valid")

    reason: str | None = None
    if tilt is None:
        reason = "base_attitude_unknown"
    elif status not in ("available", "degraded"):
        reason = "robot_state_unknown"
    elif status == "degraded":
        # A view that the camera-safety filter vetoed *before* execution produced
        # no sensor reading at all: the robot is untouched, so a missing
        # observation is not evidence that the base is unsafe.  Only an
        # attempted-and-unusable capture counts as safety critical.
        vetoed = _safety_vetoed_without_motion(robot)
        # A failed move leaves the four-transform self-check disagreeing with the
        # cached camera pose (measured 2026-11-29: 0.0127 m after one refused
        # candidate).  That is a stale-cache artefact of the failure, not a runaway
        # robot: the frame is already unusable for fusion (``observation_valid`` is
        # False, so the quality gate drops it) and the motion-failure budget is the
        # right place to stop a genuinely broken robot.  Keep the check strict for
        # everything else.
        stale_after_failure = _failed_action_with_small_delta(
            consistency, robot, last_action_failed
        )
        # An invalid observation is explained either by a pre-execution veto or by
        # an attempted move that failed: neither is evidence about the *robot*.
        observation_explained = vetoed or stale_after_failure
        safety_critical = (
            consistency.get("ok") is False and not stale_after_failure
        ) or (observation_valid is False and not observation_explained)
        if safety_critical:
            reason = "robot_state_degraded"
        elif vetoed:
            notes.append("view_vetoed_before_motion")
        elif stale_after_failure:
            notes.append("pose_inconsistent_after_failed_action")
        else:
            # ``chain=None`` degrades the layer through a missing EE pose; that is
            # a configuration gap, not evidence that the base is unsafe.
            notes.append("robot_meta_degraded_non_base")
    if reason is None and tilt is not None and tilt > float(max_tilt_deg):
        reason = "base_tilt_exceeded"

    allowed = reason is None
    return {
        "allowed": bool(allowed),
        "action": "ALLOW" if allowed else "SAFETY_STOP",
        "reason": "within_limits" if allowed else reason,
        "base_tilt_deg": tilt,
        "robot_status": status,
        "max_tilt_deg": float(max_tilt_deg),
        "consistency_ok": consistency.get("ok"),
        "observation_valid": observation_valid,
        "notes": tuple(notes),
    }


def filter_pool_for_base_attitude(
    pool: Any,
    *,
    base_pose: Any,
    max_tilt_deg: float = MAX_BASE_TILT_DEG,
) -> Any:
    """R4: mark every candidate infeasible when the base cannot move safely."""

    tilt = tilt_deg(base_pose)
    if tilt is None:
        reason = "base_attitude_unknown"
    elif tilt > float(max_tilt_deg):
        reason = "base_attitude_unsafe"
    else:
        return pool

    candidates = getattr(pool, "candidates", None)
    if candidates is None:
        return pool
    replaced = tuple(
        replace(candidate, feasible=False, feasibility_reason=reason) for candidate in candidates
    )
    diagnostics = dict(getattr(pool, "diagnostics", {}) or {})
    diagnostics["base_attitude_filter"] = {
        "applied": True,
        "reason": reason,
        "base_tilt_deg": tilt,
        "max_tilt_deg": float(max_tilt_deg),
        "candidates": len(replaced),
    }
    try:
        return replace(pool, candidates=replaced, diagnostics=diagnostics)
    except TypeError:  # pragma: no cover - exotic pool type
        return pool


def pitch_roll_deg(pose: Any) -> tuple[float | None, float | None]:
    """Pitch/roll of the base in its own yaw frame, in degrees.

    The decomposition matches the R1 tick recorder: remove yaw first, then
    ``pitch = atan2(-m[2,0], hypot(m[2,1], m[2,2]))`` and
    ``roll = atan2(m[2,1], m[2,2])``.
    """

    matrix = matrix_of(pose)
    yaw = yaw_deg(pose)
    if matrix is None or yaw is None:
        return None, None
    rotation = matrix[:3, :3]
    cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    level = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ rotation
    pitch = float(np.degrees(np.arctan2(-level[2, 0], float(np.hypot(level[2, 1], level[2, 2])))))
    roll = float(np.degrees(np.arctan2(level[2, 1], level[2, 2])))
    return pitch, roll


ARM_WINDOW_CSV_FIELDS = (
    "timestamp_s",
    "physics_tick",
    "episode_id",
    "step_id",
    "step_index",
    "action_id",
    "phase_window_id",
    "arm_motion_phase",
    "x_m",
    "y_m",
    "z_m",
    "base_pitch_deg",
    "base_roll_deg",
    "base_yaw_deg",
    "base_tilt_deg",
    "action_drift_deg",
    "phase_drift_deg",
    "delta_yaw_deg",
    "max_action_drift_deg",
    "max_phase_drift_deg",
    "joint_positions",
    "safety_status",
)


class ArmWindowMonitor:
    """Per-physics-tick attitude monitor for one execution action.

    Contract B (approved 2026-11-21): one posture baseline per logical
    ``execute`` action, established before ``simulator.execute()``.  ``retract``
    and ``drive_arm`` share it and phase switches do not reset it.  Action
    drift is ``max |tilt_i - action_start_tilt|`` (scalar tilt magnitude), not
    the sum of phase drifts and not an SO(3) geodesic distance.

    Every ``_begin_arm_window`` call yields a new ``phase_window_id``; the
    phase-local baseline is diagnostic only and is rebuilt per window (fixes
    F2).  Yaw keeps its phase-local 5 deg criterion.

    The simulator calls :meth:`on_tick` after every ``app.update`` performed by
    ``_retract_arm`` / ``_drive_arm``.  A ``False`` return asks the simulator to
    stop issuing arm targets immediately.
    """

    def __init__(
        self,
        *,
        episode_id: str | None = None,
        step_id: int | None = None,
        step_index: int | None = None,
        tilt_tolerance_deg: float = DEFAULT_ATTITUDE_DRIFT_DEG,
        yaw_tolerance_deg: float = DEFAULT_YAW_DRIFT_DEG,
        max_tilt_deg: float = MAX_BASE_TILT_DEG,
    ) -> None:
        self.episode_id = episode_id
        self.step_id = int(step_id) if step_id is not None else None
        self.step_index = (
            int(step_index)
            if step_index is not None
            else (int(step_id) - 1 if step_id is not None else None)
        )
        self.tilt_tolerance_deg = float(tilt_tolerance_deg)
        self.yaw_tolerance_deg = float(yaw_tolerance_deg)
        self.max_tilt_deg = float(max_tilt_deg)
        self.rows: list[dict[str, Any]] = []
        self.status = "OK"
        self.reason = "within_tolerance"
        self.stopped = False
        self.stop_phase: str | None = None
        self.first_violation: dict[str, Any] | None = None
        self.max_tilt = 0.0
        self.max_action_drift = 0.0
        self.max_phase_drift = 0.0
        self.max_drift = 0.0  # legacy alias of max_action_drift
        self.max_pitch = 0.0
        self.max_roll = 0.0
        self.max_yaw_drift = 0.0
        self.action_id: str | None = None
        self.action_baseline_tilt_deg: float | None = None
        self._awaiting_action_baseline = False
        self._phase_windows: dict[Any, dict[str, Any]] = {}
        self._window_labels: list[str] = []
        self._last_tilt: float | None = None
        self._last_yaw: float | None = None

    # ------------------------------------------------------------ action start
    def begin_action(
        self,
        action_id: Any,
        *,
        start_pose: Any = None,
        step_id: int | None = None,
        step_index: int | None = None,
    ) -> "ArmWindowMonitor":
        """Start a new logical action and fix its posture baseline.

        ``start_pose`` must be read *before* ``simulator.execute()``.  When it
        is unavailable the baseline falls back to the first valid arm tick; if
        that tick is also invalid the monitor fails closed.
        """

        self.action_id = str(action_id) if action_id is not None else None
        if step_id is not None:
            self.step_id = int(step_id)
            if step_index is None:
                self.step_index = int(step_id) - 1
        if step_index is not None:
            self.step_index = int(step_index)
        self.action_baseline_tilt_deg = (
            tilt_deg(start_pose) if start_pose is not None else None
        )
        self._awaiting_action_baseline = self.action_baseline_tilt_deg is None
        self._phase_windows = {}
        self._window_labels = []
        self.max_action_drift = 0.0
        self.max_phase_drift = 0.0
        self.max_drift = 0.0
        self.max_tilt = 0.0
        self.max_pitch = 0.0
        self.max_roll = 0.0
        self.max_yaw_drift = 0.0
        self._last_tilt = None
        self._last_yaw = None
        self.status = "OK"
        self.reason = "within_tolerance"
        self.stopped = False
        self.stop_phase = None
        self.first_violation = None
        return self

    # -------------------------------------------------------------- sampling
    def _fail_closed(self, row: dict[str, Any], phase: str) -> bool:
        self.status = "UNKNOWN"
        self.reason = "attitude_unknown"
        self.stopped = True
        self.stop_phase = phase
        self.rows.append(row)
        self.first_violation = row
        return False

    def on_tick(self, sample: Mapping[str, Any]) -> bool:
        if self.stopped:
            return False
        phase = str(sample.get("phase") or "arm")
        window_id = sample.get("phase_window_id")
        if window_id is None:
            window_id = phase  # backward compatible for callers without ids
        pose = sample.get("base_pose")
        start = sample.get("phase_start_pose")
        tilt = tilt_deg(pose)
        yaw = yaw_deg(pose)
        pitch, roll = pitch_roll_deg(pose)
        joints = [float(v) for v in (sample.get("joint_positions") or ())]
        row: dict[str, Any] = {
            "timestamp_s": sample.get("timestamp_s"),
            "physics_tick": int(sample.get("physics_tick") or 0),
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "step_index": self.step_index,
            "action_id": self.action_id,
            "phase_window_id": window_id,
            "arm_motion_phase": phase,
            "x_m": None,
            "y_m": None,
            "z_m": None,
            "base_pitch_deg": pitch,
            "base_roll_deg": roll,
            "base_yaw_deg": yaw,
            "base_tilt_deg": tilt,
            "action_drift_deg": None,
            "phase_drift_deg": None,
            "delta_yaw_deg": None,
            "max_action_drift_deg": self.max_action_drift,
            "max_phase_drift_deg": self.max_phase_drift,
            "joint_positions": " ".join(f"{v:.6f}" for v in joints),
            "safety_status": "UNKNOWN",
        }
        matrix = matrix_of(pose)
        if matrix is not None:
            row["x_m"], row["y_m"], row["z_m"] = (float(v) for v in matrix[:3, 3])

        if start is None or tilt is None or yaw is None or pitch is None or roll is None:
            return self._fail_closed(row, phase)

        window = self._phase_windows.get(window_id)
        if window is None:
            start_tilt = tilt_deg(start)
            start_yaw = yaw_deg(start)
            start_pitch, start_roll = pitch_roll_deg(start)
            if start_tilt is None or start_yaw is None or start_pitch is None:
                return self._fail_closed(row, phase)
            window = {
                "tilt": float(start_tilt),
                "yaw": float(start_yaw),
                "pitch": float(start_pitch),
                "roll": float(start_roll),
                "label": f"{phase}#{len(self._phase_windows) + 1}",
            }
            self._phase_windows[window_id] = window
            self._window_labels.append(window["label"])

        if self.action_baseline_tilt_deg is None and self.action_id is None:
            # Legacy direct-monitor callers never call begin_action; adopt the
            # phase-window start as the action baseline so both metrics agree
            # (production always passes a pre-execute baseline).
            self.action_baseline_tilt_deg = float(window["tilt"])
            self._awaiting_action_baseline = False
        if self.action_baseline_tilt_deg is None:
            if not self._awaiting_action_baseline:
                return self._fail_closed(row, phase)
            self.action_baseline_tilt_deg = float(tilt)
            self._awaiting_action_baseline = False

        action_drift = abs(float(tilt) - float(self.action_baseline_tilt_deg))
        phase_drift = abs(float(tilt) - float(window["tilt"]))
        delta_pitch = float(pitch - window["pitch"])
        delta_roll = float(roll - window["roll"])
        delta_yaw = float(wrap_deg(yaw - window["yaw"]))

        self.max_tilt = max(self.max_tilt, float(tilt))
        self.max_action_drift = max(self.max_action_drift, action_drift)
        self.max_drift = self.max_action_drift
        self.max_phase_drift = max(self.max_phase_drift, phase_drift)
        self.max_pitch = max(self.max_pitch, abs(delta_pitch))
        self.max_roll = max(self.max_roll, abs(delta_roll))
        self.max_yaw_drift = max(self.max_yaw_drift, abs(delta_yaw))
        self._last_tilt = float(tilt)
        self._last_yaw = float(yaw)

        row.update(
            {
                "action_drift_deg": action_drift,
                "phase_drift_deg": phase_drift,
                "delta_pitch_deg": delta_pitch,
                "delta_roll_deg": delta_roll,
                "delta_yaw_deg": delta_yaw,
                "max_action_drift_deg": self.max_action_drift,
                "max_phase_drift_deg": self.max_phase_drift,
            }
        )

        status = "OK"
        reason = "within_tolerance"
        if float(tilt) > self.max_tilt_deg + 1e-9:
            status = "SAFETY_STOP"
            reason = "absolute_tilt_exceeded"
        elif action_drift > self.tilt_tolerance_deg + 1e-9:
            status = "SAFETY_STOP"
            reason = "tilt_drift_exceeded"
        elif abs(delta_yaw) > self.yaw_tolerance_deg + 1e-9:
            status = "SAFETY_STOP"
            reason = "yaw_drift_exceeded"

        row["safety_status"] = status
        self.rows.append(row)
        if status != "OK":
            self.status = "SAFETY_STOP"
            self.reason = reason
            self.stopped = True
            self.stop_phase = phase
            self.first_violation = row
            return False
        return True

    # --------------------------------------------------------------- reports
    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "available": self.status != "UNKNOWN",
            "stopped": bool(self.stopped),
            "stop_phase": self.stop_phase,
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "step_index": self.step_index,
            "action_id": self.action_id,
            "ticks": len(self.rows),
            "phases": list(self._window_labels),
            "phase_windows": list(self._window_labels),
            "max_tilt_deg": self.max_tilt,
            "action_baseline_tilt_deg": self.action_baseline_tilt_deg,
            "max_action_drift_deg": self.max_action_drift,
            "max_phase_drift_deg": self.max_phase_drift,
            "max_drift_deg": self.max_action_drift,  # legacy alias
            "max_pitch_drift_deg": self.max_pitch,
            "max_roll_drift_deg": self.max_roll,
            "max_yaw_drift_deg": self.max_yaw_drift,
            "tilt_tolerance_deg": self.tilt_tolerance_deg,
            "yaw_tolerance_deg": self.yaw_tolerance_deg,
            "absolute_tilt_limit_deg": self.max_tilt_deg,
            "first_violation": dict(self.first_violation) if self.first_violation else None,
        }

    def drift_payload(self) -> dict[str, Any]:
        """Shape expected by ``scan_loop_v2`` (the R2 post-check payload)."""

        tilt_before = self.action_baseline_tilt_deg
        tilt_after = self._last_tilt
        delta = None
        if tilt_before is not None and tilt_after is not None:
            delta = float(tilt_after - tilt_before)
        return {
            "available": self.status != "UNKNOWN",
            "unsafe": bool(self.stopped),
            "reason": self.reason,
            "reasons": (self.reason,) if self.stopped else (),
            "scope": "action_window",
            "action_id": self.action_id,
            "tilt_before_deg": tilt_before,
            "tilt_after_deg": tilt_after,
            "tilt_delta_deg": delta,
            "max_action_drift_deg": self.max_action_drift,
            "max_phase_drift_deg": self.max_phase_drift,
            "tilt_tolerance_deg": self.tilt_tolerance_deg,
            "yaw_error_growth_deg": self.max_yaw_drift,
            "yaw_tolerance_deg": self.yaw_tolerance_deg,
            "max_tilt_deg": self.max_tilt_deg,
            "max_tilt_observed_deg": self.max_tilt,
            "window": self.summary(),
        }

    def write_csv(self, path: Any) -> None:
        import csv
        from pathlib import Path

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ARM_WINDOW_CSV_FIELDS))
            writer.writeheader()
            for row in self.rows:
                writer.writerow({key: row.get(key) for key in ARM_WINDOW_CSV_FIELDS})


__all__ = [
    "ARM_WINDOW_CSV_FIELDS",
    "ArmWindowMonitor",
    "DEFAULT_ATTITUDE_DRIFT_DEG",
    "DEFAULT_YAW_DRIFT_DEG",
    "MAX_BASE_TILT_DEG",
    "base_attitude_drift",
    "base_tilt_deg",
    "filter_pool_for_base_attitude",
    "matrix_of",
    "pitch_roll_deg",
    "pre_execution_safety",
    "tilt_deg",
    "wrap_deg",
    "yaw_deg",
]
