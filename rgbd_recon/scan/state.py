"""Scan state machine for the M2-A.2 interactive GUI scanner.

Pure Python: no Isaac Sim, USD or ``omni`` imports, so the transition logic is
unit-testable on any interpreter.  ``scripts/run_s3_scan_gui.py`` owns the
robot, the camera and the file output; this module only decides which phase
changes are legal and records the telemetry the control panel displays.

Phase flow::

    IDLE -> INITIALIZING -> MOVING_TO_VIEWPOINT -> WAITING_FOR_STABILITY
         -> CAPTURING_RGBD -> GENERATING_LOCAL_CLOUD -> TRANSFORMING_TO_WORLD
         -> UPDATING_POINTCLOUD
         -> MOVING_TO_NEXT_VIEWPOINT -> ... next view ...
         -> FINALIZING -> COMPLETED

``PAUSED`` is reachable from the two moving phases and from
``WAITING_FOR_STABILITY``; resuming returns to the phase it was entered from.
``STOPPED`` and ``ERROR`` are terminal, ``COMPLETED`` is a successful end, and
a new ``start()`` or ``reset()`` returns any terminal machine to a usable one.
"""

from __future__ import annotations

import time
from enum import Enum


class ScanState(str, Enum):
    """Every phase the GUI scanner can report."""

    IDLE = "IDLE"
    INITIALIZING = "INITIALIZING"
    MOVING_TO_VIEWPOINT = "MOVING_TO_VIEWPOINT"
    WAITING_FOR_STABILITY = "WAITING_FOR_STABILITY"
    CAPTURING_RGBD = "CAPTURING_RGBD"
    GENERATING_LOCAL_CLOUD = "GENERATING_LOCAL_CLOUD"
    TRANSFORMING_TO_WORLD = "TRANSFORMING_TO_WORLD"
    UPDATING_POINTCLOUD = "UPDATING_POINTCLOUD"
    MOVING_TO_NEXT_VIEWPOINT = "MOVING_TO_NEXT_VIEWPOINT"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


TERMINAL_STATES = frozenset({ScanState.COMPLETED, ScanState.STOPPED, ScanState.ERROR})
MOVING_STATES = frozenset({ScanState.MOVING_TO_VIEWPOINT, ScanState.MOVING_TO_NEXT_VIEWPOINT})
PAUSABLE_STATES = frozenset(
    {
        ScanState.MOVING_TO_VIEWPOINT,
        ScanState.MOVING_TO_NEXT_VIEWPOINT,
        ScanState.WAITING_FOR_STABILITY,
    }
)
#: Phases that run inside a single ``tick()`` after the arm has settled; the
#: progress bar counts the current view as nearly done once it reaches them.
_PIPELINE_STATES = frozenset(
    {
        ScanState.WAITING_FOR_STABILITY,
        ScanState.CAPTURING_RGBD,
        ScanState.GENERATING_LOCAL_CLOUD,
        ScanState.TRANSFORMING_TO_WORLD,
        ScanState.UPDATING_POINTCLOUD,
    }
)

_ALLOWED: dict[ScanState, frozenset[ScanState]] = {
    ScanState.IDLE: frozenset({ScanState.INITIALIZING}),
    ScanState.INITIALIZING: frozenset({ScanState.MOVING_TO_VIEWPOINT, ScanState.STOPPED, ScanState.ERROR}),
    ScanState.MOVING_TO_VIEWPOINT: frozenset(
        {ScanState.WAITING_FOR_STABILITY, ScanState.PAUSED, ScanState.STOPPED, ScanState.ERROR}
    ),
    ScanState.MOVING_TO_NEXT_VIEWPOINT: frozenset(
        {ScanState.WAITING_FOR_STABILITY, ScanState.PAUSED, ScanState.STOPPED, ScanState.ERROR}
    ),
    ScanState.WAITING_FOR_STABILITY: frozenset(
        {ScanState.CAPTURING_RGBD, ScanState.PAUSED, ScanState.STOPPED, ScanState.ERROR}
    ),
    ScanState.CAPTURING_RGBD: frozenset({ScanState.GENERATING_LOCAL_CLOUD, ScanState.STOPPED, ScanState.ERROR}),
    ScanState.GENERATING_LOCAL_CLOUD: frozenset({ScanState.TRANSFORMING_TO_WORLD, ScanState.STOPPED, ScanState.ERROR}),
    ScanState.TRANSFORMING_TO_WORLD: frozenset({ScanState.UPDATING_POINTCLOUD, ScanState.STOPPED, ScanState.ERROR}),
    ScanState.UPDATING_POINTCLOUD: frozenset(
        {ScanState.MOVING_TO_NEXT_VIEWPOINT, ScanState.FINALIZING, ScanState.STOPPED, ScanState.ERROR}
    ),
    ScanState.PAUSED: frozenset(
        {
            ScanState.MOVING_TO_VIEWPOINT,
            ScanState.MOVING_TO_NEXT_VIEWPOINT,
            ScanState.WAITING_FOR_STABILITY,
            ScanState.STOPPED,
            ScanState.ERROR,
        }
    ),
    ScanState.FINALIZING: frozenset({ScanState.COMPLETED, ScanState.STOPPED, ScanState.ERROR}),
    ScanState.COMPLETED: frozenset({ScanState.INITIALIZING, ScanState.IDLE}),
    ScanState.STOPPED: frozenset({ScanState.INITIALIZING, ScanState.IDLE}),
    ScanState.ERROR: frozenset({ScanState.INITIALIZING, ScanState.IDLE}),
}


class InvalidTransition(RuntimeError):
    """Raised when a phase change is not in the transition table."""

    def __init__(self, current: ScanState, target: ScanState) -> None:
        super().__init__(f"illegal scan transition {current.value} -> {target.value}")
        self.current = current
        self.target = target


class ScanStateMachine:
    """Transition table + telemetry for one GUI scanning session.

    All mutating methods are cheap and non-blocking; the runner calls them from
    its per-frame tick.  Illegal transitions raise :class:`InvalidTransition`
    instead of quietly desynchronising the panel from the robot.
    """

    def __init__(self, total_views: int, *, history_limit: int = 256) -> None:
        total_views = int(total_views)
        if total_views <= 0:
            raise ValueError(f"total_views must be positive, got {total_views}")
        if history_limit < 8:
            raise ValueError(f"history_limit must be >= 8, got {history_limit}")

        self._total_views = total_views
        self._history_limit = int(history_limit)
        self._state = ScanState.IDLE
        self._resume_state: ScanState | None = None
        self._view_index = 0
        self._view_id: str | None = None
        self._completed_views = 0
        self._local_points = 0
        self._cumulative_points = 0
        self._motion_progress = 0.0
        self._joint_positions: tuple[float, ...] = ()
        self._fk_translation: tuple[float, float, float] | None = None
        self._fk_rotation: tuple[tuple[float, float, float], ...] | None = None
        self._detail = "idle"
        self._error: str | None = None
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._state_entered_at = time.time()
        now = time.time()
        self._history: list[dict] = [
            {"at_unix_s": now, "from": None, "to": ScanState.IDLE.value, "note": "created"}
        ]

    # ------------------------------------------------------------------ queries

    @property
    def state(self) -> ScanState:
        return self._state

    @property
    def total_views(self) -> int:
        return self._total_views

    @property
    def view_index(self) -> int:
        """0-based index of the view the machine is working on."""
        return min(self._view_index, self._total_views - 1)

    @property
    def view_id(self) -> str | None:
        return self._view_id

    @property
    def completed_views(self) -> int:
        return self._completed_views

    @property
    def is_terminal(self) -> bool:
        return self._state in TERMINAL_STATES

    @property
    def is_active(self) -> bool:
        return self._state not in TERMINAL_STATES and self._state not in (ScanState.IDLE, ScanState.PAUSED)

    @property
    def can_start(self) -> bool:
        return self._state in (
            ScanState.IDLE,
            ScanState.COMPLETED,
            ScanState.STOPPED,
            ScanState.ERROR,
        )

    @property
    def can_pause(self) -> bool:
        return self._state in PAUSABLE_STATES

    @property
    def can_resume(self) -> bool:
        return self._state is ScanState.PAUSED

    @property
    def can_stop(self) -> bool:
        return self._state not in TERMINAL_STATES and self._state is not ScanState.IDLE

    @property
    def progress(self) -> float:
        """0..1 over all planned views, including the current one's motion."""
        if self._total_views <= 0:
            return 0.0
        if self._state is ScanState.COMPLETED:
            return 1.0
        # PAUSED reports the progress of the phase it will resume into, so the
        # bar does not visibly retreat while the arm is held still.
        phase = self._resume_state if self._state is ScanState.PAUSED else self._state
        if phase in MOVING_STATES:
            within = min(1.0, max(0.0, self._motion_progress))
        elif phase in _PIPELINE_STATES:
            within = 1.0
        else:
            within = 0.0
        return min(1.0, (self._completed_views + within) / self._total_views)

    def snapshot(self) -> dict:
        """Flat, JSON-safe record for the panel and the final sequence file."""
        return {
            "state": self._state.value,
            "progress": round(self.progress, 4),
            "view_index": self.view_index,
            "view_number": self.view_index + 1,
            "view_id": self._view_id,
            "total_views": self._total_views,
            "completed_views": self._completed_views,
            "local_points": self._local_points,
            "cumulative_points": self._cumulative_points,
            "motion_progress": round(float(self._motion_progress), 4),
            "joint_positions_rad": [float(value) for value in self._joint_positions],
            "fk_camera_translation_m": (
                None if self._fk_translation is None else [float(v) for v in self._fk_translation]
            ),
            "fk_camera_rotation": (
                None if self._fk_rotation is None else [[float(v) for v in row] for row in self._fk_rotation]
            ),
            "detail": self._detail,
            "error": self._error,
            "started_at_unix_s": self._started_at,
            "finished_at_unix_s": self._finished_at,
            "state_age_s": max(0.0, time.time() - self._state_entered_at),
        }

    def history(self) -> list[dict]:
        return [dict(entry) for entry in self._history]

    # ------------------------------------------------------------------ operator controls

    def start(self) -> bool:
        """Begin (or restart) a scan; returns False when a scan is already live."""
        if not self.can_start:
            return False
        self._reset_counters()
        self._error = None
        self._started_at = time.time()
        self._finished_at = None
        self._transition(ScanState.INITIALIZING, "start")
        self._detail = "planning viewpoints"
        return True

    def pause(self) -> bool:
        """Freeze motion.  Only accepted while moving or waiting to settle."""
        if not self.can_pause:
            return False
        self._resume_state = self._state
        self._transition(ScanState.PAUSED, "pause")
        self._detail = "paused"
        return True

    def resume(self) -> bool:
        if not self.can_resume or self._resume_state is None:
            return False
        target = self._resume_state
        self._resume_state = None
        self._transition(target, "resume")
        self._detail = "resumed"
        return True

    def stop(self, note: str = "stop") -> bool:
        """Enter STOPPED; the runner is responsible for holding the arm still."""
        if not self.can_stop:
            return False
        self._resume_state = None
        self._finished_at = time.time()
        self._transition(ScanState.STOPPED, note)
        self._detail = "stopped by operator"
        return True

    def reset(self) -> None:
        """Return to IDLE from any state, stopping first when a scan is live."""
        if self._state is ScanState.IDLE and self._error is None:
            self._reset_counters()
            return
        if self.can_stop:
            self.stop(note="reset")
        self._reset_counters()
        self._error = None
        self._finished_at = None
        self._transition(ScanState.IDLE, "reset")
        self._detail = "idle"

    def fail(self, message: str) -> None:
        if self._state is ScanState.ERROR:
            return
        self._error = str(message)
        self._finished_at = time.time()
        self._transition(ScanState.ERROR, "error")
        self._detail = str(message)

    # ------------------------------------------------------------------ runner transitions

    def planning_done(self) -> None:
        """IK plan for every view is ready; approach the first viewpoint."""
        self._view_index = 0
        self._transition(ScanState.MOVING_TO_VIEWPOINT, "planning done")

    def settled(self) -> None:
        """Joint interpolation finished; hand over to the stability check."""
        self._transition(ScanState.WAITING_FOR_STABILITY, "motion finished")
        self._motion_progress = 1.0

    def stable(self) -> None:
        self._transition(ScanState.CAPTURING_RGBD, "arm stable")

    def captured(self) -> None:
        self._transition(ScanState.GENERATING_LOCAL_CLOUD, "rgbd captured")

    def local_cloud_ready(self) -> None:
        self._transition(ScanState.TRANSFORMING_TO_WORLD, "camera cloud built")

    def world_cloud_ready(self) -> None:
        self._transition(ScanState.UPDATING_POINTCLOUD, "world cloud built")

    def view_done(self, *, local_points: int, cumulative_points: int) -> ScanState:
        """Record a finished view and return the phase that follows it."""
        local_points = int(local_points)
        cumulative_points = int(cumulative_points)
        if local_points < 0 or cumulative_points < local_points:
            raise ValueError(
                f"invalid point counts local={local_points} cumulative={cumulative_points}"
            )
        self._local_points = local_points
        self._cumulative_points = cumulative_points
        self._completed_views += 1
        if self._completed_views >= self._total_views:
            target = ScanState.FINALIZING
        else:
            target = ScanState.MOVING_TO_NEXT_VIEWPOINT
            self._view_index = self._completed_views
        self._motion_progress = 0.0
        self._transition(target, f"view {self._completed_views} done")
        self._detail = f"{self._completed_views}/{self._total_views} views captured"
        return target

    def scan_done(self) -> None:
        self._transition(ScanState.COMPLETED, "sequence written")
        self._finished_at = time.time()
        self._detail = "completed"
        self._motion_progress = 1.0

    # ------------------------------------------------------------------ telemetry

    def set_view(self, index: int, view_id: str) -> None:
        if not 0 <= int(index) < self._total_views:
            raise ValueError(f"view index {index} outside 0..{self._total_views - 1}")
        self._view_index = int(index)
        self._view_id = str(view_id)

    def set_detail(self, text: str) -> None:
        self._detail = str(text)

    def set_motion_progress(self, alpha: float) -> None:
        self._motion_progress = min(1.0, max(0.0, float(alpha)))

    def set_telemetry(self, *, joint_positions, fk_translation=None, fk_rotation=None) -> None:
        self._joint_positions = tuple(float(value) for value in joint_positions)
        if fk_translation is not None:
            self._fk_translation = tuple(float(value) for value in fk_translation)
        if fk_rotation is not None:
            self._fk_rotation = tuple(tuple(float(value) for value in row) for row in fk_rotation)

    def set_local_counts(self, *, local_points: int, cumulative_points: int) -> None:
        self._local_points = int(local_points)
        self._cumulative_points = int(cumulative_points)

    # ------------------------------------------------------------------ internals

    def _reset_counters(self) -> None:
        self._view_index = 0
        self._view_id = None
        self._completed_views = 0
        self._local_points = 0
        self._cumulative_points = 0
        self._motion_progress = 0.0
        self._joint_positions = ()
        self._fk_translation = None
        self._fk_rotation = None
        self._resume_state = None

    def _transition(self, target: ScanState, note: str) -> None:
        allowed = _ALLOWED[self._state]
        if target not in allowed:
            raise InvalidTransition(self._state, target)
        previous = self._state
        self._state = target
        self._state_entered_at = time.time()
        self._history.append(
            {
                "at_unix_s": self._state_entered_at,
                "from": previous.value,
                "to": target.value,
                "note": str(note),
            }
        )
        if len(self._history) > self._history_limit:
            del self._history[: len(self._history) - self._history_limit]
