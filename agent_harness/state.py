"""Level-3 agent state for the M3-1 harness: counters, poses, checkpoint.

The state layer stores only *references and counters* — never pixel data and
never ground truth.  It is the object a resumed episode (or a future VLM agent)
reads to know where it is and how far it got, while Levels 1/2
(:mod:`agent_harness.memory`) hold the observations and the global map.

Counter semantics
-----------------
* ``observation_count`` is incremented exactly once per
  :meth:`AgentStateManager.record_observation` call, matching the harness
  calling it once per captured frame.
* ``valid_observation_count`` / ``invalid_observation_count`` split those calls
  by the ``valid`` flag the harness passes; they always sum to
  ``observation_count``.
* ``decision_step`` is not an independent counter: it follows the
  ``decision_step`` carried by each :class:`ObservationRecord`, which the
  harness advances before every policy call.  The stored value is the maximum
  seen, so a resumed episode never goes backwards.
* ``motion_step`` counts execution results that moved the robot.  The harness
  adds ``action_type`` to the result dict before calling
  :meth:`AgentStateManager.record_execution_result`; only
  ``MOVE_TO_VIEW`` / ``MOVE_ARM`` / ``MOVE_BASE`` / ``SCAN`` count.  A result
  without ``action_type`` falls back to counting every ``ok=True`` result, so
  callers that predate that contract keep working.

Termination mapping
-------------------
:meth:`AgentStateManager.set_episode_status_from_termination` reads the
termination code from ``terminated_reason`` / ``code`` / ``stop_reason`` /
``termination_code`` / ``reason`` (first present wins) and maps it as follows::

    STOP_BUDGET              -> EpisodeStatus.STOP_BUDGET
    STOP_LOW_GAIN            -> EpisodeStatus.STOP_NO_PROGRESS
    STOP_SATURATED           -> EpisodeStatus.STOP_NO_PROGRESS  (stop, never completion)
    STOP_NO_PROGRESS         -> EpisodeStatus.STOP_NO_PROGRESS  (gate: scanner yield collapsed)
    STOP_NO_FEASIBLE_VIEW    -> EpisodeStatus.STOP_NO_PROGRESS
    STOP_EXECUTION_FAILURE   -> EpisodeStatus.STOP_SENSOR_FAILURE
    STOP_POLICY              -> EpisodeStatus.STOP_COMPLETE
    any EpisodeStatus value  -> itself  (e.g. STOP_COMPLETE stays STOP_COMPLETE)
    anything else            -> EpisodeStatus.STOP_BLOCKED

Unmapped codes keep their raw text in the checkpoint's
``episode_status_reasons`` list so a diagnosis never loses the original code.

Checkpoint payload
------------------
:meth:`save_checkpoint` hands ``snapshot().as_dict()`` to the memory layer plus
two diagnostic keys that have no field in :class:`AgentStateSnapshot`::

    "termination":            the raw termination dict as received
    "episode_status_reasons": tuple of human-readable mapping notes

Those keys are restored by :meth:`load_checkpoint` and ignored by readers that
only know the frozen contract.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Iterable, Mapping

import numpy as np

from rgbd_recon.transforms import Transform

from .contracts import AgentStateSnapshot, DecisionAction, EpisodeStatus

_TERMINATION_STATUS: dict[str, EpisodeStatus] = {
    "STOP_BUDGET": EpisodeStatus.STOP_BUDGET,
    "STOP_LOW_GAIN": EpisodeStatus.STOP_NO_PROGRESS,
    "STOP_SATURATED": EpisodeStatus.STOP_NO_PROGRESS,
    "STOP_NO_PROGRESS": EpisodeStatus.STOP_NO_PROGRESS,
    "STOP_NO_FEASIBLE_VIEW": EpisodeStatus.STOP_NO_PROGRESS,
    "STOP_EXECUTION_FAILURE": EpisodeStatus.STOP_SENSOR_FAILURE,
    "STOP_POLICY": EpisodeStatus.STOP_COMPLETE,
}

_TERMINATION_CODE_KEYS = ("terminated_reason", "code", "stop_reason", "termination_code", "reason")

_MOTION_ACTION_TYPES = frozenset({"MOVE_TO_VIEW", "MOVE_ARM", "MOVE_BASE", "SCAN"})


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _int_of(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _pose_from_dict(raw: Any) -> Transform | None:
    """Rebuild a :class:`Transform` from ``Transform.as_dict()``; ``None`` if malformed."""
    if not isinstance(raw, Mapping):
        return None
    try:
        rotation = np.asarray(raw["rotation_to_from"], dtype=np.float64)
        translation = np.asarray(raw["translation_to_from_m"], dtype=np.float64)
        return Transform(
            rotation=rotation,
            translation=translation,
            from_frame=str(raw["from_frame"]),
            to_frame=str(raw["to_frame"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _dict_or_none(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return copy.deepcopy(dict(raw))
    return None


class AgentStateManager:
    """Mutable Level-3 state with an explicit checkpoint / restore pair.

    Args:
        run_id: scan-run identifier.
        episode_id: episode this state belongs to.
        memory: optional :class:`~agent_harness.memory.PersistentMemory`; when
            given, :meth:`save_checkpoint` persists Level-3 state through it.
    """

    def __init__(self, *, run_id: str, episode_id: str, memory=None) -> None:
        self._run_id = str(run_id)
        self._episode_id = str(episode_id)
        self._memory = memory

        self._episode_status = EpisodeStatus.RUNNING
        self._completion_status = EpisodeStatus.RUNNING.value
        self._map_version = 0
        self._decision_step = 0
        self._motion_step = 0
        self._observation_count = 0
        self._valid_observation_count = 0
        self._invalid_observation_count = 0
        self._camera_pose: Transform | None = None
        self._robot_pose: Transform | None = None
        self._last_action: dict[str, Any] | None = None
        self._last_execution_result: dict[str, Any] | None = None
        self._unresolved_regions: tuple[str, ...] = ()
        self._termination: dict[str, Any] | None = None
        self._status_reasons: tuple[str, ...] = ()

    # ---------------------------------------------------------------- updates
    def record_observation(self, record, *, valid: bool) -> None:
        """Count one captured frame; ``valid`` is the harness's observation verdict."""
        self._observation_count += 1
        if bool(valid):
            self._valid_observation_count += 1
        else:
            self._invalid_observation_count += 1
        self._decision_step = max(self._decision_step, _int_of(getattr(record, "decision_step", 0)))

    def update_map_reference(self, map_version: int) -> None:
        self._map_version = int(map_version)

    def update_camera_state(self, pose) -> None:
        if pose is not None:
            self._camera_pose = pose

    def update_robot_state(self, pose) -> None:
        if pose is not None:
            self._robot_pose = pose

    def record_execution_result(self, result: dict, *, ok: bool) -> None:
        """Store the latest execution result; a successful motion is one motion step.

        ``action_type`` (added by the harness) restricts the count to actions
        that move the robot; when absent, every ``ok=True`` result counts.
        """
        payload = dict(result)
        self._last_execution_result = copy.deepcopy(payload)
        if not bool(ok):
            return
        action_type = payload.get("action_type")
        if hasattr(action_type, "value"):  # tolerate ActionType enum members
            action_type = action_type.value
        if action_type is None or str(action_type) in _MOTION_ACTION_TYPES:
            self._motion_step += 1

    def set_agent_decision(self, decision: dict) -> None:
        """Store the latest agent decision; a stop proposal stops the episode."""
        if not isinstance(decision, Mapping):
            raise TypeError("decision must be a mapping")
        self._last_action = copy.deepcopy(dict(decision))
        raw_action = self._last_action.get("action")
        action = str(getattr(raw_action, "value", raw_action))
        if action == DecisionAction.STOP_PROPOSED.value:
            self._episode_status = EpisodeStatus.STOP_PROPOSED
            self._completion_status = EpisodeStatus.STOP_PROPOSED.value

    def set_unresolved_regions(self, region_ids: Iterable[str]) -> None:
        """Replace the unresolved-region set (order preserved, duplicates dropped)."""
        ordered: dict[str, None] = {}
        for region_id in region_ids:
            ordered[str(region_id)] = None
        self._unresolved_regions = tuple(ordered)

    def set_episode_status_from_termination(self, termination: dict) -> None:
        """Map a runner termination dict onto :class:`EpisodeStatus` (see module docstring)."""
        term = dict(termination or {})
        self._termination = copy.deepcopy(term)

        code: str | None = None
        for key in _TERMINATION_CODE_KEYS:
            value = term.get(key)
            if value not in (None, ""):
                code = str(value)
                break

        reasons: list[str] = []
        if code is None:
            status = EpisodeStatus.STOP_BLOCKED
            reasons.append("termination without a recognised code")
        else:
            status = _TERMINATION_STATUS.get(code)
            if status is None:
                try:
                    status = EpisodeStatus(code)
                except ValueError:
                    status = EpisodeStatus.STOP_BLOCKED
                    reasons.append(f"unknown termination code: {code}")

        self._status_reasons = tuple(reasons)
        self._episode_status = status
        self._completion_status = status.value

    # ------------------------------------------------------------- checkpoint
    def save_checkpoint(self) -> None:
        """Persist Level-3 state when a memory instance was supplied."""
        if self._memory is None:
            return
        payload = self.snapshot().as_dict()
        payload["termination"] = copy.deepcopy(self._termination)
        payload["episode_status_reasons"] = list(self._status_reasons)
        self._memory.write_checkpoint(payload)

    def load_checkpoint(self, payload: dict) -> None:
        """Restore a checkpoint produced by :meth:`save_checkpoint`."""
        if not isinstance(payload, Mapping):
            raise TypeError("checkpoint payload must be a mapping")
        episode_id = payload.get("episode_id")
        if episode_id is not None and str(episode_id) != self._episode_id:
            raise ValueError(
                f"checkpoint belongs to episode {episode_id!r}, not {self._episode_id!r}"
            )

        try:
            self._episode_status = EpisodeStatus(str(payload.get("episode_status", EpisodeStatus.RUNNING.value)))
        except ValueError:
            self._episode_status = EpisodeStatus.RUNNING
        completion_status = payload.get("completion_status")
        self._completion_status = (
            str(completion_status) if completion_status is not None else self._episode_status.value
        )

        self._map_version = _int_of(payload.get("map_version"))
        self._decision_step = _int_of(payload.get("decision_step"))
        self._motion_step = _int_of(payload.get("motion_step"))
        self._observation_count = _int_of(payload.get("observation_count"))
        self._valid_observation_count = _int_of(payload.get("valid_observation_count"))
        self._invalid_observation_count = _int_of(payload.get("invalid_observation_count"))

        self._camera_pose = _pose_from_dict(payload.get("current_camera_pose"))
        self._robot_pose = _pose_from_dict(payload.get("current_robot_pose"))
        self._last_action = _dict_or_none(payload.get("last_action"))
        self._last_execution_result = _dict_or_none(payload.get("last_execution_result"))

        regions = payload.get("unresolved_regions") or ()
        self._unresolved_regions = tuple(str(region) for region in regions)
        self._termination = _dict_or_none(payload.get("termination"))
        self._status_reasons = tuple(str(reason) for reason in payload.get("episode_status_reasons") or ())

    # ------------------------------------------------------------------ views
    def snapshot(self) -> AgentStateSnapshot:
        """Return an immutable view of the current state (``updated_utc`` is now)."""
        return AgentStateSnapshot(
            run_id=self._run_id,
            episode_id=self._episode_id,
            episode_status=self._episode_status,
            map_version=self._map_version,
            decision_step=self._decision_step,
            motion_step=self._motion_step,
            observation_count=self._observation_count,
            valid_observation_count=self._valid_observation_count,
            invalid_observation_count=self._invalid_observation_count,
            current_camera_pose=self._camera_pose,
            current_robot_pose=self._robot_pose,
            last_action=copy.deepcopy(self._last_action),
            last_execution_result=copy.deepcopy(self._last_execution_result),
            unresolved_regions=self._unresolved_regions,
            completion_status=self._completion_status,
            updated_utc=_utc_now(),
        )

    @property
    def status_reasons(self) -> tuple[str, ...]:
        """Notes produced by the last termination mapping (raw unknown codes)."""
        return self._status_reasons
