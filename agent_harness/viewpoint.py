"""Global-viewpoint *contract* for M3-1, backed by the existing local NBV pool.

M3-1 deliberately does **not** implement a new global planner.  This module
wraps the candidates that the M2-B stack already generates
(``m2b.nbv.view_pool.generate_view_pool`` / ``m2b.nbv.candidates``) into
:class:`~agent_harness.contracts.CandidateView` records tagged with
``source="legacy_local_pool"``.  No scoring, clustering or feasibility logic is
re-implemented here: with no planner configured the provider returns an empty
tuple and records the reason, rather than fabricating candidates.

Two other jobs live here:

* :func:`view_decision_from_wire` — the **only** place where the
  language-model-friendly ``orientation_xyzw`` wire order is converted into the
  project's ``wxyz`` convention.  Everything downstream stays ``wxyz``.
* :func:`validate_view_decision` / :meth:`LegacyPoolViewpointProvider.validate_candidate`
  — checks that turn a promised view into a report; they never execute motion
  and never read ground truth.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Mapping, Sequence

import numpy as np

from rgbd_recon.transforms import (
    CAMERA_OPTICAL_FRAME,
    WORLD_FRAME,
    Transform,
    matrix_from_quaternion_wxyz,
)

from .contracts import (
    CandidateView,
    DecisionAction,
    DecisionSource,
    EpisodeStatus,
    ValidationReport,
    ViewDecision,
)

LEGACY_POOL_SOURCE = "legacy_local_pool"
_POSE_ORTHO_ATOL = 1e-6


class LegacyPoolViewpointProvider:
    """Adapter from the legacy local NBV pool to the global-viewpoint contract.

    ``planner`` is duck-typed: either a callable that takes the current target
    map (``planner(target_map)``) or an object exposing
    ``generate_candidates(target_map)``.  It is expected to be the existing
    ``m2b.nbv`` generator (optionally bound with a config); this class never
    scores or filters what it returns.
    """

    def __init__(self, *, target_env=None, planner=None) -> None:
        self._target_env = target_env
        self._planner = planner
        self._last_reason: str | None = None
        self._last_skipped: tuple[str, ...] = ()

    # ------------------------------------------------------------ generation
    def generate_candidates(self, belief_map, task_spec) -> tuple[CandidateView, ...]:
        """Wrap the legacy pool for the current map; empty when no planner is wired."""
        self._last_reason = None
        self._last_skipped = ()
        if self._planner is None:
            self._last_reason = "no_planner_configured"
            return ()

        target_map = _resolve_target_map(belief_map, self._target_env)
        if target_map is None:
            self._last_reason = "no_target_map_available"
            return ()

        try:
            raw = _invoke_planner(self._planner, target_map, task_spec)
            candidates, skipped = _wrap_candidates(_as_sequence(raw))
        except Exception as exc:  # noqa: BLE001 - the provider reports, it does not crash
            self._last_reason = f"planner_failed: {type(exc).__name__}: {exc}"
            return ()

        self._last_skipped = tuple(skipped)
        if not candidates:
            self._last_reason = "planner_returned_zero_candidates"
            return ()
        return tuple(candidates)

    def validate_candidate(self, candidate, robot_state) -> ValidationReport:
        """Check one candidate's pose/frames/standoff, plus optional reach radius."""
        checks: dict[str, bool] = {}
        issues: list[str] = []

        candidate_id = getattr(candidate, "candidate_id", None)
        checks["candidate_id_present"] = isinstance(candidate_id, str) and bool(candidate_id.strip())
        if not checks["candidate_id_present"]:
            issues.append("candidate has no usable candidate_id")

        pose = getattr(candidate, "camera_pose", None)
        checks["pose_present"] = pose is not None
        if pose is None:
            issues.append("candidate has no camera_pose")
            return ValidationReport(False, checks, tuple(issues))

        arrays = _pose_arrays(pose)
        checks["pose_finite"] = arrays is not None
        if arrays is None:
            issues.append("camera_pose is not a 3x3 rotation + 3-vector translation")
            return ValidationReport(False, checks, tuple(issues))
        rotation, translation = arrays
        finite = bool(np.all(np.isfinite(rotation)) and np.all(np.isfinite(translation)))
        checks["pose_finite"] = finite
        if not finite:
            issues.append("camera_pose contains non-finite values")
            return ValidationReport(False, checks, tuple(issues))

        checks["rotation_orthonormal"] = bool(
            np.allclose(rotation @ rotation.T, np.eye(3), atol=_POSE_ORTHO_ATOL)
            and math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=_POSE_ORTHO_ATOL)
        )
        if not checks["rotation_orthonormal"]:
            issues.append("camera_pose rotation is not a proper rotation")

        from_frame = getattr(pose, "from_frame", None)
        to_frame = getattr(pose, "to_frame", None)
        checks["pose_frames"] = from_frame == CAMERA_OPTICAL_FRAME and to_frame == WORLD_FRAME
        if not checks["pose_frames"]:
            issues.append(
                f"camera_pose must map {CAMERA_OPTICAL_FRAME} -> {WORLD_FRAME}, got {from_frame} -> {to_frame}"
            )

        standoff = getattr(candidate, "standoff_m", None)
        if standoff is None:
            checks["standoff_non_negative"] = True
        else:
            try:
                standoff_value = float(standoff)
            except (TypeError, ValueError):
                standoff_value = float("nan")
            checks["standoff_non_negative"] = bool(math.isfinite(standoff_value) and standoff_value >= 0.0)
            if not checks["standoff_non_negative"]:
                issues.append(f"standoff_m must be finite and >= 0, got {standoff!r}")

        reach = getattr(robot_state, "reach_radius_m", None) if robot_state is not None else None
        if reach is not None:
            base_pose = getattr(robot_state, "base_pose", robot_state)
            base_translation = _pose_translation(base_pose)
            if base_translation is None:
                checks["within_reach_radius"] = False
                issues.append("robot_state provides reach_radius_m but no base translation")
            else:
                distance = float(np.linalg.norm(translation - base_translation))
                checks["within_reach_radius"] = bool(distance <= float(reach))
                if not checks["within_reach_radius"]:
                    issues.append(f"candidate is {distance:.3f} m from the base, reach_radius_m is {float(reach):.3f}")

        ok = all(checks.values()) and not issues
        return ValidationReport(ok, checks, tuple(issues))

    def get_candidate_summary(self, candidates: Sequence[CandidateView]) -> dict[str, Any]:
        """Aggregate counts and the reason the last generation was empty."""
        items = list(candidates or ())
        sources = sorted({str(candidate.source) for candidate in items})
        standoffs = [
            float(candidate.standoff_m)
            for candidate in items
            if candidate.standoff_m is not None and math.isfinite(float(candidate.standoff_m))
        ]
        return {
            "count": len(items),
            "sources": sources,
            "source": sources[0] if len(sources) == 1 else None,
            "feasible_count": sum(1 for candidate in items if candidate.feasible is True),
            "infeasible_count": sum(1 for candidate in items if candidate.feasible is False),
            "unknown_feasibility_count": sum(1 for candidate in items if candidate.feasible is None),
            "scored_count": sum(1 for candidate in items if candidate.score is not None),
            "standoff_m": (
                None
                if not standoffs
                else {"min": float(min(standoffs)), "max": float(max(standoffs)), "mean": float(sum(standoffs) / len(standoffs))}
            ),
            "skipped": list(self._last_skipped),
            "reason": None if items else (self._last_reason or "no_candidates_generated"),
        }


# --------------------------------------------------------------------- wire


def view_decision_from_wire(payload: Mapping[str, Any]) -> ViewDecision:
    """Parse the agent wire payload; the single xyzw -> wxyz conversion point.

    Required: ``decision_id``, ``action``, ``map_version_used``.  A pose, when
    present, is ``{"position_m": [x, y, z], "orientation_xyzw": [x, y, z, w],
    "from_frame"?: str, "to_frame"?: str}`` where the frames default to
    ``camera_optical`` -> ``world``.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("wire payload must be a mapping")

    decision_id = payload.get("decision_id")
    if not isinstance(decision_id, str) or not decision_id.strip():
        raise ValueError("decision_id must be a non-empty string")

    raw_action = payload.get("action")
    if raw_action is None:
        raise ValueError("action is required")
    try:
        action = DecisionAction(str(raw_action).strip().upper())
    except ValueError as exc:
        raise ValueError(f"unknown decision action: {raw_action!r}") from exc

    raw_source = payload.get("source", DecisionSource.EXTERNAL_AGENT.value)
    try:
        source = DecisionSource(str(raw_source).strip().upper())
    except ValueError as exc:
        raise ValueError(f"unknown decision source: {raw_source!r}") from exc

    target_region = payload.get("target_region")
    if target_region is not None and not isinstance(target_region, str):
        raise ValueError("target_region must be a string or null")

    map_version_used = payload.get("map_version_used")
    if isinstance(map_version_used, bool) or not isinstance(map_version_used, int) or map_version_used < 0:
        raise ValueError("map_version_used must be a non-negative integer")

    raw_pose = payload.get("target_camera_pose")
    target_camera_pose = None if raw_pose is None else _transform_from_wire_pose(raw_pose)

    return ViewDecision(
        decision_id=decision_id,
        action=action,
        target_region=target_region,
        target_camera_pose=target_camera_pose,
        map_version_used=int(map_version_used),
        rationale=str(payload.get("rationale", "") or ""),
        source=source,
        raw=dict(payload),
    )


def validate_view_decision(
    decision: ViewDecision,
    *,
    belief_map=None,
    agent_state=None,
) -> ValidationReport:
    """Check a decision against the live map/state; never executes it."""
    checks: dict[str, bool] = {}
    issues: list[str] = []

    checks["decision_id_present"] = isinstance(decision.decision_id, str) and bool(decision.decision_id.strip())
    if not checks["decision_id_present"]:
        issues.append("decision has no decision_id")

    checks["action_known"] = isinstance(decision.action, DecisionAction)
    if not checks["action_known"]:
        issues.append(f"unknown decision action: {decision.action!r}")
        return ValidationReport(False, checks, tuple(issues))
    action = decision.action

    pose = decision.target_camera_pose
    if action is DecisionAction.CONTINUE:
        checks["pose_present"] = pose is not None
        if pose is None:
            issues.append("CONTINUE requires target_camera_pose")
    if action is DecisionAction.REOBSERVE:
        checks["region_present_for_reobserve"] = bool(decision.target_region)
        if not checks["region_present_for_reobserve"]:
            issues.append("REOBSERVE requires target_region")

    if pose is not None:
        arrays = _pose_arrays(pose)
        checks["pose_finite"] = arrays is not None and bool(
            np.all(np.isfinite(arrays[0])) and np.all(np.isfinite(arrays[1]))
        )
        if not checks["pose_finite"]:
            issues.append("target_camera_pose contains non-finite values")
        from_frame = getattr(pose, "from_frame", None)
        to_frame = getattr(pose, "to_frame", None)
        checks["pose_frames"] = from_frame == CAMERA_OPTICAL_FRAME and to_frame == WORLD_FRAME
        if not checks["pose_frames"]:
            issues.append(
                f"target_camera_pose must map {CAMERA_OPTICAL_FRAME} -> {WORLD_FRAME}, "
                f"got {from_frame} -> {to_frame}"
            )

    if belief_map is not None:
        current_version = getattr(belief_map, "map_version", None)
        if current_version is not None:
            checks["map_version_current"] = int(decision.map_version_used) == int(current_version)
            if not checks["map_version_current"]:
                issues.append(
                    f"stale map_version_used {int(decision.map_version_used)} != current {int(current_version)}"
                )
        if decision.target_region is not None and callable(getattr(belief_map, "get_region_summaries", None)):
            known = {region.region_id for region in belief_map.get_region_summaries()}
            checks["region_exists"] = decision.target_region in known
            if not checks["region_exists"]:
                issues.append(f"unknown target_region: {decision.target_region!r}")

    if agent_state is not None:
        status = getattr(agent_state, "episode_status", None)
        if status is not None:
            value = str(getattr(status, "value", status))
            checks["episode_running"] = value == EpisodeStatus.RUNNING.value
            if not checks["episode_running"]:
                issues.append(f"episode is not RUNNING (status={value})")

    ok = all(checks.values()) and not issues
    return ValidationReport(ok, checks, tuple(issues))


# ------------------------------------------------------------------ helpers


def _resolve_target_map(belief_map, target_env):
    """Best-effort target VoxelMap lookup without importing the belief module."""
    if belief_map is not None:
        direct = getattr(belief_map, "target_map", None)
        if direct is not None:
            return direct
        from_belief = _map_from_env(getattr(belief_map, "target_env", None))
        if from_belief is not None:
            return from_belief
        if callable(getattr(belief_map, "surface_points", None)):
            return belief_map
    return _map_from_env(target_env)


def _map_from_env(target_env):
    if target_env is None:
        return None
    target = getattr(target_env, "target", None)
    if target is not None:
        return target
    if callable(getattr(target_env, "surface_points", None)):
        return target_env
    return None


def _invoke_planner(planner, target_map, task_spec):
    """Call the duck-typed planner with the map, plus task_spec only if declared."""
    function = getattr(planner, "generate_candidates", None)
    if not callable(function):
        function = planner if callable(planner) else None
    if function is None:
        raise TypeError("planner must be callable or expose generate_candidates()")

    try:
        parameters = inspect.signature(function).parameters
        required = [
            parameter
            for parameter in parameters.values()
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            and parameter.default is parameter.empty
        ]
    except (TypeError, ValueError):
        required = []
    if len(required) >= 2:
        return function(target_map, task_spec)
    return function(target_map)


def _as_sequence(raw) -> tuple[Any, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(raw)
    if hasattr(raw, "camera_pose"):
        return (raw,)
    try:
        return tuple(raw)
    except TypeError as exc:
        raise TypeError(f"planner returned an unsupported object: {type(raw).__name__}") from exc


def _wrap_candidates(items: tuple[Any, ...]) -> tuple[list[CandidateView], list[str]]:
    """Duck-type planner output into CandidateView records; skip unusable items."""
    candidates: list[CandidateView] = []
    skipped: list[str] = []
    for index, item in enumerate(items):
        inner = getattr(item, "candidate", item)
        pose = getattr(inner, "camera_pose", None)
        if pose is None:
            skipped.append(f"item_{index}:missing_camera_pose")
            continue
        if not isinstance(pose, Transform):
            skipped.append(f"item_{index}:camera_pose_is_{type(pose).__name__}")
            continue

        candidate_id = getattr(inner, "candidate_id", None)
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            candidate_id = f"legacy_{index:04d}"

        candidate = CandidateView(
            candidate_id=candidate_id,
            region_id=getattr(inner, "region_id", None),
            camera_pose=pose,
            standoff_m=_standoff_m(pose, getattr(inner, "target_world", None)),
            source=LEGACY_POOL_SOURCE,
            score=_finite_or_none(getattr(item, "score", getattr(inner, "score", None))),
            feasible=_feasible_flag(item),
            rejection_reason=_rejection_reason(item),
            detail=_candidate_detail(inner),
        )
        candidates.append(candidate)
    return candidates, skipped


def _standoff_m(pose: Transform, target_world) -> float | None:
    if target_world is None:
        return None
    target = np.asarray(target_world, dtype=np.float64).reshape(-1)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        return None
    distance = float(np.linalg.norm(pose.translation - target))
    return distance if math.isfinite(distance) else None


def _feasible_flag(item) -> bool | None:
    feasibility = getattr(item, "feasibility", None)
    if feasibility is None:
        return None
    ok = getattr(feasibility, "ok", None)
    return None if ok is None else bool(ok)


def _rejection_reason(item) -> str | None:
    feasibility = getattr(item, "feasibility", None)
    if feasibility is None or getattr(feasibility, "ok", None) is not False:
        return None
    reason = getattr(feasibility, "reason", None)
    return None if reason is None else str(reason)


def _candidate_detail(inner) -> dict[str, Any]:
    metadata = getattr(inner, "metadata", None)
    target_world = getattr(inner, "target_world", None)
    target_list: list[float] | None = None
    if target_world is not None:
        target = np.asarray(target_world, dtype=np.float64).reshape(-1)
        if target.shape == (3,) and np.all(np.isfinite(target)):
            target_list = [float(value) for value in target]
    group_id = getattr(inner, "group_id", None)
    return {
        "kind": getattr(inner, "kind", None),
        "group_id": group_id if isinstance(group_id, str) else None,
        "target_world_m": target_list,
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else None,
    }


def _finite_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _pose_arrays(pose) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        rotation = np.asarray(getattr(pose, "rotation"), dtype=np.float64)
        translation = np.asarray(getattr(pose, "translation"), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if rotation.shape != (3, 3) or translation.shape != (3,):
        return None
    return rotation, translation


def _pose_translation(pose) -> np.ndarray | None:
    try:
        translation = np.asarray(getattr(pose, "translation"), dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if translation.shape != (3,) or not np.all(np.isfinite(translation)):
        return None
    return translation


def _transform_from_wire_pose(payload) -> Transform:
    """Build a camera_optical -> world Transform from ``orientation_xyzw``."""
    if isinstance(payload, Transform):
        return payload
    if not isinstance(payload, Mapping):
        raise TypeError("target_camera_pose must be a mapping")

    position = None
    for key in ("position_m", "translation_m"):
        if key in payload:
            position = payload[key]
            break
    if position is None:
        raise ValueError("target_camera_pose requires position_m or translation_m")

    orientation = None
    for key in ("orientation_xyzw", "quaternion_xyzw"):
        if key in payload:
            orientation = payload[key]
            break
    if orientation is None:
        raise ValueError("target_camera_pose requires orientation_xyzw [x, y, z, w]")

    quat_xyzw = np.asarray(orientation, dtype=np.float64).reshape(-1)
    if quat_xyzw.shape != (4,):
        raise ValueError(f"orientation_xyzw must have 4 elements, got {quat_xyzw.shape[0]}")
    if not np.all(np.isfinite(quat_xyzw)):
        raise ValueError("orientation_xyzw contains non-finite values")
    norm = float(np.linalg.norm(quat_xyzw))
    if norm < 1e-9:
        raise ValueError("orientation_xyzw has zero norm")
    quat_xyzw = quat_xyzw / norm

    # The one and only xyzw -> wxyz conversion in the harness.
    x, y, z, w = (float(value) for value in quat_xyzw)
    rotation = matrix_from_quaternion_wxyz([w, x, y, z])
    translation = np.asarray(position, dtype=np.float64).reshape(-1)
    if translation.shape != (3,):
        raise ValueError(f"position_m must have 3 elements, got {translation.shape[0]}")
    if not np.all(np.isfinite(translation)):
        raise ValueError("position_m contains non-finite values")

    return Transform(
        rotation,
        translation,
        str(payload.get("from_frame", CAMERA_OPTICAL_FRAME)),
        str(payload.get("to_frame", WORLD_FRAME)),
    )
