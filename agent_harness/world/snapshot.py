"""M3-2.2 scan-state snapshot: one frozen, versioned view per decision step.

Why this module exists
----------------------
The agent (or a VLM behind it) must never read :class:`WorldState` objects,
``VoxelMap`` internals or point clouds.  It reads one *snapshot*: a JSON-able
summary that says what the target map looks like, what the evidence layer could
and could not measure, which candidates exist and whether they are feasible, and
which budget is left.  Every number in the snapshot is traceable: the
``evidence_index`` maps a deterministic evidence id to its value, unit,
availability, patch and source module, and the decision validator
(:class:`agent_harness.decisions.DecisionValidator`) only accepts
``evidence_refs`` that resolve in that index.

Top-level keys (11)
-------------------
``metadata``               identity + versions + ``snapshot_id``
``task_state``             task id, requirements, remaining budget, completed steps
``robot_state``            ``RobotSensorState.as_dict()`` verbatim (observation, not command)
``sensor_state``           artifact refs, intrinsics/extrinsics, quality, frame age
``target_map``             ``TargetLayerSnapshot.as_dict()``, patches/frontiers bounded
``environment_map``        ``EnvironmentLayerSnapshot.as_dict()`` (never merged with the target)
``reconstruction_evidence`` completeness / reliability / exploration aggregates,
                           frontier / visibility / uncertainty summaries,
                           ``evidence_index`` and ``unavailable_metrics``
``candidate_views``        ``candidate_list`` (feasible *and* rejected candidates)
``agent_history``          recent decisions/observations, failed candidates, map changes,
                           exploration progress
``attachments``            ``AttachmentRef`` list (empty unless rendering is enabled)
``notes``                  human-auditable lines (cache hit, truncation, stale versions)

Evidence id rules (deterministic; the same map version yields the same ids)
--------------------------------------------------------------------------
``{family}.{metric}.aggregate``            scene-level aggregate
``{family}.patch_{patch_id}.{metric}``     per-patch value
``frontier.{frontier_id}``                 one frontier bin (real id preserved)
``visibility.{candidate_id}.predicted_visibility``  only when a producer exists
``uncertainty.unavailable_metrics_total``  count of uncomputable metrics

Family attribution for a flat aggregate uses, in order: a ``family.`` key prefix
(``reliability.patch_count``), the metric's ``provenance`` prefix
(``completeness.score.v1``), then a small table for metrics whose provenance is
generic (``aggregate.weighted.v1``).  Anything still unresolved lands under
``reconstruction_evidence["unattributed"]`` instead of being silently dropped.

Honesty rules encoded here
--------------------------
* ``UNAVAILABLE`` metrics keep ``value=None`` and ``available=False``; no number
  is invented, and a family with no computable metric reports
  ``available=False`` plus a reason.
* ``environment_map`` never carries target surface counts and ``target_map``
  never carries obstacles: the two maps stay separate.
* No ground-truth field is read or emitted.  ``build()`` walks every key of the
  assembled payload and raises if a key contains ``ground_truth`` or ``gt_``.
* Timestamps are the only non-deterministic field; ``snapshot_id`` is
  ``snap_{decision_step:03d}_map{map_version:04d}`` so a decision can be joined
  back to the step that produced it.

Caching
-------
``target_map`` and ``environment_map`` are rebuilt only when
``(map_version, env_version, candidate ids)`` changes; a hit adds
``cache_hit=True ...`` to ``notes`` and replays the segment byte-for-byte.
Validity relies on the two version contracts (target-map and environment
content changes bump their own version); a producer that mutates a layer
without bumping its version gets a stale segment -- that is a producer bug,
not a snapshot fallback.  ``env_version`` is part of the key because the
environment layer can move while ``map_version`` and the candidate set do not
(e.g. an env-only frame the belief rejected).

Attachment renderer protocol
----------------------------
With ``attachments_enabled=True`` and an injected renderer, ``build()`` calls::

    renderer.render(snapshot_dict, world, sensor_state,
                    snapshot_id=<str>, map_version=<int>)

``snapshot_dict`` is the full payload *without* attachments, a private deep copy
(so a renderer cannot mutate the snapshot or the cached map segments), ``world``
is the ``WorldState`` and ``sensor_state`` is the segment described above (a
plain dict).  The return value is iterated as ``AttachmentRef`` objects (mappings are
accepted and coerced); every path must be relative.  A renderer that raises is
recorded as ``attachment_render_failed:...`` in ``notes`` and never breaks the
decision loop.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from ..evidence.contracts import Availability, MetricValue, ReconstructionEvidenceSnapshot
from .multires_adapter import build_multires_view
from .types import (
    EnvironmentLayerSnapshot,
    RobotSensorState,
    TargetLayerSnapshot,
    WorldState,
)

SNAPSHOT_SCHEMA_VERSION = "m3-2.2.snapshot.1"

#: Evidence families produced by the evidence layer (``agent_harness.evidence``).
EVIDENCE_FAMILIES: tuple[str, ...] = ("completeness", "reliability", "exploration")
#: Families derived here from other snapshot sources.
DERIVED_FAMILIES: tuple[str, ...] = ("frontier", "visibility", "uncertainty")
#: Keys that carry segment-level flags instead of metric summaries.
SEGMENT_FLAGS: tuple[str, ...] = ("available", "reason")
#: Substrings that must never appear in a snapshot key (ground-truth isolation).
FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = ("ground_truth", "gt_")

_SEGMENT_CACHE_LIMIT = 4

_CONFIDENCE_STATUS: Mapping[str, str] = {
    Availability.AVAILABLE.value: "nominal",
    Availability.DEGRADED.value: "degraded",
    Availability.UNAVAILABLE.value: "unknown",
}

#: Metrics whose provenance is generic (``aggregate.weighted.v1``) so the family
#: cannot be read off the string.  Merge order in ``evidence/builder.py`` is
#: completeness -> reliability -> exploration, so the bare ``patch_count`` /
#: ``surface_voxel_count`` belong to completeness and the reliability duplicates
#: arrive already prefixed (``reliability.patch_count``).
_AGGREGATE_FAMILY_BY_NAME: Mapping[str, str] = {
    "patch_count": "completeness",
    "surface_voxel_count": "completeness",
    "well_observed_patch_count": "completeness",
    "well_observed_patch_fraction": "completeness",
    "completeness_score": "completeness",
    "support_observations": "completeness",
    "direction_coverage": "completeness",
    "sampling_adequacy": "completeness",
    "sample_density": "completeness",
    "boundary_fraction": "completeness",
    "unreliable_patch_fraction": "reliability",
    "scored_patch_count": "reliability",
    "historical_observation_count": "reliability",
    "reliability_score": "reliability",
    "cross_view_depth_residual_m": "reliability",
    "point_to_plane_residual_m": "reliability",
    "depth_valid_ratio": "reliability",
    "camera_distance_m": "reliability",
    "incidence_deg": "reliability",
    "local_plane_stability_m": "reliability",
    "undone_surface_fraction": "exploration",
    "undone_fraction": "exploration",
    "unexplored_direction_fraction": "exploration",
    "unexplored_directions": "exploration",
    "surface_frontier_voxels": "exploration",
    "free_unknown_frontier_voxels": "exploration",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def segment_metrics(segment: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Metric summaries of a family segment (the ``available``/``reason`` flags excluded).

    Family segments keep their metrics at the top level so ``segment["completeness_score"]["value"]``
    works, which is why a reader that wants to iterate metrics must skip the
    two flags.  This helper is that skip.
    """

    return {
        str(key): value
        for key, value in segment.items()
        if key not in SEGMENT_FLAGS and isinstance(value, Mapping)
    }


def _jsonable(value: Any) -> Any:
    """Coerce one value into JSON-able data (dataclasses via ``as_dict``, NaN -> None)."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        return _jsonable(as_dict())
    item = getattr(value, "item", None)  # numpy scalar, without importing numpy
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:  # pragma: no cover - defensive for exotic scalars
            pass
    return str(value)


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _opt_int(value: Any) -> int | None:
    number = _opt_float(value)
    return None if number is None else int(number)


def _opt_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _str_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    return [str(item) for item in value]


def _pose(value: Any) -> list[list[float]] | None:
    """Copy a 4x4 pose into lists, or ``None`` when the pose is not a valid 4x4."""

    if value is None:
        return None
    try:
        matrix = [[float(item) for item in row] for row in value]
    except (TypeError, ValueError):
        return None
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        return None
    return matrix


def _world_point(value: Any) -> list[float] | None:
    """Copy a world point given as a 3-vector or a 4x4 pose (translation only)."""

    if value is None:
        return None
    try:
        if len(value) == 4 and all(hasattr(row, "__len__") and len(row) == 4 for row in value):
            return [float(value[0][3]), float(value[1][3]), float(value[2][3])]
        items = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    return items if len(items) == 3 else None


def _relative_ref(value: Any, *, field: str) -> str | None:
    """Validate one artifact reference: it must stay relative to the episode root."""

    if value is None:
        return None
    text = str(value)
    if not text:
        return None
    if text.startswith(("/", "\\", "~")) or (len(text) > 1 and text[1] == ":"):
        raise ValueError(f"{field} must be a relative reference, got {text!r}")
    if ".." in text.replace("\\", "/").split("/"):
        raise ValueError(f"{field} must not escape its root: {text!r}")
    return text


def _bounded(items: Any, limit: int) -> list[Any]:
    """Last ``limit`` items, JSON-able; ``None`` and strings are handled."""

    if items is None or limit <= 0:
        return []
    if isinstance(items, (str, bytes)):
        items = [items]
    sequence = list(items)
    return [_jsonable(item) for item in sequence[-int(limit):]]


def _within(value: float, valid_range: Sequence[Any] | None) -> bool:
    if not valid_range:
        return True
    bounds = list(valid_range) + [None, None]
    lo, hi = bounds[0], bounds[1]
    if lo is not None and value < float(lo) - 1e-12:
        return False
    if hi is not None and value > float(hi) + 1e-12:
        return False
    return True


def find_forbidden_keys(payload: Any, prefix: str = "") -> list[str]:
    """Paths whose *key* mentions ground truth (the snapshot must contain none)."""

    hits: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            text = str(key)
            path = f"{prefix}.{text}" if prefix else text
            lowered = text.lower()
            if any(bad in lowered for bad in FORBIDDEN_KEY_SUBSTRINGS):
                hits.append(path)
            hits.extend(find_forbidden_keys(value, path))
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            hits.extend(find_forbidden_keys(value, f"{prefix}[{index}]"))
    return hits


def _split_family(name: str) -> tuple[str, str]:
    """Split ``reliability.patch_count`` into ``("reliability", "patch_count")``."""

    for family in EVIDENCE_FAMILIES:
        prefix = f"{family}."
        if name.startswith(prefix):
            return family, name[len(prefix):]
    return "", name


def _family_from_provenance(metric: Any) -> str:
    head = str(getattr(metric, "provenance", "") or "").split(".", 1)[0]
    return head if head in EVIDENCE_FAMILIES else ""


def _index_record(
    *,
    evidence_id: str,
    evidence_type: str,
    family: str,
    target_patch_id: str | None,
    value: Any,
    unit: str | None,
    availability: str,
    map_version: int,
    evidence_version: int,
    source_module: str,
    valid_range: Sequence[Any] | None = None,
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """One ``evidence_index`` record; see ``reconstruction_evidence.evidence_index``."""

    number = _opt_float(value)
    available = str(availability) != Availability.UNAVAILABLE.value
    valid = available and number is not None and _within(number, valid_range)
    return {
        "evidence_id": evidence_id,
        "evidence_type": str(evidence_type),
        "family": str(family),
        "target_patch_id": None if target_patch_id is None else str(target_patch_id),
        "value": number,
        "unit": None if unit is None else str(unit),
        "valid": bool(valid),
        "available": bool(available),
        "availability": str(availability),
        "unavailable_reason": unavailable_reason,
        "map_version": int(map_version),
        "evidence_version": int(evidence_version),
        "source_module": str(source_module),
        "confidence_status": _CONFIDENCE_STATUS.get(str(availability), "unknown"),
    }


def _record_from_metric(
    *,
    evidence_id: str,
    evidence_type: str,
    family: str,
    target_patch_id: str | None,
    metric: MetricValue,
    map_version: int,
    evidence_version: int,
    source_module: str,
) -> dict[str, Any]:
    payload = metric.as_dict()
    return _index_record(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        family=family,
        target_patch_id=target_patch_id,
        value=payload.get("value"),
        unit=payload.get("unit"),
        availability=str(payload.get("availability", Availability.UNAVAILABLE.value)),
        valid_range=payload.get("valid_range"),
        unavailable_reason=payload.get("unavailable_reason"),
        map_version=map_version,
        evidence_version=evidence_version,
        source_module=source_module,
    )


def _metric_summary(metric: MetricValue, evidence_id: str) -> dict[str, Any]:
    payload = metric.as_dict()
    return {
        "value": payload.get("value"),
        "unit": payload.get("unit"),
        "availability": str(payload.get("availability", Availability.UNAVAILABLE.value)),
        "evidence_id": evidence_id,
        "unavailable_reason": payload.get("unavailable_reason"),
    }


# --------------------------------------------------------------------------- #
# snapshot / attachment types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AttachmentRef:
    """One rendered artifact attached to a snapshot (path always relative)."""

    kind: str
    path: str
    map_version: int
    evidence_version: int
    width: int | None = None
    height: int | None = None
    camera_pose_world_optical: tuple[tuple[float, ...], ...] | None = None
    timestamp_utc: str = ""

    def __post_init__(self) -> None:
        if not str(self.kind or "").strip():
            raise ValueError("attachment kind must be set")
        _relative_ref(self.path, field="attachment path")
        if int(self.map_version) < 0 or int(self.evidence_version) < 0:
            raise ValueError("attachment versions must be >= 0")
        for name in ("width", "height"):
            value = getattr(self, name)
            if value is not None and int(value) <= 0:
                raise ValueError(f"attachment {name} must be > 0 when present")
        matrix = self.camera_pose_world_optical
        if matrix is not None and (len(matrix) != 4 or any(len(row) != 4 for row in matrix)):
            raise ValueError("attachment camera_pose_world_optical must be 4x4")

    def as_dict(self) -> dict[str, Any]:
        matrix = self.camera_pose_world_optical
        return {
            "kind": self.kind,
            "path": self.path,
            "map_version": int(self.map_version),
            "evidence_version": int(self.evidence_version),
            "width": None if self.width is None else int(self.width),
            "height": None if self.height is None else int(self.height),
            "camera_pose_world_optical": (
                None if matrix is None else [[float(v) for v in row] for row in matrix]
            ),
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AttachmentRef":
        pose = payload.get("camera_pose_world_optical")
        return cls(
            kind=str(payload.get("kind", "")),
            path=str(payload.get("path", "")),
            map_version=int(payload.get("map_version", 0)),
            evidence_version=int(payload.get("evidence_version", 0)),
            width=payload.get("width"),
            height=payload.get("height"),
            camera_pose_world_optical=(
                None if pose is None else tuple(tuple(float(v) for v in row) for row in pose)
            ),
            timestamp_utc=str(payload.get("timestamp_utc", "")),
        )


@dataclass(frozen=True)
class ScanStateSnapshot:
    """The agent-facing view of one decision step; summary-only and JSON-able."""

    metadata: Mapping[str, Any]
    task_state: Mapping[str, Any]
    robot_state: Mapping[str, Any]
    sensor_state: Mapping[str, Any]
    target_map: Mapping[str, Any]
    environment_map: Mapping[str, Any]
    reconstruction_evidence: Mapping[str, Any]
    candidate_views: Mapping[str, Any]
    agent_history: Mapping[str, Any]
    attachments: tuple[AttachmentRef, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.metadata.get("snapshot_id", "") or ""):
            raise ValueError("snapshot metadata must carry a non-empty snapshot_id")

    # ---------------------------------------------------------------- access
    @property
    def snapshot_id(self) -> str:
        return str(self.metadata.get("snapshot_id", ""))

    def evidence_index(self) -> dict[str, Any]:
        """``evidence_id -> record`` mapping the decision validator resolves refs against."""

        index = self.reconstruction_evidence.get("evidence_index") or {}
        return dict(index) if isinstance(index, Mapping) else {}

    # --------------------------------------------------------- serialization
    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                "metadata": dict(self.metadata),
                "task_state": dict(self.task_state),
                "robot_state": dict(self.robot_state),
                "sensor_state": dict(self.sensor_state),
                "target_map": dict(self.target_map),
                "environment_map": dict(self.environment_map),
                "reconstruction_evidence": dict(self.reconstruction_evidence),
                "candidate_views": dict(self.candidate_views),
                "agent_history": dict(self.agent_history),
                "attachments": [item.as_dict() for item in self.attachments],
                "notes": list(self.notes),
            }
        )

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, sort_keys=True, indent=indent)

    def serialized_size_bytes(self) -> int:
        """UTF-8 size of :meth:`to_json` -- the number a prompt budget cares about."""

        return len(self.to_json().encode("utf-8"))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScanStateSnapshot":
        return cls(
            metadata=dict(payload.get("metadata") or {}),
            task_state=dict(payload.get("task_state") or {}),
            robot_state=dict(payload.get("robot_state") or {}),
            sensor_state=dict(payload.get("sensor_state") or {}),
            target_map=dict(payload.get("target_map") or {}),
            environment_map=dict(payload.get("environment_map") or {}),
            reconstruction_evidence=dict(payload.get("reconstruction_evidence") or {}),
            candidate_views=dict(payload.get("candidate_views") or {}),
            agent_history=dict(payload.get("agent_history") or {}),
            attachments=tuple(
                AttachmentRef.from_dict(item) for item in (payload.get("attachments") or ())
            ),
            notes=tuple(str(item) for item in (payload.get("notes") or ())),
        )


# --------------------------------------------------------------------------- #
# builder
# --------------------------------------------------------------------------- #


class SnapshotBuilder:
    """Assemble one :class:`ScanStateSnapshot` per decision step.

    The builder owns no simulation state: it reads a :class:`WorldState` (plus
    the optional evidence snapshot and candidate pool) and produces a bounded
    summary.  It is safe to reuse across steps; the only cross-step state is the
    two-segment cache keyed by ``(map_version, env_version, candidate ids)``.
    """

    def __init__(
        self,
        episode_id: str,
        run_id: str,
        *,
        schema_version: str = SNAPSHOT_SCHEMA_VERSION,
        max_patches: int = 24,
        max_frontiers: int = 24,
        max_candidates: int = 48,
        max_history: int = 8,
        attachments_enabled: bool = False,
        attachment_renderer: Any = None,
    ) -> None:
        self.episode_id = str(episode_id)
        self.run_id = str(run_id)
        self.schema_version = str(schema_version)
        self.max_patches = int(max_patches)
        self.max_frontiers = int(max_frontiers)
        self.max_candidates = int(max_candidates)
        self.max_history = int(max_history)
        self.attachments_enabled = bool(attachments_enabled)
        self.attachment_renderer = attachment_renderer
        for name in ("max_patches", "max_frontiers", "max_candidates", "max_history"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")
        self._segment_cache: dict[
            tuple[int, int, tuple[str, ...]],
            tuple[dict[str, Any], dict[str, Any], tuple[str, ...]],
        ] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    # ---------------------------------------------------------------- public
    def build(
        self,
        world: WorldState,
        *,
        evidence: ReconstructionEvidenceSnapshot | None = None,
        pool: Any = None,
        remaining_budget: int | None = None,
        task_id: str = "",
        task_requirements: Mapping[str, Any] | None = None,
        observation_quality: Mapping[str, Any] | None = None,
        quality: Any = None,
        reliability: Any = None,
        recent_decisions: Sequence[Any] = (),
        failed_candidates: Sequence[Any] = (),
        map_changes: Sequence[Any] = (),
        sensor_refs: Mapping[str, Any] | None = None,
        sensor_frame: Any = None,
        points_xyz: Any = None,
        env_points_xyz: Any = None,
        multires: Any = None,
        snapshot_id: str | None = None,
        versions: Mapping[str, Any] | None = None,
        parent_snapshot_id: str | None = None,
        ordinal: int | None = None,
        state_fingerprint: Mapping[str, Any] | None = None,
        region_index: Sequence[Mapping[str, Any]] | None = None,
        region_index_derivation: str = "DISABLED",
        region_unmapped_patch_count: int | None = None,
        pool_identity: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> ScanStateSnapshot:
        """Build the snapshot for ``world``.

        ``evidence`` and ``pool`` may be ``None``: the corresponding segments then
        report ``available=False`` with a reason instead of raising.  Truncation,
        cache and renderer behaviour are documented in the module docstring; the
        renderer is called as
        ``renderer.render(snapshot_dict, world, sensor_state, snapshot_id=..., map_version=...)``.
        """

        if remaining_budget is not None and int(remaining_budget) < 0:
            raise ValueError("remaining_budget must be >= 0")
        steps = int(world.decision_step)
        if steps < 0:
            raise ValueError("decision_step must be >= 0")
        map_version = int(world.map_version)
        env_version = int(world.env_version)
        notes: list[str] = []

        snapshot_id = str(snapshot_id) if snapshot_id else f"snap_{steps:03d}_map{map_version:04d}"
        evidence_version = self._evidence_version(world, evidence, map_version, notes)

        candidate_signature = _candidate_signature(pool)
        target_map, environment_map = self._map_segments(
            world, candidate_signature, map_version, env_version, notes
        )

        segments, index, unavailable = self._evidence_segments(
            evidence=evidence,
            world=world,
            map_version=map_version,
            evidence_version=evidence_version,
            notes=notes,
        )
        candidate_views = self._candidate_segment(
            pool, map_version, notes, identity=pool_identity
        )
        visibility = self._visibility_segment(
            pool=pool,
            candidates=candidate_views["candidate_list"],
            index=index,
            map_version=map_version,
            evidence_version=evidence_version,
        )
        uncertainty = self._uncertainty_segment(
            world=world,
            evidence=evidence,
            unavailable=unavailable,
            index=index,
            map_version=map_version,
            evidence_version=evidence_version,
        )
        reconstruction_evidence: dict[str, Any] = {
            "completeness": segments["completeness"],
            "reliability": segments["reliability"],
            "exploration": segments["exploration"],
            "frontier": segments["frontier"],
            "visibility": visibility,
            "uncertainty": uncertainty,
            "evidence_index": index,
            "unavailable_metrics": list(unavailable),
        }
        if "unattributed" in segments:
            reconstruction_evidence["unattributed"] = segments["unattributed"]
        reconstruction_evidence["observation_quality"] = _quality_view(quality)
        reconstruction_evidence["reliability_memory"] = _reliability_view(reliability)

        sensor_state = self._sensor_segment(world, sensor_refs, observation_quality)
        agent_history = self._history_segment(
            world=world,
            target_map=target_map,
            exploration_segment=segments["exploration"],
            sensor_refs=sensor_refs,
            recent_decisions=recent_decisions,
            failed_candidates=failed_candidates,
            map_changes=map_changes,
        )
        task_state = {
            "task_id": str(task_id or ""),
            "task_requirements": _jsonable(dict(task_requirements)) if task_requirements else {},
            "remaining_budget": None if remaining_budget is None else int(remaining_budget),
            "budget_available": remaining_budget is not None,
            "completed_steps": steps,
        }
        metadata = {
            "snapshot_id": snapshot_id,
            "schema_version": self.schema_version,
            "timestamp_utc": _utc_now(),
            "map_version": map_version,
            "env_version": env_version,
            "state_version": int(world.state_version),
            "evidence_version": evidence_version,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "decision_step": steps,
            "world_schema_version": str(world.schema_version),
            "snapshot_uid": f"{self.episode_id}:{snapshot_id}",
        }
        # Batch 2A: identity + the frozen seven-version vector.  Only present
        # when the caller supplies it, so the legacy snapshot dict is unchanged.
        if versions is not None:
            metadata["versions"] = _jsonable(dict(versions))
        if parent_snapshot_id is not None:
            metadata["parent_snapshot_id"] = str(parent_snapshot_id)
        if ordinal is not None:
            metadata["ordinal"] = int(ordinal)
        if state_fingerprint is not None:
            metadata["state_fingerprint"] = _jsonable(dict(state_fingerprint))
        # D1 P0-1: the full region table and its provenance.  Only present when
        # the caller supplies it, so legacy snapshots stay byte-identical.
        if region_index is not None:
            metadata["region_index"] = [_jsonable(dict(row)) for row in region_index]
            metadata["region_index_count"] = len(region_index)
            metadata["region_index_derivation"] = str(region_index_derivation or "UNAVAILABLE")
            metadata["region_unmapped_patch_count"] = (
                None
                if region_unmapped_patch_count is None
                else int(region_unmapped_patch_count)
            )

        payload: dict[str, Any] = {
            "metadata": metadata,
            "task_state": task_state,
            "robot_state": world.robot_sensor.as_dict(),
            "sensor_state": sensor_state,
            "target_map": target_map,
            "environment_map": environment_map,
            "reconstruction_evidence": reconstruction_evidence,
            "candidate_views": candidate_views,
            "agent_history": agent_history,
            "notes": [],
        }
        if multires is not None:
            target_map["multires"] = build_multires_view(
                multires,
                map_version=map_version,
                decision_step=steps,
            )
        leaks = find_forbidden_keys(payload)
        if leaks:
            raise ValueError("snapshot would leak ground-truth keys: " + ", ".join(leaks[:5]))

        attachments = self._render_attachments(
            payload,
            world,
            sensor_state,
            notes,
            sensor_frame,
            points_xyz=points_xyz,
            env_points_xyz=env_points_xyz,
        )
        if attachments:
            notes.append(f"attachments={len(attachments)}")
        return ScanStateSnapshot(
            metadata=metadata,
            task_state=task_state,
            robot_state=payload["robot_state"],
            sensor_state=sensor_state,
            target_map=target_map,
            environment_map=environment_map,
            reconstruction_evidence=reconstruction_evidence,
            candidate_views=candidate_views,
            agent_history=agent_history,
            attachments=tuple(attachments),
            notes=tuple(notes),
        )

    # ------------------------------------------------------------- metadata
    def _evidence_version(
        self,
        world: WorldState,
        evidence: ReconstructionEvidenceSnapshot | None,
        map_version: int,
        notes: list[str],
    ) -> int:
        if evidence is not None:
            version = int(evidence.map_version)
            if version != map_version:
                notes.append(
                    f"stale_evidence: evidence.map_version={version} but world.map_version={map_version}; "
                    "the decision is made against older evidence"
                )
            if evidence.episode_id and self.episode_id and str(evidence.episode_id) != self.episode_id:
                notes.append(
                    f"evidence_episode_mismatch: evidence.episode_id={evidence.episode_id!r} "
                    f"builder.episode_id={self.episode_id!r}"
                )
        else:
            version = map_version
            notes.append(
                f"no_evidence_snapshot: evidence_version defaulted to map_version={map_version}; "
                "reconstruction_evidence is marked unavailable"
            )
        if int(world.evidence_version) != version:
            notes.append(
                f"world.evidence_version={int(world.evidence_version)} differs from "
                f"metadata.evidence_version={version}"
            )
        if world.episode_id and self.episode_id and str(world.episode_id) != self.episode_id:
            notes.append(
                f"world.episode_id={world.episode_id!r} differs from builder.episode_id={self.episode_id!r}"
            )
        return version

    # ----------------------------------------------------------------- maps
    def _map_segments(
        self,
        world: WorldState,
        candidate_signature: tuple[str, ...],
        map_version: int,
        env_version: int,
        notes: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        key = (map_version, env_version, candidate_signature)
        cached = self._segment_cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            target_map, environment_map, cached_notes = cached
            notes.append(
                f"cache_hit=True map_version={map_version} env_version={env_version} "
                f"candidates={len(candidate_signature)}"
            )
            notes.extend(cached_notes)
            return copy.deepcopy(target_map), copy.deepcopy(environment_map)

        self.cache_misses += 1
        target_map, target_notes = self._target_segment(world.target)
        environment_map = self._environment_segment(world.environment)
        notes.append(
            f"cache_hit=False map_version={map_version} env_version={env_version} "
            f"candidates={len(candidate_signature)}"
        )
        notes.extend(target_notes)
        if len(self._segment_cache) >= _SEGMENT_CACHE_LIMIT:
            self._segment_cache.pop(next(iter(self._segment_cache)))
        self._segment_cache[key] = (
            copy.deepcopy(target_map),
            copy.deepcopy(environment_map),
            tuple(target_notes),
        )
        return target_map, environment_map

    def _target_segment(self, layer: TargetLayerSnapshot) -> tuple[dict[str, Any], list[str]]:
        segment = layer.as_dict()
        notes: list[str] = []
        patches = list(segment.get("patches") or ())
        total_patches = max(int(segment.get("patch_count") or 0), len(patches))
        truncated = bool(segment.get("patches_truncated", False))
        if len(patches) > self.max_patches:
            patches = patches[: self.max_patches]
            truncated = True
            notes.append(
                f"target_map patches truncated to {len(patches)} of {total_patches} "
                "(layer order preserved)"
            )
        segment["patches"] = patches
        segment["patch_count"] = total_patches
        segment["patches_truncated"] = truncated

        bins = list(segment.get("frontier_bins") or ())
        if len(bins) > self.max_frontiers:
            notes.append(
                f"target_map frontier_bins truncated to {self.max_frontiers} of {len(bins)}"
            )
            segment["frontier_bins"] = bins[: self.max_frontiers]
        return segment, notes

    def _environment_segment(self, layer: EnvironmentLayerSnapshot) -> dict[str, Any]:
        return layer.as_dict()

    # ------------------------------------------------------------- evidence
    def _evidence_segments(
        self,
        *,
        evidence: ReconstructionEvidenceSnapshot | None,
        world: WorldState,
        map_version: int,
        evidence_version: int,
        notes: list[str],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[str]]:
        index: dict[str, Any] = {}
        segments: dict[str, dict[str, Any]] = {}
        if evidence is None:
            for family in EVIDENCE_FAMILIES:
                segments[family] = {"available": False, "reason": "no_evidence_snapshot"}
        else:
            by_family: dict[str, dict[str, Any]] = {name: {} for name in EVIDENCE_FAMILIES}
            unattributed: dict[str, Any] = {}
            for key in sorted(evidence.aggregates):
                metric = evidence.aggregates[key]
                if not isinstance(metric, MetricValue):
                    continue
                family, short = _split_family(str(key))
                if not family:
                    family = _family_from_provenance(metric) or _AGGREGATE_FAMILY_BY_NAME.get(
                        str(key), ""
                    )
                    short = str(key)
                evidence_id = self._aggregate_evidence_id(family, short, str(key), index)
                summary = _metric_summary(metric, evidence_id)
                bucket = by_family.get(family)
                if bucket is None:
                    bucket = unattributed
                bucket[str(key)] = summary
                index[evidence_id] = _record_from_metric(
                    evidence_id=evidence_id,
                    evidence_type=short,
                    family=family or "unknown",
                    target_patch_id=None,
                    metric=metric,
                    map_version=map_version,
                    evidence_version=evidence_version,
                    source_module=f"agent_harness.evidence.{family}" if family else "unknown",
                )

            for family in EVIDENCE_FAMILIES:
                metrics = by_family[family]
                any_available = any(
                    item.get("availability") != Availability.UNAVAILABLE.value
                    for item in metrics.values()
                )
                segment: dict[str, Any] = {
                    "available": bool(any_available),
                    "reason": None if any_available else "no_available_metric_in_snapshot",
                }
                segment.update(metrics)
                segments[family] = segment
                if not any_available:
                    notes.append(
                        f"evidence family {family} has no computable metric at map_version={map_version}"
                    )
            if unattributed:
                any_available = any(
                    item.get("availability") != Availability.UNAVAILABLE.value
                    for item in unattributed.values()
                )
                segments["unattributed"] = {
                    "available": bool(any_available),
                    "reason": None if any_available else "no_available_metric_in_snapshot",
                    **unattributed,
                }

            self._patch_index_entries(
                evidence=evidence,
                index=index,
                map_version=map_version,
                evidence_version=evidence_version,
                notes=notes,
            )

        segments["frontier"] = self._frontier_segment(
            evidence=evidence,
            index=index,
            map_version=map_version,
            evidence_version=evidence_version,
        )
        unavailable = list(evidence.unavailable_metrics) if evidence is not None else []
        return segments, index, unavailable

    @staticmethod
    def _aggregate_evidence_id(
        family: str, short: str, key: str, index: Mapping[str, Any]
    ) -> str:
        candidate = f"{family}.{short}.aggregate" if family else f"unattributed.{key}.aggregate"
        if candidate not in index:
            return candidate
        candidate = f"{family}.{key}.aggregate" if family else f"unattributed.{key}.aggregate"
        suffix = 2
        while candidate in index:
            candidate = (
                f"{family}.{key}.aggregate.{suffix}" if family else f"unattributed.{key}.aggregate.{suffix}"
            )
            suffix += 1
        return candidate

    def _patch_index_entries(
        self,
        *,
        evidence: ReconstructionEvidenceSnapshot,
        index: dict[str, Any],
        map_version: int,
        evidence_version: int,
        notes: list[str],
    ) -> None:
        patches = list(evidence.patches)
        limited = patches[: self.max_patches]
        if len(patches) > len(limited):
            notes.append(
                f"evidence patch detail truncated to {len(limited)} of {len(patches)} patches "
                "for the evidence_index"
            )
        for patch in limited:
            patch_id = str(patch.patch_id)
            for family in EVIDENCE_FAMILIES:
                metrics = dict(getattr(patch, family, {}) or {})
                for name in sorted(metrics):
                    metric = metrics[name]
                    if not isinstance(metric, MetricValue):
                        continue
                    evidence_id = f"{family}.patch_{patch_id}.{name}"
                    index[evidence_id] = _record_from_metric(
                        evidence_id=evidence_id,
                        evidence_type=str(name),
                        family=family,
                        target_patch_id=patch_id,
                        metric=metric,
                        map_version=map_version,
                        evidence_version=evidence_version,
                        source_module=f"agent_harness.evidence.{family}",
                    )

    def _frontier_segment(
        self,
        *,
        evidence: ReconstructionEvidenceSnapshot | None,
        index: dict[str, Any],
        map_version: int,
        evidence_version: int,
    ) -> dict[str, Any]:
        if evidence is None:
            return {
                "available": False,
                "reason": "no_evidence_snapshot",
                "surface_frontiers": [],
                "unknown_frontiers": [],
                "bins_truncated": False,
            }
        surface_all = list(evidence.surface_frontiers)
        unknown_all = list(evidence.unknown_frontiers)
        surface = surface_all[: self.max_frontiers]
        unknown = unknown_all[: self.max_frontiers]
        return {
            "available": True,
            "reason": None,
            "surface_frontiers": [
                self._frontier_view(item, index, map_version, evidence_version) for item in surface
            ],
            "unknown_frontiers": [
                self._frontier_view(item, index, map_version, evidence_version) for item in unknown
            ],
            "surface_bin_count": len(surface),
            "unknown_bin_count": len(unknown),
            "total_surface_bins": len(surface_all),
            "total_unknown_bins": len(unknown_all),
            "bins_truncated": bool(
                len(surface_all) > len(surface) or len(unknown_all) > len(unknown)
            ),
        }

    @staticmethod
    def _frontier_view(
        item: Any,
        index: dict[str, Any],
        map_version: int,
        evidence_version: int,
    ) -> dict[str, Any]:
        payload = item.as_dict() if hasattr(item, "as_dict") else {}
        frontier_id = str(payload.get("frontier_id") or "")
        kind = str(payload.get("kind") or "")
        evidence_id = f"frontier.{frontier_id}"
        view = dict(payload)
        view["evidence_id"] = evidence_id
        index[evidence_id] = _index_record(
            evidence_id=evidence_id,
            evidence_type="surface_frontier" if kind == "surface" else "free_unknown_frontier",
            family="frontier",
            target_patch_id=None,
            value=payload.get("count"),
            unit="count",
            availability=Availability.AVAILABLE.value,
            map_version=map_version,
            evidence_version=evidence_version,
            source_module="agent_harness.evidence.exploration",
        )
        return view

    def _visibility_segment(
        self,
        *,
        pool: Any,
        candidates: Sequence[Mapping[str, Any]],
        index: dict[str, Any],
        map_version: int,
        evidence_version: int,
    ) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        raw = tuple(getattr(pool, "candidates", None) or ()) if pool is not None else ()
        for candidate in raw[: self.max_candidates]:
            metadata = getattr(candidate, "metadata", None)
            value = metadata.get("predicted_visibility") if isinstance(metadata, Mapping) else None
            number = _opt_float(value)
            if number is None:
                continue
            candidate_id = str(getattr(candidate, "candidate_id", ""))
            evidence_id = f"visibility.{candidate_id}.predicted_visibility"
            entries.append(
                {
                    "candidate_id": candidate_id,
                    "predicted_visibility": number,
                    "evidence_id": evidence_id,
                }
            )
            index[evidence_id] = _index_record(
                evidence_id=evidence_id,
                evidence_type="predicted_visibility",
                family="visibility",
                target_patch_id=None,
                value=number,
                unit="ratio",
                availability=Availability.AVAILABLE.value,
                valid_range=(0.0, 1.0),
                map_version=map_version,
                evidence_version=evidence_version,
                source_module="agent_harness.candidates",
            )
        if entries:
            return {"available": True, "reason": None, "entries": entries}
        return {
            "available": False,
            "reason": (
                "predicted_visibility is not produced by the current candidate provider "
                "(M3-2.2 has no visibility model); the snapshot does not invent one"
            ),
            "entries": [],
        }

    def _uncertainty_segment(
        self,
        *,
        world: WorldState,
        evidence: ReconstructionEvidenceSnapshot | None,
        unavailable: Sequence[str],
        index: dict[str, Any],
        map_version: int,
        evidence_version: int,
    ) -> dict[str, Any]:
        counts = {family: 0 for family in EVIDENCE_FAMILIES}
        for reference in unavailable:
            family = str(reference).split(".", 1)[0]
            if family in counts:
                counts[family] += 1
        uncertainty = dict(world.target.uncertainty or {})
        available = evidence is not None
        segment: dict[str, Any] = {
            "available": bool(available),
            "reason": None if available else "no_evidence_snapshot",
            "target_layer_uncertainty": _jsonable(uncertainty),
            "target_layer_uncertainty_available": bool(uncertainty),
            "unavailable_metrics_total": len(unavailable),
            "unavailable_counts": counts,
            "unavailable_metrics": list(unavailable),
        }
        if available:
            index["uncertainty.unavailable_metrics_total"] = _index_record(
                evidence_id="uncertainty.unavailable_metrics_total",
                evidence_type="unavailable_metrics_total",
                family="uncertainty",
                target_patch_id=None,
                value=len(unavailable),
                unit="count",
                availability=Availability.AVAILABLE.value,
                map_version=map_version,
                evidence_version=evidence_version,
                source_module="agent_harness.world.snapshot",
            )
        return segment

    # ----------------------------------------------------------- candidates
    def _candidate_segment(
        self,
        pool: Any,
        map_version: int,
        notes: list[str],
        *,
        identity: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if pool is None:
            return {
                "available": False,
                "reason": "no_candidate_pool",
                "candidate_count": 0,
                "total_candidates": 0,
                "truncated": False,
                "candidate_list": [],
            }
        raw = tuple(getattr(pool, "candidates", None) or ())
        pool_map_version = _opt_int(getattr(pool, "map_version", None))
        items = [
            self._candidate_view(
                candidate,
                pool_map_version,
                identity=None if identity is None else identity.get(str(getattr(candidate, "candidate_id", ""))),
            )
            for candidate in raw[: self.max_candidates]
        ]
        truncated = len(raw) > self.max_candidates
        if truncated:
            notes.append(
                f"candidate_list truncated to {self.max_candidates} of {len(raw)} (pool order preserved)"
            )
        return {
            "available": True,
            "reason": None,
            "candidate_count": len(items),
            "total_candidates": len(raw),
            "truncated": truncated,
            "candidate_list": items,
        }

    @staticmethod
    def _candidate_view(
        candidate: Any,
        pool_map_version: int | None,
        *,
        identity: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        feasible = getattr(candidate, "feasible", None)
        surface_gain = getattr(candidate, "predicted_surface_gain", None)
        new_surface_gain = getattr(candidate, "predicted_new_surface_voxels", None)
        free_gain = getattr(candidate, "predicted_free_unknown_gain", None)
        total_gain = getattr(candidate, "predicted_total_gain", None)
        reason = getattr(candidate, "feasibility_reason", None)
        collision = getattr(candidate, "collision_status", None)
        metadata = getattr(candidate, "metadata", None)
        calibration_factor = (
            _opt_float(metadata.get("calibration_factor"))
            if isinstance(metadata, Mapping)
            else None
        )
        camera_pose = _pose(getattr(candidate, "camera_pose_world_optical", None))
        base_pose = _pose(getattr(candidate, "base_pose_world", None))
        target_point = _world_point(getattr(candidate, "target_point_world", None))
        if collision is None:
            collision = "not_checked" if feasible is None else ("rejected" if feasible is False else "path_and_ik_feasible")
        payload = {
            "candidate_id": _opt_str(getattr(candidate, "candidate_id", None)),
            "source": _opt_str(getattr(candidate, "source", None)),
            "target_patch_ids": _str_list(getattr(candidate, "target_patch_ids", None)),
            "target_frontier_ids": _str_list(getattr(candidate, "target_frontier_ids", None)),
            "camera_pose_world_optical": camera_pose,
            "base_pose_world": base_pose,
            "camera_position_m": None if camera_pose is None else [camera_pose[0][3], camera_pose[1][3], camera_pose[2][3]],
            "base_position_m": None if base_pose is None else [base_pose[0][3], base_pose[1][3], base_pose[2][3]],
            "target_point_world": target_point,
            "target_region_ids": _str_list(getattr(candidate, "target_region_ids", None)),
            "predicted_surface_gain": _opt_int(surface_gain),
            # M5 2026-11-29: the loop stamps the source's measured calibration
            # factor onto the candidate.  Carry it here so the completion gate
            # judges saturation on a *trusted* gain instead of the raw promise
            # (predictions over-shoot by 5-250x on this stack).
            "calibration_factor": calibration_factor,
            "predicted_new_surface_voxels": _opt_int(new_surface_gain),
            "predicted_free_unknown_gain": _opt_int(free_gain),
            "predicted_total_gain": _opt_float(total_gain),
            "expected_information_gain": {
                "surface_voxels": _opt_int(surface_gain),
                "new_surface_voxels": _opt_int(new_surface_gain),
                "free_unknown_voxels": _opt_int(free_gain),
                "total": _opt_float(total_gain),
            },
            "motion_cost": _opt_float(getattr(candidate, "motion_cost", None)),
            "motion_feasibility": {
                "feasible": None if feasible is None else bool(feasible),
                "reason": _opt_str(reason),
                "collision_status": _opt_str(collision),
            },
            "feasible": None if feasible is None else bool(feasible),
            "feasibility_reason": _opt_str(reason),
            "standoff_m": _opt_float(getattr(candidate, "standoff_m", None)),
            "geometric_quality_prior": _opt_float(
                getattr(candidate, "geometric_quality_prior", None)
            ),
            "quality_adjusted_gain": _opt_float(
                getattr(candidate, "quality_adjusted_gain", None)
            ),
            "map_version": pool_map_version,
        }
        # D1 P0-2: identity keys are emitted only when the loop committed the
        # pool with identity enabled; legacy snapshots keep their exact keys.
        if identity is not None:
            payload["geometry_hash"] = _opt_str(identity.get("geometry_hash"))
            payload["pool_version"] = _opt_int(identity.get("pool_version"))
            payload["geometry_changed"] = bool(identity.get("geometry_changed"))
        return payload

    # --------------------------------------------------------------- sensor
    def _sensor_segment(
        self,
        world: WorldState,
        sensor_refs: Mapping[str, Any] | None,
        observation_quality: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        robot: RobotSensorState = world.robot_sensor
        refs = dict(sensor_refs) if isinstance(sensor_refs, Mapping) else {}
        unavailable: list[str] = []

        rgb_ref = _relative_ref(refs.get("current_rgb_ref"), field="sensor_refs.current_rgb_ref")
        depth_ref = _relative_ref(
            refs.get("current_depth_visualization_ref"),
            field="sensor_refs.current_depth_visualization_ref",
        )
        if rgb_ref is None:
            unavailable.append("current_rgb_ref")
        if depth_ref is None:
            unavailable.append("current_depth_visualization_ref")

        intrinsics = refs.get("camera_intrinsics")
        if intrinsics is None:
            intrinsics = {str(key): float(value) for key, value in robot.camera_intrinsics.items()}
            intrinsics_source = "world.robot_sensor.camera_intrinsics"
        else:
            intrinsics = {str(key): float(value) for key, value in dict(intrinsics).items()}
            intrinsics_source = "sensor_refs.camera_intrinsics"

        extrinsics = refs.get("camera_extrinsics")
        if extrinsics is None:
            extrinsics = {
                "translation_m": [float(value) for value in robot.camera_extrinsics_translation_m],
                "transforms": {
                    str(key): None if value is None else _pose(value)
                    for key, value in dict(robot.transforms).items()
                },
            }
            extrinsics_source = "world.robot_sensor"
        else:
            extrinsics = _jsonable(extrinsics)
            extrinsics_source = "sensor_refs.camera_extrinsics"

        quality = observation_quality if observation_quality is not None else refs.get(
            "observation_quality"
        )
        if quality is None:
            unavailable.append("observation_quality")

        frame_age = refs.get("frame_age_steps", robot.frame_age_steps)
        if frame_age is None:
            unavailable.append("frame_age_steps")

        return {
            "current_rgb_ref": rgb_ref,
            "current_depth_visualization_ref": depth_ref,
            "camera_intrinsics": intrinsics,
            "camera_intrinsics_source": intrinsics_source,
            "camera_extrinsics": extrinsics,
            "camera_extrinsics_source": extrinsics_source,
            "observation_quality": None if quality is None else _jsonable(quality),
            "frame_age_steps": _opt_int(frame_age),
            "unavailable": unavailable,
        }

    # -------------------------------------------------------------- history
    def _history_segment(
        self,
        *,
        world: WorldState,
        target_map: Mapping[str, Any],
        exploration_segment: Mapping[str, Any],
        sensor_refs: Mapping[str, Any] | None,
        recent_decisions: Sequence[Any],
        failed_candidates: Sequence[Any],
        map_changes: Sequence[Any],
    ) -> dict[str, Any]:
        refs = dict(sensor_refs) if isinstance(sensor_refs, Mapping) else {}
        exploration_progress = {
            "map_version": int(world.map_version),
            "env_version": int(world.env_version),
            "state_version": int(world.state_version),
            "surface_voxels": _opt_int(target_map.get("surface_voxels")),
            "done_voxels": _opt_int(target_map.get("done_voxels")),
            "frontier_voxels": _opt_int(target_map.get("frontier_voxels")),
            "accumulated_points": _opt_int(target_map.get("accumulated_points")),
            "est_coverage": _opt_float(target_map.get("est_coverage")),
            "undone_surface_fraction": _segment_value(
                exploration_segment, "undone_surface_fraction"
            ),
            "unexplored_direction_fraction": _segment_value(
                exploration_segment, "unexplored_direction_fraction"
            ),
            "fully_explored_patch_fraction": _segment_value(
                exploration_segment, "fully_explored_patch_fraction"
            ),
            "est_coverage_semantics": (
                "n_done/n_surface over discovered surface only; systematically high, "
                "not a GT coverage and not a completion claim"
            ),
        }
        return {
            "recent_decisions": _bounded(recent_decisions, self.max_history),
            "recent_observations": _bounded(refs.get("recent_observations"), self.max_history),
            "failed_candidates": _bounded(failed_candidates, self.max_history),
            "map_changes": _bounded(map_changes, self.max_history),
            "history_limit": int(self.max_history),
            "exploration_progress": exploration_progress,
        }

    # ----------------------------------------------------------- attachments
    def _render_attachments(
        self,
        payload: Mapping[str, Any],
        world: WorldState,
        sensor_state: Mapping[str, Any],
        notes: list[str],
        sensor_frame: Any = None,
        *,
        points_xyz: Any = None,
        env_points_xyz: Any = None,
    ) -> tuple[AttachmentRef, ...]:
        if not self.attachments_enabled:
            return ()
        if self.attachment_renderer is None:
            notes.append(
                "attachments_enabled=True but no attachment_renderer was injected; attachments empty"
            )
            return ()
        render = getattr(self.attachment_renderer, "render", None)
        if not callable(render):
            notes.append("attachment_renderer has no callable render(); attachments empty")
            return ()
        metadata = payload.get("metadata") or {}
        try:
            # A private copy: a renderer must never be able to mutate the snapshot
            # the agent reads (or the cached map segments behind it).
            signature = None
            try:
                signature = inspect.signature(render)
            except (TypeError, ValueError):  # builtins / C callables
                signature = None
            if signature is not None and _uses_keyword_renderer(signature):
                # Keyword protocol used by ``AttachmentRenderer``.
                produced = render(
                    world=world,
                    # Renderers want the raw frame (rgb/depth arrays); fall back
                    # to the structured sensor state when no frame is supplied.
                    sensor=sensor_frame if sensor_frame is not None else sensor_state,
                    evidence=payload.get("reconstruction_evidence"),
                    pool=payload.get("candidate_views"),
                    points_xyz=points_xyz,
                    env_points_xyz=env_points_xyz,
                    snapshot_id=str(metadata.get("snapshot_id", "")),
                    map_version=int(metadata.get("map_version", 0)),
                )
            else:
                produced = render(
                    copy.deepcopy(dict(payload)),
                    world,
                    sensor_state,
                    snapshot_id=str(metadata.get("snapshot_id", "")),
                    map_version=int(metadata.get("map_version", 0)),
                )
        except Exception as exc:  # a renderer must never break the decision loop
            notes.append(f"attachment_render_failed:{type(exc).__name__}:{str(exc)[:160]}")
            return ()
        refs: list[AttachmentRef] = []
        for item in tuple(produced or ()):
            if isinstance(item, AttachmentRef):
                refs.append(item)
            elif isinstance(item, Mapping):
                try:
                    refs.append(AttachmentRef.from_dict(item))
                except (ValueError, KeyError, TypeError) as exc:
                    notes.append(
                        f"attachment_ref_rejected:{type(exc).__name__}:{str(exc)[:120]}"
                    )
            else:
                notes.append(f"attachment_ref_rejected:unsupported_type:{type(item).__name__}")
        return tuple(refs)


def _uses_keyword_renderer(signature: inspect.Signature) -> bool:
    """True for the keyword-only ``render(*, world=..., ...)`` protocol."""

    parameter = signature.parameters.get("world")
    if parameter is None:
        return False
    return parameter.kind is inspect.Parameter.KEYWORD_ONLY or any(
        item.kind is inspect.Parameter.VAR_KEYWORD
        for item in signature.parameters.values()
    )


def _quality_view(report: Any) -> dict[str, Any]:
    """Compact per-frame quality summary (no raw pixels, no point arrays)."""

    if report is None:
        return {"available": False, "reason": "quality_disabled"}
    payload = report.as_dict() if hasattr(report, "as_dict") else dict(report)
    patches = list(payload.get("patch_stats") or ())
    patches.sort(key=lambda item: str(item.get("patch_id", "")))
    payload["patch_stats"] = patches[:24]
    payload["patch_stats_truncated"] = len(patches) > 24
    payload["available"] = True
    return payload


def _reliability_view(snapshot: Any) -> dict[str, Any]:
    """Reliability summary + the patches a planner should care about."""

    if snapshot is None:
        return {"available": False, "reason": "reliability_disabled"}
    payload = snapshot.as_dict() if hasattr(snapshot, "as_dict") else dict(snapshot)
    patches = list(payload.get("patches") or ())
    order = {"INCONSISTENT": 0, "STALE": 1, "PROVISIONAL": 2, "UNKNOWN": 3, "SUPPORTED": 4}
    patches.sort(
        key=lambda item: (
            order.get(str(item.get("state")), 5),
            float(item.get("score") if item.get("score") is not None else 1.0),
            str(item.get("patch_id", "")),
        )
    )
    payload["patches"] = patches[:32]
    payload["patches_truncated"] = len(patches) > 32
    payload["available"] = True
    return payload


def _candidate_signature(pool: Any) -> tuple[str, ...]:
    if pool is None:
        return ()
    candidates = getattr(pool, "candidates", None) or ()
    return tuple(str(getattr(candidate, "candidate_id", "")) for candidate in candidates)


def _segment_value(segment: Mapping[str, Any], key: str) -> float | None:
    """Value of one metric summary inside a family segment, ``None`` when absent."""

    summary = segment.get(key)
    if not isinstance(summary, Mapping):
        return None
    return _opt_float(summary.get("value"))


__all__ = [
    "SNAPSHOT_SCHEMA_VERSION",
    "EVIDENCE_FAMILIES",
    "DERIVED_FAMILIES",
    "SEGMENT_FLAGS",
    "FORBIDDEN_KEY_SUBSTRINGS",
    "AttachmentRef",
    "ScanStateSnapshot",
    "SnapshotBuilder",
    "find_forbidden_keys",
    "segment_metrics",
]
