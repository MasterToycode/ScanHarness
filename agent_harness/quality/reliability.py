"""Patch-level spatial reliability memory for the M4-2.2B quality layer.

The memory turns a stream of per-frame :class:`~agent_harness.quality.contracts.
ObservationQualityReport` roll-ups into a small, persistent state per surface
patch.  It stores **statistics only**: no point clouds, no pixels, no ground
truth, no Isaac imports.

Design rules (deliberate, and visible in the tests):

* **Incremental.**  Each frame touches only the patches it observed; numbers are
  folded in with an EWMA (``EWMA_ALPHA``) so one abnormal frame cannot poison a
  patch permanently.
* **Honest absence.**  Missing metrics stay ``None`` — never ``0.0``.  Missing
  score components are dropped and the weights renormalised; an all-missing
  score is ``None`` and recorded in :attr:`ReliabilityMemory.unavailable`.
* **Independent evidence is counted, not assumed.**  A second observation only
  counts as an *independent view* after ``>= 0.10 m`` translation or
  ``>= 15 deg`` rotation; without a pose the counter is untouched and
  ``camera_pose`` is recorded as unavailable.
* **Explicit state machine.**  ``UNKNOWN -> PROVISIONAL -> SUPPORTED`` with
  ``INCONSISTENT`` and ``STALE`` as overrides; every threshold comes from the
  frozen :class:`~agent_harness.quality.contracts.QualityConfig`.
* **Frame-level cross-view evidence is applied per patch.**  The frozen
  ``PatchQualityStats`` carries a per-patch residual *median* but no p90, so the
  frame's point-to-plane p90 (fallback: p2p p90) from
  :class:`~agent_harness.quality.contracts.CrossViewReport` is EWMA-folded into
  every patch that frame observed.  This is a conservative frame-level proxy,
  documented here rather than silently invented per-patch p90s.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import (
    RELIABILITY_INCONSISTENT,
    RELIABILITY_PROVISIONAL,
    RELIABILITY_STALE,
    RELIABILITY_STATES,
    RELIABILITY_SUPPORTED,
    RELIABILITY_UNKNOWN,
    STATUS_UNUSABLE,
    UNAVAILABLE,
    PatchQualityStats,
    PatchReliability,
    QualityConfig,
    ReliabilitySnapshot,
)

RELIABILITY_MEMORY_SCHEMA_VERSION = "m4-2.2b.reliability.1"

#: Fixed EWMA coefficient from the task contract (not a calibrated value).
EWMA_ALPHA = 0.4

#: Two observations are "independent views" only after this much camera motion.
#: Engineering priors from the task contract, not calibrated constants.
INDEPENDENT_VIEW_MIN_TRANSLATION_M = 0.10
INDEPENDENT_VIEW_MIN_ROTATION_DEG = 15.0

#: Suffix of in-flight atomic writes; a left-behind file means a killed process.
TMP_SUFFIX = ".tmp"


@dataclass
class _PatchRecord:
    """Mutable accumulator behind one immutable :class:`PatchReliability`."""

    patch_id: str
    observation_count: int = 0
    valid_observation_count: int = 0
    invalid_observation_count: int = 0
    independent_view_count: int = 0
    last_step: int | None = None
    valid_depth_ratio: float | None = None
    incidence_deg: float | None = None
    density_per_m2: float | None = None
    cross_view_median_m: float | None = None
    cross_view_p90_m: float | None = None
    normal_consistency: float | None = None
    evidence_version: int | None = None
    last_camera_pose: tuple[float, ...] | None = None


class ReliabilityMemory:
    """Accumulate per-patch observation reliability across decision steps."""

    def __init__(
        self, *, episode_id: str = "", config: QualityConfig | None = None
    ) -> None:
        self._config = config if config is not None else QualityConfig()
        _validate_config(self._config)
        self._episode_id = str(episode_id)
        self._patches: dict[str, _PatchRecord] = {}
        self._step = 0
        self._map_version = 0
        self._evidence_version = 0
        self._unavailable: list[str] = []

    # ------------------------------------------------------------------ state

    @property
    def episode_id(self) -> str:
        return self._episode_id

    @property
    def config(self) -> QualityConfig:
        return self._config

    @property
    def unavailable(self) -> tuple[str, ...]:
        """Names of quantities this memory could not observe (never faked)."""

        return tuple(self._unavailable)

    @property
    def updated_step(self) -> int:
        return int(self._step)

    # ----------------------------------------------------------------- update

    def update(
        self,
        report: Any,
        *,
        step: int | None = None,
        map_version: int | None = None,
        evidence_version: int | None = None,
        current_camera_pose: Any = None,
    ) -> ReliabilitySnapshot:
        """Fold one frame's patch roll-up into the memory; return a snapshot.

        ``report`` is duck-typed on :class:`ObservationQualityReport` (``sensor``
        with ``status`` plus ``patch_stats``).  An ``unusable`` frame counts as
        an *invalid* observation, ``ok``/``degraded`` frames as valid ones; a
        missing metric never resets an accumulated value.  ``current_camera_pose``
        accepts 4x4, 3x4, a flat 16-vector, an object exposing
        ``matrix()``/``as_matrix()``, or ``None`` when the pose is unknown.
        """

        if report is None:
            raise TypeError("report is required")
        sensor = getattr(report, "sensor", None)
        if sensor is None:
            raise TypeError("report.sensor is required")

        frame_valid = str(getattr(sensor, "status", STATUS_UNUSABLE)) != STATUS_UNUSABLE
        updated_step = int(
            step if step is not None else getattr(report, "decision_step", self._step)
        )
        self._step = updated_step
        if map_version is not None:
            self._map_version = int(map_version)
        elif getattr(report, "map_version", None) is not None:
            self._map_version = int(report.map_version)
        if evidence_version is not None:
            self._evidence_version = int(evidence_version)

        pose = _as_pose_matrix(current_camera_pose)
        if current_camera_pose is None:
            self._note("camera_pose")
        elif pose is None:
            self._note("camera_pose_invalid")

        raw_stats = tuple(getattr(report, "patch_stats", ()) or ())
        if not raw_stats:
            self._note("patch_stats")
        stats_by_patch: dict[str, PatchQualityStats] = {}
        for stats in raw_stats:
            patch_id = str(getattr(stats, "patch_id", ""))
            if not patch_id:
                raise ValueError("patch_stats entry without patch_id")
            stats_by_patch[patch_id] = stats
        if len(stats_by_patch) != len(raw_stats):
            self._note("duplicate_patch_id")

        frame_p90 = _frame_residual_p90(getattr(report, "cross_view", None))

        for patch_id in sorted(stats_by_patch):
            stats = stats_by_patch[patch_id]
            record = self._patches.get(patch_id)
            if record is None:
                record = _PatchRecord(patch_id=patch_id)
                self._patches[patch_id] = record

            record.observation_count += 1
            if frame_valid:
                record.valid_observation_count += 1
            else:
                record.invalid_observation_count += 1
            record.last_step = updated_step

            record.valid_depth_ratio = _ewma(
                record.valid_depth_ratio, stats.valid_depth_ratio
            )
            record.incidence_deg = _ewma(record.incidence_deg, stats.incidence_deg_median)
            record.density_per_m2 = _ewma(record.density_per_m2, stats.density_per_m2)
            record.cross_view_median_m = _ewma(
                record.cross_view_median_m, stats.residual_median_m
            )
            if frame_p90 is not None:
                record.cross_view_p90_m = _ewma(record.cross_view_p90_m, frame_p90)
            record.normal_consistency = _ewma(
                record.normal_consistency, stats.normal_consistency
            )
            if evidence_version is not None:
                record.evidence_version = int(evidence_version)

            if pose is not None:
                if record.last_camera_pose is None:
                    record.independent_view_count += 1
                elif _is_independent_view(record.last_camera_pose, pose):
                    record.independent_view_count += 1
                record.last_camera_pose = tuple(float(v) for v in pose.reshape(-1))

            if self._score_for(record) is None:
                self._note("score")

        return self.snapshot()

    # --------------------------------------------------------------- queries

    def snapshot(self) -> ReliabilitySnapshot:
        """Materialise the current state (deterministic, sorted by patch id)."""

        patches = tuple(self._build_patch(patch_id) for patch_id in sorted(self._patches))
        return ReliabilitySnapshot(
            episode_id=self._episode_id,
            updated_step=int(self._step),
            map_version=int(self._map_version),
            evidence_version=int(self._evidence_version),
            patches=patches,
            summary=_state_counts(patches),
        )

    def query(self, patch_id: str) -> PatchReliability | None:
        """Return the current record for ``patch_id``, or ``None`` if unknown."""

        record = self._patches.get(str(patch_id))
        return None if record is None else self._build_patch(str(patch_id))

    def states(self) -> dict[str, str]:
        """Mapping ``patch_id -> state`` for every patch ever observed."""

        return {
            patch_id: self._state_for(self._patches[patch_id])
            for patch_id in sorted(self._patches)
        }

    def summary(self) -> dict[str, int]:
        """Counts per reliability state (all five states are always present)."""

        return _state_counts(self.snapshot().patches)

    # --------------------------------------------------------- serialization

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready state.  Statistics only — never absolute paths."""

        snapshot = self.snapshot()
        return {
            "schema_version": RELIABILITY_MEMORY_SCHEMA_VERSION,
            "episode_id": self._episode_id,
            "updated_step": int(self._step),
            "map_version": int(self._map_version),
            "evidence_version": int(self._evidence_version),
            "config": self._config.as_dict(),
            "patches": [patch.as_dict() for patch in snapshot.patches],
            "summary": dict(snapshot.summary),
            "last_camera_poses": {
                patch_id: list(record.last_camera_pose)
                for patch_id, record in sorted(self._patches.items())
                if record.last_camera_pose is not None
            },
            "unavailable": list(self._unavailable),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReliabilityMemory":
        """Rebuild a memory from :meth:`to_dict` output (tolerant of extras)."""

        if not isinstance(payload, Mapping):
            raise TypeError("reliability memory payload must be a mapping")

        memory = cls(
            episode_id=str(payload.get("episode_id", "")),
            config=_config_from_payload(payload.get("config")),
        )
        memory._step = int(payload.get("updated_step", 0))
        memory._map_version = int(payload.get("map_version", 0))
        memory._evidence_version = int(payload.get("evidence_version", 0))
        memory._unavailable = [str(item) for item in (payload.get("unavailable") or [])]

        poses = payload.get("last_camera_poses") or {}
        if not isinstance(poses, Mapping):
            raise ValueError("last_camera_poses must be a mapping")

        for item in payload.get("patches") or ():
            if not isinstance(item, Mapping):
                raise ValueError("each serialized patch must be an object")
            patch = PatchReliability.from_dict(item)
            memory._patches[patch.patch_id] = _PatchRecord(
                patch_id=patch.patch_id,
                observation_count=patch.observation_count,
                valid_observation_count=patch.valid_observation_count,
                invalid_observation_count=patch.invalid_observation_count,
                independent_view_count=patch.independent_view_count,
                last_step=patch.last_step,
                valid_depth_ratio=patch.valid_depth_ratio,
                incidence_deg=patch.incidence_deg,
                density_per_m2=patch.density_per_m2,
                cross_view_median_m=patch.cross_view_median_m,
                cross_view_p90_m=patch.cross_view_p90_m,
                normal_consistency=patch.normal_consistency,
                evidence_version=patch.evidence_version,
                last_camera_pose=_pose_from_payload(poses.get(patch.patch_id)),
            )
        return memory

    def as_json(self) -> str:
        """Deterministic JSON text (UTF-8 friendly, sorted keys)."""

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)

    @classmethod
    def load_json(cls, path: str | Path) -> "ReliabilityMemory":
        """Load a memory from disk; corrupt JSON raises ``ValueError``."""

        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(str(source))
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            raise ValueError(
                f"corrupt reliability memory JSON at {source}: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise ValueError(f"reliability memory JSON at {source} is not an object")
        return cls.from_dict(payload)

    def save_json(self, path: str | Path) -> str:
        """Atomically write the memory (tmp file + ``os.replace``).

        Returns the written path as a cwd-relative POSIX string when possible;
        no absolute path is stored inside the payload itself.
        """

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = self.as_json().encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=target.name, suffix=TMP_SUFFIX, dir=target.parent
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return _relative_posix(target)

    # -------------------------------------------------------------- internals

    def _note(self, name: str) -> None:
        if name not in self._unavailable:
            self._unavailable.append(name)

    def _build_patch(self, patch_id: str) -> PatchReliability:
        record = self._patches[patch_id]
        return PatchReliability(
            patch_id=record.patch_id,
            observation_count=record.observation_count,
            valid_observation_count=record.valid_observation_count,
            invalid_observation_count=record.invalid_observation_count,
            independent_view_count=record.independent_view_count,
            last_step=record.last_step,
            valid_depth_ratio=record.valid_depth_ratio,
            incidence_deg=record.incidence_deg,
            density_per_m2=record.density_per_m2,
            cross_view_median_m=record.cross_view_median_m,
            cross_view_p90_m=record.cross_view_p90_m,
            normal_consistency=record.normal_consistency,
            state=self._state_for(record),
            score=self._score_for(record),
            evidence_version=record.evidence_version,
        )

    def _state_for(self, record: _PatchRecord) -> str:
        config = self._config
        if record.observation_count <= 0:
            return RELIABILITY_UNKNOWN
        if _is_inconsistent(record, config):
            return RELIABILITY_INCONSISTENT
        if (
            record.last_step is not None
            and (self._step - int(record.last_step)) > config.stale_after_steps
        ):
            return RELIABILITY_STALE
        if (
            record.observation_count >= config.supported_min_observations
            and record.independent_view_count >= config.supported_min_independent_views
        ):
            return RELIABILITY_SUPPORTED
        return RELIABILITY_PROVISIONAL

    def _score_for(self, record: _PatchRecord) -> float | None:
        """Weighted score over *available* components (weights renormalised)."""

        weights = self._config.score_weights
        components: list[tuple[float, float]] = []
        if record.valid_depth_ratio is not None:
            components.append((float(weights[0]), _clip01(record.valid_depth_ratio)))
        if record.incidence_deg is not None:
            components.append(
                (float(weights[1]), _incidence_quality(record.incidence_deg))
            )
        consistency = _consistency_quality(record, self._config)
        if consistency is not None:
            components.append((float(weights[2]), consistency))

        total_weight = sum(weight for weight, _ in components)
        if total_weight <= 0.0:
            return None
        return sum(weight * value for weight, value in components) / total_weight


# --------------------------------------------------------------------- helpers


def _validate_config(config: QualityConfig) -> None:
    weights = tuple(float(value) for value in config.score_weights)
    if len(weights) != 3:
        raise ValueError("score_weights must have exactly three components")
    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError("score_weights must be finite and non-negative")
    if sum(weights) <= 0.0:
        raise ValueError("score_weights must not sum to zero")
    if float(config.inconsistent_residual_p90_m) < 0.0:
        raise ValueError("inconsistent_residual_p90_m must be non-negative")


def _ewma(
    previous: float | None, value: float | int | None, alpha: float = EWMA_ALPHA
) -> float | None:
    """Fold ``value`` into ``previous``; missing/invalid values change nothing."""

    if value is None:
        return previous
    try:
        current = float(value)
    except (TypeError, ValueError):
        return previous
    if not math.isfinite(current):
        return previous
    if previous is None:
        return current
    return alpha * current + (1.0 - alpha) * previous


def _clip01(value: float) -> float:
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else float(value)


def _incidence_quality(incidence_deg: float) -> float:
    """``|cos(theta)|``: grazing views score near zero, head-on views near one."""

    return _clip01(abs(math.cos(math.radians(float(incidence_deg)))))


def _consistency_quality(record: _PatchRecord, config: QualityConfig) -> float | None:
    """Conservative ``min`` over normal agreement and the residual budget.

    The residual term is ``1 - residual / threshold`` (zero at the configured
    conflict threshold); it is an engineering normalisation, not a probability.
    """

    threshold = float(config.inconsistent_residual_p90_m)
    terms: list[float] = []
    if record.normal_consistency is not None:
        terms.append(_clip01(record.normal_consistency))
    if threshold > 0.0:
        if record.cross_view_p90_m is not None:
            terms.append(_clip01(1.0 - record.cross_view_p90_m / threshold))
        elif record.cross_view_median_m is not None:
            # Fallback proxy when the p90 is unavailable (see module docstring).
            terms.append(_clip01(1.0 - record.cross_view_median_m / threshold))
    return None if not terms else min(terms)


def _is_inconsistent(record: _PatchRecord, config: QualityConfig) -> bool:
    """A single median residual alone never flips the state.

    Conflict requires either the frame-level cross-view p90 or the normal
    agreement to cross a configured threshold, and at least one observation.
    """

    if record.observation_count <= 0:
        return False
    if (
        record.cross_view_p90_m is not None
        and record.cross_view_p90_m > float(config.inconsistent_residual_p90_m)
    ):
        return True
    if record.normal_consistency is not None:
        limit = math.cos(math.radians(float(config.inconsistent_normal_deg)))
        if record.normal_consistency < limit:
            return True
    return False


def _frame_residual_p90(cross_view: Any) -> float | None:
    """Frame-level point-to-plane p90, falling back to point-to-point p90."""

    if cross_view is None:
        return None
    if str(getattr(cross_view, "status", "")) == UNAVAILABLE:
        return None
    for key in ("plane_p90_m", "p2p_p90_m"):
        value = getattr(cross_view, key, None)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            return numeric
    return None


def _as_pose_matrix(value: Any) -> np.ndarray | None:
    """Best-effort 4x4 camera pose; ``None`` when malformed (never raises)."""

    if value is None:
        return None
    candidate = value
    for attribute in ("matrix", "as_matrix"):
        method = getattr(candidate, attribute, None)
        if callable(method):
            candidate = method()
            break
    try:
        array = np.asarray(candidate, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape == (3, 4):
        array = np.vstack([array, np.array([[0.0, 0.0, 0.0, 1.0]])])
    elif array.shape == (3, 3):
        rotation = array
        array = np.eye(4)
        array[:3, :3] = rotation
    elif array.size == 16:
        array = array.reshape(4, 4)
    elif array.shape != (4, 4):
        return None
    if not np.all(np.isfinite(array)):
        return None
    if not np.allclose(array[3, :], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6):
        return None
    return array


def _pose_from_payload(payload: Any) -> tuple[float, ...] | None:
    if payload is None:
        return None
    try:
        values = tuple(float(item) for item in payload)
    except (TypeError, ValueError):
        return None
    return values if len(values) == 16 else None


def _is_independent_view(previous: Sequence[float], current: np.ndarray) -> bool:
    previous_matrix = np.asarray(previous, dtype=np.float64).reshape(4, 4)
    translation = float(np.linalg.norm(current[:3, 3] - previous_matrix[:3, 3]))
    relative = previous_matrix[:3, :3].T @ current[:3, :3]
    cosine = (float(np.trace(relative)) - 1.0) / 2.0
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return (
        translation >= INDEPENDENT_VIEW_MIN_TRANSLATION_M
        or angle >= INDEPENDENT_VIEW_MIN_ROTATION_DEG
    )


def _state_counts(patches: Sequence[PatchReliability]) -> dict[str, int]:
    counts = {state: 0 for state in RELIABILITY_STATES}
    for patch in patches:
        counts[patch.state] = counts.get(patch.state, 0) + 1
    return counts


def _config_from_payload(payload: Any) -> QualityConfig:
    if not isinstance(payload, Mapping):
        return QualityConfig()
    allowed = set(QualityConfig.__dataclass_fields__.keys())
    values = {str(key): payload[key] for key in payload if str(key) in allowed}
    if "score_weights" in values:
        try:
            values["score_weights"] = tuple(float(item) for item in values["score_weights"])
        except (TypeError, ValueError):
            values.pop("score_weights")
    try:
        return QualityConfig(**values)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return QualityConfig()


def _relative_posix(path: str | Path) -> str:
    target = Path(path)
    try:
        return Path(os.path.relpath(target, Path.cwd())).as_posix()
    except ValueError:  # different drive on Windows — keep the given form
        return target.as_posix()


__all__ = [
    "RELIABILITY_MEMORY_SCHEMA_VERSION",
    "EWMA_ALPHA",
    "INDEPENDENT_VIEW_MIN_TRANSLATION_M",
    "INDEPENDENT_VIEW_MIN_ROTATION_DEG",
    "ReliabilityMemory",
]
