"""Frozen-contract value types for the Batch 2A version system.

This package is deliberately dependency-light: NumPy plus the standard library
only.  It never imports ``isaacsim``/``omni``/``open3d`` and never imports
``m2b``; the harness adapters pass plain array views in.

The dataclasses here mirror ``docs/M4_3_2_BATCH1_CONTRACT.md`` §4.2 and the
frozen JSON Schemas (``docs/schemas/m4_3_2/*.schema.json``).  When a field is
unavailable it is ``None`` with ``availability="UNAVAILABLE"`` — never ``0``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

# -- contract enums ---------------------------------------------------------
SEM_MAP_VERSION = "ACCEPTED_OBSERVATION_COUNT"
SEM_CONTENT_VERSION = "CONTENT_VERSION"
SEM_ENV_LEGACY = "LEGACY_COUNT_SIGNATURE"
SEM_STATE = "CALL_COUNT"
SEM_EVIDENCE = "EVIDENCE_STATE_VERSION"
SEM_POOL = "POOL_SIGNATURE_VERSION"
SEM_NOT_DEFINED = "NOT_DEFINED"

DET_COUNTER = "COUNTER"
DET_VOXEL_DIFF = "INCREMENTAL_VOXEL_DIFF"
DET_EVIDENCE_DIFF = "INCREMENTAL_EVIDENCE_DIFF"
DET_CONTENT_HASH = "CONTENT_HASH"
DET_NONE = "NONE"

AVAILABLE = "AVAILABLE"
DEGRADED = "DEGRADED"
UNAVAILABLE = "UNAVAILABLE"

FRESH = "FRESH"
STALE = "STALE"
UNKNOWN = "UNKNOWN"

VERSION_NAMES = (
    "map_version",
    "map_content_version",
    "env_version",
    "env_content_version",
    "state_version",
    "evidence_version",
    "candidate_pool_version",
)

MAP_CONTENT_FIELDS = ("state", "dirs", "done")
ENV_COUNT_FIELDS = ("n_surface", "n_done", "n_free", "n_frames")


@dataclass(frozen=True)
class VersionEntry:
    """One row of the seven-version vector (frozen GA ``version_entry``)."""

    value: int | None
    semantics: str
    detection: str
    availability: str = AVAILABLE
    included_fields: tuple[str, ...] = ()
    excluded_fields: tuple[str, ...] = ()
    note: str | None = None

    def as_contract(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "value": None if self.value is None else int(self.value),
            "availability": self.availability,
            "semantics": self.semantics,
            "detection": self.detection,
        }
        if self.included_fields:
            payload["included_fields"] = list(self.included_fields)
        if self.excluded_fields:
            payload["excluded_fields"] = list(self.excluded_fields)
        if self.note is not None:
            payload["note"] = self.note
        return payload

    @classmethod
    def unavailable(cls, semantics: str, detection: str, note: str | None = None) -> "VersionEntry":
        return cls(None, semantics, detection, UNAVAILABLE, note=note)

    @classmethod
    def counter(cls, value: int, semantics: str = SEM_MAP_VERSION) -> "VersionEntry":
        return cls(int(value), semantics, DET_COUNTER)


@dataclass(frozen=True)
class VersionVector:
    """The seven versions every decision must carry."""

    map_version: VersionEntry
    map_content_version: VersionEntry
    env_version: VersionEntry
    env_content_version: VersionEntry
    state_version: VersionEntry
    evidence_version: VersionEntry
    candidate_pool_version: VersionEntry

    def as_contract(self) -> dict[str, Any]:
        return {name: getattr(self, name).as_contract() for name in VERSION_NAMES}

    def values(self) -> dict[str, int | None]:
        return {name: getattr(self, name).value for name in VERSION_NAMES}

    def availability(self) -> dict[str, str]:
        return {name: getattr(self, name).availability for name in VERSION_NAMES}

    def any_unavailable(self, names: Iterable[str] | None = None) -> bool:
        for name in names or VERSION_NAMES:
            if getattr(self, name).availability != AVAILABLE:
                return True
        return False

    def with_value(self, name: str, value: int | None, *, availability: str | None = None) -> "VersionVector":
        entry = getattr(self, name)
        updated = replace(entry, value=value)
        if availability is not None:
            updated = replace(updated, availability=availability)
        return replace(self, **{name: updated})

    def without(self, *names: str) -> "VersionVector":
        """Mark entries as UNAVAILABLE (used when a dependency is missing)."""
        patch: dict[str, VersionEntry] = {}
        for name in names:
            entry = getattr(self, name)
            patch[name] = replace(entry, value=None, availability=UNAVAILABLE)
        return replace(self, **patch)

    @classmethod
    def empty(cls) -> "VersionVector":
        return cls(
            map_version=VersionEntry.unavailable(SEM_MAP_VERSION, DET_COUNTER),
            map_content_version=VersionEntry.unavailable(SEM_CONTENT_VERSION, DET_VOXEL_DIFF),
            env_version=VersionEntry.unavailable(SEM_ENV_LEGACY, DET_COUNTER),
            env_content_version=VersionEntry.unavailable(SEM_CONTENT_VERSION, DET_VOXEL_DIFF),
            state_version=VersionEntry.unavailable(SEM_STATE, DET_COUNTER),
            evidence_version=VersionEntry.unavailable(SEM_EVIDENCE, DET_EVIDENCE_DIFF),
            candidate_pool_version=VersionEntry.unavailable(SEM_POOL, DET_CONTENT_HASH),
        )


@dataclass(frozen=True)
class Freshness:
    status: str
    method: str
    age_steps: int = 0
    stale_reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "method": self.method,
            "age_steps": int(self.age_steps),
            "stale_reasons": list(self.stale_reasons),
        }


@dataclass(frozen=True)
class StaleReport:
    status: str
    codes: tuple[str, ...]
    checked_at_step: int
    snapshot_id: str
    compared: Mapping[str, tuple[int | None, int | None]] = field(default_factory=dict)
    action: str = "EXECUTE"

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "codes": list(self.codes),
            "checked_at_step": int(self.checked_at_step),
            "snapshot_id": self.snapshot_id,
            "compared": {k: [v[0], v[1]] for k, v in self.compared.items()},
            "action": self.action,
        }


@dataclass(frozen=True)
class StateFingerprint:
    status: str  # AVAILABLE / UNKNOWN
    digest: str | None
    fields: Mapping[str, Any] = field(default_factory=dict)
    unavailable_fields: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "digest": self.digest,
            "fields": dict(self.fields),
            "unavailable_fields": list(self.unavailable_fields),
        }


@dataclass(frozen=True)
class StagedDelta:
    """Result of ``probe()``: changes found, nothing mutated yet."""

    target_changed: bool
    env_changed: bool
    target_indices: tuple[Any, ...] = ()
    env_indices: tuple[Any, ...] = ()
    target_counts: Mapping[str, int] = field(default_factory=dict)
    env_counts: Mapping[str, int] = field(default_factory=dict)
    indices_available: bool = True
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_changed": bool(self.target_changed),
            "env_changed": bool(self.env_changed),
            "target_indices": [int(x) for x in self.target_indices],
            "env_indices": [int(x) for x in self.env_indices],
            "target_counts": dict(self.target_counts),
            "env_counts": dict(self.env_counts),
            "indices_available": bool(self.indices_available),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CommittedVersions:
    map_content_version: int
    env_content_version: int
    delta: StagedDelta

    def as_dict(self) -> dict[str, Any]:
        return {
            "map_content_version": int(self.map_content_version),
            "env_content_version": int(self.env_content_version),
            "delta": self.delta.as_dict(),
        }


# -- hashing helpers --------------------------------------------------------
def canonical_json(value: Any) -> str:
    """Stable JSON encoding (sorted keys, compact separators, no NaN)."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def short_hash(value: Any, *, length: int = 16) -> str:
    return sha256_hex(canonical_json(value))[:length]


def round_float(value: float, quantum: float = 1e-6) -> float:
    if value is None:
        return math.nan
    return round(float(value) / quantum) * quantum


def matrix_digest(matrix: Any, *, quantum: float = 1e-4) -> list[int] | None:
    """Quantise a 4x4 matrix into a stable integer list; ``None`` if invalid."""
    try:
        rows = [[int(round(float(matrix[i][j]) / quantum)) for j in range(4)] for i in range(4)]
    except Exception:
        return None
    return [x for row in rows for x in row]


def availability_for(value: Any) -> str:
    return AVAILABLE if value is not None else UNAVAILABLE


def as_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
