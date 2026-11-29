"""Two-phase, increment-based content versioning for the target/env maps.

``probe()`` only reads the live arrays and reports what changed against the last
committed baseline; it never mutates state.  ``commit()`` swaps the version, the
delta and the baseline in one step, so a failure can never leave a bumped
version without a published delta.

The tracker is the *only* producer of ``map_content_version`` and
``env_content_version``.  It deliberately has no opinion about
``map_version`` (accepted-observation count) or ``env_version`` (legacy count
signature); those keep their old producers.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import VersioningConfig
from .contracts import (
    MAP_CONTENT_FIELDS,
    CommittedVersions,
    StagedDelta,
    VersionEntry,
    SEM_CONTENT_VERSION,
    DET_VOXEL_DIFF,
)

_FIELDS = MAP_CONTENT_FIELDS


def _arrays(map_object) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if map_object is None:
        return None
    try:
        return (
            np.asarray(map_object.state),
            np.asarray(map_object.dirs),
            np.asarray(map_object.done),
        )
    except Exception:
        return None


def _diff(a: tuple[np.ndarray, ...] | None, b: tuple[np.ndarray, ...] | None) -> tuple[bool, dict[str, int]]:
    if a is None or b is None:
        return False, {}
    if len(a) != len(b):
        return True, {"shape": 1}
    counts: dict[str, int] = {}
    changed = False
    for name, left, right in zip(_FIELDS, a, b):
        if left.shape != right.shape or left.dtype != right.dtype:
            changed = True
            counts[name] = -1
            continue
        count = int(np.count_nonzero(left != right))
        if count:
            changed = True
            counts[name] = count
    return changed, counts


def _changed_indices(a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if a is None or b is None:
        return out
    for name, left, right in zip(_FIELDS, a, b):
        if left.shape != right.shape:
            out[name] = np.empty(0, dtype=np.int64)
            continue
        idx = np.flatnonzero(left != right)
        if idx.size:
            out[name] = idx.astype(np.int64, copy=False)
    return out


def _copy(a: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    return tuple(np.array(x, copy=True) for x in a)


class MapContentTracker:
    """Independent target/env content versions with atomic commit."""

    def __init__(self, config: VersioningConfig, *, record_indices: bool = False) -> None:
        self.config = config
        self.record_indices = bool(record_indices)
        self.map_content_version = 0
        self.env_content_version = 0
        self._baseline: dict[str, tuple[np.ndarray, ...] | None] = {"target": None, "env": None}
        self._pending: StagedDelta | None = None
        self._pending_indices: dict[str, dict[str, np.ndarray]] = {}
        self._pending_arrays: dict[str, tuple[np.ndarray, ...]] = {}
        self._last_indices: dict[str, dict[str, np.ndarray]] = {}
        self.last_delta: StagedDelta | None = None
        self.commit_count = 0

    # ------------------------------------------------------------------ setup
    def attach(self, target_env) -> None:
        """Capture the initial baseline; versions stay 0 (content is "as found")."""

        target = _arrays(getattr(target_env, "target", None))
        env = _arrays(getattr(target_env, "env", None))
        self._baseline["target"] = None if target is None else _copy(target)
        self._baseline["env"] = None if env is None else _copy(env)

    # ------------------------------------------------------------------ probe
    def probe(self, target_env) -> StagedDelta:
        target = _arrays(getattr(target_env, "target", None))
        env = _arrays(getattr(target_env, "env", None))
        if self._baseline["target"] is None and target is not None:
            # First probe after attach-on-construction: adopt as baseline.
            self._baseline["target"] = _copy(target)
        if self._baseline["env"] is None and env is not None:
            self._baseline["env"] = _copy(env)

        t_changed, t_counts = _diff(target, self._baseline["target"])
        e_changed, e_counts = _diff(env, self._baseline["env"])

        t_idx: dict[str, np.ndarray] = {}
        e_idx: dict[str, np.ndarray] = {}
        if self.record_indices:
            if t_changed:
                t_idx = _changed_indices(target, self._baseline["target"])
            if e_changed:
                e_idx = _changed_indices(env, self._baseline["env"])

        staged = StagedDelta(
            target_changed=t_changed,
            env_changed=e_changed,
            target_indices=tuple(np.concatenate([v for v in t_idx.values()])) if t_idx else (),
            env_indices=tuple(np.concatenate([v for v in e_idx.values()])) if e_idx else (),
            target_counts=t_counts,
            env_counts=e_counts,
            indices_available=bool(self.record_indices),
        )
        self._pending = staged
        self._pending_indices = {"target": t_idx, "env": e_idx}
        self._pending_arrays = {
            "target": target,  # type: ignore[dict-item]
            "env": env,  # type: ignore[dict-item]
        }
        return staged

    # ----------------------------------------------------------------- commit
    def commit(self, staged: StagedDelta | None = None, target_env=None) -> CommittedVersions:
        """Publish the staged delta and bump versions atomically.

        The order is: copy the new arrays, swap baseline, then bump versions.
        If copying raises, neither version nor baseline changes.
        """

        delta = staged if staged is not None else self._pending
        if delta is None:
            delta = StagedDelta(target_changed=False, env_changed=False)
        new_baseline: dict[str, tuple[np.ndarray, ...] | None] = {}
        if delta.target_changed:
            arrays = self._pending_arrays.get("target")
            if target_env is not None:
                arrays = _arrays(getattr(target_env, "target", None))
            if arrays is None:
                raise RuntimeError("target changed but no target arrays available")
            new_baseline["target"] = _copy(arrays)
        if delta.env_changed:
            arrays = self._pending_arrays.get("env")
            if target_env is not None:
                arrays = _arrays(getattr(target_env, "env", None))
            if arrays is None:
                raise RuntimeError("env changed but no env arrays available")
            new_baseline["env"] = _copy(arrays)

        # Commit point: baseline swap then version bump, no exception in between.
        for name, value in new_baseline.items():
            self._baseline[name] = value
        if delta.target_changed:
            self.map_content_version += 1
        if delta.env_changed:
            self.env_content_version += 1
        self.commit_count += 1
        self.last_delta = delta
        self._last_indices = self._pending_indices
        self._pending = None
        self._pending_indices = {}
        self._pending_arrays = {}
        return CommittedVersions(
            map_content_version=self.map_content_version,
            env_content_version=self.env_content_version,
            delta=delta,
        )

    # ------------------------------------------------------------------ views
    def entries(self) -> tuple[VersionEntry, VersionEntry]:
        return (
            VersionEntry(
                value=self.map_content_version,
                semantics=SEM_CONTENT_VERSION,
                detection=DET_VOXEL_DIFF,
                included_fields=_FIELDS,
                excluded_fields=("n_surface", "n_done", "n_free", "n_frames"),
            ),
            VersionEntry(
                value=self.env_content_version,
                semantics=SEM_CONTENT_VERSION,
                detection=DET_VOXEL_DIFF,
                included_fields=_FIELDS,
                excluded_fields=("n_surface", "n_done", "n_free", "n_frames"),
            ),
        )

    def changed_indices(self) -> dict[str, dict[str, np.ndarray]]:
        """Indices of the most recent committed delta (empty when disabled)."""
        return {name: dict(fields) for name, fields in self._last_indices.items() if fields}

    def reset_versions(self, *, map_content_version: int = 0, env_content_version: int = 0) -> None:
        """Restore versions on session resume (baseline must be re-attached)."""

        self.map_content_version = int(map_content_version)
        self.env_content_version = int(env_content_version)
        self._baseline = {"target": None, "env": None}
        self._pending = None
        self._pending_arrays = {}
        self._pending_indices = {}

    def snapshot(self) -> dict[str, Any]:
        return {
            "map_content_version": self.map_content_version,
            "env_content_version": self.env_content_version,
            "record_indices": self.record_indices,
            "commit_count": self.commit_count,
            "last_delta": None if self.last_delta is None else self.last_delta.as_dict(),
        }
