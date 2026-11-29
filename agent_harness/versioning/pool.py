"""Candidate pool revisions: geometry, payload and pool signatures.

Three separate identities (Batch 2A M1.1 P0-2):

* ``geometry_hash``  -- pose + target point + view direction only;
* ``candidate_payload_signature`` -- geometry plus gains/feasibility/cost/bindings;
* ``pool_signature`` -- the sorted set of ``(candidate_id, payload_signature)``.

``revision`` changes **only** when geometry changes; a gain or feasibility update
bumps ``candidate_pool_version`` but keeps the revision.  Historical revisions
are immutable: the manager remembers each revision's geometry and never
overwrites it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .config import VersioningConfig
from .contracts import (
    DET_CONTENT_HASH,
    SEM_POOL,
    VersionEntry,
    canonical_json,
    matrix_digest,
    sha256_hex,
    short_hash,
)

GEOMETRY_QUANTUM = 1e-4


@dataclass(frozen=True)
class CandidateIdentity:
    candidate_id: str
    logical_target_key: str
    geometry_hash: str
    payload_signature: str


@dataclass(frozen=True)
class PoolCommitResult:
    version: int
    changed: bool
    pool_signature: str
    identities: tuple[CandidateIdentity, ...]
    revisions: Mapping[str, int]
    superseded: tuple[str, ...]
    added_ids: tuple[str, ...]
    retired_ids: tuple[str, ...]
    collisions: tuple[str, ...]
    availability: str = "AVAILABLE"


def _pose_values(candidate) -> list[float] | None:
    matrix = getattr(candidate, "camera_pose_world_optical", None)
    if matrix is None:
        return None
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except Exception:
        return None
    if arr.shape != (4, 4):
        return None
    return [float(x) for row in arr for x in row]


def _view_direction(candidate) -> list[float] | None:
    target = getattr(candidate, "target_point_world", None)
    matrix = getattr(candidate, "camera_pose_world_optical", None)
    if matrix is None:
        return None
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except Exception:
        return None
    if arr.shape != (4, 4):
        return None
    if target is not None:
        vector = np.asarray(target, dtype=np.float64) - arr[:3, 3]
    else:
        vector = arr[:3, 2]
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0.0:
        return None
    return [float(x) for x in vector / norm]


def logical_target_key(candidate) -> str:
    """Content-light identity of the logical target, independent of the pool."""

    parts = {
        "patch": sorted(str(x) for x in getattr(candidate, "target_patch_ids", ()) or ()),
        "frontier": sorted(str(x) for x in getattr(candidate, "target_frontier_ids", ()) or ()),
        "region": sorted(str(x) for x in getattr(candidate, "target_region_ids", ()) or ()),
    }
    target = getattr(candidate, "target_point_world", None)
    if target is not None:
        parts["target"] = [round(float(x), 3) for x in target]
    return sha256_hex(canonical_json(parts))[:16]


def geometry_payload(candidate) -> dict[str, Any]:
    pose = _pose_values(candidate)
    direction = _view_direction(candidate)
    return {
        "pose": None if pose is None else [round(x / GEOMETRY_QUANTUM) for x in pose],
        "direction": None if direction is None else [round(x / GEOMETRY_QUANTUM) for x in direction],
    }


def geometry_hash(candidate) -> str:
    return sha256_hex(canonical_json(geometry_payload(candidate)))[:16]


def payload_signature(candidate) -> str:
    payload = {
        "geometry": geometry_hash(candidate),
        "surface_gain": round(float(getattr(candidate, "predicted_surface_gain", 0.0) or 0.0), 6),
        "free_gain": round(float(getattr(candidate, "predicted_free_unknown_gain", 0.0) or 0.0), 6),
        "total_gain": round(float(getattr(candidate, "predicted_total_gain", 0.0) or 0.0), 6),
        "feasible": getattr(candidate, "feasible", None),
        "motion_cost": None
        if getattr(candidate, "motion_cost", None) is None
        else round(float(candidate.motion_cost), 6),
        "standoff": None
        if getattr(candidate, "standoff_m", None) is None
        else round(float(candidate.standoff_m), 6),
        "path_length": None
        if getattr(candidate, "path_length_m", None) is None
        else round(float(candidate.path_length_m), 6),
        "standoff_delta": round(float(getattr(candidate, "standoff_delta_m", 0.0) or 0.0), 6),
        "patch_ids": sorted(str(x) for x in getattr(candidate, "target_patch_ids", ()) or ()),
        "frontier_ids": sorted(str(x) for x in getattr(candidate, "target_frontier_ids", ()) or ()),
        "region_ids": sorted(str(x) for x in getattr(candidate, "target_region_ids", ()) or ()),
    }
    return sha256_hex(canonical_json(payload))[:16]


def pool_signature(candidates: Sequence[Any], *, limit: int | None = None) -> str:
    rows = sorted(
        (str(getattr(c, "candidate_id", "")), payload_signature(c)) for c in candidates
    )
    return sha256_hex(canonical_json({"rows": rows, "limit": None if limit is None else int(limit)}))[:16]


class PoolRevisionManager:
    """Track candidate revisions and pool versions across builds."""

    def __init__(self, config: VersioningConfig, *, episode_id: str = "") -> None:
        self.config = config
        self.episode_id = episode_id
        self.pool_version = 0
        self.pool_signature: str | None = None
        self._revisions: dict[str, int] = {}
        self._logical: dict[str, str] = {}
        self._revision_geometry: dict[tuple[str, int], str] = {}
        self._active: set[str] = set()
        self._last_identities: tuple[CandidateIdentity, ...] = ()

    def commit(self, candidates: Sequence[Any], *, limit: int | None = None) -> PoolCommitResult:
        collisions: list[str] = []
        superseded: list[str] = []
        identities: list[CandidateIdentity] = []

        for candidate in candidates:
            cid = str(getattr(candidate, "candidate_id", ""))
            key = logical_target_key(candidate)
            geom = geometry_hash(candidate)
            payload = payload_signature(candidate)
            previous_key = self._logical.get(cid)
            if previous_key is not None and previous_key != key:
                collisions.append(cid)
                continue
            revision = self._revisions.get(cid, 0)
            previous_geometry = self._revision_geometry.get((cid, revision))
            if previous_geometry is None:
                # First time this candidate id is seen: revision 1, geometry pinned.
                revision = revision or 1
                self._revisions[cid] = revision
                self._revision_geometry[(cid, revision)] = geom
            elif previous_geometry != geom:
                revision += 1
                self._revisions[cid] = revision
                self._revision_geometry[(cid, revision)] = geom
                superseded.append(cid)
            self._logical[cid] = key
            identities.append(CandidateIdentity(cid, key, geom, payload))

        # The pool signature covers only accepted identities: a rejected
        # candidate (id collision) must not manufacture a version all by itself.
        rows = sorted((item.candidate_id, item.payload_signature) for item in identities)
        signature = sha256_hex(canonical_json({"rows": rows, "limit": None if limit is None else int(limit)}))[:16]
        changed = signature != self.pool_signature
        if changed:
            if self.pool_version == 0:
                self.pool_version = 1
            else:
                self.pool_version += 1
            self.pool_signature = signature

        current_ids = {item.candidate_id for item in identities}
        added = tuple(sorted(current_ids - self._active))
        retired = tuple(sorted(self._active - current_ids))
        self._active = current_ids
        self._last_identities = tuple(identities)
        return PoolCommitResult(
            version=self.pool_version,
            changed=changed,
            pool_signature=signature,
            identities=self._last_identities,
            revisions={item.candidate_id: self._revisions[item.candidate_id] for item in identities},
            superseded=tuple(sorted(set(superseded))),
            added_ids=added,
            retired_ids=retired,
            collisions=tuple(sorted(set(collisions))),
            availability="AVAILABLE" if not collisions else "DEGRADED",
        )

    def revision(self, candidate_id: str) -> int | None:
        return self._revisions.get(str(candidate_id))

    def revisions(self) -> dict[str, int]:
        return dict(self._revisions)

    def reference_set(self, candidate_ids: Iterable[str]) -> dict[str, Any]:
        ids = sorted({str(x) for x in candidate_ids})
        return {
            "candidate_pool_version": self.pool_version,
            "candidate_ids": ids,
            "candidate_revisions": {cid: self._revisions[cid] for cid in ids if cid in self._revisions},
            "closure_status": "CLOSED" if all(cid in self._revisions for cid in ids) else "BROKEN",
            "truncated_but_closed": True,
        }

    def entry(self) -> VersionEntry:
        return VersionEntry(
            value=self.pool_version if self.pool_version else 0,
            semantics=SEM_POOL,
            detection=DET_CONTENT_HASH,
            note="signature only detects change; the version value is an integer",
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "pool_version": self.pool_version,
            "pool_signature": self.pool_signature,
            "revisions": dict(self._revisions),
            "active_ids": sorted(self._active),
        }
