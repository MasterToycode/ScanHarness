"""Per-step version record + snapshot identity helpers (Batch 2A M2-A/M2-C).

The loop writes one ``versions_step_NNNN.json`` per decision.  It carries the
full seven-version vector, the snapshot identity, the deltas that produced the
content versions, and the policy results (evidence signature, pool reference
set, freshness) so a decision can be replayed offline without re-deriving
anything from wall-clock time or GT.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

from .contracts import (
    AVAILABLE,
    SEM_CONTENT_VERSION,
    SEM_ENV_LEGACY,
    SEM_EVIDENCE,
    SEM_MAP_VERSION,
    SEM_POOL,
    SEM_STATE,
    DET_CONTENT_HASH,
    DET_COUNTER,
    DET_EVIDENCE_DIFF,
    DET_NONE,
    DET_VOXEL_DIFF,
    CommittedVersions,
    VersionEntry,
    VersionVector,
)

SCHEMA = "m4-3.2.b2a.step_versions.1"
_ID_RE = re.compile(r"^snap_s(?P<step>\d{4})_map(?P<map>\d{4})_c(?P<content>\d{4})_p(?P<pool>\d{4})_r(?P<ordinal>\d{4})$")


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compose_snapshot_id(
    *,
    step: int,
    map_version: int,
    map_content_version: int,
    candidate_pool_version: int,
    ordinal: int,
) -> str:
    """``snap_s{step}_map{map}_c{content}_p{pool}_r{ordinal}``.

    The user-approved formula is ``snap_{step}_map{map}_c{content}_p{pool}_r{ordinal}``;
    we keep the observation counter (``map``) and the content revision (``c``)
    separate so two snapshots built on the same content hash but different
    counter values stay distinguishable.  All parts are zero-padded to four
    digits and the ordinal is the allocation identity.
    """

    return (
        f"snap_s{int(step):04d}_map{int(map_version):04d}"
        f"_c{int(map_content_version):04d}_p{int(candidate_pool_version):04d}_r{int(ordinal):04d}"
    )


def parse_snapshot_id(snapshot_id: str) -> dict[str, int] | None:
    match = _ID_RE.match(str(snapshot_id or ""))
    if not match:
        return None
    return {
        "step": int(match.group("step")),
        "map": int(match.group("map")),
        "content": int(match.group("content")),
        "pool": int(match.group("pool")),
        "ordinal": int(match.group("ordinal")),
    }


def build_vector(
    *,
    map_version: int | None,
    map_content_version: int | None,
    env_version: int | None,
    env_content_version: int | None,
    state_version: int | None,
    evidence_version: int | None,
    candidate_pool_version: int | None,
    evidence_available: bool = True,
    pool_available: bool = True,
) -> VersionVector:
    def content(value: int | None) -> VersionEntry:
        if value is None:
            return VersionEntry.unavailable(SEM_CONTENT_VERSION, DET_VOXEL_DIFF)
        return VersionEntry(int(value), SEM_CONTENT_VERSION, DET_VOXEL_DIFF, included_fields=("state", "dirs", "done"))

    def counter(value: int | None, semantics: str) -> VersionEntry:
        if value is None:
            return VersionEntry.unavailable(semantics, DET_COUNTER)
        return VersionEntry(int(value), semantics, DET_COUNTER)

    env_entry = (
        VersionEntry.unavailable(SEM_ENV_LEGACY, DET_COUNTER)
        if env_version is None
        else VersionEntry(int(env_version), SEM_ENV_LEGACY, DET_COUNTER, note="legacy count signature")
    )
    evidence_entry = (
        VersionEntry(int(evidence_version), SEM_EVIDENCE, DET_EVIDENCE_DIFF) if evidence_available and evidence_version is not None
        else VersionEntry.unavailable(SEM_EVIDENCE, DET_EVIDENCE_DIFF)
    )
    pool_entry = (
        VersionEntry(int(candidate_pool_version), SEM_POOL, DET_CONTENT_HASH) if pool_available and candidate_pool_version is not None
        else VersionEntry.unavailable(SEM_POOL, DET_CONTENT_HASH)
    )
    return VersionVector(
        map_version=counter(map_version, SEM_MAP_VERSION),
        map_content_version=content(map_content_version),
        env_version=env_entry,
        env_content_version=content(env_content_version),
        state_version=counter(state_version, SEM_STATE),
        evidence_version=evidence_entry,
        candidate_pool_version=pool_entry,
    )


def build_step_versions(
    *,
    episode_id: str,
    run_id: str,
    step: int,
    snapshot_id: str,
    versions: VersionVector,
    parent_snapshot_id: str | None = None,
    ordinal: int | None = None,
    committed: CommittedVersions | None = None,
    state_fingerprint: Mapping[str, Any] | None = None,
    freshness: Mapping[str, Any] | None = None,
    evidence: Mapping[str, Any] | None = None,
    candidate_pool: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    stale: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": SCHEMA,
        "episode_id": str(episode_id),
        "run_id": str(run_id),
        "step": int(step),
        "snapshot_id": str(snapshot_id),
        "parent_snapshot_id": None if parent_snapshot_id is None else str(parent_snapshot_id),
        "ordinal": None if ordinal is None else int(ordinal),
        "versions": versions.as_contract(),
        "versions_available": {
            name: payload["availability"] for name, payload in versions.as_contract().items()
        },
        "any_unavailable": versions.any_unavailable(),
        "written_utc": _utc_now(),
    }
    if committed is not None:
        payload["map_delta"] = committed.as_dict()
    if state_fingerprint is not None:
        payload["state_fingerprint"] = dict(state_fingerprint)
    if freshness is not None:
        payload["freshness"] = dict(freshness)
    if evidence is not None:
        payload["evidence"] = dict(evidence)
    if candidate_pool is not None:
        payload["candidate_pool"] = dict(candidate_pool)
    if environment is not None:
        payload["environment"] = dict(environment)
    if stale is not None:
        payload["stale"] = dict(stale)
    return payload


def write_step_versions(directory: str | Path, payload: Mapping[str, Any]) -> Path:
    step = int(payload["step"])
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"versions_step_{step:04d}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_step_versions(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
