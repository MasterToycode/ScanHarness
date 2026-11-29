"""Global viewpoint manager: candidate generation for every policy.

The manager owns *generation*, the policy only owns *selection*.  It wraps the
existing :class:`agent_harness.candidates.GlobalCandidateProvider` (which reuses
``m2b.nbv.scoring.score_views`` and the real feasibility checks) and exposes the
field set the M3-2.2 contract requires, without inventing numbers:

* ``predicted_visibility_m2`` is ``None`` -- no visibility model is validated yet
* ``predicted_observation_quality`` is ``None`` for the same reason
* ``collision_status`` is ``"path_and_ik_feasible"`` / ``"rejected"`` /
  ``"not_checked"``; it is never claimed as a full trajectory check

``EXPAND_CANDIDATES`` widens the search (more standoffs, azimuths, eye heights,
bigger budget) instead of accepting raw XYZ from the agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .candidates import CandidateGenerationConfig, GlobalCandidateProvider
from .versioning.pool import geometry_hash, logical_target_key

VIEWPOINT_SCHEMA_VERSION = "m3-2.2.viewpoint.1"


def _matrix(value: Any) -> tuple[tuple[float, ...], ...] | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4):
        return None
    return tuple(tuple(float(v) for v in row) for row in array)


def _floats(value: Any) -> tuple[float, ...]:
    return tuple(float(v) for v in np.asarray(value, dtype=np.float64).reshape(-1))


def _point3(value):
    try:
        if value is None:
            return None
        seq = list(value)
        if len(seq) < 3:
            return None
        return (float(seq[0]), float(seq[1]), float(seq[2]))
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class ViewCandidate:
    """One candidate, in the shape the snapshot and the policies expect."""

    candidate_id: str
    map_version: int
    source: str
    target_patch_ids: tuple[str, ...]
    target_frontier_ids: tuple[str, ...]
    target_region_ids: tuple[str, ...]
    camera_pose_world_optical: tuple[tuple[float, ...], ...]
    base_pose_world: tuple[tuple[float, ...], ...] | None
    predicted_surface_gain: float
    predicted_free_unknown_gain: float
    predicted_total_gain: float
    motion_cost: float | None
    feasible: bool | None
    feasibility_reason: str | None
    collision_status: str
    predicted_visibility_m2: float | None = None
    predicted_observation_quality: float | None = None
    #: Predicted discovery (never-observed surface revealed for the first time),
    #: distinct from ``predicted_surface_gain`` (frontier completion).
    predicted_new_surface_voxels: float = 0.0
    standoff_m: float | None = None
    path_length_m: float | None = None
    quality_priority: float = 0.0
    provenance: str = "evidence_geometry"
    geometric_quality_prior: float | None = None
    quality_adjusted_gain: float | None = None
    target_point_world: tuple[float, float, float] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Candidate identity (M4-3.2 D1): the converter fills the two content
    # hashes; ``pool_version`` / ``geometry_changed`` are owned by the scan loop
    # when it commits the pool and stay unset here.
    geometry_hash: str | None = None
    logical_target_key: str | None = None
    pool_version: int | None = None
    geometry_changed: bool = False

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must be set")
        if self.feasible is False and not self.feasibility_reason:
            raise ValueError("a rejected candidate must carry a feasibility_reason")

    @property
    def rejection_reason(self) -> str | None:
        return None if self.feasible is not False else (self.feasibility_reason or "rejected")

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "candidate_id": self.candidate_id,
            "map_version": int(self.map_version),
            "source": self.source,
            "target_patch_ids": list(self.target_patch_ids),
            "target_frontier_ids": list(self.target_frontier_ids),
            "target_region_ids": list(self.target_region_ids),
            "camera_pose_world_optical": [list(r) for r in self.camera_pose_world_optical],
            "base_pose_world": None if self.base_pose_world is None else [list(r) for r in self.base_pose_world],
            "expected_information_gain": {
                "surface_voxels": float(self.predicted_surface_gain),
                "new_surface_voxels": float(self.predicted_new_surface_voxels),
                "free_unknown_voxels": float(self.predicted_free_unknown_gain),
                "total": float(self.predicted_total_gain),
            },
            "predicted_visibility_m2": self.predicted_visibility_m2,
            "predicted_observation_quality": self.predicted_observation_quality,
            "motion_cost": self.motion_cost,
            "path_length_m": self.path_length_m,
            "motion_feasibility": {
                "feasible": self.feasible,
                "reason": self.feasibility_reason,
                "collision_status": self.collision_status,
            },
            "rejection_reason": self.rejection_reason,
            "standoff_m": self.standoff_m,
            "quality_priority": float(self.quality_priority),
            "geometric_quality_prior": self.geometric_quality_prior,
            "quality_adjusted_gain": self.quality_adjusted_gain,
        "target_point_world": self.target_point_world,
            "provenance": self.provenance,
            "metadata": dict(self.metadata),
        }
        # Identity keys stay absent until they exist, so a legacy candidate keeps
        # its exact old payload (M4-3.2 D1 compatibility rule).
        if self.geometry_hash is not None:
            payload["geometry_hash"] = self.geometry_hash
            payload["geometry_changed"] = bool(self.geometry_changed)
        if self.logical_target_key is not None:
            payload["logical_target_key"] = self.logical_target_key
        if self.pool_version is not None:
            payload["pool_version"] = int(self.pool_version)
        return payload


@dataclass(frozen=True)
class ViewCandidateSet:
    """A generated candidate pool plus its diagnostics."""

    map_version: int
    observation_id: str | None
    candidates: tuple[ViewCandidate, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = VIEWPOINT_SCHEMA_VERSION

    @property
    def feasible(self) -> tuple[ViewCandidate, ...]:
        return tuple(c for c in self.candidates if c.feasible is True)

    @property
    def unchecked(self) -> tuple[ViewCandidate, ...]:
        return tuple(c for c in self.candidates if c.feasible is None)

    def get(self, candidate_id: str | None) -> ViewCandidate | None:
        if not candidate_id:
            return None
        for candidate in self.candidates:
            if candidate.candidate_id == candidate_id:
                return candidate
        return None

    def best(self, *, feasible_only: bool = True) -> ViewCandidate | None:
        pool = self.feasible if feasible_only else self.candidates
        if not pool:
            return None
        return max(
            pool,
            key=lambda c: (c.predicted_total_gain, c.candidate_id),
        )

    def proposals(self, *, feasible_only: bool = False) -> tuple[dict[str, Any], ...]:
        pool = self.feasible if feasible_only else self.candidates
        return tuple(c.as_dict() for c in pool)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "map_version": int(self.map_version),
            "observation_id": self.observation_id,
            "candidate_list": [c.as_dict() for c in self.candidates],
            "diagnostics": dict(self.diagnostics),
        }


class GlobalViewpointManager:
    """Generate candidates from the online spatial memory (never from GT)."""

    def __init__(
        self,
        provider: GlobalCandidateProvider | None = None,
        *,
        config: CandidateGenerationConfig | None = None,
        limit: int = 72,
        expand_limit: int = 144,
    ) -> None:
        self.config = config or CandidateGenerationConfig()
        self.provider = provider or GlobalCandidateProvider()
        self.limit = int(limit)
        self.expand_limit = int(expand_limit)

    # ------------------------------------------------------------------ build
    def generate(
        self,
        *,
        evidence: Any,
        target_map: Any,
        env_map: Any = None,
        chain: Any = None,
        current_q: Any = None,
        current_base: Any = None,
        grid: Any = None,
        base_from_arm: Any = None,
        patch_index: Any = None,
        region_ids: Mapping[str, Sequence[str]] | None = None,
        observation_id: str | None = None,
        map_version: int = 0,
        config: CandidateGenerationConfig | None = None,
        region_probes: Sequence[Any] = (),
    ) -> ViewCandidateSet:
        cfg = config or self.config
        provider = self.provider
        if cfg is not getattr(provider, "config", None):
            provider = GlobalCandidateProvider(
                config=cfg,
                feasibility_config=getattr(self.provider, "feasibility_config", None),
            )
        pool = provider.generate(
            evidence=evidence,
            target_map=target_map,
            env_map=env_map,
            chain=chain,
            current_q=current_q,
            current_base=current_base,
            grid=grid,
            base_from_arm=base_from_arm,
            patch_index=patch_index,
            observation_id=observation_id,
            map_version=map_version,
            region_probes=region_probes,
        )
        region_lookup = _region_lookup(region_ids)
        candidates = tuple(
            _convert(candidate, map_version=map_version, region_lookup=region_lookup)
            for candidate in tuple(getattr(pool, "candidates", ()))[: self.limit]
        )
        diagnostics = dict(getattr(pool, "diagnostics", {}) or {})
        diagnostics["viewpoint_schema"] = VIEWPOINT_SCHEMA_VERSION
        diagnostics["candidate_count"] = len(candidates)
        diagnostics["feasible_count"] = sum(1 for c in candidates if c.feasible is True)
        return ViewCandidateSet(
            map_version=int(map_version),
            observation_id=observation_id,
            candidates=candidates,
            diagnostics=diagnostics,
        )

    # ----------------------------------------------------------------- expand
    def expand(
        self,
        *,
        base: ViewCandidateSet,
        evidence: Any,
        target_map: Any,
        env_map: Any = None,
        chain: Any = None,
        current_q: Any = None,
        current_base: Any = None,
        grid: Any = None,
        base_from_arm: Any = None,
        patch_index: Any = None,
        observation_id: str | None = None,
        map_version: int = 0,
        target_patch_ids: Sequence[str] = (),
        target_frontier_ids: Sequence[str] = (),
        target_region_ids: Sequence[str] = (),
        view_directions: Sequence[Sequence[float]] = (),
        region_ids: Mapping[str, Sequence[str]] | None = None,
    ) -> ViewCandidateSet:
        """Widen the search; requested targets only bias the ranking."""

        widened = replace(
            self.config,
            standoff_candidates_m=tuple(sorted(set(self.config.standoff_candidates_m) | {0.35, 0.90})),
            azimuths=max(int(self.config.azimuths), 16),
            eye_height_deltas_m=tuple(
                sorted(set(self.config.eye_height_deltas_m) | {-0.14, 0.30})
            ),
            max_candidates=max(int(self.config.max_candidates), min(self.expand_limit, 144)),
            max_feasibility_checks=max(int(self.config.max_feasibility_checks), 72),
        )
        generated = self.generate(
            evidence=evidence,
            target_map=target_map,
            env_map=env_map,
            chain=chain,
            current_q=current_q,
            current_base=current_base,
            grid=grid,
            base_from_arm=base_from_arm,
            patch_index=patch_index,
            observation_id=observation_id,
            map_version=map_version,
            region_ids=region_ids,
            config=widened,
        )
        wanted_patches = set(target_patch_ids)
        wanted_frontiers = set(target_frontier_ids)
        wanted_regions = set(target_region_ids)

        def overlap(candidate: ViewCandidate) -> int:
            score = len(wanted_patches & set(candidate.target_patch_ids))
            score += len(wanted_frontiers & set(candidate.target_frontier_ids))
            score += len(wanted_regions & set(candidate.target_region_ids))
            return score

        existing = {c.candidate_id: c for c in base.candidates}
        merged: list[ViewCandidate] = list(base.candidates)
        added = 0
        for candidate in generated.candidates:
            if candidate.candidate_id in existing:
                continue
            merged.append(candidate)
            added += 1
        merged.sort(
            key=lambda c: (
                -overlap(c),
                -(c.predicted_total_gain if c.predicted_total_gain is not None else 0.0),
                c.candidate_id,
            )
        )
        limited = tuple(merged[: self.expand_limit])
        diagnostics = dict(generated.diagnostics)
        diagnostics.update(
            {
                "expansion": True,
                "added_candidates": added,
                "requested_patch_ids": list(target_patch_ids),
                "requested_frontier_ids": list(target_frontier_ids),
                "requested_region_ids": list(target_region_ids),
                "requested_view_directions": [list(d) for d in view_directions],
                "overlap_candidates": sum(1 for c in limited if overlap(c) > 0),
            }
        )
        return ViewCandidateSet(
            map_version=int(map_version),
            observation_id=observation_id,
            candidates=limited,
            diagnostics=diagnostics,
        )


def _region_lookup(region_ids: Mapping[str, Sequence[str]] | None) -> dict[str, str]:
    lookup: dict[str, str] = {}
    if not region_ids:
        return lookup
    for region_id, patch_ids in region_ids.items():
        for patch_id in patch_ids:
            lookup[str(patch_id)] = str(region_id)
    return lookup


def _convert(
    candidate: Any,
    *,
    map_version: int,
    region_lookup: Mapping[str, str],
) -> ViewCandidate:
    patches = tuple(str(v) for v in getattr(candidate, "target_patch_ids", ()) or ())
    explicit_regions = tuple(
        str(v) for v in getattr(candidate, "target_region_ids", ()) or ()
    )
    regions = tuple(
        sorted(
            set(explicit_regions)
            | {region_lookup[p] for p in patches if p in region_lookup}
        )
    )
    feasible = getattr(candidate, "feasible", None)
    reason = getattr(candidate, "feasibility_reason", None)
    if feasible is True:
        collision = "path_and_ik_feasible"
    elif feasible is False:
        collision = "rejected"
    else:
        collision = "not_checked"
    # Candidate identity (M4-3.2 D1 P0-2).  Both hashes are computed with the
    # versioning primitives on the provider candidate itself; a candidate whose
    # pose cannot be read gets no geometry identity at all rather than a hash of
    # nulls.  ``pool_version`` / ``geometry_changed`` stay unset: only the scan
    # loop knows which pool the candidate was committed into.
    pose = _matrix(getattr(candidate, "camera_pose_world_optical", None))
    identity_geometry_hash: str | None = None
    identity_logical_key: str | None = None
    try:
        if pose is not None:
            identity_geometry_hash = geometry_hash(candidate)
    except Exception:
        identity_geometry_hash = None
    try:
        identity_logical_key = logical_target_key(candidate)
    except Exception:
        identity_logical_key = None
    return ViewCandidate(
        candidate_id=str(getattr(candidate, "candidate_id", "")),
        map_version=int(getattr(candidate, "map_version", map_version) or map_version),
        source=str(getattr(candidate, "source", "unknown")),
        target_patch_ids=patches,
        target_frontier_ids=tuple(str(v) for v in getattr(candidate, "target_frontier_ids", ()) or ()),
        target_region_ids=regions,
        camera_pose_world_optical=_matrix(getattr(candidate, "camera_pose_world_optical", None)) or (),
        base_pose_world=_matrix(getattr(candidate, "base_pose_world", None)),
        predicted_surface_gain=float(getattr(candidate, "predicted_surface_gain", 0.0) or 0.0),
        predicted_new_surface_voxels=float(
            getattr(candidate, "predicted_new_surface_voxels", 0.0) or 0.0
        ),
        predicted_free_unknown_gain=float(getattr(candidate, "predicted_free_unknown_gain", 0.0) or 0.0),
        predicted_total_gain=float(getattr(candidate, "predicted_total_gain", 0.0) or 0.0),
        motion_cost=(
            None
            if getattr(candidate, "motion_cost", None) is None
            else float(getattr(candidate, "motion_cost"))
        ),
        feasible=feasible if feasible in (True, False) else None,
        feasibility_reason=None if reason is None else str(reason),
        collision_status=collision,
        standoff_m=(
            None
            if getattr(candidate, "standoff_m", None) is None
            else float(getattr(candidate, "standoff_m"))
        ),
        path_length_m=(
            None
            if getattr(candidate, "path_length_m", None) is None
            else float(getattr(candidate, "path_length_m"))
        ),
        quality_priority=float(getattr(candidate, "quality_priority", 0.0) or 0.0),
        provenance=str((getattr(candidate, "metadata", {}) or {}).get("provenance", "evidence_geometry")),
        geometric_quality_prior=_optional_float(getattr(candidate, "geometric_quality_prior", None)),
        quality_adjusted_gain=_optional_float(getattr(candidate, "quality_adjusted_gain", None)),
        target_point_world=_point3(getattr(candidate, "target_point_world", None)),
        metadata=dict(getattr(candidate, "metadata", {}) or {}),
        geometry_hash=identity_geometry_hash,
        logical_target_key=identity_logical_key,
    )


__all__ = [
    "VIEWPOINT_SCHEMA_VERSION",
    "ViewCandidate",
    "ViewCandidateSet",
    "GlobalViewpointManager",
]
