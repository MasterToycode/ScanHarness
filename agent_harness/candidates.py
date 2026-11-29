"""Global candidate provider: evidence patch/frontier -> executable camera poses.

This module is the Batch-2 "Global Candidate Provider".  It does **not** replace
the existing M2-B NBV stack; it reuses it read-only:

* ``m2b.nbv.scoring.score_views`` (via ``target_nbv.score_target_views``) for the
  predicted surface gain,
* ``m2b.nbv.feasibility.check_candidate`` for the IK / joint-delta / camera
  clearance / arm-collision checks,
* ``m2b.motion.astar.BaseGrid`` for the base path and its length,
* ``rgbd_recon.robot.camera_mount.camera_optical_from_look_at`` for the camera
  pose convention.

Where the legacy pool starts from map *clusters* (frontier/surface points plus a
bbox-extreme fallback) and enumerates a fixed radius/azimuth lattice, this
provider starts from the **evidence snapshot**: patches whose completeness /
reliability / exploration metrics are bad, the reported surface frontier bins,
and the 26-direction coverage gaps.  For every target it proposes one camera
pose per *missing view direction* (the direction recorded by ``VoxelMap.dirs``
is voxel -> optical centre, i.e. exactly where a camera must stand), falling
back to an azimuth ring only when no direction evidence exists.

Honesty rules baked into the types:

* ``feasible=None`` means "not checked" (budget exceeded), never "feasible".
* ``feasible=False`` always carries a ``feasibility_reason`` from the real
  checker, and such candidates stay in the pool: they are evidence about the
  environment, not noise to hide.
* Predicted gains are computed on the current map only; no ground truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from m2b.mapping.voxel_map import FREE, SURFACE, VoxelMap
from m2b.motion.astar import BaseGrid, GridSpec
from m2b.nbv.candidates import ViewCandidate
from m2b.nbv.feasibility import FeasibilityConfig, check_candidate
from m2b.nbv.target_nbv import env_occluders, obstacle_points, score_target_views
from m2b.nbv.scoring import score_discovery_views
from rgbd_recon.robot.camera_mount import camera_optical_from_look_at
from rgbd_recon.transforms import Transform

from .evidence.contracts import (
    Availability,
    FrontierBin,
    PatchEvidence,
    ReconstructionEvidenceSnapshot,
)
from .vlm_contracts import CandidateProposal

CANDIDATE_SCHEMA_VERSION = "m3-2.batch2.candidate.1"


def _camera_optical_from_look_at(eye, point) -> Transform:
    """Look-at camera pose that also survives vertical view directions.

    ``look_at_rotation`` raises ``ValueError: up vector is parallel to the view
    direction`` for a camera looking straight down or up.  Direction-gap seeds
    (an unexplored observation direction) legitimately produce such views, so
    fall back to an X-aligned up reference instead of aborting the pool.
    """

    eye = np.asarray(eye, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    view = point - eye
    norm = float(np.linalg.norm(view))
    if norm > 1e-9:
        view = view / norm
        if abs(float(view[2])) > 1.0 - 1e-6:
            return camera_optical_from_look_at(eye, point, up_world=(1.0, 0.0, 0.0))
    return camera_optical_from_look_at(eye, point)

SOURCE_RELIABILITY_REVIEW = "reliability_review"
SOURCE_UNDER_SAMPLED_FILL = "under_sampled_fill"
SOURCE_DIRECTION_GAP = "direction_gap"
SOURCE_FRONTIER_EXPAND = "frontier_expand"
SOURCE_FALLBACK_SCAN = "fallback_scan"
SOURCE_REGION_PROBE = "region_probe"

#: Initial engineering priority of each source (higher = look at first).
SOURCE_PRIORITY: dict[str, float] = {
    SOURCE_RELIABILITY_REVIEW: 1.0,
    SOURCE_UNDER_SAMPLED_FILL: 0.9,
    SOURCE_DIRECTION_GAP: 0.8,
    SOURCE_FRONTIER_EXPAND: 0.6,
    SOURCE_FALLBACK_SCAN: 0.3,
    SOURCE_REGION_PROBE: 0.7,
}

_FREE_UNKNOWN_OFFSETS = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


def _observed_extent_m(target_map: VoxelMap) -> tuple[float, float, float] | None:
    """Axis-aligned extent of the *observed* SURFACE voxels, in metres.

    Derived from the map rather than from any per-object table, so the same code
    serves a 0.3 m mug and a 1.7 m fuselage.  Returns ``None`` when too little has
    been seen to measure (the caller then keeps the legacy schedule).
    """

    state = getattr(target_map, "state", None)
    if state is None:
        return None
    flat = np.flatnonzero(np.asarray(state) == SURFACE)
    if flat.size < 8:
        return None
    centres = np.asarray(target_map._centres(flat), dtype=np.float64)
    extent = centres.max(axis=0) - centres.min(axis=0) + float(target_map.res)
    return tuple(float(max(v, 0.0)) for v in extent)


def _standoff_schedule(
    cfg: "CandidateGenerationConfig",
    extent_m: Sequence[float] | None,
) -> tuple[float, ...]:
    """Metric standoffs for one candidate pass.

    ``standoff_relative_k > 0`` scales with the object's largest *observed*
    extent, which is what makes the schedule object-agnostic.  A relative
    schedule collapses to a single value per pass: three lengths of the same
    object describe the same view, so the legacy list would only add duplicates.
    """

    k = float(getattr(cfg, "standoff_relative_k", 0.0) or 0.0)
    if k <= 0.0:
        return tuple(float(v) for v in cfg.standoff_candidates_m)
    try:
        largest = float(max(float(v) for v in extent_m)) if extent_m is not None else 0.0
    except (TypeError, ValueError):
        largest = 0.0
    if not (largest > 0.0):
        return tuple(float(v) for v in cfg.standoff_candidates_m)
    lo = float(getattr(cfg, "standoff_min_m", 0.30))
    hi = float(getattr(cfg, "standoff_max_m", 0.90))
    return (float(min(max(k * largest, lo), hi)),)


@dataclass(frozen=True)
class CandidateGenerationConfig:
    """Geometry and budget knobs for candidate generation.

    Every value is an **initial engineering parameter** chosen to sit inside the
    existing M2-B low-angle pool's ranges (``m2b.nbv.view_pool.LowAngleConfig``);
    none of them is calibrated against ground truth.
    """

    standoff_m: float = 0.55
    # 0.75 m used to be in this tuple.  Measured on the 12-step pool_share ablation
    # (runs/m3_2_batch2_1, 2026-11-17): geometry candidates at 0.75 m failed 6 of 8
    # executions with ``base_tilt_exceeded`` (base error 0.79-2.45 m), whereas
    # 0.45/0.60 m geometry candidates succeeded 6 of 6.  With ``base_backoff_m``
    # 0.55 m the 0.75 m stand puts the planned stand outside the safe ring, so the
    # pose handed to the frozen M2-B4 driving stack is not executable in practice.
    # The far stand stays reachable through an explicit ``CandidateGenerationConfig``
    # override for reproduction, but is no longer a default.
    standoff_candidates_m: tuple[float, ...] = (0.45, 0.60)
    #: ``> 0`` replaces ``standoff_candidates_m`` with ``clamp(k * L_max, min, max)``
    #: where ``L_max`` is the largest *observed* extent of the object.  This is the
    #: object-agnostic path: 0.45 m is 0.26x a 1.72 m fuselage but 1.22x a 0.37 m
    #: mug, so one fixed list cannot serve both.  ``standoff_min_m/max_m`` are
    #: camera work-distance limits (observer properties), not object constants.
    #: Set ``standoff_relative_k = 0`` to reproduce the legacy fixed list.
    standoff_relative_k: float = 0.30
    standoff_min_m: float = 0.30
    standoff_max_m: float = 0.90
    eye_height_deltas_m: tuple[float, ...] = (-0.08, 0.00, 0.10, 0.22)
    azimuths: int = 8
    base_backoff_m: float = 0.55
    base_z_m: float = 0.30
    #: Stands are snapped onto this ring around the workcell centre, mirroring the
    #: M2-B4 view pool (``base_radii_m=(1.15, 1.45)``).  Driving from arbitrary
    #: radii tipped the base in the live loop.
    workspace_center_m: tuple[float, float, float] = (0.0, 0.0, 0.30)
    base_ring_min_m: float = 1.15
    base_ring_max_m: float = 1.45
    eye_z_min_m: float = 0.12
    eye_z_max_m: float = 0.95
    max_patches: int = 8
    max_frontiers: int = 8
    max_directions: int = 6
    max_directions_per_target: int = 3
    max_candidates: int = 72
    #: Per-target cap before the global budget is applied.  Prevents the first
    #: patch (often the worst one) from consuming every slot.
    max_seeds_per_target: int = 12
    max_score_cells: int = 4096
    max_feasibility_checks: int = 48
    min_target_standoff_m: float = 0.30
    # M4-1 probe evidence: weighted at 0.5, one overview candidate with
    # 270 surface / 2483 free-unknown voxels outranked every patch-focused
    # candidate (total 1511 vs ~300). Free-unknown space is *not* new
    # target surface, so it is discounted and capped relative to the
    # predicted surface gain (M4-2 section 6).
    free_unknown_weight: float = 0.05
    free_gain_cap_ratio: float = 2.0
    free_gain_cap_floor: float = 100.0
    #: Same plausibility cap for the discovery term.  A frustum count of unknown
    #: shell voxels is an upper bound that ignores what the camera cannot see
    #: behind unobserved solid; measured over-prediction was 7.7x on the chair
    #: (1514 promised / 197 realised).  Capping keeps one wild promise from
    #: owning the ranking key while leaving normal predictions untouched.
    discovery_cap_ratio: float = 2.0
    discovery_cap_floor: float = 100.0
    #: Weight of *discovery* (never-observed surface revealed for the first time)
    #: relative to *completion* (already-known frontier voxels reaching their
    #: direction quota).  ``score_views`` only predicts completion; measured on
    #: the 2026-11-28 cross-object round it promised a median 95 completed voxels
    #: per pick on a chair while delivering 0 newly discovered ones, because a
    #: compact object is quickly fully *found* but never fully *finished*.  The
    #: reported metric is recall of the object's surface, i.e. discovery, so
    #: discovery is weighted above completion by default.
    discovery_weight: float = 2.0
    max_discovery_cells: int = 4096
    #: Vertical FOV of the real 240x320 camera (2*atan(120/213.33) = 58.7 deg).
    #: ``generate(intrinsics=...)`` overrides it when a frame is available.
    fov_deg: float = 58.7
    width: int = 320
    height: int = 240
    depth_min_m: float = 0.05
    depth_max_m: float = 20.0
    start_goal_tolerance_m: float = 0.10
    arm_motion_weight: float = 0.15
    #: Also draw poses from the proven M2-B4 view pool (ring stands, fixed
    #: standoffs).  Geometric seeds generated from patch azimuths stress the arm
    #: beyond what the shared feasibility check can verify; the pool poses are
    #: execution-proven and inherit the baseline's motion safety.
    use_legacy_view_pool: bool = True
    pool_share: float = 0.55
    patch_link_radius_m: float = 0.60
    #: Expected-depth-error prior.  ``None`` disables it (M4-2 behaviour); a
    #: float is the view-to-surface distance at which the prior equals 1.0.
    quality_prior_reference_m: float | None = 0.45
    #: Reserve feasibility checks per source so one family cannot consume the
    #: whole budget (M4-2 left direction_gap candidates unchecked).
    fair_feasibility_budget: bool = True
    #: Order the pool by ``total_gain * geometric_quality_prior`` so the bounded
    #: snapshot/prompt list is not filled by far, low-fidelity views.
    quality_aware_ranking: bool = True


def quality_prior_for(config: "CandidateGenerationConfig", standoff_m: float) -> float:
    """Distance-based prior on expected single-frame depth error.

    Calibrated from the M4-2.1 E1 study: single-frame accuracy is ~1.7 mm at
    0.35-0.40 m and degrades roughly with the square of the view-to-surface
    distance.  The prior is 1.0 at ``quality_prior_reference_m`` and clipped to
    ``[0.05, 1.0]``; it is a *prior* (no measurement), so it only reorders
    candidates and is exposed to the agent as such.
    """
    if config.quality_prior_reference_m is None:
        return 1.0
    ratio = float(config.quality_prior_reference_m) / max(float(standoff_m), 0.05)
    return round(float(min(1.0, max(0.05, ratio * ratio))), 4)


@dataclass(frozen=True)
class GeneratedCandidate:
    """One candidate camera pose with its real feasibility verdict."""

    candidate_id: str
    source: str
    target_patch_ids: tuple[str, ...]
    target_frontier_ids: tuple[str, ...]
    target_point_world: tuple[float, float, float]
    camera_pose_world_optical: tuple[tuple[float, ...], ...]
    base_pose_world: tuple[tuple[float, ...], ...]
    predicted_surface_gain: int
    predicted_free_unknown_gain: int
    predicted_total_gain: float
    feasible: bool | None
    feasibility_reason: str
    motion_cost: float | None
    path_length_m: float | None
    arm_cost_rad: float | None
    clearance_m: float | None
    standoff_m: float
    quality_priority: float
    geometric_quality_prior: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    target_region_ids: tuple[str, ...] = ()
    #: Predicted *discovery*: never-observed voxels adjacent to known surface
    #: that this view would see for the first time.  ``predicted_surface_gain``
    #: is a different quantity (frontier completion); see ``CandidateGenerationConfig``.
    predicted_new_surface_voxels: int = 0

    @property
    def candidate_source(self) -> str:
        return self.source

    def as_proposal(self) -> CandidateProposal:
        return CandidateProposal(
            candidate_id=self.candidate_id,
            camera_pose_world_optical=self.camera_pose_world_optical,
            predicted_surface_gain=int(self.predicted_surface_gain),
            predicted_free_unknown_gain=int(self.predicted_free_unknown_gain),
            predicted_total_gain=float(self.predicted_total_gain),
            target_patch_ids=self.target_patch_ids,
            frontier_ids=self.target_frontier_ids,
            feasible=self.feasible,
            feasibility_reason=self.feasibility_reason,
            target_region_ids=self.target_region_ids,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CANDIDATE_SCHEMA_VERSION,
            "candidate_id": self.candidate_id,
            "candidate_source": self.source,
            "target_patch_ids": list(self.target_patch_ids),
            "target_frontier_ids": list(self.target_frontier_ids),
            "target_region_ids": list(self.target_region_ids),
            "target_point_world": [float(v) for v in self.target_point_world],
            "camera_pose_world_optical": [[float(v) for v in row] for row in self.camera_pose_world_optical],
            "base_pose_world": [[float(v) for v in row] for row in self.base_pose_world],
            "predicted_surface_gain": int(self.predicted_surface_gain),
            "predicted_new_surface_voxels": int(self.predicted_new_surface_voxels),
            "predicted_free_unknown_gain": int(self.predicted_free_unknown_gain),
            "predicted_total_gain": float(self.predicted_total_gain),
            "feasible": self.feasible,
            "feasibility_reason": self.feasibility_reason,
            "motion_cost": None if self.motion_cost is None else float(self.motion_cost),
            "path_length_m": None if self.path_length_m is None else float(self.path_length_m),
            "arm_cost_rad": None if self.arm_cost_rad is None else float(self.arm_cost_rad),
            "clearance_m": None if self.clearance_m is None else float(self.clearance_m),
            "standoff_m": float(self.standoff_m),
            "quality_priority": float(self.quality_priority),
            "geometric_quality_prior": float(self.geometric_quality_prior),
            "quality_adjusted_gain": float(self.predicted_total_gain) * float(self.geometric_quality_prior),
            "metadata": dict(self.metadata),
        }


@dataclass
class CandidatePool:
    """Result of one generation pass, with enough diagnostics to audit it."""

    observation_id: str
    map_version: int
    patch_ids: tuple[str, ...]
    frontier_ids: tuple[str, ...]
    candidates: tuple[GeneratedCandidate, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    schema_version: str = CANDIDATE_SCHEMA_VERSION

    def __len__(self) -> int:
        return len(self.candidates)

    @property
    def feasible(self) -> tuple[GeneratedCandidate, ...]:
        return tuple(c for c in self.candidates if c.feasible is True)

    @property
    def unchecked(self) -> tuple[GeneratedCandidate, ...]:
        return tuple(c for c in self.candidates if c.feasible is None)

    def get(self, candidate_id: str) -> GeneratedCandidate | None:
        for candidate in self.candidates:
            if candidate.candidate_id == candidate_id:
                return candidate
        return None

    def proposals(self, *, feasible_only: bool = False) -> tuple[CandidateProposal, ...]:
        pool = self.feasible if feasible_only else self.candidates
        return tuple(c.as_proposal() for c in pool)

    def best(self, *, feasible_only: bool = True) -> GeneratedCandidate | None:
        pool = self.feasible if feasible_only else self.candidates
        if not pool:
            return None
        # Same key the pool was ordered by (``total_gain * quality_prior``): using
        # raw gain here reported a "best" candidate the chooser would not pick.
        return max(
            pool,
            key=lambda c: (
                _ranking_value(c),
                c.predicted_total_gain,
                -(c.motion_cost or 0.0),
                c.candidate_id,
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "observation_id": self.observation_id,
            "map_version": int(self.map_version),
            "patch_ids": list(self.patch_ids),
            "frontier_ids": list(self.frontier_ids),
            "candidates": [c.as_dict() for c in self.candidates],
            "diagnostics": dict(self.diagnostics),
        }


# --------------------------------------------------------------------- helpers
def _ranking_value(candidate: "GeneratedCandidate") -> float:
    """Ranking score used for source-interleaving.

    ``quality_aware_ranking`` already ordered the list by
    ``total_gain * quality_prior``; re-interleaving must preserve that intent
    instead of falling back to raw gain (which silently discards the prior).
    """

    adjusted = getattr(candidate, "quality_adjusted_gain", None)
    if adjusted is not None:
        return float(adjusted)
    prior = getattr(candidate, "geometric_quality_prior", None)
    if prior is not None:
        return float(candidate.predicted_total_gain) * float(prior)
    return float(candidate.predicted_total_gain)


def _interleave_by_source(
    candidates: list[GeneratedCandidate],
) -> list[GeneratedCandidate]:
    """Round-robin candidates across ``source`` so no source fills the top-K.

    The snapshot exposes the first ``max_candidates`` entries of this list to
    the agent; without interleaving a single large source (legacy view-pool
    overview candidates, for example) can occupy the whole visible slice even
    when other sources contain higher surface gain.
    """

    if len(candidates) <= 2:
        return candidates
    buckets: dict[str, list[GeneratedCandidate]] = {}
    for candidate in candidates:
        buckets.setdefault(candidate.source, []).append(candidate)
    for bucket in buckets.values():
        bucket.sort(
            key=lambda c: (
                -_ranking_value(c),
                float(c.motion_cost if c.motion_cost is not None else 1e9),
                c.candidate_id,
            )
        )
    order = sorted(
        buckets,
        key=lambda name: (
            -max(_ranking_value(c) for c in buckets[name]),
            name,
        ),
    )
    out: list[GeneratedCandidate] = []
    index = 0
    while True:
        progressed = False
        for name in order:
            bucket = buckets[name]
            if index < len(bucket):
                out.append(bucket[index])
                progressed = True
        if not progressed:
            break
        index += 1
    return out


def _metric_value(patch: PatchEvidence, family: str, name: str) -> float | None:
    metric = patch.metric(family, name)
    if metric is None or metric.availability is Availability.UNAVAILABLE:
        return None
    return metric.value


def _as_matrix(pose: Any) -> np.ndarray:
    if isinstance(pose, Transform):
        return np.asarray(pose.matrix(), dtype=np.float64)
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("camera pose must be a Transform or a 4x4 matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("camera pose contains non-finite values")
    return matrix


def _yaw_transform(x: float, y: float, yaw: float, z: float) -> Transform:
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Transform(
        rotation=rotation,
        translation=np.array([x, y, z], dtype=np.float64),
        from_frame="mobile_base",
        to_frame="world",
    )


def free_unknown_boundary_centres(target_map: VoxelMap) -> np.ndarray:
    """World centres of FREE voxels touching at least one UNKNOWN voxel.

    This is the map's own "unknown space" boundary.  It is *not* a surface and
    must never be scored as one; it only says where looking would resolve
    free/unknown ambiguity.
    """

    state = np.asarray(target_map.state).reshape(tuple(int(v) for v in target_map.dims))
    free = state == FREE
    if not free.any():
        return np.zeros((0, 3), dtype=np.float64)
    unknown = state == 0
    boundary = np.zeros_like(free)
    for dx, dy, dz in _FREE_UNKNOWN_OFFSETS:
        shifted = np.zeros_like(free)
        xs = slice(max(0, dx), free.shape[0] + min(0, dx))
        ys = slice(max(0, dy), free.shape[1] + min(0, dy))
        zs = slice(max(0, dz), free.shape[2] + min(0, dz))
        xd = slice(max(0, -dx), free.shape[0] + min(0, -dx))
        yd = slice(max(0, -dy), free.shape[1] + min(0, -dy))
        zd = slice(max(0, -dz), free.shape[2] + min(0, -dz))
        shifted[xs, ys, zs] = unknown[xd, yd, zd]
        boundary |= shifted
    boundary &= free
    if not boundary.any():
        return np.zeros((0, 3), dtype=np.float64)
    indices = np.argwhere(boundary)
    lo = np.asarray(target_map.lo, dtype=np.float64)
    res = float(target_map.res)
    return lo + (indices.astype(np.float64) + 0.5) * res


def count_free_unknown_in_frustum(
    points: np.ndarray,
    camera_matrix: np.ndarray,
    *,
    fx: float,
    fy: float,
    width: int,
    height: int,
    depth_min_m: float,
    depth_max_m: float,
) -> int:
    """Frustum count of free/unknown boundary points (no occlusion test)."""

    if points.size == 0:
        return 0
    rotation = camera_matrix[:3, :3]
    translation = camera_matrix[:3, 3]
    cam = (np.asarray(points, dtype=np.float64) - translation) @ rotation
    z = cam[:, 2]
    valid = (z > float(depth_min_m)) & (z < float(depth_max_m))
    if not valid.any():
        return 0
    cam = cam[valid]
    z = z[valid]
    tan_x = (0.5 * float(width)) / float(fx)
    tan_y = (0.5 * float(height)) / float(fy)
    inside = (np.abs(cam[:, 0]) <= tan_x * z) & (np.abs(cam[:, 1]) <= tan_y * z)
    return int(inside.sum())


@dataclass(frozen=True)
class _Target:
    source: str
    point_world_m: tuple[float, float, float]
    patch_ids: tuple[str, ...]
    frontier_ids: tuple[str, ...]
    directions: tuple[tuple[float, float, float], ...]
    target_region_ids: tuple[str, ...] = ()
    #: Observed object extent, filled once per ``generate()`` pass so the
    #: standoff schedule can scale with the object instead of using a fixed list.
    extent_m: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class _Seed:
    candidate_id: str
    source: str
    camera_pose: Transform
    base_pose: Transform
    target_point_world: tuple[float, float, float]
    target_patch_ids: tuple[str, ...]
    target_frontier_ids: tuple[str, ...]
    standoff_m: float
    metadata: Mapping[str, Any]
    target_region_ids: tuple[str, ...] = ()

    @property
    def base_xy(self) -> np.ndarray:
        return np.asarray(self.base_pose.translation, dtype=np.float64)[:2]


# -------------------------------------------------------------------- provider
class GlobalCandidateProvider:
    """Generate feasible camera viewpoints from an evidence snapshot."""

    def __init__(
        self,
        config: CandidateGenerationConfig | None = None,
        *,
        feasibility_config: FeasibilityConfig | None = None,
    ) -> None:
        self.config = config or CandidateGenerationConfig()
        # Match the production M2-B4 *planning* feasibility settings
        # (scripts/run_m2b3_episode.py:152-157): the execution stage re-solves IK
        # on the measured base pose with the stricter 0.01 m / 2 deg tolerance.
        self.feasibility_config = feasibility_config or FeasibilityConfig(
            body_check=True,
            max_arm_joint_delta_rad=5.5,
            position_tolerance_m=0.15,
            rotation_tolerance_deg=2.0,
        )

    def generate(
        self,
        *,
        evidence: ReconstructionEvidenceSnapshot,
        target_map: VoxelMap,
        env_map: VoxelMap | None = None,
        chain: Any = None,
        current_q: Sequence[float] | None = None,
        current_base: Any = None,
        grid: BaseGrid | None = None,
        base_from_arm: Any = None,
        patch_index: Any = None,
        intrinsics: Any = None,
        observation_id: str | None = None,
        map_version: int | None = None,
        region_probes: Sequence[Any] = (),
    ) -> CandidatePool:
        cfg = self.config
        version = int(evidence.map_version if map_version is None else map_version)
        targets = self._targets(evidence, patch_index)
        if not targets:
            targets = self._fallback_targets(target_map)
        # Region-aware probes come first: they are the only seeds that can aim at
        # a structural hypothesis with zero SURFACE voxels.  Their gains stay
        # honest (0 surface gain on an unseen region); feasibility still decides.
        probe_targets: list[_Target] = []
        for probe in tuple(region_probes or ()):
            region_id = str(getattr(probe, "region_id", "") or "")
            point = getattr(probe, "point_world", None)
            directions = getattr(probe, "directions", ()) or ()
            if not region_id or point is None or len(tuple(point)) != 3:
                continue
            clean_dirs: list[tuple[float, float, float]] = []
            for direction in tuple(directions)[:4]:
                vector = tuple(float(v) for v in direction)
                norm = math.sqrt(sum(v * v for v in vector))
                if norm > 1e-9:
                    clean_dirs.append(tuple(v / norm for v in vector))
            if not clean_dirs:
                continue
            probe_targets.append(
                _Target(
                    source=SOURCE_REGION_PROBE,
                    point_world_m=(float(point[0]), float(point[1]), float(point[2])),
                    patch_ids=(),
                    frontier_ids=(),
                    directions=tuple(clean_dirs),
                    target_region_ids=(region_id,),
                )
            )
        if probe_targets:
            targets = probe_targets + targets

        seeds: list[_Seed] = []
        extent_m = _observed_extent_m(target_map)
        if extent_m is not None:
            targets = [replace(target, extent_m=extent_m) for target in targets]
        # Interleave targets round-robin instead of letting the first (worst)
        # patch consume the whole global budget.  Audit finding: with 8->4->3
        # combinations the first target produced 96 seeds >= max_candidates and
        # every candidate came from one patch.
        per_target = [
            self._seeds_for_target(target)[: int(cfg.max_seeds_per_target)]
            for target in targets
        ]
        for slot in range(max((len(group) for group in per_target), default=0)):
            for group in per_target:
                if slot < len(group) and len(seeds) < int(cfg.max_candidates):
                    seeds.append(group[slot])
        # Proven-pose seeds from the M2-B4 pool: ring stands + fixed standoffs.
        # They are associated to the nearest evidence patch so the *ordering* and
        # the source label still come from global quality evidence.
        pool_seeds: list[_Seed] = []
        share_requested = float(cfg.pool_share)
        # ``pool_share == 0`` must mean *no* legacy seed at all: the ablation
        # study treats it as the pure evidence-geometry arm, so a floor of one
        # seed would silently contaminate it.
        legacy_enabled = bool(cfg.use_legacy_view_pool) and share_requested > 0.0
        pool_error: str | None = None
        if legacy_enabled:
            try:
                pool_seeds = self._legacy_pool_seeds(evidence, target_map, env_map, patch_index)
            except Exception as exc:  # pragma: no cover - pool is optional
                pool_seeds = []
                pool_error = f"{type(exc).__name__}: {exc}"
        share = (
            int(round(share_requested * int(cfg.max_candidates))) if legacy_enabled else 0
        )
        pool_used = pool_seeds[:share] if share > 0 else []
        geometry_used = seeds[: max(0, int(cfg.max_candidates) - len(pool_used))]
        seeds = pool_used + geometry_used
        seeds = seeds[: int(cfg.max_candidates)]
        camera_matrices = [_as_matrix(seed.camera_pose) for seed in seeds]

        fov_deg = float(cfg.fov_deg)
        if intrinsics is not None:
            try:
                fy = float(getattr(intrinsics, "fy"))
                height = float(getattr(intrinsics, "height", cfg.height))
                fov_deg = 2.0 * math.degrees(math.atan(0.5 * height / fy))
            except Exception:  # pragma: no cover - defensive
                fov_deg = float(cfg.fov_deg)
        if seeds:
            gains = score_target_views(
                target_map,
                env_map,
                np.asarray(camera_matrices, dtype=np.float64),
                fov_deg,
                cfg.width,
                cfg.height,
                max_cells=cfg.max_score_cells,
            )
            # Discovery is scored on the target map alone: environment
            # occluders are modelled by ``score_target_views`` for completion,
            # but mixing them into the shell would let ground/support surfaces
            # spawn "target" discovery.  The per-source calibration ledger
            # absorbs the resulting over-prediction on low, blocked views.
            new_gains = score_discovery_views(
                target_map,
                np.asarray(camera_matrices, dtype=np.float64),
                fov_deg,
                cfg.width,
                cfg.height,
                min_depth_m=cfg.depth_min_m,
                max_depth_m=cfg.depth_max_m,
                max_cells=cfg.max_discovery_cells,
            )
        else:
            gains = np.zeros((0,), dtype=np.int64)
            new_gains = np.zeros((0,), dtype=np.float64)
        boundary = free_unknown_boundary_centres(target_map)
        fx = (0.5 * cfg.width) / math.tan(math.radians(fov_deg) * 0.5)
        fy = fx
        free_gains = [
            count_free_unknown_in_frustum(
                boundary,
                matrix,
                fx=fx,
                fy=fy,
                width=cfg.width,
                height=cfg.height,
                depth_min_m=cfg.depth_min_m,
                depth_max_m=cfg.depth_max_m,
            )
            for matrix in camera_matrices
        ]

        order = sorted(
            range(len(seeds)),
            key=lambda i: (
                -SOURCE_PRIORITY.get(seeds[i].source, 0.0),
                -int(gains[i]),
                seeds[i].candidate_id,
            ),
        )

        start_xy = None
        if current_base is not None:
            start_xy = np.asarray(_as_matrix(current_base)[:2, 3], dtype=np.float64)
        if grid is None:
            try:
                grid = BaseGrid(obstacle_points(target_map, env_map), GridSpec())
            except Exception:  # pragma: no cover - geometry edge case
                grid = None

        if cfg.fair_feasibility_budget and len(order) > 1:
            per_source: dict[str, list[int]] = {}
            for index in order:
                per_source.setdefault(seeds[index].source, []).append(index)
            quota = max(2, cfg.max_feasibility_checks // max(1, len(per_source)))
            used: dict[str, int] = {name: 0 for name in per_source}
            fair_order: list[int] = []
            pending = {name: list(items) for name, items in per_source.items()}
            while any(pending.values()):
                for name in list(pending):
                    if not pending[name]:
                        continue
                    if used[name] >= quota:
                        fair_order.extend(pending[name])
                        pending[name] = []
                        continue
                    fair_order.append(pending[name].pop(0))
                    used[name] += 1
            order = fair_order

        candidates: list[GeneratedCandidate] = []
        seen_ids: set[str] = set()
        checked = 0
        for index in order:
            seed = seeds[index]
            surface_gain = int(gains[index])
            new_surface_gain = int(new_gains[index])
            free_gain = int(free_gains[index])
            free_used = min(
                float(free_gain),
                cfg.free_gain_cap_ratio * float(surface_gain) + cfg.free_gain_cap_floor,
            )
            # An unverifiable volume count must not own the score.  Measured
            # 2026-11-29 on the chair: a far "overview" pose promised 1514 new
            # surface voxels and delivered 197, yet the discovery term was 81% of
            # its ranking key, so it outranked views that delivered 812.  The
            # discovery term therefore gets the same plausibility cap the
            # free-unknown term has carried since M4-1.
            discovery_used = min(
                float(new_surface_gain),
                cfg.discovery_cap_ratio * float(surface_gain) + cfg.discovery_cap_floor,
            )
            total_gain = (
                cfg.discovery_weight * discovery_used
                + float(surface_gain)
                + cfg.free_unknown_weight * free_used
            )
            quality_prior = quality_prior_for(cfg, float(seed.standoff_m))
            feasible: bool | None
            reason = "not_checked_budget"
            path_length: float | None = None
            arm_cost: float | None = None
            clearance: float | None = None
            motion_cost: float | None = None
            if checked < cfg.max_feasibility_checks and chain is not None and current_q is not None:
                checked += 1
                view = ViewCandidate(
                    candidate_id=seed.candidate_id,
                    base_pose=seed.base_pose,
                    camera_pose=seed.camera_pose,
                    target_world=np.asarray(seed.target_point_world, dtype=np.float64),
                    kind=seed.source,
                    metadata={"source": seed.source},
                )
                world_from_base = seed.base_pose
                if base_from_arm is not None:
                    world_from_base = seed.base_pose.compose(base_from_arm)
                # Feasibility must see the environment as an obstacle.  The M2-B
                # helper exposes it through the target map temporarily and
                # restores both arrays, so the fusion state is untouched.
                with env_occluders(target_map, env_map) as check_map:
                    verdict = check_candidate(
                        view,
                        chain=chain,
                        current_q=np.asarray(current_q, dtype=np.float64),
                        map=check_map,
                        world_from_base=world_from_base,
                        config=self.feasibility_config,
                    )
                arm_cost = float(verdict.arm_cost_rad) if verdict.arm_cost_rad is not None else None
                clearance = float(verdict.clearance_m) if verdict.clearance_m is not None else None
                feasible = bool(verdict.ok)
                reason = str(verdict.reason)
                if feasible and grid is not None and start_xy is not None:
                    path = grid.plan(start_xy, seed.base_xy)
                    if not path.ok:
                        feasible = False
                        reason = "path_unreachable"
                    else:
                        end = np.asarray(path.points_xy, dtype=np.float64)[-1]
                        if float(np.linalg.norm(end - seed.base_xy)) > cfg.start_goal_tolerance_m:
                            feasible = False
                            reason = "path_endpoint_far"
                        else:
                            path_length = float(path.length_m)
                if feasible:
                    motion_cost = (path_length or 0.0) + cfg.arm_motion_weight * (arm_cost or 0.0)
            else:
                feasible = None
            unique_id = seed.candidate_id
            if unique_id in seen_ids:
                suffix = 2
                while f"{unique_id}#{suffix}" in seen_ids:
                    suffix += 1
                unique_id = f"{unique_id}#{suffix}"
            seen_ids.add(unique_id)
            candidates.append(
                GeneratedCandidate(
                    candidate_id=unique_id,
                    source=seed.source,
                    target_patch_ids=seed.target_patch_ids,
                    target_frontier_ids=seed.target_frontier_ids,
                    target_point_world=seed.target_point_world,
                    camera_pose_world_optical=tuple(tuple(float(v) for v in row) for row in camera_matrices[index]),
                    base_pose_world=tuple(tuple(float(v) for v in row) for row in _as_matrix(seed.base_pose)),
                    predicted_surface_gain=surface_gain,
                    predicted_new_surface_voxels=new_surface_gain,
                    predicted_free_unknown_gain=free_gain,
                    predicted_total_gain=total_gain,
                    feasible=feasible,
                    feasibility_reason=reason,
                    motion_cost=motion_cost,
                    path_length_m=path_length,
                    arm_cost_rad=arm_cost,
                    clearance_m=clearance,
                    standoff_m=float(seed.standoff_m),
                    quality_priority=float(SOURCE_PRIORITY.get(seed.source, 0.0)),
                    geometric_quality_prior=quality_prior,
                    target_region_ids=tuple(seed.target_region_ids),
                    metadata={
                        **dict(seed.metadata),
                        "free_gain_used_in_total": round(free_used, 3),
                        "free_gain_raw": int(free_gain),
                        "discovery_gain_used_in_total": round(
                            cfg.discovery_weight * float(new_surface_gain), 3
                        ),
                        "discovery_weight": float(cfg.discovery_weight),
                        "quality_prior_reference_m": cfg.quality_prior_reference_m,
                    },
                )
            )

        if cfg.quality_aware_ranking and cfg.quality_prior_reference_m is not None:
            candidates.sort(
                key=lambda c: (
                    -round(float(c.predicted_total_gain) * float(c.geometric_quality_prior), 6),
                    c.motion_cost if c.motion_cost is not None else 1e9,
                    c.candidate_id,
                )
            )

        reasons: dict[str, int] = {}
        by_source: dict[str, int] = {}
        by_provenance: dict[str, int] = {}
        for candidate in candidates:
            reasons[candidate.feasibility_reason] = reasons.get(candidate.feasibility_reason, 0) + 1
            by_source[candidate.source] = by_source.get(candidate.source, 0) + 1
            provenance = str(candidate.metadata.get("provenance", "unknown"))
            by_provenance[provenance] = by_provenance.get(provenance, 0) + 1
        by_source_feasible: dict[str, int] = {}
        for candidate in candidates:
            if candidate.feasible is True:
                by_source_feasible[candidate.source] = by_source_feasible.get(candidate.source, 0) + 1
        seed_by_provenance: dict[str, int] = {}
        for seed in seeds:
            provenance = str(seed.metadata.get("provenance", "unknown"))
            seed_by_provenance[provenance] = seed_by_provenance.get(provenance, 0) + 1
        diagnostics = {
            "schema_version": CANDIDATE_SCHEMA_VERSION,
            "target_count": len(targets),
            "seed_count": len(seeds),
            "candidate_count": len(candidates),
            "feasible_count": sum(1 for c in candidates if c.feasible is True),
            "infeasible_count": sum(1 for c in candidates if c.feasible is False),
            "unchecked_count": sum(1 for c in candidates if c.feasible is None),
            "feasibility_checks": checked,
            "by_source": by_source,
            "by_source_feasible": by_source_feasible,
            "by_provenance": by_provenance,
            "seed_by_provenance": seed_by_provenance,
            "pool_share_requested": float(share_requested),
            "pool_share_effective": (
                float(len(pool_used)) / float(len(seeds)) if seeds else 0.0
            ),
            "legacy_pool_enabled": bool(legacy_enabled),
            "legacy_pool_available": int(len(pool_seeds)),
            "legacy_pool_seeds_used": int(len(pool_used)),
            "geometry_seeds_used": int(len(geometry_used)),
            "legacy_pool_error": pool_error,
            "feasibility_reasons": reasons,
            "score_cells_cap": cfg.max_score_cells,
            "fov_deg": float(fov_deg),
            "free_unknown_boundary_points": int(boundary.shape[0]),
            "grid_available": grid is not None,
            "start_pose_available": start_xy is not None,
            "patch_geometry_available": patch_index is not None,
        }
        candidates = _interleave_by_source(candidates)
        return CandidatePool(
            observation_id=str(observation_id or evidence.observation_id or ""),
            map_version=version,
            patch_ids=tuple(p.patch_id for p in evidence.patches),
            frontier_ids=tuple(
                [f.frontier_id for f in evidence.surface_frontiers]
                + [f.frontier_id for f in evidence.unknown_frontiers]
            ),
            candidates=tuple(candidates),
            diagnostics=diagnostics,
        )

    # ---------------------------------------------------------------- targets
    def _patch_centroid(self, patch_index: Any, patch_id: str) -> tuple[float, float, float] | None:
        if patch_index is None:
            return None
        try:
            record = patch_index.record(patch_id)
        except Exception:  # pragma: no cover - index without that patch
            return None
        if record is None:
            return None
        centroid = getattr(record, "centroid_world_m", None)
        if centroid is None:
            return None
        return (float(centroid[0]), float(centroid[1]), float(centroid[2]))

    def _targets(self, evidence: ReconstructionEvidenceSnapshot, patch_index: Any) -> list[_Target]:
        cfg = self.config
        targets: list[_Target] = []

        def _priority(patch: PatchEvidence) -> tuple[float, float, float, str]:
            status = str(getattr(patch.status, "value", patch.status))
            status_rank = {
                "unreliable": 0.0,
                "under_sampled": 1.0,
                "unexplored": 2.0,
                "mixed": 3.0,
                "well_observed": 4.0,
            }.get(status, 3.0)
            completeness = _metric_value(patch, "completeness", "completeness_score")
            reliability = _metric_value(patch, "reliability", "reliability_score")
            return (
                status_rank,
                float(completeness if completeness is not None else 1.0),
                float(reliability if reliability is not None else 1.0),
                patch.patch_id,
            )

        for patch in sorted(evidence.patches, key=_priority)[: cfg.max_patches]:
            centroid = self._patch_centroid(patch_index, patch.patch_id)
            if centroid is None:
                continue
            status = str(getattr(patch.status, "value", patch.status))
            completeness = _metric_value(patch, "completeness", "completeness_score")
            reliability = _metric_value(patch, "reliability", "reliability_score")
            if status == "unreliable" or (reliability is not None and reliability < 0.5):
                source = SOURCE_RELIABILITY_REVIEW
            elif status == "under_sampled" or (completeness is not None and completeness < 0.45):
                source = SOURCE_UNDER_SAMPLED_FILL
            elif status == "unexplored":
                source = SOURCE_DIRECTION_GAP
            else:
                source = SOURCE_UNDER_SAMPLED_FILL
            targets.append(
                _Target(
                    source=source,
                    point_world_m=centroid,
                    patch_ids=(patch.patch_id,),
                    frontier_ids=(),
                    directions=(),
                )
            )

        # Direction gaps: the 26-way bins tell us which view directions a set of
        # patches has never been seen from.  Aim a camera back along that
        # direction (``dirs`` stores voxel -> optical centre).
        for direction_bin in evidence.unexplored_view_directions[: cfg.max_directions]:
            direction = tuple(float(v) for v in direction_bin.direction)
            norm = math.sqrt(sum(v * v for v in direction))
            if norm <= 1e-9:
                continue
            direction = tuple(v / norm for v in direction)
            centroids = [
                c
                for c in (self._patch_centroid(patch_index, pid) for pid in direction_bin.patch_ids[:4])
                if c is not None
            ]
            if not centroids:
                continue
            point = (
                float(np.mean([c[0] for c in centroids])),
                float(np.mean([c[1] for c in centroids])),
                float(np.mean([c[2] for c in centroids])),
            )
            targets.append(
                _Target(
                    source=SOURCE_DIRECTION_GAP,
                    point_world_m=point,
                    patch_ids=tuple(direction_bin.patch_ids[:4]),
                    frontier_ids=(),
                    directions=(direction,),
                )
            )

        for frontier in evidence.surface_frontiers[: cfg.max_frontiers]:
            centroid = tuple(float(v) for v in frontier.centroid_world_m)
            targets.append(
                _Target(
                    source=SOURCE_FRONTIER_EXPAND,
                    point_world_m=centroid,
                    patch_ids=tuple(frontier.patch_ids),
                    frontier_ids=(frontier.frontier_id,),
                    directions=(),
                )
            )
        return targets

    def _fallback_targets(self, target_map: VoxelMap) -> list[_Target]:
        points = np.asarray(target_map.surface_points(), dtype=np.float64)
        if points.shape[0] == 0:
            return []
        centroid = points.mean(axis=0)
        return [
            _Target(
                source=SOURCE_FALLBACK_SCAN,
                point_world_m=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                patch_ids=(),
                frontier_ids=(),
                directions=(),
            )
        ]

    def _legacy_pool_seeds(
        self,
        evidence: ReconstructionEvidenceSnapshot,
        target_map: VoxelMap,
        env_map: VoxelMap | None,
        patch_index: Any,
    ) -> list[_Seed]:
        """Poses from the proven M2-B4 view pool, labelled by evidence status."""

        from m2b.nbv.candidates import CandidateConfig
        from m2b.nbv.view_pool import LowAngleConfig, generate_view_pool

        cfg = self.config
        views = generate_view_pool(
            target_map,
            config=LowAngleConfig(),
            base_config=CandidateConfig(max_candidates=max(60, int(cfg.max_candidates) * 3)),
            env_map=env_map,
        )
        if not views:
            return []
        entries: list[tuple[np.ndarray, Any]] = []
        if patch_index is not None:
            for patch in evidence.patches:
                record = patch_index.record(patch.patch_id)
                if record is None:
                    continue
                entries.append((np.asarray(record.centroid_world_m, dtype=np.float64), patch))
        status_source = {
            "unreliable": "reliability_review",
            "under_sampled": "under_sampled_fill",
            "unexplored": "direction_gap",
        }
        seeds: list[_Seed] = []
        for view in views:
            target = np.asarray(view.target_world, dtype=np.float64)
            best_patch = None
            best_distance = float("inf")
            for centroid, patch in entries:
                distance = float(np.linalg.norm(centroid - target))
                if distance < best_distance:
                    best_distance, best_patch = distance, patch
            source = "frontier_expand"
            patch_ids: tuple[str, ...] = ()
            if best_patch is not None and best_distance <= float(cfg.patch_link_radius_m):
                status = str(getattr(best_patch.status, "value", best_patch.status))
                source = status_source.get(status, "frontier_expand")
                patch_ids = (best_patch.patch_id,)
            seeds.append(
                _Seed(
                    candidate_id=f"gc_pool_{view.candidate_id}",
                    source=source,
                    camera_pose=view.camera_pose,
                    base_pose=view.base_pose,
                    target_point_world=(float(target[0]), float(target[1]), float(target[2])),
                    target_patch_ids=patch_ids,
                    target_frontier_ids=(),
                    standoff_m=float(cfg.standoff_m),
                    metadata={
                        "provider": "legacy_view_pool",
                        "provenance": "legacy_pool",
                        "pool_family": getattr(view, "kind", ""),
                        "pool_candidate_id": str(view.candidate_id),
                        "patch_distance_m": best_distance,
                    },
                )
            )
        seeds.sort(key=lambda seed: (-SOURCE_PRIORITY.get(seed.source, 0.0), seed.candidate_id))
        return seeds

    def _seeds_for_target(self, target: _Target) -> list[_Seed]:
        cfg = self.config
        seeds: list[_Seed] = []
        point = np.asarray(target.point_world_m, dtype=np.float64)
        directions: list[tuple[float, float, float] | None] = list(target.directions)
        if not directions:
            directions = [None] * int(cfg.azimuths)
        for slot, direction in enumerate(directions):
            if direction is None:
                angle = 2.0 * math.pi * slot / max(1, int(cfg.azimuths))
                unit = np.array([math.cos(angle), math.sin(angle), 0.0], dtype=np.float64)
                deltas = cfg.eye_height_deltas_m
            else:
                unit = np.asarray(direction, dtype=np.float64)
                norm = float(np.linalg.norm(unit))
                if norm <= 1e-9:
                    continue
                unit = unit / norm
                deltas = (0.0,)
            # Standoff schedule.  ``standoff_relative_k > 0`` derives it from the
            # *observed* object size instead of a fixed metric list: the same
            # numbers cannot serve a 0.37 m mug (where 0.45 m is 1.2x its length)
            # and a 1.72 m fuselage (0.26x).  ``k`` is the only shape parameter;
            # ``standoff_min_m/max_m`` are camera work-distance limits.
            standoffs = _standoff_schedule(cfg, target.extent_m)
            for delta in deltas:
                for standoff in standoffs:
                    eye = point + float(standoff) * unit
                    eye = np.array(
                        [
                            float(eye[0]),
                            float(eye[1]),
                            float(np.clip(eye[2] + float(delta), cfg.eye_z_min_m, cfg.eye_z_max_m)),
                        ],
                        dtype=np.float64,
                    )
                    if float(np.linalg.norm(eye - point)) < cfg.min_target_standoff_m:
                        continue
                    camera = _camera_optical_from_look_at(eye, point)
                    back = np.array([unit[0], unit[1], 0.0], dtype=np.float64)
                    back_norm = float(np.linalg.norm(back))
                    if back_norm <= 1e-9:
                        continue
                    back = back / back_norm
                    base_xy = eye[:2] + float(cfg.base_backoff_m) * back[:2]
                    # Snap the stand onto the M2-B4 safe ring around the workcell
                    # centre.  Unsafe stands away from the ring are what made the
                    # base tip during driving (base_tilt_exceeded).
                    center = np.asarray(cfg.workspace_center_m, dtype=np.float64)[:2]
                    radial = np.asarray(base_xy, dtype=np.float64) - center
                    radius = float(np.linalg.norm(radial))
                    if radius > 1e-6:
                        clamped = float(
                            np.clip(radius, cfg.base_ring_min_m, cfg.base_ring_max_m)
                        )
                        base_xy = center + radial / radius * clamped
                    yaw = math.atan2(point[1] - base_xy[1], point[0] - base_xy[0])
                    base = _yaw_transform(float(base_xy[0]), float(base_xy[1]), yaw, float(cfg.base_z_m))
                    anchor = target.patch_ids[0] if target.patch_ids else (target.frontier_ids[0] if target.frontier_ids else "fb")
                    if target.target_region_ids:
                        anchor = target.target_region_ids[0]
                    candidate_id = (
                        f"gc_{target.source[:3]}_{anchor}_{slot:02d}_"
                        f"{int(round(float(standoff) * 100)):03d}_{delta:+.2f}"
                    )
                    seeds.append(
                        _Seed(
                            candidate_id=candidate_id,
                            source=target.source,
                            camera_pose=camera,
                            base_pose=base,
                            target_point_world=target.point_world_m,
                            target_patch_ids=tuple(target.patch_ids),
                            target_frontier_ids=tuple(target.frontier_ids),
                            target_region_ids=tuple(target.target_region_ids),
                            standoff_m=float(standoff),
                            metadata={
                                "provider": "global_candidate_provider",
                                "provenance": (
                                    "region_probe"
                                    if target.source == SOURCE_REGION_PROBE
                                    else "evidence_geometry"
                                ),
                                "target_region_ids": list(target.target_region_ids),
                                "direction_slot": int(slot),
                                "direction": None if direction is None else [float(v) for v in unit],
                                "eye_height_delta_m": float(delta),
                                "target_normal_used": False,
                            },
                        )
                    )
        return seeds


__all__ = [
    "CANDIDATE_SCHEMA_VERSION",
    "SOURCE_RELIABILITY_REVIEW",
    "SOURCE_UNDER_SAMPLED_FILL",
    "SOURCE_DIRECTION_GAP",
    "SOURCE_FRONTIER_EXPAND",
    "SOURCE_FALLBACK_SCAN",
    "SOURCE_REGION_PROBE",
    "SOURCE_PRIORITY",
    "_interleave_by_source",
    "CandidateGenerationConfig",
    "GeneratedCandidate",
    "CandidatePool",
    "GlobalCandidateProvider",
    "free_unknown_boundary_centres",
    "count_free_unknown_in_frustum",
]
