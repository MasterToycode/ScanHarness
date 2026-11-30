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
    """Metric standoffs for one candidate pass, near first.

    Both entries are derived from the object's largest *observed* extent and
    from **observer** properties only, so the same code serves a 0.3 m mug and a
    1.7 m fuselage:

    * ``near = clamp(k * L_max)`` -- the coverage stand (``k`` is the only
      shape parameter).
    * ``far = clamp(framing_factor * L_max / (2 tan(fov_v / 2)))`` -- the stand
      at which the object's longest side spans the *vertical* field of view
      ``framing_factor`` times.  ``fov_v`` is the camera's vertical FOV, so the
      framing is independent of the object category.

    The two stands describe genuinely different views; when they land within
    0.05 m of each other the far one is redundant and only the near stand is
    kept.  ``standoff_relative_k <= 0`` still returns the legacy fixed list.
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
    near = float(min(max(k * largest, lo), hi))
    schedule = [near]
    framing = float(getattr(cfg, "standoff_framing_factor", 1.15) or 0.0)
    fov_deg = float(getattr(cfg, "fov_deg", 58.7) or 0.0)
    tan_half = math.tan(math.radians(fov_deg) * 0.5)
    if framing > 0.0 and math.isfinite(tan_half) and tan_half > 1e-6:
        far = float(min(max(framing * largest / (2.0 * tan_half), lo), hi))
        if abs(far - near) >= 0.05:
            schedule.append(far)
    return tuple(schedule)


def _focal_lengths_px(fov_deg: float, height: int) -> tuple[float, float]:
    """Square-pixel focal length from the **vertical** FOV.

    ``cfg.fov_deg`` is the vertical FOV (``2 atan(0.5 * height / fy)``; the
    240x320 camera has 58.7 deg).  Deriving ``fx`` from the width here inflated
    it by 320/240 = 1.333x and made the free-unknown frustum too narrow.
    """

    fy = (0.5 * float(height)) / math.tan(math.radians(float(fov_deg)) * 0.5)
    return fy, fy


def _base_xy_with_clearance(
    base_xy: np.ndarray,
    center_xy: np.ndarray,
    surface_xy: np.ndarray,
    clearance_m: float,
    ring_min_m: float,
    ring_max_m: float,
) -> tuple[np.ndarray, float | None, bool]:
    """Push a chassis stand out of the observed object, then clamp to the ring.

    The surface points are the only object model available, so clearance is
    checked in XY against **every observed SURFACE voxel**, not against an
    assumed object centre or bounding box:

    * if the nearest surface point is already ``clearance_m`` away, keep the
      stand;
    * otherwise push it radially away from that point until it is exactly
      ``clearance_m`` away;
    * clamp the result into ``[ring_min_m, ring_max_m]`` around the observed
      object, because that ring is the only stand radius proven safe to drive;
    * if the clamp pulls the stand back inside the clearance, the candidate is
      *kept* and the caller flags it -- never silently dropped.

    Returns ``(xy, measured_clearance_m_or_None, satisfied)``; ``None`` means no
    surface was observed, so clearance is unknown rather than satisfied.
    """

    xy = np.asarray(base_xy, dtype=np.float64)[:2]
    center = np.asarray(center_xy, dtype=np.float64)[:2]
    points = np.asarray(surface_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or not (clearance_m > 0.0):
        return xy, None, True
    distances = np.linalg.norm(points - xy, axis=1)
    nearest = int(np.argmin(distances))
    closest = float(distances[nearest])
    if closest >= clearance_m:
        return xy, closest, True
    away = xy - points[nearest]
    away_norm = float(np.linalg.norm(away))
    if away_norm <= 1e-9:
        # Degenerate: the stand is exactly on a surface voxel in XY.  Fall back
        # to the outward direction from the observed object's centre.
        away = xy - center
        away_norm = float(np.linalg.norm(away))
    if away_norm <= 1e-9:
        return xy, closest, False
    pushed = points[nearest] + (away / away_norm) * float(clearance_m)
    radial = pushed - center
    radius = float(np.linalg.norm(radial))
    if radius > 1e-6:
        pushed = center + radial / radius * float(
            np.clip(radius, ring_min_m, ring_max_m)
        )
    measured = float(np.min(np.linalg.norm(points - pushed, axis=1)))
    return pushed, measured, bool(measured + 1e-9 >= clearance_m)


def _column_blocked_by_surface(
    surface_points_xyz: np.ndarray | None,
    base_xy: np.ndarray,
    base_z_m: float,
    radius_m: float,
    height_m: float,
) -> tuple[bool, float | None]:
    """Would this stand put the chassis shoulder column inside observed surface?

    The chassis carries a *vertical* column from its deck up to the shoulder:
    the arm mount plus the shoulder shell.  Nothing in the M2-B4 safety filter
    looks at it (``safety.camera_inside_base`` checks the camera only), so on
    2026-11-30 a stand under a low overhang drove the shoulder 9 cm into a wing
    with 1.91 cm of shoulder-centre clearance
    (``docs/M5_PHYSICAL_AUDIT_20261130.md``).

    The test is the same observed-surface test the XY clearance uses, lifted to
    3D: an observed SURFACE voxel counts as a column hit when

    * its horizontal distance to the stand is below ``radius_m`` (the shoulder
      shell radius plus margin), **and**
    * its height is inside ``[base_z_m, base_z_m + height_m]`` -- the column is
      anchored to the *planned* base height, so it is object-independent.

    ``surface_points_xyz`` is the observed target surface (Nx3 metres); an empty
    or absent array means "no surface observed", which is not a block.

    Returns ``(blocked, nearest_horizontal_distance_m_or_None)``.
    """

    if surface_points_xyz is None or not (radius_m > 0.0) or not (height_m > 0.0):
        return False, None
    points = np.asarray(surface_points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0:
        return False, None
    z_lo = float(base_z_m)
    z_hi = z_lo + float(height_m)
    band = (points[:, 2] >= z_lo) & (points[:, 2] <= z_hi)
    if not bool(band.any()):
        return False, None
    xy = np.asarray(base_xy, dtype=np.float64)[:2]
    distances = np.linalg.norm(points[band][:, :2] - xy[None, :], axis=1)
    nearest = float(np.min(distances))
    return bool(nearest < float(radius_m)), nearest


def _gain_terms(
    cfg: "CandidateGenerationConfig",
    surface_gain: float,
    new_surface_gain: float,
    free_gain: float,
) -> tuple[float, float, float]:
    """The three capped gain terms, exactly as they enter the ranking total.

    One place computes them so the feasibility queue, the metadata and the
    final sort can never disagree about what ``predicted_total_gain`` means.
    """

    free_used = min(
        float(free_gain),
        cfg.free_gain_cap_ratio * float(surface_gain) + cfg.free_gain_cap_floor,
    )
    discovery_used = min(
        float(new_surface_gain),
        cfg.discovery_cap_ratio * float(surface_gain) + cfg.discovery_cap_floor,
    )
    total = (
        cfg.discovery_weight * discovery_used
        + float(surface_gain)
        + cfg.free_unknown_weight * free_used
    )
    return free_used, discovery_used, total


def _feasibility_rank_key(
    total_gain: float, discovery_raw: float, source: str, candidate_id: str
) -> tuple[float, float, float, str]:
    """Feasibility-queue order: total, then the uncapped discovery, then source.

    The capped discovery term makes ``total`` flatten out once new surface passes
    the cap (``total`` becomes ``5.1*surface + 205``), so equal totals on that
    plateau mean "the cap hid the difference", not "equally good".  The raw
    discovery count restores the ordering inside the plateau without changing
    any total or any calibrated weight.
    """

    return (
        -float(total_gain),
        -float(discovery_raw),
        -SOURCE_PRIORITY.get(source, 0.0),
        candidate_id,
    )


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
    #: Second standoff: the distance at which the object's longest observed
    #: extent fills ``standoff_framing_factor`` times the *vertical* field of
    #: view (``2 atan(0.5 * height / fy)``).  This is the framing stand -- the
    #: object fits the frame from any category, without a per-object size table.
    standoff_framing_factor: float = 1.15
    standoff_min_m: float = 0.30
    standoff_max_m: float = 0.90
    eye_height_deltas_m: tuple[float, ...] = (-0.08, 0.00, 0.10, 0.22)
    azimuths: int = 8
    base_backoff_m: float = 0.55
    base_z_m: float = 0.30
    #: Stands are snapped onto a ring around the **observed object**, mirroring
    #: the M2-B4 view pool's safe radii (``base_radii_m=(1.15, 1.45)``).  The
    #: ring centre is the centroid of the SURFACE voxels seen this pass; it only
    #: falls back to ``workspace_center_m`` when too little has been observed to
    #: locate the object.  Driving from arbitrary radii tipped the base in the
    #: live loop.  Ring radii are observer properties: camera work distance plus
    #: chassis back-off, not the object's size.
    workspace_center_m: tuple[float, float, float] = (0.0, 0.0, 0.30)
    base_ring_min_m: float = 1.15
    base_ring_max_m: float = 1.45
    #: Least XY separation between a camera pose and the chassis that carries it.
    #: The ring is a *lower* bound relative to the camera, not an absolute radius:
    #: when this exceeds ``base_ring_max_m`` the ring grows, because a chassis
    #: between the camera and its target is physically impossible to execute.
    #: 0.60 m clears the safety filter's own base footprint (0.30 m + 0.12 m) with
    #: margin for the camera's lateral offset.
    base_camera_clearance_m: float = 0.60
    #: Minimum XY clearance between a candidate chassis and any observed SURFACE
    #: point.  A stand closer than this is pushed radially away from the nearest
    #: surface point, then re-clamped to the safe ring; if the ring wins and the
    #: clearance is still short the candidate is kept and flagged
    #: ``base_clearance_satisfied=False`` instead of being silently dropped.
    #: 0.45 m is a chassis/camera clearance (observer property).
    base_min_object_clearance_m: float = 0.45
    #: Shoulder-column keep-out, checked in 3D against the observed surface.
    #: The column is the fixed vertical stack the chassis carries *above its own
    #: base frame*: arm mount 0.42 + shoulder axis 0.18 (the FK puts shoulder_pan
    #: at z=0.6007 with the 0.42 mount) + shoulder shell radius 0.11 = 0.71.
    #: The 0.24 m deck height is **not** a stacked term: it is the bottom of the
    #: column, and the band already starts at ``base_z_m``, so only the part above
    #: the base frame counts.  A shorter band (0.62) leaves the top 9 cm of the
    #: shoulder shell uncovered -- exactly where the 2026-11-30 wing strike landed
    #: (wing underside 0.824 m vs shoulder centre 0.840 m,
    #: ``docs/M5_PHYSICAL_AUDIT_20261130.md``).  ``base_column_radius_m`` is the
    #: 0.11 m shoulder shell plus 0.04 m of margin.  Both are observer properties;
    #: a taller band can only block more stands, never fewer.
    base_column_radius_m: float = 0.15
    base_column_height_m: float = 0.71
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
    #: **Historical comparison arm, OFF by default.**  Draws poses from the
    #: M2-B4 view pool (ring stands, fixed 0.55 m standoffs).  Measured on the
    #: M5 audit: on the 1.72 m fuselage this pool revealed 54.6 new surface
    #: voxels per action versus 4.0 for the evidence-geometry pool (13.6x) --
    #: an advantage that does *not* transfer to other objects, because those
    #: stands encode that body's size.  Kept for reproduction: passing ``True``
    #: together with ``pool_share > 0`` restores the historical arm.
    use_legacy_view_pool: bool = False
    #: Fraction of ``max_candidates`` reserved for the legacy pool.  0.0 turns it
    #: off even when ``use_legacy_view_pool`` is True.
    pool_share: float = 0.0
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
        # Ring centre: the object this pass actually observes, not the workcell
        # origin.  ``surface_points()`` is the map's own evidence; fewer than 8
        # voxels cannot locate an object, so the configured centre is kept then.
        observed_surface = np.asarray(target_map.surface_points(), dtype=np.float64)
        if observed_surface.shape[0] >= 8:
            stand_center_xy = observed_surface[:, :2].mean(axis=0)
        else:
            observed_surface = np.zeros((0, 3), dtype=np.float64)
            stand_center_xy = np.asarray(cfg.workspace_center_m, dtype=np.float64)[:2]
        # Interleave targets round-robin instead of letting the first (worst)
        # patch consume the whole global budget.  Audit finding: with 8->4->3
        # combinations the first target produced 96 seeds >= max_candidates and
        # every candidate came from one patch.
        per_target = [
            self._seeds_for_target(
                target,
                stand_center_xy=stand_center_xy,
                surface_points_xyz=observed_surface,
            )[: int(cfg.max_seeds_per_target)]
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
        # ``fov_deg`` is the *vertical* FOV in both branches above (the camera's
        # ``2 atan(0.5 * height / fy)``), so the focal length comes from the
        # image height.  Deriving it from the width inflated fx by 320/240 =
        # 1.333x and made the free-unknown frustum too narrow (task 6).
        fx, fy = _focal_lengths_px(fov_deg, cfg.height)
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

        # Pre-compute the gain terms once: the *feasibility queue* and the final
        # candidate record must use identical numbers, and the queue needs them
        # before any candidate object exists.
        surface_gain_array = np.asarray(gains, dtype=np.int64)
        new_surface_gain_array = np.asarray(new_gains, dtype=np.int64)
        free_gain_array = np.asarray(free_gains, dtype=np.int64)
        term_rows = [
            _gain_terms(cfg, surface, new, free)
            for surface, new, free in zip(
                surface_gain_array.tolist(),
                new_surface_gain_array.tolist(),
                free_gain_array.tolist(),
            )
        ]
        free_used_array = np.asarray([row[0] for row in term_rows], dtype=np.float64)
        discovery_used_array = np.asarray([row[1] for row in term_rows], dtype=np.float64)
        rank_total_array = np.asarray([row[2] for row in term_rows], dtype=np.float64)

        # Order the feasibility queue by the same total the pool is ranked by.
        # Source priority alone used to decide who gets one of the bounded IK
        # checks, so a high-discovery candidate from a low-priority source could
        # never reach the 48 checks.  Priority is now only a tie-breaker.
        order = sorted(
            range(len(seeds)),
            key=lambda i: _feasibility_rank_key(
                rank_total_array[i],
                float(new_surface_gain_array[i]),
                seeds[i].source,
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
            surface_gain = int(surface_gain_array[index])
            new_surface_gain = int(new_surface_gain_array[index])
            free_gain = int(free_gain_array[index])
            free_used = float(free_used_array[index])
            # An unverifiable volume count must not own the score.  Measured
            # 2026-11-29 on the chair: a far "overview" pose promised 1514 new
            # surface voxels and delivered 197, yet the discovery term was 81% of
            # its ranking key, so it outranked views that delivered 812.  The
            # discovery term therefore gets the same plausibility cap the
            # free-unknown term has carried since M4-1.
            discovery_used = float(discovery_used_array[index])
            total_gain = float(rank_total_array[index])
            quality_prior = quality_prior_for(cfg, float(seed.standoff_m))
            feasible: bool | None
            reason = "not_checked_budget"
            path_length: float | None = None
            arm_cost: float | None = None
            clearance: float | None = None
            motion_cost: float | None = None
            # A stand whose shoulder column is inside observed surface is not a
            # place to drive to, so it is decided before IK: no feasibility check
            # is spent on it and the reason is explicit rather than "not checked".
            if bool(seed.metadata.get("base_column_blocked", False)):
                feasible = False
                reason = "base_column_blocked"
            elif checked < cfg.max_feasibility_checks and chain is not None and current_q is not None:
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
                        # Must be the term that actually entered the total (the
                        # plausibility-capped one), not the raw voxel count.
                        "discovery_gain_used_in_total": round(
                            cfg.discovery_weight * float(discovery_used), 3
                        ),
                        "discovery_gain_raw": int(new_surface_gain),
                        "discovery_weight": float(cfg.discovery_weight),
                        "quality_prior_reference_m": cfg.quality_prior_reference_m,
                    },
                )
            )

        if cfg.quality_aware_ranking and cfg.quality_prior_reference_m is not None:
            candidates.sort(
                key=lambda c: (
                    -round(float(c.predicted_total_gain) * float(c.geometric_quality_prior), 6),
                    # Same plateau argument as the feasibility queue: inside the
                    # discovery cap the totals tie, and only the raw count can
                    # say which view is worth more.
                    -float(c.predicted_new_surface_voxels),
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
            # Shoulder-column keep-out: how many stands the 3D column test removed
            # from the feasible set (they stay in the pool, flagged in metadata).
            "column_blocked": bool(
                any(bool(c.metadata.get("base_column_blocked", False)) for c in candidates)
            ),
            "column_blocked_count": sum(
                1 for c in candidates if bool(c.metadata.get("base_column_blocked", False))
            ),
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
            # Which centre the stands were snapped around, and on how much
            # observed surface that decision rested (task 2 audit trail).
            "base_ring_center_xy_m": [float(v) for v in stand_center_xy],
            "surface_points_considered": int(observed_surface.shape[0]),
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
        # For a concave object the raw centroid can sit in air or inside the
        # shell; snapping it to the nearest observed SURFACE voxel keeps the
        # fallback aim on something that actually exists.  Single argmin, no
        # extra dependency, and the source label stays the same.
        nearest = points[int(np.argmin(np.sum((points - centroid) ** 2, axis=1)))]
        return [
            _Target(
                source=SOURCE_FALLBACK_SCAN,
                point_world_m=(float(nearest[0]), float(nearest[1]), float(nearest[2])),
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
                    # The pool's per-view standoff is *not* ``cfg.standoff_m``:
                    # the eye-to-target distance is fixed by the view pose, and
                    # this value feeds both the quality prior and the executor.
                    # Report the measured distance (task 4).
                    standoff_m=float(
                        np.linalg.norm(
                            np.asarray(view.camera_pose.translation, dtype=np.float64) - target
                        )
                    ),
                    metadata={
                        "provider": "legacy_view_pool",
                        "provenance": "legacy_pool",
                        "pool_family": getattr(view, "kind", ""),
                        "pool_candidate_id": str(view.candidate_id),
                        "patch_distance_m": best_distance,
                        "standoff_source": "measured",
                    },
                )
            )
        seeds.sort(key=lambda seed: (-SOURCE_PRIORITY.get(seed.source, 0.0), seed.candidate_id))
        return seeds

    def _seeds_for_target(
        self,
        target: _Target,
        *,
        stand_center_xy: np.ndarray | None = None,
        surface_points_xyz: np.ndarray | None = None,
    ) -> list[_Seed]:
        """Poses for one target; the ring centre and object surface come from ``generate()``.

        ``stand_center_xy`` is this pass's observed SURFACE centroid, and
        ``surface_points_xyz`` the observed surface itself.  Both are passed in
        because they are observation facts computed once per pool, not
        properties of a target.
        """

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
                    # Ring centre = the object observed this pass, not the
                    # workcell origin (an object that is not at the origin would
                    # otherwise be ringed off-centre).  Falls back to the
                    # configured centre only when no surface was observed.
                    center = (
                        np.asarray(stand_center_xy, dtype=np.float64)[:2]
                        if stand_center_xy is not None
                        else np.asarray(cfg.workspace_center_m, dtype=np.float64)[:2]
                    )
                    # Snap the stand onto a safe ring around the observed object.
                    # The ring has two jobs that used to be one constant: it keeps a
                    # chassis out of the object, and it keeps the chassis *behind*
                    # the camera.  A fixed ring only does the first once the object
                    # is smaller than the ring.  On the 1.7 m-span aircraft the
                    # 1.45 m clamp pulled every stand in front of its own camera and
                    # the safety filter rejected all three plans at execution time.
                    eye_radius = float(np.linalg.norm(eye[:2] - center))
                    ring_min = max(
                        float(cfg.base_ring_min_m),
                        eye_radius + float(cfg.base_camera_clearance_m),
                    )
                    ring_max = max(float(cfg.base_ring_max_m), ring_min)
                    radial = np.asarray(base_xy, dtype=np.float64) - center
                    radius = float(np.linalg.norm(radial))
                    if radius > 1e-6:
                        clamped = float(np.clip(radius, ring_min, ring_max))
                        base_xy = center + radial / radius * clamped
                    # Keep the chassis out of the observed object, then restore
                    # the safe ring -- in that order, as the ring is the driving
                    # constraint and the clearance the object one.
                    surface_xy = (
                        np.asarray(surface_points_xyz, dtype=np.float64)[:, :2]
                        if surface_points_xyz is not None and len(surface_points_xyz)
                        else np.zeros((0, 2), dtype=np.float64)
                    )
                    base_xy, base_clearance_m, base_clearance_ok = _base_xy_with_clearance(
                        base_xy,
                        center,
                        surface_xy,
                        float(cfg.base_min_object_clearance_m),
                        ring_min,
                        ring_max,
                    )
                    # Shoulder-column keep-out.  XY clearance is not enough: the
                    # chassis can be 0.30 m clear of the nearest surface in plan and
                    # still have its shoulder buried in an overhang above it.  The
                    # stand is *kept* (real geometry -- dropping it would shrink the
                    # pool the agent sees) but flagged, and ``generate()`` refuses to
                    # report it feasible.  Object-agnostic: only observed 3D voxels
                    # and two observer constants enter.
                    column_blocked, column_clearance_m = _column_blocked_by_surface(
                        surface_points_xyz,
                        base_xy,
                        float(cfg.base_z_m),
                        float(cfg.base_column_radius_m),
                        float(cfg.base_column_height_m),
                    )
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
                                # Clearance is a *measured* fact about the final
                                # stand; False means "kept but too close", not
                                # "rejected".
                                "base_clearance_satisfied": bool(base_clearance_ok),
                                "base_clearance_m": (
                                    None
                                    if base_clearance_m is None
                                    else round(float(base_clearance_m), 4)
                                ),
                                # Column verdict on the final stand; ``False`` on
                                # ``base_column_clearance_m is None`` means the
                                # column was never tested (no surface observed).
                                "base_column_blocked": bool(column_blocked),
                                "base_column_clearance_m": (
                                    None
                                    if column_clearance_m is None
                                    else round(float(column_clearance_m), 4)
                                ),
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
