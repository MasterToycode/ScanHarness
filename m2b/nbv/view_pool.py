"""M2-B.1 view families: low elevation, both stand sides, several heights.

The pool is rebuilt from the current *target* map on every call; nothing here
keeps a schedule, a cursor or a booklet between iterations.  Only the target
map (and, optionally, the environment map, to reject a camera placed inside an
obstacle) is read.  No ground truth, mesh or GT view list is an input.

Families are reported in ``ViewCandidate.metadata["family"]``:

``side_low``
    On the two flanks of the fuselage (``|sin(azimuth)| >= cos(30 deg)``), at
    or below target height.  This is the family that keeps the scan productive
    when a support stand blocks the near-nadir views from "under" the body.
``under_low``
    Below target height (camera looks up at the belly / lower flank).
``level``
    Roughly level with the target.
``high``
    Above the target (top surface).

The lattice is ``(target, eye-height delta, azimuth, base radius)`` and the
final pool is filled round-robin over ``(family, target)`` buckets, so a pool
limit cannot silently collapse to the first cluster or the first family.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rgbd_recon.robot.camera_mount import camera_optical_from_look_at
from rgbd_recon.transforms import Transform

from ..mapping.voxel_map import SURFACE, VoxelMap
from .candidates import (
    CandidateConfig,
    ViewCandidate,
    _cluster_centres,
    _workspace_centre,
    generate_candidates,
)

FAMILY_SIDE_LOW = "side_low"
FAMILY_UNDER_LOW = "under_low"
FAMILY_LEVEL = "level"
FAMILY_HIGH = "high"
FAMILY_OVERVIEW = "overview"
FAMILY_SECTION = "section"
FAMILIES = (FAMILY_SECTION, FAMILY_SIDE_LOW, FAMILY_UNDER_LOW, FAMILY_LEVEL, FAMILY_HIGH, FAMILY_OVERVIEW)

_SIDE_HALF_ANGLE_DEG = 30.0
_SIDE_MAX_DELTA_M = 0.02
_UNDER_MAX_DELTA_M = -0.04
_HIGH_MIN_DELTA_M = 0.20

BASE_FRAME = "mobile_base"
WORLD_FRAME = "world"


@dataclass(frozen=True)
class LowAngleConfig:
    """Sampling lattice for the M2-B.1 candidate pool.

    ``eye_height_deltas_m`` is relative to the target voxel height and is
    clamped into ``[eye_z_min_m, eye_z_max_m]``; negative values give the
    low-elevation and underside views that the M2-B pool never generated.
    """

    standoff_m: float = 0.55
    base_radii_m: tuple[float, ...] = (1.15, 1.45)
    azimuths: int = 12
    eye_height_deltas_m: tuple[float, ...] = (-0.10, -0.04, 0.02, 0.12, 0.26)
    eye_z_min_m: float = 0.12
    eye_z_max_m: float = 0.95
    base_z_m: float = 0.30
    max_targets: int = 6
    cluster_size_m: float = 0.18
    max_candidates: int = 240
    min_cells_for_lattice: int = 12

    def __post_init__(self) -> None:
        if not np.isfinite(self.standoff_m) or self.standoff_m <= 0.0:
            raise ValueError("standoff_m must be finite and > 0")
        if not self.base_radii_m or any(not (r > 0.0) for r in self.base_radii_m):
            raise ValueError("base_radii_m must be a non-empty tuple of positive radii")
        if int(self.azimuths) < 4:
            raise ValueError("azimuths must be >= 4")
        if not self.eye_height_deltas_m:
            raise ValueError("eye_height_deltas_m must be non-empty")
        if not (np.isfinite(self.eye_z_min_m) and np.isfinite(self.eye_z_max_m)):
            raise ValueError("eye_z bounds must be finite")
        if not self.eye_z_min_m < self.eye_z_max_m:
            raise ValueError("require eye_z_min_m < eye_z_max_m")
        if int(self.max_targets) < 1:
            raise ValueError("max_targets must be >= 1")
        if int(self.max_candidates) < 1:
            raise ValueError("max_candidates must be >= 1")
        if int(self.min_cells_for_lattice) < 1:
            raise ValueError("min_cells_for_lattice must be >= 1")


def classify_family(theta_rad: float, eye_height_delta_m: float) -> str:
    """Family of one lattice point, from the azimuth of the base station."""
    lateral = abs(math.sin(float(theta_rad)))
    if lateral >= math.cos(math.radians(_SIDE_HALF_ANGLE_DEG)) and (
        float(eye_height_delta_m) <= _SIDE_MAX_DELTA_M
    ):
        return FAMILY_SIDE_LOW
    if float(eye_height_delta_m) <= _UNDER_MAX_DELTA_M:
        return FAMILY_UNDER_LOW
    if float(eye_height_delta_m) >= _HIGH_MIN_DELTA_M:
        return FAMILY_HIGH
    return FAMILY_LEVEL


def _add_extreme_targets(targets: np.ndarray, surface: np.ndarray, size_m: float, max_targets: int) -> np.ndarray:
    """Append current-map bbox extremes so unobserved ends can enter the pool.

    The extreme is computed from the *current* target map, never from GT.  A
    target at the observed +X end lets the camera stand behind that end and
    look back across the unobserved nose; without this the cluster centroids
    stay in the middle of the already-mapped surface.
    """
    out = [np.asarray(t, dtype=np.float64).copy() for t in targets]
    pts = np.asarray(surface, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.asarray(out, dtype=np.float64)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    centre = np.median(pts, axis=0)
    candidates = []
    for axis in range(3):
        for end in (lo[axis], hi[axis]):
            t = centre.copy()
            t[axis] = float(end)
            candidates.append(t)
    for t in candidates:
        if all(np.linalg.norm(t - u) > float(size_m) for u in out):
            out.append(t)
        if len(out) >= int(max_targets) + 6:
            break
    return np.asarray(out, dtype=np.float64)


def group_key(candidate: ViewCandidate) -> str:
    """Feedback key for zero-gain pruning, finer than ``ViewCandidate.group_id``.

    ``group_id`` groups by ``(target, radius)``, which is too coarse once
    families exist: a zero-gain underside view must not retire the flank views
    at the same radius.  Callers should add this key (or the candidate id) to
    ``failed_keys``.
    """
    target_index = candidate.metadata.get("target_index", -1)
    family = candidate.metadata.get("family", candidate.kind)
    return f"m2b1_g{target_index}:{family}"


def generate_view_pool(
    target_map: VoxelMap,
    *,
    config: LowAngleConfig | None = None,
    base_config: CandidateConfig | None = None,
    visited_keys=(),
    failed_keys=(),
    env_map: VoxelMap | None = None,
) -> list[ViewCandidate]:
    """Return a fresh candidate pool for the current target map.

    When the target map holds fewer than ``min_cells_for_lattice`` cells the
    legacy bootstrap pool from :func:`m2b.nbv.candidates.generate_candidates` is
    returned unchanged, so a cold start still gets its first three views.
    """
    if not isinstance(target_map, VoxelMap):
        raise TypeError("target_map must be a VoxelMap")
    cfg = config or LowAngleConfig()
    visited = set(visited_keys)
    failed = set(failed_keys)
    frontier = target_map.frontier_cells()
    cells = frontier if frontier.shape[0] else target_map.surface_points()
    if int(cells.shape[0]) < int(cfg.min_cells_for_lattice):
        return generate_candidates(
            target_map,
            config=base_config or CandidateConfig(),
            visited_keys=visited,
            failed_keys=failed,
        )

    centre = _workspace_centre(target_map, base_config or CandidateConfig())
    targets = _cluster_centres(cells, cfg.cluster_size_m, cfg.max_targets)
    targets = _add_extreme_targets(targets, target_map.surface_points(), cfg.cluster_size_m, cfg.max_targets)
    azimuths = max(4, int(cfg.azimuths))
    buckets: dict[tuple[str, int], list[ViewCandidate]] = {}

    for target_index, target in enumerate(targets):
        target = np.asarray(target, dtype=np.float64)
        target[2] = max(float(target[2]), 0.05)
        # Delta outermost keeps the lowest elevations first inside a bucket and
        # makes both flanks of a family appear before a second radius does.
        for delta in cfg.eye_height_deltas_m:
            delta = float(delta)
            eye_z = float(np.clip(target[2] + delta, cfg.eye_z_min_m, cfg.eye_z_max_m))
            for ai in range(azimuths):
                theta = 2.0 * math.pi * ai / azimuths
                ux, uy = math.cos(theta), math.sin(theta)
                family = classify_family(theta, delta)
                bucket = f"m2b1_g{target_index}:{family}"
                for radius in cfg.base_radii_m:
                    radius = float(radius)
                    base_x = float(centre[0] + radius * ux)
                    base_y = float(centre[1] + radius * uy)
                    d = target[:2] - np.array([base_x, base_y], dtype=np.float64)
                    dist = float(np.linalg.norm(d))
                    if dist < 1e-6:
                        continue
                    d /= dist
                    eye = np.array(
                        [
                            target[0] - cfg.standoff_m * d[0],
                            target[1] - cfg.standoff_m * d[1],
                            eye_z,
                        ],
                        dtype=np.float64,
                    )
                    cid = (
                        f"m2b1_t{target_index}_{family}"
                        f"_r{radius:.2f}_a{ai:02d}_d{delta:+.2f}"
                    )
                    if cid in visited or cid in failed or bucket in failed:
                        continue
                    if env_map is not None and _inside_surface(env_map, eye):
                        continue
                    yaw = float(math.atan2(target[1] - base_y, target[0] - base_x))
                    camera = camera_optical_from_look_at(eye, target)
                    candidate = ViewCandidate(
                        candidate_id=cid,
                        base_pose=_base_pose(base_x, base_y, yaw, cfg.base_z_m),
                        camera_pose=camera,
                        target_world=target.copy(),
                        kind=family,
                        metadata={
                            "target_index": target_index,
                            "family": family,
                            "azimuth_index": ai,
                            "azimuth_rad": float(theta),
                            "radius_m": radius,
                            "camera_height_m": float(eye[2] - target[2]),
                            "eye_height_delta_m": delta,
                            "elevation_deg": float(
                                math.degrees(
                                    math.atan2(eye[2] - target[2], cfg.standoff_m)
                                )
                            ),
                            "standoff_m": float(cfg.standoff_m),
                            "base_xy": (base_x, base_y),
                        },
                    )
                    buckets.setdefault((family, target_index), []).append(candidate)

    # Whole-body overview family: target the workspace centre and stand far
    # enough outside that the 1.7 m fuselage fits.  Surface-cluster targets are
    # excellent for local frontier completion but frame only a patch when the
    # camera is 0.55 m from a large nose; the audit's nose/left coverage gap
    # needs these wider views.
    overview_index = len(targets)
    overview_group = f"m2b1_g{overview_index}:{FAMILY_OVERVIEW}"
    for delta in (-0.12, 0.02, 0.20):
        eye_z = float(np.clip(centre[2] + delta, cfg.eye_z_min_m, cfg.eye_z_max_m))
        for ai in range(azimuths):
            theta = 2.0 * math.pi * ai / azimuths
            ux, uy = math.cos(theta), math.sin(theta)
            base_x = float(centre[0] + 1.00 * ux)
            base_y = float(centre[1] + 1.00 * uy)
            eye = np.array(
                [centre[0] + 0.80 * ux, centre[1] + 0.80 * uy, eye_z],
                dtype=np.float64,
            )
            cid = f"m2b1_overview_a{ai:02d}_d{delta:+.2f}"
            if cid in visited or cid in failed or overview_group in failed:
                continue
            if env_map is not None and _inside_surface(env_map, eye):
                continue
            yaw = float(math.atan2(centre[1] - base_y, centre[0] - base_x))
            candidate = ViewCandidate(
                candidate_id=cid,
                base_pose=_base_pose(base_x, base_y, yaw, cfg.base_z_m),
                camera_pose=camera_optical_from_look_at(eye, centre),
                target_world=np.asarray(centre, dtype=np.float64).copy(),
                kind=FAMILY_OVERVIEW,
                metadata={
                    "target_index": overview_index,
                    "family": FAMILY_OVERVIEW,
                    "azimuth_index": ai,
                    "azimuth_rad": float(theta),
                    "radius_m": 1.35,
                    "camera_height_m": float(eye_z - centre[2]),
                    "eye_height_delta_m": float(delta),
                    "elevation_deg": float(math.degrees(math.atan2(eye_z - centre[2], 1.15))),
                    "base_xy": (base_x, base_y),
                },
            )
            buckets.setdefault((FAMILY_OVERVIEW, overview_index), []).append(candidate)

    # Section views: camera outside one flank, aiming at the body centre at a
    # station along the fuselage.  This is the reachable counterpart of the
    # wide overview: base and eye stay within the UR10e annulus while covering
    # a full cross-section instead of a 0.55 m patch.
    section_index = len(targets) + 1
    section_group = f"m2b1_g{section_index}:{FAMILY_SECTION}"
    for xs in (-0.55, 0.0, 0.55):
        for sign in (-1.0, 1.0):
            tx = float(centre[0] + xs)
            target = np.array([tx, float(centre[1]), float(centre[2] + 0.05)])
            base_y = float(centre[1] + sign * 0.95)
            eye = np.array([tx, float(centre[1] + sign * 0.65), target[2] + 0.06])
            cid = f"m2b1_section_x{xs:+.2f}_s{sign:+.0f}"
            if cid in visited or cid in failed or section_group in failed:
                continue
            yaw = float(math.atan2(target[1] - base_y, 0.0))
            candidate = ViewCandidate(
                candidate_id=cid,
                base_pose=_base_pose(tx, base_y, yaw, cfg.base_z_m),
                camera_pose=camera_optical_from_look_at(eye, target),
                target_world=target.copy(),
                kind=FAMILY_SECTION,
                metadata={
                    "target_index": section_index,
                    "family": FAMILY_SECTION,
                    "azimuth_index": 9 if sign > 0 else 3,
                    "azimuth_rad": 0.5 * math.pi if sign > 0 else 1.5 * math.pi,
                    "radius_m": 1.15,
                    "camera_height_m": float(eye[2] - target[2]),
                    "eye_height_delta_m": float(eye[2] - target[2]),
                    "base_xy": (tx, base_y),
                },
            )
            buckets.setdefault((FAMILY_SECTION, section_index), []).append(candidate)

    # Interleave both families and targets.  The previous family-only
    # round-robin still let target 0 fill all 60 slots when it had >= 15
    # candidates per family; the audit found 240/240 stored candidates on t0.
    bucket_keys = sorted(
        buckets,
        key=lambda key: (
            0 if key[0] in (FAMILY_OVERVIEW, FAMILY_SECTION) else 1,
            key[1],
            FAMILIES.index(key[0]),
        ),
    )
    ordered: list[ViewCandidate] = []
    rank = 0
    while len(ordered) < int(cfg.max_candidates):
        added = False
        for key in bucket_keys:
            bucket = buckets[key]
            if rank < len(bucket):
                ordered.append(bucket[rank])
                added = True
                if len(ordered) >= int(cfg.max_candidates):
                    break
        if not added:
            break
        rank += 1
    return ordered


def _inside_surface(map_: VoxelMap, point) -> bool:
    flat, inside = map_._flat(np.asarray(point, dtype=np.float64).reshape(1, 3))
    return bool(inside[0] and map_.state[flat[0]] == SURFACE)


def _base_pose(x: float, y: float, yaw: float, z: float) -> Transform:
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return Transform(rotation, np.array([x, y, z], dtype=np.float64), BASE_FRAME, WORLD_FRAME)
