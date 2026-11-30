"""Passive physical-clearance audit for one executed scan step.

This module is **pure NumPy** (no Isaac / Omni / Open3D) so it can run in unit
tests and offline replays.  :func:`audit_step` measures how close the wrist
camera, the arm links and the mobile base are to the already-observed surface
voxels, and reports penetration.  It is a *monitor*: it returns numbers and
never raises on missing geometry, gates an action, or feeds a policy.

Geometry conventions
--------------------
* Distances are Euclidean unsigned distances to the nearest supplied surface
  point (the same quantity ``scripts/audit_m5_clearance.py`` gets from
  ``trimesh.ProximityQuery.on_surface`` for the offline GT mesh).
* Each arm part is a **sphere** with a conservative nominal UR10e radius from
  :data:`LINK_RADII_M`.  ``joint_origins_base`` holds the sphere centres in
  the mobile-base frame, in :data:`PART_ORDER` order: the shoulder / elbow /
  wrist entries are joint-axis origins, while ``upper_arm`` and ``forearm``
  are the midpoints of the two long links (so the long bones are covered, not
  just the joints).  These are *nominal* radii, not a measured collision mesh;
  see ``docs/M5_PHYSICAL_AUDIT_20261130.md``.
* ``base_height_m`` is the chassis height band used for the base check; the
  base is treated as a cylinder of radius :data:`BASE_RADIUS_M` around the
  ``world_from_base`` translation.  Surface points below
  :data:`BASE_BAND_FLOOR_M` are ignored (they are the observed floor, not an
  obstacle), matching :meth:`m2b.mapping.target_env.TargetEnvMap.obstacle_points`.
  The chassis number is **diagnostic only** (``base_clear_m`` /
  ``base_violation``): it never enters ``min_clear_m``, ``penetration_m`` or
  ``violations``, because the environment layer also holds whatever the wrist
  camera saw of the robot's own body.

A negative clearance means the sphere/cylinder overlaps the observed surface.
Only overlaps deeper than :data:`VIOLATION_EPS_M` are listed in ``violations``
so millimetre-scale voxel noise does not produce a wall of false positives.
"""

from __future__ import annotations

import math

import numpy as np

CAMERA_RADIUS_M = 0.05
#: Conservative nominal UR10e collision radii around each audit sphere centre.
LINK_RADII_M: dict[str, float] = {
    "shoulder": 0.11,
    "elbow": 0.08,
    "upper_arm": 0.065,
    "forearm": 0.055,
    "wrist1": 0.05,
    "wrist2": 0.05,
    "wrist3": 0.045,
}
#: Overlaps shallower than this (metres) are treated as voxel/pose noise.
VIOLATION_EPS_M = 0.005

#: Row order expected in ``joint_origins_base``.
PART_ORDER: tuple[str, ...] = (
    "shoulder",
    "elbow",
    "upper_arm",
    "forearm",
    "wrist1",
    "wrist2",
    "wrist3",
)
#: Carter mobile-base nominal footprint radius (robot property, not object size).
BASE_RADIUS_M = 0.30
#: Height below which surface points are treated as the observed floor.
BASE_BAND_FLOOR_M = 0.05

#: Surface points are processed in chunks of this size to bound the K x N matrix.
_DISTANCE_CHUNK = 2048

if len(PART_ORDER) != len(LINK_RADII_M):  # pragma: no cover - constant contract
    raise AssertionError("PART_ORDER and LINK_RADII_M must describe the same parts")


def _as_finite_array(value, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_points(value, name: str, *, max_rows: int | None = None) -> np.ndarray:
    """Return ``(N, 3)`` float64 points; empty inputs become a ``(0, 3)`` array."""

    arr = _as_finite_array(value, name)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}")
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}")
    if max_rows is not None and arr.shape[0] > max_rows:
        raise ValueError(
            f"{name} has {arr.shape[0]} rows; expected at most {max_rows} "
            "(one sphere per entry in PART_ORDER)"
        )
    return arr


def _nearest_distance(point: np.ndarray, surface_points: np.ndarray) -> float:
    """Euclidean distance from one 3-D point to the nearest surface point."""

    point = np.asarray(point, dtype=np.float64)
    best_sq = math.inf
    point_sq = float(point @ point)
    for start in range(0, surface_points.shape[0], _DISTANCE_CHUNK):
        chunk = surface_points[start : start + _DISTANCE_CHUNK]
        # ||c - p||^2 = c.c - 2 c.p + p.p, computed without a (K, N, 3) tensor.
        dist_sq = np.einsum("ij,ij->i", chunk, chunk) - 2.0 * (chunk @ point) + point_sq
        best_sq = min(best_sq, float(np.min(dist_sq)))
    return math.sqrt(max(best_sq, 0.0))


def _clearance(
    centre: np.ndarray,
    radius_m: float,
    surface_points: np.ndarray,
) -> float:
    """Signed clearance of one audit sphere: distance to surface minus radius."""

    return _nearest_distance(centre, surface_points) - float(radius_m)


def _base_clearance(
    surface_points: np.ndarray,
    base_pose_matrix: np.ndarray,
    base_height_m: float,
) -> float | None:
    """Horizontal clearance of the cylindrical chassis footprint.

    ``None`` means the observed map has no surface in the chassis height band,
    so the clearance is unknown rather than infinite (never fabricate a value).
    """

    base_xyz = base_pose_matrix[:3, 3]
    z_hi = float(base_xyz[2]) + float(base_height_m)
    band = surface_points[
        (surface_points[:, 2] >= BASE_BAND_FLOOR_M)
        & (surface_points[:, 2] <= z_hi)
    ]
    if band.shape[0] == 0:
        return None
    horizontal = np.hypot(band[:, 0] - base_xyz[0], band[:, 1] - base_xyz[1])
    return float(np.min(horizontal)) - BASE_RADIUS_M


def audit_step(
    *,
    step: int,
    surface_points: "np.ndarray",
    camera_xyz: "np.ndarray",
    joint_origins_base: "np.ndarray",
    base_pose_matrix: "np.ndarray",
    base_height_m: float = 0.24,
    base_obstacle_points: "np.ndarray | None" = None,
    link_points: "Mapping[str, np.ndarray] | None" = None,
) -> dict:
    """Measure camera / link / base clearance against observed surface points.

    Parameters
    ----------
    step:
        Caller's step label; copied into the result unchanged.
    surface_points:
        ``(N, 3)`` observed **target** surface voxel centres in world
        coordinates.  An empty array is a valid "no map yet" input: every
        clearance is ``None`` and no violation is fabricated.
    camera_xyz:
        ``(3,)`` wrist-camera position in world coordinates.
    joint_origins_base:
        ``(K, 3)`` arm audit-sphere centres in the mobile-base frame, ordered
        as :data:`PART_ORDER`; ``K == 0`` is allowed (link clearance unknown).
        They are mapped to the world with ``base_pose_matrix`` before measuring,
        as are the ``link_points`` below.
    base_pose_matrix:
        ``(4, 4)`` ``world_from_base`` transform.
    base_height_m:
        Chassis height band above the base origin.
    link_points:
        Optional mapping ``part -> (P, 3)`` interior samples along that link,
        in the mobile-base frame.  Capsules, not spheres: a thin forearm can
        pass through a wing while both end joints stay clear (0.1 mm axis
        clearance at 55 mm radius, 2026-11-30).  Parts are merged with the
        sphere results by taking the smaller clearance.
    base_obstacle_points:
        Optional ``(M, 3)`` obstacle points for the chassis check.  When
        omitted the target surface is reused.  The chassis result is a
        **diagnostic**: it is never folded into ``min_clear_m`` /
        ``penetration_m`` / ``violations`` because the environment layer can
        contain the robot's own observed body, which would fake a collision.

    Returns
    -------
    dict
        ``step``, ``camera_clear_m``, ``link_clear_m``, ``min_clear_m``,
        ``penetration_m``, ``violations``, ``n_surface_points`` plus the
        diagnostic ``base_clear_m`` / ``base_violation``.  Clearances are
        ``None`` when the corresponding geometry or the observed surface is
        unavailable; ``penetration_m`` is ``max(0, -min_clear_m)`` (``None``
        when nothing is measurable).
    """

    step_value = int(step)
    surface = _as_points(surface_points, "surface_points")
    camera = _as_finite_array(camera_xyz, "camera_xyz")
    if camera.shape != (3,):
        raise ValueError(f"camera_xyz must have shape (3,), got {camera.shape}")
    origins = _as_points(
        joint_origins_base, "joint_origins_base", max_rows=len(PART_ORDER)
    )
    base_matrix = _as_finite_array(base_pose_matrix, "base_pose_matrix")
    if base_matrix.shape != (4, 4):
        raise ValueError(
            f"base_pose_matrix must have shape (4, 4), got {base_matrix.shape}"
        )
    height = float(base_height_m)
    if not math.isfinite(height) or height < 0.0:
        raise ValueError(f"base_height_m must be finite and >= 0, got {base_height_m!r}")

    result = {
        "step": step_value,
        "camera_clear_m": None,
        "link_clear_m": None,
        "base_clear_m": None,
        "base_violation": False,
        "min_clear_m": None,
        "penetration_m": None,
        "violations": [],
        "n_surface_points": int(surface.shape[0]),
    }
    if surface.shape[0] == 0:
        return result

    # ``joint_origins_base`` / ``link_points`` are in the **mobile-base** frame
    # (the URDF chain has no chassis pose in it) while ``surface_points`` are in
    # the world frame.  Comparing them without this transform reports the arm as
    # buried in the target whenever the base stands 1+ m away: on 2026-11-30 the
    # first live run logged a bogus -5.8 cm upper-arm hit at spawn because of it.
    rotation = base_matrix[:3, :3]
    offset = base_matrix[:3, 3]
    origins = origins @ rotation.T + offset

    measured: list[tuple[str, float]] = []
    camera_clear = _clearance(camera, CAMERA_RADIUS_M, surface)
    result["camera_clear_m"] = camera_clear
    measured.append(("camera", camera_clear))

    link_measured: dict[str, float] = {}
    for index, part in enumerate(PART_ORDER[: origins.shape[0]]):
        link_measured[part] = _clearance(origins[index], LINK_RADII_M[part], surface)
    if link_points:
        for part, samples in link_points.items():
            if part not in LINK_RADII_M:
                raise ValueError(f"unknown link part: {part!r}")
            points = _as_points(samples, f"link_points[{part}]")
            if points.shape[0] == 0:
                continue
            points = points @ rotation.T + offset
            # 20 samples x a few thousand voxels: direct distances are cheaper
            # than a per-point loop and keep this module dependency-free.
            gaps = (
                np.linalg.norm(points[:, None, :] - surface[None, :, :], axis=2).min(axis=1)
                - LINK_RADII_M[part]
            )
            gap = float(gaps.min())
            link_measured[part] = min(link_measured.get(part, math.inf), gap)
    if link_measured:
        result["link_clear_m"] = float(min(link_measured.values()))
        measured.extend(
            (part, link_measured[part]) for part in PART_ORDER if part in link_measured
        )

    base_surface = (
        surface
        if base_obstacle_points is None
        else _as_points(base_obstacle_points, "base_obstacle_points")
    )
    if base_surface.shape[0]:
        base_clear = _base_clearance(base_surface, base_matrix, height)
        result["base_clear_m"] = base_clear
        # Diagnostic only: the env layer may hold the robot's own body, so a
        # chassis number is reported but never promoted to a violation.
        result["base_violation"] = bool(
            base_clear is not None and base_clear < -VIOLATION_EPS_M
        )

    min_clear = min(clear for _, clear in measured)
    result["min_clear_m"] = float(min_clear)
    result["penetration_m"] = float(max(0.0, -min_clear))
    result["violations"] = [
        {"part": part, "clear_m": float(clear), "depth_m": float(-clear)}
        for part, clear in measured
        if clear < -VIOLATION_EPS_M
    ]
    return result
