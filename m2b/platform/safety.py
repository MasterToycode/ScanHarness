"""Shared geometric safety checks for every policy's camera action.

This module is intentionally simulator-agnostic: it consumes the *online*
observed geometry (target/environment surface points) and the robot's known
base pose, never the GT mesh.  It is called once from the simulator's action
entry point, so Local Greedy, MockVLM and any future VLM/VLA policy cannot
bypass the same checks.

The check is a low-cost conservative filter, not a complete collision proof:
known-surface clearance, camera work distance, *observed-solid enclosure* and
*line-of-sight blockage* are checked; full arm mesh self-collision and
continuous path collision are explicitly out of scope and reported as
limitations.

Everything here is derived from the online occupancy grid at run time.  There is
no per-object constant: the only metric lengths are the camera body's own
clearance (a robot property) and the probe length, so the same code applies to a
0.3 m mug and a 1.8 m fuselage.  UNKNOWN voxels are *not* treated as free: a
camera inside an unobserved solid is caught by the enclosure test, which needs
no object knowledge at all.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from rgbd_recon.transforms import Transform

try:  # pragma: no cover - import shape only
    from ..mapping.voxel_map import SURFACE, VoxelMap
except Exception:  # pragma: no cover - keeps the module importable standalone
    SURFACE = 2
    VoxelMap = Any  # type: ignore[assignment,misc]

_PROBE_DIRECTIONS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def add_safety_filter_args(parser: argparse.ArgumentParser, *, default: bool = True) -> None:
    """Register ``--safety-filter/--no-safety-filter`` on any episode entry point.

    Shared so a new entry point cannot silently inherit "safety off": the flag
    is on by default and the opt-out is explicit and logged.
    """

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--safety-filter",
        dest="safety_filter",
        action="store_true",
        help="reject camera poses that violate observed clearance (default: on)",
    )
    group.add_argument(
        "--no-safety-filter",
        dest="safety_filter",
        action="store_false",
        help="disable the camera clearance gate (reproduces pre-2026-11 behaviour)",
    )
    parser.set_defaults(safety_filter=bool(default))


@dataclass(frozen=True)
class ViewSafetyConfig:
    enabled: bool = False
    clearance_m: float = 0.12
    min_work_distance_m: float = 0.15
    max_work_distance_m: float = 2.00
    base_radius_m: float = 0.30
    base_height_m: float = 0.45
    require_known_geometry: bool = False
    # -- occupancy-grid checks (object-agnostic; lengths are camera-scale only) --
    enclosure_min_hits: int = 5
    enclosure_probe_m: float = 2.00
    segment_end_margin_m: float = 0.15
    unknown_clearance_m: float = 0.0

    def __post_init__(self) -> None:
        if self.clearance_m < 0.0:
            raise ValueError("clearance_m must be non-negative")
        if self.min_work_distance_m <= 0.0:
            raise ValueError("min_work_distance_m must be positive")
        if self.max_work_distance_m <= self.min_work_distance_m:
            raise ValueError("max_work_distance_m must exceed min")
        if self.base_radius_m <= 0.0 or self.base_height_m <= 0.0:
            raise ValueError("base dimensions must be positive")
        if not 0 <= int(self.enclosure_min_hits) <= len(_PROBE_DIRECTIONS):
            raise ValueError("enclosure_min_hits must be within the probe count")
        if self.enclosure_probe_m <= 0.0:
            raise ValueError("enclosure_probe_m must be positive")
        if self.segment_end_margin_m < 0.0:
            raise ValueError("segment_end_margin_m must be non-negative")
        if self.unknown_clearance_m < 0.0:
            raise ValueError("unknown_clearance_m must be non-negative")


@dataclass(frozen=True)
class ViewSafetyResult:
    ok: bool
    reason: str | None
    clearance_m: float | None
    work_distance_m: float | None
    known_geometry: bool
    detail: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "reason": self.reason,
            "clearance_m": None if self.clearance_m is None else float(self.clearance_m),
            "work_distance_m": (
                None if self.work_distance_m is None else float(self.work_distance_m)
            ),
            "known_geometry": bool(self.known_geometry),
            "detail": dict(self.detail),
        }


def _flat_indices(grid: "VoxelMap", points: np.ndarray) -> np.ndarray:
    """Flat voxel index per world point, ``-1`` when the point is outside."""

    idx = np.floor((np.asarray(points, dtype=np.float64) - grid.lo) / grid.res).astype(np.int64)
    inside = np.all((idx >= 0) & (idx < np.asarray(grid.dims, dtype=np.int64)), axis=1)
    flat = np.full(idx.shape[0], -1, dtype=np.int64)
    if bool(np.any(inside)):
        flat[inside] = np.ravel_multi_index(idx[inside].T, tuple(int(v) for v in grid.dims))
    return flat


def _states_at(grid: "VoxelMap", points: np.ndarray) -> np.ndarray:
    flat = _flat_indices(grid, points)
    states = np.full(flat.shape[0], -1, dtype=np.int64)
    valid = flat >= 0
    if bool(np.any(valid)):
        states[valid] = grid.state[flat[valid]].astype(np.int64)
    return states


def _ray_hits_surface(
    grid: "VoxelMap", origin: np.ndarray, direction: np.ndarray, max_distance_m: float
) -> bool:
    """True when the ray starting *just past* ``origin`` meets a SURFACE voxel."""

    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm <= 1e-9:
        return False
    unit = np.asarray(direction, dtype=np.float64) / norm
    step = max(float(grid.res) * 0.5, 1e-3)
    # Start one voxel out so the voxel the camera already occupies cannot count.
    distances = np.arange(float(grid.res), float(max_distance_m) + step * 0.5, step)
    if distances.size == 0:
        return False
    samples = np.asarray(origin, dtype=np.float64)[None, :] + distances[:, None] * unit[None, :]
    return bool(np.any(_states_at(grid, samples) == int(SURFACE)))


def _segment_hits_surface(
    grid: "VoxelMap",
    start: np.ndarray,
    end: np.ndarray,
    *,
    end_margin_m: float,
) -> bool:
    """True when the look-at segment runs through an observed solid.

    Stops ``end_margin_m`` short of ``end`` because a look-at point sits *on* (or
    one voxel behind) the surface by construction: a ray that only meets a solid
    in the last camera-scale margin is approaching its target, not blocked by it.
    """

    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    delta = end - start
    distance = float(np.linalg.norm(delta))
    if not np.isfinite(distance) or distance <= 1e-9:
        return False
    usable = distance - float(end_margin_m)
    step = max(float(grid.res) * 0.5, 1e-3)
    distances = np.arange(max(step, float(grid.res)), usable, step)
    if distances.size == 0:
        return False
    samples = start[None, :] + (distances / distance)[:, None] * delta[None, :]
    return bool(np.any(_states_at(grid, samples) == int(SURFACE)))


class ViewSafetyValidator:
    """Shared camera-pose safety filter."""

    def __init__(self, config: ViewSafetyConfig | None = None) -> None:
        self.config = config or ViewSafetyConfig()

    def validate_camera(
        self,
        camera_pose: Transform,
        *,
        obstacle_points: np.ndarray | None = None,
        target_world: tuple[float, float, float] | np.ndarray | None = None,
        base_pose: Transform | None = None,
        occupancy: "VoxelMap | None" = None,
    ) -> ViewSafetyResult:
        if not isinstance(camera_pose, Transform):
            raise TypeError("camera_pose must be a Transform")
        if camera_pose.from_frame != "camera_optical" or camera_pose.to_frame != "world":
            raise ValueError("camera_pose must be camera_optical -> world")
        cfg = self.config
        eye = np.asarray(camera_pose.translation, dtype=np.float64).reshape(3)
        detail: dict[str, Any] = {
            "config": {
                "clearance_m": float(cfg.clearance_m),
                "min_work_distance_m": float(cfg.min_work_distance_m),
                "max_work_distance_m": float(cfg.max_work_distance_m),
            }
        }

        work_distance = None
        if target_world is not None:
            target = np.asarray(target_world, dtype=np.float64).reshape(3)
            work_distance = float(np.linalg.norm(target - eye))
            detail["target_world"] = [float(v) for v in target]
            detail["work_distance_m"] = work_distance
            if work_distance < cfg.min_work_distance_m:
                return ViewSafetyResult(
                    False, "target_too_close", None, work_distance, False, detail
                )
            if work_distance > cfg.max_work_distance_m:
                return ViewSafetyResult(
                    False, "target_too_far", None, work_distance, False, detail
                )

        if base_pose is not None:
            base_xy = np.asarray(base_pose.translation, dtype=np.float64)[:2]
            if (
                abs(float(eye[2] - base_pose.translation[2])) <= cfg.base_height_m
                and float(np.linalg.norm(eye[:2] - base_xy)) < cfg.base_radius_m + cfg.clearance_m
            ):
                return ViewSafetyResult(
                    False, "camera_inside_base", None, work_distance, True, detail
                )

        points = None if obstacle_points is None else np.asarray(obstacle_points, dtype=np.float64)
        known = points is not None and points.ndim == 2 and points.shape[0] > 0
        clearance = None
        if known:
            assert points is not None
            if points.shape[1] != 3:
                raise ValueError("obstacle_points must be (N, 3)")
            try:
                from scipy.spatial import cKDTree

                clearance = float(cKDTree(points).query(eye, k=1)[0])
            except Exception:
                clearance = float(np.min(np.linalg.norm(points - eye[None, :], axis=1)))
            detail["nearest_point"] = [float(v) for v in points[int(np.argmin(np.linalg.norm(points - eye[None, :], axis=1)))]]
            detail["clearance_m"] = clearance
        else:
            detail["known_geometry"] = False
            if cfg.require_known_geometry:
                return ViewSafetyResult(
                    False, "no_known_geometry", None, work_distance, False, detail
                )

        # -- occupancy-grid checks: no per-object constant anywhere here ------
        if occupancy is not None:
            eye_state = _states_at(occupancy, eye[None, :])[0]
            detail["eye_voxel_state"] = int(eye_state)
            if int(eye_state) == int(SURFACE):
                return ViewSafetyResult(
                    False, "camera_inside_surface", clearance, work_distance, True, detail
                )
            hits = 0
            for direction in _PROBE_DIRECTIONS:
                if _ray_hits_surface(occupancy, eye, direction, float(cfg.enclosure_probe_m)):
                    hits += 1
            detail["enclosure_hits"] = int(hits)
            detail["enclosure_probes"] = int(len(_PROBE_DIRECTIONS))
            if hits >= int(cfg.enclosure_min_hits):
                # The camera stands inside a closed observed shell: the pixel it
                # would capture from there is a wall, not the target.
                return ViewSafetyResult(
                    False, "camera_enclosed_by_surface", clearance, work_distance, True, detail
                )
            if target_world is not None and _segment_hits_surface(
                occupancy,
                eye,
                np.asarray(target_world, dtype=np.float64).reshape(3),
                end_margin_m=float(cfg.segment_end_margin_m),
            ):
                return ViewSafetyResult(
                    False, "view_blocked_by_surface", clearance, work_distance, True, detail
                )
            if (
                float(cfg.unknown_clearance_m) > 0.0
                and int(eye_state) < 0
                and (clearance is None or clearance < float(cfg.unknown_clearance_m))
            ):
                return ViewSafetyResult(
                    False, "camera_in_unobserved_space", clearance, work_distance, known, detail
                )

        if known and clearance is not None and clearance < float(cfg.clearance_m):
            return ViewSafetyResult(
                False, "camera_too_close", clearance, work_distance, True, detail
            )

        return ViewSafetyResult(
            True,
            None,
            clearance,
            work_distance,
            known,
            detail,
        )
