"""Dynamic next-best-view candidate generation from the current map only.

Candidates are regenerated every iteration; nothing here stores a schedule.
Ground truth is never read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from rgbd_recon.robot.camera_mount import camera_optical_from_look_at
from rgbd_recon.transforms import Transform

from ..mapping.voxel_map import VoxelMap


@dataclass(frozen=True)
class CandidateConfig:
    standoff_m: float = 0.55
    standoff_min_m: float = 0.35
    standoff_max_m: float = 0.85
    base_radii_m: tuple[float, ...] = (1.25, 1.50)
    base_azimuths: int = 8
    max_targets: int = 8
    cluster_size_m: float = 0.18
    max_candidates: int = 80
    camera_height_m: float = 0.10
    camera_heights_m: tuple[float, ...] = (0.10, 0.30)
    base_z_m: float = 0.30
    workspace_hint_center_m: tuple[float, float, float] = (0.0, 0.0, 0.30)
    workspace_hint_extent_m: tuple[float, float, float] = (1.8, 0.4, 0.4)


@dataclass
class ViewCandidate:
    candidate_id: str
    base_pose: Transform
    camera_pose: Transform
    target_world: np.ndarray
    kind: str = "frontier"
    metadata: dict = field(default_factory=dict)

    @property
    def base_xy(self) -> np.ndarray:
        return np.asarray(self.base_pose.translation[:2], dtype=np.float64)

    @property
    def group_id(self) -> str:
        return f"g{self.metadata.get('target_index', -1)}:{float(self.metadata.get('radius_m', 0.0)):.2f}"


def _cluster_centres(points: np.ndarray, size_m: float, max_clusters: int) -> np.ndarray:
    """Greedy spatial clustering; deterministic and dependency-free."""
    if points.size == 0:
        return np.zeros((0, 3))
    remaining = np.asarray(points, dtype=np.float64).copy()
    centres: list[np.ndarray] = []
    while remaining.shape[0] and len(centres) < int(max_clusters):
        c = remaining.mean(axis=0)
        centres.append(c)
        d = np.linalg.norm(remaining - c, axis=1)
        keep = d > float(size_m)
        if not np.any(keep):
            break
        remaining = remaining[keep]
    return np.asarray(centres)


def _workspace_centre(map: VoxelMap, cfg: CandidateConfig) -> np.ndarray:
    pts = map.surface_points()
    if pts.shape[0] >= 20:
        return np.median(pts, axis=0)
    return np.asarray(cfg.workspace_hint_center_m, dtype=np.float64)


def generate_candidates(
    map: VoxelMap,
    *,
    config: CandidateConfig | None = None,
    visited_keys: Iterable[str] = (),
    failed_keys: Iterable[str] = (),
) -> list[ViewCandidate]:
    """Return a fresh candidate pool around current frontier/surface clusters."""
    cfg = config or CandidateConfig()
    visited = set(visited_keys)
    failed = set(failed_keys)
    centre = _workspace_centre(map, cfg)

    frontier = map.frontier_cells()
    if frontier.shape[0] >= 12:
        targets = _cluster_centres(frontier, cfg.cluster_size_m, cfg.max_targets)
        kind = "frontier"
    else:
        surf = map.surface_points()
        if surf.shape[0] >= 12:
            targets = _cluster_centres(surf, cfg.cluster_size_m, cfg.max_targets)
            kind = "surface"
        else:
            ext = np.asarray(cfg.workspace_hint_extent_m, dtype=np.float64)
            targets = np.asarray(
                [
                    centre + np.array([0.0, 0.0, 0.0]),
                    centre + np.array([0.5 * ext[0], 0.0, 0.0]),
                    centre + np.array([-0.5 * ext[0], 0.0, 0.0]),
                ],
                dtype=np.float64,
            )
            kind = "bootstrap"

    candidates: list[ViewCandidate] = []
    for ti, target in enumerate(targets):
        # Keep targets above the floor and within the workspace hint.
        target = np.asarray(target, dtype=np.float64)
        target[2] = max(target[2], 0.05)
        for radius in cfg.base_radii_m:
            for ai in range(max(1, int(cfg.base_azimuths))):
                theta = 2.0 * np.pi * ai / max(1, int(cfg.base_azimuths))
                bx = float(centre[0] + radius * np.cos(theta))
                by = float(centre[1] + radius * np.sin(theta))
                yaw = float(np.arctan2(target[1] - by, target[0] - bx))
                base = _yaw_transform(bx, by, yaw, cfg.base_z_m)
                for height in cfg.camera_heights_m:
                    cid = f"t{ti}_{kind}_r{radius:.2f}_a{ai:02d}_h{height:.2f}"
                    group = f"g{ti}:{radius:.2f}:{height:.2f}"
                    if cid in visited or cid in failed or group in failed:
                        continue
                    # Camera sits between the base and the target, looking at it.
                    d = target[:2] - np.array([bx, by])
                    n = float(np.linalg.norm(d))
                    if n < 1e-6:
                        continue
                    d = d / n
                    eye = np.array(
                        [
                            target[0] - cfg.standoff_m * d[0],
                            target[1] - cfg.standoff_m * d[1],
                            target[2] + height,
                        ],
                        dtype=np.float64,
                    )
                    cam = camera_optical_from_look_at(eye, target)
                    candidates.append(
                        ViewCandidate(
                            candidate_id=cid,
                            base_pose=base,
                            camera_pose=cam,
                            target_world=target.copy(),
                            kind=kind,
                            metadata={
                                "target_index": ti,
                                "azimuth_index": ai,
                                "radius_m": radius,
                                "camera_height_m": height,
                            },
                        )
                    )
    # Prefer a spread of targets, not only the first cluster.
    candidates.sort(
        key=lambda c: (
            c.metadata["target_index"],
            c.metadata["radius_m"],
            c.metadata["camera_height_m"],
            c.metadata["azimuth_index"],
        )
    )
    return candidates[: int(cfg.max_candidates)]


def _yaw_transform(x: float, y: float, yaw: float, z: float) -> Transform:
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Transform(R, np.array([x, y, z], dtype=np.float64), "mobile_base", "world")

