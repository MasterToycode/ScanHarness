"""Per-frame observation-quality pipeline.

sensor gate -> geometric quality -> cross-view consistency -> per-patch roll-up.

The pipeline never mutates the map and never reads ground truth. Every stage is
optional: a missing/failed stage leaves its section ``None`` and records the
reason in ``unavailable`` instead of inventing numbers.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .contracts import (
    STATUS_DEGRADED,
    STATUS_OK,
    STATUS_UNUSABLE,
    CrossViewReport,
    GeometricQualityReport,
    ObservationQualityReport,
    PatchQualityStats,
    QualityConfig,
    SensorQualityReport,
)
from .crossview import assess_cross_view
from .geometric import assess_geometric_quality
from .sensor import assess_sensor_quality


def _as_matrix(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "matrix") and callable(value.matrix):
        value = value.matrix()
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4):
        raise ValueError(f"expected a 4x4 transform, got {array.shape}")
    return array


def _camera_origin(world_from_camera: np.ndarray) -> np.ndarray:
    return world_from_camera[:3, 3].copy()


def _backproject(
    depth: np.ndarray,
    target_mask: np.ndarray | None,
    intrinsics: Mapping[str, Any],
    world_from_camera: np.ndarray,
    *,
    stride: int,
) -> np.ndarray:
    height, width = depth.shape
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    if target_mask is None:
        rows, cols = np.mgrid[0:height:stride, 0:width:stride]
        valid = np.isfinite(depth[rows, cols]) & (depth[rows, cols] > 0)
        rows, cols = rows[valid], cols[valid]
    else:
        mask = np.asarray(target_mask, dtype=bool)
        rows, cols = np.nonzero(mask)
        keep = (rows % stride == 0) & (cols % stride == 0)
        rows, cols = rows[keep], cols[keep]
        zbuf = depth[rows, cols]
        keep = np.isfinite(zbuf) & (zbuf > 0)
        rows, cols, zbuf = rows[keep], cols[keep], zbuf[keep]
    z = depth[rows, cols].astype(np.float64)
    x = (cols.astype(np.float64) - cx) * z / fx
    y = (rows.astype(np.float64) - cy) * z / fy
    camera_points = np.stack([x, y, z, np.ones_like(z)], axis=1)
    world = camera_points @ world_from_camera.T
    return world[:, :3]


def _pca_normals(points: np.ndarray, *, k: int) -> np.ndarray:
    count = points.shape[0]
    normals = np.full((count, 3), np.nan, dtype=np.float64)
    if count < 3:
        return normals
    kk = int(min(max(3, k), count))
    tree = cKDTree(points)
    _, idx = tree.query(points, k=kk)
    neighbourhoods = points[idx]  # (N, k, 3)
    centred = neighbourhoods - neighbourhoods.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centred, centred) / float(kk)
    _, vectors = np.linalg.eigh(cov)
    normals = vectors[:, :, 0]
    return normals


def _sample_indices(count: int, limit: int, *, seed: int = 0) -> np.ndarray:
    if count <= limit:
        return np.arange(count)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(count, size=limit, replace=False))


def _map_surface(map_object: Any) -> tuple[np.ndarray, np.ndarray | None]:
    surface = np.flatnonzero(map_object.state == 2)
    if surface.size == 0:
        return np.zeros((0, 3), dtype=np.float64), None
    centres = map_object._centres(surface)
    return np.asarray(centres, dtype=np.float64), None


def _assign_patches(
    points_world: np.ndarray,
    target_map: Any,
    patch_index: Any,
) -> np.ndarray:
    """Map each world point to a patch ordinal (``-1`` when unassigned)."""

    count = points_world.shape[0]
    out = np.full(count, -1, dtype=np.int64)
    if count == 0 or patch_index is None:
        return out
    flat, ok = target_map._flat(points_world)
    if not np.any(ok):
        return out
    ordinals = np.asarray(patch_index.voxel_patch_ordinals())
    flat_ok = np.asarray(flat)[ok]
    ord_ok = ordinals[flat_ok]
    out[np.flatnonzero(ok)] = ord_ok
    return out


def _pca_normal(points: np.ndarray) -> np.ndarray | None:
    """Unit plane normal from a small point set (``None`` when degenerate)."""

    array = np.asarray(points, dtype=np.float64)
    if array.shape[0] < 3:
        return None
    centred = array - array.mean(axis=0, keepdims=True)
    cov = centred.T @ centred / float(array.shape[0])
    values, vectors = np.linalg.eigh(cov)
    if values[0] <= 0.0:
        return None
    if values[0] / max(values.sum(), 1e-12) > 0.5:
        return None  # not plane-like
    normal = vectors[:, 0]
    norm = float(np.linalg.norm(normal))
    if norm <= 0.0:
        return None
    return normal / norm


def _per_patch_stats(
    points_world: np.ndarray,
    patch_ordinals: np.ndarray,
    patch_index: Any,
    *,
    normals: np.ndarray,
    camera_origin_world: np.ndarray,
    map_surface_tree: cKDTree | None,
    map_surface: np.ndarray,
    config: QualityConfig,
) -> tuple[PatchQualityStats, ...]:
    if patch_index is None or points_world.shape[0] == 0:
        return ()
    patch_ids = tuple(patch_index.patch_ids)
    map_normals: np.ndarray | None = None
    map_residual: np.ndarray | None = None
    if map_surface_tree is not None and map_surface.size:
        kk = int(min(8, map_surface.shape[0]))
        if kk >= 3:
            _, idx = map_surface_tree.query(points_world, k=kk)
            neighbours = map_surface[np.atleast_2d(idx)]
            centred = neighbours - neighbours.mean(axis=1, keepdims=True)
            cov = np.einsum("nki,nkj->nij", centred, centred) / float(kk)
            _, vectors = np.linalg.eigh(cov)
            map_normals = vectors[:, :, 0]
            offsets = points_world - neighbours.mean(axis=1)
            map_residual = np.abs(np.einsum("ni,ni->n", offsets, map_normals))

    stats: list[PatchQualityStats] = []
    surface_centres = map_surface if map_surface.size else None
    for ordinal in sorted({int(v) for v in patch_ordinals if v >= 0}):
        if ordinal >= len(patch_ids):
            continue
        sel = patch_ordinals == ordinal
        count = int(np.count_nonzero(sel))
        if count == 0:
            continue
        record = patch_index.records()[ordinal] if hasattr(patch_index, "records") else None
        centroid = None
        if record is not None and getattr(record, "centroid_world_m", None) is not None:
            centroid = tuple(float(v) for v in record.centroid_world_m)
        patch_points = points_world[sel]
        density = None
        if count >= 4:
            tree = cKDTree(patch_points)
            neighbours = tree.query_ball_point(patch_points, r=config.density_radius_m)
            per_point = np.array([len(item) - 1 for item in neighbours], dtype=np.float64)
            density = float(per_point.mean() / (np.pi * config.density_radius_m**2))
        incidence_deg = None
        if count >= 8:
            normal = _pca_normal(patch_points)
            if normal is not None:
                rays = patch_points - camera_origin_world[None, :]
                norms = np.linalg.norm(rays, axis=1, keepdims=True)
                rays = rays / np.maximum(norms, 1e-12)
                dots = np.abs(np.einsum("ni,ni->n", np.repeat(normal[None, :], count, axis=0), rays))
                dots = dots[np.isfinite(dots)]
                if dots.size:
                    incidence_deg = float(np.degrees(np.arccos(np.clip(float(np.median(dots)), 0.0, 1.0))))
        residual_median = None
        normal_consistency = None
        if surface_centres is not None and count >= 12 and centroid is not None:
            tree = cKDTree(surface_centres)
            kk = int(min(16, surface_centres.shape[0]))
            if kk >= 6:
                _, idx = tree.query(np.asarray(centroid, dtype=float), k=kk)
                historical = surface_centres[np.atleast_1d(idx)]
                hist_normal = _pca_normal(historical)
                current_normal = _pca_normal(patch_points)
                if hist_normal is not None:
                    offsets = patch_points - historical.mean(axis=0, keepdims=True)
                    residual_median = float(
                        np.median(np.abs(offsets @ hist_normal))
                    )
                    if current_normal is not None:
                        normal_consistency = float(
                            abs(float(np.dot(current_normal, hist_normal)))
                        )
        stats.append(
            PatchQualityStats(
                patch_id=str(patch_ids[ordinal]),
                sample_count=count,
                valid_depth_ratio=None,
                density_per_m2=density,
                incidence_deg_median=incidence_deg,
                residual_median_m=residual_median,
                normal_consistency=normal_consistency,
                centroid_world_m=centroid,
            )
        )
    return tuple(stats)


class QualityPipeline:
    """Stateless per-frame assembler; history lives in ``ReliabilityMemory``."""

    def __init__(self, config: QualityConfig | None = None) -> None:
        self.config = config or QualityConfig()

    def assess(
        self,
        *,
        observation_id: str,
        frame_id: str,
        decision_step: int,
        map_version: int,
        depth: np.ndarray,
        target_mask: np.ndarray | None,
        intrinsics: Mapping[str, Any],
        world_from_camera: Any,
        target_map: Any | None = None,
        patch_index: Any | None = None,
        gate: Any | None = None,
        camera_origin_world: Sequence[float] | None = None,
        past_camera_poses: Sequence[Any] = (),
        current_camera_pose: Any | None = None,
        enable_geometric: bool = True,
        enable_cross_view: bool = True,
        semantic_mask_status: str | None = None,
    ) -> ObservationQualityReport:
        started = time.perf_counter()
        cfg = self.config
        unavailable: list[str] = []
        sensor = assess_sensor_quality(
            depth,
            target_mask,
            gate=gate,
            config=cfg,
            semantic_mask_status=semantic_mask_status,
        )
        transform = _as_matrix(world_from_camera)
        if transform is None:
            raise ValueError("world_from_camera is required")
        origin = (
            np.asarray(camera_origin_world, dtype=np.float64)
            if camera_origin_world is not None
            else _camera_origin(transform)
        )

        points_world = _backproject(
            np.asarray(depth),
            None if target_mask is None else np.asarray(target_mask, dtype=bool),
            intrinsics,
            transform,
            stride=max(1, int(cfg.sample_stride)),
        )
        if points_world.shape[0] > cfg.max_points:
            points_world = points_world[_sample_indices(points_world.shape[0], cfg.max_points)]

        geometric: GeometricQualityReport | None = None
        if enable_geometric:
            try:
                geometric = assess_geometric_quality(
                    depth,
                    target_mask,
                    intrinsics,
                    transform,
                    camera_origin_world=origin,
                    config=cfg,
                )
            except Exception as exc:  # pragma: no cover - defensive
                unavailable.append(f"geometric:{type(exc).__name__}")
        else:
            unavailable.append("geometric_disabled")

        normals = _pca_normals(points_world, k=cfg.k_neighbors)

        cross_view: CrossViewReport | None = None
        if enable_cross_view and target_map is not None:
            try:
                cross_view = assess_cross_view(
                    points_world,
                    normals,
                    target_map,
                    past_camera_poses=past_camera_poses,
                    current_camera_pose=current_camera_pose,
                    config=cfg,
                )
            except Exception as exc:  # pragma: no cover - defensive
                unavailable.append(f"cross_view:{type(exc).__name__}")
        else:
            unavailable.append(
                "cross_view_disabled" if not enable_cross_view else "cross_view_no_map"
            )

        patch_stats: tuple[PatchQualityStats, ...] = ()
        if target_map is not None and patch_index is not None and points_world.shape[0]:
            try:
                ordinals = _assign_patches(points_world, target_map, patch_index)
                surface, _ = _map_surface(target_map)
                tree = cKDTree(surface) if surface.size else None
                patch_stats = _per_patch_stats(
                    points_world,
                    ordinals,
                    patch_index,
                    normals=normals,
                    camera_origin_world=origin,
                    map_surface_tree=tree,
                    map_surface=surface,
                    config=cfg,
                )
            except Exception as exc:  # pragma: no cover - defensive
                unavailable.append(f"patch_stats:{type(exc).__name__}")
        elif patch_index is None:
            unavailable.append("patch_index_absent")

        status = STATUS_OK
        if sensor.status == STATUS_UNUSABLE:
            status = STATUS_UNUSABLE
        elif sensor.status == STATUS_DEGRADED:
            status = STATUS_DEGRADED
        for section in (geometric, cross_view):
            if section is not None and section.status == "degraded" and status == STATUS_OK:
                status = STATUS_DEGRADED
            if section is not None and section.status == "unavailable" and status == STATUS_OK:
                status = STATUS_DEGRADED

        return ObservationQualityReport(
            observation_id=observation_id,
            frame_id=frame_id,
            decision_step=int(decision_step),
            map_version=int(map_version),
            sensor=sensor,
            geometric=geometric,
            cross_view=cross_view,
            patch_stats=patch_stats,
            status=status,
            cost_ms=(time.perf_counter() - started) * 1000.0,
            unavailable=tuple(dict.fromkeys(unavailable)),
        )


__all__ = ["QualityPipeline"]
