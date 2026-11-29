"""Multi-view ground-truth evaluation.

This module is deliberately offline: it reads captured frames and the GT mesh
after reconstruction.  Nothing here is imported by the camera or geometry path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..evaluation import _distance_summary, _within_fractions, mesh_surface_distances, nearest_neighbor_distances
from ..geometry import project_camera_points
from ..types import CameraIntrinsics
from ..transforms import Transform


@dataclass(frozen=True)
class MultiViewEvaluationConfig:
    sample_count: int = 50000
    region_margin_m: float = 0.02
    depth_tolerance_m: float = 0.008
    seed: int = 0
    thresholds_m: tuple[float, ...] = (0.001, 0.002, 0.005, 0.01, 0.02)


def _reference_samples(mesh, sample_count: int, seed: int):
    import trimesh

    points, face_indices = trimesh.sample.sample_surface(mesh, int(sample_count), seed=int(seed))
    points = np.asarray(points, dtype=np.float64)
    face_indices = np.asarray(face_indices, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)[face_indices]
    return points, normals


def _visibility_mask(
    points: np.ndarray,
    normals: np.ndarray,
    camera_pose: Transform,
    intrinsics: CameraIntrinsics,
    depth: np.ndarray,
    *,
    depth_tolerance_m: float,
) -> tuple[np.ndarray, dict]:
    camera_origin = np.asarray(camera_pose.translation, dtype=np.float64)
    view_vectors = points - camera_origin[None, :]
    front_facing = np.einsum("ij,ij->i", normals, view_vectors) < 0.0
    camera_points = camera_pose.inverse().apply(points)
    front = (camera_points[:, 2] > 0.0) & front_facing
    uv = np.full((points.shape[0], 2), -1.0, dtype=np.float64)
    if np.any(front):
        uv[front] = project_camera_points(camera_points[front], intrinsics)
    rows = np.rint(uv[:, 1]).astype(np.int64)
    cols = np.rint(uv[:, 0]).astype(np.int64)
    height, width = depth.shape
    inside = front & (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    visible = np.zeros(points.shape[0], dtype=bool)
    if np.any(inside):
        z = camera_points[inside, 2]
        measured = np.asarray(depth[rows[inside], cols[inside]], dtype=np.float64)
        valid = np.isfinite(measured) & (measured > 0.0)
        close = np.abs(z - measured) <= float(depth_tolerance_m)
        visible[inside] = valid & close
    return visible, {
        "front_facing_count": int(np.count_nonzero(front_facing)),
        "backface_rejected": int(np.count_nonzero(~front_facing)),
        "inside_image_count": int(np.count_nonzero(inside)),
        "visible_count": int(np.count_nonzero(visible)),
        "depth_tolerance_m": float(depth_tolerance_m),
    }


def _distance_pairs(points, fused, thresholds):
    distances = nearest_neighbor_distances(points, fused)
    summary = _distance_summary(distances)
    summary["within_distance"] = _within_fractions(distances, points.shape[0])
    return distances, summary


def evaluate_multiview(
    points,
    mesh,
    views: list[dict],
    *,
    config: MultiViewEvaluationConfig | None = None,
) -> dict:
    """Evaluate a fused cloud against GT with per-view visibility accounting.

    ``views`` entries must contain ``view_id``, ``depth`` (H,W metres),
    ``camera_pose`` (optical->world) and ``intrinsics``.  Surfaces never seen
    by any camera are reported as *occluded*, not as reconstruction failures.
    """
    cfg = config or MultiViewEvaluationConfig()
    fused = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if fused.shape[0] == 0:
        raise ValueError("fused cloud is empty")
    if not views:
        raise ValueError("at least one view is required")

    sample_points, sample_normals = _reference_samples(mesh, cfg.sample_count, cfg.seed)
    union = np.zeros(sample_points.shape[0], dtype=bool)
    per_view = []
    for view in views:
        mask, info = _visibility_mask(
            sample_points,
            sample_normals,
            view["camera_pose"],
            view["intrinsics"],
            np.asarray(view["depth"], dtype=np.float64),
            depth_tolerance_m=cfg.depth_tolerance_m,
        )
        union |= mask
        per_view.append(
            {
                "view_id": str(view["view_id"]),
                "visible_samples": int(np.count_nonzero(mask)),
                "visible_fraction": float(np.count_nonzero(mask)) / float(sample_points.shape[0]),
                **info,
            }
        )

    lo, hi = np.asarray(mesh.bounds[0], dtype=np.float64), np.asarray(mesh.bounds[1], dtype=np.float64)
    margin = float(cfg.region_margin_m)
    region_mask = np.all((fused >= lo - margin) & (fused <= hi + margin), axis=1)
    region = fused[region_mask]
    if region.shape[0] == 0:
        raise ValueError("no fused points inside the GT region")
    accuracy_distances = mesh_surface_distances(region, mesh)
    accuracy = _distance_summary(accuracy_distances)
    accuracy["within_distance"] = _within_fractions(accuracy_distances, region.shape[0])
    accuracy["source_point_count"] = int(fused.shape[0])
    accuracy["region_margin_m"] = margin

    visible_points = sample_points[union]
    completeness_distances, completeness = _distance_pairs(visible_points, region, cfg.thresholds_m)
    all_distances, theoretical = _distance_pairs(sample_points, region, cfg.thresholds_m)

    occluded = ~union
    fscores = {}
    for threshold in cfg.thresholds_m:
        precision = float(np.count_nonzero(accuracy_distances <= threshold)) / float(region.shape[0])
        recall = float(np.count_nonzero(completeness_distances <= threshold)) / float(max(visible_points.shape[0], 1))
        fscores[f"{threshold * 1000.0:.0f}mm"] = {
            "precision": precision,
            "recall": recall,
            "fscore": 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall),
            "threshold_m": float(threshold),
        }

    chamfer_m = float(np.mean(accuracy_distances) + np.mean(completeness_distances))
    return {
        "gt_source": "aircraft_fuselage_gt.obj (derived from the same STL/USD asset as the scene)",
        "sample_count": int(sample_points.shape[0]),
        "view_count": len(views),
        "per_view_visibility": per_view,
        "union_visible_samples": int(np.count_nonzero(union)),
        "union_visible_fraction": float(np.count_nonzero(union)) / float(sample_points.shape[0]),
        "occluded_samples": int(np.count_nonzero(occluded)),
        "occluded_fraction": float(np.count_nonzero(occluded)) / float(sample_points.shape[0]),
        "visible_completeness": {
            "count": int(visible_points.shape[0]),
            "distance_to_cloud_m": completeness,
        },
        "theoretical_full_coverage": {
            "count": int(sample_points.shape[0]),
            "distance_to_cloud_m": theoretical,
            "note": "includes surfaces that no configured view can observe",
        },
        "accuracy": accuracy,
        "chamfer_m": chamfer_m,
        "fscore": fscores,
        "config": {
            "sample_count": int(cfg.sample_count),
            "seed": int(cfg.seed),
            "depth_tolerance_m": float(cfg.depth_tolerance_m),
            "region_margin_m": margin,
        },
    }
