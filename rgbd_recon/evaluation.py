"""Offline ground-truth evaluation helpers.

These functions are called **after** reconstruction and never feed back into
the geometry pipeline.  They exist to answer "is the cloud geometrically
right?", not "does it look like a cube?".
"""

from __future__ import annotations

import numpy as np

_DISTANCE_THRESHOLDS_M = (0.001, 0.002, 0.005, 0.01, 0.02)
_FACE_RESIDUAL_TOL_M = 0.005
_FACE_BOUNDS_TOL_M = 0.002
_FACE_DIRECTIONS = (
    ("+X", 0, 1.0),
    ("-X", 0, -1.0),
    ("+Y", 1, 1.0),
    ("-Y", 1, -1.0),
    ("+Z", 2, 1.0),
    ("-Z", 2, -1.0),
)


def _as_points(points) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    return pts


def _as_vec3(value, name: str) -> np.ndarray:
    vec = np.asarray(value, dtype=np.float64)
    if vec.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vec.shape}")
    return vec


def box_surface_distance(points, center=(0.0, 0.0, 0.0), extents=(1.0, 1.0, 1.0)) -> np.ndarray:
    """Exact Euclidean distance from each point to an axis-aligned box surface.

    ``extents`` are full side lengths (not half extents).  Points inside the
    box get the distance to the nearest face; points outside get the distance
    to the closest point on the box, which equals the distance to its surface.
    """
    pts = _as_points(points)
    center_vec = _as_vec3(center, "center")
    extents_vec = _as_vec3(extents, "extents")
    if np.any(extents_vec <= 0.0):
        raise ValueError(f"extents must be positive, got {extents_vec}")
    half = extents_vec / 2.0
    local = pts - center_vec
    q = np.abs(local) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.min(-q, axis=1)
    return np.where(np.any(q > 0.0, axis=1), outside, inside)


def _distance_summary(distances: np.ndarray) -> dict:
    if distances.size == 0:
        return {"count": 0}
    return {
        "count": int(distances.size),
        "median_m": float(np.median(distances)),
        "mean_m": float(np.mean(distances)),
        "rmse_m": float(np.sqrt(np.mean(np.square(distances)))),
        "p95_m": float(np.percentile(distances, 95.0)),
        "max_m": float(np.max(distances)),
    }


def evaluate_against_box(
    points,
    center=(0.0, 0.0, 0.0),
    extents=(1.0, 1.0, 1.0),
) -> dict:
    """Summarise a cloud against a known box (scale, faces, distances)."""
    pts = _as_points(points)
    center_vec = _as_vec3(center, "center")
    extents_vec = _as_vec3(extents, "extents")
    if np.any(extents_vec <= 0.0):
        raise ValueError(f"extents must be positive, got {extents_vec}")

    if pts.shape[0] == 0:
        return {
            "n_points": 0,
            "expected_box": {
                "center_m": center_vec.tolist(),
                "extents_m": extents_vec.tolist(),
                "min_m": (center_vec - extents_vec / 2.0).tolist(),
                "max_m": (center_vec + extents_vec / 2.0).tolist(),
            },
        }

    distances = box_surface_distance(pts, center_vec, extents_vec)
    within = {}
    for threshold in _DISTANCE_THRESHOLDS_M:
        count = int(np.count_nonzero(distances <= threshold))
        within[f"{threshold * 1000.0:.0f}mm"] = {
            "count": count,
            "fraction": float(count) / float(pts.shape[0]),
        }

    half = extents_vec / 2.0
    bbox_min = np.min(pts, axis=0)
    bbox_max = np.max(pts, axis=0)

    faces = {}
    for name, axis, sign in _FACE_DIRECTIONS:
        plane = center_vec[axis] + sign * half[axis]
        residual = np.abs(pts[:, axis] - plane)
        other_axes = [index for index in range(3) if index != axis]
        in_bounds = np.all(
            np.abs(pts[:, other_axes] - center_vec[other_axes]) <= half[other_axes] + _FACE_BOUNDS_TOL_M,
            axis=1,
        )
        near = (residual <= _FACE_RESIDUAL_TOL_M) & in_bounds
        faces[name] = {
            "count": int(np.count_nonzero(near)),
            "median_abs_residual_m": float(np.median(residual[near])) if np.any(near) else None,
        }

    return {
        "n_points": int(pts.shape[0]),
        "expected_box": {
            "center_m": center_vec.tolist(),
            "extents_m": extents_vec.tolist(),
            "min_m": (center_vec - half).tolist(),
            "max_m": (center_vec + half).tolist(),
        },
        "distance_to_box_m": _distance_summary(distances),
        "within_distance": within,
        "bbox_world_m": {
            "min": bbox_min.tolist(),
            "max": bbox_max.tolist(),
            "extent": (bbox_max - bbox_min).tolist(),
        },
        "centroid_world_m": np.mean(pts, axis=0).tolist(),
        "faces_near_5mm": faces,
    }


def nearest_neighbor_distances(points, reference) -> np.ndarray:
    """Distance from each point to its nearest neighbour in *reference*."""
    pts = _as_points(points)
    ref = _as_points(reference)
    if ref.shape[0] == 0:
        raise ValueError("reference cloud is empty")
    from scipy.spatial import cKDTree

    tree = cKDTree(ref)
    distances, _ = tree.query(pts, k=1)
    return np.asarray(distances, dtype=np.float64)


def compare_pointclouds(points, reference) -> dict:
    """Summary of nearest-neighbour distances between two clouds (same frame)."""
    distances = nearest_neighbor_distances(points, reference)
    summary = _distance_summary(distances)
    summary["reference_count"] = int(np.asarray(reference).reshape(-1, 3).shape[0])
    return summary


def load_reference_mesh(mesh_path, center=(0.0, 0.0, 0.0)):
    """Load a reference mesh and move it into the world frame.

    The mesh is used only by the evaluator; it never enters the reconstruction
    path.  Returned mesh is a ``trimesh.Trimesh`` in metres.
    """
    import trimesh

    mesh = trimesh.load(str(mesh_path), process=False, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"expected a mesh at {mesh_path}, got {type(mesh)!r}")
    center_vec = _as_vec3(center, "center")
    if np.any(center_vec != 0.0):
        mesh.apply_translation(center_vec)
    return mesh


def mesh_surface_distances(points, mesh) -> np.ndarray:
    """Unsigned distance from each point to a triangle mesh surface."""
    import trimesh

    pts = _as_points(points)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("mesh must be a trimesh.Trimesh")
    if pts.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    # signed_distance is negative inside; the absolute value is the unsigned
    # distance to the closest surface point.
    signed = trimesh.proximity.ProximityQuery(mesh).signed_distance(pts)
    return np.abs(np.asarray(signed, dtype=np.float64))


def _within_fractions(distances: np.ndarray, total: int) -> dict:
    within = {}
    for threshold in _DISTANCE_THRESHOLDS_M:
        count = int(np.count_nonzero(distances <= threshold))
        within[f"{threshold * 1000.0:.0f}mm"] = {
            "count": count,
            "fraction": float(count) / float(total) if total else 0.0,
        }
    return within


def visible_reference_samples(
    mesh,
    camera_pose,
    intrinsics,
    depth,
    sample_count: int = 20000,
    seed: int = 0,
    depth_tolerance_m: float = 0.008,
) -> tuple[np.ndarray, dict]:
    """Sample the reference surface and keep samples visible in the depth image.

    Visibility combines a front-face test with a depth-consistency check: a
    sample is retained only when its triangle faces the camera and its
    projected depth agrees with the measured depth at that pixel.  This avoids
    counting hidden/interior GT surfaces in single-view completeness.
    """
    from .geometry import project_camera_points
    import trimesh

    sample_count = int(sample_count)
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    points, face_indices = trimesh.sample.sample_surface(mesh, sample_count, seed=seed)
    points = np.asarray(points, dtype=np.float64)
    face_indices = np.asarray(face_indices, dtype=np.int64)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)[face_indices]
    camera_origin = np.asarray(camera_pose.translation, dtype=np.float64)
    view_vectors = points - camera_origin[None, :]
    front_facing = np.einsum("ij,ij->i", face_normals, view_vectors) < 0.0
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
        measured = depth[rows[inside], cols[inside]].astype(np.float64)
        valid = np.isfinite(measured) & (measured > 0.0)
        close = np.abs(z - measured) <= depth_tolerance_m
        visible[inside] = valid & close
    info = {
        "sample_count": int(sample_count),
        "visible_count": int(np.count_nonzero(visible)),
        "backface_rejected": int(np.count_nonzero(~front_facing)),
        "depth_tolerance_m": float(depth_tolerance_m),
        "seed": int(seed),
    }
    return points[visible], info


def evaluate_against_mesh(
    points,
    mesh,
    region_margin_m: float = 0.02,
    completeness_samples: int = 20000,
    camera_pose=None,
    intrinsics=None,
    depth=None,
    seed: int = 0,
) -> dict:
    """Evaluate a cloud against a triangle mesh (accuracy + visible completeness).

    Accuracy uses each reconstructed point's distance to the mesh.  Points more
    than ``region_margin_m`` outside the mesh AABB are excluded (e.g. the floor
    below a fuselage).  Completeness is computed only for GT samples that agree
    with the captured depth image; hidden surfaces are not penalised in a
    single-view experiment.
    """
    import trimesh

    pts = _as_points(points)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("mesh must be a trimesh.Trimesh")
    lo, hi = mesh.bounds
    margin = float(region_margin_m)
    if margin < 0.0:
        raise ValueError("region_margin_m must be non-negative")
    keep = np.all((pts >= lo - margin) & (pts <= hi + margin), axis=1)
    region = pts[keep]
    distances = mesh_surface_distances(region, mesh)
    summary = _distance_summary(distances)
    summary["source_point_count"] = int(pts.shape[0])
    summary["region_margin_m"] = margin

    result = {
        "mesh_bounds_m": {"min": lo.tolist(), "max": hi.tolist(), "extent": (hi - lo).tolist()},
        "points_in_region": int(region.shape[0]),
        "distance_to_mesh_m": summary,
        "within_distance": _within_fractions(distances, region.shape[0]),
    }

    if camera_pose is not None and intrinsics is not None and depth is not None:
        visible, visibility_info = visible_reference_samples(
            mesh,
            camera_pose,
            intrinsics,
            depth,
            sample_count=completeness_samples,
            seed=seed,
        )
        if visible.shape[0] > 0:
            comp = nearest_neighbor_distances(visible, region)
            result["visible_completeness"] = {
                "visibility": visibility_info,
                "distance_to_cloud_m": _distance_summary(comp),
                "within_distance": _within_fractions(comp, visible.shape[0]),
            }
        else:
            result["visible_completeness"] = {"visibility": visibility_info, "distance_to_cloud_m": {"count": 0}}
    return result
