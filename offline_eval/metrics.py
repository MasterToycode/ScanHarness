"""M3-2.1 offline bidirectional evaluation of a cloud against the GT mesh.

This package is strictly offline: ``agent_harness`` never imports it, and it is
only called after an episode has finished.  It builds no second online point
cloud and never feeds a number back into mapping, policy or NBV.

Units are SI everywhere: distances in metres, areas in square metres.

Definitions
-----------
``recall(tau)``
    Fraction of GT surface samples whose nearest *reconstructed point* is
    within ``tau`` metres (GT -> reconstruction).
``precision(tau)``
    Fraction of reconstructed points whose nearest point on the GT *triangle
    mesh* is within ``tau`` metres (reconstruction -> GT).  The query is the
    true closest point on a triangle, so a sparse GT sample cache cannot
    inflate precision.
``chamfer.l1_m``
    ``0.5 * (mean(gt_sample -> recon_point) + mean(recon_point -> gt_mesh))``.
``chamfer.l2_m2``
    The same two means of *squared* distances, in m^2.

The reconstruction is expected to be surface-voxel centres (one point per
occupied surface voxel); this module does not voxelise anything itself.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SCHEMA_VERSION = "m3-2.1.eval.1"
DEFAULT_TOLERANCES_M = (0.01, 0.02, 0.04)
DEFAULT_GT_SAMPLE_COUNT = 8000
DEFAULT_SAMPLE_SEED = 0

#: Below this many GT samples ``recall``/``chamfer`` are reported as
#: ``degraded``: the GT side of those metrics is a finite sample estimate, and
#: a few hundred points is too coarse to compare episodes.
MIN_RELIABLE_GT_SAMPLES = 1000

_CHAMFER_DEFINITION = (
    "l1_m = 0.5 * (mean_i d(gt_sample_i, nearest recon point) "
    "+ mean_j d(recon_point_j, nearest GT triangle point)); "
    "l2_m2 = the same two means of squared distances; "
    "gt_to_recon uses a cKDTree over the reconstruction, "
    "recon_to_gt uses trimesh.proximity.closest_point (true triangle surface)"
)


# --------------------------------------------------------------------------- #
# input validation helpers
# --------------------------------------------------------------------------- #
def _as_points(points, *, name: str = "points") -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}")
    if arr.shape[0] and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _require_mesh(mesh):
    import trimesh

    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"mesh must be a trimesh.Trimesh, got {type(mesh)!r}")
    if len(mesh.faces) == 0:
        raise ValueError("mesh has no faces")
    return mesh


def _as_unit_normals(normals, count: int) -> np.ndarray:
    arr = np.asarray(normals, dtype=np.float64)
    if arr.shape != (count, 3):
        raise ValueError(f"normals must have shape ({count}, 3), got {arr.shape}")
    if count == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        raise ValueError("normals contain non-finite values")
    lengths = np.linalg.norm(arr, axis=1)
    if np.any(lengths <= 0.0):
        raise ValueError("normals contain zero-length vectors")
    return arr / lengths[:, None]


def _tolerance_label(tolerance_m: float) -> str:
    return f"{float(tolerance_m):g}m"


def _normalise_tolerances(tolerances) -> tuple[float, ...]:
    values = tuple(float(value) for value in tolerances)
    if not values:
        raise ValueError("tolerances must not be empty")
    if any(value <= 0.0 for value in values):
        raise ValueError(f"tolerances must be positive metres, got {values}")
    return values


def _distance_summary(distances: np.ndarray) -> dict:
    if distances.size == 0:
        return {"count": 0, "mean_m": None, "median_m": None, "p90_m": None}
    return {
        "count": int(distances.size),
        "mean_m": float(np.mean(distances)),
        "median_m": float(np.median(distances)),
        "p90_m": float(np.percentile(distances, 90.0)),
    }


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# GT side
# --------------------------------------------------------------------------- #
def load_gt_mesh(mesh_path, *, lift_m: float = 0.0):
    """Load the GT mesh and lift it by ``(0, 0, lift_m)`` into the world frame.

    Delegates to :func:`rgbd_recon.evaluation.load_reference_mesh`, the single
    loader already used by the M1/M2 evaluators.
    """
    from rgbd_recon.evaluation import load_reference_mesh

    return load_reference_mesh(str(mesh_path), center=(0.0, 0.0, float(lift_m)))


def sample_gt_surface(mesh, *, count: int = DEFAULT_GT_SAMPLE_COUNT, cache_path=None):
    """Uniformly sample GT surface points, reusing ``cache_path`` when it exists.

    A cache is a ``.npy`` array of shape ``(N, 3)`` in metres.  When the file
    exists it is used verbatim -- ``count`` is ignored -- so repeated episodes
    are scored against exactly the same GT samples.  Sampling uses a fixed
    seed, so a missing cache produces the same array on every call.

    Returns ``(samples, metadata)`` with ``samples`` float64 ``(N, 3)`` and a
    JSON-safe ``metadata`` dict (``source`` is ``"cache"`` or ``"sampled"``).
    """
    mesh = _require_mesh(mesh)
    count = int(count)
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")

    cache = Path(cache_path) if cache_path is not None else None
    area_m2 = float(mesh.area)

    if cache is not None and cache.is_file():
        cached = np.load(cache, allow_pickle=False)
        samples = np.asarray(cached, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != 3:
            raise ValueError(f"cached GT samples at {cache} must be (N, 3), got {samples.shape}")
        if samples.shape[0] == 0:
            raise ValueError(f"cached GT samples at {cache} are empty")
        if not np.all(np.isfinite(samples)):
            raise ValueError(f"cached GT samples at {cache} contain non-finite values")
        return samples, {
            "source": "cache",
            "count": int(samples.shape[0]),
            "requested_count": count,
            "seed": None,
            "mesh_area_m2": area_m2,
            "cache_path": str(cache),
        }

    import trimesh

    points, _face_ids = trimesh.sample.sample_surface(mesh, count, seed=DEFAULT_SAMPLE_SEED)
    samples = np.asarray(points, dtype=np.float64)
    metadata = {
        "source": "sampled",
        "count": int(samples.shape[0]),
        "requested_count": count,
        "seed": DEFAULT_SAMPLE_SEED,
        "mesh_area_m2": area_m2,
        "cache_path": None if cache is None else str(cache),
    }
    if cache is not None:
        _atomic_save_npy(cache, samples)
    return samples, metadata


def closest_points_on_mesh(mesh, points):
    """Exact closest point on the GT triangle mesh for each query point.

    Returns ``(distances (N,) float64, closest (N, 3) float64,
    face_ids (N,) int64)`` where ``face_ids`` index ``mesh.faces`` (and thus
    ``mesh.face_normals``).  Empty input returns three empty arrays.
    """
    mesh = _require_mesh(mesh)
    pts = _as_points(points)
    if pts.shape[0] == 0:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
        )
    import trimesh

    closest, distance, face_ids = trimesh.proximity.closest_point(mesh, pts)
    return (
        np.asarray(distance, dtype=np.float64),
        np.asarray(closest, dtype=np.float64),
        np.asarray(face_ids, dtype=np.int64),
    )


def closest_distance_to_samples(points, samples) -> np.ndarray:
    """Distance from each point to its nearest sample, via a cKDTree."""
    pts = _as_points(points)
    reference = _as_points(samples, name="samples")
    if reference.shape[0] == 0:
        raise ValueError("samples is empty")
    if pts.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    distances, _indices = cKDTree(reference).query(pts, k=1)
    return np.asarray(distances, dtype=np.float64)


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def evaluate_cloud(
    points,
    *,
    mesh,
    samples=None,
    tolerances=DEFAULT_TOLERANCES_M,
    normals=None,
) -> dict:
    """Score one reconstructed cloud against the GT mesh, in both directions.

    ``samples`` may be supplied (e.g. a cached GT sample array) to keep episodes
    comparable; otherwise :func:`sample_gt_surface` draws ``8000`` points with
    the default deterministic seed.  ``normals`` is an optional ``(N, 3)``
    array aligned with ``points``; when given, angles are measured against the
    GT normal of the closest triangle and flagged ``estimated=True``.

    An empty cloud is not an error: ``point_count`` is ``0`` and the coverage
    keys ``recall`` / ``precision`` / ``f1`` / ``chamfer`` are literally
    ``None`` (not empty mappings), with ``availability`` marking them
    ``unavailable``.
    """
    mesh = _require_mesh(mesh)
    pts = _as_points(points)
    tol = _normalise_tolerances(tolerances)
    area_m2 = float(mesh.area)

    if samples is None:
        gt_samples, gt_sampling = sample_gt_surface(mesh, count=DEFAULT_GT_SAMPLE_COUNT)
    else:
        gt_samples = _as_points(samples, name="samples")
        if gt_samples.shape[0] == 0:
            raise ValueError("samples is empty")
        gt_sampling = {
            "source": "caller",
            "count": int(gt_samples.shape[0]),
            "requested_count": int(gt_samples.shape[0]),
            "seed": None,
            "mesh_area_m2": area_m2,
            "cache_path": None,
        }

    unit_normals = None if normals is None else _as_unit_normals(normals, pts.shape[0])

    point_count = int(pts.shape[0])
    gt_count = int(gt_samples.shape[0])
    base = {
        "schema_version": SCHEMA_VERSION,
        "point_count": point_count,
        "gt_sample_count": gt_count,
        "gt_area_m2": area_m2,
        "tolerances_m": [float(value) for value in tol],
        "gt_sampling": gt_sampling,
    }

    if point_count == 0:
        availability = {
            "recall": "unavailable",
            "precision": "unavailable",
            "f1": "unavailable",
            "chamfer": "unavailable",
            "distance.gt_to_recon": "unavailable",
            "distance.recon_to_gt": "unavailable",
            "density": "unavailable",
            "normals": "unavailable",
        }
        base.update(
            {
                "recall": None,
                "precision": None,
                "f1": None,
                "distance": {
                    "gt_to_recon": _distance_summary(np.empty((0,))),
                    "recon_to_gt": _distance_summary(np.empty((0,))),
                },
                "chamfer": None,
                "density": {
                    "surface_points_per_m2": None,
                    "gt_area_m2": area_m2,
                    "point_count": 0,
                },
                "normals": {
                    "available": False,
                    "estimated": False,
                    "reason": "empty reconstruction: no point orientation to compare",
                },
                "availability": availability,
                "notes": [
                    "empty reconstruction: coverage, distance and chamfer are undefined "
                    "and reported as None (never as zero)",
                ],
            }
        )
        return base

    # ---- GT -> reconstruction (recall side) ------------------------------- #
    gt_to_recon = closest_distance_to_samples(gt_samples, pts)

    # ---- reconstruction -> GT (precision side, true triangle surface) ----- #
    recon_to_gt, closest_points, face_ids = closest_points_on_mesh(mesh, pts)

    recall = {}
    precision = {}
    f1 = {}
    recall_counts = {}
    precision_counts = {}
    for tau in tol:
        label = _tolerance_label(tau)
        n_recall = int(np.count_nonzero(gt_to_recon <= tau))
        n_precision = int(np.count_nonzero(recon_to_gt <= tau))
        p = float(n_precision) / float(point_count)
        r = float(n_recall) / float(gt_count)
        recall_counts[label] = n_recall
        precision_counts[label] = n_precision
        recall[label] = r
        precision[label] = p
        f1[label] = None if (p + r) == 0.0 else (2.0 * p * r) / (p + r)

    fwd_mean = float(np.mean(gt_to_recon))
    bwd_mean = float(np.mean(recon_to_gt))
    l1_m = 0.5 * (fwd_mean + bwd_mean)
    l2_m2 = 0.5 * (
        float(np.mean(np.square(gt_to_recon))) + float(np.mean(np.square(recon_to_gt)))
    )

    if unit_normals is None:
        normals_block = {
            "available": False,
            "estimated": False,
            "reason": "normals not provided: point orientation was not evaluated",
        }
        normals_availability = "unavailable"
    else:
        face_normals = np.asarray(mesh.face_normals, dtype=np.float64)[face_ids]
        # PCA normals are sign-ambiguous, so the comparison uses |cos| (an
        # unoriented normal angle).  Without this, a correct but flipped normal
        # would be reported as ~180 deg.
        dots = np.abs(np.einsum("ij,ij->i", unit_normals, face_normals))
        angles_deg = np.degrees(np.arccos(np.clip(dots, 0.0, 1.0)))
        offsets = np.einsum("ij,ij->i", pts - closest_points, face_normals)
        point_to_plane = np.abs(offsets)
        normals_block = {
            "available": True,
            "estimated": True,
            "source": "closest GT triangle normal",
            "count": point_count,
            "normalised_unit_vectors": True,
            "angle_mean_deg": float(np.mean(angles_deg)),
            "angle_median_deg": float(np.median(angles_deg)),
            "angle_within_30deg_fraction": float(np.count_nonzero(angles_deg <= 30.0))
            / float(point_count),
            "point_to_plane_distance_median_m": float(np.median(point_to_plane)),
        }
        normals_availability = "available"

    low_sample = gt_count < MIN_RELIABLE_GT_SAMPLES
    sampled_availability = "degraded" if low_sample else "available"
    availability = {
        "recall": sampled_availability,
        "precision": "available",
        "f1": sampled_availability,
        "chamfer": sampled_availability,
        "distance.gt_to_recon": sampled_availability,
        "distance.recon_to_gt": "available",
        "density": "available" if area_m2 > 0.0 else "unavailable",
        "normals": normals_availability,
    }

    notes = [
        "precision and distance.recon_to_gt use the exact closest point on a GT "
        "triangle (trimesh.proximity.closest_point)",
        "recall and distance.gt_to_recon use GT surface samples and a cKDTree over "
        "the reconstruction",
        "chamfer mixes the two directions exactly as stated in chamfer.definition",
        "input points are treated as surface voxel centres; no voxelisation is performed here",
    ]
    if low_sample:
        notes.append(
            f"gt_sample_count={gt_count} < {MIN_RELIABLE_GT_SAMPLES}: recall/chamfer are "
            "coarse sample estimates and marked degraded"
        )
    if area_m2 <= 0.0:
        notes.append("GT mesh has zero area: density is undefined")

    base.update(
        {
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "counts": {"recall": recall_counts, "precision": precision_counts},
            "distance": {
                "gt_to_recon": _distance_summary(gt_to_recon),
                "recon_to_gt": _distance_summary(recon_to_gt),
            },
            "chamfer": {"l1_m": l1_m, "l2_m2": l2_m2, "definition": _CHAMFER_DEFINITION},
            "density": {
                "surface_points_per_m2": float(point_count) / area_m2 if area_m2 > 0.0 else None,
                "gt_area_m2": area_m2,
                "point_count": point_count,
            },
            "normals": normals_block,
            "availability": availability,
            "notes": notes,
        }
    )
    return base
