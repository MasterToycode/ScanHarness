"""Cross-view consistency of one RGB-D frame against the pre-fusion belief map.

The measurement answers one question only: *does the surface this frame just
observed agree with the surface the map already holds?*  It is computed on the
map **before** the current frame is fused, so a frame never validates itself.

How the quantities are produced
-------------------------------

1. History points are the centres of the ``SURFACE`` voxels of ``map_before``
   (``map_before._centres(np.flatnonzero(map_before.state == SURFACE))``).  The
   map is only read: no state, no counter and no done flag is written back.
2. The current cloud is subsampled to at most ``config.cross_view_max_points``
   with a fixed seed, then every sampled point is matched to its nearest
   history point.  A match with distance ``<= config.cross_view_max_distance_m``
   is a *correspondence*; anything farther is not evidence about the map at all
   (it is usually new surface) and is excluded from every statistic.
3. Over the correspondences only:

   * ``p2p_*`` — Euclidean point-to-point distance;
   * ``plane_*`` — point-to-plane distance against a plane fitted by PCA to the
     ``PLANE_NEIGHBOURS`` nearest history points; the fit is rejected when the
     neighbourhood is essentially one-dimensional (collinear) or degenerate
     (coincident), and the rejected count is tracked internally;
   * ``normal_angle_*`` — angle between the frame normal and the fitted history
     plane normal, taken through ``|cos|`` so a flipped normal is not an error.

4. ``independent_views`` counts the supplied past camera poses that differ from
   the current pose by at least ``INDEPENDENT_VIEW_MIN_TRANSLATION_M`` or
   ``INDEPENDENT_VIEW_MIN_ROTATION_DEG``.  Those are engineering thresholds,
   exported as module constants; they live here rather than in ``QualityConfig``
   because that contract is frozen and shared with the other estimators.

Status rule (mirrors the frozen contract, not a custom score)
-------------------------------------------------------------

* fewer correspondences than ``config.min_points_cross_view`` -> ``UNAVAILABLE``;
* ``p2p_p90 > config.inconsistent_residual_p90_m`` or
  ``normal_angle_median > config.inconsistent_normal_deg`` -> ``DEGRADED``;
* otherwise ``AVAILABLE``.

Plane residuals are reported but deliberately do **not** feed the status: on a
locally flat patch the point-to-plane distance stays small even under a whole
surface shift, so it is the weaker of the two inconsistency signals.

``unavailable`` entries name quantities that are really missing
(``history_surface``, ``current_points``, ``current_normals``, ``plane_fit``,
``camera_history``) plus one reason token for an ``UNAVAILABLE`` status with a
non-zero sample count (``cross_view_correspondence`` for zero matches,
``min_points_cross_view`` when the matches are too few).  The frozen
``CrossViewReport`` has no slot for the number of rejected plane fits, so that
count stays internal and only decides whether ``plane_*`` is ``None``.

Nothing here reads ground truth, imports Isaac/Open3D, or mutates the map.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from m2b.mapping.voxel_map import SURFACE as SURFACE_STATE

from .contracts import (
    AVAILABLE,
    DEGRADED,
    UNAVAILABLE,
    CrossViewReport,
    QualityConfig,
)

#: Neighbours used for the local plane fit (the task's fixed ``k=12``).
PLANE_NEIGHBOURS = 12
#: Fewer neighbours than this cannot define a stable plane.
PLANE_MIN_NEIGHBOURS = 4

#: A past pose counts as an independent view beyond these deltas.
INDEPENDENT_VIEW_MIN_TRANSLATION_M = 0.10
INDEPENDENT_VIEW_MIN_ROTATION_DEG = 15.0

#: Fixed seed of the current-cloud subsample (deterministic reports).
SUBSAMPLE_SEED = 0

_NORMAL_EPS = 1e-12
_PLANE_COINCIDENT_M4 = 1e-18
_PLANE_COLLINEAR_RATIO = 1e-6


def assess_cross_view(
    points_world: np.ndarray,
    normals: np.ndarray | None,
    map_before: Any,
    *,
    past_camera_poses: Sequence[Any] = (),
    current_camera_pose: Any = None,
    config: QualityConfig | None = None,
) -> CrossViewReport:
    """Compare one frame's world points with the pre-fusion map surface.

    Parameters
    ----------
    points_world:
        ``(N, 3)`` float array of the current frame in world coordinates.
        Non-finite rows are dropped.
    normals:
        ``(N, 3)`` frame normals aligned with ``points_world``, or ``None`` when
        the caller cannot estimate them.  Sign is irrelevant.
    map_before:
        Voxel-map duck type: a flat ``state`` array with the three-state
        encoding of ``m2b.mapping.voxel_map`` and a ``_centres(flat)`` method.
        It is read only.
    past_camera_poses:
        Camera poses (``4x4`` ``camera_optical -> world``, array-like or
        ``Transform``-like) of the frames already in the map.
    current_camera_pose:
        Pose of the frame being assessed.  Without it the independent-view
        count is unknown, not zero.
    config:
        Frozen ``QualityConfig``; defaults to the engineering priors.
    """

    cfg = config or QualityConfig()
    unavailable: list[str] = []

    independent_views, pose_history_ok = _independent_views(
        past_camera_poses, current_camera_pose
    )
    if not pose_history_ok:
        _add(unavailable, "camera_history")

    history = _surface_centres(map_before)
    points, point_normals, normals_valid = _prepare_points(points_world, normals)
    points, point_normals, normals_valid = _limit_points(
        points, point_normals, normals_valid, cfg.cross_view_max_points
    )

    if history.shape[0] == 0 or points.shape[0] == 0:
        if history.shape[0] == 0:
            _add(unavailable, "history_surface")
        if points.shape[0] == 0:
            _add(unavailable, "current_points")
        return CrossViewReport(
            correspondence_count=0,
            p2p_median_m=None,
            p2p_p90_m=None,
            p2p_max_m=None,
            plane_median_m=None,
            plane_p90_m=None,
            normal_angle_median_deg=None,
            normal_angle_p90_deg=None,
            independent_views=int(independent_views),
            status=UNAVAILABLE,
            unavailable=tuple(unavailable),
        )

    tree = cKDTree(history)
    distance, _ = tree.query(points, k=1)
    distance = np.atleast_1d(np.asarray(distance, dtype=np.float64)).reshape(-1)
    matched = distance <= float(cfg.cross_view_max_distance_m)
    correspondence_count = int(np.count_nonzero(matched))

    p2p_median = p2p_p90 = p2p_max = None
    plane_median = plane_p90 = None
    angle_median = angle_p90 = None

    if correspondence_count > 0:
        matched_points = points[matched]
        p2p_median, p2p_p90, p2p_max = _summarise(distance[matched])

        residual, history_normal, plane_usable = _plane_fit_offsets(
            history, tree, matched_points, PLANE_NEIGHBOURS
        )
        if plane_usable.any():
            plane_median, plane_p90, _ = _summarise(residual[plane_usable])
        else:
            _add(unavailable, "plane_fit")

        if normals_valid is None:
            _add(unavailable, "current_normals")
        else:
            paired = plane_usable & normals_valid[matched]
            if paired.any():
                cosine = np.abs(
                    np.einsum(
                        "ij,ij->i",
                        point_normals[matched][paired],
                        history_normal[paired],
                    )
                )
                angle_deg = np.degrees(
                    np.arccos(np.clip(cosine, 0.0, 1.0))
                )
                angle_median, angle_p90, _ = _summarise(angle_deg)
            elif not normals_valid.any():
                _add(unavailable, "current_normals")
            else:
                _add(unavailable, "plane_fit")

    if correspondence_count < int(cfg.min_points_cross_view):
        status = UNAVAILABLE
        if correspondence_count == 0:
            _add(unavailable, "cross_view_correspondence")
        else:
            _add(unavailable, "min_points_cross_view")
    elif (p2p_p90 is not None and p2p_p90 > float(cfg.inconsistent_residual_p90_m)) or (
        angle_median is not None
        and angle_median > float(cfg.inconsistent_normal_deg)
    ):
        status = DEGRADED
    else:
        status = AVAILABLE

    return CrossViewReport(
        correspondence_count=correspondence_count,
        p2p_median_m=p2p_median,
        p2p_p90_m=p2p_p90,
        p2p_max_m=p2p_max,
        plane_median_m=plane_median,
        plane_p90_m=plane_p90,
        normal_angle_median_deg=angle_median,
        normal_angle_p90_deg=angle_p90,
        independent_views=int(independent_views),
        status=status,
        unavailable=tuple(unavailable),
    )


# --------------------------------------------------------------------- inputs
def _add(tokens: list[str], token: str) -> None:
    if token not in tokens:
        tokens.append(token)


def _prepare_points(
    points_world: np.ndarray, normals: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return finite points, unit normals (NaN rows) and the normals' valid mask."""
    points = np.asarray(points_world, dtype=np.float64)
    if points.size == 0:
        points = np.zeros((0, 3), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_world must have shape (N, 3)")

    normal_array: np.ndarray | None = None
    if normals is not None:
        normal_array = np.asarray(normals, dtype=np.float64)
        if normal_array.size == 0:
            normal_array = np.zeros((0, 3), dtype=np.float64)
        if normal_array.shape != points.shape:
            raise ValueError("normals must have the same (N, 3) shape as points_world")

    if points.shape[0]:
        finite = np.isfinite(points).all(axis=1)
        if not finite.all():
            points = points[finite]
            if normal_array is not None:
                normal_array = normal_array[finite]

    if normal_array is None:
        return points, None, None

    count = int(normal_array.shape[0])
    valid = np.zeros(count, dtype=bool)
    unit = np.zeros((count, 3), dtype=np.float64)
    if count:
        lengths = np.linalg.norm(normal_array, axis=1)
        valid = np.isfinite(normal_array).all(axis=1) & (lengths > _NORMAL_EPS)
        if valid.any():
            unit[valid] = normal_array[valid] / lengths[valid, None]
    return points, unit, valid


def _limit_points(
    points: np.ndarray,
    normals: np.ndarray | None,
    normals_valid: np.ndarray | None,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Deterministically cap the current cloud, keeping normals aligned."""
    limit = int(max_points)
    keep = _subsample_indices(int(points.shape[0]), limit)
    if keep.shape[0] == points.shape[0]:
        return points, normals, normals_valid
    kept_points = points[keep]
    kept_normals = None if normals is None else normals[keep]
    kept_valid = None if normals_valid is None else normals_valid[keep]
    return kept_points, kept_normals, kept_valid


def _subsample_indices(count: int, limit: int) -> np.ndarray:
    limit = max(0, int(limit))
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    if limit == 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    return np.sort(rng.choice(count, size=limit, replace=False))


# ----------------------------------------------------------------- map / pose
def _surface_centres(map_before: Any) -> np.ndarray:
    """World centres of the map's ``SURFACE`` voxels; never writes to the map."""
    if map_before is None:
        raise ValueError("map_before is required (the pre-fusion voxel map)")
    state = getattr(map_before, "state", None)
    if state is None:
        raise ValueError("map_before must expose a flat 'state' array")
    centres = getattr(map_before, "_centres", None)
    if not callable(centres):
        raise ValueError("map_before must expose a '_centres(flat)' method")
    flat = np.flatnonzero(np.asarray(state) == SURFACE_STATE)
    if flat.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    out = np.asarray(centres(flat), dtype=np.float64)
    if out.shape != (flat.size, 3):
        raise ValueError(
            f"map_before._centres returned {out.shape}, expected {(flat.size, 3)}"
        )
    return out


def _as_matrix(pose: Any) -> np.ndarray | None:
    """Coerce a camera pose to a finite ``4x4`` array, or ``None``."""
    if pose is None:
        return None
    value: Any = pose
    matrix_method = getattr(value, "matrix", None)
    if callable(matrix_method):
        try:
            value = matrix_method()
        except (TypeError, ValueError):
            return None
    else:
        rotation = getattr(value, "rotation", None)
        translation = getattr(value, "translation", None)
        if rotation is not None and translation is not None:
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = np.asarray(rotation, dtype=np.float64)
            matrix[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
            value = matrix
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4, 4) or not np.isfinite(array).all():
        return None
    return array


def _independent_views(
    past_camera_poses: Sequence[Any],
    current_camera_pose: Any,
    *,
    min_translation_m: float = INDEPENDENT_VIEW_MIN_TRANSLATION_M,
    min_rotation_deg: float = INDEPENDENT_VIEW_MIN_ROTATION_DEG,
) -> tuple[int, bool]:
    """Count past poses far enough from the current one; report computability."""
    current = _as_matrix(current_camera_pose)
    poses: list[Any] = list(past_camera_poses or ())
    if current is None or not poses:
        return 0, False

    count = 0
    for pose in poses:
        matrix = _as_matrix(pose)
        if matrix is None:
            continue
        relative_rotation = current[:3, :3].T @ matrix[:3, :3]
        cosine = 0.5 * (float(np.trace(relative_rotation)) - 1.0)
        angle_deg = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
        translation_m = float(
            np.linalg.norm(matrix[:3, 3] - current[:3, 3])
        )
        if translation_m >= float(min_translation_m) or angle_deg >= float(
            min_rotation_deg
        ):
            count += 1
    return count, True


# ------------------------------------------------------------------- geometry
def _plane_fit_offsets(
    history: np.ndarray,
    tree: cKDTree,
    query_points: np.ndarray,
    neighbours: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA plane per query point; offsets, unit normals and a usability mask.

    A neighbourhood is rejected when it is coincident (largest eigenvalue at
    numerical zero) or collinear (second eigenvalue negligible next to the
    largest), because in both cases the plane normal is arbitrary.
    """
    count = int(query_points.shape[0])
    residual = np.zeros(count, dtype=np.float64)
    normals = np.zeros((count, 3), dtype=np.float64)
    usable = np.zeros(count, dtype=bool)
    if count == 0:
        return residual, normals, usable

    k = min(int(neighbours), int(history.shape[0]))
    if k < PLANE_MIN_NEIGHBOURS:
        return residual, normals, usable

    _, index = tree.query(query_points, k=k)
    index = np.asarray(index, dtype=np.int64).reshape(count, k)
    neighbourhood = history[index]                       # (count, k, 3)
    centroid = neighbourhood.mean(axis=1)
    centred = neighbourhood - centroid[:, None, :]
    covariance = np.einsum("mki,mkj->mij", centred, centred) / float(k)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    largest = eigenvalues[:, 2]
    middle = eigenvalues[:, 1]
    degenerate = (largest <= _PLANE_COINCIDENT_M4) | (
        middle <= _PLANE_COLLINEAR_RATIO * largest
    )

    candidate_normals = eigenvectors[:, :, 0]            # smallest eigenvalue
    offsets = query_points - centroid
    distances = np.abs(np.einsum("mi,mi->m", candidate_normals, offsets))

    usable = ~degenerate
    residual[usable] = distances[usable]
    normals[usable] = candidate_normals[usable]
    return residual, normals, usable


def _summarise(values: np.ndarray) -> tuple[float | None, float | None, float | None]:
    """Robust ``(median, p90, max)`` of a finite 1-D array."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return None, None, None
    return (
        float(np.median(array)),
        float(np.quantile(array, 0.9)),
        float(np.max(array)),
    )


__all__ = [
    "PLANE_NEIGHBOURS",
    "PLANE_MIN_NEIGHBOURS",
    "INDEPENDENT_VIEW_MIN_TRANSLATION_M",
    "INDEPENDENT_VIEW_MIN_ROTATION_DEG",
    "SUBSAMPLE_SEED",
    "assess_cross_view",
]
