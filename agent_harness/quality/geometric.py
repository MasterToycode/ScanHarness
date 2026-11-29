"""Per-frame geometric quality of one target observation (M4-2.2B).

Given a depth image, the target mask, the pinhole intrinsics and
``T_world_from_camera_optical``, this module unprojects the valid target
pixels and reports five geometric quantities:

* ``density_per_m2`` / ``mean_spacing_m`` — how finely the target surface is
  sampled in 3-D,
* ``incidence_deg_median`` / ``incidence_deg_p10`` — how oblique the view is,
* ``plane_residual_rms_m`` / ``curvature`` / ``outlier_ratio`` — how planar the
  local surface patches are.

Honesty rules (they come from the frozen contract, not from taste):

* every quantity that cannot be computed is ``None`` **and** its field name is
  listed in ``unavailable``; nothing is zero-filled.  The invariant is exact:
  ``report.unavailable`` is the tuple of all ``None`` metric fields;
* the normals come from a local PCA whose sign is arbitrary, so every consumer
  must treat them as sign-agnostic.  All angles here use ``|cos|``, which is
  why flipping a normal cannot change the reported incidence;
* ``max_incidence_deg`` only changes ``status``; oblique samples are reported,
  never clipped away (dropping them would fake a better sample set);
* no ground truth, no Isaac, no belief-map access: this is a pure function of
  the recorded frame.  Imports are NumPy + SciPy only.

Known measurement caveats (deliberate, documented rather than hidden):

* ``density_per_m2`` is a **sampling proxy**, ``mean(neighbour count in a
  sphere of radius r) / (pi r^2)``, measured on the analysed (decimated)
  subset.  ``sample_stride`` and ``max_points`` therefore lower it; only
  compare frames analysed with the same ``QualityConfig``.
* the neighbourhood fit is second order, so plane residual reacts to depth
  noise and discontinuities, not to smooth curvature; ``curvature`` is the
  separate first-order signal for smooth curvature.
* a pixel counts as valid when its depth is finite and positive; near/far
  clipping is the sensor stage's job and is not repeated here.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree

from .contracts import (
    AVAILABLE,
    DEGRADED,
    UNAVAILABLE,
    GeometricQualityReport,
    QualityConfig,
)

# Fixed seed: the point subsample must be identical on every run and machine,
# otherwise two analyses of the same frame would disagree.
_SUBSAMPLE_SEED = 20261119

# The metric fields carried by ``GeometricQualityReport``; ``unavailable`` is
# built from this tuple so the two can never drift apart.
_METRIC_FIELDS: tuple[str, ...] = (
    "density_per_m2",
    "mean_spacing_m",
    "incidence_deg_median",
    "incidence_deg_p10",
    "plane_residual_rms_m",
    "curvature",
    "outlier_ratio",
)


def _as_pose_matrix(world_from_camera: Any) -> np.ndarray:
    """Return a validated 4x4 ``T_world_from_camera_optical``.

    Accepts a plain ``(4, 4)`` array, an object exposing ``matrix()`` (e.g.
    :class:`rgbd_recon.transforms.Transform`) or an object exposing
    ``as_matrix()``.  Duck typing keeps this module free of project imports.
    """

    candidate = world_from_camera
    if not isinstance(candidate, np.ndarray):
        to_matrix = getattr(candidate, "matrix", None)
        if callable(to_matrix):
            candidate = to_matrix()
        else:
            to_as_matrix = getattr(candidate, "as_matrix", None)
            if callable(to_as_matrix):
                candidate = to_as_matrix()

    matrix = np.asarray(candidate, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"world_from_camera must be (4, 4), got shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("world_from_camera contains non-finite values")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9):
        raise ValueError(f"last world_from_camera row must be [0, 0, 0, 1], got {matrix[3]}")
    return matrix


def _read_intrinsics(
    intrinsics: Any, height: int, width: int
) -> tuple[float, float, float, float]:
    """Read ``fx, fy, cx, cy`` from an object or a mapping, with sanity checks.

    Also rejects intrinsics that were declared for a different image size,
    because silently pairing downsampled pixels with the original focal
    lengths corrupts every metric below.
    """

    def field(name: str) -> float:
        if isinstance(intrinsics, Mapping):
            if name not in intrinsics:
                raise ValueError(f"intrinsics is missing {name!r}")
            return float(intrinsics[name])
        try:
            return float(getattr(intrinsics, name))
        except AttributeError as exc:  # pragma: no cover - defensive
            raise ValueError(f"intrinsics is missing {name!r}") from exc

    fx, fy, cx, cy = field("fx"), field("fy"), field("cx"), field("cy")
    for name, value in (("fx", fx), ("fy", fy), ("cx", cx), ("cy", cy)):
        if not np.isfinite(value):
            raise ValueError(f"intrinsics {name} must be finite, got {value!r}")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"intrinsics fx/fy must be positive, got fx={fx}, fy={fy}")

    if isinstance(intrinsics, Mapping):
        declared_width = intrinsics.get("width")
        declared_height = intrinsics.get("height")
    else:
        declared_width = getattr(intrinsics, "width", None)
        declared_height = getattr(intrinsics, "height", None)
    if declared_width is not None and int(declared_width) != int(width):
        raise ValueError(
            f"intrinsics width {int(declared_width)} does not match depth width {width}"
        )
    if declared_height is not None and int(declared_height) != int(height):
        raise ValueError(
            f"intrinsics height {int(declared_height)} does not match depth height {height}"
        )
    return fx, fy, cx, cy


def _select_pixels(
    depth: np.ndarray,
    target_mask: np.ndarray | None,
    *,
    stride: int,
    max_points: int,
) -> np.ndarray:
    """Flat row-major pixel indices of the analysed sample.

    ``stride`` decimates the valid pixels in row-major order; ``max_points``
    then draws a fixed-seed random subset.  The order of operations matters
    (decimate first, then cap) so the cap never biases the stride pattern.
    """

    valid = np.isfinite(depth) & (depth > 0.0)
    if target_mask is not None:
        valid &= target_mask

    flat = np.flatnonzero(valid)
    step = max(1, int(stride))
    if step > 1 and flat.size:
        flat = flat[::step]

    cap = int(max_points)
    if cap > 0 and flat.size > cap:
        rng = np.random.default_rng(_SUBSAMPLE_SEED)
        keep = np.sort(rng.choice(flat.size, size=cap, replace=False))
        flat = flat[keep]
    return flat


def _unproject(
    flat: np.ndarray,
    depth: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    world_from_camera: np.ndarray,
) -> np.ndarray:
    """Pinhole unprojection plus the ``camera_optical -> world`` rigid transform."""

    fx, fy, cx, cy = intrinsics
    width = int(depth.shape[1])
    z = depth.reshape(-1)[flat].astype(np.float64)
    u = (flat % width).astype(np.float64)
    v = (flat // width).astype(np.float64)

    camera_points = np.empty((flat.size, 3), dtype=np.float64)
    camera_points[:, 0] = (u - cx) * z / fx
    camera_points[:, 1] = (v - cy) * z / fy
    camera_points[:, 2] = z
    return camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def _density_per_m2(tree: cKDTree, points: np.ndarray, radius_m: float) -> float:
    """Mean neighbour count inside ``radius_m`` over ``pi r^2``.

    The count includes the query point itself: it is a sample of the surface
    too, and including it keeps a dense lattice's estimate unbiased.
    """

    counts = tree.query_ball_point(points, r=float(radius_m), return_length=True)
    return float(np.mean(np.asarray(counts, dtype=np.float64)) / (np.pi * radius_m**2))


def _mean_spacing_m(tree: cKDTree, points: np.ndarray) -> float | None:
    """Median nearest-neighbour distance, self excluded."""

    if points.shape[0] < 2:
        return None
    distances, _ = tree.query(points, k=2)
    return float(np.median(np.asarray(distances)[:, 1]))


def _neighbourhood_geometry(
    tree: cKDTree, points: np.ndarray, k_neighbors: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Local PCA per point.

    Returns ``(normals, residual_rms, curvature, signed_residuals)`` or
    ``None`` when fewer than three neighbours are available (a plane is not
    identifiable).  ``normals`` has arbitrary sign by construction.
    """

    k_eff = int(min(max(int(k_neighbors), 1), points.shape[0]))
    if k_eff < 3:
        return None

    _, indices = tree.query(points, k=k_eff)
    indices = np.asarray(indices)
    if indices.ndim != 2:
        return None

    neighbours = points[indices]                                   # (N, k, 3)
    centroid = neighbours.mean(axis=1, keepdims=True)
    centred = neighbours - centroid
    covariance = np.einsum("nki,nkj->nij", centred, centred) / float(k_eff)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]                                # arbitrary sign

    residuals = np.einsum("nki,ni->nk", centred, normals)          # (N, k)
    residual_rms = np.sqrt(np.mean(residuals**2, axis=1))

    total = eigenvalues.sum(axis=1)
    curvature = np.full(points.shape[0], np.nan, dtype=np.float64)
    positive = total > 0.0
    curvature[positive] = eigenvalues[positive, 0] / total[positive]
    return normals, residual_rms, curvature, residuals


def _incidence_deg(
    points: np.ndarray, normals: np.ndarray, camera_origin_world: np.ndarray
) -> tuple[float | None, float | None]:
    """Median / 10th-percentile incidence angle in degrees.

    ``|cos|`` makes the result independent of the PCA normal's sign.  Points
    sitting on the camera centre have no view ray and are dropped; if none
    remain the angles are unavailable.
    """

    rays = points - camera_origin_world[None, :]
    lengths = np.linalg.norm(rays, axis=1)
    usable = lengths > 1e-9
    if not np.any(usable):
        return None, None

    unit_rays = rays[usable] / lengths[usable, None]
    cosines = np.abs(np.einsum("ni,ni->n", normals[usable], unit_rays))
    angles = np.degrees(np.arccos(np.clip(cosines, 0.0, 1.0)))
    return float(np.median(angles)), float(np.quantile(angles, 0.1))


def assess_geometric_quality(
    depth_m: np.ndarray,
    target_mask: np.ndarray | None,
    intrinsics: Any,
    world_from_camera: Any,
    *,
    camera_origin_world: Any | None = None,
    config: QualityConfig | None = None,
) -> GeometricQualityReport:
    """Assess the geometry of the target pixels in one RGB-D frame.

    Parameters
    ----------
    depth_m:
        ``(H, W)`` floating-point depth in metres.  Non-finite and
        non-positive entries are invalid.
    target_mask:
        ``(H, W)`` boolean target mask, or ``None`` to treat the whole image
        as target (the layer must stay usable when ``target_mask_source`` is
        ``"none"``).
    intrinsics:
        Object with ``fx``/``fy``/``cx``/``cy`` (e.g.
        :class:`rgbd_recon.types.CameraIntrinsics`) or a mapping with those
        keys.  Declared ``width``/``height``, when present, must match.
    world_from_camera:
        ``T_world_from_camera_optical``, 4x4, or anything exposing
        ``matrix()``.
    camera_origin_world:
        Optional explicit camera centre for the incidence angle.  Defaults to
        the translation of ``world_from_camera``.
    config:
        :class:`QualityConfig`; defaults are engineering priors, not
        calibrated values.

    Returns
    -------
    GeometricQualityReport
        ``status`` is ``UNAVAILABLE`` below ``config.min_points_geometric``,
        ``DEGRADED`` when the median incidence or the median plane residual
        crosses its threshold, ``AVAILABLE`` otherwise.
    """

    depth = np.asarray(depth_m)
    if depth.ndim != 2:
        raise ValueError(f"depth_m must be (H, W), got shape {depth.shape}")
    if not np.issubdtype(depth.dtype, np.floating):
        raise TypeError(f"depth_m must be floating-point metres, got {depth.dtype}")
    height, width = int(depth.shape[0]), int(depth.shape[1])
    if height == 0 or width == 0:
        raise ValueError("depth_m must not be empty")

    cfg = config or QualityConfig()
    pose = _as_pose_matrix(world_from_camera)
    fx, fy, cx, cy = _read_intrinsics(intrinsics, height, width)

    mask: np.ndarray | None = None
    if target_mask is not None:
        mask = np.asarray(target_mask, dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError(
                f"target_mask shape {mask.shape} does not match depth shape {depth.shape}"
            )

    if camera_origin_world is None:
        origin = np.asarray(pose[:3, 3], dtype=np.float64)
    else:
        origin = np.asarray(camera_origin_world, dtype=np.float64).reshape(-1)
        if origin.size != 3:
            raise ValueError(f"camera_origin_world must have 3 entries, got {origin.size}")
        if not np.all(np.isfinite(origin)):
            raise ValueError("camera_origin_world contains non-finite values")

    flat = _select_pixels(
        depth, mask, stride=cfg.sample_stride, max_points=cfg.max_points
    )
    points = _unproject(flat, depth, (fx, fy, cx, cy), pose)
    sample_count = int(points.shape[0])

    if sample_count == 0 or sample_count < int(cfg.min_points_geometric):
        # Not enough evidence for any of the aggregates: report the count we
        # actually found and mark every metric unavailable.
        return GeometricQualityReport(
            sample_count=sample_count,
            density_per_m2=None,
            mean_spacing_m=None,
            incidence_deg_median=None,
            incidence_deg_p10=None,
            plane_residual_rms_m=None,
            curvature=None,
            outlier_ratio=None,
            status=UNAVAILABLE,
            unavailable=tuple(_METRIC_FIELDS),
        )

    tree = cKDTree(points)

    density: float | None = None
    radius = float(cfg.density_radius_m)
    if radius > 0.0:
        density = _density_per_m2(tree, points, radius)
    spacing = _mean_spacing_m(tree, points)

    incidence_median: float | None = None
    incidence_p10: float | None = None
    residual_median: float | None = None
    curvature_median: float | None = None
    outlier_ratio: float | None = None

    neighbourhood = _neighbourhood_geometry(tree, points, cfg.k_neighbors)
    if neighbourhood is not None:
        normals, residual_rms, curvature, residuals = neighbourhood

        incidence_median, incidence_p10 = _incidence_deg(points, normals, origin)

        residual_median = float(np.median(residual_rms))
        finite_curvature = curvature[np.isfinite(curvature)]
        if finite_curvature.size:
            curvature_median = float(np.median(finite_curvature))

        # Fraction of (point, neighbour) signed plane residuals above the
        # outlier threshold; a depth edge shows up here as a high ratio.
        outlier_ratio = float(
            np.mean(np.abs(residuals) > float(cfg.residual_outlier_m))
        )

    degraded = False
    if (
        incidence_median is not None
        and incidence_median > float(cfg.max_incidence_deg)
    ):
        degraded = True
    if residual_median is not None and residual_median > float(cfg.residual_outlier_m):
        degraded = True

    values = {
        "density_per_m2": density,
        "mean_spacing_m": spacing,
        "incidence_deg_median": incidence_median,
        "incidence_deg_p10": incidence_p10,
        "plane_residual_rms_m": residual_median,
        "curvature": curvature_median,
        "outlier_ratio": outlier_ratio,
    }

    return GeometricQualityReport(
        sample_count=sample_count,
        density_per_m2=density,
        mean_spacing_m=spacing,
        incidence_deg_median=incidence_median,
        incidence_deg_p10=incidence_p10,
        plane_residual_rms_m=residual_median,
        curvature=curvature_median,
        outlier_ratio=outlier_ratio,
        status=DEGRADED if degraded else AVAILABLE,
        unavailable=tuple(name for name in _METRIC_FIELDS if values[name] is None),
    )


__all__ = ["assess_geometric_quality"]
