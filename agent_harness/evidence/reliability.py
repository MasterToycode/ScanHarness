"""Geometric reliability evidence per surface patch (M3-2, reliability family).

What this module measures
-------------------------
Every number here is computed from **historical** data -- the surface voxels of
``target_map`` (fused by earlier frames) plus the ``historical`` depth
observations that produced them -- and is compared against the **current depth
frame, which has not been fused into the map yet**.  The current observation is
also excluded from ``historical`` by ``observation_id``.  The exclusion is not
cosmetic: a residual between the current frame and a map that already contains
the current frame is circular and reports ~0 for any input, including a grossly
wrong one.  ``cross_view_depth_residual_m`` therefore never compares the current
frame to a map produced by fusing that same frame.

No ground truth, no mesh, no simulator: the inputs are a voxel map, a patch
index, per-voxel observation counts and depth images with poses.  When the data
cannot support a metric the metric is ``UNAVAILABLE`` with a reason; no value is
fabricated.

Sub-voxel historical surface points
-----------------------------------
The map only stores 5 cm voxels, so a voxel *centre* can sit up to half a voxel
diagonal away from the surface it represents (0.043 m at ``res = 0.05``).  At the
default ``score_threshold_m = 0.02`` that bias would dominate every residual and
make even a perfect scan look unreliable.  For that reason each sampled voxel is
represented by the mean of the historical depth returns sampled at the voxel
centre's projection in the historical frames (see
:func:`_historical_surface_points`); the mean of points that all lie on one
surface stays on that surface.  Voxels that no historical frame covers fall back
to the map voxel centre, and the affected metric is marked ``DEGRADED``.

Per-patch metrics (keys are stable, units are part of the contract)
-------------------------------------------------------------------
``cross_view_depth_residual_m``  (m)
    Representative historical surface points are projected into the current
    camera; the current, unfused depth is sampled at the nearest pixel.  Samples
    are kept when the pixel is inside the frame, the depth is valid and inside
    ``[0.05, 20.0]`` m, and ``|z - depth| <= residual_outlier_m``.  The value is
    the median absolute optical-axis depth residual in metres.  UNAVAILABLE with
    ``no_historical_surface`` / ``no_current_depth_overlap`` /
    ``insufficient_samples`` (fewer than ``min_samples`` samples survive).
``point_to_plane_residual_m``  (m)
    A plane is fitted (PCA, smallest eigenvector) to the representative
    historical surface points.  Every current-depth pixel whose back-projected
    world point voxelises into this patch is measured against that plane; the
    value is the median absolute point-to-plane distance in metres.  UNAVAILABLE
    with ``patch_too_small`` (``voxel_count < min_patch_voxels``),
    ``degenerate_plane`` (collinear points), ``no_current_depth_overlap`` or
    ``insufficient_samples`` (fewer than 3 current points).
``depth_valid_ratio``  (ratio)
    Fraction of the patch's sampled historical surface points whose projection
    has a valid current depth reading (inside the frame, finite, in
    ``[0.05, 20.0]`` m).  Points that project outside the frame or behind the
    camera count as *not* valid, so this doubles as "does the current frame
    actually see this patch".
``incidence_deg``  (deg)
    Mean angle between the fitted patch normal and the vector from the patch
    centroid to the current camera centre; 0 deg is head-on.  The normal sign is
    arbitrary for a plane, so ``|cos|`` is used.  UNAVAILABLE with
    ``patch_too_small`` / ``degenerate_plane`` / ``camera_at_centroid``.
``camera_distance_m``  (m)
    Mean Euclidean distance between the current camera centre and the patch's
    representative surface points.
``local_plane_stability_m``  (m)
    RMS distance of the representative historical surface points to their own
    fitted plane: the noisiness of the historical surface.  UNAVAILABLE with
    ``patch_too_small`` / ``degenerate_plane``.
``reliability_score``  (ratio)
    ``0.45 * clip(1 - cross_view / score_threshold_m, 0, 1)
      + 0.35 * clip(1 - point_to_plane / score_threshold_m, 0, 1)
      + 0.20 * depth_valid_ratio``

    The weights are fixed constants, the thresholds are configuration (they are
    engineering thresholds, **not** learned parameters).  If exactly one residual
    metric is unavailable the remaining weights are renormalised and the metric
    is marked ``DEGRADED``; if both residuals are unavailable the score is
    ``UNAVAILABLE`` (a score built only from ``depth_valid_ratio`` would claim
    geometric agreement it never measured).

Scene aggregates
----------------
``reliability_score`` (surface-voxel-weighted mean), ``cross_view_depth_residual_m``
and ``point_to_plane_residual_m`` (median across patches), ``depth_valid_ratio``
(surface-voxel-weighted mean), ``unreliable_patch_fraction`` (fraction of scored
patches below 0.5), plus diagnostic counts.  ``PROVENANCE`` has no dedicated ids
for counts, so count aggregates carry ``PROVENANCE["aggregate"]``.

Performance
-----------
Work is vectorised per patch and per historical observation (never per pixel in
Python).  Per patch the cost is bounded by ``max_points_per_patch`` samples times
``max_history_observations`` frames for the historical refinement, plus one
projection of all valid current-depth pixels per call (shared by all patches).
A 100-voxel patch with 6 historical frames and 64 samples is a few hundred
microseconds; a measured 169-patch scene (729 surface voxels, 6 frames,
640x480 depth) runs in about 0.5 s on a CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import (
    Availability,
    MetricValue,
    PROVENANCE,
    UNIT_DEGREE,
    count_metric,
    metre_metric,
    ratio_metric,
)

#: Depth window, metres.  Mirrors the ``MapSpec`` defaults used by the voxel
#: map so that "valid depth" means the same thing in both places.
DEPTH_MIN_M = 0.05
DEPTH_MAX_M = 20.0

#: Value of ``m2b.mapping.voxel_map.SURFACE``.  Kept as a local constant so the
#: evidence package does not import the M2-B stack (M3-1 dependency rule).
MAP_STATE_SURFACE = 2

#: Reliability-score weights (see the module docstring).  Configuration only
#: supplies the thresholds; these weights are fixed.
_SCORE_WEIGHT_CROSS_VIEW = 0.45
_SCORE_WEIGHT_POINT_TO_PLANE = 0.35
_SCORE_WEIGHT_DEPTH_VALID = 0.20

#: A patch scoring below this is counted by ``unreliable_patch_fraction``.
_UNRELIABLE_SCORE_THRESHOLD = 0.5

#: A median distance needs at least three current points to mean anything.
_MIN_POINTS_POINT_TO_PLANE = 3
#: A PCA plane needs at least three points; below that the fit is undefined.
_MIN_POINTS_FOR_PLANE = 3
#: Eigenvalue ratio below which the point set is treated as collinear.
_DEGENERATE_EIGEN_RATIO = 1e-6

_EPS = 1e-12


# --------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics for one depth image (pixels and metres).

    ``fx``/``fy`` are focal lengths in pixels, ``cx``/``cy`` the principal point
    in pixel coordinates (``u`` right, ``v`` down), ``width``/``height`` the
    image size.  Pixel coordinates are continuous; pixel *centres* are integers.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        for name in ("fx", "fy"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"Intrinsics.{name} must be finite and > 0, got {value!r}")
        for name in ("cx", "cy"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"Intrinsics.{name} must be finite, got {value!r}")
        if int(self.width) <= 1 or int(self.height) <= 1:
            raise ValueError("Intrinsics.width and height must be > 1")

    @property
    def K(self) -> np.ndarray:
        """The 3x3 pinhole matrix ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``."""

        return np.array(
            [
                [float(self.fx), 0.0, float(self.cx)],
                [0.0, float(self.fy), float(self.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def project(self, points_cam_m) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project camera-frame points to pixels.

        ``points_cam_m`` has shape ``(..., 3)`` in the optical frame
        (``+X right, +Y down, +Z forward``) and metres.  Returns ``(u, v, z)``
        with the same leading shape: continuous pixel coordinates and the
        optical-axis depth in metres.  Pixels outside the image are **not**
        clipped -- callers decide what to do with them.  Points with ``z <= 0``
        are behind the camera; their ``u``/``v`` are meaningless but the caller
        can reject them via the returned ``z``.
        """

        pts = _points3(points_cam_m, "points_cam_m")
        z = pts[..., 2]
        safe = np.where(z != 0.0, z, 1.0)
        u = pts[..., 0] * float(self.fx) / safe + float(self.cx)
        v = pts[..., 1] * float(self.fy) / safe + float(self.cy)
        return u, v, z


@dataclass(frozen=True)
class HistoricalObservation:
    """One depth frame that was fused into the map *before* the current frame.

    ``depth_m`` is ``(H, W)`` metres along the optical axis; non-finite,
    non-positive or out-of-window pixels count as missing.  The arrays are read
    only (they are not copied, so callers must not mutate them).  Equality of
    two instances is not meaningful for array fields; use ``observation_id``.
    """

    observation_id: str
    depth_m: np.ndarray
    intrinsics: Intrinsics
    world_from_optical: np.ndarray
    target_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.observation_id, str) or not self.observation_id:
            raise ValueError("HistoricalObservation.observation_id must be a non-empty string")
        if not isinstance(self.intrinsics, Intrinsics):
            raise TypeError("HistoricalObservation.intrinsics must be an Intrinsics")
        depth = np.asarray(self.depth_m)
        if depth.ndim != 2:
            raise ValueError(f"HistoricalObservation.depth_m must be 2-D, got shape {depth.shape}")
        expected = (int(self.intrinsics.height), int(self.intrinsics.width))
        if depth.shape != expected:
            raise ValueError(f"HistoricalObservation.depth_m shape {depth.shape} does not match intrinsics {expected}")
        _as_transform(self.world_from_optical, "HistoricalObservation.world_from_optical")
        if self.target_mask is not None:
            mask = np.asarray(self.target_mask)
            if mask.shape != expected:
                raise ValueError(
                    f"HistoricalObservation.target_mask shape {mask.shape} does not match intrinsics {expected}"
                )


@dataclass(frozen=True)
class ReliabilityConfig:
    """Thresholds and bounds for the reliability family.

    ``score_threshold_m`` is the residual at which the score contribution of a
    residual metric reaches zero; ``residual_outlier_m`` drops samples that are
    too far apart to be the same surface (occlusion, moving objects).
    """

    max_history_observations: int = 6
    max_points_per_patch: int = 64
    residual_outlier_m: float = 0.10
    min_patch_voxels: int = 4
    min_samples: int = 8
    score_threshold_m: float = 0.02
    subsample_seed: int = 0

    def __post_init__(self) -> None:
        if int(self.max_history_observations) < 0:
            raise ValueError("max_history_observations must be >= 0")
        if int(self.max_points_per_patch) < 1:
            raise ValueError("max_points_per_patch must be >= 1")
        if not np.isfinite(self.residual_outlier_m) or float(self.residual_outlier_m) <= 0.0:
            raise ValueError("residual_outlier_m must be finite and > 0")
        if int(self.min_patch_voxels) < _MIN_POINTS_FOR_PLANE:
            raise ValueError("min_patch_voxels must be >= 3 (a PCA plane needs three points)")
        if int(self.min_samples) < 1:
            raise ValueError("min_samples must be >= 1")
        if not np.isfinite(self.score_threshold_m) or float(self.score_threshold_m) <= 0.0:
            raise ValueError("score_threshold_m must be finite and > 0")
        if int(self.subsample_seed) < 0:
            raise ValueError("subsample_seed must be >= 0")


@dataclass
class ReliabilityResult:
    """Reliability evidence for every patch of one map version.

    ``patches`` maps ``patch_id`` to ``{metric_name: MetricValue}`` (seven metrics
    per patch).  ``aggregates`` holds scene-level metrics.  ``unavailable`` is the
    sorted list of ``reliability.<metric>`` ids that were UNAVAILABLE somewhere,
    which lets a report audit what the system could *not* measure this frame.
    """

    patches: dict[str, dict[str, MetricValue]]
    aggregates: dict[str, MetricValue]
    unavailable: tuple[str, ...]


# -------------------------------------------------------------------- public
def compute(
    *,
    target_map: Any,
    patch_index: Any,
    voxel_history: Mapping[str, np.ndarray],
    current_depth_m: np.ndarray,
    current_intrinsics: Intrinsics,
    current_world_from_optical: np.ndarray,
    historical: Sequence[HistoricalObservation],
    current_observation_id: str | None = None,
    config: ReliabilityConfig | None = None,
) -> ReliabilityResult:
    """Compute the reliability family for one map version.

    ``target_map`` must expose ``lo`` (3,), ``dims`` (3,), ``res``, ``state``
    (flat, ``SURFACE == 2``) and ``n`` -- i.e. the read-only surface of
    :class:`m2b.mapping.voxel_map.VoxelMap`.  ``patch_index`` must expose
    ``patch_ids`` and ``patch_id_of_flat(flat_indices)`` -- the surface of
    :class:`agent_harness.evidence.patches.SurfacePatchIndex`.

    ``voxel_history`` is :meth:`agent_harness.belief.BeliefMap.voxel_history`
    (``obs_count`` and friends, flat, read-only).  When it is populated, a map
    voxel counts as *historical surface* only if ``obs_count > 0``; when it is
    empty (the belief has not recorded any observation yet) every map surface
    voxel is treated as historical, because the current frame is not fused.

    ``historical`` is assumed to be ordered oldest first; the newest
    ``config.max_history_observations`` frames are used after the current
    observation (``current_observation_id``) has been removed.
    """

    cfg = config if config is not None else ReliabilityConfig()
    if not isinstance(cfg, ReliabilityConfig):
        raise TypeError("config must be a ReliabilityConfig")
    if not isinstance(current_intrinsics, Intrinsics):
        raise TypeError("current_intrinsics must be an Intrinsics")

    depth = np.asarray(current_depth_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError(f"current_depth_m must be 2-D, got shape {depth.shape}")
    if depth.shape != (int(current_intrinsics.height), int(current_intrinsics.width)):
        raise ValueError(
            f"current_depth_m shape {depth.shape} does not match intrinsics "
            f"{(int(current_intrinsics.height), int(current_intrinsics.width))}"
        )
    T_current = _as_transform(current_world_from_optical, "current_world_from_optical")
    history = _select_history(historical, current_observation_id, int(cfg.max_history_observations))

    lo, dims, res = _map_geometry(target_map)
    inv_res = 1.0 / res
    state = np.asarray(target_map.state)
    if state.ndim != 1:
        raise ValueError("target_map.state must be a flat 1-D array")
    flat_surface = np.flatnonzero(state == np.uint8(MAP_STATE_SURFACE))

    patch_ids = _resolve_patch_ids(patch_index, flat_surface)
    n_patches = len(patch_ids)
    ordinal, flat_historical = _assign_patch_ordinals(
        patch_index, patch_ids, flat_surface, voxel_history, int(state.size)
    )
    groups = _group_indices(ordinal, n_patches)
    centres_historical = _centres_from_flat(flat_historical, lo, dims, res)

    current_by_patch = _current_points_by_patch(
        depth, current_intrinsics, T_current, flat_historical, ordinal, n_patches, lo, dims, inv_res
    )

    rng = np.random.default_rng(int(cfg.subsample_seed))
    camera_centre = np.array(T_current[:3, 3], dtype=np.float64)
    patch_metrics: dict[str, dict[str, MetricValue]] = {}
    voxel_counts: dict[str, int] = {}

    for index, patch_id in enumerate(patch_ids):
        voxel_index = groups[index]
        voxel_count = int(voxel_index.size)
        voxel_counts[patch_id] = voxel_count
        patch_metrics[patch_id] = _patch_metrics(
            patch_id=patch_id,
            voxel_count=voxel_count,
            centres=centres_historical[voxel_index] if voxel_count else np.empty((0, 3), dtype=np.float64),
            current_points=current_by_patch[index],
            history=history,
            current_depth=depth,
            current_intrinsics=current_intrinsics,
            T_current=T_current,
            camera_centre=camera_centre,
            rng=rng,
            config=cfg,
        )

    aggregates = _aggregates(patch_metrics, voxel_counts, len(patch_ids), len(history), int(flat_historical.size))
    unavailable = _unavailable_ids(patch_metrics, aggregates)
    return ReliabilityResult(patches=patch_metrics, aggregates=aggregates, unavailable=unavailable)


# --------------------------------------------------------------- one patch
def _patch_metrics(
    *,
    patch_id: str,
    voxel_count: int,
    centres: np.ndarray,
    current_points: np.ndarray,
    history: Sequence[HistoricalObservation],
    current_depth: np.ndarray,
    current_intrinsics: Intrinsics,
    T_current: np.ndarray,
    camera_centre: np.ndarray,
    rng: np.random.Generator,
    config: ReliabilityConfig,
) -> dict[str, MetricValue]:
    """Compute the seven reliability metrics for a single patch."""

    if voxel_count == 0:
        return _all_unavailable(voxel_count=0, config=config)

    # Deterministic subsample of the patch's historical surface voxels.
    if voxel_count > int(config.max_points_per_patch):
        picked = np.sort(rng.choice(voxel_count, size=int(config.max_points_per_patch), replace=False))
        base = centres[picked]
    else:
        base = centres
    points, refined_counts = _historical_surface_points(base, history)
    n_points = int(points.shape[0])
    refined_fraction = float(np.count_nonzero(refined_counts)) / float(n_points)
    inputs_surface = ("historical_surface", f"refined:{int(np.count_nonzero(refined_counts))}/{n_points}")

    # --- projections of the historical surface into the current camera ------
    cam_points = _to_camera(points, T_current)
    u, v, z = current_intrinsics.project(cam_points)
    ui, vi, inside = _nearest_pixels(u, v, int(current_intrinsics.width), int(current_intrinsics.height))
    inside &= z > 0.0
    sampled_depth = np.zeros(n_points, dtype=np.float64)
    if inside.any():
        sampled_depth[inside] = current_depth[vi[inside], ui[inside]]
    valid_depth = inside & (sampled_depth >= DEPTH_MIN_M) & (sampled_depth <= DEPTH_MAX_M) & (sampled_depth > 0.0)

    metrics: dict[str, MetricValue] = {}

    # --- 1. cross-view depth residual (m) -----------------------------------
    if not np.any(valid_depth):
        metrics["cross_view_depth_residual_m"] = metre_metric(
            "cross_view_depth_residual_m",
            None,
            PROVENANCE["cross_view_residual"],
            sample_count=int(np.count_nonzero(inside)),
            inputs=("current_depth",) + inputs_surface,
            reason="no_current_depth_overlap",
        )
    else:
        residual = np.abs(z[valid_depth] - sampled_depth[valid_depth])
        kept = residual[residual <= float(config.residual_outlier_m)]
        if kept.size < int(config.min_samples):
            metrics["cross_view_depth_residual_m"] = metre_metric(
                "cross_view_depth_residual_m",
                None,
                PROVENANCE["cross_view_residual"],
                sample_count=int(kept.size),
                inputs=("current_depth",) + inputs_surface,
                reason="insufficient_samples",
            )
        else:
            metrics["cross_view_depth_residual_m"] = metre_metric(
                "cross_view_depth_residual_m",
                float(np.median(kept)),
                PROVENANCE["cross_view_residual"],
                sample_count=int(kept.size),
                inputs=("current_depth",) + inputs_surface,
                degraded=refined_fraction < 1.0,
            )

    # --- plane fit shared by metrics 2, 4 and 6 -----------------------------
    plane = _fit_plane(points) if voxel_count >= _MIN_POINTS_FOR_PLANE else None

    # --- 2. point-to-plane residual (m) --------------------------------------
    metrics["point_to_plane_residual_m"] = _point_to_plane_metric(
        voxel_count=voxel_count,
        plane=plane,
        current_points=current_points,
        config=config,
        degraded=refined_fraction < 1.0,
    )

    # --- 3. depth validity ratio (0..1) -------------------------------------
    metrics["depth_valid_ratio"] = ratio_metric(
        "depth_valid_ratio",
        float(np.count_nonzero(valid_depth)) / float(n_points),
        PROVENANCE["depth_valid_ratio"],
        sample_count=n_points,
        inputs=("current_depth",) + inputs_surface,
    )

    # --- 4. incidence angle (deg) -------------------------------------------
    metrics["incidence_deg"] = _incidence_metric(plane=plane, camera_centre=camera_centre, voxel_count=voxel_count)

    # --- 5. camera distance (m) ---------------------------------------------
    distance = np.linalg.norm(points - camera_centre[None, :], axis=1)
    metrics["camera_distance_m"] = metre_metric(
        "camera_distance_m",
        float(np.mean(distance)),
        PROVENANCE["distance"],
        sample_count=n_points,
        inputs=("current_camera",) + inputs_surface,
    )

    # --- 6. local plane stability (m) ---------------------------------------
    metrics["local_plane_stability_m"] = _stability_metric(plane=plane, voxel_count=voxel_count, n_points=n_points)

    # --- 7. reliability score (0..1) ----------------------------------------
    metrics["reliability_score"] = _score_metric(
        metrics,
        valid_ratio=float(np.count_nonzero(valid_depth)) / float(n_points),
        config=config,
        degraded=refined_fraction < 1.0,
    )

    return metrics


def _all_unavailable(*, voxel_count: int, config: ReliabilityConfig) -> dict[str, MetricValue]:
    """Every metric UNAVAILABLE for a patch with no historical surface voxels."""

    del config  # thresholds do not change the reason for a missing patch
    geometric_reason = "patch_too_small"
    surface_reason = "no_historical_surface"
    return {
        "cross_view_depth_residual_m": metre_metric(
            "cross_view_depth_residual_m", None, PROVENANCE["cross_view_residual"],
            reason=surface_reason, inputs=("current_depth", "historical_surface"),
        ),
        "point_to_plane_residual_m": metre_metric(
            "point_to_plane_residual_m", None, PROVENANCE["point_to_plane"],
            reason=geometric_reason, inputs=("current_depth", "historical_plane"),
        ),
        "depth_valid_ratio": ratio_metric(
            "depth_valid_ratio", None, PROVENANCE["depth_valid_ratio"],
            reason=surface_reason, inputs=("current_depth",),
        ),
        "incidence_deg": _degree_metric(
            "incidence_deg", None, PROVENANCE["incidence"], reason=geometric_reason,
            inputs=("historical_plane", "current_camera"),
        ),
        "camera_distance_m": metre_metric(
            "camera_distance_m", None, PROVENANCE["distance"],
            reason=surface_reason, inputs=("historical_surface", "current_camera"),
        ),
        "local_plane_stability_m": metre_metric(
            "local_plane_stability_m", None, PROVENANCE["plane_stability"],
            reason=geometric_reason, inputs=("historical_plane",),
        ),
        "reliability_score": ratio_metric(
            "reliability_score", None, PROVENANCE["reliability_score"],
            reason="no_reliability_data",
            inputs=("cross_view", "point_to_plane", "depth_valid_ratio"),
        ),
    }


def _point_to_plane_metric(
    *,
    voxel_count: int,
    plane: tuple[np.ndarray, np.ndarray, float] | None,
    current_points: np.ndarray,
    config: ReliabilityConfig,
    degraded: bool,
) -> MetricValue:
    name = "point_to_plane_residual_m"
    provenance = PROVENANCE["point_to_plane"]
    inputs = ("current_depth", "historical_plane")
    if voxel_count < int(config.min_patch_voxels):
        return metre_metric(name, None, provenance, reason="patch_too_small", inputs=inputs)
    if plane is None:
        return metre_metric(name, None, provenance, reason="degenerate_plane", inputs=inputs)
    if current_points.shape[0] == 0:
        return metre_metric(name, None, provenance, reason="no_current_depth_overlap", inputs=inputs)
    centroid, normal, _rms = plane
    distance = np.abs((current_points - centroid[None, :]) @ normal)
    if distance.size < _MIN_POINTS_POINT_TO_PLANE:
        return metre_metric(
            name, None, provenance, reason="insufficient_samples",
            sample_count=int(distance.size), inputs=inputs,
        )
    return metre_metric(
        name, float(np.median(distance)), provenance,
        sample_count=int(distance.size), inputs=inputs, degraded=degraded,
    )


def _incidence_metric(
    *,
    plane: tuple[np.ndarray, np.ndarray, float] | None,
    camera_centre: np.ndarray,
    voxel_count: int,
) -> MetricValue:
    name = "incidence_deg"
    provenance = PROVENANCE["incidence"]
    inputs = ("historical_plane", "current_camera")
    if voxel_count < _MIN_POINTS_FOR_PLANE:
        return _degree_metric(name, None, provenance, reason="patch_too_small", inputs=inputs)
    if plane is None:
        return _degree_metric(name, None, provenance, reason="degenerate_plane", inputs=inputs)
    centroid, normal, _rms = plane
    to_camera = np.asarray(camera_centre, dtype=np.float64) - centroid
    length = float(np.linalg.norm(to_camera))
    if length <= 1e-9:
        return _degree_metric(name, None, provenance, reason="camera_at_centroid", inputs=inputs)
    cosine = abs(float(np.dot(normal, to_camera / length)))
    angle = float(np.degrees(np.arccos(min(max(cosine, 0.0), 1.0))))
    return _degree_metric(name, angle, provenance, sample_count=1, inputs=inputs)


def _stability_metric(
    *,
    plane: tuple[np.ndarray, np.ndarray, float] | None,
    voxel_count: int,
    n_points: int,
) -> MetricValue:
    name = "local_plane_stability_m"
    provenance = PROVENANCE["plane_stability"]
    inputs = ("historical_plane",)
    if voxel_count < _MIN_POINTS_FOR_PLANE:
        return metre_metric(name, None, provenance, reason="patch_too_small", inputs=inputs)
    if plane is None:
        return metre_metric(name, None, provenance, reason="degenerate_plane", inputs=inputs)
    return metre_metric(name, float(plane[2]), provenance, sample_count=int(n_points), inputs=inputs)


def _score_metric(
    metrics: Mapping[str, MetricValue],
    *,
    valid_ratio: float,
    config: ReliabilityConfig,
    degraded: bool,
) -> MetricValue:
    """Weighted combination of the two residuals and the depth validity ratio."""

    name = "reliability_score"
    provenance = PROVENANCE["reliability_score"]
    inputs = ("cross_view", "point_to_plane", "depth_valid_ratio")
    threshold = float(config.score_threshold_m)
    cross_view = metrics["cross_view_depth_residual_m"].value
    point_to_plane = metrics["point_to_plane_residual_m"].value
    if cross_view is None and point_to_plane is None:
        return ratio_metric(name, None, provenance, reason="no_residual_metrics", inputs=inputs)

    terms: list[float] = []
    weights: list[float] = []
    if cross_view is not None:
        terms.append(min(max(1.0 - float(cross_view) / threshold, 0.0), 1.0))
        weights.append(_SCORE_WEIGHT_CROSS_VIEW)
    if point_to_plane is not None:
        terms.append(min(max(1.0 - float(point_to_plane) / threshold, 0.0), 1.0))
        weights.append(_SCORE_WEIGHT_POINT_TO_PLANE)
    terms.append(min(max(float(valid_ratio), 0.0), 1.0))
    weights.append(_SCORE_WEIGHT_DEPTH_VALID)

    total_weight = float(sum(weights))
    value = float(sum(term * weight for term, weight in zip(terms, weights)) / total_weight)
    partial = cross_view is None or point_to_plane is None
    return ratio_metric(
        name, value, provenance,
        sample_count=int(metrics["cross_view_depth_residual_m"].sample_count),
        inputs=inputs,
        degraded=bool(degraded or partial),
    )


# ------------------------------------------------------------------ aggregates
def _aggregates(
    patch_metrics: Mapping[str, Mapping[str, MetricValue]],
    voxel_counts: Mapping[str, int],
    patch_count: int,
    history_count: int,
    historical_voxel_count: int,
) -> dict[str, MetricValue]:
    """Scene-level roll-up; counts carry ``PROVENANCE["aggregate"]``."""

    score_pairs: list[tuple[float, float]] = []
    valid_pairs: list[tuple[float, float]] = []
    cross_view_values: list[float] = []
    point_to_plane_values: list[float] = []
    unreliable = 0
    degraded = {"score": False, "cross_view": False, "point_to_plane": False, "valid": False}

    for patch_id, metrics in patch_metrics.items():
        weight = float(voxel_counts.get(patch_id, 0))
        score = metrics["reliability_score"]
        if score.value is not None:
            score_pairs.append((float(score.value), weight))
            if score.availability is Availability.DEGRADED:
                degraded["score"] = True
            if float(score.value) < _UNRELIABLE_SCORE_THRESHOLD:
                unreliable += 1
        cross_view = metrics["cross_view_depth_residual_m"]
        if cross_view.value is not None:
            cross_view_values.append(float(cross_view.value))
            if cross_view.availability is Availability.DEGRADED:
                degraded["cross_view"] = True
        point_to_plane = metrics["point_to_plane_residual_m"]
        if point_to_plane.value is not None:
            point_to_plane_values.append(float(point_to_plane.value))
            if point_to_plane.availability is Availability.DEGRADED:
                degraded["point_to_plane"] = True
        valid = metrics["depth_valid_ratio"]
        if valid.value is not None:
            valid_pairs.append((float(valid.value), weight))
            if valid.availability is Availability.DEGRADED:
                degraded["valid"] = True

    aggregates: dict[str, MetricValue] = {}
    aggregates["reliability_score"] = ratio_metric(
        "reliability_score",
        _weighted_mean(score_pairs),
        PROVENANCE["reliability_score"],
        sample_count=int(sum(weight for _, weight in score_pairs)),
        inputs=("patch_voxels",),
        reason="no_patch_scores",
        degraded=degraded["score"],
    )
    aggregates["cross_view_depth_residual_m"] = metre_metric(
        "cross_view_depth_residual_m",
        _median(cross_view_values),
        PROVENANCE["cross_view_residual"],
        sample_count=len(cross_view_values),
        inputs=("patches",),
        reason="no_patch_values",
        degraded=degraded["cross_view"],
    )
    aggregates["point_to_plane_residual_m"] = metre_metric(
        "point_to_plane_residual_m",
        _median(point_to_plane_values),
        PROVENANCE["point_to_plane"],
        sample_count=len(point_to_plane_values),
        inputs=("patches",),
        reason="no_patch_values",
        degraded=degraded["point_to_plane"],
    )
    aggregates["depth_valid_ratio"] = ratio_metric(
        "depth_valid_ratio",
        _weighted_mean(valid_pairs),
        PROVENANCE["depth_valid_ratio"],
        sample_count=int(sum(weight for _, weight in valid_pairs)),
        inputs=("patch_voxels",),
        reason="no_patch_values",
        degraded=degraded["valid"],
    )
    scored_count = len(score_pairs)
    unreliable_fraction = (float(unreliable) / float(scored_count)) if scored_count else None
    aggregates["unreliable_patch_fraction"] = ratio_metric(
        "unreliable_patch_fraction",
        unreliable_fraction,
        PROVENANCE["aggregate"],
        sample_count=scored_count,
        inputs=("patch_scores",),
        reason="no_scored_patches",
    )
    aggregates["patch_count"] = count_metric(
        "patch_count", float(patch_count), PROVENANCE["aggregate"], inputs=("patch_index",),
    )
    aggregates["scored_patch_count"] = count_metric(
        "scored_patch_count", float(scored_count), PROVENANCE["aggregate"], inputs=("patch_scores",),
    )
    aggregates["historical_observation_count"] = count_metric(
        "historical_observation_count", float(history_count), PROVENANCE["aggregate"], inputs=("historical",),
    )
    aggregates["surface_voxel_count"] = count_metric(
        "surface_voxel_count", float(historical_voxel_count), PROVENANCE["aggregate"], inputs=("target_map",),
    )
    return aggregates


def _unavailable_ids(
    patch_metrics: Mapping[str, Mapping[str, MetricValue]],
    aggregates: Mapping[str, MetricValue],
) -> tuple[str, ...]:
    ids: set[str] = set()
    for metrics in patch_metrics.values():
        for name, metric in metrics.items():
            if metric.availability is Availability.UNAVAILABLE:
                ids.add(f"reliability.{name}")
    for name, metric in aggregates.items():
        if metric.availability is Availability.UNAVAILABLE:
            ids.add(f"reliability.{name}")
    return tuple(sorted(ids))


# ------------------------------------------------------------------- geometry
def _map_geometry(target_map: Any) -> tuple[np.ndarray, np.ndarray, float]:
    lo = np.asarray(target_map.lo, dtype=np.float64).reshape(-1)
    dims = np.asarray(target_map.dims, dtype=np.int64).reshape(-1)
    res = float(target_map.res)
    if lo.shape != (3,) or dims.shape != (3,):
        raise ValueError("target_map must expose lo (3,) and dims (3,)")
    if not np.all(np.isfinite(lo)) or np.any(dims < 1):
        raise ValueError("target_map lo must be finite and dims >= 1")
    if not np.isfinite(res) or res <= 0.0:
        raise ValueError("target_map.res must be finite and > 0")
    return lo, dims, res


def _voxel_flat(points: np.ndarray, lo: np.ndarray, dims: np.ndarray, inv_res: float):
    """World points -> (flat voxel index, inside-bounds mask).

    Quantisation formula (identical to ``VoxelMap._flat_q``)::

        q = floor((p - lo) / res)
        inside = all(0 <= q < dims, axis=-1)
        flat = qx * (dims_y * dims_z) + qy * dims_z + qz

    ``flat`` is clipped into the valid range even where ``inside`` is false, so
    callers must mask with ``inside`` before using it as an index.
    """

    pts = np.asarray(points, dtype=np.float64)
    qf = np.floor((pts - lo) * float(inv_res))
    inside = np.all((qf >= 0.0) & (qf < dims), axis=-1)
    ijk = np.clip(qf, 0.0, (dims - 1).astype(np.float64)).astype(np.int64)
    flat = ijk[..., 0] * (dims[1] * dims[2]) + ijk[..., 1] * dims[2] + ijk[..., 2]
    return flat, inside


def _centres_from_flat(flat: np.ndarray, lo: np.ndarray, dims: np.ndarray, res: float) -> np.ndarray:
    """Flat voxel indices -> world voxel centres (identical to ``VoxelMap._centres``)."""

    flat = np.asarray(flat, dtype=np.int64)
    ny, nz = int(dims[1]), int(dims[2])
    iz = flat % nz
    rem = flat // nz
    ijk = np.stack((rem // ny, rem % ny, iz), axis=-1)
    return lo + (ijk.astype(np.float64) + 0.5) * float(res)


def _to_camera(points_world: np.ndarray, T_world_from_optical: np.ndarray) -> np.ndarray:
    """Apply the inverse of ``T``: ``p_optical = R^T (p_world - t)``."""

    rotation = T_world_from_optical[:3, :3]
    translation = T_world_from_optical[:3, 3]
    return (np.asarray(points_world, dtype=np.float64) - translation) @ rotation


def _nearest_pixels(u: np.ndarray, v: np.ndarray, width: int, height: int):
    """Round continuous pixel coordinates to the nearest pixel.

    A sample counts as inside when its nearest integer pixel is a pixel of the
    image; the returned indices are clamped so they are always safe to use.
    """

    ui = np.rint(u)
    vi = np.rint(v)
    inside = (ui >= 0.0) & (ui <= width - 1) & (vi >= 0.0) & (vi <= height - 1)
    return np.clip(ui, 0, width - 1).astype(np.int64), np.clip(vi, 0, height - 1).astype(np.int64), inside


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Least-squares plane through ``points``: (centroid, unit normal, rms).

    ``None`` when the points are fewer than three or (nearly) collinear, in
    which case the normal is not defined.
    """

    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < _MIN_POINTS_FOR_PLANE:
        return None
    centroid = pts.mean(axis=0)
    centred = pts - centroid
    covariance = centred.T @ centred / float(pts.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    largest = float(eigenvalues[2])
    if not np.isfinite(largest) or largest <= _EPS:
        return None
    if float(eigenvalues[1]) <= _DEGENERATE_EIGEN_RATIO * largest:
        return None
    normal = np.asarray(eigenvectors[:, 0], dtype=np.float64)
    length = float(np.linalg.norm(normal))
    if length <= _EPS:
        return None
    normal = normal / length
    distance = centred @ normal
    rms = float(np.sqrt(np.mean(distance * distance)))
    return centroid, normal, rms


def _historical_surface_points(
    base: np.ndarray, history: Sequence[HistoricalObservation]
) -> tuple[np.ndarray, np.ndarray]:
    """Refine voxel-centre samples with historical depth returns.

    For every historical frame the voxel centre is projected into that frame and
    the depth at the nearest pixel is unprojected back to world.  Averaging the
    per-frame points leaves the estimate on the surface even though a voxel
    centre can be half a voxel diagonal off it.  Returns ``(points, counts)``
    where ``counts[i]`` is the number of historical frames that contributed to
    ``points[i]``; voxels with ``counts[i] == 0`` keep the map voxel centre.
    """

    n = int(base.shape[0])
    if n == 0 or not history:
        return base.copy(), np.zeros(n, dtype=np.int32)
    accumulator = np.zeros((n, 3), dtype=np.float64)
    counts = np.zeros(n, dtype=np.int32)
    for observation in history:
        intrinsics = observation.intrinsics
        T = _as_transform(observation.world_from_optical, "world_from_optical")
        rotation = T[:3, :3]
        translation = T[:3, 3]
        camera_points = (base - translation) @ rotation
        u, v, z = intrinsics.project(camera_points)
        ui, vi, inside = _nearest_pixels(u, v, int(intrinsics.width), int(intrinsics.height))
        inside &= z > 0.0
        if not np.any(inside):
            continue
        depth = np.asarray(observation.depth_m, dtype=np.float64)[vi, ui]
        usable = inside & np.isfinite(depth) & (depth >= DEPTH_MIN_M) & (depth <= DEPTH_MAX_M)
        if observation.target_mask is not None:
            usable &= np.asarray(observation.target_mask, dtype=bool)[vi, ui]
        if not np.any(usable):
            continue
        z_usable = depth[usable]
        x = (ui[usable].astype(np.float64) - float(intrinsics.cx)) / float(intrinsics.fx) * z_usable
        y = (vi[usable].astype(np.float64) - float(intrinsics.cy)) / float(intrinsics.fy) * z_usable
        points_optical = np.stack((x, y, z_usable), axis=-1)
        accumulator[usable] += points_optical @ rotation.T + translation
        counts[usable] += 1
    refined = counts > 0
    points = base.copy()
    points[refined] = accumulator[refined] / counts[refined, None].astype(np.float64)
    return points, counts


# -------------------------------------------------------------------- patches
def _select_history(
    historical: Sequence[HistoricalObservation],
    current_observation_id: str | None,
    limit: int,
) -> tuple[HistoricalObservation, ...]:
    """Drop the current observation and keep the newest ``limit`` frames."""

    selected: list[HistoricalObservation] = []
    for position, observation in enumerate(historical):
        if not isinstance(observation, HistoricalObservation):
            raise TypeError(f"historical[{position}] must be a HistoricalObservation")
        if current_observation_id is not None and observation.observation_id == current_observation_id:
            continue
        selected.append(observation)
    if limit <= 0:
        return ()
    if len(selected) > limit:
        # The sequence is documented as oldest first, so the tail is the newest.
        selected = selected[-limit:]
    return tuple(selected)


def _resolve_patch_ids(patch_index: Any, flat_surface: np.ndarray) -> tuple[str, ...]:
    """Patch ids in index order, derived from the voxels if the index is empty."""

    raw = getattr(patch_index, "patch_ids", None)
    if raw is None:
        raise TypeError("patch_index must expose patch_ids and patch_id_of_flat(flat_indices)")
    ids = tuple(str(item) for item in raw)
    if ids:
        return ids
    if flat_surface.size == 0:
        return ()
    voxel_ids = _patch_id_of_flat(patch_index, flat_surface)
    present = _normalise_ids(voxel_ids)
    present = present[present != ""]
    return tuple(str(item) for item in np.unique(present))


def _patch_id_of_flat(patch_index: Any, flat: np.ndarray) -> np.ndarray:
    """Vectorised ``patch_index.patch_id_of_flat`` call with a scalar fallback."""

    function = getattr(patch_index, "patch_id_of_flat", None)
    if function is None:
        raise TypeError("patch_index must expose patch_ids and patch_id_of_flat(flat_indices)")
    flat = np.asarray(flat, dtype=np.int64)
    try:
        raw = function(flat)
    except (TypeError, ValueError):
        raw = [function(int(index)) for index in flat]
    ids = np.asarray(raw, dtype=object).reshape(-1)
    if ids.size != flat.size:
        raise ValueError(f"patch_id_of_flat returned {ids.size} ids for {flat.size} voxels")
    return ids


def _normalise_ids(ids: np.ndarray) -> np.ndarray:
    """Object array of patch ids with ``None`` mapped to the empty string."""

    values = np.asarray(ids, dtype=object).reshape(-1)
    missing = np.asarray(values == None, dtype=bool)  # noqa: E711 - elementwise on object arrays
    missing |= np.asarray(values == "", dtype=bool)
    normalised = np.where(missing, "", values)
    return normalised.astype(str)


def _assign_patch_ordinals(
    patch_index: Any,
    patch_ids: tuple[str, ...],
    flat_surface: np.ndarray,
    voxel_history: Mapping[str, np.ndarray],
    n_voxels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map every *historical* surface voxel to its patch ordinal.

    A voxel is kept when the patch index assigns it an ordinal and, if the
    belief history is populated, ``obs_count > 0``.  Returns
    ``(ordinal, flat_historical)`` with both arrays aligned; ``ordinal < 0``
    means the voxel is outside the index.
    """

    if flat_surface.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    ordinal = _ordinals_of_flat(patch_index, patch_ids, flat_surface)
    keep = ordinal >= 0
    obs_count = voxel_history.get("obs_count") if voxel_history else None
    if obs_count is not None:
        counts = np.asarray(obs_count)
        if counts.ndim != 1:
            raise ValueError("voxel_history['obs_count'] must be 1-D")
        if counts.size != int(n_voxels):
            raise ValueError(
                f"voxel_history['obs_count'] has {counts.size} entries, expected the map's {int(n_voxels)} voxels"
            )
        # An all-zero history means the belief has not recorded anything yet; the
        # whole map is still historical because the current frame is not fused.
        if np.any(counts > 0):
            keep &= counts[flat_surface] > 0
    return ordinal[keep], flat_surface[keep]


def _ordinals_of_flat(patch_index: Any, patch_ids: tuple[str, ...], flat: np.ndarray) -> np.ndarray:
    """Patch ordinal per flat voxel index, ``-1`` where the index owns nothing.

    Uses ``voxel_patch_ordinals()`` when the index exposes it (an ``int32``
    table over the map's voxels, which is what
    :class:`~agent_harness.evidence.patches.SurfacePatchIndex` caches), and
    otherwise falls back to ``patch_id_of_flat`` plus a lookup in ``patch_ids``.
    """

    table_function = getattr(patch_index, "voxel_patch_ordinals", None)
    if table_function is not None:
        table = np.asarray(table_function()).reshape(-1)
        if table.size > int(flat.max()):
            return np.asarray(table[flat], dtype=np.int64)
    ids = _normalise_ids(_patch_id_of_flat(patch_index, flat))
    ordinal = np.full(flat.size, -1, dtype=np.int64)
    assigned = ids != ""
    if not np.any(assigned) or not patch_ids:
        return ordinal
    known = np.asarray(patch_ids, dtype=str)
    order = np.argsort(known)
    known_sorted = known[order]
    query = ids[assigned]
    positions = np.searchsorted(known_sorted, query)
    clipped = np.clip(positions, 0, known_sorted.size - 1)
    matched = known_sorted[clipped] == query
    ordinal[assigned] = np.where(matched, order[clipped], -1)
    return ordinal


def _group_indices(ordinal: np.ndarray, n_groups: int) -> list[np.ndarray]:
    """Indices of ``ordinal`` grouped by value in ``[0, n_groups)``."""

    groups = [np.empty(0, dtype=np.int64) for _ in range(n_groups)]
    valid = ordinal >= 0
    if not np.any(valid):
        return groups
    values = ordinal[valid]
    positions = np.flatnonzero(valid)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    sorted_positions = positions[order]
    bounds = np.searchsorted(sorted_values, np.arange(n_groups + 1))
    for index in range(n_groups):
        groups[index] = sorted_positions[bounds[index]:bounds[index + 1]]
    return groups


def _current_points_by_patch(
    depth: np.ndarray,
    intrinsics: Intrinsics,
    T_current: np.ndarray,
    flat_historical: np.ndarray,
    ordinal: np.ndarray,
    n_patches: int,
    lo: np.ndarray,
    dims: np.ndarray,
    inv_res: float,
) -> list[np.ndarray]:
    """Back-project the current frame and group the points by patch.

    Only pixels with valid depth that land on a historical surface voxel of the
    map are kept; they are the input of ``point_to_plane_residual_m``.
    """

    empty = [np.empty((0, 3), dtype=np.float64) for _ in range(n_patches)]
    valid = np.isfinite(depth) & (depth >= DEPTH_MIN_M) & (depth <= DEPTH_MAX_M) & (depth > 0.0)
    if not np.any(valid):
        return empty
    rows, columns = np.nonzero(valid)
    z = depth[rows, columns]
    rays = np.stack(
        [
            (columns.astype(np.float64) - float(intrinsics.cx)) / float(intrinsics.fx),
            (rows.astype(np.float64) - float(intrinsics.cy)) / float(intrinsics.fy),
            np.ones_like(z),
        ],
        axis=-1,
    )
    points_camera = rays * z[:, None]
    rotation = T_current[:3, :3]
    translation = T_current[:3, 3]
    points_world = points_camera @ rotation.T + translation

    flat, inside = _voxel_flat(points_world, lo, dims, inv_res)
    flat = flat[inside]
    points_world = points_world[inside]
    if flat.size == 0 or flat_historical.size == 0:
        return empty

    order = np.argsort(flat_historical)
    flat_sorted = np.asarray(flat_historical, dtype=np.int64)[order]
    ordinal_sorted = np.asarray(ordinal, dtype=np.int64)[order]
    positions = np.searchsorted(flat_sorted, flat)
    clipped = np.clip(positions, 0, flat_sorted.size - 1)
    hit = flat_sorted[clipped] == flat
    if not np.any(hit):
        return empty
    patch_ordinal = np.full(flat.size, -1, dtype=np.int64)
    patch_ordinal[hit] = ordinal_sorted[clipped[hit]]
    points_world = points_world[hit]
    patch_ordinal = patch_ordinal[hit]
    return [points_world[patch_ordinal == index] for index in range(n_patches)]


# --------------------------------------------------------------------- helpers
def _points3(value: Any, name: str) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError(f"{name} must have a trailing dimension of 3, got shape {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} contains non-finite values")
    return points


def _as_transform(value: Any, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise ValueError(f"{name} must be affine with last row [0, 0, 0, 1]")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
        raise ValueError(f"{name} rotation is not orthonormal")
    if float(np.linalg.det(rotation)) <= 0.0:
        raise ValueError(f"{name} rotation must have a positive determinant")
    return matrix


def _degree_metric(
    name: str,
    value: float | None,
    provenance: str,
    *,
    sample_count: int = 0,
    inputs: Sequence[str] = (),
    reason: str = "not_computed",
) -> MetricValue:
    """Degree metric (``contracts`` only ships ratio/count/metre builders)."""

    if value is None:
        return MetricValue(
            name=name,
            value=None,
            unit=UNIT_DEGREE,
            valid_range=(0.0, 180.0),
            availability=Availability.UNAVAILABLE,
            provenance=provenance,
            unavailable_reason=reason,
            sample_count=int(sample_count),
            inputs=tuple(inputs),
        )
    return MetricValue(
        name=name,
        value=float(value),
        unit=UNIT_DEGREE,
        valid_range=(0.0, 180.0),
        availability=Availability.AVAILABLE,
        provenance=provenance,
        sample_count=int(sample_count),
        inputs=tuple(inputs),
    )


def _weighted_mean(pairs: Sequence[tuple[float, float]]) -> float | None:
    total = float(sum(weight for _, weight in pairs))
    if total <= 0.0:
        return None
    return float(sum(value * weight for value, weight in pairs) / total)


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


__all__ = [
    "DEPTH_MIN_M",
    "DEPTH_MAX_M",
    "Intrinsics",
    "HistoricalObservation",
    "ReliabilityConfig",
    "ReliabilityResult",
    "compute",
]
