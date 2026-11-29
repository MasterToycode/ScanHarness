"""Predicted observation quality for a candidate camera pose (M4-2.2B).

What this module answers
------------------------
Given a *candidate* view and the **current** target voxel map, estimate what
that view would observe *before* the robot moves there.  Every number is derived
from data the agent already has -- map voxels, patch geometry and optional
reliability statistics -- so the prediction can be consumed by a policy, a VLM
prompt or a test without touching the ground-truth mesh.

What it deliberately does not model
-----------------------------------
* **Occlusion.**  A surface voxel counts as "visible" when it projects inside
  the image, regardless of whether another part of the object blocks it.  The
  visible-surface count and area are therefore *upper bounds*; every prediction
  carries ``no_occlusion_model`` / ``visible_surface_count_is_upper_bound`` in
  ``supporting_evidence``.
* **Depth validity.**  ``predicted_valid_depth_ratio`` is always ``None`` and
  ``valid_depth_ratio_model`` is always listed as unavailable.  There is no
  calibrated sensor model yet; inventing a ratio would silently poison the
  downstream scores.
* **Hidden surfaces / GT coverage.**  Only currently ``SURFACE`` voxels are
  projected; voxels that are not in the map cannot be predicted and GT is never
  read.

Geometry
--------
``candidate.camera_pose_world_optical`` is a 4x4 ``T_world_from_camera_optical``
in the OpenCV optical convention (+X right, +Y down, +Z forward).  A world point
projects as ``p_cam = R.T @ (p_world - t)``; a voxel is in view when
``z > 0``, ``u in [0, width)``, ``v in [0, height)`` and its Euclidean distance
is ``<= depth_max_m`` (taken from the map's ``spec.depth_max_m`` when present).

All predictions are deterministic: no RNG, no time, no file writes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from m2b.mapping import FREE, SURFACE, UNKNOWN

from .contracts import (
    RELIABILITY_UNKNOWN,
    PredictedQuality,
    QualityConfig,
    ReliabilitySnapshot,
)

#: Intrinsics assumed when the caller passes ``intrinsics=None``.  A 60 deg
#: horizontal FOV on a 640x480 image is the documented engineering fallback of
#: the M2-B camera, not a calibrated property of the sensor.
DEFAULT_FOV_DEG = 60.0
DEFAULT_IMAGE_SIZE = (480, 640)  # (height, width)

#: Depth window used when the target map does not expose ``spec.depth_max_m``.
DEFAULT_DEPTH_MAX_M = 20.0

#: Working-distance score peaks at the candidate generator's nominal standoff;
#: the sigma is a wide engineering prior, not a fitted curve.
WORKING_DISTANCE_REFERENCE_M = 0.55
WORKING_DISTANCE_SIGMA_M = 0.40

#: Sampling score is 1.0 at or below this distance and falls with ``1/d**2``.
SAMPLING_REFERENCE_DISTANCE_M = 0.55

#: Visible voxels needed before the count term of the confidence reaches ~63 %.
CONFIDENCE_COUNT_SCALE_POINTS = 64.0

#: Cap on free-unknown voxels projected per candidate (deterministic stride).
FREE_UNKNOWN_PROJECTION_CAP = 20000

_EPS = 1e-12


@dataclass(frozen=True)
class _PredictionIntrinsics:
    """Resolved pinhole intrinsics plus how they were obtained."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    fallback: bool = False
    notes: tuple[str, ...] = ()


def _candidate_field(candidate: Any, name: str, default: Any = None) -> Any:
    """Read a candidate field from an object or a mapping (duck typing)."""
    if isinstance(candidate, Mapping):
        return candidate.get(name, default)
    return getattr(candidate, name, default)


def _as_matrix(pose: Any) -> np.ndarray:
    """Coerce a candidate pose to a validated 4x4 ``T_world_from_camera_optical``.

    Accepts a 4x4 ndarray, a 16-element flat sequence, a nested 4x4 sequence, or
    an object exposing ``matrix()`` (the project's ``Transform`` wrapper).
    Rotation orthonormality is **not** re-validated here: callers get the pose
    from ``Transform``/FK code whose contract already guarantees it.
    """
    value = pose
    method = getattr(pose, "matrix", None)
    if callable(method):
        value = method()
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError("camera pose must be convertible to a 4x4 float matrix") from exc
    if matrix.size != 16:
        raise ValueError(f"camera pose must have 16 elements, got shape {matrix.shape}")
    matrix = matrix.reshape(4, 4)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("camera pose contains non-finite values")
    if not np.allclose(matrix[3, :], np.array([0.0, 0.0, 0.0, 1.0]), rtol=0.0, atol=1e-6):
        raise ValueError("camera pose bottom row must be [0, 0, 0, 1]")
    return matrix


def _intrinsic_field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _intrinsics(value: Any | None) -> _PredictionIntrinsics:
    """Resolve ``fx/fy/cx/cy`` (and image size) from an intrinsics-like object.

    Supported inputs: ``rgbd_recon.types.CameraIntrinsics`` (or any object with
    the same attributes), a mapping with the same keys, a 3x3 ``K`` array, or a
    mapping carrying ``K``.  ``None`` falls back to a 60 deg FOV on 640x480 and
    is flagged so the caller can see that the prediction is prior-driven.
    """
    if value is None:
        height, width = DEFAULT_IMAGE_SIZE
        half_tan = math.tan(math.radians(DEFAULT_FOV_DEG) * 0.5)
        fx = (float(width) * 0.5) / half_tan
        return _PredictionIntrinsics(
            fx=fx,
            fy=fx,
            cx=float(width) * 0.5,
            cy=float(height) * 0.5,
            width=int(width),
            height=int(height),
            fallback=True,
            notes=("fallback_image_size_640x480",),
        )

    notes: list[str] = []
    fx = _intrinsic_field(value, "fx")
    fy = _intrinsic_field(value, "fy")
    cx = _intrinsic_field(value, "cx")
    cy = _intrinsic_field(value, "cy")
    width = _intrinsic_field(value, "width")
    height = _intrinsic_field(value, "height")

    if fx is None or fy is None or cx is None or cy is None:
        matrix = _intrinsic_field(value, "K")
        if matrix is None and isinstance(value, (np.ndarray, list, tuple)):
            matrix = value
        if matrix is not None:
            k = np.asarray(matrix, dtype=np.float64)
            if k.shape != (3, 3):
                raise ValueError(f"intrinsics K must be 3x3, got shape {k.shape}")
            fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]

    if fx is None or fy is None or cx is None or cy is None:
        raise TypeError("intrinsics must expose fx/fy/cx/cy or a 3x3 K matrix")
    fx, fy, cx, cy = float(fx), float(fy), float(cx), float(cy)
    if not all(math.isfinite(v) for v in (fx, fy, cx, cy)):
        raise ValueError("intrinsics contain non-finite values")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"intrinsics fx/fy must be positive, got fx={fx!r}, fy={fy!r}")

    if width is None or height is None:
        height, width = DEFAULT_IMAGE_SIZE
        notes.append("fallback_image_size_640x480")
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    return _PredictionIntrinsics(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=width,
        height=height,
        notes=tuple(notes),
    )


def _map_arrays(target_map: Any) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Read ``(state, dims, res)`` from a duck-typed target map, with checks."""
    if not hasattr(target_map, "state"):
        raise TypeError("target map is missing required attribute 'state'")
    state = np.asarray(target_map.state)
    if state.ndim != 1:
        raise ValueError(f"target map state must be flat (1-D), got shape {state.shape}")
    try:
        res = float(target_map.res)
    except (AttributeError, TypeError, ValueError) as exc:
        raise TypeError("target map is missing a numeric 'res'") from exc
    if not math.isfinite(res) or res <= 0.0:
        raise ValueError(f"target map res must be finite and > 0, got {res!r}")

    dims_value = getattr(target_map, "dims", None)
    dims = None if dims_value is None else np.asarray(dims_value, dtype=np.int64).reshape(-1)
    if dims is not None:
        if dims.shape != (3,):
            raise ValueError(f"target map dims must be length-3, got {dims.shape}")
        if int(dims[0] * dims[1] * dims[2]) != int(state.size):
            raise ValueError(
                f"target map dims {tuple(int(v) for v in dims)} do not multiply to "
                f"state.size={state.size}"
            )
    return state, dims, res


def _depth_max(target_map: Any) -> float:
    value = getattr(getattr(target_map, "spec", None), "depth_max_m", None)
    try:
        depth_max = float(value) if value is not None else DEFAULT_DEPTH_MAX_M
    except (TypeError, ValueError):
        return DEFAULT_DEPTH_MAX_M
    return depth_max if math.isfinite(depth_max) and depth_max > 0.0 else DEFAULT_DEPTH_MAX_M


def _map_centres(target_map: Any, flat: np.ndarray) -> np.ndarray:
    """World centres for flat voxel indices, via ``_centres`` or ``lo/dims/res``."""
    flat = np.asarray(flat, dtype=np.int64).reshape(-1)
    method = getattr(target_map, "_centres", None)
    if callable(method):
        centres = np.asarray(method(flat), dtype=np.float64)
    else:
        dims = np.asarray(target_map.dims, dtype=np.int64).reshape(-1)
        lo = np.asarray(target_map.lo, dtype=np.float64).reshape(-1)
        if dims.shape != (3,) or lo.shape != (3,):
            raise ValueError("target map dims/lo must be length-3 vectors")
        iz = flat % int(dims[2])
        rem = flat // int(dims[2])
        ijk = np.stack((rem // int(dims[1]), rem % int(dims[1]), iz), axis=-1)
        centres = lo + (ijk.astype(np.float64) + 0.5) * float(target_map.res)
    if centres.shape != (flat.size, 3):
        raise ValueError(
            f"target map _centres returned shape {centres.shape} for {flat.size} voxels"
        )
    return centres


def _subsample(indices: np.ndarray, cap: int) -> tuple[np.ndarray, bool]:
    """Deterministic evenly-strided subsample; returns ``(kept, was_trimmed)``."""
    array = np.asarray(indices, dtype=np.int64).reshape(-1)
    limit = int(cap)
    if limit <= 0 or array.size <= limit:
        return array, False
    stride = int(math.ceil(array.size / float(limit)))
    return array[::stride][:limit], True


def _in_image(
    points_world: np.ndarray,
    camera_from_world: np.ndarray,
    intr: _PredictionIntrinsics,
    *,
    depth_max_m: float,
    distances: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask of world points inside the candidate's image frustum."""
    points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    rotation = camera_from_world[:3, :3]
    eye = camera_from_world[:3, 3]
    camera = (points - eye) @ rotation
    z = camera[:, 2]
    front = z > _EPS
    z_safe = np.where(front, z, 1.0)
    u = intr.fx * camera[:, 0] / z_safe + intr.cx
    v = intr.fy * camera[:, 1] / z_safe + intr.cy
    if distances is None:
        distances = np.linalg.norm(points - eye, axis=1)
    return (
        front
        & (u >= 0.0)
        & (u < float(intr.width))
        & (v >= 0.0)
        & (v < float(intr.height))
        & (np.asarray(distances, dtype=np.float64) <= float(depth_max_m))
    )


def _free_unknown_centres(
    target_map: Any,
    state: np.ndarray,
    dims: np.ndarray | None,
    *,
    cap: int,
) -> tuple[np.ndarray | None, bool]:
    """World centres of ``FREE`` voxels with at least one ``UNKNOWN`` 6-neighbour.

    Out-of-grid neighbours count as ``UNKNOWN`` (unmapped space), which is the
    conservative reading for a frontier.  Returns ``(None, False)`` when the map
    exposes no usable ``dims``; otherwise ``(centres, trimmed)``.
    """
    if dims is None or dims.shape != (3,):
        return None, False
    dims = np.asarray(dims, dtype=np.int64).reshape(-1)
    if int(dims[0] * dims[1] * dims[2]) != int(state.size):
        return None, False
    free = np.flatnonzero(state == FREE)
    if free.size == 0:
        return np.zeros((0, 3), dtype=np.float64), False

    dz = int(dims[2])
    dny = int(dims[1]) * dz
    ijk = np.stack((free // dny, (free // dz) % dims[1], free % dz), axis=-1)
    any_unknown = np.zeros(free.size, dtype=bool)
    for axis, stride in enumerate((dny, dz, 1)):
        for sign in (-1, 1):
            shifted = ijk[:, axis] + sign
            inside = (shifted >= 0) & (shifted < dims[axis])
            neighbour = free + sign * stride
            hit = np.zeros(free.size, dtype=bool)
            if bool(np.any(inside)):
                hit[inside] = state[neighbour[inside]] == UNKNOWN
            any_unknown |= hit | ~inside
    selected, trimmed = _subsample(free[any_unknown], cap)
    return _map_centres(target_map, selected), trimmed


def _predicted_incidence(
    patch_index: Any | None,
    visible_flat: np.ndarray,
    visible_centres: np.ndarray,
    eye: np.ndarray,
    cfg: QualityConfig,
) -> tuple[float | None, float, int]:
    """Mean ``|cos(angle)|`` between patch normals and view rays.

    Normals come from ``patch_index.record(...).normal_world`` (the sign is
    geometry-chosen, not observation-chosen), so the absolute cosine is the only
    honest aggregate.  Returns ``(mean_or_None, normal_availability, sampled)``.
    """
    if patch_index is None or visible_flat.size == 0:
        return None, 0.0, 0
    lookup = getattr(patch_index, "patch_id_of_flat", None)
    record = getattr(patch_index, "record", None)
    if not callable(lookup) or not callable(record):
        return None, 0.0, 0

    positions, _ = _subsample(
        np.arange(visible_flat.size, dtype=np.int64), cfg.max_points
    )
    normals: dict[str, np.ndarray | None] = {}
    cosines: list[float] = []
    for position in positions:
        index = int(position)
        patch_id = lookup(int(visible_flat[index]))
        if patch_id is None:
            continue
        key = str(patch_id)
        if key not in normals:
            patch_record = record(key)
            value = None if patch_record is None else getattr(patch_record, "normal_world", None)
            if value is not None:
                array = np.asarray(value, dtype=np.float64).reshape(-1)
                length = float(np.linalg.norm(array))
                if array.size != 3 or not math.isfinite(length) or length <= _EPS:
                    value = None
                else:
                    value = array / length
            normals[key] = value
        normal = normals[key]
        if normal is None:
            continue
        view = np.asarray(visible_centres[index], dtype=np.float64) - eye
        view_length = float(np.linalg.norm(view))
        if not math.isfinite(view_length) or view_length <= _EPS:
            continue
        cosines.append(abs(float(np.dot(normal, view / view_length))))
    sampled = int(positions.size)
    if not cosines:
        return None, 0.0, sampled
    availability = float(len(cosines)) / float(sampled) if sampled else 0.0
    return float(np.mean(cosines)), availability, sampled


def _target_patch_distance(
    patch_index: Any | None,
    patch_ids: tuple[str, ...],
    eye: np.ndarray,
) -> float | None:
    """Nearest target-patch centroid distance, or ``None`` when nothing is known.

    Used only as the second fallback for the working distance when the map has
    no visible surface in this view.
    """
    if patch_index is None or not patch_ids:
        return None
    record = getattr(patch_index, "record", None)
    if not callable(record):
        return None
    distances: list[float] = []
    for patch_id in patch_ids:
        patch_record = record(str(patch_id))
        if patch_record is None:
            continue
        centroid = getattr(patch_record, "centroid_world_m", None)
        if centroid is None:
            continue
        point = np.asarray(centroid, dtype=np.float64).reshape(-1)
        if point.size != 3 or not np.all(np.isfinite(point)):
            continue
        distances.append(float(np.linalg.norm(point - eye)))
    return None if not distances else float(min(distances))


def _reliability_states(reliability: Any | None) -> dict[str, str | None]:
    """Patch-id -> state from a ``ReliabilitySnapshot`` or a duck-typed twin."""
    if reliability is None:
        return {}
    if isinstance(reliability, Mapping):
        patches = reliability.get("patches")
    else:
        patches = getattr(reliability, "patches", None)
    states: dict[str, str | None] = {}
    for item in patches or ():
        if isinstance(item, Mapping):
            patch_id = item.get("patch_id")
            state = item.get("state")
        else:
            patch_id = getattr(item, "patch_id", None)
            state = getattr(item, "state", None)
        if patch_id is None:
            continue
        states[str(patch_id)] = None if state is None else str(state)
    return states


def _reliability_coverage(
    reliability: Any | None,
    patch_ids: tuple[str, ...],
) -> tuple[float, int, int]:
    """Fraction of relevant patches whose reliability state is no longer UNKNOWN."""
    states = _reliability_states(reliability)
    if not states:
        return 0.0, 0, 0
    if patch_ids:
        chosen = [states[patch_id] for patch_id in patch_ids if patch_id in states]
    else:
        chosen = list(states.values())
    if not chosen:
        return 0.0, 0, 0
    known = sum(1 for state in chosen if state not in (None, RELIABILITY_UNKNOWN))
    return float(known) / float(len(chosen)), known, len(chosen)


def _gaussian_score(value: float, reference: float, sigma: float) -> float:
    if sigma <= 0.0:
        return 0.0
    z = (float(value) - float(reference)) / float(sigma)
    return float(np.clip(math.exp(-z * z), 0.0, 1.0))


def predict_candidate_quality(
    candidate: Any,
    *,
    target_map: Any,
    patch_index: Any | None = None,
    reliability: ReliabilitySnapshot | Any | None = None,
    intrinsics: Any | None = None,
    config: QualityConfig | None = None,
) -> PredictedQuality:
    """Predict what ``candidate`` would observe from the current target map.

    ``candidate`` needs ``candidate_id``, ``camera_pose_world_optical`` (4x4,
    16-element sequence, or an object with ``matrix()``), ``target_patch_ids``
    and ``standoff_m`` (both optional).  ``target_map`` is any object exposing
    ``state`` / ``res`` and either ``_centres(flat)`` or ``lo`` + ``dims``.
    ``patch_index`` is a :class:`~agent_harness.evidence.patches.SurfacePatchIndex`
    (or duck-typed equivalent) used for normals and patch centroids.

    Returns a frozen :class:`PredictedQuality`.  Fields that cannot be computed
    are ``None`` **and** named in ``unavailable``; nothing is fabricated.
    """
    cfg = config or QualityConfig()
    candidate_id = _candidate_field(candidate, "candidate_id")
    if candidate_id is None:
        raise TypeError("candidate must expose candidate_id")
    pose = _candidate_field(candidate, "camera_pose_world_optical")
    if pose is None:
        raise TypeError("candidate must expose camera_pose_world_optical")
    target_patch_ids = tuple(
        str(value) for value in (_candidate_field(candidate, "target_patch_ids") or ())
    )
    standoff = _candidate_field(candidate, "standoff_m")
    standoff = None if standoff is None else abs(float(standoff))

    camera_from_world = _as_matrix(pose)
    eye = np.array(camera_from_world[:3, 3], dtype=np.float64)

    state, dims, res = _map_arrays(target_map)
    depth_max_m = _depth_max(target_map)
    intr = _intrinsics(intrinsics)

    unavailable: list[str] = ["valid_depth_ratio_model"]
    evidence: list[str] = [
        "predicted_from_current_target_map",
        "no_occlusion_model",
        "visible_known_surface_is_upper_bound",
        "valid_depth_ratio_not_modelled",
    ]
    if intr.fallback:
        evidence.append("intrinsics_fov60_fallback")
        unavailable.append("intrinsics")
    else:
        evidence.append("intrinsics_from_input")
    evidence.extend(intr.notes)

    # ---- known surface in view -------------------------------------------
    surface_flat = np.flatnonzero(state == SURFACE)
    visible_flat = np.zeros(0, dtype=np.int64)
    visible_centres = np.zeros((0, 3), dtype=np.float64)
    visible_distances = np.zeros(0, dtype=np.float64)
    n_known_visible = 0
    if surface_flat.size == 0:
        visible_area_m2: float | None = None
        unavailable.append("predicted_visible_known_surface_m2")
        evidence.append("map_has_no_surface_voxels")
    else:
        centres = _map_centres(target_map, surface_flat)
        distances = np.linalg.norm(centres - eye[None, :], axis=1)
        inside = _in_image(
            centres,
            camera_from_world,
            intr,
            depth_max_m=depth_max_m,
            distances=distances,
        )
        visible_flat = surface_flat[inside]
        visible_centres = centres[inside]
        visible_distances = distances[inside]
        n_known_visible = int(visible_flat.size)
        visible_area_m2 = float(n_known_visible) * res * res
        evidence.append(f"visible_known_surface_points={n_known_visible}")
        if n_known_visible == 0:
            evidence.append("no_known_surface_in_view")

    # ---- working distance: visible surface -> patch centroid -> standoff --
    working_distance_m: float | None = None
    if n_known_visible:
        working_distance_m = float(np.median(visible_distances))
        evidence.append("working_distance_from_visible_surface")
    else:
        centroid_distance = _target_patch_distance(patch_index, target_patch_ids, eye)
        if centroid_distance is not None:
            working_distance_m = float(centroid_distance)
            evidence.append("working_distance_from_target_patch_centroid")
        elif standoff is not None:
            working_distance_m = float(standoff)
            evidence.append("working_distance_from_candidate_standoff")
    if working_distance_m is None:
        unavailable.append("predicted_working_distance_m")

    # ---- pixel density proxy --------------------------------------------
    if working_distance_m is not None and working_distance_m > 0.0:
        sampling_density = float(intr.fx * intr.fy / (working_distance_m * working_distance_m))
        evidence.append("pixel_density_proxy")
    else:
        sampling_density = None
        unavailable.append("predicted_sampling_density")

    # ---- incidence from patch geometry ----------------------------------
    if patch_index is None:
        evidence.append("no_patch_index_for_normals")
    incidence, normal_availability, _sampled = _predicted_incidence(
        patch_index, visible_flat, visible_centres, eye, cfg
    )
    if incidence is None:
        unavailable.append("predicted_incidence_quality")
        evidence.append("incidence_normals_unavailable")
    else:
        evidence.append("incidence_from_patch_normals")
        evidence.append("incidence_sign_agnostic_abs_cos")

    # ---- free-unknown share of the predicted view -----------------------
    free_unknown_centres, trimmed = _free_unknown_centres(
        target_map, state, dims, cap=FREE_UNKNOWN_PROJECTION_CAP
    )
    if trimmed:
        evidence.append("free_unknown_subsampled")
    if free_unknown_centres is None:
        evidence.append("map_dims_unavailable")
        unknown_fraction: float | None = None
        n_unknown_visible = 0
    else:
        unknown_inside = _in_image(
            free_unknown_centres, camera_from_world, intr, depth_max_m=depth_max_m
        )
        n_unknown_visible = int(np.count_nonzero(unknown_inside))
        evidence.append(f"visible_free_unknown_points={n_unknown_visible}")
        denominator = n_known_visible + n_unknown_visible
        unknown_fraction = (
            None
            if denominator == 0
            else float(n_unknown_visible) / (float(denominator) + _EPS)
        )
    if unknown_fraction is None:
        unavailable.append("unknown_visible_fraction")
    else:
        evidence.append("unknown_fraction_upper_bound")

    # ---- quality vector and confidence ----------------------------------
    known_denominator = n_known_visible + n_unknown_visible
    quality_vector: dict[str, float | None] = {
        "working_distance_score": (
            None
            if working_distance_m is None
            else _gaussian_score(
                working_distance_m,
                WORKING_DISTANCE_REFERENCE_M,
                WORKING_DISTANCE_SIGMA_M,
            )
        ),
        "incidence_score": None if incidence is None else float(np.clip(incidence, 0.0, 1.0)),
        "known_surface_score": (
            None
            if free_unknown_centres is None or known_denominator == 0
            else float(n_known_visible) / float(known_denominator)
        ),
        "sampling_score": (
            None
            if working_distance_m is None or working_distance_m <= 0.0
            else float(
                np.clip(
                    (SAMPLING_REFERENCE_DISTANCE_M / working_distance_m) ** 2, 0.0, 1.0
                )
            )
        ),
    }

    count_term = 1.0 - math.exp(-float(n_known_visible) / CONFIDENCE_COUNT_SCALE_POINTS)
    reliability_term, reliability_known, reliability_total = _reliability_coverage(
        reliability, target_patch_ids
    )
    if reliability_total:
        evidence.append(f"reliability_patch_coverage={reliability_known}/{reliability_total}")
    confidence = (
        0.5 * count_term + 0.25 * normal_availability + 0.25 * reliability_term
    )
    if n_known_visible == 0:
        # Nothing directly observable: cap the prior so an empty prediction can
        # never present itself as well supported.
        confidence = min(confidence, 0.05 + 0.10 * reliability_term)
    confidence = float(np.clip(confidence, 0.0, 1.0))
    evidence.append("prediction_confidence_is_heuristic_not_calibrated")

    return PredictedQuality(
        candidate_id=str(candidate_id),
        predicted_valid_depth_ratio=None,
        predicted_working_distance_m=working_distance_m,
        predicted_incidence_quality=incidence,
        predicted_visible_known_surface_m2=visible_area_m2,
        predicted_sampling_density=sampling_density,
        unknown_visible_fraction=unknown_fraction,
        quality_vector=quality_vector,
        prediction_confidence=confidence,
        supporting_evidence=tuple(evidence),
        unavailable=tuple(unavailable),
    )


__all__ = [
    "CONFIDENCE_COUNT_SCALE_POINTS",
    "DEFAULT_DEPTH_MAX_M",
    "DEFAULT_FOV_DEG",
    "DEFAULT_IMAGE_SIZE",
    "FREE_UNKNOWN_PROJECTION_CAP",
    "SAMPLING_REFERENCE_DISTANCE_M",
    "WORKING_DISTANCE_REFERENCE_M",
    "WORKING_DISTANCE_SIGMA_M",
    "predict_candidate_quality",
]
