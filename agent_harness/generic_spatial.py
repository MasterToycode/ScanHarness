"""Object-agnostic spatial representation for the M5 coarse-to-fine scan.

Replaces the aircraft-specific region table in
:mod:`agent_harness.coarse_to_fine_regions` (fixed body slices with named
top/side/bottom roles) for any object; that module stays untouched as legacy.
NumPy and the standard library only: no Isaac, no ``omni``, no Open3D, no
ground truth, and no aircraft vocabulary in any identifier.

Object frame
    :func:`estimate_object_frame_v2` fits a PCA frame with a deterministic sign
    convention (first two axes: largest-magnitude component positive; third axis
    is their cross product, so right-handedness wins).  Too few points, a
    degenerate second eigenvalue or a largest/second ratio below ``min_pca_ratio``
    fall back to a cardinal frame at the point mean with ``source="world"`` and
    ``confidence=0.0``; no rotation is guessed.  ``gravity_up`` orients that
    fallback and never rotates an accepted PCA frame.  :func:`stable_update`
    accepts a new estimate only within ``max_rotation_deg`` and
    ``max_extent_change_ratio``, keeps ``previous.frame_id`` and bumps
    ``version``; otherwise it returns ``previous`` untouched.

Grid
    :func:`build_generic_grid` partitions the frame's normalised OBB ``[0,1]^3``
    with a nominal cell of ``max(4*resolution_m, longest_extent /
    max_cells_per_axis)`` (or ``max(target_cell_m, 4*resolution_m)``) and
    ``clamp(round(extent_axis / cell), 1, max_cells_per_axis)`` bins per axis.
    An elongated 1.0 x 0.2 x 0.25 m object becomes ``4 x 1 x 1``; a compact
    0.3 m cube becomes ``4 x 4 x 4``.  Region ids are
    ``obj_<frame_id>_l<level>_<ix>_<iy>_<iz>`` -- geometry and frame identity
    only -- and are stable across rebuilds and serialisation.

Evidence
    ``observed_fraction`` is the fraction of a cell's 3x3x3 sub-volume bins that
    hold an observed SURFACE point: an occupancy proxy, not GT coverage.  The
    status ladder is fixed: no points -> ``UNOBSERVED``; points <
    ``min_observed`` or ``observed_fraction < 0.15`` -> ``COARSE_OBSERVED``;
    ``fine_support_ratio >= 0.6`` -> ``WELL_RECONSTRUCTED``; else
    ``NEEDS_FINE_SCAN``.  Fine support is ``min(1, fine_count /
    max(1, coarse_count))`` and is 0 without coarse points, so fine points alone
    can never promote a cell.  Missing points are never evidence of absence:
    unobserved cells stay open and get a structural hypothesis, and ``BLOCKED``
    (a motion-layer decision) is carried over rather than revoked by new points.

Readiness
    :func:`generic_coarse_ready` is a stage transition, never completion.  It
    combines reachable-direction coverage, region coverage (blocked cells
    excluded), extent stability, remaining high-value unobserved cells and the
    capture count, and returns explicit reasons.  The capture count is derived
    from the view regions so it cannot drift from the evidence.

Deliberate limitations: a frame version bump may permute region ids along axes
whose sign changed; ``extent_stability`` is only as good as the caller's history
(the model records when it was not measured); probe directions are lines of
sight, not collision-checked camera poses.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

#: Version tags mirrored into every frame / grid dict.
FRAME_VERSION = "m5.generic.frame.1"
REGION_TABLE_VERSION = "m5.generic.regions.1"

DEFAULT_FRAME_ID = "o0"          #: frame identity when the caller does not name one
DEFAULT_DIRECTION_COUNT = 16     #: M5 uses 12..24 Fibonacci directions
MAX_DIRECTIONS = 256             #: accidental-request cap
IDENTITY_AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

STATUS_UNOBSERVED = "UNOBSERVED"
STATUS_COARSE_OBSERVED = "COARSE_OBSERVED"
STATUS_NEEDS_FINE_SCAN = "NEEDS_FINE_SCAN"
STATUS_WELL_RECONSTRUCTED = "WELL_RECONSTRUCTED"
STATUS_UNCERTAIN = "UNCERTAIN"   #: written by later stages, never inferred here
STATUS_BLOCKED = "BLOCKED"       #: motion-layer decision, carried forward
STATUSES = (
    STATUS_UNOBSERVED,
    STATUS_COARSE_OBSERVED,
    STATUS_NEEDS_FINE_SCAN,
    STATUS_WELL_RECONSTRUCTED,
    STATUS_UNCERTAIN,
    STATUS_BLOCKED,
)

MIN_OBSERVED_FRACTION = 0.15     #: sub-volume occupancy needed for COARSE_OBSERVED
FINE_SUPPORT_NEEDS_SCAN = 0.6    #: fine/coarse ratio that counts as fine support
OCCUPANCY_SUBBINS = 3            #: sub-bins per cell axis (3^3 = 27)
SUB_BIN_COUNT = OCCUPANCY_SUBBINS ** 3
VIEW_DOT_THRESHOLD = 0.2         #: cosine at which a cell is seen from a direction
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))

HYPOTHESIS_OBSERVED = "observed_surface"
HYPOTHESIS_HIDDEN = "hidden_adjacent_surface"
HYPOTHESIS_VISIBLE = "visible_from_open_direction"
HYPOTHESIS_OPEN = "unobserved_open"
BASELINE_HYPOTHESIS_CONFIDENCE = 0.3   #: every unobserved cell stays probeable

EVIDENCE_COARSE = "coarse_observation"
EVIDENCE_HYPOTHESIS = "structural_hypothesis"
EVIDENCE_NONE = "none"

DEFAULT_MIN_DIRECTION_COVERAGE = 0.6
DEFAULT_MAX_REMAINING_HIGH_VALUE = 2
DEFAULT_MIN_CAPTURES = 6
DEFAULT_MAX_COARSE_STEPS = 12
MIN_EXTENT_STABILITY = 0.9       #: threshold a ready coarse stage must clear
HIGH_VALUE_PRIORITY = 0.5        #: probe priority that counts as high value
MIN_PROBE_DIRECTIONS = 2
MAX_PROBE_DIRECTIONS = 4

_EIGENVALUE_EPS = 1e-12          #: axis is undefined below this eigenvalue
_AXIS_TOL = 1e-6                 #: orthonormality / right-handedness tolerance
_MIN_EXTENT_M = 1e-6             #: zero extents are padded to this
_MIN_CELL_M = 1e-6
_EXTENT_FLOOR_M = 1e-6           #: relative extent-change denominator floor
_NORM_EPS = 1e-9                 #: below this norm a direction is missing
_FALLBACK_CONFIDENCE = 0.0       #: world fallback carries no rotation evidence

_FRAME_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_REGION_ID_RE = re.compile(
    r"^obj_(?P<frame>[A-Za-z0-9][A-Za-z0-9_.-]*)_l(?P<level>\d+)"
    r"_(?P<ix>\d+)_(?P<iy>\d+)_(?P<iz>\d+)$"
)


# --------------------------------------------------------------------------- #
# validators
# --------------------------------------------------------------------------- #
def _set(instance, name, value) -> None:
    """Store a normalised value on a frozen dataclass."""
    object.__setattr__(instance, name, value)


def _vec3(value, name: str) -> tuple[float, float, float]:
    """Three finite floats, or a ``ValueError`` naming the argument."""
    items = tuple(value)
    if len(items) != 3:
        raise ValueError(f"{name} must be three numbers")
    numbers = tuple(float(item) for item in items)
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"{name} must be finite")
    return numbers


def _unit_interval(value, name: str) -> float:
    """A finite float inside ``[0, 1]``."""
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return number


def _count(value, name: str) -> int:
    """A non-negative integer, rejecting bools and non-integral floats."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 0:
        raise ValueError(f"{name} must be >= 0")
    return int(value)


def _normalize(vector, name: str) -> tuple[float, float, float]:
    """Unit vector from any non-zero 3-vector."""
    numbers = _vec3(vector, name)
    norm = math.sqrt(sum(number * number for number in numbers))
    if norm <= _NORM_EPS:
        raise ValueError(f"{name} must not be the zero vector")
    return tuple(number / norm for number in numbers)


def _check_frame_id(value) -> str:
    """Frame identity usable inside region ids and file names."""
    text = str(value)
    if not _FRAME_ID_RE.match(text):
        raise ValueError("frame_id must be 1-64 chars of [A-Za-z0-9_.-] starting alphanumeric")
    return text


def _as_points(value, name: str, *, allow_nonfinite: bool = False) -> np.ndarray:
    """``(N, 3)`` float64 points; non-finite values are rejected by default."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3)")
    if not allow_nonfinite and array.shape[0] and not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _axes_matrix(axes, name: str = "axes") -> np.ndarray:
    """Orthonormal, right-handed 3x3 matrix from three row vectors."""
    rows = tuple(axes)
    if len(rows) != 3:
        raise ValueError(f"{name} must hold exactly three row vectors")
    matrix = np.asarray([_vec3(row, name) for row in rows], dtype=np.float64)
    for index in range(3):
        if abs(float(np.linalg.norm(matrix[index])) - 1.0) > _AXIS_TOL:
            raise ValueError(f"{name} rows must be unit vectors")
    for first in range(3):
        for second in range(first + 1, 3):
            if abs(float(matrix[first] @ matrix[second])) > _AXIS_TOL:
                raise ValueError(f"{name} rows must be orthogonal")
    if abs(float(np.linalg.det(matrix)) - 1.0) > _AXIS_TOL:
        raise ValueError(f"{name} must be right-handed")
    return matrix


def _region_id(frame_id: str, level: int, cell) -> str:
    """Object-agnostic id: frame identity, level and cell index only."""
    return f"obj_{frame_id}_l{int(level)}_{int(cell[0])}_{int(cell[1])}_{int(cell[2])}"


def _cells_in_order(bins):
    """Cells in flat-index order (x slowest, z fastest)."""
    for ix in range(int(bins[0])):
        for iy in range(int(bins[1])):
            for iz in range(int(bins[2])):
                yield (ix, iy, iz)


def _flat_cell(cell, bins) -> int:
    """Flat index with the project convention ``ix*dny + iy*dz + iz``."""
    return (int(cell[0]) * int(bins[1]) + int(cell[1])) * int(bins[2]) + int(cell[2])


def _local_to_world(frame, local) -> np.ndarray:
    """Object-local -> world: ``origin + local @ axes``."""
    return np.asarray(frame.origin) + np.asarray(local) @ np.asarray(frame.axes)


def _world_to_local(frame, points) -> np.ndarray:
    """World -> object-local: ``(p - origin) @ axes.T``."""
    return (np.asarray(points, dtype=np.float64) - np.asarray(frame.origin)) @ np.asarray(
        frame.axes, dtype=np.float64
    ).T


# --------------------------------------------------------------------------- #
# object frame
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ObjectFrameV2:
    """Right-handed object frame with a caller-owned identity.

    ``origin`` is the centre of the frame's own box and ``extent`` its full side
    lengths, so local coordinates lie in ``[-extent/2, +extent/2]``.  ``source``
    is ``"pca"`` for a fitted rotation and ``"world"`` for the gravity-aligned
    fallback, which never claims a rotation it does not have.  ``frame_id`` names
    the object and survives :func:`stable_update`; ``version`` counts accepted
    updates.
    """

    origin: tuple[float, float, float]
    axes: tuple[tuple[float, float, float], ...]
    extent: tuple[float, float, float]
    confidence: float
    source: str
    frame_id: str
    version: int

    def __post_init__(self) -> None:
        _set(self, "origin", _vec3(self.origin, "origin"))
        _set(self, "axes", tuple(tuple(float(v) for v in row) for row in _axes_matrix(self.axes)))
        extent = _vec3(self.extent, "extent")
        if any(value < 0.0 for value in extent):
            raise ValueError("extent must be non-negative")
        _set(self, "extent", extent)
        _set(self, "confidence", _unit_interval(self.confidence, "confidence"))
        source = str(self.source)
        if source not in ("pca", "world"):
            raise ValueError(f"unknown frame source {source!r}")
        _set(self, "source", source)
        _set(self, "frame_id", _check_frame_id(self.frame_id))
        _set(self, "version", _count(self.version, "version"))

    @property
    def world_aligned(self) -> bool:
        """Whether the axes are the world axes within ``1e-6``."""
        return all(
            abs(value - expected) <= _AXIS_TOL
            for row, identity in zip(self.axes, IDENTITY_AXES)
            for value, expected in zip(row, identity)
        )

    def as_dict(self) -> dict:
        """JSON-safe description of the frame."""
        return {
            "frame_version": FRAME_VERSION,
            "frame_id": self.frame_id,
            "version": self.version,
            "origin": list(self.origin),
            "axes": [list(axis) for axis in self.axes],
            "extent": list(self.extent),
            "confidence": self.confidence,
            "source": self.source,
            "world_aligned": self.world_aligned,
        }

    @classmethod
    def from_dict(cls, data) -> "ObjectFrameV2":
        """Rebuild a frame from :meth:`as_dict` output."""
        if not isinstance(data, dict):
            raise TypeError("frame data must be a dict")
        if data.get("frame_version") != FRAME_VERSION:
            raise ValueError(f"unsupported frame_version {data.get('frame_version')!r}")
        return cls(
            origin=data["origin"],
            axes=data["axes"],
            extent=data["extent"],
            confidence=data["confidence"],
            source=data["source"],
            frame_id=data["frame_id"],
            version=data["version"],
        )


def _world_frame(points: np.ndarray, up, frame_id: str) -> ObjectFrameV2:
    """Gravity-aligned cardinal frame at the point mean; no rotation guessed."""
    up_vec = np.asarray(up, dtype=np.float64)
    reference = np.asarray((1.0, 0.0, 0.0)) if abs(up[0]) <= 0.9 else np.asarray((0.0, 1.0, 0.0))
    axis_one = reference - float(reference @ up_vec) * up_vec
    axis_one = axis_one / float(np.linalg.norm(axis_one))
    axes = (tuple(axis_one), tuple(np.cross(up_vec, axis_one)), tuple(up_vec))
    mean = points.mean(axis=0)
    local = (points - mean) @ np.asarray(axes).T
    return ObjectFrameV2(
        origin=tuple(float(v) for v in mean),
        axes=axes,
        extent=tuple(float(v) for v in (2.0 * np.abs(local).max(axis=0))),
        confidence=_FALLBACK_CONFIDENCE,
        source="world",
        frame_id=frame_id,
        version=0,
    )


def estimate_object_frame_v2(
    points_xyz,
    *,
    gravity_up=(0.0, 0.0, 1.0),
    min_points: int = 50,
    min_pca_ratio: float = 1.15,
    frame_id: str = DEFAULT_FRAME_ID,
) -> ObjectFrameV2:
    """Fit a PCA object frame, or fall back to a gravity-aligned frame.

    The PCA frame is accepted only with at least ``max(3, min_points)`` points,
    a second eigenvalue above an absolute floor (a collinear cloud has no second
    axis even though its ratio is formally infinite) and ``largest / second >=
    min_pca_ratio``.  Accepted confidence is ``clip(1 - second / largest, 0, 1)``.

    ``gravity_up`` orients the fallback only: it becomes the third axis with two
    deterministic horizontal axes.  It never rotates an accepted PCA frame,
    because the observed points already decide that rotation.  ``frame_id`` is
    an additive extension to the frozen signature so region ids can name the
    object.
    """
    pts = _as_points(points_xyz, "points_xyz")
    if pts.shape[0] == 0:
        raise ValueError("points_xyz must contain at least one point")
    up = _normalize(gravity_up, "gravity_up")
    ratio_floor = float(min_pca_ratio)
    if not math.isfinite(ratio_floor) or ratio_floor < 1.0:
        raise ValueError("min_pca_ratio must be finite and >= 1.0")
    identity = _check_frame_id(frame_id)
    if pts.shape[0] < max(3, int(min_points)):
        return _world_frame(pts, up, identity)

    mean = pts.mean(axis=0)
    centred = pts - mean
    eigenvalues, eigenvectors = np.linalg.eigh(centred.T @ centred / float(pts.shape[0]))
    largest, second = float(eigenvalues[2]), float(eigenvalues[1])
    if largest <= _EIGENVALUE_EPS or second <= _EIGENVALUE_EPS:
        return _world_frame(pts, up, identity)
    ratio = largest / second
    if ratio < ratio_floor:
        return _world_frame(pts, up, identity)

    rows: list[np.ndarray] = []
    for axis_index in (2, 1):
        axis = np.array(eigenvectors[:, axis_index], dtype=np.float64)
        if axis[int(np.argmax(np.abs(axis)))] < 0.0:
            axis = -axis
        rows.append(axis / float(np.linalg.norm(axis)))
    third = np.cross(rows[0], rows[1])
    axes = (rows[0], rows[1], third / float(np.linalg.norm(third)))
    rotation = np.asarray(axes)
    local = centred @ rotation.T
    low, high = local.min(axis=0), local.max(axis=0)
    origin = mean + (0.5 * (low + high)) @ rotation
    return ObjectFrameV2(
        origin=tuple(float(v) for v in origin),
        axes=tuple(tuple(float(v) for v in axis) for axis in axes),
        extent=tuple(float(v) for v in (high - low)),
        confidence=float(np.clip(1.0 - 1.0 / ratio, 0.0, 1.0)),
        source="pca",
        frame_id=identity,
        version=0,
    )


def _extent_change_ratio(previous, current) -> float:
    """Largest per-axis relative extent change, denominator floored at 1e-6 m."""
    return max(
        abs(float(new) - float(old)) / max(abs(float(old)), _EXTENT_FLOOR_M)
        for old, new in zip(previous, current)
    )


def rotation_deg_between(a, b) -> float:
    """Angle in degrees between two frame orientations.

    Each argument is an :class:`ObjectFrameV2` or a 3x3 row-major axes sequence.
    A box's four proper 180-degree flips describe the same box, so the answer is
    the minimum over those sign combinations; improper flips are not rotations
    and are excluded.  A re-ordering of the axes is *not* absorbed, because it
    moves world points between cells and must hold the previous frame.
    """
    axes_a = np.asarray(a.axes) if isinstance(a, ObjectFrameV2) else _axes_matrix(a, "a")
    axes_b = np.asarray(b.axes) if isinstance(b, ObjectFrameV2) else _axes_matrix(b, "b")
    best = 180.0
    for signs in ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0)):
        cosine = (float(np.trace(axes_a.T @ (axes_b * np.asarray(signs)[:, None]))) - 1.0) * 0.5
        best = min(best, math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0)))))
    return best


def stable_update(
    previous: ObjectFrameV2,
    new: ObjectFrameV2,
    *,
    max_rotation_deg: float = 20.0,
    max_extent_change_ratio: float = 0.25,
) -> ObjectFrameV2:
    """Accept a frame update only when it stays close to the previous frame.

    Returns ``previous`` unchanged (same version) when the new estimate rotates
    more than ``max_rotation_deg`` or changes any extent by more than
    ``max_extent_change_ratio``.  An accepted estimate gets ``version + 1`` and
    ``previous.frame_id``, and keeps its own ``source`` so a world fallback is
    never relabelled as a PCA fit.  Comparing two different ``frame_id``s is a
    caller bug and raises.
    """
    if not isinstance(previous, ObjectFrameV2):
        raise TypeError("previous must be an ObjectFrameV2")
    if not isinstance(new, ObjectFrameV2):
        raise TypeError("new must be an ObjectFrameV2")
    rotation_limit = float(max_rotation_deg)
    extent_limit = float(max_extent_change_ratio)
    if not math.isfinite(rotation_limit) or rotation_limit < 0.0:
        raise ValueError("max_rotation_deg must be finite and >= 0")
    if not math.isfinite(extent_limit) or extent_limit < 0.0:
        raise ValueError("max_extent_change_ratio must be finite and >= 0")
    if previous.frame_id != new.frame_id:
        raise ValueError("stable_update requires both frames to share a frame_id")
    if (
        rotation_deg_between(previous, new) > rotation_limit
        or _extent_change_ratio(previous.extent, new.extent) > extent_limit
    ):
        return previous
    return ObjectFrameV2(
        origin=new.origin,
        axes=new.axes,
        extent=new.extent,
        confidence=new.confidence,
        source=new.source,
        frame_id=previous.frame_id,
        version=previous.version + 1,
    )


# --------------------------------------------------------------------------- #
# region rows
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GenericRegion:
    """One cell of the generic table, identified by frame + cell geometry.

    Identity fields come from the frame and the cell index -- never from the
    object's shape -- so a cell keeps its id across rebuilds.
    ``observed_fraction`` is the sub-volume occupancy proxy, not GT coverage.
    """

    region_id: str
    level: int
    cell: tuple[int, int, int]
    parent_region_id: str | None
    bounds_lo: tuple[float, float, float]
    bounds_hi: tuple[float, float, float]
    center: tuple[float, float, float]
    status: str
    observed_surface_count: int
    observed_fraction: float
    fine_support_ratio: float
    feasible_candidate_count: int = 0
    rejected_candidate_count: int = 0
    revisit_count: int = 0
    last_visited_version: int | None = None
    structural_hypothesis: str = HYPOTHESIS_OPEN
    hypothesis_confidence: float = BASELINE_HYPOTHESIS_CONFIDENCE
    evidence_source: str = EVIDENCE_NONE

    def __post_init__(self) -> None:
        region_id = str(self.region_id)
        match = _REGION_ID_RE.match(region_id)
        if match is None:
            raise ValueError("region_id must look like obj_<frame>_l<level>_<ix>_<iy>_<iz>")
        level = _count(self.level, "level")
        if level != int(match.group("level")):
            raise ValueError("region_id level does not match the level field")
        cell = tuple(self.cell)
        expected = (int(match.group("ix")), int(match.group("iy")), int(match.group("iz")))
        if len(cell) != 3 or any(int(value) < 0 for value in cell):
            raise ValueError("cell must hold three non-negative indices")
        cell = tuple(int(value) for value in cell)
        if cell != expected:
            raise ValueError("region_id cell indices do not match the cell field")
        _set(self, "region_id", region_id)
        _set(self, "level", level)
        _set(self, "cell", cell)
        if self.parent_region_id is not None:
            if not str(self.parent_region_id):
                raise ValueError("parent_region_id must be non-empty or None")
            _set(self, "parent_region_id", str(self.parent_region_id))
        low = _vec3(self.bounds_lo, "bounds_lo")
        high = _vec3(self.bounds_hi, "bounds_hi")
        if any(lo > hi + _AXIS_TOL for lo, hi in zip(low, high)):
            raise ValueError("bounds_lo must not exceed bounds_hi")
        _set(self, "bounds_lo", low)
        _set(self, "bounds_hi", high)
        _set(self, "center", _vec3(self.center, "center"))
        status = str(self.status)
        if status not in STATUSES:
            raise ValueError(f"unknown region status {status!r}")
        _set(self, "status", status)
        for name in ("observed_surface_count", "feasible_candidate_count", "rejected_candidate_count", "revisit_count"):
            _set(self, name, _count(getattr(self, name), name))
        _set(self, "observed_fraction", _unit_interval(self.observed_fraction, "observed_fraction"))
        _set(self, "fine_support_ratio", _unit_interval(self.fine_support_ratio, "fine_support_ratio"))
        if self.last_visited_version is not None:
            _set(self, "last_visited_version", _count(self.last_visited_version, "last_visited_version"))
        if not str(self.structural_hypothesis):
            raise ValueError("structural_hypothesis must be non-empty")
        _set(self, "structural_hypothesis", str(self.structural_hypothesis))
        _set(self, "hypothesis_confidence", _unit_interval(self.hypothesis_confidence, "hypothesis_confidence"))
        evidence = str(self.evidence_source)
        if evidence not in (EVIDENCE_COARSE, EVIDENCE_HYPOTHESIS, EVIDENCE_NONE):
            raise ValueError(f"unknown evidence_source {evidence!r}")
        _set(self, "evidence_source", evidence)

    def as_dict(self) -> dict:
        """JSON-safe description of the row."""
        return {
            "region_id": self.region_id,
            "level": self.level,
            "cell": list(self.cell),
            "parent_region_id": self.parent_region_id,
            "bounds_lo": list(self.bounds_lo),
            "bounds_hi": list(self.bounds_hi),
            "center": list(self.center),
            "status": self.status,
            "observed_surface_count": self.observed_surface_count,
            "observed_fraction": self.observed_fraction,
            "fine_support_ratio": self.fine_support_ratio,
            "feasible_candidate_count": self.feasible_candidate_count,
            "rejected_candidate_count": self.rejected_candidate_count,
            "revisit_count": self.revisit_count,
            "last_visited_version": self.last_visited_version,
            "structural_hypothesis": self.structural_hypothesis,
            "hypothesis_confidence": self.hypothesis_confidence,
            "evidence_source": self.evidence_source,
        }


# --------------------------------------------------------------------------- #
# grid
# --------------------------------------------------------------------------- #
def _bounds_local(extent, bins, cell):
    """Object-local cell bounds before the frame transform."""
    side, count, index = (np.asarray(value, dtype=np.float64) for value in (extent, bins, cell))
    return (index / count - 0.5) * side, ((index + 1.0) / count - 0.5) * side


def _make_grid_regions(frame: ObjectFrameV2, extent, bins) -> tuple[GenericRegion, ...]:
    """All level-0 rows of a grid, flat-index order, with zero evidence."""
    regions: list[GenericRegion] = []
    for cell in _cells_in_order(bins):
        low, high = _bounds_local(extent, bins, cell)
        corners = _local_to_world(frame, np.stack([low, high]))
        low, high = corners.min(axis=0), corners.max(axis=0)
        regions.append(
            GenericRegion(
                region_id=_region_id(frame.frame_id, 0, cell),
                level=0,
                cell=cell,
                parent_region_id=None,
                bounds_lo=tuple(float(v) for v in low),
                bounds_hi=tuple(float(v) for v in high),
                center=tuple(float(v) for v in (0.5 * (low + high))),
                status=STATUS_UNOBSERVED,
                observed_surface_count=0,
                observed_fraction=0.0,
                fine_support_ratio=0.0,
            )
        )
    return tuple(regions)


@dataclass(frozen=True)
class GenericGrid:
    """Normalised OBB partition of one object frame.

    ``bins`` are per-axis counts and ``extent`` is the padded extent the
    partition spans, so the actual cell size per axis is ``extent / bins``.
    Regions are level-0 rows with zero evidence; :func:`build_generic_region_rows`
    attaches evidence to the same identity.
    """

    frame: ObjectFrameV2
    extent: tuple[float, float, float]
    bins: tuple[int, int, int]
    regions: tuple[GenericRegion, ...]
    resolution_m: float
    nominal_cell_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.frame, ObjectFrameV2):
            raise TypeError("frame must be an ObjectFrameV2")
        _set(self, "extent", _vec3(self.extent, "extent"))
        bins = tuple(self.bins)
        if len(bins) != 3 or any(int(value) < 1 for value in bins):
            raise ValueError("bins must hold three positive integers")
        bins = tuple(int(value) for value in bins)
        _set(self, "bins", bins)
        regions = tuple(self.regions)
        if len(regions) != bins[0] * bins[1] * bins[2]:
            raise ValueError("regions must cover every cell of the grid exactly once")
        for region, cell in zip(regions, _cells_in_order(bins)):
            if not isinstance(region, GenericRegion):
                raise TypeError("regions must contain GenericRegion instances")
            if region.cell != cell or region.region_id != _region_id(self.frame.frame_id, region.level, cell):
                raise ValueError("regions must be ordered in flat-index order with matching ids")
        _set(self, "regions", regions)
        for name in ("resolution_m", "nominal_cell_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
            _set(self, name, value)
        _set(self, "_index_by_id", {region.region_id: index for index, region in enumerate(regions)})

    @property
    def region_ids(self) -> tuple[str, ...]:
        """Every region id in flat-index order."""
        return tuple(region.region_id for region in self.regions)

    @property
    def cell_size(self) -> tuple[float, float, float]:
        """Actual per-axis cell size in metres (``extent / bins``)."""
        return tuple(float(v) for v in np.asarray(self.extent) / np.asarray(self.bins))

    def assign(self, points_xyz) -> np.ndarray:
        """Flat region index per point; ``-1`` for a non-finite point.

        Finite points outside the normalised OBB are clipped into the edge cell
        rather than dropped: a slightly padded observation should still count
        for the cell it sits beside, never vanish silently.
        """
        points = _as_points(points_xyz, "points_xyz", allow_nonfinite=True)
        flat = np.full(points.shape[0], -1, dtype=np.int64)
        finite = np.isfinite(points).all(axis=1) if points.shape[0] else np.zeros(0, dtype=bool)
        if not np.any(finite):
            return flat
        local = _world_to_local(self.frame, points[finite])
        normalised = np.clip(local / np.asarray(self.extent) + 0.5, 0.0, 1.0 - 1e-12)
        indices = np.clip(
            np.floor(normalised * np.asarray(self.bins)), 0, np.asarray(self.bins) - 1
        ).astype(np.int64)
        flat[finite] = (indices[:, 0] * self.bins[1] + indices[:, 1]) * self.bins[2] + indices[:, 2]
        return flat

    def region_bounds(self, region_id: str):
        """``(bounds_lo, bounds_hi)`` in world metres for one region id."""
        index = self._index_by_id.get(str(region_id))
        if index is None:
            raise KeyError(f"unknown region id {region_id!r}")
        region = self.regions[index]
        return (region.bounds_lo, region.bounds_hi)

    def to_dict(self) -> dict:
        """JSON-safe description of the grid (rows included for inspection)."""
        return {
            "region_table_version": REGION_TABLE_VERSION,
            "frame": self.frame.as_dict(),
            "extent": list(self.extent),
            "bins": list(self.bins),
            "resolution_m": self.resolution_m,
            "nominal_cell_m": self.nominal_cell_m,
            "regions": [region.as_dict() for region in self.regions],
        }

    @classmethod
    def from_dict(cls, data) -> "GenericGrid":
        """Rebuild a grid from :meth:`to_dict` output.

        Cell identity is re-derived from the frame and bins, so a grid always
        round-trips to the same ids and bounds; the serialised row block is
        informational and is not trusted for identity.
        """
        if not isinstance(data, dict):
            raise TypeError("grid data must be a dict")
        if data.get("region_table_version") != REGION_TABLE_VERSION:
            raise ValueError(f"unsupported region_table_version {data.get('region_table_version')!r}")
        frame = ObjectFrameV2.from_dict(data["frame"])
        extent = _vec3(data["extent"], "extent")
        if any(value <= 0.0 for value in extent):
            raise ValueError("extent must be positive in a serialized grid")
        bins = tuple(int(value) for value in data["bins"])
        return cls(
            frame=frame,
            extent=extent,
            bins=bins,
            regions=_make_grid_regions(frame, extent, bins),
            resolution_m=data["resolution_m"],
            nominal_cell_m=data["nominal_cell_m"],
        )


def build_generic_grid(
    frame: ObjectFrameV2,
    *,
    resolution_m: float = 0.02,
    target_cell_m: float | None = None,
    max_cells_per_axis: int = 4,
) -> GenericGrid:
    """Partition the frame's normalised OBB into generic cells.

    Nominal cell size is ``max(target_cell_m, 4*resolution_m)`` when the caller
    pins it, else ``max(longest_extent / max_cells_per_axis, 4*resolution_m)``;
    each axis then gets ``clamp(round(extent_axis / cell), 1,
    max_cells_per_axis)`` bins.  The ``4*resolution_m`` floor keeps a cell wider
    than a few map voxels, so a very coarse map honestly collapses a small
    object to one cell.  Zero frame extents are padded to ``1e-6 m``; the frame
    keeps its measured extent.
    """
    if not isinstance(frame, ObjectFrameV2):
        raise TypeError("frame must be an ObjectFrameV2")
    resolution = float(resolution_m)
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("resolution_m must be finite and > 0")
    cap = _count(max_cells_per_axis, "max_cells_per_axis")
    if cap < 1:
        raise ValueError("max_cells_per_axis must be >= 1")
    extent = tuple(float(v) for v in np.maximum(np.asarray(frame.extent), _MIN_EXTENT_M))
    resolution_floor = max(4.0 * resolution, _MIN_CELL_M)
    if target_cell_m is None:
        nominal = max(max(extent) / float(cap), resolution_floor)
    else:
        pinned = float(target_cell_m)
        if not math.isfinite(pinned) or pinned <= 0.0:
            raise ValueError("target_cell_m must be finite and > 0")
        nominal = max(pinned, resolution_floor)
    bins = tuple(
        min(cap, max(1, int(math.floor(float(value) / nominal + 0.5)))) for value in extent
    )
    return GenericGrid(
        frame=frame,
        extent=extent,
        bins=bins,
        regions=_make_grid_regions(frame, extent, bins),
        resolution_m=resolution,
        nominal_cell_m=nominal,
    )


# --------------------------------------------------------------------------- #
# directional view regions
# --------------------------------------------------------------------------- #
def fibonacci_directions(count: int = DEFAULT_DIRECTION_COUNT) -> tuple[tuple[float, float, float], ...]:
    """Deterministic, near-uniform unit directions on the sphere.

    M5 uses 12 to 24 (default 16); the cap only bounds accidental requests.
    Same ``count`` always yields the same tuple.
    """
    total = _count(count, "count")
    if not 1 <= total <= MAX_DIRECTIONS:
        raise ValueError(f"count must be within 1..{MAX_DIRECTIONS}")
    directions = []
    for index in range(total):
        z = 1.0 - 2.0 * (index + 0.5) / float(total)
        radius = math.sqrt(max(0.0, 1.0 - z * z))
        theta = GOLDEN_ANGLE * index
        directions.append((radius * math.cos(theta), radius * math.sin(theta), z))
    return tuple(directions)


@dataclass(frozen=True)
class DirectionalViewRegion:
    """One candidate look-from direction and the cells it can see.

    ``feasible`` is the motion layer's verdict and ``observed`` says a capture
    was actually taken; neither is inferred here.
    """

    direction_id: str
    direction_vector: tuple[float, float, float]
    target_region_ids: tuple[str, ...]
    observed: bool = False
    feasible: bool = False
    observation_count: int = 0
    information_gain: float = 0.0
    last_visited_version: int | None = None

    def __post_init__(self) -> None:
        if not str(self.direction_id):
            raise ValueError("direction_id must be non-empty")
        _set(self, "direction_id", str(self.direction_id))
        _set(self, "direction_vector", _normalize(self.direction_vector, "direction_vector"))
        _set(self, "target_region_ids", tuple(str(region_id) for region_id in self.target_region_ids))
        _set(self, "observed", bool(self.observed))
        _set(self, "feasible", bool(self.feasible))
        _set(self, "observation_count", _count(self.observation_count, "observation_count"))
        gain = float(self.information_gain)
        if not math.isfinite(gain):
            raise ValueError("information_gain must be finite")
        _set(self, "information_gain", gain)
        if self.last_visited_version is not None:
            _set(self, "last_visited_version", _count(self.last_visited_version, "last_visited_version"))

    def as_dict(self) -> dict:
        """JSON-safe description of the view region."""
        return {
            "direction_id": self.direction_id,
            "direction_vector": list(self.direction_vector),
            "target_region_ids": list(self.target_region_ids),
            "observed": self.observed,
            "feasible": self.feasible,
            "observation_count": self.observation_count,
            "information_gain": self.information_gain,
            "last_visited_version": self.last_visited_version,
        }


def build_view_regions(grid: GenericGrid, directions) -> tuple[DirectionalViewRegion, ...]:
    """Map each look-from direction to the cells whose outward side it sees.

    A cell is seen when the cosine between the direction (in object axes) and
    the cell's outward offset from the frame origin exceeds
    :data:`VIEW_DOT_THRESHOLD`.  A cell exactly at the origin has no outward
    side and is reported visible from every direction.  Ids are
    ``dir_<frame_id>_<index:02d>`` in the order given, and every view region
    starts ``feasible=False``: reachability is never assumed.
    """
    if not isinstance(grid, GenericGrid):
        raise TypeError("grid must be a GenericGrid")
    axes = np.asarray(grid.frame.axes)
    offsets = _world_to_local(grid.frame, np.asarray([region.center for region in grid.regions]))
    offsets = offsets / np.asarray(grid.extent)
    norms = np.linalg.norm(offsets, axis=1)
    views = []
    for index, direction in enumerate(directions):
        vector = _normalize(direction, "directions")
        local = axes @ np.asarray(vector)
        cosine = np.zeros(len(offsets))
        valid = norms > _NORM_EPS
        cosine[valid] = (offsets[valid] @ local) / norms[valid]
        visible = (~valid) | (cosine > VIEW_DOT_THRESHOLD)
        views.append(
            DirectionalViewRegion(
                direction_id=f"dir_{grid.frame.frame_id}_{index:02d}",
                direction_vector=vector,
                target_region_ids=tuple(
                    region.region_id for region, seen in zip(grid.regions, visible) if seen
                ),
            )
        )
    return tuple(views)


# --------------------------------------------------------------------------- #
# evidence rows
# --------------------------------------------------------------------------- #
def _status_for(count: int, observed_fraction: float, fine_support_ratio: float, min_observed: int) -> str:
    """The one status ladder; zero points always wins over fine support."""
    if count == 0:
        return STATUS_UNOBSERVED
    if count < min_observed or observed_fraction < MIN_OBSERVED_FRACTION:
        return STATUS_COARSE_OBSERVED
    if fine_support_ratio >= FINE_SUPPORT_NEEDS_SCAN:
        return STATUS_WELL_RECONSTRUCTED
    return STATUS_NEEDS_FINE_SCAN


def _sub_bin_occupancy(grid: GenericGrid, points: np.ndarray, flat: np.ndarray, cells: int) -> np.ndarray:
    """Fraction of each cell's 3x3x3 sub-volume bins holding a surface point."""
    occupancy = np.zeros(cells, dtype=np.float64)
    if points.shape[0] == 0:
        return occupancy
    bins = np.asarray(grid.bins, dtype=np.float64)
    normalised = _world_to_local(grid.frame, points) / np.asarray(grid.extent) + 0.5
    axis_indices = np.stack(
        [flat // int(grid.bins[1] * grid.bins[2]), (flat // grid.bins[2]) % grid.bins[1], flat % grid.bins[2]],
        axis=1,
    ).astype(np.float64)
    sub = np.floor(
        (normalised - axis_indices / bins) / (1.0 / bins) * OCCUPANCY_SUBBINS
    ).astype(np.int64)
    sub = np.clip(sub, 0, OCCUPANCY_SUBBINS - 1)
    key = flat * SUB_BIN_COUNT + (sub[:, 0] * OCCUPANCY_SUBBINS + sub[:, 1]) * OCCUPANCY_SUBBINS + sub[:, 2]
    occupancy[: cells] = np.bincount(np.unique(key) // SUB_BIN_COUNT, minlength=cells)[:cells] / float(
        SUB_BIN_COUNT
    )
    return occupancy


def _observed_neighbours(cell, bins, counts: np.ndarray) -> int:
    """How many of the six face neighbours carry at least one observed point."""
    total = 0
    for axis in range(3):
        for step in (-1, 1):
            neighbour = list(cell)
            neighbour[axis] += step
            if 0 <= neighbour[axis] < bins[axis] and counts[_flat_cell(neighbour, bins)] > 0:
                total += 1
    return total


def _hypothesis(count: int, fine_count: int, neighbours: int, targets: int):
    """``(label, confidence, evidence_source)``; never claims a surface exists."""
    if count > 0:
        ratio = min(1.0, float(fine_count) / float(max(1, count)))
        return (HYPOTHESIS_OBSERVED, 0.5 + 0.5 * ratio, EVIDENCE_COARSE)
    if neighbours > 0:
        # A zero-surface cell is a hypothesis, not a missing part.  Cap its
        # prior below the gate's high-confidence threshold: only a measured
        # observation may raise a structural gap above 0.6.
        return (
            HYPOTHESIS_HIDDEN,
            min(0.55, 0.25 + 0.04 * neighbours + 0.02 * targets),
            EVIDENCE_HYPOTHESIS,
        )
    if targets > 0:
        return (
            HYPOTHESIS_VISIBLE,
            min(0.50, 0.25 + 0.03 * targets),
            EVIDENCE_HYPOTHESIS,
        )
    return (HYPOTHESIS_OPEN, 0.15, EVIDENCE_HYPOTHESIS)


def _view_target_counts(view_regions) -> dict[str, int]:
    """How many view regions claim each cell as a target."""
    counts: dict[str, int] = {}
    for view in view_regions:
        if not isinstance(view, DirectionalViewRegion):
            raise TypeError("view_regions must contain DirectionalViewRegion instances")
        for region_id in view.target_region_ids:
            counts[region_id] = counts.get(region_id, 0) + 1
    return counts


def _previous_by_id(previous) -> dict[str, GenericRegion]:
    """Index previous rows by id, rejecting duplicates."""
    mapping: dict[str, GenericRegion] = {}
    for row in previous or ():
        if not isinstance(row, GenericRegion):
            raise TypeError("previous must contain GenericRegion instances")
        if row.region_id in mapping:
            raise ValueError(f"duplicate previous row {row.region_id!r}")
        mapping[row.region_id] = row
    return mapping


def build_generic_region_rows(
    grid: GenericGrid,
    surface_points_xyz=None,
    *,
    fine_points_xyz=None,
    view_regions=(),
    min_observed: int = 1,
    previous=None,
) -> tuple[GenericRegion, ...]:
    """Build the evidence table from observed SURFACE points.

    ``surface_points_xyz`` is ``None`` (or empty) at episode start, so every cell
    becomes ``UNOBSERVED`` -- the correct reading of "nothing seen yet".
    ``fine_points_xyz`` are the finer map's points; ``fine_support_ratio`` is
    their count over the coarse count, and ``0`` without coarse points because
    there is no observation to refine.  ``view_regions`` only supplies the
    geometric hypothesis for unobserved cells; it never turns a missing point
    into evidence of absence.

    ``previous`` carries per-cell history forward: feasibility counts, revisit
    count and last-visited version.  A previous ``BLOCKED`` row stays blocked,
    since blocking is a motion-layer decision that new points do not revoke.
    """
    if not isinstance(grid, GenericGrid):
        raise TypeError("grid must be a GenericGrid")
    threshold = _count(min_observed, "min_observed")
    if threshold < 1:
        raise ValueError("min_observed must be >= 1")
    coarse = np.zeros((0, 3)) if surface_points_xyz is None else _as_points(surface_points_xyz, "surface_points_xyz")
    fine = np.zeros((0, 3)) if fine_points_xyz is None else _as_points(fine_points_xyz, "fine_points_xyz")
    views = tuple(view_regions)
    targets = _view_target_counts(views)
    previous_rows = _previous_by_id(previous)

    cells = len(grid.regions)
    counts = np.zeros(cells, dtype=np.int64)
    occupancy = np.zeros(cells, dtype=np.float64)
    if coarse.shape[0]:
        flat = grid.assign(coarse)
        valid = flat >= 0
        if np.any(valid):
            counts = np.bincount(flat[valid], minlength=cells)
            occupancy = _sub_bin_occupancy(grid, coarse[valid], flat[valid], cells)
    fine_counts = np.zeros(cells, dtype=np.int64)
    if fine.shape[0]:
        fine_flat = grid.assign(fine)
        if np.any(fine_flat >= 0):
            fine_counts = np.bincount(fine_flat[fine_flat >= 0], minlength=cells)

    rows: list[GenericRegion] = []
    for index, template in enumerate(grid.regions):
        count, fine_count = int(counts[index]), int(fine_counts[index])
        fraction = float(occupancy[index])
        ratio = 0.0 if count == 0 else min(1.0, float(fine_count) / float(max(1, count)))
        status = _status_for(count, fraction, ratio, threshold)
        old = previous_rows.get(template.region_id)
        if old is not None and old.status == STATUS_BLOCKED:
            status = STATUS_BLOCKED
        label, confidence, evidence = _hypothesis(
            count, fine_count, _observed_neighbours(template.cell, grid.bins, counts), targets.get(template.region_id, 0)
        )
        rows.append(
            GenericRegion(
                region_id=template.region_id,
                level=template.level,
                cell=template.cell,
                parent_region_id=template.parent_region_id,
                bounds_lo=template.bounds_lo,
                bounds_hi=template.bounds_hi,
                center=template.center,
                status=status,
                observed_surface_count=count,
                observed_fraction=fraction,
                fine_support_ratio=ratio,
                feasible_candidate_count=0 if old is None else old.feasible_candidate_count,
                rejected_candidate_count=0 if old is None else old.rejected_candidate_count,
                revisit_count=0 if old is None else old.revisit_count,
                last_visited_version=None if old is None else old.last_visited_version,
                structural_hypothesis=label,
                hypothesis_confidence=confidence,
                evidence_source=evidence,
            )
        )
    return tuple(rows)


# --------------------------------------------------------------------------- #
# probe specs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GenericProbe:
    """Where to look for one cell the table cannot yet vouch for."""

    region_id: str
    point_world: tuple[float, float, float]
    directions: tuple[tuple[float, float, float], ...]
    priority: float
    structural_hypothesis: str
    hypothesis_confidence: float

    def __post_init__(self) -> None:
        if not str(self.region_id):
            raise ValueError("region_id must be non-empty")
        _set(self, "region_id", str(self.region_id))
        _set(self, "point_world", _vec3(self.point_world, "point_world"))
        directions = tuple(_normalize(vector, "directions") for vector in self.directions)
        if not MIN_PROBE_DIRECTIONS <= len(directions) <= MAX_PROBE_DIRECTIONS:
            raise ValueError(f"directions must hold {MIN_PROBE_DIRECTIONS} to {MAX_PROBE_DIRECTIONS} vectors")
        _set(self, "directions", directions)
        priority = float(self.priority)
        if not math.isfinite(priority):
            raise ValueError("priority must be finite")
        _set(self, "priority", priority)
        if not str(self.structural_hypothesis):
            raise ValueError("structural_hypothesis must be non-empty")
        _set(self, "structural_hypothesis", str(self.structural_hypothesis))
        _set(self, "hypothesis_confidence", _unit_interval(self.hypothesis_confidence, "hypothesis_confidence"))

    def as_dict(self) -> dict:
        """JSON-safe description of the probe."""
        return {
            "region_id": self.region_id,
            "point_world": list(self.point_world),
            "directions": [list(vector) for vector in self.directions],
            "priority": self.priority,
            "structural_hypothesis": self.structural_hypothesis,
            "hypothesis_confidence": self.hypothesis_confidence,
        }


def _view_directions_by_region(view_regions) -> dict[str, tuple[tuple[float, ...], ...]]:
    """Deterministically ordered look-from directions per targeted cell."""
    collected: dict[str, list] = {}
    for view in view_regions:
        if not isinstance(view, DirectionalViewRegion):
            raise TypeError("view_regions must contain DirectionalViewRegion instances")
        key = (view.direction_id, tuple(view.direction_vector))
        for region_id in view.target_region_ids:
            collected.setdefault(region_id, []).append(key)
    return {region_id: tuple(vector for _, vector in sorted(items)) for region_id, items in collected.items()}


def _probe_directions(outward, view_vectors) -> tuple[tuple[float, float, float], ...]:
    """Two to four distinct look-from directions, outward side first."""
    candidates = ([] if outward is None else [outward]) + list(view_vectors)
    chosen: list[tuple[float, float, float]] = []
    for vector in candidates:
        if len(chosen) >= MAX_PROBE_DIRECTIONS:
            break
        normalised = _normalize(vector, "directions")
        if any(abs(float(np.dot(normalised, other))) > 1.0 - 1e-9 for other in chosen):
            continue
        chosen.append(normalised)
    if not chosen:
        chosen.append((1.0, 0.0, 0.0))
    if len(chosen) < MIN_PROBE_DIRECTIONS:
        seed = np.asarray(chosen[0])
        perpendicular = np.cross(seed, np.eye(3)[int(np.argmin(np.abs(seed)))])
        chosen.append(tuple(float(v) for v in perpendicular / float(np.linalg.norm(perpendicular))))
    return tuple(chosen)


def generic_region_probe_specs(
    rows,
    view_regions=(),
    *,
    max_regions: int = 12,
    min_hypothesis: float = 0.3,
) -> tuple[GenericProbe, ...]:
    """Pick cells worth probing, highest priority first.

    Every row except ``WELL_RECONSTRUCTED`` and ``BLOCKED`` whose hypothesis
    confidence reaches ``min_hypothesis`` is a candidate -- including cells with
    **zero** observed surface points, which is the point of the module.  A cell
    with no view region still gets an outward-side direction derived from the
    row centres plus a deterministic perpendicular, so the spec always carries
    two to four unit directions.

    ``priority = 0.6*(1 - observed_fraction) + 0.3*hypothesis_confidence +
    0.1*(1 - fine_support_ratio)``; ordering is ``(-priority, region_id)``
    truncated to ``max_regions``.  Blocked cells are not probed: the motion
    layer already said they are unreachable.
    """
    cap = _count(max_regions, "max_regions")
    floor = _unit_interval(min_hypothesis, "min_hypothesis")
    row_list = tuple(rows)
    if any(not isinstance(row, GenericRegion) for row in row_list):
        raise TypeError("rows must contain GenericRegion instances")
    views = tuple(view_regions)
    targets = _view_directions_by_region(views)
    if not row_list or cap == 0:
        return ()
    reference = np.asarray([row.center for row in row_list]).mean(axis=0)
    specs: list[GenericProbe] = []
    for row in row_list:
        if row.status in (STATUS_WELL_RECONSTRUCTED, STATUS_BLOCKED):
            continue
        # A zero-surface cell is exactly what this generator exists to probe;
        # confidence is a prior for ordering, not a gate on ever looking there.
        if row.observed_surface_count > 0 and row.hypothesis_confidence < floor:
            continue
        offset = np.asarray(row.center) - reference
        norm = float(np.linalg.norm(offset))
        specs.append(
            GenericProbe(
                region_id=row.region_id,
                point_world=row.center,
                directions=_probe_directions(
                    None if norm <= _NORM_EPS else tuple(float(v) for v in offset / norm),
                    targets.get(row.region_id, ()),
                ),
                priority=0.6 * (1.0 - row.observed_fraction)
                + 0.3 * row.hypothesis_confidence
                + 0.1 * (1.0 - row.fine_support_ratio),
                structural_hypothesis=row.structural_hypothesis,
                hypothesis_confidence=row.hypothesis_confidence,
            )
        )
    specs.sort(key=lambda probe: (-probe.priority, probe.region_id))
    return tuple(specs[:cap])


# --------------------------------------------------------------------------- #
# stage transition and model
# --------------------------------------------------------------------------- #
def _high_value_unobserved(rows, views) -> int:
    """Unobserved cells with a high-value hypothesis **that a feasible view can see**.

    Counting every high-value cell regardless of reachability is what kept the
    live aircraft run at ``INCOMPLETE`` for 58 decisions while the offline GT
    said 95.8 % of the surface was already covered: the surviving cells were
    wing-root shadows no camera pose can reach, so the counter could never fall
    to the threshold.  A blind spot is a limitation of the robot, not unfinished
    work, so it must not hold completion hostage.

    Falls back to the unreachable-inclusive count when no view is feasible --
    with no evidence about reachability the gate must stay conservative rather
    than declare success.

    Returns the number of *cells*, not of (cell, direction) probes.
    """

    if not rows:
        return 0
    status_by_id = {row.region_id: row.status for row in rows}
    probes = generic_region_probe_specs(rows, views, max_regions=len(rows), min_hypothesis=0.0)
    reachable = {
        region_id
        for view in (views or ())
        if bool(getattr(view, "feasible", False))
        for region_id in (getattr(view, "target_region_ids", ()) or ())
    }
    high_value = {
        probe.region_id
        for probe in probes
        if status_by_id.get(probe.region_id) == STATUS_UNOBSERVED
        and probe.priority >= HIGH_VALUE_PRIORITY
        # "High value" means a high-confidence structural hypothesis, not every
        # empty cell.  Zero-surface priors are capped below 0.6 elsewhere; they
        # remain selectable for exploration but do not block completion.
        and probe.hypothesis_confidence >= 0.6
        and (not reachable or probe.region_id in reachable)
    }
    return len(high_value)


def _ready_evaluation(rows, views, *, direction_floor, residual_cap, stability, capture_floor, step_cap, captures):
    """Shared readiness computation; ``captures`` is supplied by the caller."""
    reasons: list[str] = []
    eligible = [row for row in rows if row.status != STATUS_BLOCKED]
    observed_regions = sum(1 for row in eligible if row.observed_surface_count > 0)
    if not rows:
        reasons.append("no_regions")
        region_coverage, region_ok = 0.0, False
    elif not eligible:
        reasons.append("all_regions_blocked")
        region_coverage, region_ok = 0.0, False
    else:
        region_coverage = float(observed_regions) / float(len(eligible))
        region_ok = region_coverage >= direction_floor
        if not region_ok:
            reasons.append(f"insufficient_region_coverage:{observed_regions}/{len(eligible)}")

    reachable = [view for view in views if view.feasible]
    covered = [view for view in reachable if view.observed or view.observation_count > 0]
    if not reachable:
        reasons.append("no_feasible_directions")
        direction_coverage, direction_ok = 0.0, False
    else:
        direction_coverage = float(len(covered)) / float(len(reachable))
        direction_ok = direction_coverage >= direction_floor
        if not direction_ok:
            reasons.append(f"insufficient_direction_coverage:{len(covered)}/{len(reachable)}")

    capture_ok = captures >= capture_floor
    if not capture_ok:
        reasons.append(f"insufficient_captures:{captures}/{capture_floor}")
    budget_ok = captures <= step_cap
    if not budget_ok:
        reasons.append(f"coarse_budget_exhausted:{captures}/{step_cap}")
    extent_ok = stability >= MIN_EXTENT_STABILITY
    if not extent_ok:
        reasons.append(f"extent_unstable:{stability:.3f}/{MIN_EXTENT_STABILITY:.3f}")

    high_value = _high_value_unobserved(rows, views)
    residual_ok = high_value <= residual_cap
    if not residual_ok:
        reasons.append(f"too_many_high_value_unobserved:{high_value}/{residual_cap}")

    metrics = {
        "direction_coverage": direction_coverage,
        "reachable_direction_count": len(reachable),
        "covered_direction_count": len(covered),
        "region_coverage": region_coverage,
        "region_count": len(rows),
        "eligible_region_count": len(eligible),
        "observed_region_count": observed_regions,
        "high_value_unobserved_count": high_value,
        "captures": captures,
        "extent_stability": stability,
        "captures_remaining": max(0, step_cap - captures),
        "min_direction_coverage": direction_floor,
        "max_remaining_high_value": residual_cap,
        "min_captures": capture_floor,
        "max_coarse_steps": step_cap,
        "min_extent_stability": MIN_EXTENT_STABILITY,
        "high_value_priority": HIGH_VALUE_PRIORITY,
        "conditions": {
            "direction_coverage": direction_ok,
            "region_coverage": region_ok,
            "captures": capture_ok,
            "within_coarse_budget": budget_ok,
            "extent_stability": extent_ok,
            "high_value_unobserved": residual_ok,
        },
    }
    return (not reasons, tuple(reasons), metrics)


def generic_coarse_ready(
    rows,
    view_regions,
    *,
    min_direction_coverage: float = DEFAULT_MIN_DIRECTION_COVERAGE,
    max_remaining_high_value: int = DEFAULT_MAX_REMAINING_HIGH_VALUE,
    extent_stability: float = MIN_EXTENT_STABILITY,
    min_captures: int = DEFAULT_MIN_CAPTURES,
    max_coarse_steps: int = DEFAULT_MAX_COARSE_STEPS,
    captures: int | None = None,
) -> tuple[bool, tuple[str, ...], dict]:
    """Whether the coarse stage may hand over to the fine stage.

    Ready means, together: reachable directions covered at
    ``min_direction_coverage``; the same fraction of eligible cells observed at
    least once (``BLOCKED`` cells are excluded from that denominator, because
    reachability -- not the scanner -- owns them); at most
    ``max_remaining_high_value`` unobserved cells still probing as high value;
    ``extent_stability >= 0.9`` (caller-measured, 1 = no change); at least
    ``min_captures`` captures and no more than ``max_coarse_steps``.

    The capture count is derived from the view regions
    (``sum(observation_count)``) rather than passed in, so the gate cannot be fed
    a number its own evidence does not support.  Reasons are stable strings and
    non-empty whenever the answer is ``False``.  This is a **stage transition,
    not completion**, and the budget reason exists so an over-budget stage stops
    instead of silently claiming readiness.
    """
    direction_floor = _unit_interval(min_direction_coverage, "min_direction_coverage")
    residual_cap = _count(max_remaining_high_value, "max_remaining_high_value")
    stability = _unit_interval(extent_stability, "extent_stability")
    capture_floor = _count(min_captures, "min_captures")
    step_cap = _count(max_coarse_steps, "max_coarse_steps")
    row_list = tuple(rows)
    if any(not isinstance(row, GenericRegion) for row in row_list):
        raise TypeError("rows must contain GenericRegion instances")
    views = tuple(view_regions)
    if any(not isinstance(view, DirectionalViewRegion) for view in views):
        raise TypeError("view_regions must contain DirectionalViewRegion instances")
    return _ready_evaluation(
        row_list,
        views,
        direction_floor=direction_floor,
        residual_cap=residual_cap,
        stability=stability,
        capture_floor=capture_floor,
        step_cap=step_cap,
        captures=_coarse_capture_count(views, captures),
    )


def _coarse_capture_count(views, override: int | None) -> int:
    """Coarse-stage capture count, never larger than the evidence supports.

    The derived value (``sum(observation_count)``) counts *every* capture,
    including fine-stage ones, so ``max_coarse_steps`` stayed true forever once a
    run entered FINE and the prompt kept claiming "coarse budget exhausted".  An
    explicit override is accepted only up to the derived value, so the gate still
    cannot be handed a number its own regions contradict.
    """

    derived = int(
        sum(int(getattr(view, "observation_count", 0) or 0) for view in views)
    )
    if override is None:
        return derived
    try:
        value = int(override)
    except (TypeError, ValueError):
        return derived
    return max(0, min(value, derived))


def _extent_stability(extent_history) -> tuple[float, bool]:
    """``(stability, measured)`` from a sequence of extent measurements."""
    if extent_history is None:
        return (1.0, False)
    sequence = tuple(_vec3(item, "extent_history") for item in extent_history)
    if len(sequence) < 2:
        return (1.0, False)
    worst = max(_extent_change_ratio(previous, current) for previous, current in zip(sequence, sequence[1:]))
    return (float(min(1.0, max(0.0, 1.0 - worst))), True)


def generic_coarse_model(
    frame: ObjectFrameV2,
    rows,
    view_regions,
    *,
    captures: int,
    extent_history=None,
) -> dict:
    """JSON-safe snapshot of the coarse model for a prompt or a decision.

    ``extent_history`` is this episode's sequence of measured extents; its
    largest consecutive relative change becomes ``extent_stability`` (1 = no
    change).  With fewer than two entries the value is not measured and the
    output says so (``extent_stability_measured=False``) instead of implying a
    stable object.  ``captures`` is the episode's own count; the standalone
    :func:`generic_coarse_ready` derives it from the view regions instead.
    """
    if not isinstance(frame, ObjectFrameV2):
        raise TypeError("frame must be an ObjectFrameV2")
    row_list = tuple(rows)
    if any(not isinstance(row, GenericRegion) for row in row_list):
        raise TypeError("rows must contain GenericRegion instances")
    views = tuple(view_regions)
    if any(not isinstance(view, DirectionalViewRegion) for view in views):
        raise TypeError("view_regions must contain DirectionalViewRegion instances")
    progress = _count(captures, "captures")
    stability, measured = _extent_stability(extent_history)
    ready, reasons, metrics = _ready_evaluation(
        row_list,
        views,
        direction_floor=DEFAULT_MIN_DIRECTION_COVERAGE,
        residual_cap=DEFAULT_MAX_REMAINING_HIGH_VALUE,
        stability=stability,
        capture_floor=DEFAULT_MIN_CAPTURES,
        step_cap=DEFAULT_MAX_COARSE_STEPS,
        captures=progress,
    )
    by_status = {status: 0 for status in STATUSES}
    for row in row_list:
        by_status[row.status] += 1
    return {
        "frame_version": FRAME_VERSION,
        "region_table_version": REGION_TABLE_VERSION,
        "frame": frame.as_dict(),
        "frame_id": frame.frame_id,
        "frame_revision": frame.version,
        "origin": list(frame.origin),
        "axes": [list(axis) for axis in frame.axes],
        "extent": list(frame.extent),
        "confidence": frame.confidence,
        "source": frame.source,
        "world_aligned": frame.world_aligned,
        "captures": progress,
        "extent_stability": stability,
        "extent_stability_measured": measured,
        "extent_history_length": 0 if extent_history is None else len(tuple(extent_history)),
        "region_count": len(row_list),
        "counts_by_status": {status: int(by_status[status]) for status in sorted(STATUSES)},
        "observed_region_count": sum(1 for row in row_list if row.observed_surface_count > 0),
        "unobserved_region_ids": [row.region_id for row in row_list if row.status == STATUS_UNOBSERVED],
        "blocked_region_ids": [row.region_id for row in row_list if row.status == STATUS_BLOCKED],
        "direction_coverage": metrics["direction_coverage"],
        "reachable_direction_count": metrics["reachable_direction_count"],
        "covered_direction_count": metrics["covered_direction_count"],
        "ready": bool(ready),
        "ready_reasons": list(reasons),
        "ready_metrics": metrics,
    }
