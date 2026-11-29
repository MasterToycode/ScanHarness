"""Coarse-to-fine fuselage region table for the M5 scanning stage.

The M4 stack reasons about the object through a flat 48-region fuselage grid
(:mod:`agent_harness.regions`).  M5 adds a *stage transition*: a coarse pass
that proves the object exists and has been seen from enough sides, followed by
a fine pass that fills in the regions still supported only by coarse points.
This module owns the table both passes read -- one row per region, plus one
probe spec per region that still needs looking at.  It imports only the
standard library and NumPy, never Isaac, never ground truth, and it never
touches the STL.

Everything here is derived from *observed surface points* or from an
explicitly labelled structural hypothesis.  There is no hidden geometry model.

Object frame
------------
:func:`estimate_object_frame` fits a PCA frame to the observed points so the
coarse table can be described in object-local axes.  It refuses to invent a
rotation: too few points, an ambiguous largest/second eigenvalue ratio, or a
collinear cloud all fall back to a world-aligned frame centred on the observed
bounding-box centre, with ``source="world_fallback"`` and ``confidence=0.0``.
No guessed rotation is recorded in that case.  For an accepted PCA frame the
axes are right-handed and the first two follow a fixed sign convention (the
largest-magnitude component of each is made positive); the third axis is the
cross product of the first two, so right-handedness wins over the sign rule for
that axis alone.

Role naming
-----------
A region id is ``fus_x<band>_<sector>`` with ``band`` in ``0..5`` and ``sector``
one of ``yp, yp_zp, zp, yn_zp, yn, yn_zn, zn, yp_zn``.  The sector sets the
side, the band sets the prefix::

    sector        side role     sector        side role
    zp            TOP           zn            BELLY
    yp            RIGHT         yn            LEFT
    yp_zp         SIDE_TOP      yn_zp         SIDE_TOP
    yn_zn         SIDE_BOTTOM   yp_zn         SIDE_BOTTOM

    band 0        prefix "NOSE_"    e.g. NOSE_TOP, NOSE_SIDE_BOTTOM
    bands 1..4    prefix "BODY_"    e.g. BODY_TOP, BODY_LEFT
    band 5        prefix "TAIL_"    e.g. TAIL_BELLY, TAIL_SIDE_TOP

So all 48 roles are ``<NOSE_|BODY_|TAIL_><TOP|BELLY|LEFT|RIGHT|SIDE_TOP|SIDE_BOTTOM>``.
:func:`role_family` strips the band prefix and returns the six-name side role.

Structural hypotheses
---------------------
An unobserved region still gets an *expected presence*: a fuselage is a closed
body, so if the top has been seen the belly probably exists too.  These are
hypotheses with a confidence, never surface evidence -- the
``evidence_source`` field says so explicitly
(``"coarse_observation"`` / ``"structural_hypothesis"`` / ``"none"``).
Precedence matters and is fixed here:

* BELLY     0.9 when any TOP-family region is observed, else 0.6
* TOP       0.9
* NOSE/TAIL 0.8 (any side role in band 0 or band 5 that is not BELLY/TOP)
* other side roles 0.75

``expected_confidence`` is ``0.7`` for BELLY when the top was seen (a
cross-section inference) and ``0.4`` otherwise; every other role uses
``0.5 * expected_presence + 0.5 * min(1, observed_total / 50)`` where
``observed_total`` is the number of observed coarse surface points over the
whole frozen grid.  With the numbers above the ``"none"`` evidence source is
unreachable in practice; the branch exists so a later hypothesis set cannot
silently mislabel a row.

Observation fraction
--------------------
``observed_surface_fraction`` is ``count / max(count over the frozen grid)``:
a *relative observation density* in ``0..1``.  It is **not** GT coverage -- the
denominator is this table's own densest region, so it reads 1.0 while most of
the object may still be unseen.

Coarse readiness
----------------
:func:`coarse_ready` answers "may the fine stage start?", never "is the scan
complete?".  Completion is a separate, later judgement; a ready coarse stage is
only a stage transition.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .regions import X_BANDS, FuselageRegionGrid, RegionGrid

#: Version tag of the frame/table contract, mirrored into every summary dict.
FRAME_VERSION = "m5.coarse_to_fine.frame.1"

#: A frozen region grid is only frozen from at least this many points.
_MIN_BUILD_POINTS = 10
#: Smallest positive extent used when freezing a grid from a flat point set.
_MIN_EXTENT_M = 1e-6
#: Absolute eigenvalue floor below which the second PCA axis is meaningless.
_EIGENVALUE_EPS = 1e-12
#: Tolerance for orthonormality checks and the ``world_aligned`` test.
_AXIS_TOL = 1e-6
#: Absolute floor used when normalising direction labels.
_LABEL_EPS = 1e-9

#: Region status vocabulary.  UNCERTAIN and BLOCKED are written by later stages.
STATUS_UNOBSERVED = "UNOBSERVED"
STATUS_COARSE_OBSERVED = "COARSE_OBSERVED"
STATUS_NEEDS_FINE_SCAN = "NEEDS_FINE_SCAN"
STATUS_WELL_RECONSTRUCTED = "WELL_RECONSTRUCTED"
STATUS_UNCERTAIN = "UNCERTAIN"
STATUS_BLOCKED = "BLOCKED"
STATUSES = (
    STATUS_UNOBSERVED,
    STATUS_COARSE_OBSERVED,
    STATUS_NEEDS_FINE_SCAN,
    STATUS_WELL_RECONSTRUCTED,
    STATUS_UNCERTAIN,
    STATUS_BLOCKED,
)

#: Below this fine/coarse support ratio a region is only coarsely observed.
FINE_SUPPORT_NEEDS_SCAN = 0.6
#: At or above this ratio a region is fine-supported (if it has enough points).
FINE_SUPPORT_WELL = 0.9
#: Minimum coarse point count before a region may be called well reconstructed.
MIN_WELL_POINTS = 3
#: Coarse point count at which ``observed_total`` confidence saturates.
OBSERVED_TOTAL_SATURATION = 50.0

#: Expected-presence hypotheses (see the module docstring for precedence).
PRESENCE_BELLY_WITH_TOP = 0.9
PRESENCE_BELLY_NO_TOP = 0.6
PRESENCE_TOP = 0.9
PRESENCE_ENDS = 0.8
PRESENCE_SIDES = 0.75
#: Expected-confidence for BELLY, cross-section inference on or off.
CONFIDENCE_BELLY_WITH_TOP = 0.7
CONFIDENCE_BELLY_NO_TOP = 0.4

#: Sector label -> (Y, Z) components of the sector's outward bisector.
_SECTOR_YZ = {
    "yp": (1.0, 0.0),
    "yp_zp": (1.0, 1.0),
    "zp": (0.0, 1.0),
    "yn_zp": (-1.0, 1.0),
    "yn": (-1.0, 0.0),
    "yn_zn": (-1.0, -1.0),
    "zn": (0.0, -1.0),
    "yp_zn": (1.0, -1.0),
}
#: Sector label -> side role (before the band prefix is applied).
_SECTOR_ROLE = {
    "zp": "TOP",
    "zn": "BELLY",
    "yp": "RIGHT",
    "yn": "LEFT",
    "yp_zp": "SIDE_TOP",
    "yn_zp": "SIDE_TOP",
    "yn_zn": "SIDE_BOTTOM",
    "yp_zn": "SIDE_BOTTOM",
}
_ROLE_FAMILIES = ("TOP", "BELLY", "LEFT", "RIGHT", "SIDE_TOP", "SIDE_BOTTOM")
_BAND_PREFIXES = ("NOSE_", "TAIL_", "BODY_")
_FUSELAGE_ID_RE = re.compile(r"^fus_x(?P<band>\d+)_(?P<sector>[a-z_]+)$")

_IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_X_POS = (1.0, 0.0, 0.0)
_X_NEG = (-1.0, 0.0, 0.0)


# --------------------------------------------------------------------------- #
# small geometry / validation helpers
# --------------------------------------------------------------------------- #
def _vec3(value, name: str) -> tuple[float, float, float]:
    """Coerce a length-3 finite sequence to a plain float tuple."""
    out = tuple(float(v) for v in value)
    if len(out) != 3:
        raise ValueError(f"{name} must have 3 components")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} must be finite")
    return out  # type: ignore[return-value]


def _unit(value) -> tuple[float, float, float]:
    """Return ``value`` normalised to unit length."""
    x, y, z = (float(v) for v in value)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= _LABEL_EPS:
        raise ValueError("direction must be non-zero")
    return (x / norm, y / norm, z / norm)


def _direction_label(vec) -> str:
    """Compact signed label of a unit direction, e.g. ``"+z"`` or ``"-x+y"``."""
    parts = []
    for name, value in zip(("x", "y", "z"), vec):
        if abs(float(value)) <= _LABEL_EPS:
            continue
        parts.append(("+" if float(value) > 0.0 else "-") + name)
    if not parts:
        raise ValueError("direction label needs at least one component")
    return "".join(parts)


def _as_points(points_xyz, name: str) -> np.ndarray:
    """Flatten points to ``(N, 3)`` float64, rejecting bad shapes/non-finite."""
    arr = np.asarray(points_xyz, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.shape[-1:] != (3,):
        raise ValueError(f"{name} must have a trailing dimension of 3")
    flat = arr.reshape(-1, 3)
    if not np.all(np.isfinite(flat)):
        raise ValueError(f"{name} must be finite")
    return flat


def _count(value, name: str) -> int:
    """Coerce a non-negative integer count."""
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be >= 0")
    return out


def _unit_interval(value, name: str) -> float:
    """Coerce a value that must lie in ``[0, 1]``."""
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return out


def _validate_axes(axes) -> tuple[tuple[float, float, float], ...]:
    """Check that three world axes are orthonormal and right-handed."""
    rows = tuple(_vec3(axis, f"axes[{i}]") for i, axis in enumerate(axes))
    if len(rows) != 3:
        raise ValueError("axes must contain exactly 3 vectors")
    matrix = np.asarray(rows, dtype=np.float64)
    gram = matrix @ matrix.T
    if not np.allclose(gram, np.eye(3), atol=_AXIS_TOL):
        raise ValueError("axes must be orthonormal")
    if float(np.linalg.det(matrix)) <= 0.0:
        raise ValueError("axes must be right-handed")
    return rows


# --------------------------------------------------------------------------- #
# region id -> role
# --------------------------------------------------------------------------- #
def _parse_region_id(region_id: str) -> tuple[int, str]:
    """Split ``fus_x<band>_<sector>`` into ``(band, sector)``."""
    match = _FUSELAGE_ID_RE.match(str(region_id))
    if match is None:
        raise ValueError(f"not a fuselage region id: {region_id!r}")
    band = int(match.group("band"))
    sector = match.group("sector")
    if sector not in _SECTOR_YZ:
        raise ValueError(f"unknown azimuth sector {sector!r} in {region_id!r}")
    if band < 0 or band >= X_BANDS:
        raise ValueError(f"band {band} out of range [0, {X_BANDS}) in {region_id!r}")
    return band, sector


def region_role(region_id: str) -> str:
    """Full role name of a fuselage region id (see the module docstring)."""
    band, sector = _parse_region_id(region_id)
    if band == 0:
        prefix = "NOSE_"
    elif band == X_BANDS - 1:
        prefix = "TAIL_"
    else:
        prefix = "BODY_"
    return prefix + _SECTOR_ROLE[sector]


def role_family(role: str) -> str:
    """Side role of a full role name, e.g. ``"TAIL_SIDE_TOP"`` -> ``"SIDE_TOP"``."""
    text = str(role)
    if text in _ROLE_FAMILIES:
        return text
    for prefix in _BAND_PREFIXES:
        if text.startswith(prefix):
            family = text[len(prefix):]
            if family in _ROLE_FAMILIES:
                return family
            break
    raise ValueError(f"unknown region role {role!r}")


def _probe_directions(band: int, sector: str) -> tuple[tuple[float, float, float], ...]:
    """Outward probe fan for one region: 2 to 4 unit directions.

    The first direction is the sector's outward bisector.  Bands 0 and 5 (the
    end caps) add the axial outward direction; middle bands add two 45 degree
    axial tilts instead, because a curved shell in the middle of the body is
    not exactly axis-aligned and a pure axial ray would only graze the
    neighbouring band.
    """
    base = _unit((0.0, _SECTOR_YZ[sector][0], _SECTOR_YZ[sector][1]))
    if band == 0:
        extra = (_X_NEG,)
    elif band == X_BANDS - 1:
        extra = (_X_POS,)
    else:
        extra = (
            _unit((base[0] + _X_POS[0], base[1], base[2])),
            _unit((base[0] + _X_NEG[0], base[1], base[2])),
        )
    return (base,) + extra


# --------------------------------------------------------------------------- #
# object frame
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ObjectFrame:
    """A right-handed object frame estimated from observed points only.

    ``origin`` is the world point at the centre of the local bounding box, so
    the frame's own ``extent`` is symmetric about it: local coordinates lie in
    ``[-extent/2, +extent/2]`` on every axis.
    """

    origin: tuple[float, float, float]
    axes: tuple[tuple[float, float, float], ...]
    extent: tuple[float, float, float]
    source: str
    confidence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", _vec3(self.origin, "origin"))
        object.__setattr__(self, "axes", _validate_axes(self.axes))
        extent = _vec3(self.extent, "extent")
        if any(value < 0.0 for value in extent):
            raise ValueError("extent must be non-negative")
        object.__setattr__(self, "extent", extent)
        if self.source not in ("pca", "world_fallback"):
            raise ValueError(f"unknown frame source {self.source!r}")
        object.__setattr__(self, "confidence", _unit_interval(self.confidence, "confidence"))

    @property
    def world_aligned(self) -> bool:
        """Whether the axes are the world axes within ``1e-6``."""
        for row, identity in zip(self.axes, _IDENTITY):
            for value, expected in zip(row, identity):
                if abs(value - expected) > _AXIS_TOL:
                    return False
        return True

    def as_dict(self) -> dict:
        """JSON-safe description of the frame."""
        return {
            "origin": list(self.origin),
            "axes": [list(axis) for axis in self.axes],
            "extent": list(self.extent),
            "source": self.source,
            "confidence": self.confidence,
            "world_aligned": self.world_aligned,
        }


def estimate_object_frame(
    points_xyz,
    *,
    min_points: int = 50,
    min_pca_ratio: float = 1.15,
) -> ObjectFrame:
    """Fit a PCA object frame, or fall back to a world-aligned frame.

    The frame is accepted only when there are at least ``max(3, min_points)``
    points, the second eigenvalue is above an absolute floor (a collinear cloud
    has no defined second axis even though its ratio is formally infinite), and
    ``largest / second`` is at least ``min_pca_ratio``.  Otherwise the returned
    frame is the world axes at the observed bounding-box centre with
    ``source="world_fallback"`` and ``confidence=0.0``; no rotation is guessed.

    An accepted frame's confidence is ``clip(1 - second / largest, 0, 1)``.
    """
    pts = _as_points(points_xyz, "points_xyz")
    if pts.shape[0] == 0:
        raise ValueError("points_xyz must contain at least one point")
    ratio_floor = float(min_pca_ratio)
    if not math.isfinite(ratio_floor) or ratio_floor < 1.0:
        raise ValueError("min_pca_ratio must be finite and >= 1.0")

    bbox_lo = pts.min(axis=0)
    bbox_hi = pts.max(axis=0)
    fallback = ObjectFrame(
        origin=tuple(float(v) for v in 0.5 * (bbox_lo + bbox_hi)),
        axes=_IDENTITY,
        extent=tuple(float(v) for v in (bbox_hi - bbox_lo)),
        source="world_fallback",
        confidence=0.0,
    )
    if pts.shape[0] < max(3, int(min_points)):
        return fallback

    mean = pts.mean(axis=0)
    centred = pts - mean
    covariance = centred.T @ centred / float(pts.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)  # ascending
    order = (2, 1, 0)
    largest = float(eigenvalues[order[0]])
    second = float(eigenvalues[order[1]])
    if second <= _EIGENVALUE_EPS:
        return fallback
    ratio = largest / second
    if ratio < ratio_floor:
        return fallback

    rows: list[np.ndarray] = []
    for axis_index in order[:2]:
        axis = np.array(eigenvectors[:, axis_index], dtype=np.float64)
        largest_component = int(np.argmax(np.abs(axis)))
        if axis[largest_component] < 0.0:
            axis = -axis
        rows.append(axis / float(np.linalg.norm(axis)))
    third = np.cross(rows[0], rows[1])
    third = third / float(np.linalg.norm(third))
    axes = (rows[0], rows[1], third)

    rotation = np.asarray(axes, dtype=np.float64)
    local = centred @ rotation.T
    local_lo = local.min(axis=0)
    local_hi = local.max(axis=0)
    centre_local = 0.5 * (local_lo + local_hi)
    origin = mean + centre_local @ rotation
    extent = local_hi - local_lo
    confidence = float(np.clip(1.0 - 1.0 / ratio, 0.0, 1.0))
    return ObjectFrame(
        origin=tuple(float(v) for v in origin),
        axes=tuple(tuple(float(v) for v in axis) for axis in axes),
        extent=tuple(float(v) for v in extent),
        source="pca",
        confidence=confidence,
    )


# --------------------------------------------------------------------------- #
# region table
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RegionRow:
    """One coarse-to-fine table row for a single fuselage region.

    ``observed_surface_count`` / ``observed_surface_fraction`` describe coarse
    observations; ``fine_surface_count`` / ``fine_support_ratio`` describe the
    optional fine map.  ``expected_presence`` / ``expected_confidence`` /
    ``evidence_source`` are the structural hypothesis, never surface evidence.
    """

    region_id: str
    bounds_lo: tuple[float, float, float]
    bounds_hi: tuple[float, float, float]
    center: tuple[float, float, float]
    role: str
    observed_surface_count: int
    observed_surface_fraction: float
    fine_surface_count: int
    fine_support_ratio: float
    status: str
    expected_presence: float
    expected_confidence: float
    evidence_source: str
    visible_from: tuple[str, ...]
    rejected_candidate_count: int = 0
    feasible_candidate_count: int = 0
    revisit_count: int = 0
    last_visited_map_version: int | None = None
    blocked_reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", str(self.region_id))
        object.__setattr__(self, "bounds_lo", _vec3(self.bounds_lo, "bounds_lo"))
        object.__setattr__(self, "bounds_hi", _vec3(self.bounds_hi, "bounds_hi"))
        object.__setattr__(self, "center", _vec3(self.center, "center"))
        object.__setattr__(self, "role", str(self.role))
        object.__setattr__(
            self, "observed_surface_count", _count(self.observed_surface_count, "observed_surface_count")
        )
        object.__setattr__(
            self,
            "observed_surface_fraction",
            _unit_interval(self.observed_surface_fraction, "observed_surface_fraction"),
        )
        object.__setattr__(self, "fine_surface_count", _count(self.fine_surface_count, "fine_surface_count"))
        object.__setattr__(self, "fine_support_ratio", _unit_interval(self.fine_support_ratio, "fine_support_ratio"))
        if self.status not in STATUSES:
            raise ValueError(f"unknown region status {self.status!r}")
        object.__setattr__(self, "expected_presence", _unit_interval(self.expected_presence, "expected_presence"))
        object.__setattr__(
            self, "expected_confidence", _unit_interval(self.expected_confidence, "expected_confidence")
        )
        if self.evidence_source not in ("coarse_observation", "structural_hypothesis", "none"):
            raise ValueError(f"unknown evidence_source {self.evidence_source!r}")
        object.__setattr__(self, "visible_from", tuple(str(label) for label in self.visible_from))
        object.__setattr__(
            self, "rejected_candidate_count", _count(self.rejected_candidate_count, "rejected_candidate_count")
        )
        object.__setattr__(
            self, "feasible_candidate_count", _count(self.feasible_candidate_count, "feasible_candidate_count")
        )
        object.__setattr__(self, "revisit_count", _count(self.revisit_count, "revisit_count"))
        if self.last_visited_map_version is not None:
            object.__setattr__(
                self,
                "last_visited_map_version",
                _count(self.last_visited_map_version, "last_visited_map_version"),
            )
        if self.blocked_reason is not None:
            object.__setattr__(self, "blocked_reason", str(self.blocked_reason))

    def as_dict(self) -> dict:
        """JSON-safe description of the row."""
        return {
            "region_id": self.region_id,
            "bounds_lo": list(self.bounds_lo),
            "bounds_hi": list(self.bounds_hi),
            "center": list(self.center),
            "role": self.role,
            "observed_surface_count": self.observed_surface_count,
            "observed_surface_fraction": self.observed_surface_fraction,
            "fine_surface_count": self.fine_surface_count,
            "fine_support_ratio": self.fine_support_ratio,
            "status": self.status,
            "expected_presence": self.expected_presence,
            "expected_confidence": self.expected_confidence,
            "evidence_source": self.evidence_source,
            "visible_from": list(self.visible_from),
            "rejected_candidate_count": self.rejected_candidate_count,
            "feasible_candidate_count": self.feasible_candidate_count,
            "revisit_count": self.revisit_count,
            "last_visited_map_version": self.last_visited_map_version,
            "blocked_reason": self.blocked_reason,
        }


def _expected_presence(family: str, band: int, *, top_observed: bool) -> float:
    """Structural expected presence; see the precedence in the docstring."""
    if family == "BELLY":
        return PRESENCE_BELLY_WITH_TOP if top_observed else PRESENCE_BELLY_NO_TOP
    if family == "TOP":
        return PRESENCE_TOP
    if band == 0 or band == X_BANDS - 1:
        return PRESENCE_ENDS
    return PRESENCE_SIDES


def _expected_confidence(
    family: str,
    expected_presence: float,
    observed_total: int,
    *,
    top_observed: bool,
) -> float:
    """Structural expected confidence; BELLY is the cross-section special case."""
    if family == "BELLY":
        return CONFIDENCE_BELLY_WITH_TOP if top_observed else CONFIDENCE_BELLY_NO_TOP
    saturation = min(1.0, float(observed_total) / OBSERVED_TOTAL_SATURATION)
    return 0.5 * float(expected_presence) + 0.5 * saturation


def _status_for(count: int, fine_support_ratio: float, observed: bool) -> str:
    """Status from coarse count and fine support ratio (no GT involved)."""
    if not observed:
        return STATUS_UNOBSERVED
    if fine_support_ratio < FINE_SUPPORT_NEEDS_SCAN:
        return STATUS_COARSE_OBSERVED
    if fine_support_ratio < FINE_SUPPORT_WELL:
        return STATUS_NEEDS_FINE_SCAN
    if count >= MIN_WELL_POINTS:
        return STATUS_WELL_RECONSTRUCTED
    return STATUS_NEEDS_FINE_SCAN


def _padded_bounds(points: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Observed bounding box, padded so a flat point set still freezes."""
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    pad = np.where((hi - lo) < _MIN_EXTENT_M, _MIN_EXTENT_M, 0.0)
    return (
        tuple(float(v) for v in (lo - 0.5 * pad)),
        tuple(float(v) for v in (hi + 0.5 * pad)),
    )


def build_region_rows(
    surface_points_xyz,
    *,
    fine_points_xyz=None,
    region_ids=None,
    grid: RegionGrid | None = None,
    min_observed: int = 1,
) -> tuple[RegionRow, ...]:
    """Build the coarse-to-fine table from observed coarse surface points.

    ``grid`` freezes the region partition.  When it is ``None`` a fresh
    :class:`FuselageRegionGrid` is frozen from the observed bounding box;
    otherwise the passed grid must already be frozen and is reused as-is.  A
    degenerate (flat) bounding box is padded by ``1e-6 m`` so freezing cannot
    fail on an axis with zero extent.

    ``region_ids`` optionally selects and orders the emitted rows (a subset of
    the frozen grid, no duplicates); the default is every region in grid order.

    ``min_observed`` is the coarse count a region needs before it counts as
    observed for the status/evidence decision; the raw count is always
    reported.  Fewer than ten observed points cannot define a grid, so the
    result is empty.
    """
    pts = _as_points(surface_points_xyz, "surface_points_xyz")
    fine_pts = None if fine_points_xyz is None else _as_points(fine_points_xyz, "fine_points_xyz")
    threshold = int(min_observed)
    if threshold < 0:
        raise ValueError("min_observed must be >= 0")
    if pts.shape[0] < _MIN_BUILD_POINTS:
        return ()

    if grid is None:
        frozen: RegionGrid = FuselageRegionGrid()
        frozen.freeze(*_padded_bounds(pts))
    else:
        if not grid.frozen:
            raise ValueError("grid must be frozen before build_region_rows()")
        frozen = grid

    all_ids = tuple(frozen.region_ids())
    if region_ids is None:
        wanted = None
    else:
        wanted = tuple(str(region_id) for region_id in region_ids)
        for region_id in wanted:
            region_role(region_id)  # reject unknown ids before touching the grid
        if len(set(wanted)) != len(wanted):
            raise ValueError("region_ids must not contain duplicates")
    if wanted is None:
        selected = list(range(len(all_ids)))
    else:
        position = {region_id: index for index, region_id in enumerate(all_ids)}
        missing = [region_id for region_id in wanted if region_id not in position]
        if missing:
            raise ValueError(f"region id(s) not in the frozen grid: {missing!r}")
        selected = [position[region_id] for region_id in wanted]

    counts = np.bincount(
        np.asarray(frozen.assign(pts), dtype=np.int64).reshape(-1), minlength=len(all_ids)
    )
    if fine_pts is None or fine_pts.shape[0] == 0:
        fine_counts = np.zeros(len(all_ids), dtype=np.int64)
    else:
        fine_counts = np.bincount(
            np.asarray(frozen.assign(fine_pts), dtype=np.int64).reshape(-1),
            minlength=len(all_ids),
        )

    roles = tuple(region_role(region_id) for region_id in all_ids)
    families = tuple(role_family(role) for role in roles)
    observed_needed = max(1, threshold)
    top_observed = any(
        family == "TOP" and int(counts[index]) >= observed_needed for index, family in enumerate(families)
    )
    observed_total = int(counts.sum())
    densest = int(counts.max()) if counts.size else 0

    rows: list[RegionRow] = []
    for index in selected:
        region_id = all_ids[index]
        band, sector = _parse_region_id(region_id)
        role = roles[index]
        family = families[index]
        count = int(counts[index])
        fine_count = int(fine_counts[index])
        observed = count >= observed_needed
        fraction = float(count) / float(densest) if densest > 0 else 0.0
        fine_ratio = min(1.0, float(fine_count) / float(max(1, count)))
        bounds_lo, bounds_hi = frozen.bounds(index)
        presence = _expected_presence(family, band, top_observed=top_observed)
        confidence = _expected_confidence(
            family, presence, observed_total, top_observed=top_observed
        )
        if observed:
            evidence_source = "coarse_observation"
        elif presence >= 0.5:
            evidence_source = "structural_hypothesis"
        else:
            evidence_source = "none"
        rows.append(
            RegionRow(
                region_id=region_id,
                bounds_lo=tuple(float(v) for v in bounds_lo),
                bounds_hi=tuple(float(v) for v in bounds_hi),
                center=tuple(0.5 * (float(a) + float(b)) for a, b in zip(bounds_lo, bounds_hi)),
                role=role,
                observed_surface_count=count,
                observed_surface_fraction=fraction,
                fine_surface_count=fine_count,
                fine_support_ratio=fine_ratio,
                status=_status_for(count, fine_ratio, observed),
                expected_presence=presence,
                expected_confidence=confidence,
                evidence_source=evidence_source,
                visible_from=tuple(_direction_label(vec) for vec in _probe_directions(band, sector)),
            )
        )
    return tuple(rows)


# --------------------------------------------------------------------------- #
# probe specs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RegionProbe:
    """Where to probe a region that the coarse table cannot yet vouch for."""

    region_id: str
    point_world: tuple[float, float, float]
    directions: tuple[tuple[float, float, float], ...]
    priority: float
    role: str
    expected_presence: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", str(self.region_id))
        object.__setattr__(self, "point_world", _vec3(self.point_world, "point_world"))
        directions = tuple(_vec3(vec, "directions") for vec in self.directions)
        if not 2 <= len(directions) <= 4:
            raise ValueError("directions must hold 2 to 4 vectors")
        for vec in directions:
            if abs(math.sqrt(sum(v * v for v in vec)) - 1.0) > _AXIS_TOL:
                raise ValueError("directions must be unit vectors")
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "priority", float(self.priority))
        object.__setattr__(self, "role", str(self.role))
        object.__setattr__(self, "expected_presence", _unit_interval(self.expected_presence, "expected_presence"))

    def as_dict(self) -> dict:
        """JSON-safe description of the probe."""
        return {
            "region_id": self.region_id,
            "point_world": list(self.point_world),
            "directions": [list(vec) for vec in self.directions],
            "priority": self.priority,
            "role": self.role,
            "expected_presence": self.expected_presence,
        }


def region_probe_specs(
    rows,
    *,
    max_regions: int = 10,
    min_expected: float = 0.4,
    include_roles=None,
) -> tuple[RegionProbe, ...]:
    """Pick the regions worth probing next, highest priority first.

    A row is selected when it is not ``WELL_RECONSTRUCTED``, its
    ``expected_presence`` reaches ``min_expected``, and it is either completely
    unobserved or has ``fine_support_ratio < 0.6``.  ``include_roles`` keeps
    only rows whose full role (``"NOSE_TOP"``) or role family (``"TOP"``,
    ``"SIDE_BOTTOM"``) is listed.

    ``priority = 1.6*presence + 0.8*(count == 0) + 0.4*(1 - fine_ratio) +
    0.2*(family in {TOP, BELLY})``.  Ordering is deterministic:
    ``(-priority, region_id)``, truncated to ``max_regions``.

    The probe point is the frozen region centre -- a table coordinate, not a
    fitted surface point -- so a later stage may replace it with the nearest
    observed surface point.  Feasibility is not consulted here: blocked rows
    are still emitted, and the stage that owns blocking filters them.
    """
    cap = int(max_regions)
    if cap < 0:
        raise ValueError("max_regions must be >= 0")
    floor = float(min_expected)
    # A full role matches itself only; a bare family name matches every band.
    wanted: set[str] | None = None if include_roles is None else {str(item) for item in include_roles}

    specs: list[RegionProbe] = []
    for row in rows:
        if row.status == STATUS_WELL_RECONSTRUCTED:
            continue
        if float(row.expected_presence) < floor:
            continue
        unobserved = row.observed_surface_count == 0
        if not (unobserved or row.fine_support_ratio < FINE_SUPPORT_NEEDS_SCAN):
            continue
        family = role_family(row.role)
        if wanted is not None and row.role not in wanted and family not in wanted:
            continue
        priority = (
            1.6 * float(row.expected_presence)
            + 0.8 * (1.0 if unobserved else 0.0)
            + 0.4 * (1.0 - float(row.fine_support_ratio))
            + (0.2 if family in ("TOP", "BELLY") else 0.0)
        )
        band, sector = _parse_region_id(row.region_id)
        specs.append(
            RegionProbe(
                region_id=row.region_id,
                point_world=row.center,
                directions=_probe_directions(band, sector),
                priority=priority,
                role=row.role,
                expected_presence=row.expected_presence,
            )
        )
    specs.sort(key=lambda probe: (-probe.priority, probe.region_id))
    return tuple(specs[:cap])


# --------------------------------------------------------------------------- #
# stage transition
# --------------------------------------------------------------------------- #
def coarse_ready(
    rows,
    *,
    coarse_captures: int,
    azimuth_sectors_seen: int,
    min_captures: int = 6,
    min_sectors: int = 4,
) -> tuple[bool, tuple[str, ...]]:
    """Whether the coarse stage may hand over to the fine stage.

    Ready means: at least ``min_captures`` coarse captures, at least
    ``min_sectors`` distinct azimuth sectors seen, and the belly is not left a
    pure guess -- if any region in the ``zp`` (TOP) sector has been observed
    while every BELLY region is unobserved and structurally expected
    (``>= 0.7``), the coarse stage is not ready.

    This is a **stage transition, not completion**: no fixed action set ends
    the scan here, and a ready coarse model says nothing about reconstruction
    quality.  Reasons are stable strings (``insufficient_coarse_captures:<n>/<min>``,
    ``insufficient_azimuth_coverage:<n>/<min>``,
    ``belly_unobserved_while_top_observed``); ready returns ``(True, ())``.
    """
    reasons: list[str] = []
    captures = int(coarse_captures)
    sectors = int(azimuth_sectors_seen)
    if captures < int(min_captures):
        reasons.append(f"insufficient_coarse_captures:{captures}/{int(min_captures)}")
    if sectors < int(min_sectors):
        reasons.append(f"insufficient_azimuth_coverage:{sectors}/{int(min_sectors)}")

    top_observed = False
    belly_seen = False
    belly_expected = 0.0
    for row in rows:
        family = role_family(row.role)
        if family == "TOP" and row.observed_surface_count > 0:
            top_observed = True
        elif family == "BELLY":
            if row.observed_surface_count > 0:
                belly_seen = True
            belly_expected = max(belly_expected, float(row.expected_presence))
    if top_observed and not belly_seen and belly_expected >= 0.7:
        reasons.append("belly_unobserved_while_top_observed")
    return (not reasons, tuple(reasons))


def coarse_model_summary(
    rows,
    frame: ObjectFrame,
    *,
    coarse_captures: int,
    azimuth_sectors_seen: int,
) -> dict:
    """JSON-safe summary of the coarse model for a snapshot or a policy prompt."""
    if not isinstance(frame, ObjectFrame):
        raise TypeError("frame must be an ObjectFrame")
    row_list = tuple(rows)

    bounds: dict | None = None
    extent = (0.0, 0.0, 0.0)
    if row_list:
        lo = np.asarray([row.bounds_lo for row in row_list], dtype=np.float64).min(axis=0)
        hi = np.asarray([row.bounds_hi for row in row_list], dtype=np.float64).max(axis=0)
        bounds = {"lo": [float(v) for v in lo], "hi": [float(v) for v in hi]}
        extent = tuple(float(v) for v in (hi - lo))

    by_status = {status: 0 for status in STATUSES}
    by_role: dict[str, int] = {}
    observed_regions = 0
    observed_points = 0
    for row in row_list:
        by_status[row.status] = by_status.get(row.status, 0) + 1
        by_role[row.role] = by_role.get(row.role, 0) + 1
        if row.observed_surface_count > 0:
            observed_regions += 1
        observed_points += int(row.observed_surface_count)

    ready, ready_reasons = coarse_ready(
        row_list,
        coarse_captures=coarse_captures,
        azimuth_sectors_seen=azimuth_sectors_seen,
    )
    return {
        "frame_version": FRAME_VERSION,
        "frame": {
            "source": frame.source,
            "confidence": frame.confidence,
            "origin": list(frame.origin),
            "axes": [list(axis) for axis in frame.axes],
            "extent": list(frame.extent),
            "world_aligned": frame.world_aligned,
        },
        "bounds": bounds,
        "extent": list(extent),
        "region_count": len(row_list),
        "observed_region_count": observed_regions,
        "observed_surface_points": observed_points,
        "counts_by_status": {status: int(by_status[status]) for status in sorted(by_status)},
        "counts_by_role": {role: int(by_role[role]) for role in sorted(by_role)},
        "coarse_captures": int(coarse_captures),
        "azimuth_sectors_seen": int(azimuth_sectors_seen),
        "ready": bool(ready),
        "ready_reasons": list(ready_reasons),
    }
