"""Completeness family for the M3-2 reconstruction-evidence layer.

The question this family answers is *"how well is this piece of surface
reconstructed?"* -- not *"is the reconstruction accurate?"* (that is
``reliability``) and not *"where else should we look?"* (that is
``exploration``).  Every value is derived from map state and recorded
observation history only: no ground truth, no mesh, no Isaac import.

Metrics (formula, unit)
-----------------------
Per patch, over the patch's currently-``SURFACE`` voxels:

``support_observations`` -- ``mean(obs_count)`` over the patch's voxels
    (:data:`agent_harness.evidence.contracts.UNIT_COUNT`).  The mean is a
    float even though the unit is a count; ``sample_count`` is the voxel count.
    It is the expected number of accepted observations behind one voxel of the
    patch, which is what "how much support does this surface have" means.
``direction_coverage`` -- ``popcount(OR(dirs bits)) / 26`` (:data:`UNIT_RATIO`).
    "View-angle diversity" in this project means *recorded observation-direction
    diversity*: the map stores, per voxel, a 26-bit mask of the discrete
    directions (voxel centre -> optical centre) it has been seen from.  OR-ing
    those masks over a patch and dividing by 26 gives the fraction of the 26
    bins that patch has ever been observed from.  It does **not** mean camera
    positions, and it does not weight each direction by reliability.
``sampling_adequacy`` -- two modes (:data:`UNIT_RATIO`):
    * with per-patch sample counts:
      ``clip(actual / (target_density_samples_per_m2 * area_m2), 0, 1)``,
      ``AVAILABLE``, inputs ``("sample_counts_by_patch",)``;
    * without them, the documented fallback is
      ``clip(mean_obs_count / target_observations, 0, 1)``, ``DEGRADED``,
      inputs ``("voxel_history.obs_count",)``.
    The fallback is not pixel density (the evidence layer never sees the raw
    depth samples); it is a voxel-observation proxy and is marked ``DEGRADED``
    so a report cannot mistake it for measured density.
``sample_density`` -- ``actual_samples / area_m2`` (:data:`UNIT_DENSITY`,
    i.e. samples per square metre).  ``UNAVAILABLE`` with reason
    ``sample_counts_unavailable`` when no per-patch counts were supplied --
    never defaulted to a made-up number.
``boundary_fraction`` -- ``boundary_voxels / voxels`` (:data:`UNIT_RATIO`),
    where a voxel is *boundary* when the number of its six face neighbours that
    are also ``SURFACE`` is below ``boundary_neighbour_threshold``.  Axis-shifted
    slices of a one-voxel-padded occupancy volume, so there is no per-voxel
    Python loop.  High values mean a thin/edge-like patch where both the
    reconstruction and its normals are less trustworthy.
``completeness_score`` -- ``w0*direction_coverage + w1*sampling_adequacy +
    w2*(1 - boundary_fraction)`` clipped to ``[0, 1]``, weights from
    :class:`CompletenessConfig` (default ``(0.4, 0.4, 0.2)``).  ``UNAVAILABLE``
    with ``components_unavailable:<name>`` when a component is unavailable -
    the score is never renormalised over a subset of its terms.

``area_m2`` is ``voxel_count * res**2`` over the patch's current surface
voxels; it equals ``PatchRecord.area_estimate_m2`` whenever the index and the
map agree (the normal case) and shares that field's "voxel-count based,
upper-ish estimate" caveat.

Scene aggregates
----------------
All aggregates are :class:`MetricValue` too:

``completeness_score`` / ``direction_coverage`` / ``boundary_fraction``
    surface-voxel-weighted means over the assessed patches
    (provenance ``aggregate.weighted.v1``).  ``DEGRADED`` when only a subset of
    the current surface voxels could be assessed.
``patch_count``
    number of patches in this snapshot (count).
``surface_voxel_count``
    number of ``SURFACE`` voxels in the live map (count).
``well_observed_patch_fraction`` / ``well_observed_patch_count``
    the explicit rule is: a patch is *well observed* when
    ``completeness_score`` is ``AVAILABLE`` and ``>= 0.6`` **and**
    ``support_observations`` is ``AVAILABLE`` and
    ``>= config.target_observations``.  The fraction's denominator is the
    number of patches assessed at this version (patches with at least one
    current surface voxel); when no patch can be assessed the fraction is
    ``UNAVAILABLE`` rather than a fabricated ``0.0``.
    The ``0.6`` lives in :data:`WELL_OBSERVED_SCORE_THRESHOLD` (a module
    constant, not a config field) so the rule is greppable and one place.

Provenance ids
--------------
Every metric uses an id from :data:`agent_harness.evidence.contracts.PROVENANCE`
except the four aggregates below, which the frozen contract table does not name.
They keep the required ``family.metric.vN`` shape, are exported as constants and
are listed here so a report can resolve them:

===============================  =========================================
constant                         id
===============================  =========================================
``PROVENANCE_PATCH_COUNT``        ``completeness.patch_count.v1``
``PROVENANCE_SURFACE_VOXELS``     ``completeness.surface_voxel_count.v1``
``PROVENANCE_WELL_OBSERVED``      ``completeness.well_observed_fraction.v1``
``PROVENANCE_WELL_OBSERVED_COUNT`` ``completeness.well_observed_count.v1``
===============================  =========================================

Unavailability
--------------
A metric that cannot be computed is ``UNAVAILABLE`` with a precise reason and
``value=None``; nothing is defaulted.  Reasons used here:

* ``no_surface_voxels`` -- the map (or the patch) has no ``SURFACE`` voxel.
* ``voxel_history_unavailable`` -- ``voxel_history`` is missing/empty, has no
  ``obs_count``, or ``obs_count`` does not have one entry per map voxel.
* ``sample_counts_unavailable`` -- ``sample_counts_by_patch`` was not supplied.
* ``components_unavailable:<metric>`` -- ``completeness_score`` lacks a term.

``CompletenessResult.unavailable`` lists the **bare metric keys** (no family
prefix) that were unavailable for every patch *and* for the aggregate where one
exists -- e.g. ``("sample_density",)``.  The caller namespaces them as
``completeness.<metric>`` when it writes
``ReconstructionEvidenceSnapshot.unavailable_metrics`` (the evidence builder
does exactly that with ``f"{family}.{item}"``), which matches
:func:`agent_harness.evidence.contracts.collect_unavailable` output for the
patch-level families.  The sibling exploration family uses the same convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from m2b.mapping import SURFACE

from .contracts import (
    UNIT_COUNT,
    UNIT_DENSITY,
    UNIT_RATIO,
    Availability,
    MetricValue,
    PROVENANCE,
    count_metric,
    ratio_metric,
)
from .patches import SurfacePatchIndex

#: Number of discrete observation directions recorded by ``VoxelMap.dirs``.
_N_DIRECTIONS = 26
#: All 26 direction bits (masks outside this range are truncated, defensively).
_DIRS_MASK = (1 << _N_DIRECTIONS) - 1
#: popcount lookup for the 16 low / 16 high bits of a direction mask.
_POP16 = np.array([bin(value).count("1") for value in range(1 << 16)], dtype=np.uint8)

#: Score at or above which a patch with enough support is "well observed".
WELL_OBSERVED_SCORE_THRESHOLD = 0.6

#: Aggregate provenance ids absent from ``contracts.PROVENANCE`` (see module docstring).
PROVENANCE_PATCH_COUNT = "completeness.patch_count.v1"
PROVENANCE_SURFACE_VOXELS = "completeness.surface_voxel_count.v1"
PROVENANCE_WELL_OBSERVED = "completeness.well_observed_fraction.v1"
PROVENANCE_WELL_OBSERVED_COUNT = "completeness.well_observed_count.v1"

#: Per-patch metric keys, in report order.
METRIC_NAMES: tuple[str, ...] = (
    "support_observations",
    "direction_coverage",
    "sampling_adequacy",
    "sample_density",
    "boundary_fraction",
    "completeness_score",
)

#: Unit every per-patch metric must carry, used by the invariant tests.
METRIC_UNITS: Mapping[str, str] = {
    "support_observations": UNIT_COUNT,
    "direction_coverage": UNIT_RATIO,
    "sampling_adequacy": UNIT_RATIO,
    "sample_density": UNIT_DENSITY,
    "boundary_fraction": UNIT_RATIO,
    "completeness_score": UNIT_RATIO,
}


@dataclass(frozen=True)
class CompletenessConfig:
    """Thresholds and weights of the completeness family.

    ``target_observations`` is the support a voxel should reach before it counts
    as observed enough; ``target_density_samples_per_m2`` is the pixel density a
    patch surface should reach; ``boundary_neighbour_threshold`` is the number of
    same-state face neighbours below which a voxel counts as boundary (0..6);
    ``weights`` are ``(direction, adequacy, boundary)`` and are used verbatim
    (they are not renormalised, so a non-normalised triple simply clips sooner).
    """

    target_observations: int = 3
    target_density_samples_per_m2: float = 2000.0
    boundary_neighbour_threshold: int = 4
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2)

    def __post_init__(self) -> None:
        if int(self.target_observations) < 1:
            raise ValueError("target_observations must be >= 1")
        density = float(self.target_density_samples_per_m2)
        if not np.isfinite(density) or density <= 0.0:
            raise ValueError("target_density_samples_per_m2 must be finite and > 0")
        threshold = int(self.boundary_neighbour_threshold)
        if threshold < 0 or threshold > 6:
            raise ValueError("boundary_neighbour_threshold must be in 0..6")
        weights = tuple(float(value) for value in self.weights)
        if len(weights) != 3:
            raise ValueError("weights must be a (direction, adequacy, boundary) triple")
        if any(not np.isfinite(value) or value < 0.0 for value in weights):
            raise ValueError("weights must be finite and >= 0")
        if sum(weights) <= 0.0:
            raise ValueError("weights must not all be zero")


@dataclass
class CompletenessResult:
    """Per-patch metrics plus scene aggregates for one ``map_version``.

    ``patches`` maps ``patch_id -> {metric_name: MetricValue}``; ``aggregates``
    holds the scene-level :class:`MetricValue` entries described in the module
    docstring; ``unavailable`` is a sorted tuple of bare metric keys unavailable
    everywhere (the caller prefixes them with ``completeness.``).
    """

    patches: dict[str, dict[str, MetricValue]]
    aggregates: dict[str, MetricValue]
    unavailable: tuple[str, ...]


def compute(
    *,
    target_map,
    patch_index: SurfacePatchIndex,
    voxel_history: Mapping[str, np.ndarray],
    sample_counts_by_patch: Mapping[str, int] | None = None,
    config: CompletenessConfig | None = None,
) -> CompletenessResult:
    """Compute the completeness family for ``target_map`` at this version.

    Parameters
    ----------
    target_map:
        The authoritative target ``VoxelMap`` (read-only here).  Must expose
        ``state`` / ``dirs`` / ``res`` / ``n`` / ``dims``.
    patch_index:
        A :class:`SurfacePatchIndex` built or updated for *this* map.  An empty
        index on a map that already has surface voxels raises ``ValueError``
        (that combination would silently report an empty scene).
    voxel_history:
        ``BeliefMap.voxel_history`` (or an equivalent mapping).  Only
        ``obs_count`` is read here; a missing/short array makes the
        observation-dependent metrics ``UNAVAILABLE`` instead of guessing.
    sample_counts_by_patch:
        Optional measured sample counts (raw depth pixels or points landed in
        each patch).  When present for a patch, ``sampling_adequacy`` and
        ``sample_density`` use them; when absent the documented degraded
        fallback applies.
    config:
        :class:`CompletenessConfig`; defaults are used when omitted.
    """
    cfg = CompletenessConfig() if config is None else config
    if not isinstance(cfg, CompletenessConfig):
        raise TypeError("config must be a CompletenessConfig")
    if not isinstance(patch_index, SurfacePatchIndex):
        raise TypeError("patch_index must be a SurfacePatchIndex")

    state, dirs, dims, res = _read_map(target_map)
    n_voxels = int(state.size)
    surface = state == SURFACE
    n_surface = int(np.count_nonzero(surface))

    ordinals = patch_index.voxel_patch_ordinals()
    if int(ordinals.size) != n_voxels:
        raise ValueError(
            f"patch index covers {int(ordinals.size)} voxels but the map has {n_voxels}; "
            "it was built for a different grid"
        )
    patch_ids = patch_index.patch_ids
    if n_surface > 0 and not patch_ids:
        raise ValueError(
            "patch index is empty but the map has surface voxels; "
            "call SurfacePatchIndex.update() for this map version first"
        )

    history_ok, obs_counts = _history_counts(voxel_history, n_voxels)
    counts_by_patch = _sample_counts(sample_counts_by_patch)
    boundary = _boundary_mask(state, dims, int(cfg.boundary_neighbour_threshold))

    weights = tuple(float(value) for value in cfg.weights)
    patches_out: dict[str, dict[str, MetricValue]] = {}
    #: (weight, direction_coverage, adequacy, boundary, score, well_observed)
    rows: list[tuple[int, float, float | None, float, float | None, bool | None]] = []

    for patch_id in patch_ids:
        flat = patch_index.flat_indices(patch_id)
        if flat.size:
            flat = flat[surface[flat]]
        count = int(flat.size)
        if count == 0:
            patches_out[patch_id] = {
                name: _unavailable_metric(name, "no_surface_voxels") for name in METRIC_NAMES
            }
            continue
        area = float(count) * res * res
        mean_obs = float(obs_counts[flat].mean()) if history_ok else None

        support = count_metric(
            "support_observations",
            mean_obs,
            PROVENANCE["support_observations"],
            sample_count=count,
            inputs=("voxel_history.obs_count",),
            reason="voxel_history_unavailable",
        )

        bits = int(np.bitwise_or.reduce(np.asarray(dirs[flat], dtype=np.uint32))) & _DIRS_MASK
        coverage = float(_popcount_mask(bits)) / float(_N_DIRECTIONS)
        direction = ratio_metric(
            "direction_coverage",
            coverage,
            PROVENANCE["direction_coverage"],
            sample_count=count,
            inputs=("target_map.dirs",),
        )

        actual_samples = counts_by_patch.get(patch_id)
        if actual_samples is not None:
            adequacy_value = _clip_unit(float(actual_samples) / (cfg.target_density_samples_per_m2 * area))
            adequacy = ratio_metric(
                "sampling_adequacy",
                adequacy_value,
                PROVENANCE["sampling_adequacy"],
                sample_count=count,
                inputs=("sample_counts_by_patch",),
            )
            density = MetricValue(
                name="sample_density",
                value=float(actual_samples) / area,
                unit=UNIT_DENSITY,
                valid_range=(0.0, None),
                availability=Availability.AVAILABLE,
                provenance=PROVENANCE["sample_density"],
                sample_count=count,
                inputs=("sample_counts_by_patch",),
            )
        elif mean_obs is not None:
            adequacy_value = _clip_unit(float(mean_obs) / float(cfg.target_observations))
            adequacy = ratio_metric(
                "sampling_adequacy",
                adequacy_value,
                PROVENANCE["sampling_adequacy"],
                sample_count=count,
                inputs=("voxel_history.obs_count",),
                degraded=True,
            )
            density = MetricValue(
                name="sample_density",
                value=None,
                unit=UNIT_DENSITY,
                valid_range=(0.0, None),
                availability=Availability.UNAVAILABLE,
                provenance=PROVENANCE["sample_density"],
                unavailable_reason="sample_counts_unavailable",
                sample_count=count,
            )
        else:
            adequacy_value = None
            adequacy = ratio_metric(
                "sampling_adequacy",
                None,
                PROVENANCE["sampling_adequacy"],
                sample_count=count,
                reason="voxel_history_unavailable",
            )
            density = MetricValue(
                name="sample_density",
                value=None,
                unit=UNIT_DENSITY,
                valid_range=(0.0, None),
                availability=Availability.UNAVAILABLE,
                provenance=PROVENANCE["sample_density"],
                unavailable_reason="sample_counts_unavailable",
                sample_count=count,
            )

        boundary_fraction = float(np.count_nonzero(boundary[flat])) / float(count)
        boundary_metric = ratio_metric(
            "boundary_fraction",
            boundary_fraction,
            PROVENANCE["boundary_fraction"],
            sample_count=count,
            inputs=("target_map.state",),
        )

        score_value: float | None = None
        if adequacy_value is None:
            score = ratio_metric(
                "completeness_score",
                None,
                PROVENANCE["completeness_score"],
                sample_count=count,
                reason="components_unavailable:sampling_adequacy",
            )
        else:
            score_value = _clip_unit(
                weights[0] * coverage
                + weights[1] * adequacy_value
                + weights[2] * (1.0 - boundary_fraction)
            )
            score = ratio_metric(
                "completeness_score",
                score_value,
                PROVENANCE["completeness_score"],
                sample_count=count,
                inputs=(
                    "completeness.direction_coverage",
                    "completeness.sampling_adequacy",
                    "completeness.boundary_fraction",
                ),
            )

        patches_out[patch_id] = {
            "support_observations": support,
            "direction_coverage": direction,
            "sampling_adequacy": adequacy,
            "sample_density": density,
            "boundary_fraction": boundary_metric,
            "completeness_score": score,
        }

        if score_value is None or mean_obs is None:
            well_observed: bool | None = None
        else:
            well_observed = (
                score_value >= WELL_OBSERVED_SCORE_THRESHOLD
                and mean_obs >= float(cfg.target_observations)
            )
        rows.append((count, coverage, adequacy_value, boundary_fraction, score_value, well_observed))

    aggregates = _aggregates(
        rows=rows,
        patch_count=len(patches_out),
        surface_voxel_count=n_surface,
        n_assessed=len(rows),
        cfg=cfg,
    )
    return CompletenessResult(
        patches=patches_out,
        aggregates=aggregates,
        unavailable=_unavailable_metrics(patches_out, aggregates),
    )


# --------------------------------------------------------------------- helpers
def _read_map(target_map) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], float]:
    """Validate and unpack the map arrays this family reads."""
    for name in ("state", "dirs", "res", "n", "dims"):
        if not hasattr(target_map, name):
            raise TypeError(f"target map is missing required attribute {name!r}")
    state = np.asarray(target_map.state)
    dirs = np.asarray(target_map.dirs)
    n = int(target_map.n)
    if state.shape != (n,) or dirs.shape != (n,):
        raise ValueError(f"target map state/dirs must be flat with shape ({n},)")
    dims_values = np.asarray(target_map.dims, dtype=np.int64).reshape(-1)
    if dims_values.shape != (3,):
        raise ValueError("target map dims must be a length-3 vector")
    dims = (int(dims_values[0]), int(dims_values[1]), int(dims_values[2]))
    if dims[0] * dims[1] * dims[2] != n or n <= 0:
        raise ValueError(f"target map dims {dims} do not multiply to n={n}")
    res = float(target_map.res)
    if not np.isfinite(res) or res <= 0.0:
        raise ValueError(f"target map res must be finite and > 0, got {res!r}")
    return state, dirs, dims, res


def _history_counts(
    voxel_history: Mapping[str, np.ndarray] | None,
    n_voxels: int,
) -> tuple[bool, np.ndarray | None]:
    """Extract a validated ``obs_count`` array, or report it unavailable.

    "Unavailable" covers a non-mapping, a missing key, a non-numeric array and
    any length other than ``n_voxels`` (which includes zero-length).  Non-finite
    or negative entries are clamped to ``0`` rather than poisoning the mean.
    """
    if not isinstance(voxel_history, Mapping):
        return False, None
    raw = voxel_history.get("obs_count")
    if raw is None:
        return False, None
    array = np.asarray(raw)
    if array.ndim != 1 or int(array.size) != int(n_voxels):
        return False, None
    if not np.issubdtype(array.dtype, np.number):
        return False, None
    values = np.asarray(array, dtype=np.float64).copy()
    values[~np.isfinite(values)] = 0.0
    np.clip(values, 0.0, None, out=values)
    return True, values


def _sample_counts(sample_counts_by_patch: Mapping[str, int] | None) -> dict[str, int]:
    """Normalise per-patch sample counts to non-negative ints."""
    if sample_counts_by_patch is None:
        return {}
    if not isinstance(sample_counts_by_patch, Mapping):
        raise TypeError("sample_counts_by_patch must be a mapping")
    counts: dict[str, int] = {}
    for key, value in dict(sample_counts_by_patch).items():
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"sample count for patch {key!r} is not an integer: {value!r}") from exc
        counts[str(key)] = max(number, 0)
    return counts


def _boundary_mask(state: np.ndarray, dims: Sequence[int], threshold: int) -> np.ndarray:
    """Flat boolean mask: ``SURFACE`` voxel with < ``threshold`` face neighbours.

    One-voxel padding makes the six axis-shifted additions cover the map border
    without index gymnastics; a voxel at the edge of the map therefore counts as
    boundary, which is the honest reading (the map does not know what is outside).
    """
    volume = (state == SURFACE).reshape(tuple(dims))
    padded = np.zeros((dims[0] + 2, dims[1] + 2, dims[2] + 2), dtype=np.uint8)
    padded[1:-1, 1:-1, 1:-1] = volume
    neighbours = np.zeros_like(volume, dtype=np.uint8)
    neighbours += padded[0:-2, 1:-1, 1:-1]
    neighbours += padded[2:, 1:-1, 1:-1]
    neighbours += padded[1:-1, 0:-2, 1:-1]
    neighbours += padded[1:-1, 2:, 1:-1]
    neighbours += padded[1:-1, 1:-1, 0:-2]
    neighbours += padded[1:-1, 1:-1, 2:]
    return np.logical_and(neighbours < np.uint8(threshold), volume).ravel()


def _popcount_mask(bits: int) -> int:
    """Number of set bits in a 26-bit direction mask."""
    value = int(bits) & _DIRS_MASK
    return int(_POP16[value & 0xFFFF]) + int(_POP16[(value >> 16) & 0xFFFF])


def _clip_unit(value: float) -> float:
    """Clamp a value into ``[0, 1]`` (also catches NaN to 0.0)."""
    number = float(value)
    if not np.isfinite(number):
        return 0.0
    return min(max(number, 0.0), 1.0)


def _unavailable_metric(name: str, reason: str) -> MetricValue:
    """All-unavailable placeholder for a patch with no current surface voxels."""
    unit = METRIC_UNITS[name]
    valid_range: tuple[float | None, float | None] = (0.0, 1.0) if unit == UNIT_RATIO else (0.0, None)
    return MetricValue(
        name=name,
        value=None,
        unit=unit,
        valid_range=valid_range,
        availability=Availability.UNAVAILABLE,
        provenance=PROVENANCE.get(name, PROVENANCE.get("aggregate", "")),
        unavailable_reason=reason,
    )


def _weighted_ratio(
    name: str,
    provenance: str,
    entries: Sequence[tuple[int, float | None]],
    *,
    total_weight: int,
) -> MetricValue:
    """Surface-voxel-weighted mean of a 0..1 quantity over assessed patches."""
    pairs = [(int(weight), float(value)) for weight, value in entries if value is not None and int(weight) > 0]
    if not pairs:
        return ratio_metric(name, None, provenance, reason="no_surface_voxels", sample_count=0)
    weight_sum = sum(weight for weight, _ in pairs)
    if weight_sum <= 0:
        return ratio_metric(name, None, provenance, reason="no_surface_voxels", sample_count=0)
    value = sum(weight * number for weight, number in pairs) / float(weight_sum)
    degraded = weight_sum < int(total_weight)
    return ratio_metric(
        name,
        value,
        provenance,
        sample_count=int(weight_sum),
        inputs=(f"patches.{name}",),
        degraded=degraded,
    )


def _aggregates(
    *,
    rows: Sequence[tuple[int, float, float | None, float, float | None, bool | None]],
    patch_count: int,
    surface_voxel_count: int,
    n_assessed: int,
    cfg: CompletenessConfig,
) -> dict[str, MetricValue]:
    """Scene-level metrics from the per-patch rows (see the module docstring)."""
    total_weight = int(sum(row[0] for row in rows))
    aggregates: dict[str, MetricValue] = {
        "completeness_score": _weighted_ratio(
            "completeness_score",
            PROVENANCE["aggregate"],
            [(row[0], row[4]) for row in rows],
            total_weight=total_weight,
        ),
        "direction_coverage": _weighted_ratio(
            "direction_coverage",
            PROVENANCE["aggregate"],
            [(row[0], row[1]) for row in rows],
            total_weight=total_weight,
        ),
        "boundary_fraction": _weighted_ratio(
            "boundary_fraction",
            PROVENANCE["aggregate"],
            [(row[0], row[3]) for row in rows],
            total_weight=total_weight,
        ),
        "patch_count": count_metric(
            "patch_count",
            float(patch_count),
            PROVENANCE_PATCH_COUNT,
            sample_count=patch_count,
            inputs=("patch_index.patch_ids",),
        ),
        "surface_voxel_count": count_metric(
            "surface_voxel_count",
            float(surface_voxel_count),
            PROVENANCE_SURFACE_VOXELS,
            sample_count=surface_voxel_count,
            inputs=("target_map.state",),
        ),
    }

    assessed = [row for row in rows if row[5] is not None]
    if assessed and n_assessed > 0:
        well = sum(1 for row in assessed if row[5])
        aggregates["well_observed_patch_count"] = count_metric(
            "well_observed_patch_count",
            float(well),
            PROVENANCE_WELL_OBSERVED_COUNT,
            sample_count=len(assessed),
            inputs=("patches.completeness_score", "patches.support_observations"),
        )
        aggregates["well_observed_patch_fraction"] = ratio_metric(
            "well_observed_patch_fraction",
            float(well) / float(n_assessed),
            PROVENANCE_WELL_OBSERVED,
            sample_count=n_assessed,
            inputs=("patches.completeness_score", "patches.support_observations"),
        )
    else:
        reason = "no_surface_voxels" if surface_voxel_count == 0 else "voxel_history_unavailable"
        aggregates["well_observed_patch_count"] = count_metric(
            "well_observed_patch_count", None, PROVENANCE_WELL_OBSERVED_COUNT, reason=reason
        )
        aggregates["well_observed_patch_fraction"] = ratio_metric(
            "well_observed_patch_fraction", None, PROVENANCE_WELL_OBSERVED, reason=reason
        )
    return aggregates


def _unavailable_metrics(
    patches: Mapping[str, Mapping[str, MetricValue]],
    aggregates: Mapping[str, MetricValue],
) -> tuple[str, ...]:
    """Bare metric keys unavailable for every patch and for the aggregate.

    Bare keys (not ``completeness.<metric>``) so the evidence builder can
    namespace them with its own family prefix, matching how the exploration
    family reports and how ``collect_unavailable`` names patch-level metrics.
    """
    out: list[str] = []
    for name in METRIC_NAMES:
        values = [metrics[name] for metrics in patches.values()]
        everywhere = all(metric.availability is Availability.UNAVAILABLE for metric in values) if values else True
        aggregate = aggregates.get(name)
        if everywhere and (aggregate is None or aggregate.availability is Availability.UNAVAILABLE):
            out.append(name)
    return tuple(sorted(out))


__all__ = [
    "CompletenessConfig",
    "CompletenessResult",
    "METRIC_NAMES",
    "METRIC_UNITS",
    "PROVENANCE_PATCH_COUNT",
    "PROVENANCE_SURFACE_VOXELS",
    "PROVENANCE_WELL_OBSERVED",
    "PROVENANCE_WELL_OBSERVED_COUNT",
    "WELL_OBSERVED_SCORE_THRESHOLD",
    "compute",
]
