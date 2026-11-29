"""Coarse-to-fine completion judgement: local quality, global structure, saturation.

Why this exists
---------------
:class:`agent_harness.completion_gate.CompletionGate` is a GT-calibrated gate
over *local* reconstruction evidence: completeness, undone surface fraction,
boundary ratio, well-observed patches, surface growth and the best feasible
candidate's predicted surface gain.  On a coarse-to-fine scan that is not
sufficient.  A scan can stop growing locally while an entire coarse region --
typically the belly -- was never observed, and a low local growth rate can be a
prediction artefact rather than saturation.

This module therefore keeps three judgements independent and only then
combines them:

``local``
    The calibrated local quality conditions, re-expressed as a
    :class:`GatePart`.  Threshold semantics are exactly those of
    ``completion_gate.py`` (``>=`` for minima, ``<=`` for maxima).
``structure``
    The global structure check over the coarse-to-fine region table: how much
    of the table is observed, unresolved high-confidence hypotheses, the
    BELLY-vs-TOP convention, and coarse-stage readiness.
``saturation``
    Exploration saturation: actual surface growth over a window plus the best
    feasible candidate's predicted share of the *remaining* surface.  Zero
    feasible candidates is a block, never saturation.

It is *not* a replacement for the calibrated local gate: the local numbers are
inherited from it, and this module never touches the robot.

Calibration provenance
----------------------
Inherited from ``configs/completion_gate_calibrated.json`` (offline Isaac GT
calibration, 36 rows, 0 false positives, gate version
``m5.completion_gate.1``): ``completeness_min`` (0.69), ``undone_surface_max``
(0.27), ``boundary_max`` (0.20), ``well_observed_min`` (0.55),
``min_decision_steps`` (12), ``growth_window`` (2), ``growth_max_voxels``
(150.0), ``max_surface_gain_fraction`` (0.10), ``max_recent_failures`` (2).

New engineering defaults, *not* fitted on ground truth:
``min_region_coverage`` (0.60), ``high_confidence_presence`` (0.60),
``max_unresolved_high_confidence`` (0), ``saturation_growth_floor`` (40.0).
They encode the coarse-to-fine policy: the region table must be mostly
observed, every high-confidence hypothesis must be resolved, and growth must
fall below a hard floor instead of merely being "not large".

Ground truth is never read here: the inputs are evidence mappings and a region
table.  GT enters only offline evaluation scripts.

Verdict precedence (deterministic)
----------------------------------
``STOP_BUDGET`` > ``UNCERTAIN`` > ``BLOCKED``/``INCOMPLETE`` > ``COMPLETE``.
Only three PASS parts may produce ``COMPLETE`` with ``allowed=True``.  Budget
exhaustion and missing evidence are never completion; an unresolved structure
with no feasible candidate is ``BLOCKED``, not complete.

Unavailable is never a pass
---------------------------
A required local metric must be present and finite.  ``availability ==
"unavailable"``, a ``None`` value and a missing key are all ``UNKNOWN`` -- zero
is never substituted.  Likewise an unavailable growth/gain signal is
``UNKNOWN``, and a single ``UNKNOWN`` part makes the combined verdict
``UNCERTAIN``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

__all__ = [
    "COMPLETION_VERSION",
    "PART_PASS",
    "PART_FAIL",
    "PART_UNKNOWN",
    "VERDICT_COMPLETE",
    "VERDICT_INCOMPLETE",
    "VERDICT_BLOCKED",
    "VERDICT_UNCERTAIN",
    "VERDICT_STOP_BUDGET",
    "REGION_STATUSES",
    "CompletionConfig",
    "GatePart",
    "CompletionVerdict",
    "evaluate_local_quality",
    "evaluate_global_structure",
    "evaluate_exploration_saturation",
    "combine_parts",
    "evaluate_completion",
]

COMPLETION_VERSION = "m5.coarse_to_fine.completion.1"

PART_PASS = "PASS"
PART_FAIL = "FAIL"
PART_UNKNOWN = "UNKNOWN"

VERDICT_COMPLETE = "COMPLETE"
VERDICT_INCOMPLETE = "INCOMPLETE"
VERDICT_BLOCKED = "BLOCKED"
VERDICT_UNCERTAIN = "UNCERTAIN"
VERDICT_STOP_BUDGET = "STOP_BUDGET"

PART_STATUSES: tuple[str, ...] = (PART_PASS, PART_FAIL, PART_UNKNOWN)
VERDICT_STATUSES: tuple[str, ...] = (
    VERDICT_COMPLETE,
    VERDICT_INCOMPLETE,
    VERDICT_BLOCKED,
    VERDICT_UNCERTAIN,
    VERDICT_STOP_BUDGET,
)

#: Region-table status vocabulary (see the coarse-to-fine region table).
REGION_STATUSES: tuple[str, ...] = (
    "UNOBSERVED",
    "COARSE_OBSERVED",
    "NEEDS_FINE_SCAN",
    "WELL_RECONSTRUCTED",
    "BLOCKED",
    "UNCERTAIN",
)
_UNRESOLVED_REGION_STATUSES = frozenset({"UNOBSERVED", "BLOCKED", "UNCERTAIN"})

_REQUIRED_LOCAL_METRICS: tuple[str, ...] = (
    "completeness_score",
    "undone_surface_fraction",
    "boundary_fraction",
    "well_observed_patch_fraction",
    "surface_voxel_count",
)


@dataclass(frozen=True)
class CompletionConfig:
    """Thresholds for the three independent judgements.

    Inherited from ``configs/completion_gate_calibrated.json`` (offline GT
    calibration): ``completeness_min``, ``undone_surface_max``,
    ``boundary_max``, ``well_observed_min``, ``min_decision_steps``,
    ``growth_window``, ``growth_max_voxels``, ``max_surface_gain_fraction``,
    ``max_recent_failures``.

    New engineering defaults, never fitted on GT: ``min_region_coverage``,
    ``high_confidence_presence``, ``max_unresolved_high_confidence``,
    ``saturation_growth_floor``.

    Ground truth is not read by this module; these are run-time thresholds.
    """

    # -- inherited from the calibrated local gate ---------------------------
    completeness_min: float = 0.69
    undone_surface_max: float = 0.27
    boundary_max: float = 0.20
    well_observed_min: float = 0.55
    min_decision_steps: int = 12
    growth_window: int = 2
    growth_max_voxels: float = 150.0
    max_surface_gain_fraction: float = 0.10
    max_recent_failures: int = 2
    # -- new engineering defaults (coarse-to-fine policy) -------------------
    min_region_coverage: float = 0.60
    high_confidence_presence: float = 0.60
    max_unresolved_high_confidence: int = 0
    saturation_growth_floor: float = 40.0

    def __post_init__(self) -> None:
        for name in (
            "completeness_min",
            "undone_surface_max",
            "boundary_max",
            "well_observed_min",
            "max_surface_gain_fraction",
            "min_region_coverage",
            "high_confidence_presence",
        ):
            value = float(getattr(self, name))
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"CompletionConfig.{name} must be in [0, 1], got {value!r}")
        for name in (
            "min_decision_steps",
            "growth_window",
            "max_recent_failures",
            "max_unresolved_high_confidence",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"CompletionConfig.{name} must be >= 0")
        for name in ("growth_max_voxels", "saturation_growth_floor"):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"CompletionConfig.{name} must be >= 0")


@dataclass(frozen=True)
class GatePart:
    """One independent judgement and the evidence it was derived from.

    ``status`` is ``PASS`` / ``FAIL`` / ``UNKNOWN``.  ``UNKNOWN`` means the
    evidence was missing, unreadable or non-finite; it is never treated as a
    pass.  ``metrics`` is normalised to JSON-safe ``float | None`` values.
    """

    name: str
    status: str
    reasons: tuple[str, ...] = ()
    metrics: Mapping[str, float | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in PART_STATUSES:
            raise ValueError(f"GatePart.status must be one of {PART_STATUSES}, got {self.status!r}")
        object.__setattr__(self, "reasons", tuple(str(reason) for reason in self.reasons))
        object.__setattr__(
            self,
            "metrics",
            {str(key): _json_number(value) for key, value in dict(self.metrics).items()},
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class CompletionVerdict:
    """Combined verdict over the local, structure and saturation parts.

    ``allowed`` is true only for ``COMPLETE``; the invariant is enforced on
    construction so a caller cannot widen the gate.
    """

    status: str
    allowed: bool
    parts: tuple[GatePart, ...]
    reasons: tuple[str, ...] = ()
    summary: str = ""
    version: str = COMPLETION_VERSION

    def __post_init__(self) -> None:
        if self.status not in VERDICT_STATUSES:
            raise ValueError(
                f"CompletionVerdict.status must be one of {VERDICT_STATUSES}, got {self.status!r}"
            )
        object.__setattr__(self, "parts", tuple(self.parts))
        object.__setattr__(self, "reasons", tuple(str(reason) for reason in self.reasons))
        object.__setattr__(
            self,
            "allowed",
            bool(self.allowed) and self.status == VERDICT_COMPLETE,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "status": self.status,
            "allowed": self.allowed,
            "summary": self.summary,
            "reasons": list(self.reasons),
            "parts": [part.as_dict() for part in self.parts],
        }


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _json_number(value: Any) -> float | None:
    """Return a finite float, or ``None`` for anything not numerically usable."""

    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _coerce_metric(entry: Any) -> float | None:
    """Read one aggregate, mirroring :func:`completion_gate._coerce_metric`.

    Accepts a plain number, an evidence aggregate mapping with
    ``value``/``availability``, or an object exposing those attributes.
    ``availability == "unavailable"``, ``None`` and non-finite numbers all read
    as unknown (``None``) -- never as zero.
    """

    if isinstance(entry, Mapping):
        availability = entry.get("availability", "available")
        value = entry.get("value")
    else:
        availability = getattr(entry, "availability", "available")
        value = entry.value if hasattr(entry, "value") else entry
    text = str(getattr(availability, "value", availability) or "available").lower()
    if text == "unavailable":
        return None
    return _json_number(value)


def _count(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _extend_unique(target: list[str], items: Sequence[str]) -> None:
    for item in items:
        if item not in target:
            target.append(item)


# --------------------------------------------------------------------------- #
# local quality
# --------------------------------------------------------------------------- #
def evaluate_local_quality(
    metrics: Mapping[str, Any],
    *,
    feasible_candidate_count: int,
    recent_execution_failures: int = 0,
    config: CompletionConfig | None = None,
) -> GatePart:
    """Judge the calibrated local quality conditions.

    ``metrics`` may hold plain numbers or evidence aggregates
    (``{"value": ..., "availability": ...}``).  Required keys are
    ``completeness_score``, ``undone_surface_fraction``, ``boundary_fraction``,
    ``well_observed_patch_fraction`` and ``surface_voxel_count``.

    Rules, in evaluation order:

    1. ``recent_execution_failures >= max_recent_failures`` -> ``FAIL``
       ``execution_failures`` (same precedence as ``completion_gate.py``: a
       failing robot stays a fact even when a metric is unreadable).
    2. Any required metric missing/unavailable/non-finite -> ``UNKNOWN`` with
       one ``missing_metric:<name>`` reason per metric.
    3. Thresholds, exactly as ``completion_gate.py``: completeness ``>=``,
       undone surface ``<=``, boundary ``<=``, well-observed ``>=``.  If the
       mapping also carries ``decision_step``, the calibrated
       ``min_decision_steps`` condition is applied too; without it that
       condition is the caller's business (this function does not invent a
       step count).
    4. ``feasible_candidate_count == 0`` never passes on its own: thresholds
       that would otherwise pass are turned into a ``FAIL`` with
       ``no_feasible_candidate_remaining``.
    """

    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    cfg = config or CompletionConfig()
    values = {name: _coerce_metric(metrics.get(name)) for name in _REQUIRED_LOCAL_METRICS}
    decision_step = _coerce_metric(metrics.get("decision_step"))
    feasible = _count(feasible_candidate_count)
    failures = _count(recent_execution_failures)

    part_metrics: dict[str, float | None] = dict(values)
    part_metrics["feasible_candidate_count"] = float(feasible)
    part_metrics["recent_execution_failures"] = float(failures)
    if decision_step is not None:
        part_metrics["decision_step"] = float(decision_step)

    if failures >= cfg.max_recent_failures:
        return GatePart(
            name="local",
            status=PART_FAIL,
            reasons=("execution_failures",),
            metrics=part_metrics,
        )

    missing = [name for name, value in values.items() if value is None]
    if missing:
        return GatePart(
            name="local",
            status=PART_UNKNOWN,
            reasons=tuple(f"missing_metric:{name}" for name in missing),
            metrics=part_metrics,
        )

    fails: list[str] = []
    completeness = values["completeness_score"]
    if completeness < cfg.completeness_min:
        fails.append(f"completeness_below_min:{completeness:.3f}")
    undone = values["undone_surface_fraction"]
    if undone > cfg.undone_surface_max:
        fails.append(f"undone_surface_above_max:{undone:.3f}")
    boundary = values["boundary_fraction"]
    if boundary > cfg.boundary_max:
        fails.append(f"boundary_above_max:{boundary:.3f}")
    well_observed = values["well_observed_patch_fraction"]
    if well_observed < cfg.well_observed_min:
        fails.append(f"well_observed_below_min:{well_observed:.3f}")
    if decision_step is not None and decision_step < cfg.min_decision_steps:
        fails.append(f"decision_step_below_min:{decision_step:.0f}")
    if feasible == 0:
        fails.append("no_feasible_candidate_remaining")

    if fails:
        return GatePart(
            name="local",
            status=PART_FAIL,
            reasons=tuple(fails),
            metrics=part_metrics,
        )
    return GatePart(name="local", status=PART_PASS, metrics=part_metrics)


# --------------------------------------------------------------------------- #
# global structure
# --------------------------------------------------------------------------- #
def evaluate_global_structure(
    region_rows: Sequence[Mapping[str, Any]],
    *,
    config: CompletionConfig | None = None,
    coarse_ready: bool | None = None,
    coarse_captures: int | None = None,
    azimuth_sectors_seen: int | None = None,
) -> GatePart:
    """Judge the coarse-to-fine region table.

    ``region_rows`` follow the region table: ``region_id``, ``role``,
    ``status`` (one of :data:`REGION_STATUSES`), ``expected_presence``,
    ``expected_confidence``, ``observed_surface_count``, ``fine_support_ratio``.
    A region counts as observed when ``observed_surface_count > 0``.

    Rules:

    * No rows -> ``UNKNOWN`` ``no_region_table``.
    * ``region_coverage = observed / total < min_region_coverage`` -> ``FAIL``
      with ``region_coverage_low:<value>``.
    * More than ``max_unresolved_high_confidence`` rows that are
      ``UNOBSERVED`` / ``BLOCKED`` / ``UNCERTAIN`` with
      ``expected_presence >= high_confidence_presence`` -> ``FAIL`` with one
      ``unresolved_hypothesis:<region_id>:<role>`` per row.  An unrecognised
      status is treated as unresolved (conservative).
    * No observed role containing ``BELLY`` while at least one role containing
      ``TOP`` is observed -> ``FAIL`` ``belly_hypothesis_unresolved``.  This
      fires even when the table has no BELLY row: the convention expects a
      belly, and a top-only scan must not claim structural completeness.
    * ``coarse_ready is False`` -> ``FAIL`` ``coarse_stage_not_ready``;
      ``coarse_ready is None`` -> ``PASS`` with a ``coarse_readiness_unknown``
      reason (unknown coarse readiness alone is not a failure).
    """

    cfg = config or CompletionConfig()
    rows = tuple(region_rows or ())
    coarse_flag = None if coarse_ready is None else bool(coarse_ready)

    if not rows:
        return GatePart(
            name="structure",
            status=PART_UNKNOWN,
            reasons=("no_region_table",),
            metrics=_structure_metrics(
                coverage=None,
                total=0,
                observed=0,
                unresolved=0,
                belly_observed=0,
                top_observed=0,
                coarse_flag=coarse_flag,
                coarse_captures=coarse_captures,
                azimuth_sectors_seen=azimuth_sectors_seen,
            ),
        )

    total = len(rows)
    observed = 0
    belly_observed = 0
    top_observed = 0
    unresolved: list[str] = []
    for row in rows:
        row = row if isinstance(row, Mapping) else {}
        status = str(row.get("status", "") or "").strip().upper()
        surface_count = _coerce_metric(row.get("observed_surface_count"))
        is_observed = surface_count is not None and surface_count > 0.0
        role = str(row.get("role", "") or "")
        region_id = str(row.get("region_id", "?") or "?")
        role_upper = role.upper()
        if is_observed:
            observed += 1
            if "BELLY" in role_upper:
                belly_observed += 1
            if "TOP" in role_upper:
                top_observed += 1
        unresolved_status = status in _UNRESOLVED_REGION_STATUSES or status not in REGION_STATUSES
        if unresolved_status:
            presence = _coerce_metric(row.get("expected_presence"))
            if presence is not None and presence >= cfg.high_confidence_presence:
                unresolved.append(f"unresolved_hypothesis:{region_id}:{role}")

    coverage = observed / float(total)
    metrics = _structure_metrics(
        coverage=coverage,
        total=total,
        observed=observed,
        unresolved=len(unresolved),
        belly_observed=belly_observed,
        top_observed=top_observed,
        coarse_flag=coarse_flag,
        coarse_captures=coarse_captures,
        azimuth_sectors_seen=azimuth_sectors_seen,
    )

    fails: list[str] = []
    if coverage < cfg.min_region_coverage:
        fails.append(f"region_coverage_low:{coverage:.3f}")
    if len(unresolved) > cfg.max_unresolved_high_confidence:
        fails.extend(unresolved)
    if belly_observed == 0 and top_observed > 0:
        fails.append("belly_hypothesis_unresolved")
    if coarse_flag is False:
        fails.append("coarse_stage_not_ready")

    if fails:
        return GatePart(name="structure", status=PART_FAIL, reasons=tuple(fails), metrics=metrics)
    if coarse_flag is None:
        return GatePart(
            name="structure",
            status=PART_PASS,
            reasons=("coarse_readiness_unknown",),
            metrics=metrics,
        )
    return GatePart(name="structure", status=PART_PASS, metrics=metrics)


def _structure_metrics(
    *,
    coverage: float | None,
    total: int,
    observed: int,
    unresolved: int,
    belly_observed: int,
    top_observed: int,
    coarse_flag: bool | None,
    coarse_captures: int | None,
    azimuth_sectors_seen: int | None,
) -> dict[str, float | None]:
    return {
        "region_coverage": coverage,
        "region_count": float(total),
        "observed_region_count": float(observed),
        "unresolved_high_confidence": float(unresolved),
        "belly_observed": float(belly_observed),
        "top_observed": float(top_observed),
        "coarse_ready": None if coarse_flag is None else (1.0 if coarse_flag else 0.0),
        "coarse_captures": _json_number(coarse_captures),
        "azimuth_sectors_seen": _json_number(azimuth_sectors_seen),
    }


# --------------------------------------------------------------------------- #
# exploration saturation
# --------------------------------------------------------------------------- #
def evaluate_exploration_saturation(
    *,
    surface_growth_voxels: float | None,
    growth_window: int,
    growth_max_voxels: float,
    best_feasible_surface_gain: float | None,
    remaining_surface_voxels: float | None,
    feasible_candidate_count: int,
    config: CompletionConfig | None = None,
) -> GatePart:
    """Judge whether exploration has actually saturated.

    ``growth_window`` / ``growth_max_voxels`` are explicit because the caller
    owns the map-version history; :func:`evaluate_completion` passes the config
    values.  ``max_surface_gain_fraction`` and ``saturation_growth_floor`` come
    from ``config``.

    Rules:

    * Growth unavailable -> ``UNKNOWN`` ``growth_unavailable`` (never PASS).
    * ``remaining_surface_voxels`` unavailable -> ``UNKNOWN``
      (``remaining_surface_unavailable``); ``<= 0`` -> ``PASS``
      ``no_remaining_surface`` (nothing left to gain).
    * Gain unavailable with surface remaining -> ``UNKNOWN`` ``gain_unavailable``.
    * ``best_gain / remaining > max_surface_gain_fraction`` -> ``FAIL``
      ``predicted_gain_fraction:<value>``.
    * ``growth > growth_max_voxels`` -> ``FAIL`` ``growth_above_floor:<value>``;
      ``growth > saturation_growth_floor`` -> ``FAIL``
      ``growth_above_saturation_floor:<value>``.
    * ``feasible_candidate_count == 0`` -> ``FAIL`` ``no_feasible_candidate``:
      an empty candidate pool is a block, not evidence of saturation.
    * Otherwise ``PASS`` -- low growth plus low predicted gain, even when some
      feasible candidates remain.
    """

    cfg = config or CompletionConfig()
    growth = _json_number(surface_growth_voxels)
    gain = _json_number(best_feasible_surface_gain)
    remaining = _json_number(remaining_surface_voxels)
    feasible = _count(feasible_candidate_count)
    window = _count(growth_window)
    floor_max = float(growth_max_voxels)

    fraction: float | None = None
    if gain is not None and remaining is not None and remaining > 0.0:
        fraction = gain / remaining

    metrics: dict[str, float | None] = {
        "surface_growth_voxels": growth,
        "growth_window": float(window),
        "growth_max_voxels": floor_max,
        "best_feasible_surface_gain": gain,
        "remaining_surface_voxels": remaining,
        "predicted_gain_fraction": fraction,
        "feasible_candidate_count": float(feasible),
        "saturation_growth_floor": float(cfg.saturation_growth_floor),
    }

    if growth is None:
        return GatePart(
            name="saturation",
            status=PART_UNKNOWN,
            reasons=("growth_unavailable",),
            metrics=metrics,
        )
    if remaining is None:
        reasons = ["remaining_surface_unavailable"]
        if gain is None:
            reasons.append("gain_unavailable")
        return GatePart(
            name="saturation",
            status=PART_UNKNOWN,
            reasons=tuple(reasons),
            metrics=metrics,
        )
    if remaining <= 0.0:
        return GatePart(
            name="saturation",
            status=PART_PASS,
            reasons=("no_remaining_surface",),
            metrics=metrics,
        )
    if gain is None:
        return GatePart(
            name="saturation",
            status=PART_UNKNOWN,
            reasons=("gain_unavailable",),
            metrics=metrics,
        )

    fails: list[str] = []
    if fraction is not None and fraction > cfg.max_surface_gain_fraction:
        fails.append(f"predicted_gain_fraction:{fraction:.3f}")
    if growth > floor_max:
        fails.append(f"growth_above_floor:{growth:.1f}")
    elif growth > cfg.saturation_growth_floor:
        fails.append(f"growth_above_saturation_floor:{growth:.1f}")
    if feasible == 0:
        fails.append("no_feasible_candidate")

    if fails:
        return GatePart(name="saturation", status=PART_FAIL, reasons=tuple(fails), metrics=metrics)
    return GatePart(name="saturation", status=PART_PASS, metrics=metrics)


# --------------------------------------------------------------------------- #
# combination
# --------------------------------------------------------------------------- #
def combine_parts(
    local: GatePart,
    structure: GatePart,
    saturation: GatePart,
    *,
    budget_exhausted: bool = False,
    config: CompletionConfig | None = None,
) -> CompletionVerdict:
    """Combine the three judgements into one verdict.

    Precedence is deterministic and documented in the module docstring:
    ``STOP_BUDGET`` (budget exhausted) > ``UNCERTAIN`` (any ``UNKNOWN`` part) >
    ``BLOCKED`` / ``INCOMPLETE`` (any ``FAIL``) > ``COMPLETE`` (all ``PASS``).

    ``BLOCKED`` is chosen over ``INCOMPLETE`` only when the local part's
    ``feasible_candidate_count`` metric is exactly ``0`` (no feasible candidate
    can address the remaining structure) and some part failed.  Without that
    metric the count is unknown, so the verdict stays ``INCOMPLETE`` -- an
    unknown count must not justify BLOCKED.  ``config`` is accepted for API
    symmetry; the combination rule itself uses no threshold.
    """

    parts = (local, structure, saturation)
    feasible = _feasible_from_metrics(local.metrics)

    if budget_exhausted:
        return CompletionVerdict(
            status=VERDICT_STOP_BUDGET,
            allowed=False,
            parts=parts,
            reasons=("budget_exhausted_not_completion",),
            summary=(
                "STOP_BUDGET: the step budget ran out. Stopping on budget is not "
                "evidence of completion."
            ),
        )

    unknown_parts = [part for part in parts if part.status == PART_UNKNOWN]
    if unknown_parts:
        unknown_reasons: list[str] = [f"part_unknown:{part.name}" for part in unknown_parts]
        for part in unknown_parts:
            _extend_unique(unknown_reasons, part.reasons)
        return CompletionVerdict(
            status=VERDICT_UNCERTAIN,
            allowed=False,
            parts=parts,
            reasons=tuple(unknown_reasons),
            summary=(
                "UNCERTAIN: judgement(s) "
                f"{', '.join(part.name for part in unknown_parts)} lack usable evidence. "
                "Missing evidence is never inferred as completion."
            ),
        )

    failed = [part.name for part in parts if part.status == PART_FAIL]
    if not failed:
        return CompletionVerdict(
            status=VERDICT_COMPLETE,
            allowed=True,
            parts=parts,
            reasons=("all_parts_passed",),
            summary=(
                "COMPLETE: local quality, global structure and exploration "
                "saturation all passed on run-time evidence (GT is not read here)."
            ),
        )

    reasons: list[str] = []
    blocked = False
    if "local" in failed:
        _extend_unique(reasons, local.reasons)
        reasons.append("local_completion_not_justified")
        if feasible == 0:
            blocked = True
    if "structure" in failed:
        _extend_unique(reasons, structure.reasons)
        if feasible == 0:
            reasons.append("structure_unresolved_no_feasible_candidate")
            blocked = True
        else:
            reasons.append("structure_unresolved")
    if "saturation" in failed:
        _extend_unique(reasons, saturation.reasons)
        if feasible == 0:
            reasons.append("saturation_failed_no_feasible_candidate")
            blocked = True
        else:
            reasons.append("exploration_still_useful")

    if blocked:
        reasons.append("blocked_no_feasible_candidate")
        return CompletionVerdict(
            status=VERDICT_BLOCKED,
            allowed=False,
            parts=parts,
            reasons=tuple(reasons),
            summary=(
                "BLOCKED: reconstruction is not complete and no feasible candidate "
                "can address what remains. Blocked is not completion."
            ),
        )

    return CompletionVerdict(
        status=VERDICT_INCOMPLETE,
        allowed=False,
        parts=parts,
        reasons=tuple(reasons),
        summary=(
            f"INCOMPLETE: judgement(s) {', '.join(failed)} failed while feasible "
            "candidates remain; keep scanning."
        ),
    )


def _feasible_from_metrics(metrics: Mapping[str, float | None]) -> int | None:
    value = metrics.get("feasible_candidate_count")
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# convenience entry point
# --------------------------------------------------------------------------- #
def evaluate_completion(
    *,
    metrics: Mapping[str, Any],
    region_rows: Sequence[Mapping[str, Any]],
    feasible_candidate_count: int,
    best_feasible_surface_gain: float | None,
    surface_growth_voxels: float | None,
    remaining_surface_voxels: float | None,
    recent_execution_failures: int = 0,
    budget_exhausted: bool = False,
    coarse_ready: bool | None = None,
    coarse_captures: int | None = None,
    azimuth_sectors_seen: int | None = None,
    config: CompletionConfig | None = None,
) -> CompletionVerdict:
    """Build the three parts from one evidence view and combine them.

    ``feasible_candidate_count`` and ``recent_execution_failures`` are copied
    into the local part's metrics so :func:`combine_parts` can decide between
    ``BLOCKED`` and ``INCOMPLETE`` without extra arguments.
    """

    cfg = config or CompletionConfig()
    feasible = _count(feasible_candidate_count)
    failures = _count(recent_execution_failures)

    local = evaluate_local_quality(
        metrics,
        feasible_candidate_count=feasible,
        recent_execution_failures=failures,
        config=cfg,
    )
    local = replace(
        local,
        metrics={
            **dict(local.metrics),
            "feasible_candidate_count": float(feasible),
            "recent_execution_failures": float(failures),
        },
    )
    structure = evaluate_global_structure(
        region_rows,
        config=cfg,
        coarse_ready=coarse_ready,
        coarse_captures=coarse_captures,
        azimuth_sectors_seen=azimuth_sectors_seen,
    )
    saturation = evaluate_exploration_saturation(
        surface_growth_voxels=surface_growth_voxels,
        growth_window=cfg.growth_window,
        growth_max_voxels=cfg.growth_max_voxels,
        best_feasible_surface_gain=best_feasible_surface_gain,
        remaining_surface_voxels=remaining_surface_voxels,
        feasible_candidate_count=feasible,
        config=cfg,
    )
    return combine_parts(
        local,
        structure,
        saturation,
        budget_exhausted=budget_exhausted,
        config=cfg,
    )
