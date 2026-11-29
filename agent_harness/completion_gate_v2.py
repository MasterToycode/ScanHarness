"""M5 evidence-fusion completion gate (v2).

Why this gate exists
--------------------
``completion_gate.py`` judges one calibrated completeness score;
``coarse_to_fine_completion.py`` adds a region table and saturation.  Neither
can explain the live3/live4 failure: online completeness favoured live4 while
offline GT recall favoured live3, because the far axial band was never covered.
A single aggregate cannot see that.  This gate judges five independent evidence
classes -- coverage distribution, quality, geometric consistency, residual
value, structure -- and only then combines them.  One band below its minimum is
reported even when every aggregate passes (the live3/live4 lesson); it only
*fails* coverage under ``strict_coverage_gate`` (see below).

All thresholds are engineering starting values, **not** GT-calibrated.  Nothing
here reads ground truth, Isaac, the network or a filesystem.

Precedence (deterministic)
--------------------------
``STOP_BUDGET`` > ``STOP_EXECUTION_FAILURE`` > ``UNCERTAIN`` (any class UNKNOWN)
> ``COMPLETE`` (all five PASS, step past the minimum, stable rounds met)
> ``STOP_SATURATED`` (something FAILED but nothing worth shooting remains)
> ``BLOCKED``/``INCOMPLETE`` (any class FAIL).  ``BLOCKED`` is used instead of
``INCOMPLETE`` only when ``feasible_candidate_count == 0``; an unknown count
never justifies a block.  Budget and execution failure are never completion.
A class that is ``UNKNOWN`` still outranks ``STOP_SATURATED``: "no view is worth
taking" cannot be concluded from missing evidence, otherwise a metric that failed
to compute would masquerade as stillness.

Saturation is not completion
----------------------------
``STOP_SATURATED`` means the measured residual value is exhausted -- no
high-value unobserved region, a best feasible gain at or below ``max_best_gain``
and recent surface growth at or below ``max_recent_growth`` -- while at least one
completeness requirement is still unmet (typically
``undone_surface_fraction > max_undone``).  ``allowed`` is true for both
``COMPLETE`` and ``STOP_SATURATED`` (either way the run may end), but a saturated
verdict is never reported as ``COMPLETE`` and its summary says so.  An empty
feasible pool is ``BLOCKED``, not saturated: "nothing can be done" is a different
statement from "nothing is worth doing".  A map still below
``min_surface_voxels`` is ``INCOMPLETE``: there is no observed surface to be
saturated *with*.

Coverage thresholds are diagnostics by default
----------------------------------------------
``min_directional_coverage``, ``min_band_coverage`` and ``min_region_coverage``
are recorded but do not veto unless ``strict_coverage_gate=True``.  All three are
relative quantities whose denominator contains surface a single-sided scan can
never see (the far/back side, free air cells inside the object box), so they
measure *where the scanner went*, not *what it reconstructed*; as hard fails they
pinned the H arm at INCOMPLETE forever.  ``max_undone``,
``min_surface_voxels`` and ``max_high_value_unobserved`` stay hard: their
denominators are already-discovered surface, or a plain count.  Missing values
are still ``UNKNOWN`` -- absent evidence never becomes a diagnostic pass.

Stable confirmation
-------------------
All five classes passing is necessary but not sufficient: ``stable_rounds``
consecutive all-pass calls (including ``decision_step >= min_decision_steps``)
are required.  Any other outcome resets the streak; ``reset()`` clears it.

Failure window
--------------
``recent_failure_count`` counts only failed candidates whose ``step`` falls
inside ``failure_window_steps`` of the decision step.  An entry without a step
(or an unknown decision step) degrades to the all-episode total *with a reason*:
an unreadable history must not look quieter than the total it summarises.

Unavailable is never a pass
---------------------------
Missing, ``None``, declared-unavailable or non-finite required metrics yield
``UNKNOWN``; zero is never substituted.  A producer may veto a pass (a status
of ``FAIL``/``UNKNOWN`` is honoured) but cannot forge one: ``evaluate`` re-runs
each class's rule with its own config before combining.

Snapshot adapter limit
----------------------
``evaluate_from_snapshot`` accepts ``metadata.band_coverage`` directly.  The
current snapshot carries no surface points, so bands cannot be derived here;
absent band coverage means coverage is ``UNKNOWN`` and the verdict is
``UNCERTAIN`` -- never a silent pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Mapping, Sequence

__all__ = [
    "GATE_VERSION", "EVIDENCE_PASS", "EVIDENCE_FAIL", "EVIDENCE_UNKNOWN",
    "EVIDENCE_STATUSES", "VERDICT_COMPLETE", "VERDICT_SATURATED",
    "VERDICT_INCOMPLETE", "VERDICT_BLOCKED", "VERDICT_UNCERTAIN",
    "VERDICT_STOP_BUDGET", "VERDICT_STOP_EXECUTION_FAILURE",
    "VERDICT_STATUSES",
    "CompletionGateV2Config", "CoverageEvidence", "QualityEvidence",
    "ConsistencyEvidence", "ResidualValueEvidence", "StructuralEvidence",
    "CompletionVerdictV2", "CompletionGateV2", "evaluate_from_snapshot",
]

GATE_VERSION = "m5.completion.v2"

EVIDENCE_PASS = "PASS"
EVIDENCE_FAIL = "FAIL"
EVIDENCE_UNKNOWN = "UNKNOWN"
EVIDENCE_STATUSES: tuple[str, ...] = (EVIDENCE_PASS, EVIDENCE_FAIL, EVIDENCE_UNKNOWN)

VERDICT_COMPLETE = "COMPLETE"
#: Saturated stop: no measured value left to shoot, but not complete.
VERDICT_SATURATED = "STOP_SATURATED"
VERDICT_INCOMPLETE = "INCOMPLETE"
VERDICT_BLOCKED = "BLOCKED"
VERDICT_UNCERTAIN = "UNCERTAIN"
VERDICT_STOP_BUDGET = "STOP_BUDGET"
VERDICT_STOP_EXECUTION_FAILURE = "STOP_EXECUTION_FAILURE"
VERDICT_STATUSES: tuple[str, ...] = (
    VERDICT_COMPLETE, VERDICT_SATURATED, VERDICT_INCOMPLETE, VERDICT_BLOCKED,
    VERDICT_UNCERTAIN, VERDICT_STOP_BUDGET, VERDICT_STOP_EXECUTION_FAILURE,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _number(value: Any) -> float | None:
    """Finite float, or ``None`` for anything not numerically usable."""

    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bands(value: Any) -> dict[str, float | None]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("band_coverage must be a mapping of band name -> fraction")
    return {str(key): _number(value[key]) for key in sorted(value)}


def _supported(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _merge(*groups: Sequence[str]) -> tuple[str, ...]:
    merged: list[str] = []
    for group in groups:
        for item in group:
            text = str(item)
            if text not in merged:
                merged.append(text)
    return tuple(merged)


def _validate_status(status: str) -> None:
    if status not in EVIDENCE_STATUSES:
        raise ValueError(f"evidence status must be one of {EVIDENCE_STATUSES}, got {status!r}")


def _first(*values: Any) -> float | None:
    for value in values:
        number = _number(value)
        if number is not None:
            return number
    return None


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CompletionGateV2Config:
    """Engineering starting thresholds (not fitted on ground truth).

    ``>=`` applies to every ``min_*`` field, ``<=`` to every ``max_*`` field.
    Residual thresholds are absolute voxel counts, matching the evidence layer.

    ``strict_coverage_gate`` keeps ``min_directional_coverage``,
    ``min_band_coverage`` and ``min_region_coverage`` as hard fails.  It defaults
    to false because those three cannot judge completion of a single-sided scan:

    * directional coverage counts every viewing direction of the object,
      including the back side the wrist camera never sees; a one-sided scan tops
      out near 0.50, well under any meaningful target;
    * band coverage measures how evenly observed surface mass is spread along an
      axis (all bands under one side read ~ 1 while the far bands read 0), which
      is a sampling-shape statement, not a completeness one;
    * region coverage divides by every cell of the coarse object box, free air
      included, so unseen air counts against the reconstruction.

    With ``False`` the three numbers are still computed and reported as
    ``non_veto:*`` reasons, but only ``max_undone``, ``min_surface_voxels`` and
    ``max_high_value_unobserved`` can fail coverage.

    ``failure_window_steps`` is the lookback (in decision steps) used to count
    ``recent_failure_count``; ``max_recent_failures`` is judged inside that
    window, so one small failure early in an episode can no longer pin the gate.
    """

    #: Triviality guard only ("the map is not empty"), NOT a coverage target --
    #: coverage is carried by ``max_undone`` / ``max_high_value_unobserved`` and,
    #: only under ``strict_coverage_gate``, by the three relative ratios below.
    #: 800 was sized on the 3,319-voxel aircraft (24%) but demanded 71% of the
    #: 1,129-voxel mug, so a small object could never pass on merit.
    min_surface_voxels: float = 200.0
    max_undone: float = 0.25
    min_directional_coverage: float = 0.55
    min_band_coverage: float = 0.45
    max_high_value_unobserved: int = 2
    min_well_observed: float = 0.55
    max_boundary: float = 0.20
    min_sampling: float = 0.75
    max_plane_stability_m: float = 0.03
    max_cross_view_residual_m: float = 0.03
    max_point_to_plane_m: float = 0.02
    min_overlap_ratio: float = 0.25
    max_pose_drift_proxy_m: float = 0.03
    min_depth_valid_ratio: float = 0.55
    max_best_gain: float = 40.0
    max_recent_growth: float = 40.0
    max_recent_failures: int = 2
    max_unresolved_high_confidence: int = 0
    min_region_coverage: float = 0.85
    high_confidence: float = 0.6
    min_decision_steps: int = 12
    stable_rounds: int = 2
    #: Keep the three relative coverage measures as hard fails (see docstring).
    strict_coverage_gate: bool = False
    #: Decision-step lookback for ``recent_failure_count``; 0 means this step only.
    failure_window_steps: int = 5
    version: str = GATE_VERSION

    def __post_init__(self) -> None:
        for name in ("min_surface_voxels", "max_undone", "min_directional_coverage",
                     "min_band_coverage", "min_well_observed", "max_boundary",
                     "min_sampling", "max_plane_stability_m", "max_cross_view_residual_m",
                     "max_point_to_plane_m", "min_overlap_ratio", "max_pose_drift_proxy_m",
                     "min_depth_valid_ratio", "max_best_gain", "max_recent_growth",
                     "min_region_coverage", "high_confidence"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"CompletionGateV2Config.{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"CompletionGateV2Config.{name} must be finite")
        for name in ("max_undone", "min_directional_coverage", "min_band_coverage",
                     "min_well_observed", "max_boundary", "min_sampling",
                     "min_overlap_ratio", "min_depth_valid_ratio",
                     "min_region_coverage", "high_confidence"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"CompletionGateV2Config.{name} must be in [0, 1]")
        for name in ("min_surface_voxels", "max_plane_stability_m",
                     "max_cross_view_residual_m", "max_point_to_plane_m",
                     "max_pose_drift_proxy_m", "max_best_gain", "max_recent_growth"):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"CompletionGateV2Config.{name} must be >= 0")
        for name in ("max_high_value_unobserved", "max_recent_failures",
                     "max_unresolved_high_confidence", "min_decision_steps",
                     "failure_window_steps"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"CompletionGateV2Config.{name} must be >= 0")
        if not isinstance(self.strict_coverage_gate, bool):
            raise ValueError("CompletionGateV2Config.strict_coverage_gate must be a bool")
        if int(self.stable_rounds) < 1:
            raise ValueError("CompletionGateV2Config.stable_rounds must be >= 1")
        if not str(self.version):
            raise ValueError("CompletionGateV2Config.version must be non-empty")

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


# --------------------------------------------------------------------------- #
# evidence classes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Evidence:
    """Shared status/reasons container; subclasses add typed metric fields."""

    status: str = EVIDENCE_UNKNOWN
    reasons: tuple[str, ...] = ()
    _METRIC_FIELDS: ClassVar[tuple[str, ...]] = ()
    _FROM_KEYS: ClassVar[Mapping[str, tuple[str, ...]]] = {}

    def __post_init__(self) -> None:
        _validate_status(self.status)
        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))

    @property
    def metrics(self) -> dict[str, Any]:
        return {name: _number(getattr(self, name)) for name in self._METRIC_FIELDS}

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reasons": list(self.reasons), "metrics": self.metrics}

    @classmethod
    def from_metrics(cls, metrics: Mapping[str, Any], *,
                     config: CompletionGateV2Config | None = None) -> Any:
        """Build the class from a flat metric mapping and compute its status.

        ``_FROM_KEYS`` maps each dataclass field to acceptable source keys; an
        absent key leaves the field at ``None`` (UNKNOWN), never zero.
        """

        if not isinstance(metrics, Mapping):
            raise TypeError(f"{cls.__name__}.from_metrics requires a mapping")
        values: dict[str, Any] = {}
        for field_name, keys in cls._FROM_KEYS.items():
            for key in keys:
                if metrics.get(key) is not None:
                    values[field_name] = metrics[key]
                    break
        evidence = cls(**values)
        status, reasons = evidence.check(config)
        return replace(evidence, status=status, reasons=reasons)


@dataclass(frozen=True)
class CoverageEvidence(_Evidence):
    """Coverage distribution: aggregates *and* every generic axial band.

    ``unobserved_region_count`` is required presence evidence -- absent or
    non-finite values make the class ``UNKNOWN`` -- but it carries no threshold
    of its own.  The unobserved regions are already folded into
    ``region_coverage_fraction`` on the loop side; this class only guarantees
    the count was actually reported.
    """

    surface_voxel_count: float | None = None
    undone_surface_fraction: float | None = None
    directional_coverage: float | None = None
    band_coverage: Mapping[str, float | None] = field(default_factory=dict)
    unobserved_region_count: float | None = None
    high_value_unobserved_count: float | None = None
    _METRIC_FIELDS: ClassVar[tuple[str, ...]] = (
        "surface_voxel_count", "undone_surface_fraction", "directional_coverage",
        "unobserved_region_count", "high_value_unobserved_count",
    )
    _FROM_KEYS: ClassVar[Mapping[str, tuple[str, ...]]] = {
        "surface_voxel_count": ("surface_voxel_count",),
        "undone_surface_fraction": ("undone_surface_fraction",),
        "directional_coverage": ("directional_coverage",),
        "band_coverage": ("band_coverage",),
        "unobserved_region_count": ("unobserved_region_count",),
        "high_value_unobserved_count": ("high_value_unobserved_count",),
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in self._METRIC_FIELDS:
            object.__setattr__(self, name, _number(getattr(self, name)))
        object.__setattr__(self, "band_coverage", _bands(self.band_coverage))

    @property
    def metrics(self) -> dict[str, Any]:
        return {**super().metrics, "band_coverage": dict(self.band_coverage)}

    def check(self, config: CompletionGateV2Config | None = None) -> tuple[str, tuple[str, ...]]:
        cfg = config or CompletionGateV2Config()
        missing = [name for name in self._METRIC_FIELDS if getattr(self, name) is None]
        unknown_bands = [band for band, value in self.band_coverage.items() if value is None]
        if not self.band_coverage:
            missing.append("band_coverage")
        if missing or unknown_bands:
            return EVIDENCE_UNKNOWN, _merge(
                [f"missing_metric:{name}" for name in missing],
                [f"band_coverage_unavailable:{band}" for band in unknown_bands],
            )
        fails: list[str] = []
        if self.surface_voxel_count < cfg.min_surface_voxels:
            fails.append(f"surface_voxels_below_min:{self.surface_voxel_count:.1f}")
        if self.undone_surface_fraction > cfg.max_undone:
            fails.append(f"undone_surface_above_max:{self.undone_surface_fraction:.3f}")
        if self.high_value_unobserved_count > cfg.max_high_value_unobserved:
            fails.append(f"high_value_unobserved_above_max:{self.high_value_unobserved_count:.0f}")
        # Directional and band coverage are *diagnostics* unless the strict gate
        # is on: their denominators include surface a single-sided scan cannot
        # reach, so a veto would measure scanner travel, not reconstruction
        # completeness (see CompletionGateV2Config's docstring).  Presence was
        # still required above -- a missing value is UNKNOWN, never a pass.
        diagnostics: list[str] = []
        coverage_notes = fails if cfg.strict_coverage_gate else diagnostics
        if self.directional_coverage < cfg.min_directional_coverage:
            coverage_notes.append(
                f"directional_coverage_below_min:{self.directional_coverage:.3f}")
        for band, value in self.band_coverage.items():
            if value < cfg.min_band_coverage:
                coverage_notes.append(f"band_below_min:{band}:{value:.3f}")
        # Diagnostics are reported even when a hard coverage check already
        # failed: the numbers explain the scan, the ``fails`` list alone decides
        # the status.
        reported = tuple(fails) + tuple(f"non_veto:{reason}" for reason in diagnostics)
        if fails:
            return EVIDENCE_FAIL, reported
        return EVIDENCE_PASS, reported


@dataclass(frozen=True)
class QualityEvidence(_Evidence):
    """Local quality; ``median_support_observations`` is context, not a gate."""

    well_observed_patch_fraction: float | None = None
    sampling_adequacy: float | None = None
    boundary_fraction: float | None = None
    median_support_observations: float | None = None
    local_plane_stability_m: float | None = None
    _METRIC_FIELDS: ClassVar[tuple[str, ...]] = (
        "well_observed_patch_fraction", "sampling_adequacy", "boundary_fraction",
        "median_support_observations", "local_plane_stability_m",
    )
    _FROM_KEYS: ClassVar[Mapping[str, tuple[str, ...]]] = {
        name: (name,) for name in _METRIC_FIELDS
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in self._METRIC_FIELDS:
            object.__setattr__(self, name, _number(getattr(self, name)))

    def check(self, config: CompletionGateV2Config | None = None) -> tuple[str, tuple[str, ...]]:
        cfg = config or CompletionGateV2Config()
        missing = [name for name in ("well_observed_patch_fraction", "sampling_adequacy",
                                     "boundary_fraction", "local_plane_stability_m")
                   if getattr(self, name) is None]
        if missing:
            return EVIDENCE_UNKNOWN, tuple(f"missing_metric:{name}" for name in missing)
        fails: list[str] = []
        if self.well_observed_patch_fraction < cfg.min_well_observed:
            fails.append(f"well_observed_below_min:{self.well_observed_patch_fraction:.3f}")
        if self.sampling_adequacy < cfg.min_sampling:
            fails.append(f"sampling_adequacy_below_min:{self.sampling_adequacy:.3f}")
        if self.boundary_fraction > cfg.max_boundary:
            fails.append(f"boundary_above_max:{self.boundary_fraction:.3f}")
        if self.local_plane_stability_m > cfg.max_plane_stability_m:
            fails.append(f"plane_stability_above_max:{self.local_plane_stability_m:.4f}")
        return (EVIDENCE_FAIL, tuple(fails)) if fails else (EVIDENCE_PASS, ())


@dataclass(frozen=True)
class ConsistencyEvidence(_Evidence):
    """Geometric consistency of the fused cloud (smaller residuals are better)."""

    cross_view_residual_m: float | None = None
    point_to_plane_residual_m: float | None = None
    overlap_ratio: float | None = None
    pose_drift_proxy_m: float | None = None
    depth_valid_ratio: float | None = None
    _METRIC_FIELDS: ClassVar[tuple[str, ...]] = (
        "cross_view_residual_m", "point_to_plane_residual_m", "overlap_ratio",
        "pose_drift_proxy_m", "depth_valid_ratio",
    )
    _FROM_KEYS: ClassVar[Mapping[str, tuple[str, ...]]] = {
        name: (name,) for name in _METRIC_FIELDS
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in self._METRIC_FIELDS:
            object.__setattr__(self, name, _number(getattr(self, name)))

    def check(self, config: CompletionGateV2Config | None = None) -> tuple[str, tuple[str, ...]]:
        cfg = config or CompletionGateV2Config()
        missing = [name for name in self._METRIC_FIELDS if getattr(self, name) is None]
        if missing:
            return EVIDENCE_UNKNOWN, tuple(f"missing_metric:{name}" for name in missing)
        fails: list[str] = []
        if self.cross_view_residual_m > cfg.max_cross_view_residual_m:
            fails.append(f"cross_view_residual_above_max:{self.cross_view_residual_m:.4f}")
        if self.point_to_plane_residual_m > cfg.max_point_to_plane_m:
            fails.append(f"point_to_plane_above_max:{self.point_to_plane_residual_m:.4f}")
        if self.overlap_ratio < cfg.min_overlap_ratio:
            fails.append(f"overlap_ratio_below_min:{self.overlap_ratio:.3f}")
        if self.pose_drift_proxy_m > cfg.max_pose_drift_proxy_m:
            fails.append(f"pose_drift_above_max:{self.pose_drift_proxy_m:.4f}")
        if self.depth_valid_ratio < cfg.min_depth_valid_ratio:
            fails.append(f"depth_valid_ratio_below_min:{self.depth_valid_ratio:.3f}")
        return (EVIDENCE_FAIL, tuple(fails)) if fails else (EVIDENCE_PASS, ())


@dataclass(frozen=True)
class ResidualValueEvidence(_Evidence):
    """Is there still surface worth visiting?  An empty pool is a block."""

    feasible_candidate_count: float | None = None
    best_feasible_surface_gain: float | None = None
    remaining_surface_voxels: float | None = None
    recent_surface_growth_voxels: float | None = None
    growth_window: float | None = None
    recent_failure_count: float | None = None
    _METRIC_FIELDS: ClassVar[tuple[str, ...]] = (
        "feasible_candidate_count", "best_feasible_surface_gain",
        "remaining_surface_voxels", "recent_surface_growth_voxels",
        "growth_window", "recent_failure_count",
    )
    _FROM_KEYS: ClassVar[Mapping[str, tuple[str, ...]]] = {
        name: (name,) for name in _METRIC_FIELDS
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in self._METRIC_FIELDS:
            object.__setattr__(self, name, _number(getattr(self, name)))

    def check(self, config: CompletionGateV2Config | None = None) -> tuple[str, tuple[str, ...]]:
        cfg = config or CompletionGateV2Config()
        missing = [name for name in ("feasible_candidate_count", "remaining_surface_voxels")
                   if getattr(self, name) is None]
        if missing:
            return EVIDENCE_UNKNOWN, tuple(f"missing_metric:{name}" for name in missing)
        if self.remaining_surface_voxels <= 0.0:
            return EVIDENCE_PASS, ("no_remaining_surface",)
        missing = [name for name in ("recent_surface_growth_voxels", "growth_window",
                                     "recent_failure_count")
                   if getattr(self, name) is None]
        if missing:
            return EVIDENCE_UNKNOWN, tuple(f"missing_metric:{name}" for name in missing)
        if self.growth_window < 1.0:
            return EVIDENCE_UNKNOWN, (f"growth_window_invalid:{self.growth_window:.0f}",)
        fails: list[str] = []
        if self.recent_failure_count > cfg.max_recent_failures:
            fails.append(f"recent_failures_above_max:{self.recent_failure_count:.0f}")
        if self.recent_surface_growth_voxels > cfg.max_recent_growth:
            fails.append(f"surface_growth_above_max:{self.recent_surface_growth_voxels:.1f}")
        if self.feasible_candidate_count <= 0.0:
            fails.append("no_feasible_candidate")
        if self.best_feasible_surface_gain is None:
            if not fails:
                return EVIDENCE_UNKNOWN, ("gain_unavailable",)
        elif self.best_feasible_surface_gain > cfg.max_best_gain:
            fails.append(f"best_gain_above_max:{self.best_feasible_surface_gain:.1f}")
        return (EVIDENCE_FAIL, tuple(fails)) if fails else (EVIDENCE_PASS, ())


@dataclass(frozen=True)
class StructuralEvidence(_Evidence):
    """Global structure: hypotheses plus region-table coverage.

    ``hypotheses`` are ``(hypothesis_id, confidence, supported)`` triples;
    ``supported=None`` means unobserved/unknown and, at or above
    ``high_confidence``, counts as unresolved.  An empty tuple is legitimate
    (no hypotheses were proposed); unavailable region coverage is not.

    ``region_coverage_fraction`` is judged against ``min_region_coverage`` --
    as a hard fail only when ``strict_coverage_gate`` is on; otherwise it is
    reported as a ``non_veto:*`` diagnostic (its denominator includes free air
    cells of the object box).  Coverage computed over observed regions only
    would be circular and is not accepted here.
    """

    hypotheses: tuple[tuple[str, float | None, bool | None], ...] = ()
    region_coverage_fraction: float | None = None
    underside_like_unresolved: bool | None = None
    _METRIC_FIELDS: ClassVar[tuple[str, ...]] = ("region_coverage_fraction",)
    _FROM_KEYS: ClassVar[Mapping[str, tuple[str, ...]]] = {
        "hypotheses": ("hypotheses", "structural_hypotheses"),
        "region_coverage_fraction": ("region_coverage_fraction",),
        "underside_like_unresolved": ("underside_like_unresolved",),
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        normalized: list[tuple[str, float | None, bool | None]] = []
        for item in self.hypotheses or ():
            if isinstance(item, Mapping):
                hypothesis_id = str(item.get("hypothesis_id") or item.get("id") or "?")
                confidence = _number(item.get("confidence"))
                supported = _supported(item.get("supported"))
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                values = tuple(item)
                hypothesis_id = str(values[0]) if values else "?"
                confidence = _number(values[1]) if len(values) > 1 else None
                supported = _supported(values[2]) if len(values) > 2 else None
            else:
                raise TypeError("each hypothesis must be a mapping or a 3-tuple")
            normalized.append((hypothesis_id, confidence, supported))
        object.__setattr__(self, "hypotheses", tuple(normalized))
        object.__setattr__(self, "region_coverage_fraction",
                           _number(self.region_coverage_fraction))
        flag = self.underside_like_unresolved
        object.__setattr__(self, "underside_like_unresolved", None if flag is None else bool(flag))

    @property
    def metrics(self) -> dict[str, Any]:
        return {
            "region_coverage_fraction": self.region_coverage_fraction,
            "underside_like_unresolved": (
                None if self.underside_like_unresolved is None
                else (1.0 if self.underside_like_unresolved else 0.0)
            ),
            "hypothesis_count": float(len(self.hypotheses)),
        }

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), "hypotheses": [[h, c, s] for h, c, s in self.hypotheses]}

    def check(self, config: CompletionGateV2Config | None = None) -> tuple[str, tuple[str, ...]]:
        cfg = config or CompletionGateV2Config()
        missing: list[str] = []
        if self.region_coverage_fraction is None:
            missing.append("region_coverage_fraction")
        if self.underside_like_unresolved is None:
            missing.append("underside_like_unresolved")
        unknown_confidence = [
            f"hypothesis_confidence_unavailable:{hid}"
            for hid, confidence, _ in self.hypotheses if confidence is None
        ]
        if missing or unknown_confidence:
            return EVIDENCE_UNKNOWN, _merge(
                [f"missing_metric:{name}" for name in missing], unknown_confidence
            )
        fails: list[str] = []
        # Region coverage shares the coverage problem above: its denominator is
        # the whole coarse object-box table, free air included, so it measures
        # where the scan went rather than what was reconstructed.  Downgraded to
        # a diagnostic under the default (non-strict) config; the hypothesis and
        # underside checks below stay hard because they are structure evidence,
        # not a coverage ratio.  Presence is still mandatory (checked above).
        diagnostics: list[str] = []
        if self.region_coverage_fraction < cfg.min_region_coverage:
            (fails if cfg.strict_coverage_gate else diagnostics).append(
                f"region_coverage_low:{self.region_coverage_fraction:.3f}")
        unresolved = [
            f"unresolved_high_confidence:{hid}"
            for hid, confidence, supported in self.hypotheses
            if confidence >= cfg.high_confidence and supported is not True
        ]
        if len(unresolved) > cfg.max_unresolved_high_confidence:
            fails.extend(unresolved)
        if self.underside_like_unresolved:
            fails.append("underside_like_unresolved")
        reported = tuple(fails) + tuple(f"non_veto:{reason}" for reason in diagnostics)
        if fails:
            return EVIDENCE_FAIL, reported
        return EVIDENCE_PASS, reported


# --------------------------------------------------------------------------- #
# verdict
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CompletionVerdictV2:
    """One fused verdict; ``allowed`` means "the run may end here".

    ``COMPLETE`` and ``STOP_SATURATED`` both permit ending; every other status
    does not.  ``STOP_SATURATED`` is a stop, never completion: it says no view is
    worth taking, not that the reconstruction is finished.
    """

    status: str
    allowed: bool
    evidence: tuple[Any, ...]
    reasons: tuple[str, ...] = ()
    stable_count: int = 0
    summary: str = ""
    version: str = GATE_VERSION

    def __post_init__(self) -> None:
        if self.status not in VERDICT_STATUSES:
            raise ValueError(f"unknown verdict status {self.status!r}")
        object.__setattr__(self, "evidence", tuple(self.evidence))
        object.__setattr__(self, "reasons", tuple(str(r) for r in self.reasons))
        object.__setattr__(
            self, "allowed",
            bool(self.allowed) and self.status in (VERDICT_COMPLETE, VERDICT_SATURATED),
        )
        object.__setattr__(self, "stable_count", max(0, int(self.stable_count)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version, "status": self.status, "allowed": self.allowed,
            "stable_count": self.stable_count, "summary": self.summary,
            "reasons": list(self.reasons),
            "evidence": [item.as_dict() for item in self.evidence],
        }


# --------------------------------------------------------------------------- #
# gate
# --------------------------------------------------------------------------- #
class CompletionGateV2:
    """Deterministic evidence-fusion gate; the only authority for ``COMPLETE``."""

    def __init__(self, config: CompletionGateV2Config | None = None) -> None:
        if config is None:
            config = CompletionGateV2Config()
        if not isinstance(config, CompletionGateV2Config):
            raise TypeError("CompletionGateV2 requires a CompletionGateV2Config")
        self._config = config
        self._stable_count = 0

    @property
    def config(self) -> CompletionGateV2Config:
        return self._config

    @property
    def stable_count(self) -> int:
        return self._stable_count

    def reset(self) -> None:
        """Forget the stable-confirmation streak (new episode)."""

        self._stable_count = 0

    def _reconcile(self, evidence: Any, cls: type, name: str):
        if evidence is None:
            return cls.from_metrics({}, config=self._config)
        if not isinstance(evidence, cls):
            raise TypeError(f"{name} must be a {cls.__name__}, got {type(evidence).__name__}")
        computed_status, computed_reasons = evidence.check(self._config)
        if evidence.status == EVIDENCE_UNKNOWN:
            return replace(evidence, status=EVIDENCE_UNKNOWN,
                           reasons=_merge(evidence.reasons, computed_reasons))
        if evidence.status == EVIDENCE_FAIL:
            return replace(evidence, status=EVIDENCE_FAIL,
                           reasons=_merge(evidence.reasons, computed_reasons))
        return replace(evidence, status=computed_status,
                       reasons=_merge(computed_reasons, evidence.reasons))

    def evaluate(
        self,
        *,
        coverage: CoverageEvidence | None,
        quality: QualityEvidence | None,
        consistency: ConsistencyEvidence | None,
        residual: ResidualValueEvidence | None,
        structural: StructuralEvidence | None,
        decision_step: int | None,
        budget_exhausted: bool = False,
        execution_failed: bool = False,
    ) -> CompletionVerdictV2:
        cfg = self._config
        evidence = (
            self._reconcile(coverage, CoverageEvidence, "coverage"),
            self._reconcile(quality, QualityEvidence, "quality"),
            self._reconcile(consistency, ConsistencyEvidence, "consistency"),
            self._reconcile(residual, ResidualValueEvidence, "residual"),
            self._reconcile(structural, StructuralEvidence, "structural"),
        )
        names = ("coverage", "quality", "consistency", "residual", "structural")
        step = 0 if decision_step is None else max(0, int(decision_step))

        def verdict(status: str, reasons: Sequence[str], summary: str,
                    stable: int = 0) -> CompletionVerdictV2:
            return CompletionVerdictV2(
                status=status,
                allowed=status in (VERDICT_COMPLETE, VERDICT_SATURATED),
                evidence=evidence,
                reasons=tuple(reasons), stable_count=stable,
                summary=summary)

        # Precedence chain (see the module docstring), highest first:
        #   STOP_BUDGET
        #   > STOP_EXECUTION_FAILURE
        #   > UNCERTAIN              -- any class UNKNOWN (fail closed)
        #   > COMPLETE              -- all five PASS, step >= min, stable rounds
        #   > STOP_SATURATED        -- something FAILED, nothing worth shooting
        #   > BLOCKED               -- something FAILED, no feasible candidate
        #   > INCOMPLETE            -- something FAILED, feasible candidates left
        #                            -- or all-pass but not yet stable
        if budget_exhausted:
            self._stable_count = 0
            return verdict(VERDICT_STOP_BUDGET, ("budget_exhausted_not_completion",),
                           "STOP_BUDGET: the step budget ran out; stopping on budget is "
                           "not completion.")
        if execution_failed:
            self._stable_count = 0
            return verdict(VERDICT_STOP_EXECUTION_FAILURE,
                           ("execution_failed_not_completion",),
                           "STOP_EXECUTION_FAILURE: motion/observation failed; a failed "
                           "robot is not completion.")

        unknown = [(n, e) for n, e in zip(names, evidence) if e.status == EVIDENCE_UNKNOWN]
        if unknown:
            self._stable_count = 0
            reasons: list[str] = []
            for name, item in unknown:
                reasons.append(f"evidence_unknown:{name}")
                reasons.extend(item.reasons)
            return verdict(VERDICT_UNCERTAIN, reasons,
                           "UNCERTAIN: evidence class(es) "
                           + ", ".join(name for name, _ in unknown)
                           + " lack usable evidence; missing evidence is never completion.")

        failed = [(n, e) for n, e in zip(names, evidence) if e.status == EVIDENCE_FAIL]
        if failed:
            self._stable_count = 0
            reasons = []
            for name, item in failed:
                reasons.append(f"evidence_failed:{name}")
                reasons.extend(item.reasons)
            # STOP_SATURATED: something is unmet, but every measured value says
            # another view adds nothing.  It sits after COMPLETE (mutually
            # exclusive: saturation requires an unmet requirement) and before
            # BLOCKED/INCOMPLETE, because "nothing worth doing" is a considered
            # stop rather than a shortage of candidates to try.  No stable-round
            # confirmation is required: this is a stop, not a completion claim.
            saturated = _saturation_reasons(evidence, cfg)
            if saturated is not None:
                return verdict(
                    VERDICT_SATURATED,
                    tuple(reasons) + saturated + ("saturated_not_completion",),
                    "STOP_SATURATED: no high-value unobserved region is left and both "
                    "the best feasible surface gain and the recent surface growth are "
                    "below their maxima, so further views add no value. Saturation is "
                    "not completion: the unmet requirement(s) above still stand.",
                )
            if _feasible_count(evidence[3]) == 0:
                reasons.append("blocked_no_feasible_candidate")
                return verdict(VERDICT_BLOCKED, reasons,
                               "BLOCKED: reconstruction is not complete and no feasible "
                               "candidate can address what remains. Blocked is not completion.")
            return verdict(VERDICT_INCOMPLETE, reasons,
                           "INCOMPLETE: evidence class(es) "
                           + ", ".join(name for name, _ in failed)
                           + " failed while feasible candidates remain; keep scanning.")

        if step < int(cfg.min_decision_steps):
            self._stable_count = 0
            return verdict(VERDICT_INCOMPLETE, (f"decision_step_below_min:{step}",),
                           f"INCOMPLETE: decision_step {step} is below the minimum "
                           f"{int(cfg.min_decision_steps)}; no early saturation claim.")

        self._stable_count += 1
        if self._stable_count < int(cfg.stable_rounds):
            return verdict(VERDICT_INCOMPLETE,
                           (f"awaiting_stable_rounds:{self._stable_count}/"
                            f"{int(cfg.stable_rounds)}",),
                           "INCOMPLETE: all evidence passed but stable confirmation "
                           f"({self._stable_count}/{int(cfg.stable_rounds)}) is incomplete.",
                           stable=self._stable_count)
        return verdict(VERDICT_COMPLETE,
                       ("all_evidence_passed", f"stable_rounds_met:{self._stable_count}"),
                       "COMPLETE: coverage distribution, quality, consistency, residual "
                       "value and structure all passed (GT is not read here).",
                       stable=self._stable_count)


def _feasible_count(evidence: ResidualValueEvidence) -> int | None:
    value = evidence.metrics.get("feasible_candidate_count")
    return None if value is None else max(0, int(value))


def _saturation_reasons(evidence: Sequence[Any],
                        config: CompletionGateV2Config) -> tuple[str, ...] | None:
    """Measured "more views add no value", or ``None`` when it is unproven.

    Needs three measured facts -- no high-value unobserved region, best feasible
    gain at or below ``max_best_gain``, recent growth at or below
    ``max_recent_growth`` -- plus a non-empty feasible pool and a map that clears
    the triviality guard.  An empty pool is ``BLOCKED`` (nothing *can* be done),
    which is a different statement from saturation (nothing is *worth* doing);
    an empty map is ``INCOMPLETE`` (there is no observed surface to be saturated
    with).  Any ``None`` returns ``None``: missing evidence never becomes "zero
    growth".
    """

    coverage, residual = evidence[0], evidence[3]
    high_value = coverage.high_value_unobserved_count
    surface = coverage.surface_voxel_count
    feasible = residual.feasible_candidate_count
    best_gain = residual.best_feasible_surface_gain
    growth = residual.recent_surface_growth_voxels
    if high_value is None or surface is None or feasible is None:
        return None
    if best_gain is None or growth is None:
        return None
    if surface < config.min_surface_voxels:
        return None
    if feasible <= 0.0:
        return None
    if high_value > config.max_high_value_unobserved:
        return None
    if best_gain > config.max_best_gain:
        return None
    if growth > config.max_recent_growth:
        return None
    return (
        f"saturated_high_value_unobserved:{high_value:.0f}",
        f"saturated_best_feasible_gain:{best_gain:.1f}",
        f"saturated_recent_growth:{growth:.1f}",
    )


def _failure_window_count(failed: Any, decision_step: int | None,
                          window: int) -> tuple[float | None, tuple[str, ...]]:
    """Count failures inside ``failure_window_steps`` of the decision step.

    ``failed_candidates`` is an append-only episode log, so its raw length keeps
    one early failure alive for the whole run.  Only entries stamped inside the
    window count.  A missing step, or an unknown decision step, degrades to the
    episode total *with a reason*: an unreadable history must never look quieter
    than the total it summarises.
    """

    if not isinstance(failed, Sequence) or isinstance(failed, (str, bytes)):
        return None, ()
    entries = list(failed)
    total = float(len(entries))
    if decision_step is None:
        return total, (f"failure_window_degraded:unknown_decision_step:{total:.0f}",)
    missing_step = sum(
        1 for entry in entries
        if not isinstance(entry, Mapping) or _number(entry.get("step")) is None)
    if missing_step:
        return total, (f"failure_window_degraded:missing_step:{missing_step}",)
    cutoff = float(decision_step) - float(max(0, int(window)))
    inside = sum(1 for entry in entries if float(_number(entry.get("step"))) >= cutoff)
    return float(inside), ()


# --------------------------------------------------------------------------- #
# snapshot adapter
# --------------------------------------------------------------------------- #
def _payload(snapshot: Any) -> dict[str, Any]:
    if isinstance(snapshot, Mapping):
        return dict(snapshot)
    as_dict = getattr(snapshot, "as_dict", None)
    if callable(as_dict):
        return dict(as_dict())
    raise TypeError("snapshot must be a mapping or expose as_dict()")


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _aggregate(entry: Any) -> float | None:
    if isinstance(entry, Mapping):
        if str(entry.get("availability", "available") or "available").lower() == "unavailable":
            return None
        return _number(entry.get("value"))
    return _number(entry)


def _family_value(evidence: Mapping[str, Any], family: str, *names: str) -> float | None:
    segment = _mapping(evidence.get(family))
    if not segment or segment.get("available") is False:
        return None
    for name in names:
        if name in segment:
            value = _aggregate(segment[name])
            if value is not None:
                return value
    return None


def _index_mean(evidence: Mapping[str, Any], *metrics: str) -> float | None:
    """Unweighted mean over per-patch index records; a proxy, not an aggregate."""

    wanted = set(metrics)
    values: list[float] = []
    for record in _mapping(evidence.get("evidence_index")).values():
        if not isinstance(record, Mapping):
            continue
        kind = str(record.get("evidence_type") or "").strip()
        evidence_id = str(record.get("evidence_id") or "")
        if kind not in wanted and not any(
            evidence_id == metric or evidence_id.endswith(f".{metric}")
            or f".{metric}." in evidence_id for metric in wanted
        ):
            continue
        if str(record.get("availability") or "available").lower() == "unavailable":
            continue
        value = _number(record.get("value"))
        if value is not None:
            values.append(value)
    return sum(values) / float(len(values)) if values else None


_OBSERVED_REGION_STATUSES = frozenset({"WELL_RECONSTRUCTED", "COARSE_OBSERVED", "NEEDS_FINE_SCAN"})


def _region_stats(metadata: Mapping[str, Any], config: CompletionGateV2Config):
    """Derive (unobserved count, high-value unobserved count, coverage)."""

    rows = [row for row in metadata.get("region_index") or () if isinstance(row, Mapping)]
    if not rows:
        return None, None, None
    has_counts = any(_number(row.get("observed_surface_count")) is not None for row in rows)
    has_presence = any(_number(row.get("expected_presence")) is not None for row in rows)
    observed = high_unobserved = 0
    for row in rows:
        count = _number(row.get("observed_surface_count"))
        status = str(row.get("status") or "").strip().upper()
        is_observed = (count is not None and count > 0.0) if has_counts else (
            status in _OBSERVED_REGION_STATUSES)
        if is_observed:
            observed += 1
            continue
        presence = _number(row.get("expected_presence"))
        if presence is not None and presence >= config.high_confidence:
            high_unobserved += 1
    return (float(len(rows) - observed),
            float(high_unobserved) if has_presence else None,
            observed / float(len(rows)))


def _hypotheses(metadata: Mapping[str, Any]) -> tuple[tuple[str, float | None, bool | None], ...]:
    raw = metadata.get("structural_hypotheses")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return ()
    normalized: list[tuple[str, float | None, bool | None]] = []
    for item in raw:
        if isinstance(item, Mapping):
            hypothesis_id = str(item.get("hypothesis_id") or item.get("id") or "?")
            confidence = _number(item.get("confidence"))
            supported = _supported(item.get("supported"))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            values = tuple(item)
            hypothesis_id = str(values[0]) if values else "?"
            confidence = _number(values[1]) if len(values) > 1 else None
            supported = _supported(values[2]) if len(values) > 2 else None
        else:
            continue
        normalized.append((hypothesis_id, confidence, supported))
    return tuple(normalized)


def _underside_unresolved(metadata: Mapping[str, Any],
                          hypotheses: Sequence[tuple[str, float | None, bool | None]],
                          config: CompletionGateV2Config) -> bool:
    explicit = metadata.get("underside_like_unresolved")
    if isinstance(explicit, bool):
        return explicit
    return any(
        "underside" in hypothesis_id.lower() and confidence is not None
        and confidence >= config.high_confidence and supported is not True
        for hypothesis_id, confidence, supported in hypotheses
    )


def _candidate_stats(snapshot: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Feasible-candidate count and the best *trusted* surface gain.

    The gain is the candidate's promise scaled by the source's measured
    calibration factor when the row carries one.  An uncalibrated promise is
    the number the old gate compared against ``max_best_gain``: predictions are
    measured to over-shoot by 5-250x on this stack, so a raw 240-voxel promise
    against a 40-voxel threshold kept the gate at ``INCOMPLETE`` while the map
    was demonstrably finished (2026-11-29 aircraft smoke: best raw promise 236,
    factor 0.035, realised 6-23 voxels/step).
    """

    views = snapshot.get("candidate_views")
    raw = views.get("candidate_list") if isinstance(views, Mapping) else views
    if raw is None:
        return None, None
    candidates = [item for item in raw if isinstance(item, Mapping)]
    if not candidates:
        return 0.0, None
    flags = [item.get("feasible") for item in candidates]
    feasible = None if all(flag is None for flag in flags) else float(
        sum(1 for flag in flags if flag is True))

    def promise(item: Mapping[str, Any]) -> float | None:
        value = _number(item.get("predicted_surface_gain"))
        if value is None:
            value = _number(_mapping(item.get("expected_information_gain")).get("surface_voxels"))
        if value is None:
            return None
        factor = _number(item.get("calibration_factor"))
        if factor is None:
            factor = _number(_mapping(item.get("metadata")).get("calibration_factor"))
        return value if factor is None else value * factor

    gains = [
        value
        for value in (promise(item) for item in candidates if item.get("feasible") is True)
        if value is not None
    ]
    return feasible, (max(gains) if gains else None)


def _recent_growth(snapshot: Mapping[str, Any], window: int = 2):
    history = _mapping(snapshot.get("agent_history"))
    decisions = [item for item in history.get("recent_decisions") or ()
                 if isinstance(item, Mapping)]
    values: list[float] = []
    for entry in reversed(decisions):
        for key in ("actual_new_surface_voxels", "new_surface_voxels"):
            value = _number(entry.get(key))
            if value is not None:
                values.append(value)
                break
        if len(values) >= window:
            break
    if len(values) < window:
        return None, None
    return float(sum(values)), float(window)


def evaluate_from_snapshot(
    snapshot: Mapping[str, Any],
    *,
    config: CompletionGateV2Config | None = None,
    decision_step: int | None = None,
    gate: CompletionGateV2 | None = None,
) -> CompletionVerdictV2:
    """Adapt one scan-state snapshot to the v2 gate.

    Missing values stay ``None`` and become ``UNKNOWN``/``UNCERTAIN``; they are
    never coerced to zero.  A fresh gate starts with ``stable_count == 0``, so a
    single snapshot cannot be ``COMPLETE`` under the default ``stable_rounds=2``;
    pass a persistent ``gate`` to accumulate rounds.
    """

    payload = _payload(snapshot)
    cfg = config or (gate.config if gate is not None else CompletionGateV2Config())
    metadata = _mapping(payload.get("metadata"))
    evidence = _mapping(payload.get("reconstruction_evidence"))
    target = _mapping(payload.get("target_map"))
    task = _mapping(payload.get("task_state"))

    # Resolve the decision step first: the failure window below needs it, and
    # "unknown" must stay distinguishable from an explicit step 0.
    step = decision_step
    step_known = step is not None
    if step is None:
        step = metadata.get("decision_step")
    if step is None:
        step = task.get("completed_steps")
    step_known = step_known or step is not None
    step = 0 if step is None else max(0, int(step))

    surface = _first(_family_value(evidence, "completeness", "surface_voxel_count"),
                     _family_value(evidence, "exploration", "surface_voxels"),
                     target.get("surface_voxels"))
    directional = _family_value(evidence, "completeness", "direction_coverage")
    if directional is None:
        unexplored = _family_value(evidence, "exploration", "unexplored_direction_fraction")
        directional = None if unexplored is None else max(0.0, 1.0 - unexplored)
    unobserved_regions, high_value_regions, region_coverage = _region_stats(metadata, cfg)
    coverage = CoverageEvidence.from_metrics(
        {
            "surface_voxel_count": surface,
            "undone_surface_fraction": _family_value(
                evidence, "exploration", "undone_surface_fraction"),
            "directional_coverage": directional,
            "band_coverage": metadata.get("band_coverage") or {},
            "unobserved_region_count": _first(
                metadata.get("unobserved_region_count"), unobserved_regions),
            "high_value_unobserved_count": _first(
                metadata.get("high_value_unobserved_count"), high_value_regions),
        },
        config=cfg,
    )

    quality = QualityEvidence.from_metrics(
        {
            "well_observed_patch_fraction": _family_value(
                evidence, "completeness", "well_observed_patch_fraction"),
            "sampling_adequacy": _first(
                _family_value(evidence, "completeness", "sampling_adequacy"),
                _index_mean(evidence, "sampling_adequacy")),
            "boundary_fraction": _family_value(evidence, "completeness", "boundary_fraction"),
            "median_support_observations": _first(
                _family_value(evidence, "completeness", "support_observations"),
                _index_mean(evidence, "support_observations")),
            "local_plane_stability_m": _first(
                _family_value(evidence, "reliability", "local_plane_stability_m"),
                _index_mean(evidence, "local_plane_stability_m", "plane_stability_m")),
        },
        config=cfg,
    )

    consistency = ConsistencyEvidence.from_metrics(
        {
            "cross_view_residual_m": _family_value(
                evidence, "reliability", "cross_view_depth_residual_m",
                "cross_view_residual_m"),
            "point_to_plane_residual_m": _family_value(
                evidence, "reliability", "point_to_plane_residual_m"),
            "overlap_ratio": _first(
                _family_value(evidence, "reliability", "overlap_ratio"),
                _index_mean(evidence, "overlap_ratio"),
                (
                    None
                    if _family_value(evidence, "exploration", "undone_surface_fraction") is None
                    else max(
                        0.0,
                        1.0
                        - float(
                            _family_value(
                                evidence, "exploration", "undone_surface_fraction"
                            )
                        ),
                    )
                ),
            ),
            "pose_drift_proxy_m": _first(
                _family_value(evidence, "reliability", "pose_drift_proxy_m"),
                _index_mean(evidence, "pose_drift_proxy_m", "pose_drift_m"),
                _number(metadata.get("pose_drift_proxy_m")),
            ),
            "depth_valid_ratio": _family_value(evidence, "reliability", "depth_valid_ratio"),
        },
        config=cfg,
    )

    feasible, best_gain = _candidate_stats(payload)
    remaining = None
    surface_count = _number(target.get("surface_voxels"))
    done_count = _number(target.get("done_voxels"))
    if surface_count is not None and done_count is not None:
        remaining = max(0.0, surface_count - done_count)
    growth, growth_window = _recent_growth(payload)
    raw_failed = _mapping(payload.get("agent_history")).get("failed_candidates")
    recent_failures, failure_notes = _failure_window_count(
        raw_failed, step if step_known else None, cfg.failure_window_steps)
    residual = ResidualValueEvidence.from_metrics(
        {
            "feasible_candidate_count": feasible,
            "best_feasible_surface_gain": best_gain,
            "remaining_surface_voxels": remaining,
            "recent_surface_growth_voxels": growth,
            "growth_window": growth_window,
            "recent_failure_count": recent_failures,
        },
        config=cfg,
    )
    if failure_notes:
        residual = replace(residual, reasons=_merge(residual.reasons, failure_notes))

    hypotheses = _hypotheses(metadata)
    structural = StructuralEvidence.from_metrics(
        {
            "hypotheses": hypotheses,
            "region_coverage_fraction": _first(
                metadata.get("region_coverage_fraction"), region_coverage),
            "underside_like_unresolved": _underside_unresolved(metadata, hypotheses, cfg),
        },
        config=cfg,
    )

    budget = bool(task.get("budget_exhausted")) if isinstance(
        task.get("budget_exhausted"), bool) else False
    remaining_budget = _number(task.get("remaining_budget"))
    if remaining_budget is not None and remaining_budget <= 0.0:
        budget = True
    # The loop stamps ``metadata.budget_exhausted`` when either the step budget
    # or the wall-clock budget ran out (see AgentScanLoopV2._completion_v2_report),
    # so the snapshot can carry exhaustion that ``task_state`` never saw.  It
    # stays a STOP_BUDGET: budget exhaustion is never completion.
    for holder in (metadata, payload):
        if isinstance(holder.get("budget_exhausted"), bool):
            budget = bool(holder["budget_exhausted"]) or budget

    execution_failed = payload.get("execution_failed")
    if not isinstance(execution_failed, bool):
        execution_failed = metadata.get("execution_failed")
    execution_failed = bool(execution_failed) if isinstance(execution_failed, bool) else False

    active_gate = gate if gate is not None else CompletionGateV2(cfg)
    return active_gate.evaluate(
        coverage=coverage, quality=quality, consistency=consistency, residual=residual,
        structural=structural, decision_step=step, budget_exhausted=budget,
        execution_failed=execution_failed,
    )

def load_completion_gate_v2(path):
    """Load a JSON threshold file into a frozen config.

    The file is an explicit, auditable configuration; a missing or malformed
    file is an error, never a silent fallback to defaults.  Unknown *keys* are
    rejected, but a key the file predates (e.g. a threshold file written before
    ``strict_coverage_gate`` / ``failure_window_steps`` existed) keeps loading
    with its dataclass default.
    """

    import json
    from pathlib import Path

    target = Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("completion v2 config must be a JSON object")
    allowed = set(CompletionGateV2Config.__dataclass_fields__)
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown completion v2 config keys: {unknown}")
    return CompletionGateV2Config(**data)
