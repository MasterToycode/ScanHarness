"""Deterministic stop guard for the M3-2 decision loop (batch 2).

The guard answers one question: *may the episode end here, and if so why?*
It reads only the frozen evidence summaries carried by a
:class:`~agent_harness.vlm_contracts.ScanContext` plus counters the caller
already owns.  It never reads ground truth, never queries the map, never
touches the robot and never emits motion/control output.  ``allowed`` is True
for exactly one status, ``OPERATIONALLY_COMPLETE``: every other ending is
reported, but not blessed as completion.

Rule order (first match wins; the order is the contract):

1. ``budget_exhausted`` (or ``remaining_steps <= 0``) -> ``STOP_BUDGET``.
   A budget ending is **not** completion.
2. ``recent_execution_failures >= max_recent_failures`` ->
   ``STOP_EXECUTION_FAILURE``.
3. ``no_feasible_candidates`` or ``feasible_candidate_count <= 0`` ->
   ``STOP_NO_FEASIBLE_VIEW``.
4. Any completion metric missing/unavailable -> ``STOP_UNCERTAIN``: the guard
   refuses to claim completion from evidence it could not read.
5. All completion thresholds met -> ``OPERATIONALLY_COMPLETE``, ``allowed=True``.
6. Otherwise ``CONTINUE``, with the failing thresholds named in
   ``blocking_conditions``.

Metrics come from ``context.evidence[family].aggregates``.  One aggregate entry
may be a ``{"value": ..., "unit": ..., "availability": ...}`` mapping, a bare
number, or a ``MetricValue``-like object.  ``value=None`` or
``availability=unavailable`` means the metric is missing; a malformed entry is
also treated as missing (and noted in ``report.evidence``) instead of raising.
Values are never invented: a metric that cannot be read is never compared as if
it were 0.

Extensions beyond the written spec (real needs, documented here):

* ``remaining_steps <= 0`` counts as budget exhaustion even when the caller
  forgot ``budget_exhausted=True``: with no step left the episode ends on budget,
  and the guard must not report anything else.
* ``MetricValue``-like aggregate objects (``.value`` / ``.availability``) are
  accepted because :mod:`agent_harness.evidence.builder` produces those and a
  context builder may pass them through before JSON serialisation.
* A metric that is listed in ``EvidenceSummary.unavailable_metrics`` is treated
  as missing even if its aggregate still carries a number: the explicit
  declaration wins.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .evidence.contracts import Availability

__all__ = [
    "StopGuardConfig",
    "StopStatus",
    "StopReport",
    "StopGuard",
]


#: ``(metric_id, evidence_family)`` pairs required before completion may be
#: claimed.  The first five are the "quality metrics" of rule 4; the two frontier
#: counts are required as well because rule 5 cannot be verified without them.
_COMPLETION_METRICS: tuple[tuple[str, str], ...] = (
    ("completeness_score", "completeness"),
    ("reliability_score", "reliability"),
    ("undone_surface_fraction", "exploration"),
    ("unexplored_direction_fraction", "exploration"),
    ("unreliable_patch_fraction", "reliability"),
    ("surface_frontier_voxels", "exploration"),
    ("free_unknown_frontier_voxels", "exploration"),
)

_FAMILY_ORDER: tuple[str, ...] = ("completeness", "reliability", "exploration")

_RULE_ORDER = (
    "budget > execution_failure > no_feasible_view > evidence_available > "
    "complete > continue"
)


@dataclass(frozen=True)
class StopGuardConfig:
    """Initial engineering parameters for the M3-2 batch-2 stop gate.

    Every number below is a **starting engineering value**, not a calibrated
    one.  The values were chosen from the batch-1 evidence scales and the
    M2-B4 coverage experience; no episode sweep has fitted them.  Treat them as
    defaults to re-tune once batch-2 runs exist, and record the values used in
    every experiment report.

    Completion thresholds (rule 5; all must hold):

    * ``min_completeness_score = 0.75`` -- ``completeness_score`` is a 0..1
      ratio (``completeness.score.v1``); >= 0.75 means most of the observed
      surface is supported in enough directions.  Boundary passes (>=).
    * ``min_reliability_score = 0.60`` -- ``reliability_score`` is a 0..1 ratio
      (``reliability.score.v1``); >= 0.60 keeps a majority of patches
      defensible against cross-view / point-to-plane residuals.  Boundary
      passes (>=).
    * ``max_undone_surface_fraction = 0.10`` -- share of surfaced voxels with
      zero observations (``exploration.undone_fraction.v1``); <= 0.10.
    * ``max_unexplored_direction_fraction = 0.15`` -- share of the 26 viewing
      directions still unexplored (``exploration.unexplored_directions.v1``),
      0..1; <= 0.15.
    * ``max_unreliable_patch_fraction = 0.10`` -- share of patches whose status
      is unreliable; <= 0.10.
    * ``max_surface_frontier_voxels = 200`` -- surface voxels still adjacent to
      unknown space; <= 200.
    * ``max_free_unknown_frontier_voxels = 5000`` -- free-space unknown frontier
      voxels; <= 5000.  Free space is rarely pruned early, so this bound is
      deliberately looser than the surface one.
    * ``max_best_candidate_gain_below = 5.0`` -- completion also requires that
      the best predicted candidate gain is either unknown (``None``) or
      strictly below this bound.  The name is read literally ("below"): a gain
      of 5.0 or more means some view is still predicted to buy something, so the
      guard refuses to call the scan complete.

    Operational window (rule 2):

    * ``recent_failure_window = 5`` -- the caller should count execution
      failures over the last five decision steps.  The guard records this value
      in its evidence (it cannot re-count history) and compares the passed
      counter against ``max_recent_failures``.
    * ``max_recent_failures = 2`` -- >= this many failures in that window stops
      the episode as ``STOP_EXECUTION_FAILURE``.
    """

    min_completeness_score: float = 0.75
    min_reliability_score: float = 0.60
    max_undone_surface_fraction: float = 0.10
    max_unexplored_direction_fraction: float = 0.15
    max_unreliable_patch_fraction: float = 0.10
    max_surface_frontier_voxels: float = 200.0
    max_free_unknown_frontier_voxels: float = 5000.0
    max_best_candidate_gain_below: float = 5.0
    recent_failure_window: int = 5
    max_recent_failures: int = 2

    def __post_init__(self) -> None:
        for name in (
            "min_completeness_score",
            "min_reliability_score",
            "max_undone_surface_fraction",
            "max_unexplored_direction_fraction",
            "max_unreliable_patch_fraction",
            "max_surface_frontier_voxels",
            "max_free_unknown_frontier_voxels",
            "max_best_candidate_gain_below",
        ):
            value = getattr(self, name)
            bad_type = not isinstance(value, (int, float)) or isinstance(value, bool)
            if bad_type or not math.isfinite(float(value)):
                raise ValueError(f"StopGuardConfig.{name} must be a finite number, got {value!r}")
        if self.recent_failure_window < 1:
            raise ValueError("StopGuardConfig.recent_failure_window must be >= 1")
        if self.max_recent_failures < 0:
            raise ValueError("StopGuardConfig.max_recent_failures must be >= 0")


class StopStatus(str, enum.Enum):
    """Why the guard reached its verdict.  Only ``OPERATIONALLY_COMPLETE`` allows stopping."""

    CONTINUE = "CONTINUE"
    OPERATIONALLY_COMPLETE = "OPERATIONALLY_COMPLETE"
    STOP_BUDGET = "STOP_BUDGET"
    STOP_NO_FEASIBLE_VIEW = "STOP_NO_FEASIBLE_VIEW"
    STOP_EXECUTION_FAILURE = "STOP_EXECUTION_FAILURE"
    STOP_UNCERTAIN = "STOP_UNCERTAIN"


@dataclass(frozen=True)
class StopReport:
    """One guard verdict plus the evidence it was derived from.

    ``allowed`` is True only for ``OPERATIONALLY_COMPLETE``.  ``metrics_used``
    holds the seven completion metrics and ``best_candidate_gain`` (``None``
    where missing).  ``unavailable_metrics`` merges the families' declared
    unavailable ids with the metrics this guard could not read.  ``evidence`` is
    a flat, human-readable audit trail; it is never empty.
    ``blocking_conditions`` is filled for ``CONTINUE`` (failing thresholds) and
    ``STOP_UNCERTAIN`` (missing metrics); the operational stops
    (``STOP_BUDGET`` / ``STOP_EXECUTION_FAILURE`` / ``STOP_NO_FEASIBLE_VIEW``)
    explain themselves in ``summary``/``reasons`` and leave it empty.
    """

    status: StopStatus
    allowed: bool
    summary: str
    reasons: tuple[str, ...] = ()
    blocking_conditions: tuple[str, ...] = ()
    metrics_used: dict[str, float | None] = field(default_factory=dict)
    unavailable_metrics: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly view (additive; the trace writer uses this)."""

        return {
            "status": self.status.value,
            "allowed": bool(self.allowed),
            "summary": self.summary,
            "reasons": list(self.reasons),
            "blocking_conditions": list(self.blocking_conditions),
            "metrics_used": dict(self.metrics_used),
            "unavailable_metrics": list(self.unavailable_metrics),
            "evidence": list(self.evidence),
        }


class StopGuard:
    """Applies the rule table to one decision point.  Pure, deterministic, no I/O."""

    def __init__(self, config: StopGuardConfig | None = None) -> None:
        self._config = config if config is not None else StopGuardConfig()

    @property
    def config(self) -> StopGuardConfig:
        return self._config

    def evaluate(
        self,
        context: Any,
        *,
        remaining_steps: int,
        feasible_candidate_count: int,
        best_candidate_gain: float | None,
        recent_execution_failures: int,
        budget_exhausted: bool = False,
        no_feasible_candidates: bool = False,
    ) -> StopReport:
        """Classify the decision point; never raises, including on malformed input.

        ``context`` is expected to be a
        :class:`~agent_harness.vlm_contracts.ScanContext`, but any object with a
        readable ``evidence`` mapping is accepted.  Malformed metrics become
        "missing" (rule 4), never a crash and never a made-up value.
        """

        cfg = self._config
        notes: list[str] = []

        remaining, coerced = _coerce_int(remaining_steps, 0)
        if coerced:
            notes.append("coerced remaining_steps -> 0")
        feasible, coerced = _coerce_int(feasible_candidate_count, 0)
        if coerced:
            notes.append("coerced feasible_candidate_count -> 0")
        failures, coerced = _coerce_int(recent_execution_failures, 0)
        if coerced:
            notes.append("coerced recent_execution_failures -> 0")
        gain, gain_bad = _coerce_float(best_candidate_gain)
        if gain_bad:
            notes.append("best_candidate_gain unreadable -> treated as unknown")

        view = _read_evidence(context)
        notes.extend(view.notes)
        values = dict(view.values)

        missing = tuple(name for name, _ in _COMPLETION_METRICS if values.get(name) is None)
        unavailable = _dedupe(list(view.unavailable) + list(missing))

        metrics_used: dict[str, float | None] = {name: values.get(name) for name, _ in _COMPLETION_METRICS}
        metrics_used["best_candidate_gain"] = gain

        evidence = _evidence_lines(
            cfg, values, remaining, feasible, failures, gain, budget_exhausted,
            no_feasible_candidates, unavailable, notes,
        )

        # Rule 1 -- budget.  A budget ending is terminal but is NOT completion.
        if budget_exhausted or remaining <= 0:
            return StopReport(
                status=StopStatus.STOP_BUDGET,
                allowed=False,
                summary=(
                    "Budget exhausted: the episode is ending because no step remains. "
                    "This is NOT completion -- no completion threshold was used to end the scan."
                ),
                reasons=("budget_exhausted", "not_completion"),
                blocking_conditions=(),
                metrics_used=metrics_used,
                unavailable_metrics=unavailable,
                evidence=tuple(evidence),
            )

        # Rule 2 -- repeated execution failure.
        if failures >= cfg.max_recent_failures:
            return StopReport(
                status=StopStatus.STOP_EXECUTION_FAILURE,
                allowed=False,
                summary=(
                    f"Execution failure limit reached ({failures} failures in a window of "
                    f"{cfg.recent_failure_window}, max {cfg.max_recent_failures}). "
                    "Stopping is not a completion claim."
                ),
                reasons=(
                    "recent_execution_failures",
                    f"{failures} >= max_recent_failures {cfg.max_recent_failures}",
                ),
                blocking_conditions=(),
                metrics_used=metrics_used,
                unavailable_metrics=unavailable,
                evidence=tuple(evidence),
            )

        # Rule 3 -- nothing left that can be executed.
        if no_feasible_candidates or feasible <= 0:
            return StopReport(
                status=StopStatus.STOP_NO_FEASIBLE_VIEW,
                allowed=False,
                summary=(
                    f"No feasible view remains (feasible_candidate_count={feasible}, "
                    f"no_feasible_candidates={bool(no_feasible_candidates)}). "
                    "Stopping is not a completion claim."
                ),
                reasons=("no_feasible_candidates", f"feasible_candidate_count={feasible}"),
                blocking_conditions=(),
                metrics_used=metrics_used,
                unavailable_metrics=unavailable,
                evidence=tuple(evidence),
            )

        # Rule 4 -- evidence the guard needs is missing: refuse to conclude.
        if missing:
            return StopReport(
                status=StopStatus.STOP_UNCERTAIN,
                allowed=False,
                summary=(
                    "STOP_UNCERTAIN: refusing to claim completion because required evidence "
                    f"is missing ({', '.join(missing)}). An unavailable metric is never "
                    "treated as passing."
                ),
                reasons=tuple(f"missing_metric:{name}" for name in missing) + ("not_a_completion_claim",),
                blocking_conditions=tuple(f"missing metric: {name}" for name in missing),
                metrics_used=metrics_used,
                unavailable_metrics=unavailable,
                evidence=tuple(evidence),
            )

        # Rule 5 -- completion only when every threshold passes.
        failures_list = _completion_failures(cfg, values, gain)
        if not failures_list:
            return StopReport(
                status=StopStatus.OPERATIONALLY_COMPLETE,
                allowed=True,
                summary="OPERATIONALLY_COMPLETE: all completion thresholds passed on available evidence.",
                reasons=("all_completion_thresholds_met",),
                blocking_conditions=(),
                metrics_used=metrics_used,
                unavailable_metrics=unavailable,
                evidence=tuple(evidence),
            )

        # Rule 6 -- keep scanning; name what still blocks completion.
        return StopReport(
            status=StopStatus.CONTINUE,
            allowed=False,
            summary=(
                f"CONTINUE: {len(failures_list)} completion threshold(s) not met; keep scanning."
            ),
            reasons=("completion_thresholds_not_met",),
            blocking_conditions=tuple(failures_list),
            metrics_used=metrics_used,
            unavailable_metrics=unavailable,
            evidence=tuple(evidence),
        )


# --------------------------------------------------------------------- reading


@dataclass(frozen=True)
class _EvidenceView:
    values: dict[str, float | None]
    unavailable: tuple[str, ...]
    notes: tuple[str, ...]


def _read_evidence(context: Any) -> _EvidenceView:
    """Read the seven completion metrics; malformed input becomes missing, never an error."""

    values: dict[str, float | None] = {name: None for name, _ in _COMPLETION_METRICS}
    unavailable: list[str] = []
    notes: list[str] = []
    try:
        families = _evidence_map(context)
        if families is None:
            notes.append("evidence missing: context has no readable evidence mapping")
            return _EvidenceView(values, (), tuple(notes))

        for family in _FAMILY_ORDER:
            try:
                summary = families.get(family)
            except Exception as exc:  # noqa: BLE001 - hostile mapping: report, never raise
                notes.append(f"evidence family unreadable ({family}): {type(exc).__name__}")
                continue
            if summary is None:
                notes.append(f"evidence family absent: {family}")
                continue

            try:
                unavailable.extend(_declared_unavailable(summary))
            except Exception as exc:  # noqa: BLE001
                notes.append(f"unavailable_metrics unreadable ({family}): {type(exc).__name__}")

            aggregates = _aggregates_of(summary)
            if aggregates is None:
                notes.append(f"aggregates unreadable: {family}")
                continue

            for name, owner in _COMPLETION_METRICS:
                if owner != family:
                    continue
                try:
                    if name not in aggregates:
                        continue  # absent: stays missing, rule 4 handles it
                    value, problem = _coerce_metric(aggregates[name])
                except Exception as exc:  # noqa: BLE001
                    value, problem = None, f"unreadable ({type(exc).__name__})"
                values[name] = value
                if problem:
                    notes.append(f"metric {family}.{name}: {problem}")
    except Exception as exc:  # noqa: BLE001 - the guard must never raise on a context
        notes.append(f"evidence unreadable: {type(exc).__name__}")
        return _EvidenceView(values, (), tuple(notes))

    # An explicit "unavailable" declaration wins over a numeric aggregate.
    declared = set(unavailable)
    for name, owner in _COMPLETION_METRICS:
        if name in declared or f"{owner}.{name}" in declared:
            if values[name] is not None:
                notes.append(f"metric {owner}.{name}: declared unavailable, value discarded")
            values[name] = None
    return _EvidenceView(values, tuple(_dedupe(unavailable)), tuple(notes))


def _evidence_map(context: Any) -> Mapping[str, Any] | None:
    evidence = getattr(context, "evidence", None)
    if evidence is None and isinstance(context, Mapping):
        evidence = context.get("evidence")
    return evidence if isinstance(evidence, Mapping) else None


def _aggregates_of(summary: Any) -> Mapping[str, Any] | None:
    aggregates = getattr(summary, "aggregates", None)
    if aggregates is None and isinstance(summary, Mapping):
        aggregates = summary.get("aggregates")
    return aggregates if isinstance(aggregates, Mapping) else None


def _declared_unavailable(summary: Any) -> list[str]:
    declared = getattr(summary, "unavailable_metrics", None)
    if declared is None and isinstance(summary, Mapping):
        declared = summary.get("unavailable_metrics")
    if isinstance(declared, (str, bytes)) or not isinstance(declared, Iterable):
        return []
    return [text for text in (str(item).strip() for item in declared) if text]


def _coerce_metric(entry: Any) -> tuple[float | None, str | None]:
    """Return ``(value, problem)``; ``value=None`` means "missing"."""

    availability: Any = None
    raw: Any = entry
    if isinstance(entry, Mapping):
        raw = entry.get("value")
        availability = entry.get("availability")
    elif hasattr(entry, "value") and hasattr(entry, "availability"):
        raw = entry.value
        availability = entry.availability

    state = _availability_state(availability)
    if state == "unavailable":
        return None, "availability=unavailable"
    if state == "unknown":
        return None, f"unrecognised availability {availability!r}"
    if raw is None:
        return None, "value is None"
    if isinstance(raw, bool):
        return None, "value is a bool, not a number"
    if isinstance(raw, (str, bytes)):
        return None, f"value is a {type(raw).__name__}, not a number"
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None, f"value is not numeric ({type(raw).__name__})"
    if not math.isfinite(number):
        return None, "value is not finite"
    return number, None


def _availability_state(value: Any) -> str:
    """Map an availability field to ``available`` / ``unavailable`` / ``unknown``."""

    if value is None:
        return "available"
    if isinstance(value, Availability):
        return "unavailable" if value is Availability.UNAVAILABLE else "available"
    text = getattr(value, "value", value)
    if not isinstance(text, str):
        return "unknown"
    lowered = text.strip().lower()
    if lowered == Availability.UNAVAILABLE.value:
        return "unavailable"
    if lowered in (Availability.AVAILABLE.value, Availability.DEGRADED.value):
        return "available"
    return "unknown"


# ------------------------------------------------------------------ formatting


def _completion_failures(
    cfg: StopGuardConfig,
    values: Mapping[str, float | None],
    best_gain: float | None,
) -> list[str]:
    checks: tuple[tuple[str, str, float], ...] = (
        ("completeness_score", "min", cfg.min_completeness_score),
        ("reliability_score", "min", cfg.min_reliability_score),
        ("undone_surface_fraction", "max", cfg.max_undone_surface_fraction),
        ("unexplored_direction_fraction", "max", cfg.max_unexplored_direction_fraction),
        ("unreliable_patch_fraction", "max", cfg.max_unreliable_patch_fraction),
        ("surface_frontier_voxels", "max", cfg.max_surface_frontier_voxels),
        ("free_unknown_frontier_voxels", "max", cfg.max_free_unknown_frontier_voxels),
    )
    failures: list[str] = []
    for name, kind, threshold in checks:
        value = values.get(name)
        if value is None:
            failures.append(f"{name} unavailable")
        elif kind == "min" and value < threshold:
            failures.append(f"{name}={_fmt(value)} < {_fmt(threshold)}")
        elif kind == "max" and value > threshold:
            failures.append(f"{name}={_fmt(value)} > {_fmt(threshold)}")
    if best_gain is not None and best_gain >= cfg.max_best_candidate_gain_below:
        failures.append(
            f"best_candidate_gain={_fmt(best_gain)} >= {_fmt(cfg.max_best_candidate_gain_below)} "
            "(a view is still predicted to buy something)"
        )
    return failures


def _evidence_lines(
    cfg: StopGuardConfig,
    values: Mapping[str, float | None],
    remaining: int,
    feasible: int,
    failures: int,
    best_gain: float | None,
    budget_exhausted: bool,
    no_feasible_candidates: bool,
    unavailable: tuple[str, ...],
    notes: Iterable[str],
) -> list[str]:
    lines = [
        f"rule_order: {_RULE_ORDER}",
        f"remaining_steps={remaining}",
        f"budget_exhausted={bool(budget_exhausted)}",
        f"recent_execution_failures={failures} (window {cfg.recent_failure_window}, max {cfg.max_recent_failures})",
        f"feasible_candidate_count={feasible}",
        f"no_feasible_candidates={bool(no_feasible_candidates)}",
        f"best_candidate_gain={_fmt(best_gain)} (complete only if < {_fmt(cfg.max_best_candidate_gain_below)})",
        (
            "thresholds: completeness>=" + _fmt(cfg.min_completeness_score)
            + f", reliability>={_fmt(cfg.min_reliability_score)}"
            + f", undone<={_fmt(cfg.max_undone_surface_fraction)}"
            + f", unexplored<={_fmt(cfg.max_unexplored_direction_fraction)}"
            + f", unreliable<={_fmt(cfg.max_unreliable_patch_fraction)}"
            + f", surface_frontier<={_fmt(cfg.max_surface_frontier_voxels)}"
            + f", free_unknown_frontier<={_fmt(cfg.max_free_unknown_frontier_voxels)}"
        ),
    ]
    for name, _ in _COMPLETION_METRICS:
        lines.append(f"{name}={_fmt(values.get(name))}")
    lines.extend(f"unavailable: {item}" for item in unavailable)
    lines.extend(f"note: {text}" for text in notes if text)
    return lines


def _fmt(value: float | None) -> str:
    return "None" if value is None else f"{value:.6g}"


# --------------------------------------------------------------------- helpers


def _coerce_int(value: Any, default: int) -> tuple[int, bool]:
    try:
        return int(value), False
    except (TypeError, ValueError):
        return default, True


def _coerce_float(value: Any) -> tuple[float | None, bool]:
    if value is None:
        return None, False
    if isinstance(value, bool):
        return None, True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, True
    if not math.isfinite(number):
        return None, True
    return number, False


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
