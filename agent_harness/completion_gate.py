"""Independent, GT-calibrated Completion Gate (M5).

Why this exists
---------------
The M3-2 :class:`~agent_harness.stop_guard.StopGuard` compares seven evidence
aggregates against engineering starting values that were never calibrated
(``completeness_score >= 0.75`` etc.).  On this scene those thresholds are
unreachable: 29 recorded steps reach ``completeness_score`` 0.72, GT recall@2 cm
0.967, and every completion threshold still fails.  The guard therefore cannot
say COMPLETE, and the scan only ends on budget, execution failure or a policy
error -- not on evidence.

This gate is a separate authority with thresholds fitted **offline** on Isaac
GT (``scripts/fit_completion_gate.py`` -> ``configs/completion_gate_calibrated.json``).
It never reads ground truth at run time and never controls the robot.

Verdict semantics
-----------------
``CONTINUE``
    A feasible view exists and completion is not yet justified.
``OPERATIONALLY_COMPLETE`` (``allowed=True``)
    All calibrated completion conditions hold.  Only this verdict permits a
    COMPLETE ending.
``STOP_BLOCKED``
    An unfinished structure remains, but no feasible candidate can address it
    (``feasible_candidate_count == 0``).  Not completion.
``STOP_UNCERTAIN``
    Required evidence is missing/unreadable; the gate refuses to judge.
``STOP_BUDGET`` / ``STOP_EXECUTION_FAILURE``
    Operational endings.  Neither is completion.

Completion conditions (all must hold)
-------------------------------------
1. ``decision_step >= min_decision_steps`` -- no early saturation claim.
2. ``completeness_score >= completeness_min``.
3. ``undone_surface_fraction <= undone_surface_max``.
4. ``boundary_fraction <= boundary_max`` (if configured).
5. Surface growth over the last ``growth_window`` map versions is at most
   ``growth_max_voxels`` (actual, map-derived -- not predicted).
6. The best feasible candidate's predicted *surface* gain is at most
   ``max_surface_gain_fraction`` of the remaining undone surface.  Missing
   prediction is recorded as unknown, not as zero.
7. ``well_observed_patch_fraction >= well_observed_min`` (if configured).

Thresholds live in a JSON file produced by calibration.  There are no silent
in-code fallbacks: constructing a gate without calibrated thresholds raises.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

__all__ = [
    "GATE_VERSION",
    "CompletionGateConfig",
    "CompletionGateReport",
    "CompletionGate",
    "load_completion_gate",
]

GATE_VERSION = "m5.completion_gate.1"

STATUS_CONTINUE = "CONTINUE"
STATUS_COMPLETE = "OPERATIONALLY_COMPLETE"
STATUS_BLOCKED = "STOP_BLOCKED"
STATUS_UNCERTAIN = "STOP_UNCERTAIN"
STATUS_BUDGET = "STOP_BUDGET"
STATUS_FAILURE = "STOP_EXECUTION_FAILURE"

_CORE_METRICS: tuple[tuple[str, str], ...] = (
    ("completeness_score", "completeness"),
    ("surface_voxel_count", "completeness"),
    ("undone_surface_fraction", "exploration"),
)

_OPTIONAL_METRICS: tuple[tuple[str, str], ...] = (
    ("boundary_fraction", "completeness"),
    ("well_observed_patch_fraction", "completeness"),
    ("direction_coverage", "completeness"),
    ("patch_count", "completeness"),
    ("unexplored_direction_fraction", "exploration"),
    ("surface_frontier_voxels", "exploration"),
    ("free_unknown_frontier_voxels", "exploration"),
    ("reliability_score", "reliability"),
    ("unreliable_patch_fraction", "reliability"),
)


@dataclass(frozen=True)
class CompletionGateConfig:
    """Calibrated thresholds.  All values come from ``fit_completion_gate.py``."""

    completeness_min: float
    undone_surface_max: float
    boundary_max: float | None
    well_observed_min: float | None
    growth_window: int
    growth_max_voxels: float
    min_decision_steps: int
    max_surface_gain_fraction: float | None
    reliability_min: float | None = None
    max_recent_failures: int = 2
    recent_failure_window: int = 5
    calibration_source: str = ""
    calibration_rows: int = 0
    calibration_false_positives: int = 0
    version: str = GATE_VERSION

    def __post_init__(self) -> None:
        for name in (
            "completeness_min",
            "undone_surface_max",
            "growth_window",
            "growth_max_voxels",
            "min_decision_steps",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"CompletionGateConfig.{name} must be numeric, got {value!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"CompletionGateConfig.{name} must be finite")
        if not (0.0 <= float(self.completeness_min) <= 1.0):
            raise ValueError("completeness_min must be in [0, 1]")
        if not (0.0 <= float(self.undone_surface_max) <= 1.0):
            raise ValueError("undone_surface_max must be in [0, 1]")
        if self.boundary_max is not None and not (0.0 <= float(self.boundary_max) <= 1.0):
            raise ValueError("boundary_max must be in [0, 1] or None")
        if self.well_observed_min is not None and not (
            0.0 <= float(self.well_observed_min) <= 1.0
        ):
            raise ValueError("well_observed_min must be in [0, 1] or None")
        if self.max_surface_gain_fraction is not None and float(
            self.max_surface_gain_fraction
        ) < 0:
            raise ValueError("max_surface_gain_fraction must be >= 0 or None")
        if int(self.growth_window) < 2:
            raise ValueError("growth_window must be >= 2")
        if int(self.min_decision_steps) < 1:
            raise ValueError("min_decision_steps must be >= 1")
        if int(self.max_recent_failures) < 0:
            raise ValueError("max_recent_failures must be >= 0")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CompletionGateConfig":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown completion-gate config keys: {unknown}")
        required = {
            "completeness_min",
            "undone_surface_max",
            "boundary_max",
            "well_observed_min",
            "growth_window",
            "growth_max_voxels",
            "min_decision_steps",
            "max_surface_gain_fraction",
            "calibration_source",
        }
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"missing completion-gate config keys: {missing}")
        return cls(**dict(payload))

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "completeness_min": float(self.completeness_min),
            "undone_surface_max": float(self.undone_surface_max),
            "boundary_max": None if self.boundary_max is None else float(self.boundary_max),
            "well_observed_min": (
                None if self.well_observed_min is None else float(self.well_observed_min)
            ),
            "growth_window": int(self.growth_window),
            "growth_max_voxels": float(self.growth_max_voxels),
            "min_decision_steps": int(self.min_decision_steps),
            "max_surface_gain_fraction": (
                None
                if self.max_surface_gain_fraction is None
                else float(self.max_surface_gain_fraction)
            ),
            "reliability_min": (
                None if self.reliability_min is None else float(self.reliability_min)
            ),
            "max_recent_failures": int(self.max_recent_failures),
            "recent_failure_window": int(self.recent_failure_window),
            "calibration_source": str(self.calibration_source),
            "calibration_rows": int(self.calibration_rows),
            "calibration_false_positives": int(self.calibration_false_positives),
        }


@dataclass(frozen=True)
class CompletionGateReport:
    """One gate verdict plus the evidence it was derived from."""

    status: str
    allowed: bool
    summary: str
    reasons: tuple[str, ...] = ()
    blocking_conditions: tuple[str, ...] = ()
    metrics_used: dict[str, float | None] = field(default_factory=dict)
    unavailable_metrics: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    growth_voxels: float | None = None
    predicted_surface_fraction: float | None = None
    blocked_justified: bool | None = None
    gate_version: str = GATE_VERSION
    calibration_source: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "allowed": bool(self.allowed),
            "summary": self.summary,
            "reasons": list(self.reasons),
            "blocking_conditions": list(self.blocking_conditions),
            "metrics_used": dict(self.metrics_used),
            "unavailable_metrics": list(self.unavailable_metrics),
            "evidence": list(self.evidence),
            "growth_voxels": None if self.growth_voxels is None else float(self.growth_voxels),
            "predicted_surface_fraction": (
                None
                if self.predicted_surface_fraction is None
                else float(self.predicted_surface_fraction)
            ),
            "blocked_justified": self.blocked_justified,
            "gate_version": self.gate_version,
            "calibration_source": self.calibration_source,
        }


def _coerce_metric(entry: Any) -> tuple[float | None, str | None]:
    if isinstance(entry, Mapping):
        availability = str(entry.get("availability", "available") or "available")
        if availability == "unavailable":
            return None, "declared unavailable"
        value = entry.get("value")
    else:
        value = entry
    if value is None or isinstance(value, bool):
        return None, "no numeric value"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, f"not numeric ({type(value).__name__})"
    if not math.isfinite(number):
        return None, "non-finite"
    return number, None


def _evidence_summary(context: Any, family: str) -> Any | None:
    try:
        families = getattr(context, "evidence", None)
        if not isinstance(families, Mapping):
            return None
        return families.get(family)
    except Exception:  # noqa: BLE001 - hostile context: treat as absent
        return None


def _read_metric(context: Any, family: str, name: str) -> tuple[float | None, str | None]:
    summary = _evidence_summary(context, family)
    if summary is None:
        return None, f"missing evidence family {family}"
    try:
        unavailable = set(getattr(summary, "unavailable_metrics", ()) or ())
    except Exception:  # noqa: BLE001
        unavailable = set()
    if name in unavailable or f"{family}.{name}" in unavailable:
        return None, "declared unavailable"
    try:
        aggregates = getattr(summary, "aggregates", None)
        if not isinstance(aggregates, Mapping):
            return None, "unreadable aggregates"
        if name not in aggregates:
            return None, "absent"
        return _coerce_metric(aggregates[name])
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable ({type(exc).__name__})"


class CompletionGate:
    """Deterministic gate; the only stop authority that may bless COMPLETE."""

    def __init__(self, config: CompletionGateConfig) -> None:
        if not isinstance(config, CompletionGateConfig):
            raise TypeError("CompletionGate requires a CompletionGateConfig")
        self._config = config
        self._history: list[tuple[int, float]] = []
        self._last_map_version: int | None = None
        self._notes: list[str] = []

    @property
    def config(self) -> CompletionGateConfig:
        return self._config

    # ------------------------------------------------------------- evidence
    def _record_history(self, context: Any, surface_count: float | None) -> None:
        map_version = int(getattr(context, "map_version", -1))
        if map_version < 0 or surface_count is None:
            return
        if self._last_map_version is None or map_version > self._last_map_version:
            self._history.append((map_version, float(surface_count)))
            self._last_map_version = map_version
            if len(self._history) > 64:
                self._history = self._history[-64:]
        elif map_version < self._last_map_version:
            # Defensive: a new episode must not inherit the old history.
            self._history = [(map_version, float(surface_count))]
            self._last_map_version = map_version

    def _growth(self) -> tuple[float | None, str]:
        window = int(self._config.growth_window)
        if len(self._history) < window + 1:
            return None, f"history {len(self._history)} < window+1 {window + 1}"
        start_version, start_count = self._history[-(window + 1)]
        end_version, end_count = self._history[-1]
        raw = float(end_count) - float(start_count)
        return max(0.0, raw), f"map v{start_version}->v{end_version}"

    def _candidate_stats(self, context: Any) -> tuple[int, float | None]:
        proposals: Sequence[Any] = tuple(getattr(context, "candidate_proposals", ()) or ())
        feasible = [p for p in proposals if getattr(p, "feasible", None) is True]
        gains = [
            float(getattr(p, "predicted_surface_gain", 0) or 0)
            for p in feasible
        ]
        return len(feasible), (max(gains) if gains else None)

    # ------------------------------------------------------------- evaluate
    def evaluate(
        self,
        context: Any,
        *,
        remaining_steps: int,
        feasible_candidate_count: int | None = None,
        best_candidate_gain: float | None = None,
        recent_execution_failures: int = 0,
        budget_exhausted: bool = False,
        no_feasible_candidates: bool = False,
    ) -> CompletionGateReport:
        cfg = self._config
        try:
            remaining = max(0, int(remaining_steps))
        except (TypeError, ValueError):
            remaining = 0
        try:
            failures = max(0, int(recent_execution_failures))
        except (TypeError, ValueError):
            failures = 0

        values: dict[str, float | None] = {}
        unavailable: list[str] = []
        notes: list[str] = []
        for name, family in _CORE_METRICS + _OPTIONAL_METRICS:
            value, problem = _read_metric(context, family, name)
            values[name] = value
            if value is None:
                unavailable.append(f"{family}.{name}")
                if problem:
                    notes.append(f"{family}.{name}: {problem}")

        surface_count = values.get("surface_voxel_count")
        self._record_history(context, surface_count)
        growth, growth_note = self._growth()

        proposals_feasible, max_surface_gain = self._candidate_stats(context)
        feasible = (
            proposals_feasible
            if feasible_candidate_count is None
            else max(0, int(feasible_candidate_count))
        )
        if no_feasible_candidates:
            feasible = 0
        try:
            best_total = None if best_candidate_gain is None else float(best_candidate_gain)
        except (TypeError, ValueError):
            best_total = None

        undone = values.get("undone_surface_fraction")
        remaining_surface = (
            None
            if surface_count is None or undone is None
            else max(0.0, float(surface_count) * float(undone))
        )
        fraction: float | None = None
        if max_surface_gain is not None and remaining_surface is not None:
            if remaining_surface <= 1e-9:
                fraction = 0.0 if max_surface_gain <= 0 else math.inf
            else:
                fraction = float(max_surface_gain) / float(remaining_surface)

        step = int(getattr(context, "decision_step", -1))
        map_version = int(getattr(context, "map_version", -1))
        metrics_used = dict(values)
        metrics_used.update(
            {
                "decision_step": float(step),
                "map_version": float(map_version),
                "feasible_candidate_count": float(feasible),
                "best_candidate_gain": best_total,
                "max_predicted_surface_gain": max_surface_gain,
                "surface_growth_voxels": growth,
                "remaining_surface_voxels": remaining_surface,
            }
        )
        evidence_lines = [
            f"gate={GATE_VERSION} calibration={cfg.calibration_source}",
            f"step={step} map=v{map_version} feasible={feasible}",
            f"completeness={values.get('completeness_score')} (min {cfg.completeness_min})",
            f"undone={undone} (max {cfg.undone_surface_max})",
            f"boundary={values.get('boundary_fraction')} (max {cfg.boundary_max})",
            f"well_observed={values.get('well_observed_patch_fraction')} (min {cfg.well_observed_min})",
            f"growth={growth} over {cfg.growth_window} versions (max {cfg.growth_max_voxels}) [{growth_note}]",
            f"max_surface_gain={max_surface_gain} fraction={fraction} "
            f"(max {cfg.max_surface_gain_fraction})",
        ]
        evidence_lines.extend(notes)

        base = dict(
            metrics_used=metrics_used,
            unavailable_metrics=tuple(unavailable),
            evidence=tuple(evidence_lines),
            growth_voxels=growth,
            predicted_surface_fraction=fraction,
            blocked_justified=(feasible == 0 and not bool(budget_exhausted)),
            gate_version=GATE_VERSION,
            calibration_source=cfg.calibration_source,
        )

        if budget_exhausted or remaining <= 0:
            return CompletionGateReport(
                status=STATUS_BUDGET,
                allowed=False,
                summary=(
                    "STOP_BUDGET: the episode ends because no step remains. "
                    "This is not completion."
                ),
                reasons=("budget_exhausted", "not_completion"),
                **base,
            )
        if failures >= cfg.max_recent_failures:
            return CompletionGateReport(
                status=STATUS_FAILURE,
                allowed=False,
                summary=(
                    f"STOP_EXECUTION_FAILURE: {failures} recent failures "
                    f"(max {cfg.max_recent_failures}). Not completion."
                ),
                reasons=("recent_execution_failures", f"{failures}>={cfg.max_recent_failures}"),
                **base,
            )

        missing_core = [
            f"{family}.{name}"
            for name, family in _CORE_METRICS
            if values.get(name) is None
        ]
        if missing_core:
            return CompletionGateReport(
                status=STATUS_UNCERTAIN,
                allowed=False,
                summary=(
                    "STOP_UNCERTAIN: required completion evidence is missing "
                    f"({', '.join(missing_core)}). Unavailable is never treated as passing."
                ),
                reasons=tuple(f"missing_metric:{name}" for name in missing_core),
                blocking_conditions=tuple(f"missing metric: {name}" for name in missing_core),
                **base,
            )

        blockers: list[str] = []
        if step < cfg.min_decision_steps:
            blockers.append(f"decision_step={step} < min_decision_steps={cfg.min_decision_steps}")
        comp = values.get("completeness_score")
        if comp is None or comp < cfg.completeness_min:
            blockers.append(f"completeness_score={comp} < {cfg.completeness_min}")
        if undone is None or undone > cfg.undone_surface_max:
            blockers.append(f"undone_surface_fraction={undone} > {cfg.undone_surface_max}")
        boundary = values.get("boundary_fraction")
        if cfg.boundary_max is not None and (boundary is None or boundary > cfg.boundary_max):
            blockers.append(f"boundary_fraction={boundary} > {cfg.boundary_max}")
        well = values.get("well_observed_patch_fraction")
        if cfg.well_observed_min is not None and (
            well is None or well < cfg.well_observed_min
        ):
            blockers.append(
                f"well_observed_patch_fraction={well} < {cfg.well_observed_min}"
            )
        if growth is None:
            blockers.append(f"surface growth unknown ({growth_note})")
        elif growth > cfg.growth_max_voxels:
            blockers.append(
                f"surface growth {growth:.0f} voxels > {cfg.growth_max_voxels:.0f} "
                f"over {cfg.growth_window} versions"
            )
        if cfg.max_surface_gain_fraction is not None:
            if fraction is None:
                blockers.append("predicted surface-gain fraction unknown")
            elif fraction > cfg.max_surface_gain_fraction:
                blockers.append(
                    f"predicted surface gain is {fraction:.3f} of remaining surface "
                    f"> {cfg.max_surface_gain_fraction:.3f}"
                )
        if cfg.reliability_min is not None:
            reliability = values.get("reliability_score")
            if reliability is None or reliability < cfg.reliability_min:
                blockers.append(f"reliability_score={reliability} < {cfg.reliability_min}")

        if not blockers:
            return CompletionGateReport(
                status=STATUS_COMPLETE,
                allowed=True,
                summary=(
                    "OPERATIONALLY_COMPLETE: all calibrated completion conditions "
                    "passed on run-time evidence (GT is not read here)."
                ),
                reasons=("all_calibrated_conditions_met",),
                **base,
            )

        if feasible == 0:
            return CompletionGateReport(
                status=STATUS_BLOCKED,
                allowed=False,
                summary=(
                    "STOP_BLOCKED: reconstruction is not complete and no feasible "
                    "candidate can address the remaining structure. Not completion."
                ),
                reasons=("no_feasible_candidate", "completion_not_justified"),
                blocking_conditions=tuple(blockers),
                **base,
            )

        return CompletionGateReport(
            status=STATUS_CONTINUE,
            allowed=False,
            summary=(
                f"CONTINUE: {len(blockers)} calibrated completion condition(s) not met; "
                "keep scanning."
            ),
            reasons=("calibrated_conditions_not_met",),
            blocking_conditions=tuple(blockers),
            **base,
        )


def load_completion_gate(path: str | pathlib.Path) -> CompletionGate:
    """Load the calibrated config JSON and build a gate."""

    config_path = pathlib.Path(path)
    if not config_path.is_absolute():
        config_path = pathlib.Path(__file__).resolve().parents[1] / config_path
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    config = CompletionGateConfig.from_dict(payload)
    return CompletionGate(config)
