"""Conservative completion controller for M3-1.

The controller is an **adviser, not a decider**.  ``run_scan_episode`` keeps its
own termination semantics (``STOP_BUDGET`` / ``STOP_LOW_GAIN`` /
``STOP_NO_FEASIBLE_VIEW`` / ``STOP_EXECUTION_FAILURE`` / ``STOP_POLICY``) and
this module never talks to the runner.  With the default
``allow_complete=False`` the report always has ``stop_allowed=False``; when the
map really is complete it still says ``STOP_COMPLETE`` so a reader can see the
evidence, but the episode is not authorised to stop on that basis.

``stop_allowed`` is only granted for ``STOP_COMPLETE``.  Budget exhaustion,
sensor failure and "no feasible candidate" are reported as ``status``/``basis``
so the caller can see why the controller advised a stop, but stopping for them
stays the runner's own decision (``m2b/platform/runner.py`` keeps
``STOP_BUDGET``/``STOP_EXECUTION_FAILURE``/``STOP_NO_FEASIBLE_VIEW``).

Completion is judged from belief-map queries only —
``get_unknown_regions()``, ``get_unresolved_regions()`` and
``get_map_summary()`` — plus task counters on
:class:`~agent_harness.contracts.AgentStateSnapshot`.  Ground truth is never
read: this file does not even import an evaluator.

``MapSummary.est_coverage`` is **not** used as a completion criterion.  In the
existing map it means ``n_done / n_surface`` — "share of already discovered
surface that is done" — which overestimates ground-truth visible coverage by
about 19 pp (M2-B4, 24 steps: 0.5683 vs 0.37382).  It is copied into the
evidence together with ``est_coverage_basis`` so nobody mistakes it for
coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from .contracts import (
    AgentStateSnapshot,
    CompletionBasis,
    CompletionReport,
    EpisodeStatus,
)

_DECISION_TABLE = "sensor_healthy > map_complete > budget_exhausted > no_feasible_candidates > RUNNING"


@dataclass(frozen=True)
class _Assessment:
    complete: bool
    reasons: tuple[str, ...]
    evidence: Mapping[str, Any] = field(default_factory=dict)


class ConservativeCompletionController:
    """Suggests (never enforces) that a scan may be declared complete."""

    def __init__(self, *, allow_complete: bool = False) -> None:
        self._allow_complete = bool(allow_complete)

    @property
    def allow_complete(self) -> bool:
        return self._allow_complete

    def evaluate(
        self,
        *,
        belief_map,
        agent_state: AgentStateSnapshot | None,
        budget_exhausted: bool = False,
        sensor_healthy: bool = True,
        feasible_candidates: int | None = None,
    ) -> CompletionReport:
        """Assess the episode; ``stop_allowed`` is only True with ``allow_complete``."""
        feasible_count: int | None
        if feasible_candidates is None:
            feasible_count = None
        else:
            feasible_count = int(feasible_candidates)
            if feasible_count < 0:
                raise ValueError("feasible_candidates must be >= 0 or None")

        assessment = self._assess(belief_map, agent_state)
        evidence: dict[str, Any] = {
            "allow_complete": self._allow_complete,
            "sensor_healthy": bool(sensor_healthy),
            "budget_exhausted": bool(budget_exhausted),
            "feasible_candidates": feasible_count,
            "decision_table": _DECISION_TABLE,
        }
        if agent_state is not None:
            evidence["episode_status"] = _enum_value(getattr(agent_state, "episode_status", None))
            evidence["decision_step"] = int(getattr(agent_state, "decision_step", 0))
            evidence["motion_step"] = int(getattr(agent_state, "motion_step", 0))
            evidence["valid_observation_count"] = int(getattr(agent_state, "valid_observation_count", 0))
            evidence["invalid_observation_count"] = int(getattr(agent_state, "invalid_observation_count", 0))
        evidence.update(assessment.evidence)

        status, basis, reasons = self._classify(
            assessment,
            sensor_healthy=bool(sensor_healthy),
            budget_exhausted=bool(budget_exhausted),
            feasible_candidates=feasible_count,
        )
        if not self._allow_complete:
            if status is not EpisodeStatus.RUNNING:
                reasons = reasons + ("completion_not_allowed",)
            if status is not EpisodeStatus.STOP_COMPLETE:
                status = EpisodeStatus.RUNNING
        stop_allowed = bool(self._allow_complete and status is EpisodeStatus.STOP_COMPLETE)
        return CompletionReport(
            status=status,
            stop_allowed=stop_allowed,
            basis=basis,
            reasons=tuple(reasons),
            evidence=evidence,
        )

    # ---------------------------------------------------------------- private
    def _classify(
        self,
        assessment: _Assessment,
        *,
        sensor_healthy: bool,
        budget_exhausted: bool,
        feasible_candidates: int | None,
    ) -> tuple[EpisodeStatus, CompletionBasis, tuple[str, ...]]:
        if not sensor_healthy:
            return EpisodeStatus.STOP_SENSOR_FAILURE, CompletionBasis.SENSOR, ("sensor_unhealthy",)
        if assessment.complete:
            return (
                EpisodeStatus.STOP_COMPLETE,
                CompletionBasis.COMPLETION_CONTROLLER,
                ("map_complete", "no_unknown_regions", "no_unresolved_regions"),
            )
        if budget_exhausted:
            return EpisodeStatus.STOP_BUDGET, CompletionBasis.BUDGET, ("budget_exhausted",) + assessment.reasons
        if feasible_candidates is not None and feasible_candidates <= 0:
            return EpisodeStatus.STOP_BLOCKED, CompletionBasis.BLOCKED, ("no_feasible_candidates",) + assessment.reasons
        return EpisodeStatus.RUNNING, CompletionBasis.NONE, assessment.reasons

    def _assess(self, belief_map, agent_state: AgentStateSnapshot | None) -> _Assessment:
        if belief_map is None:
            return _Assessment(False, ("belief_map_unavailable",), {"map_summary": None})

        try:
            unknown = tuple(belief_map.get_unknown_regions())
            unresolved = tuple(belief_map.get_unresolved_regions())
            summary_obj = belief_map.get_map_summary()
        except Exception as exc:  # noqa: BLE001 - report, never crash the episode loop
            return _Assessment(
                False,
                (f"belief_query_failed: {type(exc).__name__}: {exc}",),
                {"map_summary": None},
            )

        summary = _as_mapping(summary_obj)
        n_surface = int(summary.get("n_surface", 0) or 0)
        valid_observations: int | None = None
        reasons: list[str] = []
        if len(unknown):
            reasons.append(f"unknown_regions={len(unknown)}")
        if len(unresolved):
            reasons.append(f"unresolved_regions={len(unresolved)}")
        if n_surface <= 0:
            reasons.append("map_has_no_surface")
        if agent_state is not None:
            valid_observations = int(getattr(agent_state, "valid_observation_count", 0) or 0)
            if valid_observations <= 0:
                reasons.append("no_valid_observations")

        evidence = {
            "map_summary": summary,
            "n_surface": n_surface,
            "n_done": int(summary.get("n_done", 0) or 0),
            "n_frontier": int(summary.get("n_frontier", 0) or 0),
            "est_coverage": _finite_or_none(summary.get("est_coverage")),
            "est_coverage_basis": (
                "done_over_discovered_surface: n_done / n_surface in the belief map; "
                "NOT ground-truth visible coverage and not a completion criterion"
            ),
            "unknown_region_count": len(unknown),
            "unresolved_region_count": len(unresolved),
            "unknown_region_ids": [region.region_id for region in unknown],
            "unresolved_region_ids": [region.region_id for region in unresolved],
            "has_valid_observations": None if valid_observations is None else valid_observations > 0,
        }
        return _Assessment(not reasons, tuple(reasons), evidence)


# ------------------------------------------------------------------ helpers


def _as_mapping(value) -> dict[str, Any]:
    if hasattr(value, "as_dict"):
        return dict(value.as_dict())
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"map summary must expose as_dict() or be a mapping, got {type(value).__name__}")


def _enum_value(value) -> Any:
    return None if value is None else getattr(value, "value", value)


def _finite_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
