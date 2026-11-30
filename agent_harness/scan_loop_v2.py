"""M3-2.2 live agent loop: world state -> snapshot -> decision -> validation -> execution.

The loop is the integration point of the unified world model.  Every step:

1. takes the current observation, builds the reconstruction evidence for the
   current (fused) map version,
2. asks the global viewpoint manager for candidates,
3. updates the three-layer :class:`WorldState`,
4. builds the frozen :class:`ScanStateSnapshot` (the only thing a policy sees),
5. asks the policy for a :class:`ScanDecisionV2`, validates it independently,
6. executes executable decisions through the legacy executor + wired motion
   backend (``SELECT_VIEW`` / ``REVISIT_REGION``), re-deciding once on
   ``EXPAND_CANDIDATES``, and sending stop proposals through the StopGuard,
7. fuses the new frame, records every artifact into the session, and repeats.

Nothing here reads ground truth.  The loop does not import Isaac Sim; it talks
to the simulator object it is given.
"""

from __future__ import annotations

import inspect
import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .decisions import (
    DecisionAction,
    DecisionActionSpec,
    DecisionValidator,
    ScanDecisionV2,
    ValidationResult,
    make_decision,
)
from .gain_calibration import SourceCalibration
from .motion_safety import filter_pool_for_base_attitude, pre_execution_safety
from .scan_context_bridge import snapshot_to_scan_context, v2_to_legacy_decision
from .world.types import WorldState

_TERMINAL_OK = "STOP_COMPLETE"
_TERMINAL_BUDGET = "STOP_BUDGET"
_TERMINAL_FAILURE = "STOP_EXECUTION_FAILURE"
_TERMINAL_NO_VIEW = "STOP_NO_FEASIBLE_VIEW"
_TERMINAL_UNCERTAIN = "STOP_UNCERTAIN"
_TERMINAL_BLOCKED = "STOP_BLOCKED"
_TERMINAL_ERROR = "STOP_ERROR"
_TERMINAL_SIM = "STOP_SIMULATOR"
#: The model API refused to serve us (quota, 429, billing).  Distinct from
#: ``STOP_ERROR`` because nothing about the *scan* failed: the operator ran out of
#: allowance, so the episode stops instead of burning simulator time on fallbacks.
_TERMINAL_QUOTA = "STOP_QUOTA"
#: A model-call budget stop (quota safety valve); never a completion claim.
_TERMINAL_API_BUDGET = "STOP_API_BUDGET"
#: Statuses that mean the move did not happen -- a safety gate must know.
_FAILED_EXECUTION_STATUSES = frozenset(
    {"execution_failed", "failed", "timeout", "invalid_observation", "safety_stopped"}
)


def _stale_pose_reference(record: Any) -> bool | None:
    """Whether ``record`` ended without refreshing the cached camera pose.

    The four-transform self-check compares live FK against the camera pose cached
    at the last *fusion*.  Any step that ends without a new map version --
    refused, infeasible, failed, no-op -- leaves that reference stale by exactly
    the small motion it still caused, which is not evidence about the robot.

    Measured 2026-11-30 (gate2, aircraft_full): an ``infeasible`` revisit left
    ``max_abs_delta_m = 0.0270`` m with the base 1.8 mm and 0.29 deg from its
    cached pose; the gate read that as ``robot_state_degraded`` and ended a
    healthy episode at decision step 35.  ``None`` means there is no previous
    step to judge.
    """

    if record is None:
        return None
    if str(getattr(record, "execution_status", "") or "") != "executed_ok":
        return True
    try:
        return int(record.map_version_after) <= int(record.map_version_before)
    except (TypeError, ValueError):
        return True

_QUOTA_MARKERS = (
    "429",
    "insufficient_quota",
    "quota",
    "usage limit has been reached",
    "out of its allowance",
    "rate limit",
    "rate_limit",
)


def _looks_like_quota_error(message: str) -> bool:
    """True when a policy exception means "the API will not answer", not "the model erred"."""

    text = str(message or "").lower()
    return any(marker in text for marker in _QUOTA_MARKERS)

_EXECUTABLE = (DecisionAction.SELECT_VIEW, DecisionAction.REVISIT_REGION)

#: M5: consecutive validator rejections of the policy's own decision after which
#: the loop stops asking the model for that step and executes the best feasible
#: candidate directly.  ``LoopConfigV2`` may override it with a
#: ``validator_fallback_after`` field; the config dataclass lives outside this
#: module, so the default travels as a module constant.
VALIDATOR_FALLBACK_AFTER = 3

#: M5 decision hygiene: consecutive ``structural`` validator rejections (the
#: snapshot has no such target, see ``decisions.STRUCTURAL_REJECTION_CODES``)
#: after which another model call cannot change the answer.  Two are enough:
#: the first rejection already proved the target missing, the second confirms
#: the retry; a third paid call would be rejected identically.
_STRUCTURAL_REJECTION_LIMIT = 2

#: How many recent fallback picks are remembered so the "best feasible candidate"
#: is never re-executed while the pool is unchanged.
_FALLBACK_REPEAT_WINDOW = 6


@dataclass(frozen=True)
class _RegionProbe:
    """Camera-aiming hint for a RegionGrid sector, independent of SURFACE."""

    region_id: str
    point_world: tuple[float, float, float]
    directions: tuple[tuple[float, float, float], ...]
    priority: float

#: D1 P0-5 / M5: the one spelling used for the persisted prediction error.  The
#: sign is ``predicted - actual`` (positive means the candidate promised more
#: new surface than the step actually delivered).  Both sides are the discovery
#: objective: ``predicted_new_surface_voxels`` vs. the fused ``new_surface_voxels``.
#: The earlier definition subtracted ``predicted_surface_gain`` -- the frontier
#: *completion* count -- from newly discovered voxels, which compared two
#: different objectives (a chair read 95 promised vs. 0 delivered for that
#: reason alone), so that difference was not a prediction error.
_PREDICTION_ERROR_DEFINITION = "PREDICTED_NEW_SURFACE_MINUS_ACTUAL_NEW_SURFACE_VOXELS"


def _calibration_key(candidate: Any) -> str:
    """Ledger key for one executed candidate: ``source`` plus view family.

    Calibrating per source alone cannot demote a *family* that systematically
    over-promises: on the 2026-11-29 chair run every candidate in the legacy pool
    shares the source ``legacy_m2b1_pool``, so the far ``overview`` views that
    promised 1514 new voxels and delivered 197 kept their full ranking weight
    forever.  The family (``pool_family`` / ``kind`` metadata) is a view-shape
    group that exists for every object, so keying on it stays object-agnostic.
    """

    source = str(getattr(candidate, "source", "") or "")
    metadata = getattr(candidate, "metadata", None) or {}
    family = ""
    if isinstance(metadata, Mapping):
        family = str(metadata.get("pool_family") or metadata.get("family") or "")
    if family:
        return f"{source}|{family}"
    return source


def _needs_server_decision_id(decision_id: object) -> bool:
    """True when a policy did not mint its id from the episode id space."""

    text = str(decision_id or "")
    # Only ``dec_...`` strings prove the id came from the episode id space;
    # any policy-chosen name is replaced before it reaches disk.
    return not text.startswith("dec_")

#: Executor statuses that mean "this candidate did not produce a usable view".
_FAILED_STATUSES = frozenset({"execution_failed", "infeasible", "rejected"})

#: A candidate that failed to execute is unselectable for this many *decision
#: steps*.  Motion failures are often transient (a timeout, one base pose where
#: IK refuses), so the window expires and the candidate may be retried.  The
#: chair episode died because the same rejected candidate was re-selected three
#: times in a row instead of being cooled down.
_FAILED_CANDIDATE_COOLDOWN_STEPS = 3

#: ``CandidatePool.diagnostics`` key that keeps the cooldown eviction auditable.
_FAILED_CANDIDATE_COOLDOWN_KEY = "failed_candidate_cooldown"

#: Completion-gate verdict for "gain and growth saturated, but not complete".
#: A literal, not an import: the gate module is changed in parallel and the loop
#: must not depend on a constant that may not exist yet.
_GATE_SATURATED_STATUS = "STOP_SATURATED"

#: Completion-gate verdict for "the scanner's own yield collapsed while the
#: unobserved frontier stayed flat".  Also a stop, also never a completion; kept
#: separate from SATURATED so the episode record says which reason fired.
_GATE_NO_PROGRESS_STATUS = "STOP_NO_PROGRESS"

#: Every gate verdict that ends the run without claiming completion.
_GATE_STOP_VERDICTS = (_GATE_SATURATED_STATUS, _GATE_NO_PROGRESS_STATUS)


def _failed_candidate_history(
    failed_candidates: Sequence[Any],
) -> dict[str, dict[str, Any]]:
    """Normalise ``agent_history.failed_candidates`` to ``{id: {step, reason}}``.

    The latest failure wins: when a candidate failed at step 5 *and* step 6,
    the cooldown is counted from step 6.  An entry without a step keeps
    ``step=None`` and is treated as "window unknown" by the filter.
    """

    history: dict[str, dict[str, Any]] = {}
    for item in failed_candidates or ():
        if isinstance(item, Mapping):
            raw_id = item.get("candidate_id")
            raw_step = item.get("step")
            raw_reason = item.get("reason")
        elif isinstance(item, str):
            raw_id, raw_step, raw_reason = item, None, None
        else:
            continue
        candidate_id = "" if raw_id is None else str(raw_id)
        if not candidate_id:
            continue
        try:
            failed_step: int | None = None if raw_step is None else int(raw_step)
        except (TypeError, ValueError):
            failed_step = None
        previous = history.get(candidate_id)
        if previous is None or (
            failed_step is not None
            and (previous["step"] is None or failed_step >= int(previous["step"]))
        ):
            history[candidate_id] = {
                "step": failed_step,
                "reason": "" if raw_reason is None else str(raw_reason)[:400],
            }
    return history


def _cooling_failed_candidates(
    failed_candidates: Sequence[Any],
    current_step: int | None,
) -> dict[str, dict[str, Any]]:
    """Failed candidates still inside their cooldown at ``current_step``.

    A failure recorded at step ``s`` blocks steps ``s + 1 .. s + N`` (N =
    ``_FAILED_CANDIDATE_COOLDOWN_STEPS``); step ``s`` itself is unaffected
    because the failure is only recorded after that step's decision.  An entry
    with no step cannot be windowed and stays blocked, which is the historical
    "never retry" behaviour.
    """

    try:
        step: int | None = None if current_step is None else int(current_step)
    except (TypeError, ValueError):
        step = None
    cooling: dict[str, dict[str, Any]] = {}
    for candidate_id, entry in _failed_candidate_history(failed_candidates).items():
        failed_step = entry["step"]
        if step is None or failed_step is None:
            cooling[candidate_id] = entry
            continue
        elapsed = step - int(failed_step)
        if 0 < elapsed <= _FAILED_CANDIDATE_COOLDOWN_STEPS:
            cooling[candidate_id] = entry
    return cooling


def _apply_failed_candidate_cooldown(
    pool: Any,
    failed_candidates: Sequence[Any],
    current_step: int | None,
) -> Any:
    """Return the pool without candidates still cooling down after a failure.

    Survivors keep their order, ids and ``feasible`` flags: the only change is
    that a candidate which just failed cannot be picked again for
    ``_FAILED_CANDIDATE_COOLDOWN_STEPS`` decision steps.  Evicted ids (with the
    step that failed) go to ``pool.diagnostics`` so the drop survives into the
    persisted candidate artifact.  The input pool is never mutated; when
    nothing is cooling the pool is returned unchanged.
    """

    if pool is None or not failed_candidates:
        return pool
    candidates = tuple(getattr(pool, "candidates", ()) or ())
    if not candidates:
        return pool
    cooling = _cooling_failed_candidates(failed_candidates, current_step)
    if not cooling:
        return pool
    ids = [str(getattr(candidate, "candidate_id", "")) for candidate in candidates]
    kept = tuple(
        candidate for candidate, candidate_id in zip(candidates, ids) if candidate_id not in cooling
    )
    if len(kept) == len(candidates):
        return pool
    try:
        step_label: int | None = None if current_step is None else int(current_step)
    except (TypeError, ValueError):
        step_label = None
    dropped = [
        {
            "candidate_id": candidate_id,
            "failed_step": cooling[candidate_id]["step"],
            "reason": cooling[candidate_id]["reason"],
        }
        for candidate_id in ids
        if candidate_id in cooling
    ]
    diagnostics = dict(getattr(pool, "diagnostics", None) or {})
    diagnostics[_FAILED_CANDIDATE_COOLDOWN_KEY] = {
        "current_step": step_label,
        "cooldown_steps": int(_FAILED_CANDIDATE_COOLDOWN_STEPS),
        "dropped": dropped,
        "dropped_count": len(dropped),
    }
    try:
        return replace(pool, candidates=kept, diagnostics=diagnostics)
    except TypeError:  # pragma: no cover - exotic pool type
        return pool


@dataclass(frozen=True)
class _ExpandError:
    """Structured EXPAND failure: the exception type survives to the caller."""

    error_type: str
    message: str

    def __str__(self) -> str:
        return f"{self.error_type}: {self.message}"


@dataclass(frozen=True)
class LoopConfigV2:
    """Budgets and safety valves for the v2 loop (YAML-overridable)."""

    max_steps: int = 12
    max_policy_errors: int = 3
    #: M5: cross-step validator rejections before the loop stops asking the model
    #: and decides locally from the calibrated pool.  Capped by
    #: ``max_policy_errors`` so a tighter error budget cannot terminate first.
    validator_fallback_after: int = VALIDATOR_FALLBACK_AFTER
    max_consecutive_failures: int = 3
    max_non_moving_steps: int = 4
    max_expansions_per_step: int = 1
    stop_guard_mode: str = "enforce"  # shadow | budget | enforce
    fuse_after_execution: bool = True
    observation_history: int = 8
    candidate_limit: int = 72
    fallback_on_denied_stop: bool = True
    #: M4-2: when a live policy proposes STOP_COMPLETE and StopGuard denies it,
    #: feed the denial back and keep scanning instead of ending the episode.
    continue_on_denied_stop: bool = False
    #: M5: independent calibrated completion gate.  "off" preserves the old
    #: StopGuard-only behaviour; "shadow" records the gate verdict on every
    #: step without changing termination; "enforce" lets the gate declare
    #: completion, refuses an unjustified STOP_BLOCKED and terminates after
    #: ``completion_gate_blocked_streak`` consecutive justified BLOCKED steps.
    completion_gate_mode: str = "off"
    completion_gate_blocked_streak: int = 2
    #: M5 coarse-to-fine: independent three-part gate (global structure, local
    #: quality, exploration saturation).  It can only declare COMPLETE when the
    #: calibrated gate also agrees; budget/feasibility never satisfy it.
    coarse_completion_mode: str = "off"
    coarse_completion_blocked_streak: int = 2
    #: External watchdog only: when wall-clock time exceeds this budget the
    #: episode ends as STOP_BUDGET (never as completion).
    wall_clock_budget_s: float | None = None
    #: ``> 0`` stops the episode once the policy has spent this many model calls.
    max_api_calls: int = 0
    #: M4-2.2A: write the unified per-step record (sensor/robot/reconstruction/
    #: environment/decisions/motion) under the episode session directory.
    record_steps: bool = False
    #: M4-2.2A: episode-scoped map checkpoint cadence (deltas in between).
    recording_checkpoint_every: int = 5
    #: M4-2.2A: run the content-level session verifier when the episode ends.
    integrity_check: bool = False
    #: M4-2.2C: mirror each fused frame into a passive coarse+fine map (C1).
    multires_mirror: bool = False
    #: R3/R2/R4: pre-motion safety gate, drifting-capture rejection and the
    #: candidate-pool attitude filter.  Enabled by default: these only ever
    #: *refuse* unsafe motion, never change a safe trajectory.
    safety_gate_enabled: bool = True
    max_base_tilt_deg: float = 12.0
    #: R4: mark candidates infeasible when the base attitude is unsafe.  Kept
    #: separable so the gate itself can be exercised with a feasible pool.
    pool_safety_enabled: bool = True
    #: D1 P0-1: bind candidates to regions and publish the 48-row region
    #: index.  Off by default: existing snapshots stay byte-identical.
    region_binding_enabled: bool = False
    #: M5: object-agnostic spatial representation.  When enabled the region
    #: index/candidates come from a generic OBB grid + Fibonacci view sectors
    #: instead of the fuselage-specific band table.
    generic_spatial_enabled: bool = False
    generic_cell_m: float = 0.10
    generic_max_cells_per_axis: int = 6
    generic_direction_count: int = 12
    generic_min_direction_coverage: float = 0.40
    generic_max_remaining_high_value: int = 12
    generic_max_coarse_expansions: int = 2
    #: M5: five-evidence completion gate (coverage/quality/consistency/
    #: residual value/structural evidence).  Independent of the VLM.
    completion_v2_mode: str = "off"
    completion_v2_stable_rounds: int = 2
    #: D1 P0-2: attach geometry_hash/pool_version/geometry_changed to the
    #: candidates a policy sees.  Off by default.
    candidate_identity_enabled: bool = False
    #: D1 P1-1: append one schema-valid experience-ledger entry per executed
    #: step.  Off by default; writes nothing when no directory is given.
    experience_ledger_enabled: bool = False
    experience_ledger_dir: str | None = None

    def __post_init__(self) -> None:
        if self.stop_guard_mode not in ("shadow", "budget", "enforce"):
            raise ValueError(f"unknown stop_guard_mode: {self.stop_guard_mode!r}")
        if self.completion_gate_mode not in ("off", "shadow", "enforce"):
            raise ValueError(f"unknown completion_gate_mode: {self.completion_gate_mode!r}")
        if self.coarse_completion_mode not in ("off", "shadow", "enforce"):
            raise ValueError(
                f"unknown coarse_completion_mode: {self.coarse_completion_mode!r}"
            )
        if self.completion_v2_mode not in ("off", "shadow", "enforce"):
            raise ValueError(f"unknown completion_v2_mode: {self.completion_v2_mode!r}")
        # ``max_steps <= 0`` means no step cap: termination must come from the
        # calibrated gate / StopGuard or an explicit external watchdog, never
        # from a fixed step count (the M5 experiment requirement).
        if not isinstance(self.max_steps, int):
            raise ValueError("max_steps must be an int (<=0 means unlimited)")


@dataclass
class StepRecordV2:
    step: int
    observation_id: str | None = None
    map_version_before: int = 0
    map_version_after: int = 0
    env_version: int = 0
    state_version: int = 0
    evidence_version: int = 0
    snapshot_id: str | None = None
    decision_id: str | None = None
    action: str | None = None
    candidate_id: str | None = None
    #: D1 P0-5: the candidate the decision named vs. the one actually executed
    #: (an alternative candidate can replace an infeasible primary).
    selected_candidate_id: str | None = None
    executed_candidate_id: str | None = None
    candidate_geometry_hash: str | None = None
    candidate_pool_version: int | None = None
    predicted_surface_gain: float | None = None
    #: Predicted *discovery* for this decision (never-observed surface revealed
    #: for the first time).  ``predicted_surface_gain`` is frontier completion;
    #: the two are different objectives and only this one is compared against
    #: ``new_surface_voxels`` to form ``prediction_error``.
    predicted_new_surface_voxels: float | None = None
    prediction_error: float | None = None
    prediction_error_definition: str | None = None
    #: M5 online gain ledger: the source factor that was applied to this
    #: candidate's ranking key when the decision was made.  ``None`` means the
    #: ledger was empty (first step), so nothing was re-ranked.
    calibration_factor: float | None = None
    calibration_demoted: bool | None = None
    #: The executed source's ledger state *after* folding this step's realised
    #: discovery gain in (``None`` when nothing could be folded: no fusion or no
    #: prediction).  The per-step view of the ``gain_calibration`` report.
    source_calibration_factor: float | None = None
    source_calibration_demoted: bool | None = None
    #: M5 validator fallback: the decision came from the local NBV because the
    #: policy's decision was rejected too often within the step budget, not from
    #: the policy itself.
    fallback_used: bool = False
    fallback_reason: str | None = None
    fallback_rejected_reasons: tuple[str, ...] = ()
    execution_id: str | None = None
    observation_fresh: bool | None = None
    validation_ok: bool | None = None
    validation_issues: tuple[str, ...] = ()
    execution_status: str | None = None
    moved: bool | None = None
    position_error_m: float | None = None
    stop_status: str | None = None
    completion_allowed: bool | None = None
    new_surface_voxels: int = 0
    new_free_voxels: int = 0
    non_moving_streak: int = 0
    failure_streak: int = 0
    session_paths: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "observation_id": self.observation_id,
            "map_version_before": self.map_version_before,
            "map_version_after": self.map_version_after,
            "env_version": self.env_version,
            "state_version": self.state_version,
            "evidence_version": self.evidence_version,
            "snapshot_id": self.snapshot_id,
            "decision_id": self.decision_id,
            "action": self.action,
            "candidate_id": self.candidate_id,
            "selected_candidate_id": self.selected_candidate_id,
            "executed_candidate_id": self.executed_candidate_id,
            "candidate_geometry_hash": self.candidate_geometry_hash,
            "candidate_pool_version": self.candidate_pool_version,
            "predicted_surface_gain": self.predicted_surface_gain,
            "predicted_new_surface_voxels": self.predicted_new_surface_voxels,
            "prediction_error": self.prediction_error,
            "prediction_error_definition": self.prediction_error_definition,
            "calibration_factor": self.calibration_factor,
            "calibration_demoted": self.calibration_demoted,
            "source_calibration_factor": self.source_calibration_factor,
            "source_calibration_demoted": self.source_calibration_demoted,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "fallback_rejected_reasons": list(self.fallback_rejected_reasons),
            "execution_id": self.execution_id,
            "observation_fresh": self.observation_fresh,
            "validation_ok": self.validation_ok,
            "validation_issues": list(self.validation_issues),
            "execution_status": self.execution_status,
            "moved": self.moved,
            "position_error_m": self.position_error_m,
            "stop_status": self.stop_status,
            "completion_allowed": self.completion_allowed,
            "new_surface_voxels": self.new_surface_voxels,
            "new_free_voxels": self.new_free_voxels,
            "non_moving_streak": self.non_moving_streak,
            "failure_streak": self.failure_streak,
            "session_paths": dict(self.session_paths),
            "notes": list(self.notes),
        }


@dataclass
class LoopResultV2:
    termination: dict[str, Any]
    steps: tuple[StepRecordV2, ...] = ()
    snapshot_ids: tuple[str, ...] = ()
    decision_ids: tuple[str, ...] = ()
    stop_reports: tuple[dict[str, Any], ...] = ()
    completion_reports: tuple[dict[str, Any], ...] = ()
    coarse_completion_reports: tuple[dict[str, Any], ...] = ()
    completion_v2_reports: tuple[dict[str, Any], ...] = ()
    generic_stage_reports: tuple[dict[str, Any], ...] = ()
    errors: tuple[str, ...] = ()
    session_dir: str | None = None
    integrity: dict[str, Any] | None = None
    recording_dir: str | None = None
    multires: dict[str, Any] | None = None
    #: M5 online per-source discovery-gain ledger, one entry per source that
    #: ever saw a sample (``predicted_new_surface_voxels`` vs. realised new
    #: surface).  Empty when no step fused a frame with a usable prediction.
    gain_calibration: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def code(self) -> str:
        return str(self.termination.get("code", "STOP_ERROR"))

    def as_dict(self) -> dict[str, Any]:
        return {
            "termination": dict(self.termination),
            "steps": [s.as_dict() for s in self.steps],
            "snapshot_ids": list(self.snapshot_ids),
            "decision_ids": list(self.decision_ids),
            "stop_reports": [dict(r) for r in self.stop_reports],
            "completion_reports": [dict(r) for r in self.completion_reports],
            "coarse_completion_reports": [
                dict(r) for r in self.coarse_completion_reports
            ],
            "completion_v2_reports": [dict(r) for r in self.completion_v2_reports],
            "generic_stage_reports": [dict(r) for r in self.generic_stage_reports],
            "errors": list(self.errors),
            "session_dir": self.session_dir,
            "integrity": dict(self.integrity) if self.integrity else None,
            "recording_dir": self.recording_dir,
            "multires": dict(self.multires) if self.multires else None,
            "gain_calibration": {
                str(k): dict(v) for k, v in self.gain_calibration.items()
            },
        }


def _metric_value(aggregates: Mapping[str, Any], key: str) -> float | None:
    item = aggregates.get(key)
    if isinstance(item, Mapping):
        value = item.get("value")
        return float(value) if isinstance(value, (int, float)) else None
    if isinstance(item, (int, float)):
        return float(item)
    return None


def _termination_payload(
    code: str,
    reason: str,
    *,
    step: int,
    stop_report: Any | None,
    snapshot: Mapping[str, Any] | None,
    failures: int,
) -> dict[str, Any]:
    """The termination record written to ``loop_result.json`` (no ``self`` needed)."""

    payload: dict[str, Any] = {
        "code": code,
        "reason": reason,
        "decision_steps": step,
        "consecutive_failures": failures,
        "stop_status": getattr(stop_report, "status", None),
    }
    if stop_report is not None:
        payload["stop_report"] = {
            "status": getattr(stop_report, "status", None),
            "allowed": getattr(stop_report, "allowed", None),
            "reasons": list(getattr(stop_report, "reasons", ()) or ()),
            "blocking_conditions": list(getattr(stop_report, "blocking_conditions", ()) or ()),
            "metrics_used": dict(getattr(stop_report, "metrics_used", {}) or {}),
            "unavailable_metrics": list(getattr(stop_report, "unavailable_metrics", ()) or ()),
        }
    if snapshot is not None:
        meta = dict(snapshot.get("metadata") or {})
        payload["map_version"] = meta.get("map_version")
        payload["snapshot_id"] = meta.get("snapshot_id")
        assessment = dict(snapshot.get("reconstruction_evidence") or {})
        payload["aggregates"] = {
            family: {
                key: _metric_value(block, key)
                for key in (
                    "completeness_score",
                    "reliability_score",
                    "undone_surface_fraction",
                    "unexplored_direction_fraction",
                    "unreliable_patch_fraction",
                    "surface_frontier_voxels",
                )
            }
            for family, block in assessment.items()
            if isinstance(block, Mapping)
        }
    return payload


def _gate_saturation_termination(
    gate_status: Any,
    *,
    step: int,
    stop_report: Any | None,
    snapshot: Mapping[str, Any] | None,
    failures: int,
) -> dict[str, Any] | None:
    """Termination payload for the gate's stop verdicts, else ``None``.

    Two verdicts mean "stop, but the reconstruction is *not* complete":
    ``STOP_SATURATED`` (residual value spent) and ``STOP_NO_PROGRESS`` (the
    scanner's own yield collapsed while the frontier stayed flat).  ``completed``
    is pinned to ``False`` for both so no downstream report can resell a stopped
    episode as a finished one.  Any other status returns ``None``, which is also
    why the caller's branch stays inert when the gate is disabled.
    """

    status = str(gate_status or "")
    if status not in _GATE_STOP_VERDICTS:
        return None
    if status == _GATE_NO_PROGRESS_STATUS:
        reason = (
            "completion gate reported that consecutive steps added almost no new "
            "surface while the unobserved frontier stayed flat; this is a stop, "
            "not a completion"
        )
    else:
        reason = (
            "completion gate reported gain/growth saturation with no high-value "
            "unobserved region; this is a stop, not a completion"
        )
    payload = _termination_payload(
        status,
        reason,
        step=step,
        stop_report=stop_report,
        snapshot=snapshot,
        failures=failures,
    )
    payload["completed"] = False
    return payload


class AgentScanLoopV2:
    """The M3-2.2 decision loop (one episode per ``run``)."""

    def __init__(
        self,
        simulator: Any,
        *,
        policy: Any,
        viewpoint_manager: Any,
        executor: Any,
        stop_guard: Any,
        world_model: Any,
        snapshot_builder: Any,
        session: Any | None = None,
        validator_factory: Any = DecisionValidator,
        config: LoopConfigV2 | None = None,
        fallback_policy: Any | None = None,
        renderer: Any | None = None,
        on_step: Any | None = None,
        on_initial_observation: Any | None = None,
        multires_mirror: Any | None = None,
        completion_gate: Any | None = None,
        coarse_completion_config: Any | None = None,
        completion_v2_config: Any | None = None,
        log: Any = print,
    ) -> None:
        self.simulator = simulator
        self.policy = policy
        self.viewpoint_manager = viewpoint_manager
        self.executor = executor
        self.stop_guard = stop_guard
        #: M5 calibrated completion gate (independent of StopGuard).
        self.completion_gate = completion_gate
        self.coarse_completion_config = coarse_completion_config
        self._surface_history: dict[int, int] = {}
        #: M5 generic spatial state (frame/grid/view regions/rows).
        self._generic_frame: Any = None
        self._generic_rows: tuple[Any, ...] = ()
        self._generic_views: tuple[Any, ...] = ()
        self._generic_grid: Any = None
        self._generic_state: dict[str, Any] | None = None
        self._generic_extent_history: list[tuple[float, float, float]] = []
        self._generic_observation_counts: dict[str, int] = {}
        self._generic_captures: int = 0
        #: Captures taken while the policy was still in COARSE; the coarse budget
        #: must not be spent by fine-stage work.
        self._coarse_captures: int = 0
        self._generic_last_valid: int = 0
        #: Per-step coarse-stage readiness, so a run's stage transitions can be
        #: audited from artifacts instead of only from the console log.
        self._generic_stage_reports: list[dict[str, Any]] = []
        self.completion_v2_config = completion_v2_config
        self._completion_v2_gate: Any = None
        self._completion_v2_reports: list[dict[str, Any]] = []
        self.world_model = world_model
        self.snapshot_builder = snapshot_builder
        self.session = session
        self.validator_factory = validator_factory
        self.config = config or LoopConfigV2()
        self.fallback_policy = fallback_policy
        self.renderer = renderer
        self.on_step = on_step
        self.on_initial_observation = on_initial_observation
        #: M4-2.2C passive coarse+fine mirror (C1); never feeds decisions.
        self.multires_mirror = multires_mirror
        self.multires_summary: dict[str, Any] | None = None
        self._log = log
        # M4-2 live policies get a compact receding history (recent decisions).
        self._decision_history: list[dict[str, Any]] = []
        # M5 execution feedback: consecutive measured-zero executions per candidate.
        self._candidate_zero_streak: dict[str, int] = {}
        #: M5 online gain ledger: per-source EWMA of realised/predicted discovery
        #: gain, fed only by executed steps that actually fused a frame.
        self._gain_calibration = SourceCalibration()
        #: Calibration that the current pool's candidates carry after
        #: ``_apply_source_calibration``: candidate_id -> factor/demoted/rank key.
        self._calibration_applied: dict[str, dict[str, Any]] = {}
        self._stop_denials: list[dict[str, Any]] = []
        # M4-2.2A experiment persistence (all optional; recording off by default).
        self.ids: Any = None
        self.map_store: Any = None
        self.recorder: Any = None
        self.integrity_validator: Any = None
        self.integrity_report: dict[str, Any] | None = None
        self.recording_dir: str | None = None
        self._handle: Any = None
        self._map_before_arrays: dict[str, Any] | None = None
        self._prepared_ids: dict[str, Any] = {}
        # Session persistence bookkeeping (Stage B): idempotent per artefact and
        # visible errors instead of silent ``None`` returns.
        self._session_errors: list[dict[str, Any]] = []
        self._session_snapshot_ids: set[str] = set()
        self._session_decision_ids: set[str] = set()
        self._session_execution_ids: set[str] = set()
        self._current_step: int = 0
        # D1: last pool commit (identity/version) and the experience ledger.
        self._last_pool_commit: Any = None
        self._last_pool_for_history: Any = None
        self.ledger: Any = None
        #: D1 P0-3: the frame the previous decision was based on, to mark a
        #: basis as fresh instead of silently reusing a stale capture id.
        self._last_basis_frame: int | None = None

    # ------------------------------------------------------------------ helpers
    def _policy_snapshot(self, snapshot: Any) -> Mapping[str, Any]:
        return snapshot.as_dict() if hasattr(snapshot, "as_dict") else dict(snapshot)

    def _bind_live_context(
        self,
        *,
        observation: Any,
        harness: Any,
        evidence: Any,
        pool: Any,
        world_state: Any,
        snapshot: Any,
        snapshot_dict: Mapping[str, Any],
        remaining: int,
        step: int,
        failed_candidates: Sequence[Mapping[str, Any]],
    ) -> None:
        """Offer live objects to policies that need them (M4-2 RealVLMPolicy).

        Policies that only consume the frozen snapshot ignore this hook, so the
        M3-2.2 behaviour is unchanged. A binder failure is recorded as a note on
        the policy object by the policy itself; it must never stop the loop.
        """

        env_adapter = getattr(self.world_model, "env", None)
        target_map = getattr(getattr(harness, "belief", None), "target_map", None)
        points_xyz, env_points_xyz = self._attachment_arrays()
        context = {
            "step": int(step),
            "remaining": int(remaining),
            "observation": observation,
            "sensor_frame": getattr(observation, "sensor", None),
            "harness": harness,
            "belief": getattr(harness, "belief", None),
            "target_map": target_map,
            "env_adapter": env_adapter,
            "evidence": evidence,
            "world": world_state,
            "pool": pool,
            "snapshot": snapshot_dict,
            "renderer": self.renderer,
            "points_xyz": points_xyz,
            "env_points_xyz": env_points_xyz,
            "provider": getattr(self.viewpoint_manager, "provider", None),
            "failed_candidates": tuple(failed_candidates),
            "decision_history": tuple(getattr(self, "_decision_history", ()) or ()),
            "stop_denials": tuple(getattr(self, "_stop_denials", ()) or ()),
            "id_space": getattr(self, "ids", None),
        }
        for policy in (self.policy, self.fallback_policy):
            binder = getattr(policy, "bind_live_context", None)
            if binder is None:
                continue
            try:
                binder(context)
            except Exception as exc:  # noqa: BLE001 - binding must not break the loop
                self._log(
                    f"[loop] policy context bind failed ({type(exc).__name__}: {exc}); "
                    "the policy runs without live context"
                )
                continue

    # ------------------------------------------------ M4-2.2A persistence
    def _recording_root(self) -> Path:
        """Session directory when available, else a per-episode recording dir."""

        if self.session is not None:
            try:
                folder = getattr(self.session, "session_dir", None)
                folder = folder() if callable(folder) else folder
                if folder is not None:
                    return Path(folder)
            except Exception as exc:  # noqa: BLE001
                self._log(
                    f"[m4-2.2a] session_dir unavailable ({type(exc).__name__}: {exc}); "
                    "falling back to runs/m3_2_2_records"
                )
        from .plugins import project_root

        return project_root() / "runs" / "m3_2_2_records"

    def _setup_recording(self, harness: Any) -> None:
        """Build the id space, map store, recorder and verifier for this episode."""

        cfg = self.config
        if not (cfg.record_steps or cfg.integrity_check):
            return
        try:
            from .recording.ids import EpisodeIdSpace
            from .recording.integrity import SessionIntegrityValidator
            from .recording.map_store import EpisodeMapStore
            from .recording.step_recorder import StepRecorder
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] recording disabled: {exc}")
            return

        episode_id = str(getattr(harness, "episode_id", "") or "episode")
        run_id = str(getattr(harness, "run_id", "") or "")
        self.recording_dir = str(self._recording_root())
        self.ids = EpisodeIdSpace(episode_id=episode_id, run_id=run_id)
        root = Path(self.recording_dir)
        try:
            self.map_store = EpisodeMapStore(
                root,
                episode_id,
                checkpoint_every=max(1, int(cfg.recording_checkpoint_every)),
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] map store unavailable: {exc}")
            self.map_store = None
        try:
            self.recorder = StepRecorder(
                root,
                episode_id=episode_id,
                run_id=run_id,
                ids=self.ids,
                map_store=self.map_store,
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] step recorder unavailable: {exc}")
            self.recorder = None
        try:
            # The verifier expects a path, not a live session object: resolve the
            # session directory ourselves (``session_dir`` is a method).
            self.integrity_validator = SessionIntegrityValidator(
                root,
                episode_id=episode_id,
                session=None,
                map_store=self.map_store,
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] integrity validator unavailable: {exc}")
            self.integrity_validator = None

    def _setup_ledger(self, harness: Any) -> None:
        """Open the D1 experience ledger (P1-1); off by default, zero files."""
        cfg = self.config
        if not (cfg.experience_ledger_enabled and cfg.experience_ledger_dir):
            return
        try:
            from .experience_ledger import ExperienceLedger

            self.ledger = ExperienceLedger(
                str(cfg.experience_ledger_dir),
                episode_id=str(getattr(harness, "episode_id", "") or "episode"),
                run_id=str(getattr(harness, "run_id", "") or ""),
                recorder="StepRecorderV2" if self.recorder is not None else "SESSION_JSON",
            )
        except Exception as exc:  # noqa: BLE001 - ledger must never kill a scan
            self._log(f"[d1] experience ledger unavailable: {exc}")
            self.ledger = None

    def _finalize_ledger(self) -> None:
        if self.ledger is None:
            return
        try:
            self.ledger.finalize()
        except Exception as exc:  # noqa: BLE001
            self._log(f"[d1] experience ledger finalize failed: {exc}")

    @staticmethod
    def _ledger_version(meta: Mapping[str, Any], name: str) -> int | None:
        versions = meta.get("versions")
        if isinstance(versions, Mapping):
            entry = versions.get(name)
            if isinstance(entry, Mapping) and entry.get("value") is not None:
                try:
                    return int(entry["value"])
                except Exception:  # noqa: BLE001
                    return None
        try:
            value = meta.get(name)
            return None if value is None else int(value)
        except Exception:  # noqa: BLE001
            return None

    def _ledger_append(
        self,
        *,
        step: int,
        record: StepRecordV2,
        pool: Any,
        snapshot_meta: Mapping[str, Any],
        available: bool,
        fused: bool,
        execution_status: str,
        failure_reason: str | None = None,
    ) -> None:
        """Append one schema-valid experience entry; errors stay visible."""
        if self.ledger is None:
            return
        try:
            from .experience_ledger import build_entry, ledger_execution_status

            episode = str(getattr(self.simulator, "harness", None).episode_id or "episode")
            execution_id = str(record.execution_id or "").strip()
            if not execution_id:
                safe = "".join(ch if ch.isalnum() or ch in "_.:-" else "_" for ch in episode)
                execution_id = f"exe_{safe}_s{int(step):04d}_l0"
            candidate_id = record.selected_candidate_id or record.candidate_id
            pool_version = record.candidate_pool_version
            if pool_version is None and self._last_pool_commit is not None:
                pool_version = int(getattr(self._last_pool_commit, "version", 0) or 0)
            map_version = self._ledger_version(snapshot_meta, "map_version")
            map_content = self._ledger_version(snapshot_meta, "map_content_version")
            env_version = self._ledger_version(snapshot_meta, "env_version")
            predicted = record.predicted_surface_gain
            predicted_total = None
            candidate = self._candidate_by_id(pool, candidate_id)
            if candidate is not None:
                predicted_total = getattr(candidate, "predicted_total_gain", None)
            patches = list(getattr(candidate, "target_patch_ids", ()) or ())
            frontiers = list(getattr(candidate, "target_frontier_ids", ()) or ())
            new_surface = int(record.new_surface_voxels) if available else None
            new_free = int(record.new_free_voxels) if available else None
            entry = build_entry(
                execution_id=execution_id,
                episode_step=int(step),
                identity={
                    "episode_id": episode,
                    "snapshot_id": record.snapshot_id,
                    "candidate_id": candidate_id,
                    "candidate_pool_version": pool_version,
                    "decision_id": record.decision_id,
                },
                versions={
                    "map_version": map_version,
                    "map_content_version": map_content,
                    "env_version": env_version,
                    "candidate_pool_version": pool_version,
                },
                target={
                    "target_patch_ids": patches,
                    "target_frontier_ids": frontiers,
                    "target_region_binding": "UNMAPPED",
                    "attribution_status": "PARTIAL" if patches else "UNATTRIBUTED",
                },
                prediction={
                    "surface_gain": predicted,
                    "total_gain": predicted_total,
                    "availability": "AVAILABLE" if predicted is not None else "UNAVAILABLE",
                },
                actual={
                    "new_surface_voxels": new_surface,
                    "new_free_voxels": new_free,
                    "availability": "AVAILABLE" if new_surface is not None else "UNAVAILABLE",
                },
                execution={
                    "status": ledger_execution_status(execution_status),
                    # The basis frame's validity is recorded by the session; the
                    # ledger refuses to invent one from freshness alone.
                    "observation_valid": None,
                    "fusion_status": "FUSED" if fused and available else "NOT_ATTEMPTED",
                    "failure_reason": failure_reason
                    if ledger_execution_status(execution_status) == "FAILED"
                    else None,
                },
            )
            self.ledger.append(entry)
        except Exception as exc:  # noqa: BLE001 - ledger is observational only
            self._log(f"[d1] ledger append failed at step {step}: {exc}")

    @staticmethod
    def _map_arrays(target_map: Any) -> dict[str, Any] | None:
        if target_map is None:
            return None
        try:
            return {
                "state": target_map.state.copy(),
                "dirs": target_map.dirs.copy(),
                "done": target_map.done.copy(),
                "lo": target_map.lo.copy(),
                "dims": target_map.dims.copy(),
                "res": float(target_map.res),
            }
        except Exception:  # noqa: BLE001 - recording must never break the scan
            return None

    def _rec_begin(
        self,
        *,
        step: int,
        observation: Any,
        world_state: Any,
        snapshot_dict: Mapping[str, Any],
        map_before: int,
    ) -> None:
        sensor = getattr(observation, "sensor", None)
        frame_id = int(
            getattr(sensor, "simulation_frame_id", None)
            or (snapshot_dict.get("metadata") or {}).get("frame_id", 0)
            or 0
        )
        fresh = self._last_basis_frame is None or frame_id != self._last_basis_frame
        self._last_basis_frame = frame_id
        self._prepared_ids = {
            "frame_id": frame_id,
            "observation_fresh": bool(fresh),
        }
        if self.recorder is None:
            return
        try:
            handle = self.recorder.begin(step)
            self._handle = handle
            self._map_before_arrays = self._map_arrays(
                getattr(getattr(self.simulator, "harness", None), "belief", None).target_map
                if getattr(self.simulator, "harness", None) is not None
                else None
            )
            ids = self.ids
            observation_id = (
                ids.observation_id(step, frame_id) if ids is not None else f"obs_step{step:03d}"
            )
            self._prepared_ids["observation_id"] = observation_id
            if ids is not None:
                self._prepared_ids["frame_id_text"] = ids.frame_id(frame_id)
            handle.record_observation(
                getattr(observation, "sensor", None) or observation,
                observation_id=observation_id,
                frame_id=int(frame_id),
                sensor_frame=getattr(observation, "sensor", None),
            )
            robot_state = getattr(world_state, "robot", None) or getattr(world_state, "robot_sensor", None)
            handle.record_robot(robot_state, observation=observation)
            env = getattr(world_state, "environment", None)
            if env is not None:
                handle.record_environment(env, env_version=int(getattr(env, "meta", None).version if getattr(env, "meta", None) else 0))
            self._log(f"[m4-2.2a] recording step {step} -> {observation_id}")
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] step {step} record begin failed: {exc}")

    def _rec_quality(self, snapshot_dict: Mapping[str, Any], quality: Any) -> None:
        if self.recorder is None or getattr(self, "_handle", None) is None:
            return
        try:
            view = (snapshot_dict.get("target_map") or {}).get("multires")
            self._handle.record_quality(quality)
            self._handle.record_multires(view)
        except Exception as exc:  # noqa: BLE001 - recording must never break the scan
            self._log(f"[m4-2.2a] quality/multires record failed: {exc}")

    def _rec_attempt(
        self,
        *,
        step: int,
        attempt: int,
        policy: Any,
        decision: Any,
        validation: Any,
        snapshot_id: str,
        rejected_reason: str | None = None,
        pool: Any = None,
    ) -> None:
        if self._handle is None:
            return
        audit = getattr(policy, "last_audit", None) or {}
        try:
            self._handle.record_decision_attempt(
                decision=decision,
                snapshot_id=snapshot_id,
                request=audit.get("request"),
                response=audit.get("response"),
                reasoning_config=audit.get("reasoning_config"),
                tool_calls=tuple(audit.get("tool_calls") or ()),
                validation=validation,
                rejected_reason=rejected_reason,
                candidates=pool,
                attempt_index=attempt,
                fallback=attempt > 0,
            )
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] step {step} attempt {attempt} record failed: {exc}")

    def _rec_motion(self, *, decision: Any, outcome: Any) -> str | None:
        if self._handle is None:
            return None
        try:
            plan = getattr(outcome, "plan", None)
            execution = getattr(outcome, "execution", None)
            payload = self._handle.record_motion(
                plan=plan,
                execution=execution,
                ik=getattr(outcome, "execution", None),
                recovery=getattr(outcome, "fallback_policy", None),
                observation_id=self._prepared_ids.get("observation_id"),
                observation_fresh=self._prepared_ids.get("observation_fresh"),
            )
            if isinstance(payload, Mapping):
                return payload.get("execution_id")
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] motion record failed: {exc}")
        return None

    def _rec_finish(
        self,
        *,
        step: int,
        status: str,
        harness: Any,
        map_version_after: int,
        new_surface_voxels: int = 0,
        termination: Mapping[str, Any] | None = None,
        notes: Sequence[str] = (),
    ) -> None:
        if self._handle is None:
            return
        try:
            target_map = getattr(getattr(harness, "belief", None), "target_map", None)
            arrays_after = self._map_arrays(target_map)
            evidence = getattr(harness, "last_evidence", None)
            self._handle.record_reconstruction(
                map_before=self._map_before_arrays,
                map_after=arrays_after,
                evidence=evidence,
                map_version_before=None,
                map_version_after=map_version_after,
                delta=None,
            )
            if self.map_store is not None and arrays_after is not None:
                self._save_map_version(target_map, map_version_after)
            if new_surface_voxels:
                notes = tuple(notes) + (f"new_surface_voxels={int(new_surface_voxels)}",)
            payload = self._handle.finalize(
                status=status, termination=dict(termination or {}), notes=tuple(notes)
            )
            if self.map_store is not None and payload:
                self._log(
                    f"[m4-2.2a] step {step} recorded ({status}); map_v={map_version_after}"
                )
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] step {step} record finalize failed: {exc}")
        finally:
            self._handle = None
            self._map_before_arrays = None

    def _save_map_version(self, target_map: Any, version: int) -> None:
        try:
            self.map_store.save_target(target_map, version=int(version))
        except FileExistsError:
            pass
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] map store save failed (v{version}): {exc}")

    def _finalize_recording(self, harness: Any, termination: Mapping[str, Any]) -> dict[str, Any] | None:
        if self.integrity_validator is None:
            return None
        try:
            final_map = int(getattr(harness, "map_version", 0))
            target_map = getattr(getattr(harness, "belief", None), "target_map", None)
            if self.map_store is not None and target_map is not None:
                self._save_map_version(target_map, final_map)
            report = self.integrity_validator.validate(write_report=True)
            payload = report.as_dict() if hasattr(report, "as_dict") else dict(report)
            self.integrity_report = payload
            self._log(
                f"[m4-2.2a] integrity: {payload.get('status')} "
                f"({len(payload.get('issues') or [])} issue(s))"
            )
            return payload
        except Exception as exc:  # noqa: BLE001
            self._log(f"[m4-2.2a] integrity validation failed: {exc}")
            return None

    def _best_candidate(self, pool: Any) -> Any | None:
        try:
            return pool.best()
        except Exception:  # noqa: BLE001 - best-effort metric only
            return None

    def _best_gain(self, pool: Any) -> float:
        best = self._best_candidate(pool)
        if best is None:
            return 0.0
        return float(getattr(best, "predicted_total_gain", 0.0) or 0.0)

    def _feasible_count(self, pool: Any) -> int:
        try:
            return len(tuple(pool.feasible))
        except Exception:  # noqa: BLE001
            return 0

    def _local_nbv_decision(
        self,
        snapshot_dict: Mapping[str, Any],
        pool: Any,
        *,
        decision_prefix: str,
        reason: str,
        agent_name: str,
    ) -> ScanDecisionV2 | None:
        """Select the best feasible candidate when the policy's choice is dead.

        Used for two contract dead-ends: a repeated ``EXPAND_CANDIDATES`` and a
        ``REVISIT_REGION`` / ``SELECT_VIEW`` whose target has no feasible
        candidate.  Both are high-level policy mistakes, not completion
        evidence, so the episode continues under the local NBV instead of
        ending.  Returns ``None`` when the pool holds no feasible candidate.
        """

        try:
            candidates = tuple(pool.feasible)
        except Exception:  # noqa: BLE001
            return None
        if not candidates:
            return None

        def _base_xy_from_snapshot() -> tuple[float, float] | None:
            robot = snapshot_dict.get("robot_state") or {}
            base = robot.get("base_pose") or {}
            position = base.get("position_m") if isinstance(base, Mapping) else None
            if position is None and isinstance(base, Mapping):
                matrix = base.get("matrix_world_base")
                if matrix:
                    position = [matrix[0][3], matrix[1][3]]
            if position is None:
                return None
            return float(position[0]), float(position[1])

        current = _base_xy_from_snapshot()
        shortlist = candidates
        if current is not None:
            near = []
            for candidate in candidates:
                matrix = getattr(candidate, "base_pose_world", None)
                if matrix is None or len(matrix) < 2:
                    near.append(candidate)
                    continue
                distance = (
                    (float(matrix[0][3]) - current[0]) ** 2
                    + (float(matrix[1][3]) - current[1]) ** 2
                ) ** 0.5
                if distance <= 1.5:
                    near.append(candidate)
            if near:
                shortlist = tuple(near)
        best = max(
            shortlist,
            key=lambda c: (
                float(getattr(c, "predicted_surface_gain", 0.0) or 0.0),
                float(getattr(c, "predicted_total_gain", 0.0) or 0.0),
                str(getattr(c, "candidate_id", "")),
            ),
        )
        candidate_id = getattr(best, "candidate_id", None)
        if not candidate_id:
            return None
        return make_decision(
            decision_id=f"{decision_prefix}_{candidate_id}",
            snapshot=snapshot_dict,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW,
                candidate_id=str(candidate_id),
            ),
            reason=reason,
            agent_name=agent_name,
        )

    def _calibrated_fallback_decision(
        self,
        snapshot_dict: Mapping[str, Any],
        pool: Any,
        *,
        reason: str,
        prefix: str,
        agent_name: str,
    ) -> ScanDecisionV2 | None:
        """``SELECT_VIEW`` for the pool's highest-ranked feasible candidate.

        Unlike :meth:`_local_nbv_decision` this does **not** re-rank by the
        completion objective: the pool has already been ordered by the calibrated
        discovery gain (``_apply_source_calibration``), and re-ranking here would
        silently undo the ledger.  Used when the policy cannot produce a usable
        decision -- rejected by the validator, or raising outright.
        """

        try:
            feasible = tuple(getattr(pool, "feasible", ()) or ())
        except Exception:  # noqa: BLE001
            return None
        if not feasible:
            return None

        def _novelty(candidate: Any) -> float:
            value = getattr(candidate, "predicted_new_surface_voxels", None)
            if value is None:
                gain = getattr(candidate, "expected_information_gain", None)
                if isinstance(gain, Mapping):
                    value = gain.get("new_surface_voxels")
            try:
                return 0.0 if value is None else float(value)
            except (TypeError, ValueError):
                return 0.0

        # Never re-execute a view this fallback just used: with a frozen pool the
        # same "best" candidate would otherwise be picked step after step and burn
        # the whole wall-clock budget on a view that already proved empty.
        recent = [str(v) for v in getattr(self, "_fallback_recent", ())]
        window = recent[-_FALLBACK_REPEAT_WINDOW:]
        usable = [
            candidate
            for candidate in feasible
            if str(getattr(candidate, "candidate_id", "")) not in window
        ]
        if not usable:
            self._log(
                f"[m5] fallback: all {len(feasible)} feasible candidates were used "
                "recently; not repeating a dead view"
            )
            return None
        # Prefer candidates whose discovery gain is actually scored: an unscored
        # candidate (``predicted_new_surface_voxels is None``) is a blind pick.
        scored = [candidate for candidate in usable if _novelty(candidate) > 0.0]
        chosen = (scored or usable)[0]
        candidate_id = getattr(chosen, "candidate_id", None)
        if not candidate_id:
            return None
        self._fallback_recent = (window + [str(candidate_id)])[-_FALLBACK_REPEAT_WINDOW:]
        return make_decision(
            decision_id=f"{prefix}_{candidate_id}",
            snapshot=snapshot_dict,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW,
                candidate_id=str(candidate_id),
            ),
            reason=reason,
            agent_name=agent_name,
        )

    def _local_nbv_after_expand(
        self, snapshot_dict: Mapping[str, Any], pool: Any
    ) -> ScanDecisionV2 | None:
        """Local NBV fallback when the policy asks to EXPAND twice in one step."""

        return self._local_nbv_decision(
            snapshot_dict,
            pool,
            decision_prefix="nbv_after_expand",
            reason=(
                "policy requested EXPAND_CANDIDATES twice in one step; "
                "the single expansion budget was already spent, so the local "
                "NBV selects the best feasible candidate from the expanded pool"
            ),
            agent_name="local_nbv_after_expand",
        )

    def _versioning_runtime(self, harness: Any):
        """Batch 2A version runtime, or ``None`` when the feature is off."""
        return getattr(harness, "versioning", None)

    def _versioned_snapshot_id(self, harness: Any, *, step: int, map_version: int) -> str | None:
        """Allocate a unique snapshot id (content/pool aware) when versioning is on."""
        runtime = self._versioning_runtime(harness)
        if runtime is None or not runtime.config.snapshot_identity:
            return None
        snapshot_id, _ordinal = runtime.next_snapshot(step=step, map_version=map_version)
        return snapshot_id

    def _commit_pool(
        self,
        harness: Any,
        pool: Any,
        *,
        failed_candidates: Sequence[Any] = (),
        step: int | None = None,
    ) -> Any:
        """Commit the pool and (D1 P0-2) attach its identity to the candidates.

        M5: this is the single point that drops a candidate still cooling down
        after a failure, and it runs *before* any consumer (snapshot, policy,
        executor, pool history) sees the pool.  Cooling therefore needs no
        per-consumer guards, and the committed identity already excludes the
        failed candidate, so the executor's alternative list cannot resurrect
        it either.
        """
        pool = _apply_failed_candidate_cooldown(pool, failed_candidates, step)
        cooldown = dict(
            (getattr(pool, "diagnostics", None) or {}).get(_FAILED_CANDIDATE_COOLDOWN_KEY) or {}
        )
        if cooldown:
            self._log(
                f"[m5] step {step}: candidate cooldown removed "
                + ", ".join(
                    f"{entry.get('candidate_id')} (failed at step {entry.get('failed_step')})"
                    for entry in cooldown.get("dropped", ())
                )
            )
        runtime = self._versioning_runtime(harness)
        commit = None
        try:
            candidates = list(pool)
        except TypeError:
            candidates = list(getattr(pool, "candidates", ()) or ())
        if runtime is not None and runtime.config.pool_version:
            try:
                commit = runtime.commit_pool(candidates)
            except Exception as exc:  # noqa: BLE001
                self._log(f"[b2a] pool commit failed: {exc}")
                commit = None
        elif self.config.candidate_identity_enabled and candidates:
            # Identity is a D1 requirement independent of Batch-2A versioning;
            # reuse the same revision manager rather than a second scheme.
            try:
                manager = getattr(self, "_identity_pool_manager", None)
                if manager is None:
                    from .versioning.config import VersioningConfig
                    from .versioning.pool import PoolRevisionManager

                    manager = PoolRevisionManager(
                        VersioningConfig(enabled=True, pool_version=True),
                        episode_id=str(getattr(harness, "episode_id", "") or ""),
                    )
                    self._identity_pool_manager = manager
                commit = manager.commit(candidates)
            except Exception as exc:  # noqa: BLE001
                self._log(f"[d1] identity pool commit failed: {exc}")
                commit = None
        self._last_pool_commit = commit
        if self.config.candidate_identity_enabled and commit is not None:
            pool = self._annotate_pool_identity(pool, commit)
        if bool(getattr(self.config, "generic_spatial_enabled", False)):
            # Build this step's object frame before candidates are bound, so the
            # VLM and the coarse policy see cell ids from the same geometry.
            self._generic_step(harness)
        if self.config.region_binding_enabled or bool(
            getattr(self.config, "generic_spatial_enabled", False)
        ):
            pool = self._annotate_candidate_regions(pool, harness)
        pool = self._apply_gain_feedback(pool)
        # M5: the policy must see this object's measured source reliability in the
        # pool ordering, not just hear about it afterwards.
        pool = self._apply_source_calibration(pool)
        self._last_pool_for_history = pool
        return pool

    def _generic_step(self, harness: Any) -> dict[str, Any] | None:
        """Build the object-agnostic frame/grid/region table from live evidence."""

        import numpy as np

        from .generic_spatial import (
            build_generic_grid,
            build_generic_region_rows,
            build_view_regions,
            estimate_object_frame_v2,
            fibonacci_directions,
            generic_coarse_model,
            generic_coarse_ready,
            rotation_deg_between,
            stable_update,
        )

        target = getattr(getattr(harness, "belief", None), "target_map", None)
        if target is None:
            return None
        try:
            points = np.asarray(target.surface_points(), dtype=np.float64)
        except Exception:  # noqa: BLE001
            return None
        if points.ndim != 2 or points.shape[0] < 30:
            self._generic_state = None
            return None
        try:
            estimate = estimate_object_frame_v2(
                points, frame_id=str(getattr(harness, "episode_id", "o0") or "o0")[:64]
            )
            # A fixed OBB is not a stable object.  Measured points outside the
            # current box are direct evidence that the box underestimates the
            # object, so grow to the new estimate instead of reusing the old
            # frame.  A small margin absorbs voxel-edge jitter.
            estimate = replace(
                estimate, extent=tuple(1.02 * float(value) for value in estimate.extent)
            )
            if self._generic_frame is None:
                frame = estimate
            else:
                outside = self._frame_outside_fraction(self._generic_frame, points)
                rotation = rotation_deg_between(self._generic_frame, estimate)
                grew = any(
                    float(new) > 1.05 * float(old)
                    for new, old in zip(estimate.extent, self._generic_frame.extent)
                )
                if rotation <= 60.0 and (outside > 0.02 or grew):
                    frame = replace(
                        estimate,
                        frame_id=self._generic_frame.frame_id,
                        version=self._generic_frame.version + 1,
                    )
                else:
                    frame = stable_update(self._generic_frame, estimate)
            grid = build_generic_grid(
                frame,
                resolution_m=float(getattr(target, "res", 0.02)),
                target_cell_m=float(self.config.generic_cell_m),
                max_cells_per_axis=int(self.config.generic_max_cells_per_axis),
            )
            views = build_view_regions(
                grid, fibonacci_directions(int(self.config.generic_direction_count))
            )
            done = self._done_points(target)
            rows = build_generic_region_rows(
                grid,
                points,
                fine_points_xyz=done,
                view_regions=views,
                previous=self._generic_rows or None,
            )
            # Derive one capture observation per newly valid observation, on the
            # direction whose cells gained the most evidence.  The gate derives
            # its capture count from these view regions on purpose.
            valid = int(getattr(harness, "valid_observation_count", 0) or 0)
            if valid > self._generic_last_valid:
                previous_counts = {
                    row.region_id: int(row.observed_surface_count) for row in self._generic_rows
                }
                new_rows = [
                    row
                    for row in rows
                    if row.observed_surface_count > 0
                    and previous_counts.get(row.region_id, 0) == 0
                ]
                camera = getattr(getattr(harness, "state", None), "_camera_pose", None)
                position = getattr(camera, "translation", None)
                if position is None:
                    position = getattr(camera, "translation_to_from_m", None)
                camera_xyz = (
                    None
                    if position is None
                    else tuple(float(value) for value in position)
                )
                if camera_xyz is None:
                    # The state layer may not have published a pose yet.  Fall
                    # back to the view that saw the most newly observed cells:
                    # one capture still covers one real look direction.
                    scored = [
                        (
                            sum(
                                1
                                for row in new_rows
                                if row.region_id in view.target_region_ids
                            ),
                            view.direction_id,
                        )
                        for view in views
                    ]
                    if scored and max(scored)[0] > 0:
                        _score, best_id = max(scored)
                        self._generic_observation_counts[best_id] = (
                            self._generic_observation_counts.get(best_id, 0) + 1
                        )
                if camera_xyz is not None:
                    # One real capture covers one look direction, not every cell
                    # it happens to hit.  Use the camera's position relative to
                    # the object centre as that direction.
                    origin = tuple(float(value) for value in frame.origin)
                    look = tuple(camera_xyz[i] - origin[i] for i in range(3))
                    norm = sum(value * value for value in look) ** 0.5
                    if norm > 1e-9:
                        look = tuple(value / norm for value in look)
                        _score, best_id = max(
                            (
                                sum(
                                    float(a) * float(b)
                                    for a, b in zip(view.direction_vector, look)
                                ),
                                view.direction_id,
                            )
                            for view in views
                        )
                        self._generic_observation_counts[best_id] = (
                            self._generic_observation_counts.get(best_id, 0) + 1
                        )
                self._generic_captures += 1
                # The coarse budget counts coarse-phase work only.
                if str(getattr(getattr(self, "policy", None), "stage", "") or "").upper() != "FINE":
                    self._coarse_captures = int(getattr(self, "_coarse_captures", 0)) + 1
                self._generic_last_valid = valid
            reachable = self._reachable_direction_ids(frame, views)
            for direction_id, count in self._generic_observation_counts.items():
                if count > 0:
                    # A capture is direct proof that this direction is reachable.
                    reachable.add(direction_id)
            views = tuple(
                replace(
                    view,
                    feasible=view.direction_id in reachable,
                    observed=self._generic_observation_counts.get(view.direction_id, 0) > 0,
                    observation_count=self._generic_observation_counts.get(view.direction_id, 0),
                )
                for view in views
            )
            self._generic_extent_history.append(tuple(frame.extent))
            stability = 1.0
            history = self._generic_extent_history[-8:]
            if len(history) >= 2:
                worst = 0.0
                for previous_extent, current_extent in zip(history, history[1:]):
                    for before, after in zip(previous_extent, current_extent):
                        # Growth is discovery, not instability: the object really is
                        # longer than the part seen so far, so treating it as noise
                        # flipped ``ready`` back to False and cost a needless
                        # FINE -> EXPAND_COARSE round trip (~3 decisions, measured
                        # 2026-11-27 on the aircraft).  Only a *shrinking* extent
                        # means the estimate was wrong.
                        if before > 1e-9 and after < before:
                            worst = max(worst, (before - after) / before)
                stability = max(0.0, min(1.0, 1.0 - worst))

            ready, reasons, metrics = generic_coarse_ready(
                rows,
                views,
                min_direction_coverage=float(self.config.generic_min_direction_coverage),
                max_remaining_high_value=max(
                    int(self.config.generic_max_remaining_high_value),
                    int(0.25 * float(len(rows))),
                ),
                extent_stability=stability,
                min_captures=6,
                max_coarse_steps=12,
                # Only coarse-phase captures may spend the coarse budget; the
                # direction-observation sum kept growing in FINE, which made
                # ``coarse_budget_exhausted`` permanent and misled the prompt.
                captures=int(getattr(self, "_coarse_captures", 0)),
            )
            model = generic_coarse_model(
                frame,
                rows,
                views,
                captures=int(sum(view.observation_count for view in views)),
                extent_history=history,
            )
            state = {
                "frame": frame,
                "grid": grid,
                "rows": tuple(rows),
                "views": views,
                "ready": bool(ready),
                "reasons": tuple(reasons),
                "metrics": dict(metrics),
                "model": model,
            }
            self._generic_frame = frame
            self._generic_grid = grid
            self._generic_rows = tuple(rows)
            self._generic_views = views
            self._generic_state = state
            if getattr(self, "_log", None):
                self._log(
                    "[m5] generic ready=%s region_cov=%.2f dir_cov=%.2f captures=%s reasons=%s"
                    % (
                        ready,
                        float(metrics.get("region_coverage", 0.0) or 0.0),
                        float(metrics.get("direction_coverage", 0.0) or 0.0),
                        metrics.get("captures"),
                        list(reasons)[:3],
                    )
                )
            self._generic_stage_reports.append(
                {
                    "step_index": len(self._generic_stage_reports),
                    "ready": bool(ready),
                    "reasons": list(reasons),
                    "extent": [float(value) for value in frame.extent],
                    "extent_stability": float(stability),
                    "direction_coverage": float(metrics.get("direction_coverage", 0.0) or 0.0),
                    "covered_direction_count": int(
                        metrics.get("covered_direction_count", 0) or 0
                    ),
                    "reachable_direction_count": int(
                        metrics.get("reachable_direction_count", 0) or 0
                    ),
                    "region_coverage": float(metrics.get("region_coverage", 0.0) or 0.0),
                    "captures": int(metrics.get("captures", 0) or 0),
                }
            )
            return state
        except Exception as exc:  # noqa: BLE001 - generic representation must not stop a scan
            self._log(f"[m5] generic spatial unavailable: {exc}")
            self._generic_state = None
            return None

    #: cos(35 deg): how far a candidate's look direction may sit from a view
    #: direction and still count as that view being reachable.
    _REACHABLE_CONE_COS = 0.8191520442889918

    def _reachable_region_ids_for_gate(self) -> set[str]:
        """Cells at least one *feasible* candidate can actually look at.

        Empty means "no reachability evidence", and callers must then keep the
        conservative behaviour (every unresolved cell counts).  Never derived
        from GT: the source is the motion layer's verdict on the current pool.
        """

        pool = getattr(self, "_last_pool_for_history", None)
        if pool is None:
            return set()
        try:
            feasible = tuple(getattr(pool, "feasible", ()) or ())
        except Exception:  # noqa: BLE001
            return set()
        reachable: set[str] = set()
        for candidate in feasible:
            for region_id in getattr(candidate, "target_region_ids", ()) or ():
                reachable.add(str(region_id))
        return reachable

    def _reachable_direction_ids(self, frame: Any, views: Sequence[Any]) -> set[str]:
        """Directions the motion layer has actually shown to be reachable.

        ``DirectionalViewRegion.feasible`` is never assumed: the previous
        round's candidate pool carries the real IK/clearance verdict, so a
        direction counts as reachable only when at least one *feasible*
        candidate looks at the object from that sector.  With no pool yet the
        answer is empty (unknown), which the readiness report states instead of
        implying a full sphere of reachable views.
        """

        pool = getattr(self, "_last_pool_for_history", None)
        if pool is None:
            return set()
        try:
            feasible = tuple(getattr(pool, "feasible", ()) or ())
        except Exception:  # noqa: BLE001
            return set()
        origin = tuple(float(value) for value in frame.origin)
        reachable: set[str] = set()
        for candidate in feasible:
            pose = getattr(candidate, "camera_pose_world_optical", None)
            try:
                position = tuple(float(pose[row][3]) for row in range(3))
            except Exception:  # noqa: BLE001
                continue
            look = tuple(position[axis] - origin[axis] for axis in range(3))
            norm = sum(value * value for value in look) ** 0.5
            if norm < 1e-9:
                continue
            look = tuple(value / norm for value in look)
            best_id = ""
            best_cos = -2.0
            for view in views:
                cosine = sum(
                    float(a) * float(b) for a, b in zip(view.direction_vector, look)
                )
                if cosine > best_cos:
                    best_id, best_cos = view.direction_id, cosine
            if best_id and best_cos >= self._REACHABLE_CONE_COS:
                reachable.add(best_id)
        return reachable

    @staticmethod
    def _frame_outside_fraction(frame: Any, points: Any) -> float:
        """Fraction of measured points outside the current object box."""

        try:
            import numpy as np

            array = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            if array.shape[0] == 0:
                return 0.0
            origin = np.asarray(frame.origin, dtype=np.float64).reshape(3)
            axes = np.asarray(frame.axes, dtype=np.float64).reshape(3, 3)
            extent = np.asarray(frame.extent, dtype=np.float64).reshape(3)
            local = (array - origin) @ axes.T
            outside = np.any(np.abs(local) > 0.5 * extent + 1e-9, axis=1)
            return float(np.mean(outside))
        except Exception:  # noqa: BLE001 - a bad metric must not stop scanning
            return 0.0

    @staticmethod
    def _band_coverage(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        """Per-axis axial band coverage from observed surface counts."""

        total = sum(float(row.get("observed_surface_count", 0) or 0) for row in rows)
        if total <= 0.0:
            return {}
        bands: dict[int, float] = {}
        for row in rows:
            cell = row.get("cell")
            count = float(row.get("observed_surface_count", 0) or 0)
            if not isinstance(cell, Sequence) or len(cell) != 3:
                continue
            bands[int(cell[0])] = bands.get(int(cell[0]), 0.0) + count
        if not bands:
            return {}
        n_bands = max(bands) + 1
        return {
            f"x{index}": round(min(1.0, bands.get(index, 0.0) / total * n_bands), 4)
            for index in range(n_bands)
        }

    def _generic_region_rows(self) -> list[dict[str, Any]]:
        state = self._generic_state
        if not state:
            return []
        rows: list[dict[str, Any]] = []
        for row in state["rows"]:
            payload = row.as_dict()
            payload["expected_presence"] = round(float(row.hypothesis_confidence), 4)
            payload["expected_confidence"] = round(float(row.hypothesis_confidence), 4)
            rows.append(payload)
        return rows

    def _region_probes(
        self, region_index: Sequence[Mapping[str, Any]], *, limit: int = 10
    ) -> tuple[_RegionProbe, ...]:
        """Build probes for UNKNOWN / UNRESOLVED sectors from bounds only.

        This is the interface that makes a VLM request like "scan the belly"
        executable even when the belly has zero SURFACE voxels: the probe point
        is the region-box centre and the directions are the outward sector axes.
        Feasibility is still checked by the normal provider.
        """

        try:
            if bool(
                getattr(getattr(self, "config", None), "generic_spatial_enabled", False)
            ) and getattr(self, "_generic_state", None):
                from .generic_spatial import generic_region_probe_specs

                return tuple(
                    _RegionProbe(
                        region_id=spec.region_id,
                        point_world=tuple(spec.point_world),
                        directions=tuple(tuple(v) for v in spec.directions),
                        priority=float(spec.priority),
                    )
                    for spec in generic_region_probe_specs(
                        self._generic_state["rows"],
                        self._generic_state["views"],
                        max_regions=int(limit),
                        min_hypothesis=0.3,
                    )
                )
            from .coarse_to_fine_regions import RegionRow, region_probe_specs

            fields = set(RegionRow.__dataclass_fields__)
            table = tuple(
                RegionRow(**{key: value for key, value in dict(row).items() if key in fields})
                for row in region_index
                if isinstance(row, Mapping) and row.get("expected_presence") is not None
            )
            if table:
                return tuple(
                    _RegionProbe(
                        region_id=spec.region_id,
                        point_world=tuple(spec.point_world),
                        directions=tuple(tuple(v) for v in spec.directions),
                        priority=float(spec.priority),
                    )
                    for spec in region_probe_specs(table, max_regions=int(limit))
                )
        except Exception as exc:  # noqa: BLE001 - legacy rows still work
            log = getattr(self, "_log", None)
            if log:
                log(f"[c2f] region probe specs unavailable: {exc}")

        wanted: list[tuple[float, _RegionProbe]] = []
        for row in region_index:
            region_id = str(row.get("region_id", "") or "")
            if not region_id:
                continue
            status = str(row.get("status", "") or "").upper()
            observed = int(row.get("observed_surface_count", 0) or 0)
            frontier = int(row.get("frontier_voxel_count", 0) or 0)
            if status == "OBSERVED" and frontier == 0:
                continue
            try:
                lo = tuple(float(v) for v in row.get("bounds_lo") or ())
                hi = tuple(float(v) for v in row.get("bounds_hi") or ())
            except (TypeError, ValueError):
                continue
            if len(lo) != 3 or len(hi) != 3:
                continue
            point = tuple(0.5 * (lo[i] + hi[i]) for i in range(3))
            suffix = region_id.rsplit("_", 1)[-1]
            sector = region_id.rsplit("_", 1)[-1]
            # The fuselage sector label is the last token for single-sector ids
            # (fus_x3_zp); diagonal ids carry two tokens (fus_x3_yp_zp).
            parts = region_id.split("_")
            tokens = tuple(parts[2:]) if len(parts) >= 4 else (suffix,)
            directions: list[tuple[float, float, float]] = []
            vector = [0.0, 0.0, 0.0]
            if "yp" in tokens:
                vector[1] += 1.0
            if "yn" in tokens:
                vector[1] -= 1.0
            if "zp" in tokens:
                vector[2] += 1.0
            if "zn" in tokens:
                vector[2] -= 1.0
            norm = sum(v * v for v in vector) ** 0.5
            if norm > 1e-9:
                directions.append(tuple(v / norm for v in vector))
            priority = (1.0 if status == "UNKNOWN" or observed == 0 else 0.0) + min(
                1.0, frontier / 200.0
            )
            if "zn" in tokens:
                priority += 0.15
            wanted.append(
                (
                    -priority,
                    _RegionProbe(
                        region_id=region_id,
                        point_world=(float(point[0]), float(point[1]), float(point[2])),
                        directions=tuple(directions),
                        priority=float(priority),
                    ),
                )
            )
        wanted.sort(key=lambda item: (item[0], item[1].region_id))
        return tuple(probe for _, probe in wanted[: int(limit)])

    def _annotate_candidate_regions(self, pool: Any, harness: Any) -> Any:
        """Bind candidates to RegionGrid sectors by their target point (D1 P0-1).

        The candidate provider numbers its target patches on its own grid, so a
        name lookup against ``SurfacePatchIndex`` is not reliable; the physical
        target point is.  Points outside the frozen grid stay unbound (UNMAPPED)
        rather than being clipped to a nearest sector.
        """

        generic = bool(getattr(self.config, "generic_spatial_enabled", False))
        grid = (
            getattr(self, "_generic_grid", None)
            if generic
            else getattr(getattr(harness, "belief", None), "region_grid", None)
        )
        if grid is None:
            return pool
        if not generic and not bool(getattr(grid, "frozen", False)):
            return pool
        try:
            import numpy as np

            ids_attr = grid.region_ids
            ids = tuple(ids_attr() if callable(ids_attr) else ids_attr)
            annotated = []
            for candidate in getattr(pool, "candidates", ()) or ():
                point = getattr(candidate, "target_point_world", None)
                if point is None or len(point) != 3:
                    annotated.append(candidate)
                    continue
                arr = np.asarray(point, dtype=float)
                if not np.all(np.isfinite(arr)):
                    annotated.append(candidate)
                    continue
                try:
                    idx = int(grid.assign(arr.reshape(1, 3))[0])
                except Exception:  # noqa: BLE001 - unbound is honest
                    annotated.append(replace(candidate, target_region_ids=()))
                    continue
                if 0 <= idx < len(ids):
                    # In generic mode the object grid is authoritative.  A
                    # provider may already have attached a legacy fuselage id;
                    # replace it so the VLM never sees two id namespaces.
                    annotated.append(replace(candidate, target_region_ids=(str(ids[idx]),)))
                else:
                    annotated.append(replace(candidate, target_region_ids=()))
            return replace(pool, candidates=tuple(annotated))
        except Exception as exc:  # noqa: BLE001 - binding must not break scanning
            self._log(f"[d1] candidate region annotation failed: {exc}")
            return pool

    def _apply_gain_feedback(self, pool: Any) -> Any:
        """Down-weight candidates whose executed observation measured zero new surface.

        Two consecutive measured-zero executions zero the candidate's predicted
        gains; one zero halves them.  This is the M5 execution-feedback link that
        stops a policy from re-selecting a candidate the map already saturated.
        """

        if not self._candidate_zero_streak:
            return pool
        changed = 0
        updated = []
        for candidate in getattr(pool, "candidates", ()) or ():
            streak = int(self._candidate_zero_streak.get(str(getattr(candidate, "candidate_id", "")), 0))
            if streak <= 0:
                updated.append(candidate)
                continue
            factor = 0.0 if streak >= 2 else 0.5
            surface = float(getattr(candidate, "predicted_surface_gain", 0.0) or 0.0) * factor
            free = float(getattr(candidate, "predicted_free_unknown_gain", 0.0) or 0.0) * factor
            updated.append(
                replace(
                    candidate,
                    predicted_surface_gain=int(round(surface)),
                    predicted_free_unknown_gain=int(round(free)),
                    # Keep the provider's actual total-gain convention; the
                    # previous `surface + free` reweighted free space 20x.
                    predicted_total_gain=surface + 0.05 * min(free, 2.0 * surface + 100.0),
                )
            )
            changed += 1
        if not changed:
            return pool
        self._log(f"[m5] gain feedback updated {changed} candidate(s)")
        return replace(pool, candidates=tuple(updated))

    # ------------------------------------------- M5 online gain calibration
    def _apply_source_calibration(self, pool: Any) -> Any:
        """Re-rank ``pool`` by each candidate source's measured reliability.

        The calibrated number is a *ranking key* kept beside the raw prediction
        (``predicted_total_gain`` is not rewritten): the ledger must never measure
        its own correction, and the prediction error stays comparable to the
        promise the provider made.  Demoted sources move to the back of the
        ordering but stay in the pool -- the policy may still pick one, and the
        step record keeps the factor it carried.  With an empty ledger the pool
        is returned untouched, so the first step is byte-identical to today.
        """

        candidates = tuple(getattr(pool, "candidates", ()) or ())
        self._calibration_applied = {}
        ledger = getattr(self, "_gain_calibration", None)
        if ledger is None or not candidates:
            return pool
        snapshot = ledger.as_dict()
        if not any(int(entry.get("samples", 0) or 0) > 0 for entry in snapshot.values()):
            return pool
        rows: list[dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            source = _calibration_key(candidate)
            factor = float(ledger.factor(source))
            demoted = bool(ledger.is_demoted(source))
            base = float(getattr(candidate, "predicted_total_gain", 0.0) or 0.0)
            rows.append(
                {
                    "candidate": candidate,
                    "index": index,
                    "candidate_id": str(getattr(candidate, "candidate_id", "")),
                    "factor": factor,
                    "demoted": demoted,
                    "rank_key": base * factor,
                }
            )
        # Demoted sources last, then by calibrated gain descending; the original
        # index keeps the provider's order among equal keys (stable ordering).
        rows.sort(key=lambda row: (row["demoted"], -row["rank_key"], row["index"]))
        self._calibration_applied = {
            row["candidate_id"]: {
                "factor": row["factor"],
                "demoted": row["demoted"],
                "rank_key": row["rank_key"],
            }
            for row in rows
        }
        # Stamp the factor onto each candidate.  Re-ranking alone leaves the raw
        # promise as the only number downstream sees, so the completion gate
        # compared an uncalibrated 240 against a 40 threshold while the source's
        # measured factor was 0.035.  Metadata travels into the snapshot, which
        # is where the gate reads it.  Candidates without a metadata field keep
        # their shape (the ranking still uses the factor from the row above).
        def _stamped(candidate: Any, factor: float, demoted: bool) -> Any:
            metadata = getattr(candidate, "metadata", None)
            if metadata is None:
                return candidate
            try:
                return replace(
                    candidate,
                    metadata={
                        **dict(metadata or {}),
                        "calibration_factor": factor,
                        "calibration_demoted": demoted,
                    },
                )
            except TypeError:  # not a dataclass field
                return candidate

        stamped = tuple(
            _stamped(row["candidate"], row["factor"], row["demoted"]) for row in rows
        )
        reordered = tuple(row["candidate"] for row in rows)
        if reordered == candidates and stamped == candidates:
            return pool
        self._log(
            "[m5] gain calibration re-ranked pool: "
            + ", ".join(
                f"{row['candidate_id']}={row['factor']:.2f}"
                + ("(demoted)" if row["demoted"] else "")
                for row in rows[:4]
            )
        )
        return replace(pool, candidates=stamped)

    def _record_gain_calibration(
        self,
        *,
        candidate: Any,
        predicted: float | None,
        actual: int | None,
    ) -> tuple[float | None, bool | None]:
        """Fold one realised discovery outcome into the ledger.

        ``actual`` is ``None`` when this step fused nothing (nothing was
        measured) and ``predicted`` is ``None`` when the candidate carried no
        discovery prediction; either way no sample is recorded.  A non-positive
        prediction is still handed to the ledger so it counts as ``excluded``
        instead of silently disappearing.  Returns the executed source's factor
        and demotion state after the update.
        """

        ledger = getattr(self, "_gain_calibration", None)
        if ledger is None or candidate is None or predicted is None or actual is None:
            return None, None
        source = _calibration_key(candidate)
        factor = float(ledger.record(source, float(predicted), float(actual)))
        return factor, bool(ledger.is_demoted(source))

    def _stamp_calibration(self, record: StepRecordV2, candidate_id: str | None) -> None:
        """Copy the applied source factor for ``candidate_id`` onto ``record``."""

        row = (getattr(self, "_calibration_applied", None) or {}).get(
            str(candidate_id or "")
        )
        record.calibration_factor = float(row["factor"]) if row is not None else None
        record.calibration_demoted = bool(row["demoted"]) if row is not None else None

    @staticmethod
    def _discovery_prediction(candidate: Any) -> float | None:
        """The candidate's discovery promise (M5), or ``None`` when unstated.

        ``predicted_new_surface_voxels`` is the objective the fused
        ``new_surface_voxels`` count is comparable to.  A candidate record that
        predates the field only carries ``predicted_surface_gain`` -- the frontier
        *completion* count, a different quantity -- so that value is used only as
        a last resort.  The gain ledger and the stored prediction error both read
        this one value, so they can never disagree.
        """

        if candidate is None:
            return None
        discovery = getattr(candidate, "predicted_new_surface_voxels", None)
        if isinstance(discovery, (int, float)):
            return float(discovery)
        completion = getattr(candidate, "predicted_surface_gain", None)
        return float(completion) if isinstance(completion, (int, float)) else None

    def _annotate_pool_identity(self, pool: Any, commit: Any) -> Any:
        """Return a pool whose candidates carry geometry/pool identity (D1)."""
        try:
            identities = {item.candidate_id: item for item in commit.identities}
            superseded = set(getattr(commit, "superseded", ()) or ())
            version = int(getattr(commit, "version", 0) or 0)
            annotated = []
            for candidate in getattr(pool, "candidates", ()) or ():
                cid = str(getattr(candidate, "candidate_id", ""))
                item = identities.get(cid)
                if not hasattr(candidate, "geometry_hash"):
                    annotated.append(candidate)
                    continue
                geometry = (
                    getattr(item, "geometry_hash", None)
                    if item is not None
                    else getattr(candidate, "geometry_hash", None)
                )
                annotated.append(
                    replace(
                        candidate,
                        geometry_hash=geometry,
                        pool_version=version or None,
                        geometry_changed=bool(cid in superseded),
                    )
                )
            return replace(pool, candidates=tuple(annotated))
        except Exception as exc:  # noqa: BLE001 - identity must not break scanning
            self._log(f"[d1] candidate identity annotation failed: {exc}")
            return pool

    def _pool_identity_payload(self, pool: Any) -> dict[str, dict[str, Any]] | None:
        """Candidate identity rows for the snapshot (D1 P0-2), or ``None``."""
        if not self.config.candidate_identity_enabled:
            return None
        rows: dict[str, dict[str, Any]] = {}
        for candidate in getattr(pool, "candidates", ()) or ():
            cid = str(getattr(candidate, "candidate_id", ""))
            geometry = getattr(candidate, "geometry_hash", None)
            version = getattr(candidate, "pool_version", None)
            if not cid or geometry is None:
                continue
            rows[cid] = {
                "geometry_hash": str(geometry),
                "pool_version": int(version) if version is not None else None,
                "geometry_changed": bool(getattr(candidate, "geometry_changed", False)),
                "logical_target_key": getattr(candidate, "logical_target_key", None),
            }
        return rows or None

    # ------------------------------------------------------------- D1 region
    def _region_patch_map(self, harness: Any) -> tuple[dict[str, list[str]], int]:
        """Map ``region_id -> [patch_id]`` from live snapshot truth (D1 P0-1).

        Patches are assigned by centroid via the frozen :class:`RegionGrid`;
        a centroid outside the grid's frozen bounds is counted as unmapped
        instead of being clipped to the nearest sector.
        """
        import numpy as np

        grid = getattr(getattr(harness, "belief", None), "region_grid", None)
        patch_index = getattr(getattr(harness, "evidence", None), "patch_index", None)
        if grid is None or patch_index is None or not bool(getattr(grid, "frozen", False)):
            return {}, 0
        try:
            records = tuple(patch_index.records())
        except Exception:  # noqa: BLE001
            return {}, 0
        lo = getattr(grid, "lo", None)
        hi = getattr(grid, "hi", None)
        if lo is None or hi is None:
            return {}, 0
        lo_arr = np.asarray(lo, dtype=float)
        hi_arr = np.asarray(hi, dtype=float)
        mapping: dict[str, list[str]] = {}
        unmapped = 0
        for record in records:
            centroid = np.asarray(getattr(record, "centroid_world_m", ()), dtype=float)
            if centroid.shape != (3,) or not np.all(np.isfinite(centroid)):
                unmapped += 1
                continue
            if not bool(np.all(centroid >= lo_arr) and np.all(centroid <= hi_arr)):
                unmapped += 1
                continue
            try:
                index = int(grid.assign(centroid.reshape(1, 3))[0])
                region_id = str(grid.region_ids[index])
            except Exception:  # noqa: BLE001
                unmapped += 1
                continue
            mapping.setdefault(region_id, []).append(str(record.patch_id))
        for patch_ids in mapping.values():
            patch_ids.sort()
        return mapping, unmapped

    @staticmethod
    def _done_points(target: Any) -> Any:
        """Centres of SURFACE voxels that reached the ``done`` (multi-view) state."""

        import numpy as np

        state = np.asarray(getattr(target, "state"), dtype=np.uint8)
        done = np.asarray(getattr(target, "done"), dtype=np.uint8)
        mask = (state == 2) & (done != 0)
        if not bool(mask.any()):
            return np.zeros((0, 3), dtype=np.float64)
        dims = np.asarray(getattr(target, "dims"), dtype=np.int64)
        dny = int(dims[1] * dims[2])
        dz = int(dims[2])
        flat = np.flatnonzero(mask)
        ix = flat // dny
        rem = flat % dny
        iy = rem // dz
        iz = rem % dz
        centres = np.stack([ix, iy, iz], axis=1).astype(np.float64) + 0.5
        lo = np.asarray(getattr(target, "lo"), dtype=np.float64).reshape(3)
        res = float(getattr(target, "res", getattr(target, "spec").res))
        return centres * res + lo

    def _coarse_region_rows(self, harness: Any) -> list[dict[str, Any]]:
        """Build the coarse-to-fine Region table from live sensor evidence only."""

        if bool(getattr(self.config, "generic_spatial_enabled", False)):
            self._generic_step(harness)
            return self._generic_region_rows()

        from .coarse_to_fine_regions import build_region_rows

        grid = getattr(getattr(harness, "belief", None), "region_grid", None)
        if grid is None or not bool(getattr(grid, "frozen", False)):
            return []
        target_env = getattr(harness.belief, "target_map", None)
        if target_env is None:
            return []
        surface = target_env.surface_points()
        done = self._done_points(target_env)
        rows = build_region_rows(surface, fine_points_xyz=done, grid=grid)
        return [row.as_dict() for row in rows]

    def _attach_coarse_model(
        self,
        snapshot_dict: dict[str, Any],
        harness: Any,
        region_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        if not bool(getattr(self.config, "region_binding_enabled", False)) and not bool(
            getattr(self.config, "generic_spatial_enabled", False)
        ):
            return
        meta = dict(snapshot_dict.get("metadata") or {})
        if meta.get("coarse_model"):
            return
        meta["coarse_model"] = self._coarse_model(harness, region_rows)
        if bool(getattr(self.config, "generic_spatial_enabled", False)) and self._generic_state:
            state = self._generic_state
            rows = [dict(row.as_dict()) for row in state["rows"]]
            meta["region_table_version"] = "m5.generic.regions.1"
            meta["object_frame"] = state["frame"].as_dict()
            meta["band_coverage"] = self._band_coverage(rows)
            meta["coarse_readiness"] = {
                "ready": bool(state["ready"]),
                "reasons": list(state["reasons"]),
                "metrics": dict(state["metrics"]),
            }
            # P0-2: every region row is part of the denominator.  Filtering the
            # denominator by confidence hid exactly the unobserved cells the
            # coverage metric must expose, pinning it at 1.0.
            observed = [row for row in rows if int(row.get("observed_surface_count", 0) or 0) > 0]
            unresolved = [row for row in rows if int(row.get("observed_surface_count", 0) or 0) <= 0]
            eligible_total = len(rows)
            meta["observed_region_count"] = len(observed)
            meta["unobserved_region_count"] = len(unresolved)
            meta["region_coverage_fraction"] = (
                len(observed) / float(eligible_total) if eligible_total else None
            )
            # A cell no reachable pose can see is a blind spot, not unfinished
            # work.  On the 2026-11-29 aircraft run this counter sat at 146-169
            # (wing-root shadows) and held the gate at INCOMPLETE while 95.8 %
            # of the GT surface was already covered.
            reachable_regions = self._reachable_region_ids_for_gate()
            meta["high_value_unobserved_count"] = sum(
                1
                for row in unresolved
                if str(row.get("structural_hypothesis") or "") != "unobserved_open"
                and float(row.get("hypothesis_confidence", 0.0) or 0.0) >= 0.6
                and (
                    not reachable_regions
                    or str(row.get("region_id")) in reachable_regions
                )
            )
            meta["high_value_unobserved_reachable_only"] = bool(reachable_regions)
            meta["structural_hypotheses"] = [
                {
                    "hypothesis_id": str(row.get("region_id")),
                    "confidence": float(row.get("hypothesis_confidence", 0.0) or 0.0),
                    "supported": int(row.get("observed_surface_count", 0) or 0) > 0,
                }
                for row in rows
            ][:48]
            recent_errors = [
                float(item.get("position_error_m"))
                for item in self._decision_history[-5:]
                if isinstance(item, Mapping) and item.get("position_error_m") is not None
            ]
            if recent_errors:
                meta["pose_drift_proxy_m"] = max(recent_errors)
            meta["object_model"] = self._object_model(state)
            last = self._decision_history[-1] if self._decision_history else None
            if isinstance(last, Mapping):
                meta["last_action_feedback"] = {
                    "step": last.get("step"),
                    "action": last.get("action"),
                    "candidate_id": last.get("executed_candidate_id")
                    or last.get("candidate_id"),
                    "target_region_ids": list(last.get("target_region_ids") or ()),
                    "target_patch_ids": list(last.get("target_patch_ids") or ()),
                    "predicted_surface_gain": last.get("predicted_surface_gain"),
                    "actual_new_surface_voxels": last.get("actual_new_surface_voxels"),
                    "gain_available": last.get("gain_available"),
                    "position_error_m": last.get("position_error_m"),
                    "outcome": (
                        "NO_NEW_SURFACE"
                        if last.get("gain_available")
                        and last.get("actual_new_surface_voxels") == 0
                        else "MEASURED"
                        if last.get("gain_available")
                        else "UNMEASURED"
                    ),
                }
        snapshot_dict["metadata"] = meta

    def _object_model(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Persistent, sensor-grounded summary of what the agent knows about the object.

        This is a view over the same frame and region evidence used for planning;
        it is not a second map.  Structural hypotheses remain hypotheses: a cell
        with no measured surface is reported as unobserved, never as a missing
        part, and the VLM is told which cells are only priors.
        """

        rows = [dict(row.as_dict()) for row in state.get("rows", ())]
        frame = state["frame"]
        grid = state["grid"]
        views = state.get("views", ())
        observed = [row for row in rows if int(row.get("observed_surface_count", 0) or 0) > 0]
        unresolved = [row for row in rows if int(row.get("observed_surface_count", 0) or 0) == 0]
        hypotheses = [
            {
                "region_id": row["region_id"],
                "cell": list(row.get("cell") or ()),
                "center": list(row.get("center") or ()),
                "hypothesis": row.get("structural_hypothesis"),
                "confidence": row.get("hypothesis_confidence"),
                "evidence_source": row.get("evidence_source"),
                "status": "HYPOTHESIS_ONLY",
            }
            for row in unresolved
            if float(row.get("hypothesis_confidence", 0.0) or 0.0) >= 0.6
        ]
        covered_views = sum(1 for view in views if bool(getattr(view, "observed", False)))
        return {
            "version": 1,
            "geometry": {
                "frame_id": frame.frame_id,
                "frame_revision": frame.version,
                "origin": list(frame.origin),
                "axes": [list(axis) for axis in frame.axes],
                "extent": list(frame.extent),
                "confidence": frame.confidence,
                "source": frame.source,
                "grid_bins": list(grid.bins),
                "cell_size_m": list(grid.cell_size),
            },
            "surface": {
                "observed_cell_count": len(observed),
                "total_cell_count": len(rows),
                "observed_surface_points": int(
                    sum(int(row.get("observed_surface_count", 0) or 0) for row in rows)
                ),
            },
            "coverage": {
                "region_fraction": (len(observed) / float(len(rows)) if rows else None),
                "direction_observed": covered_views,
                "direction_total": len(views),
                "direction_fraction": (covered_views / float(len(views)) if views else None),
            },
            "unobserved_cells": [
                {
                    "region_id": row["region_id"],
                    "cell": list(row.get("cell") or ()),
                    "status": row.get("status"),
                    "hypothesis_confidence": row.get("hypothesis_confidence"),
                    "evidence_source": row.get("evidence_source"),
                }
                for row in unresolved
            ][:48],
            "structural_hypotheses": hypotheses[:48],
            "notes": [
                "object_model is derived from measured SURFACE points and executed captures only",
                "unobserved cells are not evidence that a part is missing",
                "hypothesis_confidence is a geometric prior, not a semantic verification",
            ],
        }

    def _coarse_model(self, harness: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Sensor-only object frame + coarse summary for the VLM prompt."""

        try:
            import numpy as np

            if bool(getattr(self.config, "generic_spatial_enabled", False)) and self._generic_state:
                summary = dict(self._generic_state["model"])
                summary["object_frame"] = self._generic_state["frame"].as_dict()
                summary["region_table_version"] = "m5.generic.regions.1"
                summary["band_coverage"] = self._band_coverage(
                    [dict(row.as_dict()) for row in self._generic_state["rows"]]
                )
                summary["coarse_readiness"] = {
                    "ready": bool(self._generic_state["ready"]),
                    "reasons": list(self._generic_state["reasons"]),
                    "metrics": dict(self._generic_state["metrics"]),
                }
                from .coarse_map_view import aggregate_coarse_map

                summary["coarse_map"] = aggregate_coarse_map(
                    harness.belief.target_map
                ).as_dict()
                self._log(
                    "[m5] coarse_map cells="
                    f"{summary['coarse_map']['surface_cells']} surface / "
                    f"{summary['coarse_map']['free_cells']} free / "
                    f"{summary['coarse_map']['unknown_cells']} unknown"
                )
                summary["availability"] = "AVAILABLE"
                return summary
            from .coarse_to_fine_regions import (
                RegionRow,
                coarse_model_summary,
                estimate_object_frame,
            )

            points = np.asarray(harness.belief.target_map.surface_points(), dtype=np.float64)
            if points.ndim != 2 or points.shape[0] < 50:
                return {"availability": "unavailable", "reason": "too_few_surface_points"}
            frame = estimate_object_frame(points)
            fields = set(RegionRow.__dataclass_fields__)
            table = tuple(
                RegionRow(**{key: value for key, value in dict(row).items() if key in fields})
                for row in rows
                if isinstance(row, Mapping) and row.get("expected_presence") is not None
            )
            seen = {
                str(row.get("role", "")).rsplit("_", 1)[-1]
                for row in rows
                if int(row.get("observed_surface_count", 0) or 0) > 0
            }
            sectors = {
                token
                for role in seen
                for token in ("TOP", "BELLY", "LEFT", "RIGHT")
                if token in role
            }
            summary = coarse_model_summary(
                table,
                frame,
                coarse_captures=int(getattr(harness, "valid_observation_count", 0) or 0),
                azimuth_sectors_seen=len(sectors),
            )
            summary["object_frame"] = frame.as_dict()
            summary["availability"] = "AVAILABLE"
            return summary
        except Exception as exc:  # noqa: BLE001 - prompt enrichment must not stop scanning
            self._log(f"[c2f] coarse model unavailable: {exc}")
            return {"availability": "unavailable", "reason": type(exc).__name__}

    def _with_region_reachability(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Fill ``feasible_candidate_count`` from the live candidate pool.

        ``RegionRow`` carries ``feasible_candidate_count`` with a dataclass
        default of ``0`` and nothing ever assigns it, yet the prompt calls
        ``region_index`` "the authoritative region table".  The model was
        therefore told that *every* region had no feasible view while the pool
        in fact held 30-40 feasible candidates per round (measured 2026-11-27 on
        m5_reach_fix24: 787 unobserved-region rows, 0 of them with a candidate).
        The pool is the only honest source for this number, so it is counted
        here instead of being left at the default.
        """

        pool = getattr(self, "_last_pool_for_history", None)
        counts: dict[str, int] = {}
        for candidate in (getattr(pool, "candidates", ()) or ()):
            if getattr(candidate, "feasible", None) is not True:
                continue
            for region_id in (getattr(candidate, "target_region_ids", ()) or ()):
                key = str(region_id)
                counts[key] = counts.get(key, 0) + 1
        out: list[dict[str, Any]] = []
        for row in rows:
            patched = dict(row)
            patched["feasible_candidate_count"] = int(
                counts.get(str(patched.get("region_id") or ""), 0)
            )
            out.append(patched)
        return out

    def _region_index(self, harness: Any) -> tuple[list[dict[str, Any]], str]:
        """All 48 region summaries for ``metadata.region_index`` (D1 P0-1)."""
        if bool(getattr(self.config, "generic_spatial_enabled", False)):
            try:
                rows = self._coarse_region_rows(harness)
                if rows:
                    return self._with_region_reachability(rows), "M5_GENERIC_REGION_TABLE_V1"
            except Exception as exc:  # noqa: BLE001
                self._log(f"[m5] generic region table unavailable: {exc}")
        if bool(getattr(self.config, "region_binding_enabled", False)):
            try:
                rows = self._coarse_region_rows(harness)
                if rows:
                    return self._with_region_reachability(rows), "COARSE_TO_FINE_REGION_TABLE_V1"
            except Exception as exc:  # noqa: BLE001 - fall back to D1 rows
                self._log(f"[c2f] region table unavailable: {exc}")
        try:
            summaries = tuple(harness.belief.get_region_summaries())
        except Exception:  # noqa: BLE001
            return [], "UNAVAILABLE"
        rows: list[dict[str, Any]] = []
        for summary in summaries:
            status = getattr(summary, "status", None)
            rows.append(
                {
                    "region_id": str(getattr(summary, "region_id", "")),
                    "status": getattr(status, "value", str(status)),
                    "observed_surface_count": int(
                        getattr(summary, "observed_surface_count", 0) or 0
                    ),
                    "observation_count": int(getattr(summary, "observation_count", 0) or 0),
                    "frontier_voxel_count": int(
                        getattr(summary, "frontier_voxel_count", 0) or 0
                    ),
                    "done_surface_count": int(getattr(summary, "done_surface_count", 0) or 0),
                    "bounds_lo": list(getattr(summary, "bounds_lo", ()) or ()),
                    "bounds_hi": list(getattr(summary, "bounds_hi", ()) or ()),
                }
            )
        return rows, "SNAPSHOT_CENTROID_ASSIGN" if rows else "UNAVAILABLE"

    def _write_step_versions(
        self,
        harness: Any,
        *,
        step: int,
        snapshot_id: str,
        map_version: int,
        observation: Any,
        env_version: int | None = None,
    ) -> None:
        runtime = self._versioning_runtime(harness)
        if runtime is None or not runtime.config.step_versions:
            return
        try:
            runtime.write_step(
                step=step,
                snapshot_id=snapshot_id,
                map_version=map_version,
                env_version=env_version,
                state_fingerprint=runtime.fingerprint(observation).as_dict(),
                evidence=(
                    None
                    if runtime.last_derivation is None
                    else {
                        "version": runtime.last_derivation.version,
                        "signature": runtime.last_derivation.signature,
                        "cache_key": list(runtime.last_derivation.cache_key),
                    }
                ),
                candidate_pool=None if runtime.pool is None else runtime.pool.reference_set([]),
            )
        except Exception as exc:  # noqa: BLE001 - recording must never kill the loop
            self._log(f"[b2a] step {step}: versions record failed: {exc}")

    @staticmethod
    def _stale_basis(snapshot_dict: Mapping[str, Any]):
        """Rebuild a ``DecisionBasis`` from a published snapshot dict."""
        from .versioning import AVAILABLE, DecisionBasis, VersionEntry, VersionVector

        meta = dict(snapshot_dict.get("metadata") or {})
        versions = meta.get("versions")
        snapshot_id = str(meta.get("snapshot_id", "") or "")
        if not versions or not snapshot_id:
            return None
        try:
            vector = VersionVector(
                **{
                    name: VersionEntry(
                        value=payload.get("value"),
                        semantics=payload.get("semantics", ""),
                        detection=payload.get("detection", ""),
                        availability=payload.get("availability", AVAILABLE),
                    )
                    for name, payload in versions.items()
                }
            )
        except Exception:  # noqa: BLE001 - a malformed vector is "unknown", not a crash
            return None
        fingerprint = meta.get("state_fingerprint") or {}
        return DecisionBasis(
            snapshot_id=snapshot_id,
            versions=vector,
            state_fingerprint=fingerprint.get("digest"),
        )

    def _guard_report(
        self,
        snapshot: Mapping[str, Any],
        *,
        remaining_steps: int,
        pool: Any,
        failures: int,
        budget_exhausted: bool = False,
        no_feasible: bool = False,
    ) -> Any | None:
        if self.stop_guard is None:
            return None
        context = snapshot_to_scan_context(snapshot)
        return self.stop_guard.evaluate(
            context,
            remaining_steps=remaining_steps,
            feasible_candidate_count=self._feasible_count(pool),
            best_candidate_gain=self._best_gain(pool),
            recent_execution_failures=failures,
            budget_exhausted=budget_exhausted,
            no_feasible_candidates=no_feasible,
        )

    def _guard_allows(self, report: Any) -> bool:
        return bool(getattr(report, "allowed", False))

    @staticmethod
    def _flat_metrics(snapshot: Mapping[str, Any]) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        evidence = snapshot.get("reconstruction_evidence") or {}
        for family in ("completeness", "reliability", "exploration", "visibility", "uncertainty"):
            segment = evidence.get(family) or {}
            if not isinstance(segment, Mapping):
                continue
            for name, payload in segment.items():
                if isinstance(payload, Mapping) and payload.get("value") is not None:
                    metrics[name] = payload.get("value")
        return metrics

    def _surface_growth(self, snapshot: Mapping[str, Any]) -> float | None:
        meta = dict(snapshot.get("metadata") or {})
        target = snapshot.get("target_map") or {}
        version = int(meta.get("map_version", -1) or -1)
        surface = target.get("surface_voxels")
        if version < 0 or surface is None:
            return None
        self._surface_history[version] = int(surface)
        window = 2
        earlier = [v for v in self._surface_history if v <= version - window]
        if not earlier:
            return None
        base_version = max(earlier)
        return float(int(surface) - self._surface_history[base_version])

    def _coarse_completion_report(
        self,
        snapshot: Mapping[str, Any],
        *,
        remaining_steps: int,
        pool: Any,
        failures: int,
        budget_exhausted: bool = False,
    ) -> Any:
        from .coarse_to_fine_completion import evaluate_completion

        meta = dict(snapshot.get("metadata") or {})
        target = snapshot.get("target_map") or {}
        coarse = dict(meta.get("coarse_model") or {})
        surface = target.get("surface_voxels")
        done = target.get("done_voxels")
        remaining_surface = (
            None if surface is None or done is None else max(0.0, float(surface) - float(done))
        )
        best_gain = None
        feasible_count = 0
        try:
            feasible = [
                candidate
                for candidate in (getattr(pool, "candidates", ()) or ())
                if bool(getattr(candidate, "feasible", None) is True)
            ]
            feasible_count = len(feasible)
            gains = [
                float(getattr(candidate, "predicted_surface_gain", 0.0) or 0.0)
                for candidate in feasible
                if getattr(candidate, "predicted_surface_gain", None) is not None
            ]
            best_gain = max(gains) if gains else None
        except Exception:  # noqa: BLE001 - the gate must see "unknown", not a guess
            feasible_count = 0
        return evaluate_completion(
            metrics=self._flat_metrics(snapshot),
            region_rows=tuple(meta.get("region_index") or ()),
            feasible_candidate_count=int(feasible_count),
            best_feasible_surface_gain=best_gain,
            surface_growth_voxels=self._surface_growth(snapshot),
            remaining_surface_voxels=remaining_surface,
            recent_execution_failures=int(failures),
            budget_exhausted=bool(budget_exhausted or remaining_steps <= 0),
            coarse_ready=coarse.get("ready"),
            coarse_captures=coarse.get("coarse_captures"),
            azimuth_sectors_seen=coarse.get("azimuth_sectors_seen"),
            config=self.coarse_completion_config,
        )

    def _completion_gate_report(
        self,
        snapshot: Mapping[str, Any],
        *,
        remaining_steps: int,
        pool: Any,
        failures: int,
        budget_exhausted: bool = False,
        no_feasible: bool = False,
    ) -> Any | None:
        """Evaluate the calibrated completion gate (M5) against the snapshot."""

        if self.completion_gate is None:
            return None
        context = snapshot_to_scan_context(snapshot)
        return self.completion_gate.evaluate(
            context,
            remaining_steps=remaining_steps,
            feasible_candidate_count=self._feasible_count(pool),
            best_candidate_gain=self._best_gain(pool),
            recent_execution_failures=failures,
            budget_exhausted=budget_exhausted,
            no_feasible_candidates=no_feasible,
        )

    def _completion_v2_report(
        self,
        snapshot: Mapping[str, Any],
        *,
        step: int,
        remaining_steps: int,
        budget_exhausted: bool = False,
    ) -> Any | None:
        """Evaluate the five-evidence M5 completion gate (never reads GT)."""

        if self.completion_v2_config is None and self._completion_v2_gate is None:
            return None
        from .completion_gate_v2 import (
            CompletionGateV2,
            CompletionGateV2Config,
            evaluate_from_snapshot,
        )

        if self._completion_v2_gate is None:
            config = self.completion_v2_config or CompletionGateV2Config(
                stable_rounds=int(self.config.completion_v2_stable_rounds)
            )
            self._completion_v2_gate = CompletionGateV2(config)
        payload = dict(snapshot)
        meta = dict(payload.get("metadata") or {})
        payload["metadata"] = meta
        if budget_exhausted or remaining_steps <= 0:
            meta["budget_exhausted"] = True
        verdict = evaluate_from_snapshot(
            payload,
            config=self._completion_v2_gate.config,
            decision_step=int(step),
            gate=self._completion_v2_gate,
        )
        report = verdict.as_dict()
        report["decision_step"] = int(step)
        report["remaining_steps"] = int(remaining_steps)
        self._completion_v2_reports.append(report)
        return verdict

    def _session_record(self, name: str, *, step: int, **payload: Any) -> str | None:
        """Call one session writer, injecting ``step`` only when it wants it."""

        if self.session is None:
            return None
        try:
            method = getattr(self.session, name)
        except Exception as exc:  # noqa: BLE001 - persistence must not kill the run
            self._log(f"[m3-2.2] session.{name} unavailable at step {step}: {exc}")
            return None
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):  # pragma: no cover - builtins only
            parameters = {}
        kwargs = dict(payload)
        if "step" in parameters and "step" not in kwargs:
            kwargs["step"] = step
        try:
            return str(method(**kwargs))
        except Exception as exc:  # noqa: BLE001 - persistence must not kill the run
            self._log(f"[m3-2.2] session.{name} failed at step {step}: {exc}")
            self._session_errors.append(
                {
                    "step": int(step),
                    "writer": str(name),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return None

    def _session_persist_snapshot(
        self,
        *,
        step: int,
        world_state: Any,
        snapshot: Any,
        snapshot_id: str,
        pool: Any,
        map_before: int,
        env_version: int | None = None,
    ) -> None:
        """Persist world/snapshot/candidates before policy decisions.

        Stage B ensures a decision attempt can never reference a snapshot that
        the session never wrote: the snapshot is committed right after it is
        built, before the policy is asked for a decision.  Idempotent by
        ``snapshot_id`` so an EXPAND rebuild can persist both identities.
        """

        if self.session is None:
            return
        sid = str(snapshot_id or "").strip()
        if not sid or sid in self._session_snapshot_ids:
            return
        self._session_record("record_world_state", step=step, world_state=world_state)
        self._session_record("record_snapshot", step=step, snapshot=snapshot)
        self._session_record(
            "record_candidates", step=step, pool_or_list=pool, map_version=map_before
        )
        # Only claim the snapshot is persisted when the file really exists.
        try:
            folder = getattr(self.session, "session_dir", None)
            folder = folder() if callable(folder) else folder
            exists = bool(folder) and (Path(folder) / "snapshots" / f"{sid}.json").is_file()
        except Exception:  # noqa: BLE001
            exists = False
        if not exists:
            self._session_errors.append(
                {
                    "step": int(step),
                    "writer": "record_snapshot",
                    "error": f"snapshot {sid} was not written; decisions cannot reference it",
                }
            )
            return
        self._session_record(
            "record_metrics",
            step=step,
            metrics={
                "phase": "snapshot_committed",
                "map_version": int(map_before),
                "snapshot_id": sid,
                "env_version": env_version,
            },
        )
        self._session_snapshot_ids.add(sid)

    def _session_persist_decision(
        self,
        *,
        step: int,
        decision: Any,
        snapshot_id: str,
        validation: Any,
        map_before: int,
        env_version: int | None = None,
        status: str = "decision_pending_execution",
        observation_id: str | None = None,
    ) -> None:
        """Persist a validated decision and its step link before execution."""

        if self.session is None or decision is None:
            return
        decision_id = str(getattr(decision, "decision_id", "") or "").strip()
        if not decision_id or decision_id in self._session_decision_ids:
            return
        if str(snapshot_id) not in self._session_snapshot_ids:
            # A decision that references an unpersisted snapshot must not be
            # written: it would be a dangling ref.  The snapshot error is
            # already recorded; the integrity report will show INCOMPLETE.
            self._session_errors.append(
                {
                    "step": int(step),
                    "writer": "record_decision",
                    "error": f"refused {decision_id}: snapshot {snapshot_id} not persisted",
                }
            )
            return
        candidate = self._candidate_by_id(
            self._last_pool_for_history, getattr(decision.action, "candidate_id", None)
        )
        extra = None
        if candidate is not None and getattr(candidate, "geometry_hash", None) is not None:
            extra = {
                "candidate_identity": {
                    "candidate_id": str(getattr(candidate, "candidate_id", "")),
                    "geometry_hash": str(candidate.geometry_hash),
                    "candidate_pool_version": getattr(candidate, "pool_version", None),
                    "geometry_changed": bool(getattr(candidate, "geometry_changed", False)),
                    "logical_target_key": getattr(candidate, "logical_target_key", None),
                }
            }
        self._session_record(
            "record_decision",
            step=step,
            decision=decision,
            snapshot_id=str(snapshot_id),
            validation=validation,
            extra=extra,
        )
        self._session_record(
            "append_step_link",
            step=step,
            snapshot_id=str(snapshot_id),
            decision_id=decision_id,
            execution_id=None,
            observation_id=observation_id,
            map_version=map_before,
            env_version=env_version,
            status=status,
        )
        self._session_decision_ids.add(decision_id)

    def _session_persist_execution(
        self,
        *,
        step: int,
        execution_payload: Any,
        decision_id: str,
        execution_id: str,
        snapshot_id: str,
        map_before: int,
        env_version: int | None,
        status: str,
        observation_id: str | None = None,
        observation_fresh: bool | None = None,
    ) -> None:
        """Append the execution record and upsert the step link once."""

        if self.session is None or execution_payload is None:
            return
        eid = str(execution_id or "").strip()
        if not eid or eid in self._session_execution_ids:
            return
        payload = execution_payload
        if observation_id is not None or observation_fresh is not None:
            try:
                payload = dict(execution_payload)
            except Exception:  # noqa: BLE001 - keep the original payload
                payload = execution_payload
            else:
                if observation_id is not None:
                    payload["observation_id"] = str(observation_id)
                if observation_fresh is not None:
                    payload["observation_fresh"] = bool(observation_fresh)
        self._session_record(
            "record_execution",
            step=step,
            execution=payload,
            decision_id=str(decision_id),
            execution_id=eid,
        )
        self._session_record(
            "append_step_link",
            step=step,
            snapshot_id=str(snapshot_id),
            decision_id=str(decision_id),
            execution_id=eid,
            observation_id=observation_id,
            map_version=map_before,
            env_version=env_version,
            status=str(status),
        )
        self._session_execution_ids.add(eid)

    def _termination(
        self,
        code: str,
        reason: str,
        *,
        step: int,
        stop_report: Any | None,
        snapshot: Mapping[str, Any] | None,
        failures: int,
    ) -> dict[str, Any]:
        return _termination_payload(
            code,
            reason,
            step=step,
            stop_report=stop_report,
            snapshot=snapshot,
            failures=failures,
        )

    def _update_multires(self, observation, map_version: int, step: int, record, errors: list[str]) -> None:
        """Mirror one fused frame into the passive multires map (M4-2.2C, C1).

        Never raises into the loop: a mirror fault must not break scanning.
        """

        mirror = self.multires_mirror
        if mirror is None or not bool(getattr(self.config, "multires_mirror", False)):
            return
        if not hasattr(mirror, "update_from_sensor"):
            # A factory: the world bounds only exist after ``simulator.reset()``.
            try:
                target_map = self.simulator.harness.belief.target_map
                lo = [float(v) - 0.10 for v in target_map.lo]
                hi = [float(v) + 0.10 for v in target_map.hi]
                mirror = mirror(bounds=(lo, hi))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"multires mirror factory failed: {exc}")
                self.multires_mirror = None
                return
            self.multires_mirror = mirror
        sensor = getattr(observation, "sensor", None)
        if sensor is None:
            record.notes = tuple(record.notes) + ("multires_unavailable:no_sensor",)
            return
        try:
            import time

            started = time.perf_counter()
            delta = mirror.update_from_sensor(sensor, map_version=int(map_version), step=int(step))
            elapsed = time.perf_counter() - started
            self.multires_summary = mirror.summary()
            # ``summary()`` rebuilds the dict, so keep the running list separately.
            per_step = list(getattr(self, "_multires_steps", ()))
            per_step.append(
                {
                    "step": int(step),
                    "map_version": int(map_version),
                    "elapsed_s": round(elapsed, 6),
                    "new_surface_cells": int(delta.get("coarse_new", 0) or 0),
                    "new_fine_cells": int(delta.get("fine_new", 0) or 0),
                }
            )
            self._multires_steps = per_step
            self.multires_summary["per_step"] = list(per_step)
            record.notes = tuple(record.notes) + (
                f"multires_surface={int(delta.get('coarse_new', 0) or 0)}",
                f"multires_ms={elapsed * 1000.0:.1f}",
            )
        except Exception as exc:  # noqa: BLE001 - the mirror is an observer
            errors.append(f"multires mirror failed at step {step}: {exc}")
            record.notes = tuple(record.notes) + (f"multires_error:{type(exc).__name__}",)

    @staticmethod
    def _quality_payload(harness):
        """Latest per-frame quality + reliability snapshot, or ``(None, None)``."""

        if harness is None:
            return None, None
        quality = getattr(harness, "last_quality", None)
        reliability = None
        memory = getattr(harness, "reliability_memory", None)
        if memory is not None:
            try:
                reliability = memory.snapshot()
            except Exception:  # pragma: no cover - defensive
                reliability = None
        return quality, reliability

    def _attachment_arrays(self) -> tuple[object, object]:
        """Target surface / environment points for the attachment renderer.

        Only computed when attachments are on: the arrays are large and they are
        a rendering input, never part of the snapshot contract.
        """

        if not getattr(self.snapshot_builder, "attachments_enabled", False):
            # A live policy may render its own multimodal attachments even when
            # the snapshot builder does not persist them.  In that case it still
            # needs the map surface cloud, otherwise its point-cloud panel is
            # silently empty while the map already has surface voxels.
            renderer = getattr(self.policy, "_renderer", None)
            if renderer is None:
                renderer = getattr(getattr(self.policy, "inner", None), "_renderer", None)
            if renderer is None:
                return None, None
        points = None
        harness = getattr(self.simulator, "harness", None)
        target_map = getattr(getattr(harness, "belief", None), "target_map", None)
        if target_map is not None and hasattr(target_map, "surface_points"):
            try:
                points = target_map.surface_points()
            except Exception:  # noqa: BLE001 - rendering must never break the loop
                points = None
        env_points = None
        target_env = getattr(self.simulator, "target_env", None)
        if target_env is not None and hasattr(target_env, "obstacle_points"):
            try:
                env_points = target_env.obstacle_points(0.05, 1.5)
            except Exception:  # noqa: BLE001
                env_points = None
        return points, env_points

    # ---------------------------------------------------------------------- run
    def run(self, task: str = "") -> LoopResultV2:
        """Run the loop; on an unexpected exception leave an honest abort trail.

        Stage B does not implement process-crash recovery.  This wrapper only
        writes ``session_abort.json`` with the step and error and then re-raises,
        so a future reader can tell an aborted step from a completed one.
        """

        try:
            return self._run_impl(task)
        except BaseException as exc:  # noqa: BLE001 - re-raised after the trail
            self._write_abort_marker(exc)
            raise

    def _write_session_persistence_report(self, integrity: Mapping[str, Any] | None) -> None:
        """Persist an honest summary of session writes for this episode."""

        if self.session is None:
            return
        try:
            folder = getattr(self.session, "session_dir", None)
            folder = folder() if callable(folder) else folder
            if folder is None:
                return
            links: list[dict[str, Any]] = []
            try:
                links = list(self.session.iter_step_links())
            except Exception:  # noqa: BLE001 - report only
                links = []
            payload = {
                "schema_version": "m4-3.2.stageB.persistence.1",
                "episode_id": str(getattr(self.session, "_episode_id", "") or ""),
                "step_links": len(links),
                "linked_steps": [int(item.get("step", -1)) for item in links],
                "snapshot_ids": sorted(self._session_snapshot_ids),
                "decision_ids": sorted(self._session_decision_ids),
                "execution_ids": sorted(self._session_execution_ids),
                "session_errors": list(self._session_errors),
                "integrity_status": None if integrity is None else integrity.get("status"),
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "crash_recovery_supported": False,
            }
            target = Path(folder) / "session_persistence_report.json"
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, target)
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            self._log(f"[stageB] persistence report failed: {exc}")

    def _write_abort_marker(self, exc: BaseException) -> None:
        if self.session is None:
            return
        try:
            folder = getattr(self.session, "session_dir", None)
            folder = folder() if callable(folder) else folder
            if folder is None:
                return
            target = Path(folder) / "session_abort.json"
            payload = {
                "schema_version": "m4-3.2.stageB.abort.1",
                "episode_id": str(getattr(self.session, "_episode_id", "") or ""),
                "step": int(self._current_step),
                "error": f"{type(exc).__name__}: {exc}",
                "persisted_snapshot_ids": sorted(self._session_snapshot_ids),
                "persisted_decision_ids": sorted(self._session_decision_ids),
                "persisted_execution_ids": sorted(self._session_execution_ids),
                "session_errors": list(self._session_errors),
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "recovery_supported": False,
            }
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, target)
        except Exception as marker_exc:  # noqa: BLE001 - diagnostics only
            self._log(f"[stageB] abort marker failed: {marker_exc}")

    def _run_impl(self, task: str = "") -> LoopResultV2:
        cfg = self.config
        errors: list[str] = []
        steps: list[StepRecordV2] = []
        snapshots: list[str] = []
        decisions: list[str] = []
        guard_reports: list[dict[str, Any]] = []
        completion_reports: list[dict[str, Any]] = []
        coarse_completion_reports: list[dict[str, Any]] = []
        self._completion_v2_reports = []
        coarse_blocked_streak = 0
        gate_blocked_streak = 0
        started = time.perf_counter()

        self.simulator.reset()
        harness = getattr(self.simulator, "harness", None)
        if harness is None:
            raise RuntimeError("simulator has no harness; wrap it with wrap_if_enabled")
        # The world model needs the belief map, which only exists after reset();
        # a callable factory lets the runner defer construction without leaking
        # the simulator object graph into this loop.
        if callable(self.world_model):
            self.world_model = self.world_model(self.simulator)
        if task:
            try:
                harness.start(task)
            except Exception as exc:  # noqa: BLE001 - start is idempotent in M3-1
                errors.append(f"harness.start: {exc}")

        observation = self.simulator.observation()
        if self.on_initial_observation is not None:
            try:
                self.on_initial_observation(observation, harness)
            except Exception as exc:  # diagnostics must not change scan decisions
                errors.append(f"on_initial_observation: {exc}")
        self._setup_recording(harness)
        self._setup_ledger(harness)
        failures = 0
        non_moving = 0
        policy_errors = 0
        step = 0
        self._current_observation_id: str | None = None
        failed_candidates: list[dict[str, Any]] = []
        unseen_steps: list[int] = []
        record_notes: list[str] = []
        primary_rejections: list[str] = []
        # M5: consecutive validator rejections of the policy's own decision, kept
        # across steps because a rejected step is not a decision step (the loop
        # advances the step counter and retries).  Reset when any decision passes.
        validator_rejections = 0
        # M5 decision hygiene: consecutive rejections whose issue is structural
        # (the snapshot has no such target).  ``_STRUCTURAL_REJECTION_LIMIT`` of
        # them spend the existing local fallback instead of a third API call.
        structural_rejections = 0
        stale_rebuilds = 0
        last_snapshot: Mapping[str, Any] | None = None
        last_pool: Any = None
        stop_report = None
        termination = self._termination(
            _TERMINAL_ERROR,
            "loop_started_without_termination",
            step=0,
            stop_report=None,
            snapshot=None,
            failures=0,
        )

        unlimited_steps = int(cfg.max_steps) <= 0
        unlimited_remaining = 1_000_000
        while True:
            self._current_step = int(step)
            remaining = (
                unlimited_remaining
                if unlimited_steps
                else max(0, cfg.max_steps - step)
            )
            api_limit = int(getattr(cfg, "max_api_calls", 0) or 0)
            if api_limit > 0 and int(getattr(self.policy, "calls", 0) or 0) >= api_limit:
                # Measured 2026-11-29: after saturation the loop kept spending the
                # 5-hour window for ~0.03 coverage.  A call budget is a *budget*
                # stop, never a completion claim.
                termination = self._termination(
                    _TERMINAL_API_BUDGET,
                    f"model API budget exhausted ({api_limit} calls); not completion",
                    step=step,
                    stop_report=None,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                self._session_record(
                    "record_metrics",
                    step=step,
                    metrics={"api_calls_used": int(getattr(self.policy, "calls", 0) or 0)},
                )
                break
            if cfg.wall_clock_budget_s is not None and (
                time.perf_counter() - started
            ) >= float(cfg.wall_clock_budget_s):
                termination = self._termination(
                    _TERMINAL_BUDGET,
                    "wall-clock budget exhausted; watchdog STOP_BUDGET is not completion",
                    step=step,
                    stop_report=None,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                self._session_record(
                    "record_metrics",
                    step=step,
                    metrics={
                        "wall_clock_budget_exhausted": True,
                        "elapsed_s": float(time.perf_counter() - started),
                    },
                )
                self._rec_finish(
                    step=step,
                    status="stopped_by_budget",
                    harness=getattr(self.simulator, "harness", None),
                    map_version_after=0,
                    termination=termination,
                    notes=("budget:wall_clock",),
                )
                break
            if remaining <= 0:
                report = self._guard_report(
                    last_snapshot or {},
                    remaining_steps=0,
                    pool=last_pool,
                    failures=failures,
                    budget_exhausted=True,
                )
                stop_report = report
                if report is not None:
                    guard_reports.append(
                        {
                            "step": step,
                            "status": getattr(report, "status", None),
                            "allowed": getattr(report, "allowed", None),
                            "reasons": list(getattr(report, "reasons", ()) or ()),
                        }
                    )
                termination = self._termination(
                    _TERMINAL_BUDGET,
                    "max_steps reached; StopGuard evaluated with remaining_steps=0",
                    step=step,
                    stop_report=report,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                break

            map_before = int(getattr(harness, "map_version", 0))
            evidence = harness.build_decision_evidence(observation)
            if evidence is None:
                errors.append("evidence build failed; see harness.last_evidence_error")
                termination = self._termination(
                    _TERMINAL_ERROR,
                    "reconstruction evidence unavailable",
                    step=step,
                    stop_report=stop_report,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                break

            self._current_observation_id = getattr(harness, "_last_observation_id", None)
            region_map: dict[str, list[str]] = {}
            region_index: list[dict[str, Any]] = []
            region_derivation = "DISABLED"
            region_unmapped = 0
            if cfg.region_binding_enabled:
                region_map, region_unmapped = self._region_patch_map(harness)
                region_index, region_derivation = self._region_index(harness)
            try:
                pool = self.viewpoint_manager.generate(
                    evidence=evidence,
                    target_map=harness.belief.target_map,
                    env_map=getattr(self.simulator, "target_env", None).env
                    if getattr(self.simulator, "target_env", None) is not None
                    else None,
                    chain=getattr(getattr(self.simulator, "robot", None), "chain", None),
                    current_q=self._current_joint_positions(),
                    current_base=self._current_base_pose(),
                    grid=self._astar_grid(),
                    base_from_arm=self._base_from_arm(),
                    patch_index=getattr(getattr(harness, "evidence", None), "patch_index", None),
                    region_ids=region_map or None,
                    observation_id=self._current_observation_id,
                    map_version=map_before,
                    region_probes=(
                        self._region_probes(region_index)
                        if cfg.region_binding_enabled
                        else ()
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"viewpoint_manager: {exc}")
                termination = self._termination(
                    _TERMINAL_ERROR,
                    f"candidate generation failed: {exc}",
                    step=step,
                    stop_report=stop_report,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                break

            # R4: a tilted / unknown base must not yield executable candidates.
            pool = self._filter_pool_safety(pool, observation)

            try:
                world_state = self.world_model.update_from_observation(
                    observation,
                    evidence=evidence,
                    decision_step=step,
                    pointcloud_ref=None,
                    execution=None,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"world_model: {exc}")
                termination = self._termination(
                    _TERMINAL_ERROR,
                    f"world state update failed: {exc}",
                    step=step,
                    stop_report=stop_report,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                break

            attach_points, attach_env = self._attachment_arrays()
            quality, reliability = self._quality_payload(harness)
            pool = self._commit_pool(
                harness, pool, failed_candidates=failed_candidates, step=step
            )
            pool_identity = self._pool_identity_payload(pool)
            snapshot_id = self._versioned_snapshot_id(harness, step=step, map_version=map_before)
            runtime = self._versioning_runtime(harness)
            snapshot = self.snapshot_builder.build(
                world_state,
                evidence=evidence,
                pool=pool,
                snapshot_id=snapshot_id,
                region_index=region_index or None,
                region_index_derivation=region_derivation,
                region_unmapped_patch_count=region_unmapped,
                pool_identity=pool_identity,
                versions=None
                if runtime is None
                else runtime.live_versions(
                    map_version=map_before, env_version=int(world_state.env_version)
                ).as_contract(),
                ordinal=None if runtime is None else runtime.current_ordinal,
                state_fingerprint=None if runtime is None else runtime.fingerprint(observation).as_dict(),
                remaining_budget=remaining,
                task_id="m3-2.2-scan",
                task_requirements={"coverage": "surface", "stop_policy": "stop_guard"},
                failed_candidates=failed_candidates,
                recent_decisions=list(self._decision_history),
                quality=quality,
                reliability=reliability,
                sensor_frame=getattr(observation, "sensor", None),
                points_xyz=attach_points,
                env_points_xyz=attach_env,
                multires=self.multires_mirror,
            )
            snapshot_dict = self._policy_snapshot(snapshot)
            self._attach_coarse_model(snapshot_dict, harness, region_index)
            self._rec_quality(snapshot_dict, quality)
            snap_meta = dict(snapshot_dict.get("metadata") or {})
            snapshot_id = str(snap_meta.get("snapshot_id", f"snap_{step:03d}"))
            snapshots.append(snapshot_id)
            if runtime is not None:
                runtime.commit_snapshot()
                self._write_step_versions(
                    harness,
                    step=step,
                    snapshot_id=snapshot_id,
                    map_version=map_before,
                    observation=observation,
                    env_version=int(world_state.env_version),
                )
            self._rec_begin(
                step=step,
                observation=observation,
                world_state=world_state,
                snapshot_dict=snapshot_dict,
                map_before=map_before,
            )
            # Stage B: commit the snapshot identity before any decision attempt
            # can reference it (rejected attempts included).
            self._session_persist_snapshot(
                step=step,
                world_state=world_state,
                # Persist the exact enriched payload the policy/Gate saw, not a
                # second unenriched object rebuilt from the same source.
                snapshot=snapshot_dict,
                snapshot_id=snapshot_id,
                pool=pool,
                map_before=map_before,
                env_version=int(world_state.env_version),
            )

            self._bind_live_context(
                observation=observation,
                harness=harness,
                evidence=evidence,
                pool=pool,
                world_state=world_state,
                snapshot=snapshot,
                snapshot_dict=snapshot_dict,
                remaining=remaining,
                step=step,
                failed_candidates=failed_candidates,
            )

            report = self._guard_report(
                snapshot_dict,
                remaining_steps=remaining,
                pool=pool,
                failures=failures,
            )
            stop_report = report
            guard_status = getattr(report, "status", None)
            if guard_status != "STOP_UNCERTAIN":
                # Only *consecutive* missing-evidence steps count (M4-3.2 B01):
                # a recovered step resets the streak.
                unseen_steps.clear()
            if report is not None:
                guard_reports.append(
                    {
                        "step": step,
                        "status": guard_status,
                        "allowed": getattr(report, "allowed", None),
                        "reasons": list(getattr(report, "reasons", ()) or ()),
                    }
                )
            stopped_by_guard = False
            if cfg.stop_guard_mode != "shadow" and report is not None:
                if guard_status == "STOP_BUDGET":
                    termination = self._termination(
                        _TERMINAL_BUDGET,
                        "StopGuard: remaining budget exhausted",
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    stopped_by_guard = True
                elif guard_status == "STOP_EXECUTION_FAILURE":
                    termination = self._termination(
                        _TERMINAL_FAILURE,
                        "StopGuard: recent execution failures above threshold",
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    stopped_by_guard = True
                elif guard_status == "STOP_NO_FEASIBLE_VIEW":
                    termination = self._termination(
                        _TERMINAL_NO_VIEW,
                        "StopGuard: no feasible candidate view",
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    stopped_by_guard = True
                elif guard_status == "OPERATIONALLY_COMPLETE" and self._guard_allows(report):
                    termination = self._termination(
                        _TERMINAL_OK,
                        "StopGuard: operational completeness thresholds met",
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    stopped_by_guard = True
                elif guard_status == "STOP_UNCERTAIN":
                    # M4-3.1: missing evidence is not "the scan is broken".  The guard
                    # refuses to *claim completion*; the loop keeps scanning (or lets the
                    # policy EXPAND / REVISIT) while budget remains.  Only a persistent
                    # evidence gap becomes an operational block -- and it is reported as
                    # STOP_BLOCKED, never as STOP_UNCERTAIN.
                    unseen_steps.append(step)
                    if len(unseen_steps) >= 3:
                        termination = self._termination(
                            _TERMINAL_BLOCKED,
                            "evidence required by StopGuard stayed missing for 3 steps",
                            step=step,
                            stop_report=report,
                            snapshot=snapshot_dict,
                            failures=failures,
                        )
                        stopped_by_guard = True
                    else:
                        record_notes.append("guard:STOP_UNCERTAIN_continue")
            if stopped_by_guard:
                self._session_record(
                    "record_metrics",
                    step=step,
                    metrics={"guard_status": guard_status, "remaining_steps": remaining},
                )
                self._rec_finish(
                    step=step,
                    status="stopped_by_guard",
                    harness=harness,
                    map_version_after=map_before,
                    termination=termination,
                    notes=(f"guard:{guard_status}",),
                )
                break

            stopped_by_gate = False
            gate_report = self._completion_gate_report(
                snapshot_dict,
                remaining_steps=remaining,
                pool=pool,
                failures=failures,
            )
            if gate_report is not None:
                gate_status = str(getattr(gate_report, "status", ""))
                completion_reports.append(
                    {
                        "step": step,
                        "map_version": int(getattr(gate_report, "metrics_used", {}).get("map_version", 0)),
                        "status": gate_status,
                        "allowed": bool(getattr(gate_report, "allowed", False)),
                        "growth_voxels": getattr(gate_report, "growth_voxels", None),
                        "predicted_surface_fraction": getattr(
                            gate_report, "predicted_surface_fraction", None
                        ),
                        "blocking_conditions": list(
                            getattr(gate_report, "blocking_conditions", ()) or ()
                        )[:8],
                        "reasons": list(getattr(gate_report, "reasons", ()) or ()),
                        # M5: only the complete verdict counts as completion; a
                        # saturated stop is recorded as such, never as "done".
                        "completed": gate_status == "OPERATIONALLY_COMPLETE",
                    }
                )
                gate_blocked_streak = (
                    gate_blocked_streak + 1 if gate_status == "STOP_BLOCKED" else 0
                )
                if (
                    cfg.completion_gate_mode == "enforce"
                    and gate_status == "OPERATIONALLY_COMPLETE"
                    and self._guard_allows(gate_report)
                ):
                    termination = self._termination(
                        _TERMINAL_OK,
                        "CompletionGate: calibrated completion conditions met on runtime evidence",
                        step=step,
                        stop_report=gate_report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    stopped_by_gate = True
                elif (
                    cfg.completion_gate_mode == "enforce"
                    and gate_status == "STOP_BLOCKED"
                    and gate_blocked_streak >= int(cfg.completion_gate_blocked_streak)
                ):
                    termination = self._termination(
                        _TERMINAL_BLOCKED,
                        "CompletionGate: incomplete reconstruction with no feasible candidate "
                        f"for {gate_blocked_streak} consecutive step(s)",
                        step=step,
                        stop_report=gate_report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    stopped_by_gate = True
                if stopped_by_gate:
                    self._session_record(
                        "record_metrics",
                        step=step,
                        metrics={
                            "completion_gate_status": gate_status,
                            "completion_gate_allowed": True,
                            "remaining_steps": remaining,
                        },
                    )
                    self._rec_finish(
                        step=step,
                        status="stopped_by_completion_gate",
                        harness=harness,
                        map_version_after=map_before,
                        termination=termination,
                        notes=(f"completion_gate:{gate_status}",),
                    )
                    break

            if cfg.coarse_completion_mode != "off":
                try:
                    coarse_report = self._coarse_completion_report(
                        snapshot_dict,
                        remaining_steps=remaining,
                        pool=pool,
                        failures=failures,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"coarse completion gate failed: {exc}")
                    coarse_report = None
                if coarse_report is not None:
                    coarse_status = str(getattr(coarse_report, "status", ""))
                    coarse_completion_reports.append(
                        {
                            "step": step,
                            "map_version": int(
                                (snapshot_dict.get("metadata") or {}).get("map_version", 0) or 0
                            ),
                            "status": coarse_status,
                            "allowed": bool(getattr(coarse_report, "allowed", False)),
                            "reasons": list(getattr(coarse_report, "reasons", ()) or ())[:8],
                            "parts": [
                                (
                                    part.as_dict()
                                    if hasattr(part, "as_dict")
                                    else dict(part)
                                )
                                for part in (getattr(coarse_report, "parts", ()) or ())
                            ],
                        }
                    )
                    coarse_blocked_streak = (
                        coarse_blocked_streak + 1 if coarse_status == "BLOCKED" else 0
                    )
                    calibrated_ok = gate_report is None or (
                        str(getattr(gate_report, "status", "")) == "OPERATIONALLY_COMPLETE"
                        and self._guard_allows(gate_report)
                    )
                    if (
                        cfg.coarse_completion_mode == "enforce"
                        and coarse_status == "COMPLETE"
                        and bool(getattr(coarse_report, "allowed", False))
                        and calibrated_ok
                    ):
                        termination = self._termination(
                            _TERMINAL_OK,
                            "CoarseToFineCompletionGate: global structure + local quality + "
                            "saturation all passed",
                            step=step,
                            stop_report=coarse_report,
                            snapshot=snapshot_dict,
                            failures=failures,
                        )
                        self._rec_finish(
                            step=step,
                            status="stopped_by_coarse_completion_gate",
                            harness=harness,
                            map_version_after=map_before,
                            termination=termination,
                            notes=("coarse_completion_gate:COMPLETE",),
                        )
                        break
                    if (
                        cfg.coarse_completion_mode == "enforce"
                        and coarse_status == "BLOCKED"
                        and coarse_blocked_streak >= int(cfg.coarse_completion_blocked_streak)
                    ):
                        termination = self._termination(
                            _TERMINAL_BLOCKED,
                            "CoarseToFineCompletionGate: unresolved work with no feasible "
                            f"candidate for {coarse_blocked_streak} consecutive step(s)",
                            step=step,
                            stop_report=coarse_report,
                            snapshot=snapshot_dict,
                            failures=failures,
                        )
                        self._rec_finish(
                            step=step,
                            status="stopped_by_coarse_completion_gate",
                            harness=harness,
                            map_version_after=map_before,
                            termination=termination,
                            notes=("coarse_completion_gate:BLOCKED",),
                        )
                        break

            if cfg.completion_v2_mode != "off":
                try:
                    v2_report = self._completion_v2_report(
                        snapshot_dict,
                        step=step,
                        remaining_steps=remaining,
                        budget_exhausted=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"completion v2 gate failed: {exc}")
                    v2_report = None
                v2_status = str(getattr(v2_report, "status", "")) if v2_report is not None else ""
                if (
                    cfg.completion_v2_mode == "enforce"
                    and v2_status == "COMPLETE"
                    and bool(getattr(v2_report, "allowed", False))
                ):
                    termination = self._termination(
                        _TERMINAL_OK,
                        "CompletionGateV2: coverage + quality + consistency + residual value "
                        "+ structural evidence all passed",
                        step=step,
                        stop_report=v2_report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    self._rec_finish(
                        step=step,
                        status="stopped_by_completion_v2",
                        harness=harness,
                        map_version_after=map_before,
                        termination=termination,
                        notes=("completion_v2:COMPLETE",),
                    )
                    break
                # M5: SATURATED / NO_PROGRESS are the gate's "stop, but never
                # completion" verdicts.  They must end the run from the *v2* path
                # (the v1 branch above never emits these statuses); the payload
                # pins ``completed`` to False and keeps the verdict as the code.
                if (
                    cfg.completion_v2_mode == "enforce"
                    and v2_status in _GATE_STOP_VERDICTS
                    and bool(getattr(v2_report, "allowed", False))
                ):
                    saturation = _gate_saturation_termination(
                        v2_status,
                        step=step,
                        stop_report=v2_report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    if saturation is not None:
                        termination = saturation
                        self._rec_finish(
                            step=step,
                            status="stopped_by_completion_v2",
                            harness=harness,
                            map_version_after=map_before,
                            termination=termination,
                            notes=(f"completion_v2:{v2_status}",),
                        )
                        break

            decision = None
            validation: ValidationResult | None = None
            rejection_codes: list[str] = []
            # M5: set when the local NBV had to step in for a policy the
            # validator kept rejecting; carried onto the step record.
            validator_fallback: dict[str, Any] | None = None
            #: Threshold shared by both recovery paths (rejected decisions and
            #: raising policies).  ``0`` disables recovery; a positive value is
            #: capped by the policy-error budget so a smaller
            #: ``max_policy_errors`` cannot end the step first.
            fallback_after = int(
                getattr(cfg, "validator_fallback_after", VALIDATOR_FALLBACK_AFTER) or 0
            )
            if fallback_after > 0:
                fallback_after = max(
                    1,
                    min(fallback_after, int(getattr(cfg, "max_policy_errors", 1) or 1)),
                )
            choosers = [self.policy]
            if self.fallback_policy is not None:
                choosers.append(self.fallback_policy)
            quota_failure: str | None = None
            for attempt, chooser in enumerate(choosers):
                try:
                    candidate_decision = chooser.decide(snapshot_dict)
                except Exception as exc:  # noqa: BLE001
                    policy_errors += 1
                    message = f"policy.decide attempt {attempt}: {exc}"
                    errors.append(message)
                    if _looks_like_quota_error(message):
                        # No amount of retrying or local fallback will get another
                        # model decision: stop the episode and say why.
                        quota_failure = message
                    continue
                result = self.validator_factory(snapshot_dict).validate(candidate_decision)
                if result.ok:
                    decision, validation = candidate_decision, result
                    if self.ids is not None and _needs_server_decision_id(decision.decision_id):
                        decision = replace(
                            decision, decision_id=self.ids.decision_id(step, attempt)
                        )
                    self._rec_attempt(
                        step=step,
                        attempt=attempt,
                        policy=chooser,
                        decision=decision,
                        validation=result,
                        snapshot_id=snapshot_id,
                        pool=pool,
                    )
                    if attempt > 0:
                        self._log(
                            f"[m3-2.2] step {step}: primary decision rejected; "
                            f"fallback policy {getattr(chooser, 'name', '?')} accepted"
                        )
                    break
                errors.append(
                    f"decision rejected at step {step} (attempt {attempt}): "
                    + "; ".join(f"{issue.code}: {issue.message}" for issue in result.issues)
                )
                self._rec_attempt(
                    step=step,
                    attempt=attempt,
                    policy=chooser,
                    decision=candidate_decision,
                    validation=result,
                    snapshot_id=snapshot_id,
                    rejected_reason="; ".join(
                        f"{issue.code}: {issue.message}" for issue in result.issues
                    )[:800],
                    pool=pool,
                )
                codes = ",".join(issue.code for issue in result.issues)[:200]
                rejection_codes.extend(issue.code for issue in result.issues)
                validator_rejections += 1
                # M5 decision hygiene: remember whether this rejection could
                # possibly change on a retry.  A structural issue (no such target
                # in the snapshot) cannot, so the second one in a row is enough
                # to stop paying for another call.
                structural_rejections = (
                    structural_rejections + 1
                    if any(issue.structural for issue in result.errors)
                    else 0
                )
                self._log(f"[m4-3.1] step {step} attempt {attempt} rejected: {codes}")
                if attempt == 0:
                    primary_rejections.append(codes)

            if quota_failure is not None and decision is None:
                quota_note = f"quota_exhausted: {quota_failure[:200]}"
                termination = self._termination(
                    _TERMINAL_QUOTA,
                    "policy API quota exhausted; the episode stops instead of "
                    f"spending the remaining budget on local fallbacks ({quota_note})",
                    step=step,
                    stop_report=report,
                    snapshot=snapshot_dict,
                    failures=failures,
                )
                quota_record = StepRecordV2(
                    step=step,
                    map_version_before=map_before,
                    env_version=int(snap_meta.get("env_version", 0) or 0),
                    state_version=int(snap_meta.get("state_version", 0) or 0),
                    evidence_version=int(snap_meta.get("evidence_version", map_before) or 0),
                    snapshot_id=snapshot_id,
                    observation_id=self._prepared_ids.get("observation_id"),
                    validation_ok=False,
                    execution_status="blocked",
                    notes=("quota_exhausted",),
                )
                steps.append(quota_record)
                self._rec_finish(
                    step=step,
                    status="quota_exhausted",
                    harness=harness,
                    map_version_after=map_before,
                    termination=termination,
                    notes=("quota_exhausted",),
                )
                break

            if decision is None and self._feasible_count(pool) > 0:
                # A high-level target with no feasible candidate is a policy
                # dead-end, not a reason to end the episode: continue under the
                # local NBV and keep the rejection in the audit trail.
                dead_target_codes = {
                    "no_feasible_candidate_for_revisit",
                    "no_feasible_candidate_for_target_regions",
                    "candidate_infeasible",
                    "feasibility_not_checked",
                    "invalid_evidence",
                    "unavailable_evidence",
                    # M5: the policy re-picked a candidate that is still cooling
                    # down after an execution failure.  The pool no longer
                    # contains it, so treat it like a dead target and let the
                    # local NBV continue instead of burning the error budget.
                    "candidate_known_failed",
                } & set(rejection_codes)
                if dead_target_codes:
                    local_decision = self._local_nbv_decision(
                        snapshot_dict,
                        pool,
                        decision_prefix="nbv_after_denial",
                        reason=(
                            "policy target had no feasible candidate ("
                            + ",".join(sorted(dead_target_codes))
                            + "); the local NBV selects the best feasible "
                            "candidate from the current pool"
                        ),
                        agent_name="local_nbv_after_denial",
                    )
                    if local_decision is not None:
                        local_validation = self.validator_factory(
                            snapshot_dict
                        ).validate(local_decision)
                        if local_validation.ok:
                            decision = local_decision
                            validation = local_validation
                            record.notes = tuple(record.notes) + (
                                "local_nbv_after_denial",
                            )
                            errors.append(
                                f"step {step}: policy target had no feasible candidate "
                                f"({','.join(sorted(dead_target_codes))}); local NBV continued"
                            )
                            rejection_codes.clear()

            if decision is None and self._feasible_count(pool) > 0:
                # M5: repeated validator rejections are a model-contract problem,
                # not a dead end.  Stop paying for another round trip and execute
                # the best feasible candidate from the pool directly.  With no
                # feasible candidate this stays today's behaviour: that is a real
                # dead end (STOP_BLOCKED below), not a contract issue.
                # A structural rejection streak short-circuits here earlier: the
                # snapshot cannot satisfy the named target, so a third call would
                # fail identically.
                if fallback_after > 0 and (
                    validator_rejections >= fallback_after
                    or structural_rejections >= _STRUCTURAL_REJECTION_LIMIT
                ):
                    recovered = self._calibrated_fallback_decision(
                        snapshot_dict,
                        pool,
                        reason=(
                            f"validator rejected the policy decision "
                            f"{validator_rejections} times in a row; the loop "
                            "executes the highest-ranked feasible candidate "
                            "instead of ending the episode"
                        ),
                        prefix="validator_fallback",
                        agent_name="validator_fallback",
                    )
                    if recovered is not None:
                        fallback_validation = self.validator_factory(
                            snapshot_dict
                        ).validate(recovered)
                        if fallback_validation.ok:
                            decision = recovered
                            validation = fallback_validation
                            validator_fallback = {
                                "reason": f"validator_rejected_{validator_rejections}",
                                "rejected": tuple(rejection_codes[:8]),
                            }
                            errors.append(
                                f"step {step}: {validator_fallback['reason']}; "
                                "local fallback executed"
                            )
                            self._log(
                                f"[m5] step {step}: {validator_fallback['reason']} -> "
                                f"fallback candidate {decision.action.candidate_id}"
                            )

            if decision is not None and validation is not None and validation.ok:
                # A recovered decision ends the policy-error streak.
                policy_errors = 0
                validator_rejections = 0
                structural_rejections = 0

            if decision is None or validation is None:
                # A policy that *raises* (contract violation, HTTP failure) is the
                # same class of failure as one whose decision the validator keeps
                # rejecting: with a feasible pool the episode must not end on it.
                if (
                    fallback_after > 0
                    and (policy_errors + 1) >= fallback_after
                    and self._feasible_count(pool) > 0
                ):
                    recovered = self._calibrated_fallback_decision(
                        snapshot_dict,
                        pool,
                        reason=(
                            f"policy failed {policy_errors + 1} times "
                            f"(last: {errors[-1] if errors else 'unknown'}); the loop "
                            "executes the highest-ranked feasible candidate instead "
                            "of ending the episode"
                        ),
                        prefix="error_fallback",
                        agent_name="error_fallback",
                    )
                    if recovered is not None:
                        recovered_validation = self.validator_factory(
                            snapshot_dict
                        ).validate(recovered)
                        if recovered_validation.ok:
                            decision = recovered
                            validation = recovered_validation
                            validator_fallback = {
                                "reason": f"policy_errors_{policy_errors + 1}",
                                "rejected": tuple(rejection_codes[:8]),
                            }
                            policy_errors = 0
                            validator_rejections = 0
                            structural_rejections = 0
                            errors.append(
                                f"step {step}: {validator_fallback['reason']}; "
                                "local fallback executed"
                            )
                            self._log(
                                f"[m5] step {step}: {validator_fallback['reason']} -> "
                                f"fallback candidate {decision.action.candidate_id}"
                            )
            if decision is None or validation is None:
                policy_errors += 1
                feasibility_block = {
                    "candidate_infeasible",
                    "no_feasible_candidate_for_revisit",
                    "feasibility_not_checked",
                } & set(rejection_codes)
                if feasibility_block and self._feasible_count(pool) == 0:
                    termination = self._termination(
                        _TERMINAL_BLOCKED,
                        "no_feasible_candidate: every candidate in the pool is "
                        "infeasible or not feasibility-checked",
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    blocked_notes = (
                        "no_feasible_candidate",
                        "rejection_codes:" + ",".join(sorted(feasibility_block)),
                    )
                    blocked_record = StepRecordV2(
                        step=step,
                        map_version_before=map_before,
                        env_version=int(snap_meta.get("env_version", 0) or 0),
                        state_version=int(snap_meta.get("state_version", 0) or 0),
                        evidence_version=int(snap_meta.get("evidence_version", map_before) or 0),
                        snapshot_id=snapshot_id,
                        observation_id=self._prepared_ids.get("observation_id"),
                        validation_ok=False,
                        execution_status="blocked",
                        notes=blocked_notes,
                    )
                    steps.append(blocked_record)
                    self._rec_finish(
                        step=step,
                        status="no_feasible_candidate",
                        harness=harness,
                        map_version_after=map_before,
                        termination=termination,
                        notes=blocked_notes,
                    )
                    break
                if policy_errors >= cfg.max_policy_errors:
                    # The generic message above is kept as the prefix (tooling and
                    # earlier reports match on it), but the real cause -- usually a
                    # transport error such as HTTP 429 -- is appended: "validator
                    # rejected all attempts" is wrong when the policy never spoke.
                    reason = (
                        "policy produced no valid decision (validator rejected all attempts)"
                    )
                    if errors:
                        reason += f"; last policy error: {errors[-1][:200]}"
                    termination = self._termination(
                        _TERMINAL_UNCERTAIN,
                        reason,
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    self._rec_finish(
                        step=step,
                        status="no_valid_decision",
                        harness=harness,
                        map_version_after=map_before,
                        termination=termination,
                        notes=("validator rejected all attempts",),
                    )
                    break
                step += 1
                continue

            self._session_persist_decision(
                step=step,
                decision=decision,
                snapshot_id=snapshot_id,
                validation=validation,
                map_before=map_before,
                env_version=int(snap_meta.get("env_version", 0) or 0),
                observation_id=self._prepared_ids.get("observation_id"),
            )
            record = StepRecordV2(                step=step,
                map_version_before=map_before,
                env_version=int(snap_meta.get("env_version", 0) or 0),
                state_version=int(snap_meta.get("state_version", 0) or 0),
                evidence_version=int(snap_meta.get("evidence_version", map_before) or 0),
                snapshot_id=snapshot_id,
                observation_id=self._prepared_ids.get("observation_id"),
                decision_id=decision.decision_id,
                action=decision.action.kind.value,
                candidate_id=decision.action.candidate_id,
                validation_ok=validation.ok if validation else None,
                validation_issues=tuple(validation.issues) if validation else (),
                stop_status=guard_status,
                completion_allowed=getattr(report, "allowed", None),
            )
            selected_candidate = pool.get(decision.action.candidate_id) if decision.action.candidate_id else None
            record.selected_candidate_id = decision.action.candidate_id
            if selected_candidate is not None:
                record.candidate_geometry_hash = getattr(selected_candidate, "geometry_hash", None)
                record.candidate_pool_version = getattr(selected_candidate, "pool_version", None)
            record.observation_fresh = bool(self._prepared_ids.get("observation_fresh"))
            # M5: the factor the chosen candidate's ranking key carried, so the
            # decision is auditable even though the pool itself is not persisted.
            self._stamp_calibration(record, decision.action.candidate_id)
            cooldown = dict(
                (getattr(pool, "diagnostics", None) or {}).get(_FAILED_CANDIDATE_COOLDOWN_KEY) or {}
            )
            if cooldown:
                # M5: keep the eviction in the step record, so the report says
                # which failed candidate the policy was stopped from re-picking
                # (the pool artifact repeats it under diagnostics).
                record.notes = tuple(record.notes) + (
                    "cooled_failed_candidates:"
                    + ",".join(
                        str(entry.get("candidate_id"))
                        for entry in cooldown.get("dropped", ())
                    ),
                )
            if validator_fallback is not None:
                record.fallback_used = True
                record.fallback_reason = str(validator_fallback["reason"])
                record.fallback_rejected_reasons = tuple(validator_fallback["rejected"])
                record.notes = tuple(record.notes) + (
                    f"fallback:{record.fallback_reason}",
                    *(
                        f"fallback_rejected:{code}"
                        for code in record.fallback_rejected_reasons[:3]
                    ),
                )
            self._decision_history.append(
                {
                    "step": int(step),
                    "action": decision.action.kind.value,
                    "candidate_id": decision.action.candidate_id,
                    "selected_candidate_id": decision.action.candidate_id,
                    "geometry_hash": record.candidate_geometry_hash,
                    "pool_version": record.candidate_pool_version,
                    "snapshot_id": snapshot_id,
                    "decision_id": decision.decision_id,
                    "observation_id": self._prepared_ids.get("observation_id"),
                    "execution_id": None,
                    "executed_candidate_id": None,
                    "target_patch_ids": list(decision.action.target_patch_ids),
                    "target_region_ids": list(decision.action.target_region_ids),
                    "reason": str(decision.reason or "")[:240],
                    "validation_ok": bool(validation.ok) if validation else None,
                    "map_version": int(map_before),
                    # M4-3.2 B01: gains stay explicitly unavailable until this step
                    # really executes and fuses; fusion backfills them below.
                    "gain_available": False,
                    "actual_new_surface_voxels": None,
                    "actual_new_free_voxels": None,
                    "predicted_surface_gain": None,
                    "predicted_total_gain": None,
                    "prediction_error": None,
                    "prediction_error_definition": _PREDICTION_ERROR_DEFINITION,
                    # M5: the discovery objective the realised new-surface count
                    # is comparable to; backfilled after fusion like the others.
                    "predicted_new_surface_voxels": None,
                    "calibration_factor": record.calibration_factor,
                    "calibration_demoted": record.calibration_demoted,
                }
            )
            del self._decision_history[:-12]
            decisions.append(decision.decision_id)
            if primary_rejections:
                # Make the fallback path auditable: the step record keeps the
                # validator codes that rejected the primary policy.
                record.notes = tuple(record.notes) + (
                    "primary_rejected:" + ",".join(primary_rejections[:3]),
                )
                primary_rejections.clear()

            if decision.action.kind is DecisionAction.EXPAND_CANDIDATES:
                expanded, expand_error = self._expand(
                    pool,
                    decision,
                    evidence=evidence,
                    map_version=map_before,
                    region_ids=region_map or None,
                )
                if expanded is None:
                    reason = "EXPAND_CANDIDATES could not add feasible candidates"
                    if expand_error is not None:
                        reason = (
                            "EXPAND_CANDIDATES failed: "
                            f"{expand_error.error_type}: {expand_error.message}"
                        )
                        errors.append(f"expand at step {step}: {expand_error}")
                        record.notes = tuple(record.notes) + (
                            f"expand_error:{expand_error.error_type}",
                        )
                    termination = self._termination(
                        _TERMINAL_NO_VIEW,
                        reason,
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    record.notes = tuple(record.notes) + ("expand_failed",)
                    steps.append(record)
                    self._rec_finish(
                        step=step,
                        status="expand_failed",
                        harness=harness,
                        map_version_after=map_before,
                        termination=termination,
                        notes=record.notes,
                    )
                    break
                pool = expanded
                pool = self._filter_pool_safety(pool, observation)
                attach_points, attach_env = self._attachment_arrays()
                quality, reliability = self._quality_payload(harness)
                # Batch 2A: an EXPAND rebuild is a *new* snapshot identity even
                # when the map content did not change.
                pool = self._commit_pool(
                    harness, pool, failed_candidates=failed_candidates, step=step
                )
                pool_identity = self._pool_identity_payload(pool)
                expanded_snapshot_id = self._versioned_snapshot_id(harness, step=step, map_version=map_before)
                snapshot = self.snapshot_builder.build(
                    world_state,
                    evidence=evidence,
                    pool=pool,
                    snapshot_id=expanded_snapshot_id,
                    region_index=region_index or None,
                    region_index_derivation=region_derivation,
                    region_unmapped_patch_count=region_unmapped,
                    pool_identity=pool_identity,
                    versions=None
                if runtime is None
                else runtime.live_versions(
                    map_version=map_before, env_version=int(world_state.env_version)
                ).as_contract(),
                    ordinal=None if runtime is None else runtime.current_ordinal,
                    state_fingerprint=None if runtime is None else runtime.fingerprint(observation).as_dict(),
                    remaining_budget=remaining,
                    task_id="m3-2.2-scan",
                    failed_candidates=failed_candidates,
                    recent_decisions=list(self._decision_history),
                    quality=quality,
                    reliability=reliability,
                    sensor_frame=getattr(observation, "sensor", None),
                    points_xyz=attach_points,
                    env_points_xyz=attach_env,
                    multires=self.multires_mirror,
                )
                snapshot_dict = self._policy_snapshot(snapshot)
                self._attach_coarse_model(snapshot_dict, harness, region_index)
                self._rec_quality(snapshot_dict, quality)
                expanded_meta = dict(snapshot_dict.get("metadata") or {})
                expanded_id = str(expanded_meta.get("snapshot_id", expanded_snapshot_id or snapshot_id))
                if runtime is not None:
                    runtime.commit_snapshot()
                    self._write_step_versions(
                        harness,
                        step=step,
                        snapshot_id=expanded_id,
                        map_version=map_before,
                        observation=observation,
                        env_version=int(world_state.env_version),
                    )
                snapshot_id = expanded_id
                self._session_persist_snapshot(
                    step=step,
                    world_state=world_state,
                    snapshot=snapshot,
                    snapshot_id=expanded_id,
                    pool=pool,
                    map_before=map_before,
                    env_version=int(world_state.env_version),
                )
                self._bind_live_context(
                    observation=observation,
                    harness=harness,
                    evidence=evidence,
                    pool=pool,
                    world_state=world_state,
                    snapshot=snapshot,
                    snapshot_dict=snapshot_dict,
                    remaining=remaining,
                    step=step,
                    failed_candidates=failed_candidates,
                )
                try:
                    decision = self.policy.decide(snapshot_dict)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"policy.decide after expand: {exc}")
                    # M5: a model-contract failure raised *after* an accepted
                    # EXPAND_CANDIDATES is the same class of failure as a
                    # validator rejection -- the policy could not produce a usable
                    # decision, the scan is not over.  With a feasible expanded
                    # pool, execute the highest-ranked feasible candidate
                    # (calibrated order preserved) instead of ending the episode.
                    recovered = None
                    if fallback_after > 0 and self._feasible_count(pool) > 0:
                        recovered = self._calibrated_fallback_decision(
                            snapshot_dict,
                            pool,
                            reason=(
                                "policy failed after EXPAND_CANDIDATES "
                                f"({exc}); the loop executes the highest-ranked "
                                "feasible candidate instead of ending the episode"
                            ),
                            prefix="expand_error_fallback",
                            agent_name="expand_error_fallback",
                        )
                    recovered_validation = (
                        None
                        if recovered is None
                        else self.validator_factory(snapshot_dict).validate(recovered)
                    )
                    if (
                        recovered is not None
                        and recovered_validation is not None
                        and recovered_validation.ok
                    ):
                        decision = recovered
                        validation = recovered_validation
                        policy_errors = 0
                        validator_rejections = 0
                        structural_rejections = 0
                        record.fallback_used = True
                        record.fallback_reason = "expand_policy_error"
                        record.notes = tuple(record.notes) + (
                            "fallback:expand_policy_error",
                        )
                        errors.append(
                            f"step {step}: expand_policy_error; local fallback executed"
                        )
                        self._log(
                            f"[m5] step {step}: expand_policy_error -> fallback "
                            f"candidate {decision.action.candidate_id}"
                        )
                    else:
                        termination = self._termination(
                            _TERMINAL_ERROR,
                            f"policy failed after EXPAND_CANDIDATES: {exc}",
                            step=step,
                            stop_report=report,
                            snapshot=snapshot_dict,
                            failures=failures,
                        )
                        steps.append(record)
                        break
                validation = self.validator_factory(snapshot_dict).validate(decision)
                if decision.action.kind is DecisionAction.EXPAND_CANDIDATES:
                    # One expansion per step.  A second EXPAND is not executable;
                    # delegate the choice to the local NBV instead of ending the
                    # episode (a contract violation is not a completion signal).
                    repeated_expand_id = decision.decision_id
                    local_decision = self._local_nbv_after_expand(snapshot_dict, pool)
                    if local_decision is None:
                        errors.append(
                            f"second EXPAND_CANDIDATES at step {step} and no feasible "
                            "candidate for the local NBV fallback"
                        )
                        termination = self._termination(
                            _TERMINAL_UNCERTAIN,
                            "second EXPAND_CANDIDATES in one step and the expanded "
                            "pool has no feasible candidate for the local NBV fallback",
                            step=step,
                            stop_report=report,
                            snapshot=snapshot_dict,
                            failures=failures,
                        )
                        record.notes = tuple(record.notes) + (
                            "expand_repeat_denied_no_feasible",
                        )
                        steps.append(record)
                        break
                    decision = local_decision
                    validation = self.validator_factory(snapshot_dict).validate(decision)
                    if not validation.ok:
                        errors.append(
                            f"local NBV fallback after repeated EXPAND at step {step} "
                            "is not contract-valid"
                        )
                        termination = self._termination(
                            _TERMINAL_UNCERTAIN,
                            "local NBV fallback after repeated EXPAND_CANDIDATES is "
                            "not contract-valid: "
                            + "; ".join(
                                f"{issue.code}: {issue.message}"
                                for issue in validation.issues
                            ),
                            step=step,
                            stop_report=report,
                            snapshot=snapshot_dict,
                            failures=failures,
                        )
                        record.notes = tuple(record.notes) + (
                            "expand_repeat_denied_invalid_fallback",
                        )
                        steps.append(record)
                        break
                    record.notes = tuple(record.notes) + (
                        f"expand_repeat_denied:{repeated_expand_id}",
                        "local_nbv_after_expand",
                    )
                    errors.append(
                        f"policy repeatedly requested EXPAND_CANDIDATES at step {step}; "
                        "delegated to local NBV"
                    )
                if self.ids is not None and _needs_server_decision_id(decision.decision_id):
                    decision = replace(decision, decision_id=self.ids.decision_id_auto(step))
                self._rec_attempt(
                    step=step,
                    attempt=1,
                    policy=self.policy,
                    decision=decision,
                    validation=validation,
                    snapshot_id=str(
                        (self._policy_snapshot(snapshot).get("metadata") or {}).get(
                            "snapshot_id", snapshot_id
                        )
                    ),
                    rejected_reason=None if validation.ok else "expand_decision_invalid",
                    pool=pool,
                )
                record.action = decision.action.kind.value
                record.candidate_id = decision.action.candidate_id
                record.validation_ok = validation.ok
                record.validation_issues = tuple(validation.issues)
                record.decision_id = decision.decision_id
                record.notes = tuple(record.notes) + ("expanded_candidates",)
                self._sync_history_decision(decision)
                self._stamp_calibration(record, decision.action.candidate_id)
                if validation.ok:
                    self._session_persist_decision(
                        step=step,
                        decision=decision,
                        snapshot_id=snapshot_id,
                        validation=validation,
                        map_before=map_before,
                        env_version=int(world_state.env_version),
                        observation_id=self._prepared_ids.get("observation_id"),
                    )
                if not validation.ok:
                    # A rejected decision after EXPAND is a policy/bookkeeping
                    # mistake, not completion.  While the expanded pool still
                    # holds a feasible candidate the local NBV continues; only a
                    # genuinely empty pool ends the episode.  Narrowing this to
                    # "*_infeasible" style codes used to kill healthy runs:
                    # measured 2026-11-30, GPT-6.1-sol answered EXPAND with
                    # STOP_BLOCKED without an audit trail and the episode died at
                    # decision step 39 as STOP_UNCERTAIN although 35 candidates
                    # were feasible.
                    rejected_codes = {issue.code for issue in validation.issues}
                    fallback = None
                    if self._feasible_count(pool) > 0:
                        fallback = self._local_nbv_decision(
                            snapshot_dict,
                            pool,
                            decision_prefix="nbv_after_expand_denial",
                            reason=(
                                "decision after EXPAND_CANDIDATES was not "
                                "contract-valid; local NBV selects the best "
                                "feasible candidate from the expanded pool"
                            ),
                            agent_name="local_nbv_after_expand_denial",
                        )
                    if fallback is not None:
                        fallback_validation = self.validator_factory(
                            snapshot_dict
                        ).validate(fallback)
                        if fallback_validation.ok:
                            errors.append(
                                f"decision after EXPAND_CANDIDATES at step {step} was "
                                f"rejected ({', '.join(sorted(rejected_codes))}); "
                                "delegated to local NBV"
                            )
                            record.notes = tuple(record.notes) + (
                                "local_nbv_after_expand_denial",
                                "validator_rejected_after_expand",
                            )
                            record.fallback_used = True
                            record.fallback_reason = "validator_rejected_after_expand"
                            decision = fallback
                            validation = fallback_validation
                if not validation.ok:
                    termination = self._termination(
                        _TERMINAL_UNCERTAIN,
                        "decision after EXPAND_CANDIDATES is not contract-valid: "
                        + "; ".join(f"{issue.code}: {issue.message}" for issue in validation.issues),
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    steps.append(record)
                    break

            if decision.action.kind is DecisionAction.STOP_COMPLETE:
                # M5 P0-1: when the five-evidence gate is enabled it is the only
                # authority for a policy-proposed completion.  A STOP it does not
                # allow is downgraded to "keep scanning", never to termination.
                if cfg.completion_v2_mode != "off" and (
                    self._completion_v2_gate is not None
                    or self.completion_v2_config is not None
                ):
                    v2_verdict = None
                    try:
                        v2_verdict = self._completion_v2_report(
                            snapshot_dict,
                            step=step,
                            remaining_steps=remaining,
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"completion v2 stop check failed: {exc}")
                    if v2_verdict is not None:
                        v2_status = str(getattr(v2_verdict, "status", ""))
                        v2_allowed = getattr(v2_verdict, "allowed", None)
                        record.notes = tuple(record.notes) + (
                            f"completion_v2_status={v2_status}",
                            f"completion_v2_allowed={bool(v2_allowed)}",
                        )
                        if cfg.completion_v2_mode == "shadow":
                            record.notes = tuple(record.notes) + (
                                "completion_v2_shadow",
                            )
                        elif v2_allowed is not True:
                            record.notes = tuple(record.notes) + (
                                "stop_denied_by_completion_v2",
                            )
                            self._stop_denials.append(
                                {
                                    "step": int(step),
                                    "status": v2_status,
                                    "blocking_conditions": list(
                                        getattr(v2_verdict, "reasons", ()) or ()
                                    )[:8],
                                    "reasons": ["completion_v2_denied"],
                                }
                            )
                            errors.append(
                                "completion denied by CompletionGateV2 at step "
                                f"{step}: status={v2_status}"
                            )
                            steps.append(record)
                            step += 1
                            continue
                    elif cfg.completion_v2_mode == "enforce":
                        # Fail closed: a gate that cannot produce a verdict is
                        # not permission to stop, otherwise an exception would
                        # silently restore the bypass this branch removes.
                        record.notes = tuple(record.notes) + (
                            "completion_v2_status=unavailable",
                            "stop_denied_by_completion_v2",
                        )
                        self._stop_denials.append(
                            {
                                "step": int(step),
                                "status": "unavailable",
                                "blocking_conditions": (),
                                "reasons": ["completion_v2_unavailable"],
                            }
                        )
                        errors.append(
                            "completion v2 unavailable; policy STOP denied at step "
                            f"{step}"
                        )
                        steps.append(record)
                        step += 1
                        continue
                # Re-evaluate against the *current* snapshot, then stop.  When a
                # calibrated CompletionGate is present it is the authority; the
                # StopGuard stays as the operational fallback.
                if self.completion_gate is not None:
                    stop_report = self._completion_gate_report(
                        snapshot_dict,
                        remaining_steps=remaining,
                        pool=pool,
                        failures=failures,
                    )
                else:
                    stop_report = self._guard_report(
                        snapshot_dict,
                        remaining_steps=remaining,
                        pool=pool,
                        failures=failures,
                    )
                record.stop_status = getattr(stop_report, "status", None)
                record.completion_allowed = getattr(stop_report, "allowed", None)
                if self._guard_allows(stop_report):
                    termination = self._termination(
                        _TERMINAL_OK,
                        "policy proposed completion and StopGuard allowed it",
                        step=step,
                        stop_report=stop_report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    steps.append(record)
                    break
                errors.append("completion denied by StopGuard at step " + str(step))
                if cfg.fallback_on_denied_stop and self.fallback_policy is not None:
                    try:
                        fallback_decision = self.fallback_policy.decide(snapshot_dict)
                        fallback_validation = self.validator_factory(
                            snapshot_dict
                        ).validate(fallback_decision)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"fallback policy after denied stop: {exc}")
                        fallback_decision, fallback_validation = None, None
                    if (
                        fallback_decision is not None
                        and fallback_validation is not None
                        and fallback_validation.ok
                        and fallback_decision.action.kind in _EXECUTABLE
                    ):
                        decision = fallback_decision
                        validation = fallback_validation
                        record.action = decision.action.kind.value
                        record.candidate_id = decision.action.candidate_id
                        record.decision_id = decision.decision_id
                        record.notes = tuple(record.notes) + ("fallback_after_denied_stop",)
                        self._sync_history_decision(decision)
                        self._stamp_calibration(record, decision.action.candidate_id)
                        self._session_persist_decision(
                            step=step,
                            decision=decision,
                            snapshot_id=snapshot_id,
                            validation=validation,
                            map_before=map_before,
                            env_version=int(world_state.env_version),
                            observation_id=self._prepared_ids.get("observation_id"),
                        )
                    else:
                        termination = self._termination(
                            _TERMINAL_UNCERTAIN,
                            "completion denied by StopGuard and no fallback decision is executable",
                            step=step,
                            stop_report=stop_report,
                            snapshot=snapshot_dict,
                            failures=failures,
                        )
                        steps.append(record)
                        break
                elif cfg.continue_on_denied_stop:
                    # Feed the denial back to the next VLM call and keep
                    # scanning; a refused stop is not a reason to end an
                    # exploratory episode (M4-2 section 9).
                    blocking = list(getattr(stop_report, "blocking_conditions", ()) or ())
                    self._stop_denials.append(
                        {
                            "step": int(step),
                            "status": str(getattr(stop_report, "status", "")),
                            "blocking_conditions": blocking[:8],
                            "reasons": list(getattr(stop_report, "reasons", ()) or ())[:8],
                        }
                    )
                    record.notes = tuple(record.notes) + ("stop_denied_continue",)
                    steps.append(record)
                    step += 1
                    continue
                else:
                    termination = self._termination(
                        _TERMINAL_UNCERTAIN,
                        "completion denied by StopGuard",
                        step=step,
                        stop_report=stop_report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    steps.append(record)
                    break

            if decision.action.kind is DecisionAction.STOP_BLOCKED:
                gate_report = (
                    self._completion_gate_report(
                        snapshot_dict,
                        remaining_steps=remaining,
                        pool=pool,
                        failures=failures,
                    )
                    if self.completion_gate is not None
                    else None
                )
                justified = gate_report is None or (
                    bool(getattr(gate_report, "blocked_justified", False))
                    and not bool(getattr(gate_report, "allowed", False))
                )
                if not justified:
                    # A blocked claim is only valid when no feasible candidate
                    # exists for the remaining structure.  Otherwise feed the
                    # denial back and keep scanning.
                    self._stop_denials.append(
                        {
                            "step": int(step),
                            "status": str(getattr(gate_report, "status", "")),
                            "blocking_conditions": list(
                                getattr(gate_report, "blocking_conditions", ()) or ()
                            )[:8],
                            "reasons": [
                                "blocked_not_justified",
                                *list(getattr(gate_report, "reasons", ()) or ())[:7],
                            ],
                        }
                    )
                    record.notes = tuple(record.notes) + ("blocked_denied_continue",)
                    steps.append(record)
                    step += 1
                    continue
                termination = self._termination(
                    _TERMINAL_BLOCKED,
                    decision.action.blocked_reason or decision.reason or "policy blocked",
                    step=step,
                    stop_report=gate_report or report,
                    snapshot=snapshot_dict,
                    failures=failures,
                )
                steps.append(record)
                break

            if decision.action.kind not in _EXECUTABLE:
                termination = self._termination(
                    _TERMINAL_UNCERTAIN,
                    f"unsupported action {decision.action.kind.value}",
                    step=step,
                    stop_report=report,
                    snapshot=snapshot_dict,
                    failures=failures,
                )
                steps.append(record)
                break

            # Batch 2A M2-D: second check between the Validator and the Motion
            # Backend.  An expired basis is never executed; a STALE decision may
            # request a bounded rebuild, UNKNOWN fails closed.
            if runtime is not None and runtime.config.stale_guard:
                basis = self._stale_basis(snapshot_dict)
                live_versions = runtime.live_versions(
                    map_version=int(getattr(harness, "map_version", 0)),
                    env_version=int(world_state.env_version),
                )
                live_fingerprint = runtime.fingerprint(observation).digest
                stale = (
                    None
                    if basis is None
                    else runtime.check_stale(
                        basis,
                        live_versions=live_versions,
                        live_state_fingerprint=live_fingerprint,
                        decision_step=step,
                        rebuild_count=stale_rebuilds,
                    )
                )
                if stale is None or stale.status != "FRESH":
                    status = "UNKNOWN" if stale is None else stale.status
                    codes = "" if stale is None else ",".join(stale.codes)
                    errors.append(f"stale decision at step {step}: {status} {codes}")
                    record.notes = tuple(record.notes) + (f"stale:{status}",)
                    self._rec_attempt(
                        step=step,
                        attempt=len(steps),
                        policy=self.policy,
                        decision=decision,
                        validation=validation,
                        snapshot_id=snapshot_id,
                        rejected_reason=f"stale_decision:{status}:{codes}"[:800],
                        pool=pool,
                    )
                    self._log(f"[b2a] step {step}: stale decision rejected ({status} {codes})")
                    if status == "STALE" and stale_rebuilds < int(runtime.guard.rebuild_limit):
                        stale_rebuilds += 1
                        record.notes = tuple(record.notes) + (f"stale_rebuild:{stale_rebuilds}",)
                        steps.append(record)
                        step += 1
                        continue
                    termination = self._termination(
                        _TERMINAL_UNCERTAIN,
                        f"decision basis expired ({status}: {codes or 'no basis'})",
                        step=step,
                        stop_report=report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    steps.append(record)
                    self._rec_finish(
                        step=step,
                        status="stale_decision",
                        harness=harness,
                        map_version_after=map_before,
                        termination=termination,
                        notes=record.notes,
                    )
                    break
                stale_rebuilds = 0

            # R3: refuse to send motion while the published robot layer says the
            # base is tilted, degraded (inconsistent) or unknown.  This ends the
            # episode as STOP_UNCERTAIN: a safety stop is never a completion and
            # is never charged against the ordinary motion-failure budget.
            if cfg.safety_gate_enabled:
                gate = pre_execution_safety(
                    snapshot_dict,
                    max_tilt_deg=float(cfg.max_base_tilt_deg),
                    live_base_pose=self._current_base_pose(),
                    last_action_failed=_stale_pose_reference(steps[-1] if steps else None),
                )
                if not gate["allowed"]:
                    record.execution_status = "safety_stopped"
                    record.moved = False
                    record.notes = tuple(record.notes) + (
                        f"safety_gate:{gate['reason']}",
                        f"base_tilt_deg:{gate['base_tilt_deg']}",
                    )
                    termination = self._termination(
                        _TERMINAL_UNCERTAIN,
                        f"safety_gate:{gate['reason']}",
                        step=step,
                        stop_report=stop_report,
                        snapshot=snapshot_dict,
                        failures=failures,
                    )
                    self._session_record(
                        "append_step_link",
                        step=step,
                        snapshot_id=snapshot_id,
                        decision_id=decision.decision_id,
                        execution_id=None,
                        map_version=map_before,
                        env_version=record.env_version,
                        status="safety_stopped",
                    )
                    steps.append(record)
                    self._rec_finish(
                        step=step,
                        status="safety_stopped",
                        harness=harness,
                        map_version_after=map_before,
                        termination=termination,
                        notes=record.notes,
                    )
                    break

            # ---------------------------------------------------------- execute
            legacy_decision = v2_to_legacy_decision(decision, snapshot_dict)
            context = snapshot_to_scan_context(snapshot_dict)
            executor_outcome = self.executor.execute(
                legacy_decision,
                context=context,
                pool=pool,
                fallback_policy=None,
                remaining_steps=remaining,
                feasible_candidate_count=self._feasible_count(pool),
                best_candidate_gain=self._best_gain(pool),
                recent_execution_failures=failures,
                budget_exhausted=False,
            )
            record.execution_status = executor_outcome.status
            record.moved = bool(executor_outcome.moved)
            record.executed_candidate_id = getattr(executor_outcome, "candidate_id", None)
            recorded_execution_id = self._rec_motion(decision=decision, outcome=executor_outcome)
            if recorded_execution_id:
                record.execution_id = recorded_execution_id
            execution = getattr(executor_outcome, "execution", None)
            if execution is not None:
                record.position_error_m = getattr(execution, "position_error_m", None)

            # R2: the arm window moved the base.  Discard the captured frame
            # (never fuse it) and stop as a safety event, without charging the
            # ordinary failure budget.
            drift = dict((getattr(execution, "detail", {}) or {}).get("base_attitude_drift") or {})
            if cfg.safety_gate_enabled and drift.get("unsafe"):
                discarded = self._discard_pending_capture()
                record.execution_status = "safety_stopped"
                record.moved = False
                record.notes = tuple(record.notes) + (
                    f"capture_discarded:{'yes' if discarded else 'no'}",
                    "safety_gate:base_attitude_drift",
                    f"tilt_delta_deg:{drift.get('tilt_delta_deg')}",
                )
                termination = self._termination(
                    _TERMINAL_UNCERTAIN,
                    f"safety_gate:base_attitude_drift tilt_delta_deg={drift.get('tilt_delta_deg')}",
                    step=step,
                    stop_report=stop_report,
                    snapshot=snapshot_dict,
                    failures=failures,
                )
                execution_payload = (
                    executor_outcome.as_dict()
                    if hasattr(executor_outcome, "as_dict")
                    else executor_outcome.record
                )
                execution_id = (
                    recorded_execution_id
                    or (self.ids.execution_id(step) if self.ids is not None else f"exec_step{step:03d}")
                )
                record.execution_id = execution_id
                self._session_persist_execution(
                    step=step,
                    execution_payload=execution_payload,
                    decision_id=decision.decision_id,
                    execution_id=execution_id,
                    snapshot_id=snapshot_id,
                    map_before=map_before,
                    env_version=record.env_version,
                    status="safety_stopped",
                    observation_id=self._prepared_ids.get("observation_id"),
                    observation_fresh=self._prepared_ids.get("observation_fresh"),
                )
                self._ledger_append(
                    step=step,
                    record=record,
                    pool=pool,
                    snapshot_meta=snap_meta,
                    available=False,
                    fused=False,
                    execution_status="safety_stopped",
                    failure_reason="safety_stopped",
                )
                steps.append(record)
                self._rec_finish(
                    step=step,
                    status="safety_stopped",
                    harness=harness,
                    map_version_after=map_before,
                    termination=termination,
                    notes=record.notes,
                )
                break

            if executor_outcome.status == "executed_ok":
                failures = 0
            elif executor_outcome.status in ("execution_failed", "infeasible"):
                failures += 1
            non_moving = 0 if executor_outcome.moved else non_moving + 1
            record.failure_streak = failures
            record.non_moving_streak = non_moving

            # A candidate that could not be executed must not be re-selected
            # next step (Batch 2.1 observed the policy burning the whole budget
            # on the same rejected candidate).  The list is pushed back into the
            # next snapshot so the policy and the validator both see it.
            failed_candidate_id = getattr(executor_outcome, "candidate_id", None)
            if failed_candidate_id and executor_outcome.status in _FAILED_STATUSES:
                reasons = list(getattr(executor_outcome, "rejection_reasons", ()) or ())
                if not reasons:
                    reasons = list((record.notes or ()))
                failed_candidates.append(
                    {
                        "candidate_id": str(failed_candidate_id),
                        "reason": "; ".join(str(item) for item in reasons)[:400]
                        or str(executor_outcome.status),
                        "step": step,
                    }
                )

            session_paths: dict[str, str] = {}
            if self.session is not None:
                execution_payload = (
                    executor_outcome.as_dict()
                    if hasattr(executor_outcome, "as_dict")
                    else executor_outcome.record
                )
                execution_id = (
                    recorded_execution_id
                    or (self.ids.execution_id(step) if self.ids is not None else f"exec_step{step:03d}")
                )
                # The snapshot/decision were persisted before execution; these
                # calls are idempotent and only fill in a missed write.
                self._session_persist_snapshot(
                    step=step,
                    world_state=world_state,
                    snapshot=snapshot,
                    snapshot_id=snapshot_id,
                    pool=pool,
                    map_before=map_before,
                    env_version=int(world_state.env_version),
                )
                self._session_persist_decision(
                    step=step,
                    decision=decision,
                    snapshot_id=snapshot_id,
                    validation=validation,
                    map_before=map_before,
                    env_version=record.env_version,
                )
                self._session_persist_execution(
                    step=step,
                    execution_payload=execution_payload,
                    decision_id=decision.decision_id,
                    execution_id=execution_id,
                    snapshot_id=snapshot_id,
                    map_before=map_before,
                    env_version=record.env_version,
                    status=executor_outcome.status,
                    observation_id=self._prepared_ids.get("observation_id"),
                    observation_fresh=self._prepared_ids.get("observation_fresh"),
                )
                self._session_record(
                    "record_metrics",
                    step=step,
                    metrics={
                        "execution_status": executor_outcome.status,
                        "moved": bool(executor_outcome.moved),
                        "map_version": map_before,
                        "failures": failures,
                        "snapshot_id": snapshot_id,
                        "decision_id": decision.decision_id,
                        "execution_id": execution_id,
                    },
                )
                env_path = None
                adapter = getattr(self.world_model, "env_adapter", None)
                if adapter is not None:
                    env_path = self._session_record(
                        "record_environment_npz", step=step, adapter=adapter
                    )
                session_paths = {
                    "world_state": f"world_states/world_s{step:04d}.json",
                    "snapshot": f"snapshots/{snapshot_id}.json",
                    "decision": f"decisions/{decision.decision_id}.json",
                    "execution": f"execution_results/{execution_id}.json",
                    "candidates": f"candidates/candidates_s{step:04d}.json",
                    "metrics": f"metrics/metrics_s{step:04d}.json",
                }
                if env_path:
                    session_paths["environment"] = str(env_path)
                record.session_paths = {k: v for k, v in session_paths.items() if v}

            # ----------------------------------------------------- fuse + gains
            raw_result = getattr(self.executor, "backend", None)
            raw = getattr(executor_outcome, "raw_result", None)
            if raw is None:
                raw = getattr(getattr(self.executor, "backend", None), "last_result", None)
            surface_before = int(getattr(harness.belief.target_map, "n_surface", 0))
            free_before = int(getattr(harness.belief.target_map, "n_free", 0))
            fusion_failed = None
            if cfg.fuse_after_execution and raw is not None:
                try:
                    self.simulator.update(observation, raw)
                except Exception as exc:  # noqa: BLE001
                    fusion_failed = exc
                    errors.append(f"simulator.update failed at step {step}: {exc}")
                map_after = int(getattr(harness, "map_version", 0))
                observation = self.simulator.observation()
                surface_after = int(getattr(harness.belief.target_map, "n_surface", 0))
                free_after = int(getattr(harness.belief.target_map, "n_free", 0))
                record.new_surface_voxels = max(0, surface_after - surface_before)
                record.new_free_voxels = max(0, free_after - free_before)
                record.map_version_after = map_after
                if fusion_failed is None:
                    record.notes = tuple(record.notes) + (f"fused_map_v{map_after}",)
                else:
                    # A failed fusion must never be reported as a successful one.
                    record.notes = tuple(record.notes) + (
                        f"fusion_failed:{type(fusion_failed).__name__}",
                    )
                self._update_multires(observation, map_after, step, record, errors)
            else:
                record.map_version_after = map_before
                record.notes = tuple(record.notes) + ("no_fusion",)

            fused = bool(
                cfg.fuse_after_execution and raw is not None and fusion_failed is None
            )
            gain_available = fused and str(executor_outcome.status) == "executed_ok"
            executed_candidate = self._record_actual_gain(
                pool=pool,
                candidate_id=record.candidate_id,
                available=gain_available,
                new_surface=record.new_surface_voxels if fused else None,
                new_free=record.new_free_voxels if fused else None,
                execution_id=record.execution_id,
                executed_candidate_id=record.executed_candidate_id,
                position_error_m=record.position_error_m,
            )
            # M5 online gain ledger: one sample per executed step whose frame was
            # really fused.  The discovery promise is the same value the stored
            # prediction error uses (one lookup, no second getattr chain).
            predicted_discovery = self._discovery_prediction(executed_candidate)
            (
                record.source_calibration_factor,
                record.source_calibration_demoted,
            ) = self._record_gain_calibration(
                candidate=executed_candidate,
                predicted=predicted_discovery,
                actual=record.new_surface_voxels if gain_available else None,
            )
            record.predicted_surface_gain = (
                self._decision_history[-1].get("predicted_surface_gain")
                if self._decision_history
                else None
            )
            record.predicted_new_surface_voxels = predicted_discovery
            record.prediction_error = (
                self._decision_history[-1].get("prediction_error")
                if self._decision_history
                else None
            )
            if record.prediction_error is not None:
                record.prediction_error_definition = _PREDICTION_ERROR_DEFINITION
            self._ledger_append(
                step=step,
                record=record,
                pool=pool,
                snapshot_meta=snap_meta,
                available=gain_available,
                fused=fused,
                execution_status=str(executor_outcome.status),
                failure_reason="; ".join(str(n) for n in record.notes) or str(executor_outcome.status),
            )

            last_snapshot = snapshot_dict
            last_pool = pool
            steps.append(record)
            self._rec_finish(
                step=step,
                status=str(executor_outcome.status),
                harness=harness,
                map_version_after=int(record.map_version_after or map_before),
                new_surface_voxels=int(record.new_surface_voxels or 0),
                notes=record.notes,
            )
            step_limit = "unlimited" if unlimited_steps else str(cfg.max_steps)
            self._log(
                f"[m3-2.2] step {step + 1}/{step_limit} "
                f"action={record.action} candidate={record.candidate_id} "
                f"status={record.execution_status} moved={record.moved} "
                f"map_v={record.map_version_before}->{record.map_version_after} "
                f"guard={record.stop_status}"
            )
            if self.on_step is not None:
                try:                    self.on_step(
                        {
                            "step": int(step),
                            "action": record.action,
                            "candidate_id": record.candidate_id,
                            "execution_status": record.execution_status,
                            "moved": bool(record.moved),
                            "map_version": int(record.map_version_after),
                            "new_surface_voxels": int(record.new_surface_voxels or 0),
                            "guard_status": record.stop_status,
                            "remaining": (
                                -1
                                if unlimited_steps
                                else int(max(0, cfg.max_steps - step - 1))
                            ),
                            "record": record,
                            "snapshot": snapshot_dict,
                            "world_state": world_state,
                            "harness": harness,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - UI/log consumers must not kill a scan
                    errors.append(f"on_step: {exc}")
            step += 1

            if failures >= cfg.max_consecutive_failures:
                termination = self._termination(
                    _TERMINAL_FAILURE,
                    f"{failures} consecutive execution failures",
                    step=step,
                    stop_report=stop_report,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                break
            if non_moving >= cfg.max_non_moving_steps:
                termination = self._termination(
                    _TERMINAL_UNCERTAIN,
                    f"{non_moving} consecutive non-moving steps",
                    step=step,
                    stop_report=stop_report,
                    snapshot=last_snapshot,
                    failures=failures,
                )
                break

        termination["wall_time_s"] = round(time.perf_counter() - started, 3)
        termination["map_version_final"] = int(getattr(harness, "map_version", 0))
        try:
            self.simulator.finish(termination=termination, evaluation=None)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"finish: {exc}")
        session_dir = None
        if self.session is not None:
            try:
                root = getattr(self.session, "root", None)
                session_dir = str(root() if callable(root) else root)
            except Exception:  # noqa: BLE001
                session_dir = None
        integrity = self._finalize_recording(harness, termination)
        self._write_session_persistence_report(integrity)
        self._finalize_ledger()
        self._log(
            f"[m3-2.2] finished: {termination.get('code')} after {termination.get('decision_steps')} step(s); "
            f"map_v={termination.get('map_version_final')}"
        )
        return LoopResultV2(
            termination=termination,
            steps=tuple(steps),
            snapshot_ids=tuple(snapshots),
            decision_ids=tuple(decisions),
            stop_reports=tuple(guard_reports),
            completion_reports=tuple(completion_reports),
            coarse_completion_reports=tuple(coarse_completion_reports),
            completion_v2_reports=tuple(self._completion_v2_reports),
            generic_stage_reports=tuple(self._generic_stage_reports),
            errors=tuple(errors),
            session_dir=session_dir,
            integrity=integrity,
            recording_dir=self.recording_dir,
            multires=self.multires_summary,
            gain_calibration=self._gain_calibration.as_dict(),
        )

    # -------------------------------------------------------------- adapters
    def _current_joint_positions(self) -> Any:
        robot = getattr(self.simulator, "robot", None)
        if robot is None:
            return None
        try:
            return robot.read_joint_positions()
        except Exception:  # noqa: BLE001
            return None

    def _current_base_pose(self) -> Any:
        robot = getattr(self.simulator, "robot", None)
        base = getattr(robot, "base", None) if robot is not None else None
        if base is None:
            return None
        try:
            return base.read_pose()
        except Exception:  # noqa: BLE001
            return None

    def _base_from_arm(self) -> Any:
        robot = getattr(self.simulator, "robot", None)
        if robot is None:
            return None
        try:
            return robot.base_from_arm()
        except Exception:  # noqa: BLE001
            return None

    def _astar_grid(self) -> Any:
        try:
            return self.simulator.astar_grid()
        except Exception:  # noqa: BLE001
            return None

    def _expand(
        self,
        pool: Any,
        decision: ScanDecisionV2,
        *,
        evidence: Any,
        map_version: int,
        region_ids: Mapping[str, Sequence[str]] | None = None,
    ) -> tuple[Any | None, "_ExpandError | None"]:
        """Widen the candidate pool; the failure mode is returned, never swallowed."""

        try:
            expanded = self.viewpoint_manager.expand(
                base=pool,
                evidence=evidence,
                target_map=self._target_map(),
                env_map=self._env_map(),
                chain=getattr(getattr(self.simulator, "robot", None), "chain", None),
                current_q=self._current_joint_positions(),
                current_base=self._current_base_pose(),
                grid=self._astar_grid(),
                base_from_arm=self._base_from_arm(),
                patch_index=getattr(
                    getattr(getattr(self.simulator, "harness", None), "evidence", None),
                    "patch_index",
                    None,
                ),
                target_patch_ids=tuple(decision.action.target_patch_ids),
                target_frontier_ids=tuple(decision.action.target_frontier_ids),
                target_region_ids=tuple(decision.action.target_region_ids),
                view_directions=tuple(decision.action.requested_view_directions),
                region_ids=region_ids,
                map_version=map_version,
            )
        except Exception as exc:  # noqa: BLE001 - reported to the caller, not swallowed
            error = _ExpandError(type(exc).__name__, str(exc))
            self._log(f"[m3-2.2] expand failed: {error}")
            return None, error
        if expanded is None or not tuple(getattr(expanded, "candidates", ())):
            return None, None
        return expanded, None

    def _filter_pool_safety(self, pool: Any, observation: Any) -> Any:
        """R4: mark candidates infeasible when the current base cannot move."""

        if pool is None:
            return pool
        if not bool(self.config.pool_safety_enabled):
            return pool
        base_pose = getattr(getattr(observation, "robot", None), "base_pose", None)
        try:
            filtered = filter_pool_for_base_attitude(
                pool,
                base_pose=base_pose,
                max_tilt_deg=float(self.config.max_base_tilt_deg),
            )
        except Exception as exc:  # noqa: BLE001 - safety filter never kills a scan
            self._log(f"[m3-2.2] base attitude pool filter failed: {exc}")
            return pool
        if filtered is not pool and filtered is not None:
            self._log("[m3-2.2] base attitude unsafe: every candidate marked infeasible")
            return filtered
        return pool

    def _discard_pending_capture(self) -> bool:
        """R2: drop the frame just captured, before any fusion can happen."""

        discard = getattr(self.simulator, "discard_pending_capture", None)
        if callable(discard):
            try:
                return bool(discard())
            except Exception:  # noqa: BLE001
                return False
        return False

    @staticmethod
    def _candidate_by_id(pool: Any, candidate_id: str | None) -> Any | None:
        if candidate_id is None:
            return None
        for candidate in tuple(getattr(pool, "candidates", ()) or ()):
            if str(getattr(candidate, "candidate_id", "")) == str(candidate_id):
                return candidate
        return None

    def _sync_history_decision(self, decision: ScanDecisionV2) -> None:
        """Point the last history entry at the action that will actually run."""

        if not self._decision_history:
            return
        entry = self._decision_history[-1]
        entry["action"] = decision.action.kind.value
        entry["candidate_id"] = decision.action.candidate_id
        entry["selected_candidate_id"] = decision.action.candidate_id
        entry["target_patch_ids"] = list(decision.action.target_patch_ids)
        entry["target_region_ids"] = list(decision.action.target_region_ids)
        entry["reason"] = str(decision.reason or "")[:240]
        entry["decision_id"] = decision.decision_id
        selected = self._candidate_by_id(self._last_pool_for_history, decision.action.candidate_id)
        if selected is not None:
            entry["geometry_hash"] = getattr(selected, "geometry_hash", None)
            entry["pool_version"] = getattr(selected, "pool_version", None)
        row = (getattr(self, "_calibration_applied", None) or {}).get(
            str(decision.action.candidate_id or "")
        )
        entry["calibration_factor"] = float(row["factor"]) if row is not None else None
        entry["calibration_demoted"] = bool(row["demoted"]) if row is not None else None

    def _record_actual_gain(
        self,
        *,
        pool: Any,
        candidate_id: str | None,
        available: bool,
        new_surface: int | None,
        new_free: int | None,
        execution_id: str | None = None,
        executed_candidate_id: str | None = None,
        position_error_m: float | None = None,
    ) -> Any | None:
        """Backfill measured gains into the history tail (M4-3.2 B01/D1 P0-5).

        ``gain_available=False`` keeps the pre-D1 contract for history: the
        prediction is null as well (no measured frame means no comparable
        pair); the prediction stays visible on the step record itself.

        Returns the candidate the measured gain was attributed to (the executed
        one), so callers that need its discovery prediction reuse this lookup
        instead of repeating the getattr chain.
        """

        entry = self._decision_history[-1] if self._decision_history else None
        selected = self._candidate_by_id(pool, candidate_id)
        executed_id = str(executed_candidate_id or candidate_id or "")
        # The measured gain belongs to the candidate that actually executed, so
        # the prediction is looked up for it first (P1-5); the selected candidate
        # is only a fallback when the executor reported no candidate id.
        candidate = self._candidate_by_id(pool, executed_id) if executed_id else None
        if candidate is None:
            candidate = selected
        if entry is None:
            return candidate
        surface = getattr(candidate, "predicted_surface_gain", None) if candidate is not None else None
        total = getattr(candidate, "predicted_total_gain", None) if candidate is not None else None
        # M5: the discovery objective the realised new-surface count is actually
        # comparable to (one shared lookup with the gain ledger).  With
        # ``available=False`` no frame was measured, so the error is None
        # ("UNKNOWN"), never 0.
        predicted_discovery = self._discovery_prediction(candidate)
        predicted_surface = float(surface) if isinstance(surface, (int, float)) else None
        actual_surface = (
            int(new_surface) if available and new_surface is not None else None
        )
        if selected is not None and executed_id != str(candidate_id or ""):
            selected_total = getattr(selected, "predicted_total_gain", None)
            entry["selected_predicted_total_gain"] = (
                float(selected_total) if isinstance(selected_total, (int, float)) else None
            )
        if available and actual_surface is not None and executed_id:
            if actual_surface <= 0:
                self._candidate_zero_streak[executed_id] = (
                    self._candidate_zero_streak.get(executed_id, 0) + 1
                )
            else:
                self._candidate_zero_streak[executed_id] = 0
        entry["gain_available"] = bool(available)
        entry["actual_new_surface_voxels"] = actual_surface
        entry["actual_new_free_voxels"] = (
            int(new_free) if available and new_free is not None else None
        )
        entry["predicted_surface_gain"] = predicted_surface if available else None
        entry["predicted_total_gain"] = (
            float(total) if available and isinstance(total, (int, float)) else None
        )
        entry["predicted_new_surface_voxels"] = (
            predicted_discovery if available else None
        )
        entry["prediction_error"] = (
            float(predicted_discovery - actual_surface)
            if available
            and predicted_discovery is not None
            and actual_surface is not None
            else None
        )
        entry["prediction_error_definition"] = _PREDICTION_ERROR_DEFINITION
        entry["position_error_m"] = (
            float(position_error_m) if isinstance(position_error_m, (int, float)) else None
        )
        if execution_id is not None:
            entry["execution_id"] = str(execution_id)
        if executed_candidate_id is not None:
            entry["executed_candidate_id"] = str(executed_candidate_id)
        return candidate

    def _target_map(self) -> Any:
        harness = getattr(self.simulator, "harness", None)
        belief = getattr(harness, "belief", None)
        return getattr(belief, "target_map", None)

    def _env_map(self) -> Any:
        env = getattr(self.simulator, "target_env", None)
        return getattr(env, "env", None)


__all__ = [
    "VALIDATOR_FALLBACK_AFTER",
    "LoopConfigV2",
    "StepRecordV2",
    "LoopResultV2",
    "AgentScanLoopV2",
]


