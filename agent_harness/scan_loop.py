"""Live agent decision loop (batch 2).

One iteration is exactly the loop the task book asks for::

    observation -> belief/map -> evidence -> ScanContext -> candidates
        -> policy.decide() -> validate -> executor -> MotionBackend
        -> simulator.execute() -> fuse -> new observation -> next decision

Design points that make it a real loop rather than a report generator:

* The map version a decision is based on is the version of the evidence
  snapshot that was put into its :class:`ScanContext`; the executor rejects a
  decision whose version no longer matches.  Evidence is rebuilt after every
  fusion from the *current* map, with the just-fused frame excluded from the
  cross-view history (see ``AgentHarness.build_decision_evidence``).
* The loop never fuses the same frame twice: ``sim.update()`` is called exactly
  once per executed capture and the harness itself skips frames whose
  ``simulation_frame_id`` did not advance.
* A movement that failed is never reported as arrival: success comes from
  :class:`agent_harness.motion_wiring.IsaacMotionBackend`, which checks
  ``arm_reached`` / observation validity / achieved pose error.
* ``STOP_PROPOSED`` is only honoured through the independent StopGuard; budget,
  sensor failures and "no feasible view" are reported as those, never as
  completion.

This module is simulator-agnostic: it drives the same duck-typed interface the
M2-B4 runner uses (``reset/observation/execute/update/terminated``), so it can be
unit-tested with a fake simulator and run against
:class:`agent_harness.adapters.InstrumentedSimulator` inside Isaac Sim.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .candidates import CandidatePool, GlobalCandidateProvider
from .contracts import TraceEvent, TraceEventType
from .executor import (
    OUTCOME_EXECUTED_OK,
    OUTCOME_EXECUTION_FAILED,
    OUTCOME_STOP_APPROVED,
    ExecutorOutcome,
    _execution_dict,
    _plan_dict,
)
from .vlm_contracts import (
    EvidenceFamily,
    EvidenceSummary,
    ObservationGain,
    ObservationRef,
    ScanContext,
    ScanDecision,
    VLM_CONTRACT_VERSION,
    validate_context,
)

LOOP_VERSION = "m3-2.batch2.loop.1"

STOP_COMPLETE = "STOP_COMPLETE"
STOP_BUDGET = "STOP_BUDGET"
STOP_EXECUTION_FAILURE = "STOP_EXECUTION_FAILURE"
STOP_NO_FEASIBLE_VIEW = "STOP_NO_FEASIBLE_VIEW"
STOP_UNCERTAIN = "STOP_UNCERTAIN"
STOP_SIMULATOR = "STOP_SIMULATOR"
STOP_ERROR = "STOP_ERROR"

TERMINATION_CODES: tuple[str, ...] = (
    STOP_COMPLETE,
    STOP_BUDGET,
    STOP_EXECUTION_FAILURE,
    STOP_NO_FEASIBLE_VIEW,
    STOP_UNCERTAIN,
    STOP_SIMULATOR,
    STOP_ERROR,
)


@dataclass(frozen=True)
class LoopConfig:
    """Loop limits.  These are operational guards, not quality thresholds."""

    max_steps: int = 12
    max_consecutive_failures: int = 3
    max_non_moving_steps: int = 4
    max_policy_errors: int = 3
    observation_history: int = 8
    fuse_after_execution: bool = True
    # Experiment-only robustness switch (default off, so Batch 2 behaviour is
    # unchanged): once a candidate fails to execute, hide it from the next
    # decision round.  Without it the policy keeps re-selecting the same
    # highest-gain candidate until the failure counter ends the episode.
    suppress_failed_candidates: bool = False

    def __post_init__(self) -> None:
        if int(self.max_steps) < 1:
            raise ValueError("max_steps must be >= 1")


@dataclass
class StepRecord:
    step: int
    map_version_before: int
    map_version_after: int
    evidence_map_version: int
    observation_id: str
    candidate_count: int
    feasible_candidate_count: int
    decision: ScanDecision
    outcome: ExecutorOutcome
    stop_report: Any = None
    error: str | None = None
    wall_time_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "map_version_before": int(self.map_version_before),
            "map_version_after": int(self.map_version_after),
            "evidence_map_version": int(self.evidence_map_version),
            "observation_id": self.observation_id,
            "candidate_count": int(self.candidate_count),
            "feasible_candidate_count": int(self.feasible_candidate_count),
            "decision": self.decision.as_dict(),
            "outcome": self.outcome.status,
            "moved": bool(self.outcome.moved),
            "action": self.outcome.action,
            "candidate_id": self.outcome.candidate_id,
            "stop_status": None
            if self.stop_report is None
            else str(getattr(getattr(self.stop_report, "status", None), "value", self.stop_report.status)),
            "error": self.error,
            "wall_time_s": round(float(self.wall_time_s), 4),
            "plan": None if self.outcome.plan is None else _plan_dict(self.outcome.plan),
            "execution": None
            if self.outcome.execution is None
            else _execution_dict(self.outcome.execution),
        }


@dataclass
class LoopResult:
    episode_id: str
    run_id: str
    policy_name: str
    steps: list[StepRecord] = field(default_factory=list)
    termination: dict[str, Any] = field(default_factory=dict)
    observations: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    loop_version: str = LOOP_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "loop_version": self.loop_version,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "policy": self.policy_name,
            "termination": dict(self.termination),
            "steps": [s.as_dict() for s in self.steps],
            "observations": list(self.observations),
            "notes": list(self.notes),
        }


def _intrinsics_dict(sensor: Any) -> dict[str, float]:
    intrinsics = getattr(sensor, "intrinsics", None)
    if intrinsics is None:
        return {}
    out: dict[str, float] = {}
    for key in ("fx", "fy", "cx", "cy"):
        value = getattr(intrinsics, key, None)
        if value is not None:
            out[key] = float(value)
    for key in ("width", "height"):
        value = getattr(intrinsics, key, None)
        if value is not None:
            out[key] = float(value)
    return out


def _pose_dict(pose: Any) -> dict[str, Any]:
    if pose is None:
        return {}
    if hasattr(pose, "as_dict"):
        return dict(pose.as_dict())
    return {"matrix": [[float(v) for v in row] for row in np.asarray(pose, dtype=np.float64)]}


def _family_summary(evidence: Any, family: str, limit: int = 6) -> EvidenceSummary:
    aggregates: dict[str, dict[str, Any]] = {}
    for name, metric in evidence.aggregates.items():
        if not name.endswith("." + family) and not _belongs_to_family(name, family):
            continue
        aggregates[name] = {
            "value": None if metric.value is None else float(metric.value),
            "unit": metric.unit,
            "availability": str(getattr(metric.availability, "value", metric.availability)),
            "provenance": metric.provenance,
        }
    worst_key = {
        "completeness": "completeness_score",
        "reliability": "reliability_score",
        "exploration": "undone_fraction",
    }[family]
    worst: list[dict[str, Any]] = []
    for patch in evidence.worst_patches(family, worst_key, limit=limit):
        metric = patch.metric(family, worst_key)
        worst.append(
            {
                "patch_id": patch.patch_id,
                "status": str(getattr(patch.status, "value", patch.status)),
                worst_key: None if metric is None or metric.value is None else float(metric.value),
            }
        )
    unavailable = tuple(
        name for name in evidence.unavailable_metrics if name.endswith("." + family) or name.startswith(family + ".")
    )
    return EvidenceSummary(
        family=EvidenceFamily(family),
        aggregates=aggregates,
        worst_patches=tuple(worst),
        unavailable_metrics=unavailable,
    )


def _belongs_to_family(name: str, family: str) -> bool:
    """Batch-1 aggregates are mostly unprefixed (``completeness_score``)."""

    prefixes = {
        "completeness": ("support_observations", "direction_coverage", "sampling_adequacy", "sample_density",
                         "boundary_fraction", "completeness_score", "well_observed_patch_fraction"),
        "reliability": ("cross_view_depth_residual_m", "point_to_plane_residual_m", "depth_valid_ratio",
                        "incidence_deg", "camera_distance_m", "local_plane_stability_m", "reliability_score",
                        "unreliable_patch_fraction"),
        "exploration": ("surface_frontier_voxels", "free_unknown_frontier_voxels", "undone_surface_fraction",
                        "unexplored_direction_fraction", "fully_explored_patch_fraction", "free_voxels",
                        "surface_voxels"),
    }
    return name in prefixes.get(family, ())


def suppress_failed(pool: CandidatePool, failed_ids: set[str]) -> CandidatePool:
    """Hide candidates that already failed to execute (opt-in experiment switch).

    Batch 2 behaviour is unchanged unless ``LoopConfig.suppress_failed_candidates``
    is enabled; with it on, a motion failure removes that candidate from the next
    decision round instead of letting the policy re-select it until the
    consecutive-failure guard ends the episode.
    """

    if not failed_ids:
        return pool
    kept = tuple(c for c in pool.candidates if c.candidate_id not in failed_ids)
    if len(kept) == len(pool.candidates):
        return pool
    diagnostics = dict(pool.diagnostics)
    hidden = sorted({c.candidate_id for c in pool.candidates} & set(failed_ids))
    diagnostics["suppressed_candidates"] = sorted(
        set(diagnostics.get("suppressed_candidates") or []) | set(hidden)
    )
    diagnostics["suppressed_count"] = len(diagnostics["suppressed_candidates"])
    return replace(pool, candidates=kept, diagnostics=diagnostics)


def build_scan_context(
    *,
    harness: Any,
    observation: Any,
    evidence: Any,
    pool: CandidatePool,
    episode_id: str,
    run_id: str,
    decision_step: int,
    observation_gains: Sequence[ObservationGain] = (),
    notes: Sequence[str] = (),
) -> ScanContext:
    """Assemble the frozen :class:`ScanContext` from real handles."""

    sensor = getattr(observation, "sensor", observation)
    robot = getattr(observation, "robot", None)
    observation_id = getattr(harness, "_last_observation_id", None) or (
        f"obs_frame_{int(getattr(sensor, 'simulation_frame_id', 0)):06d}"
    )
    remote = f"agent_memory://episodes/{episode_id}/observations/{observation_id}/arrays.npz"
    cloud = getattr(observation, "accumulated_target_cloud", None)
    point_count = 0
    if cloud is not None:
        try:
            point_count = int(np.asarray(cloud).reshape(-1, 3).shape[0])
        except Exception:
            point_count = 0
    camera_pose = None if robot is None else getattr(robot, "camera_pose", None)
    robot_state: dict[str, Any] = {}
    if robot is not None:
        robot_state = {
            "joint_positions_rad": [float(v) for v in np.asarray(getattr(robot, "joint_positions_rad", ()), dtype=np.float64)],
            "base_pose": _pose_dict(getattr(robot, "base_pose", None)),
            "camera_pose": _pose_dict(camera_pose),
            "base_from_arm": _pose_dict(getattr(robot, "base_from_arm", None)),
        }
    evidence_map = {
        family: _family_summary(evidence, family)
        for family in ("completeness", "reliability", "exploration")
    }
    patch_ids = tuple(p.patch_id for p in evidence.patches)
    frontier_ids = tuple(
        [f.frontier_id for f in evidence.surface_frontiers]
        + [f.frontier_id for f in evidence.unknown_frontiers]
    )
    observation_ref = ObservationRef(
        observation_id=observation_id,
        simulation_frame_id=int(getattr(sensor, "simulation_frame_id", 0)),
        depth_artifact=remote,
        rgb_artifact=None,
        target_mask_artifact=None,
        intrinsics=_intrinsics_dict(sensor),
        valid_depth_ratio=(
            None
            if getattr(sensor, "depth_valid_pixels", None) is None
            else float(sensor.depth_valid_pixels) / float(max(1, np.asarray(sensor.depth).size))
        ),
        valid_target_pixels=getattr(sensor, "target_valid_pixels", None),
        observation_valid=bool(getattr(sensor, "observation_valid", True)),
        invalid_reason=getattr(sensor, "invalid_reason", None),
        pose_source=str(getattr(sensor, "target_mask_source", "sim_actual_fk")),
    )
    return ScanContext(
        contract_version=VLM_CONTRACT_VERSION,
        episode_id=episode_id,
        run_id=run_id,
        decision_step=int(decision_step),
        map_version=int(evidence.map_version),
        observation=observation_ref,
        camera_pose_world_optical=_pose_dict(camera_pose),
        robot_state=robot_state,
        accumulated_cloud_ref=None,
        accumulated_point_count=point_count,
        render_refs=(),
        evidence=evidence_map,
        candidate_proposals=pool.proposals(),
        observation_history=tuple(observation_gains),
        region_hint={
            "patch_ids": list(patch_ids),
            "frontier_ids": list(frontier_ids),
            "patch_count": len(patch_ids),
            "source": "evidence_snapshot",
        },
        gt_present=False,
        notes=tuple(notes),
    )


class AgentScanLoop:
    """Drive one episode through policy -> executor -> simulator."""

    def __init__(
        self,
        simulator: Any,
        *,
        policy: Any,
        provider: GlobalCandidateProvider,
        executor: Any,
        stop_guard: Any,
        legacy_policy: Any = None,
        config: LoopConfig | None = None,
        decision_log_dir: str | Path | None = None,
        recorder: Any = None,
        log: Callable[[str], None] = print,
    ) -> None:
        if simulator is None:
            raise ValueError("AgentScanLoop needs a simulator")
        self.simulator = simulator
        self.policy = policy
        self.provider = provider
        self.executor = executor
        self.stop_guard = stop_guard
        if hasattr(self.executor, "stop_guard") and getattr(self.executor, "stop_guard", None) is None:
            self.executor.stop_guard = stop_guard
        self.legacy_policy = legacy_policy
        self.config = config or LoopConfig()
        self.decision_log_dir = None if decision_log_dir is None else Path(decision_log_dir)
        self.recorder = recorder
        self.log = log
        self.last_stop_report: Any = None

    # ---------------------------------------------------------------- public
    def run(self, task: Mapping[str, Any] | None = None) -> LoopResult:
        harness = getattr(self.simulator, "harness", None)
        self.simulator.reset(task)
        harness = getattr(self.simulator, "harness", harness)
        if harness is None:
            raise RuntimeError(
                "the live loop needs an instrumented simulator (agent_harness.adapters.InstrumentedSimulator)"
            )
        if getattr(self.executor, "trace", None) is None:
            self.executor.trace = getattr(harness, "trace", None)
        result = LoopResult(
            episode_id=str(harness.episode_id),
            run_id=str(harness.run_id),
            policy_name=str(getattr(self.policy, "name", "policy")),
        )
        history: list[ObservationGain] = []
        recent_failures = 0
        non_moving = 0
        policy_errors = 0
        step = 0
        failed_candidates: set[str] = set()
        termination: dict[str, Any] = {}
        try:
            while True:
                if int(self.config.max_steps) <= step:
                    termination = self._terminate(
                        STOP_BUDGET,
                        f"budget of {self.config.max_steps} decision steps exhausted; budget ending is NOT completion",
                    )
                    break
                if bool(self.simulator.terminated()):
                    termination = self._terminate(STOP_SIMULATOR, "simulator reported terminated()")
                    break
                started = time.perf_counter()
                map_before = int(harness.map_version)
                observation = self.simulator.observation()
                evidence = harness.build_decision_evidence(observation)
                if evidence is None:
                    termination = self._terminate(
                        STOP_ERROR, "evidence unavailable: the decision layer cannot run without a snapshot"
                    )
                    break
                pool = self._generate_pool(harness, observation, evidence)
                if self.config.suppress_failed_candidates:
                    pool = suppress_failed(pool, failed_candidates)
                context = build_scan_context(
                    harness=harness,
                    observation=observation,
                    evidence=evidence,
                    pool=pool,
                    episode_id=result.episode_id,
                    run_id=result.run_id,
                    decision_step=step + 1,
                    observation_gains=history[-int(self.config.observation_history):],
                    notes=(
                        "ScanContext map_version is the evidence snapshot version built from the current map.",
                        "GT is not present and is never read by the loop.",
                    ),
                )
                context_errors = validate_context(context)
                if context_errors:
                    termination = self._terminate(
                        STOP_ERROR, "invalid ScanContext: " + " | ".join(context_errors[:3])
                    )
                    break
                decision = self._decide(context, result, termination)
                if decision is None:
                    termination = result.termination
                    break
                best_gain = None
                best = pool.best(feasible_only=True)
                if best is not None:
                    best_gain = float(best.predicted_total_gain)
                outcome = self.executor.execute(
                    decision,
                    context=context,
                    pool=pool,
                    fallback_policy=self.legacy_policy,
                    remaining_steps=int(self.config.max_steps) - step,
                    feasible_candidate_count=len(pool.feasible),
                    best_candidate_gain=best_gain,
                    recent_execution_failures=recent_failures,
                    budget_exhausted=False,
                )
                self.last_stop_report = outcome.stop_report
                map_after = int(harness.map_version)
                if outcome.executed and self.config.fuse_after_execution:
                    pre = self._voxel_counts(harness)
                    raw = getattr(outcome, "raw_result", None)
                    if raw is None:
                        result.notes.append(
                            f"step {step + 1}: backend returned no ActionResult; frame fusion skipped"
                        )
                    else:
                        self.simulator.update(self.simulator.observation(), raw)
                        map_after = int(harness.map_version)
                    if map_after > map_before:
                        gain = self._observation_gain(harness, outcome, map_after, pre)
                        if gain is not None:
                            history.append(gain)
                if outcome.status == OUTCOME_EXECUTED_OK:
                    recent_failures = 0
                    non_moving = 0
                elif outcome.status == OUTCOME_EXECUTION_FAILED:
                    recent_failures += 1
                    non_moving += 1
                    if outcome.candidate_id:
                        failed_candidates.add(str(outcome.candidate_id))
                else:
                    non_moving += 1
                record = StepRecord(
                    step=step + 1,
                    map_version_before=map_before,
                    map_version_after=map_after,
                    evidence_map_version=int(evidence.map_version),
                    observation_id=context.observation.observation_id,
                    candidate_count=len(pool.candidates),
                    feasible_candidate_count=len(pool.feasible),
                    decision=decision,
                    outcome=outcome,
                    stop_report=self.last_stop_report,
                    wall_time_s=time.perf_counter() - started,
                )
                result.steps.append(record)
                self._record_step(record, context, pool)
                step += 1
                self.log(
                    f"[m3-2] step {step}/{self.config.max_steps} action={outcome.action} "
                    f"status={outcome.status} moved={outcome.moved} "
                    f"map_v={map_before}->{map_after} candidates={len(pool.candidates)}"
                )
                if outcome.status == OUTCOME_STOP_APPROVED:
                    termination = self._terminate(
                        STOP_COMPLETE,
                        "StopGuard approved the agent's STOP_PROPOSED decision",
                        stop_report=self.last_stop_report,
                    )
                    break
                if recent_failures >= int(self.config.max_consecutive_failures):
                    termination = self._terminate(
                        STOP_EXECUTION_FAILURE,
                        f"{recent_failures} consecutive execution failures; this is NOT completion",
                    )
                    break
                if non_moving >= int(self.config.max_non_moving_steps):
                    termination = self._terminate(
                        STOP_NO_FEASIBLE_VIEW,
                        f"{non_moving} consecutive steps without motion; this is NOT completion",
                    )
                    break
        except Exception as exc:  # pragma: no cover - defensive boundary
            import traceback

            detail = traceback.format_exc()
            result.notes.append("loop exception:\n" + detail)
            termination = self._terminate(STOP_ERROR, f"{type(exc).__name__}: {exc}")
        if not result.termination:
            result.termination = termination or self._terminate(STOP_ERROR, "loop ended without a decision")
        self._finish(harness, result)
        return result

    # --------------------------------------------------------------- helpers
    def _generate_pool(self, harness: Any, observation: Any, evidence: Any) -> CandidatePool:
        sim = self.simulator
        inner = getattr(sim, "robot", None)
        robot = inner
        belief = getattr(harness, "belief", None)
        target_map = getattr(belief, "target_map", None)
        if target_map is None:  # pragma: no cover - instrumented simulator contract
            raise RuntimeError("harness belief has no target map")
        env_map = None
        target_env = getattr(sim, "target_env", None)
        if target_env is not None:
            env_map = getattr(target_env, "env", None)
        chain = None
        current_q = None
        base = None
        base_from_arm = None
        if robot is not None:
            chain = getattr(robot, "chain", None)
            try:
                current_q = np.asarray(robot.read_joint_positions(), dtype=np.float64)
            except Exception:
                current_q = None
            try:
                base = robot.world_from_base()
            except Exception:
                base = None
            try:
                base_from_arm = robot.base_from_arm()
            except Exception:
                base_from_arm = None
        try:
            grid = sim.astar_grid() if hasattr(sim, "astar_grid") else None
        except Exception:
            grid = None
        patch_index = None
        evidence_builder = getattr(harness, "evidence", None)
        if evidence_builder is not None:
            patch_index = getattr(evidence_builder, "patch_index", None)
        return self.provider.generate(
            evidence=evidence,
            target_map=target_map,
            env_map=env_map,
            chain=chain,
            current_q=current_q,
            current_base=base,
            grid=grid,
            base_from_arm=base_from_arm,
            patch_index=patch_index,
            observation_id=evidence.observation_id,
            map_version=int(evidence.map_version),
        )

    def _decide(
        self, context: ScanContext, result: LoopResult, termination: dict[str, Any]
    ) -> ScanDecision | None:
        try:
            decision = self.policy.decide(context)
        except Exception as exc:
            result.notes.append(f"policy error: {type(exc).__name__}: {exc}")
            result.termination = self._terminate(STOP_ERROR, f"policy raised {type(exc).__name__}: {exc}")
            return None
        if not isinstance(decision, ScanDecision):  # pragma: no cover - contract
            result.termination = self._terminate(
                STOP_ERROR, f"policy returned {type(decision).__name__}, expected ScanDecision"
            )
            return None
        return decision

    def _voxel_counts(self, harness: Any) -> tuple[int, int] | None:
        belief = getattr(harness, "belief", None)
        target_map = getattr(belief, "target_map", None)
        if target_map is None:
            return None
        try:
            return int(target_map.n_surface), int(target_map.n_free)
        except Exception:  # pragma: no cover - map contract
            return None

    def _observation_gain(
        self,
        harness: Any,
        outcome: ExecutorOutcome,
        map_after: int,
        before: tuple[int, int] | None,
    ) -> ObservationGain | None:
        if before is None:
            return None
        counts = self._voxel_counts(harness)
        if counts is None:
            return None
        new_surface = max(0, counts[0] - before[0])
        new_free = max(0, counts[1] - before[1])
        return ObservationGain(
            observation_id=str(getattr(harness, "_last_observation_id", "")),
            decision_step=int(harness.decision_step),
            valid=bool(outcome.execution is None or outcome.execution.status == "ok"),
            new_surface_voxels=new_surface,
            new_free_voxels=new_free,
            map_version_after=int(map_after),
        )

    def _record_step(self, record: StepRecord, context: ScanContext, pool: CandidatePool) -> None:
        if self.decision_log_dir is None:
            return
        self.decision_log_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "loop_version": LOOP_VERSION,
            "step": record.as_dict(),
            "context": context.as_dict(),
            "candidate_pool": {
                "map_version": int(pool.map_version),
                "diagnostics": dict(pool.diagnostics),
                "candidates": [c.as_dict() for c in pool.candidates],
            },
        }
        path = self.decision_log_dir / f"round_{record.step:03d}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    def _terminate(self, code: str, reason: str, *, stop_report: Any = None) -> dict[str, Any]:
        if stop_report is None:
            stop_report = self.last_stop_report
        return {
            "code": str(code),
            "terminal": True,
            "reasons": (str(reason),),
            "stop_status": None
            if stop_report is None
            else str(getattr(getattr(stop_report, "status", None), "value", stop_report.status)),
            "stop_allowed": None if stop_report is None else bool(getattr(stop_report, "allowed", False)),
        }

    def _finish(self, harness: Any, result: LoopResult) -> None:
        # No ground-truth evaluation is computed here: the loop is online, and GT
        # coverage is compared offline by the experiment script.
        if hasattr(self.simulator, "finish"):
            try:
                self.simulator.finish(termination=result.termination, evaluation=None)
            except Exception as exc:  # pragma: no cover - defensive
                result.notes.append(f"finish error: {type(exc).__name__}: {exc}")
        if hasattr(harness, "trace") and harness.trace is not None:
            try:
                harness.trace.append(
                    TraceEvent(
                        event_id=harness.trace.next_event_id(),
                        episode_id=result.episode_id,
                        decision_step=int(harness.decision_step),
                        event_type=TraceEventType.EPISODE_END,
                        timestamp=_utc_now(),
                        map_version_before=int(harness.map_version),
                        map_version_after=int(harness.map_version),
                        detail={
                            "loop_termination": dict(result.termination),
                            "steps": len(result.steps),
                            "policy": result.policy_name,
                        },
                    )
                )
            except Exception:  # pragma: no cover - trace must never abort
                pass


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = [
    "LOOP_VERSION",
    "STOP_COMPLETE",
    "STOP_BUDGET",
    "STOP_EXECUTION_FAILURE",
    "STOP_NO_FEASIBLE_VIEW",
    "STOP_UNCERTAIN",
    "STOP_SIMULATOR",
    "STOP_ERROR",
    "TERMINATION_CODES",
    "LoopConfig",
    "StepRecord",
    "LoopResult",
    "build_scan_context",
    "AgentScanLoop",
]
