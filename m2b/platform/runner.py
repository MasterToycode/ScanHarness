"""Policy-agnostic scan episode loop.

The simulator is duck-typed (reset/observation/execute/terminated/update) so
this module has no Isaac import and can be tested with a fake simulator.
"""

from __future__ import annotations

from typing import Any

from .action import ActionResult
from .episode import EpisodeRecorder
from .observation import ObservationBundle
from .policy import ScanPolicy


_STOP_BUDGET = "STOP_BUDGET"
_STOP_LOW_GAIN = "STOP_LOW_GAIN"
_STOP_NO_FEASIBLE_VIEW = "STOP_NO_FEASIBLE_VIEW"
_STOP_EXECUTION_FAILURE = "STOP_EXECUTION_FAILURE"
_STOP_POLICY = "STOP_POLICY"


def _classify_policy_stop(decision) -> tuple[str, str | None]:
    """Keep the policy's own reason while giving the runner a stable code."""
    reason = str(getattr(decision, "reason", "") or "")
    diag = getattr(decision, "diagnostics", None) or {}
    stop_reason = str(diag.get("stop_reason") or diag.get("reason") or "")
    text = (reason + " " + stop_reason).lower()
    if "no_gain" in text or "low_gain" in text or "low gain" in text:
        return _STOP_LOW_GAIN, stop_reason or reason
    if "no_executable" in text or "no_feasible" in text or "no candidate" in text:
        return _STOP_NO_FEASIBLE_VIEW, stop_reason or reason
    return _STOP_POLICY, stop_reason or reason


def run_scan_episode(
    *,
    simulator,
    policy: ScanPolicy,
    task: dict[str, Any],
    episode_id: str,
    recorder: EpisodeRecorder | None = None,
    max_steps: int = 200,
    on_step=None,
    max_consecutive_failures: int = 5,
) -> dict[str, Any]:
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if max_consecutive_failures < 1:
        raise ValueError("max_consecutive_failures must be positive")
    simulator.reset(task)
    policy.reset(task)
    steps: list[dict[str, Any]] = []
    last_result: ActionResult | None = None
    consecutive_failures = 0
    decision_steps = 0
    action_attempts = 0
    successful_actions = 0
    valid_scan_captures = 0
    invalid_scan_captures = 0
    motion_failures = 0
    safety_rejections = 0
    retries = 0
    terminated_reason = _STOP_BUDGET
    termination_detail: str | None = None
    last_failure_reason: str | None = None
    budget_exhausted = True
    for step in range(int(max_steps)):
        if simulator.terminated():
            terminated_reason = _STOP_POLICY
            termination_detail = "simulator_terminated"
            budget_exhausted = False
            break
        obs: ObservationBundle = simulator.observation()
        decision = policy.act(obs)
        decision_steps += 1
        action_attempts += 1
        result = simulator.execute(decision.action)
        if not isinstance(result, ActionResult):
            raise TypeError("simulator.execute must return ActionResult")
        simulator.update(obs, result)
        policy.update(result)
        if on_step is not None:
            on_step(step, obs, decision, result)
        if recorder is not None:
            recorder.record(
                obs,
                decision,
                result,
                map_snapshot=simulator.map_snapshot() if hasattr(simulator, "map_snapshot") else None,
                execution=simulator.execution_snapshot() if hasattr(simulator, "execution_snapshot") else None,
            )
        status = str(result.execution_status)
        failure_reason = result.failure_reason
        is_stop = decision.action.action_type.value == "STOP"
        capture_attempted = (
            decision.action.action_type.value == "CAPTURE_RGBD"
            or "captured_frame" in (result.detail or {})
            or status == "INVALID_OBSERVATION"
        )
        if status == "OK":
            successful_actions += 1
        if not is_stop and capture_attempted:
            if bool(result.observation_valid):
                valid_scan_captures += 1
            else:
                invalid_scan_captures += 1
        if failure_reason:
            last_failure_reason = str(failure_reason)
        if failure_reason and str(failure_reason).startswith("view_safety_rejected"):
            safety_rejections += 1
        if failure_reason and (
            str(failure_reason).startswith("base_")
            or str(failure_reason).startswith("arm_")
            or str(failure_reason) in {"base_move_incomplete", "base_tilt_exceeded"}
        ):
            motion_failures += 1
        failed = (
            False
            if is_stop
            else status in {"FAILED", "TIMEOUT"} or not result.observation_valid
        )
        consecutive_failures = consecutive_failures + 1 if failed else 0
        steps.append(
            {
                "step": step,
                "action_id": decision.action.action_id,
                "action_type": decision.action.action_type.value,
                "status": status,
                "observation_valid": result.observation_valid,
                "reason": decision.reason,
                "failure_reason": failure_reason,
                "attempt": {
                    "attempt_key": f"attempt_{step:04d}",
                    "outcome": "valid" if result.observation_valid else "invalid",
                    "capture": {
                        "attempted": decision.action.action_type.value == "CAPTURE_RGBD"
                        or bool(result.observation_valid),
                        "valid": bool(result.observation_valid),
                        "fused": bool(result.observation_valid),
                    },
                },
            }
        )
        last_result = result
        if decision.action.action_type.value == "STOP":
            # STOP is a policy decision, not an observed action failure.
            terminated_reason, termination_detail = _classify_policy_stop(decision)
            budget_exhausted = False
            break
        if consecutive_failures >= int(max_consecutive_failures):
            terminated_reason = _STOP_EXECUTION_FAILURE
            termination_detail = "consecutive_failures"
            budget_exhausted = False
            break
    evaluation = simulator.evaluate() if hasattr(simulator, "evaluate") else {}
    termination = {
        "terminated": True,
        "terminated_reason": terminated_reason,
        "detail_reason": termination_detail,
        "budget_exhausted": bool(budget_exhausted),
        "budget": int(max_steps),
        "decision_steps": int(decision_steps),
        "action_attempts": int(action_attempts),
        "successful_actions": int(successful_actions),
        "valid_scan_captures": int(valid_scan_captures),
        "invalid_scan_captures": int(invalid_scan_captures),
        "motion_failures": int(motion_failures),
        "safety_rejections": int(safety_rejections),
        "retries": int(retries),
        "consecutive_failures": int(consecutive_failures),
        "max_consecutive_failures": int(max_consecutive_failures),
        "last_failure_reason": last_failure_reason,
        "scan_completed": False,
        "reconstruction_quality_satisfied": None,
    }
    if recorder is not None:
        recorder.finalize(evaluation, steps=steps, termination=termination)
    return {
        "episode_id": episode_id,
        "steps": steps,
        "last_result": None if last_result is None else last_result.as_dict(),
        "evaluation": evaluation,
        "terminated_reason": terminated_reason,
        "termination_detail": termination_detail,
        "termination": termination,
        "decision_steps": int(decision_steps),
        "action_attempts": int(action_attempts),
        "successful_actions": int(successful_actions),
        "valid_scan_captures": int(valid_scan_captures),
        "consecutive_failures": int(consecutive_failures),
    }
