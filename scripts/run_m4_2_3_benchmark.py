"""M4-2.3 Offline Benchmark: old VLM vs Global VLM on recorded snapshots.

Reads real `ScanStateSnapshot` JSON files from previous sessions (read-only),
replays them through the *same* world-model contract, and compares:

  old   RealVLMPolicy (legacy system prompt, returns ScanDecision directly)
  new   GlobalReconstructionPolicy (global prompt, returns intent -> compiled decision)
  b0    Global VLMPolicy with tools disabled (fixed snapshot only)
  b1    Global VLMPolicy with tools enabled (active querying)

The script never executes motion and never touches GT. API cost is bounded by
`--states` and the mode list; `--dry-run` prints the call count first.

Usage:
  python scripts/run_m4_2_3_benchmark.py --mode new --limit 12 --dry-run
  python scripts/run_m4_2_3_benchmark.py --mode old,new,b0,b1 --limit 12 --label pilot
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.decisions import DecisionValidator  # noqa: E402
from agent_harness.global_planner.policy import GlobalReconstructionPolicy  # noqa: E402
from agent_harness.vlm_live import (  # noqa: E402
    RealVLMConfig,
    RealVLMPolicy,
    load_api_key,
)

DEFAULT_ROOTS = (
    "runs/m3_2_2/scan_session",
    "runs/m4_2_2a/sessions",
    "runs/m4_2_3/sessions",
)


# ----------------------------------------------------------------- façade
@dataclass
class ReplayWorld:
    """Just enough live-world surface for the read-only tools to answer."""

    map_version: int
    env_version: int
    state_version: int
    evidence_version: int
    target: Any = None
    environment: Any = None
    robot_sensor: Any = None

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "ReplayWorld":
        meta = dict(snapshot.get("metadata") or {})
        target = dict(snapshot.get("target_map") or {})
        env = dict(snapshot.get("environment_map") or {})
        robot = dict(snapshot.get("robot_state") or {})
        summary = dict(env.get("occupancy_summary") or {})
        return cls(
            map_version=int(meta.get("map_version", -1)),
            env_version=int(meta.get("env_version", -1)),
            state_version=int(meta.get("state_version", -1)),
            evidence_version=int(meta.get("evidence_version", -1)),
            target=SimpleNamespace(
                surface_voxels=target.get("surface_voxels"),
                done_voxels=target.get("done_voxels"),
                free_voxels=target.get("free_voxels"),
                frontier_voxels=target.get("frontier_voxels"),
                est_coverage=target.get("estimated_coverage") or target.get("est_coverage"),
                region_count=target.get("region_count"),
                patch_count=target.get("patch_count"),
                accumulated_points=target.get("accumulated_points"),
                res_m=target.get("res_m"),
            ),
            environment=SimpleNamespace(**summary),
            robot_sensor=SimpleNamespace(
                base_position_m=(robot.get("base_pose") or {}).get("x"),
                base_yaw_rad=(robot.get("base_pose") or {}).get("yaw_rad"),
                joint_positions_rad=tuple((robot.get("arm") or {}).get("joint_positions_rad") or ()),
                camera_pose_world_optical=(robot.get("camera") or {}).get("pose_world_optical"),
                observation_valid=None,
                frame_age_steps=None,
                execution_status=(robot.get("execution") or {}).get("status"),
                last_execution=dict(robot.get("execution") or {}),
                unavailable=list(robot.get("unavailable") or ()),
            ),
        )


@dataclass
class State:
    path: pathlib.Path
    snapshot: dict[str, Any]
    scene_label: str = "unknown"
    coverage: float | None = None
    unresolved_fraction: float | None = None
    quality_available: bool = False
    multires_available: bool = False

    @property
    def key(self) -> str:
        meta = dict(self.snapshot.get("metadata") or {})
        return f"{meta.get('snapshot_uid') or meta.get('snapshot_id')}"


def discover_snapshots(roots: Iterable[str]) -> list[State]:
    states: list[State] = []
    for root in roots:
        base = pathlib.Path(root)
        if not base.is_absolute():
            base = PROJECT_ROOT / base
        for path in sorted(base.rglob("snap_*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - a broken old file must not stop discovery
                continue
            if not isinstance(payload, Mapping) or "metadata" not in payload:
                continue
            states.append(_state_from(path, payload))
    # de-duplicate by snapshot_uid
    seen: dict[str, State] = {}
    for state in states:
        seen.setdefault(state.key, state)
    return list(seen.values())


def _state_from(path: pathlib.Path, payload: Mapping[str, Any]) -> State:
    target = dict(payload.get("target_map") or {})
    evidence = dict(payload.get("reconstruction_evidence") or {})
    coverage = target.get("estimated_coverage") or target.get("est_coverage")
    unresolved = target.get("unresolved_region_count")
    total = target.get("region_count")
    frac = None
    if isinstance(unresolved, (int, float)) and isinstance(total, (int, float)) and total:
        frac = float(unresolved) / float(total)
    quality = bool(evidence.get("observation_quality") or evidence.get("reliability_memory"))
    multires = bool((target.get("multires") or {}).get("available"))
    return State(
        path=path,
        snapshot=dict(payload),
        scene_label=_scene_label(path, coverage, frac),
        coverage=float(coverage) if isinstance(coverage, (int, float)) else None,
        unresolved_fraction=frac,
        quality_available=quality,
        multires_available=multires,
    )


def _scene_label(path: pathlib.Path, coverage: Any, unresolved: float | None) -> str:
    text = str(path).lower()
    if "attach" in text:
        return "attachment_session"
    if "mock12" in text or "mockagent" in text:
        return "mock_episode"
    if isinstance(coverage, (int, float)):
        if coverage < 0.25:
            return "low_coverage"
        if coverage > 0.55:
            return "high_coverage"
    if unresolved is not None and unresolved > 0.5:
        return "many_unresolved_regions"
    return "mixed"


def select_states(states: list[State], limit: int) -> list[State]:
    """Stratified pick: coverage quantiles, then quality/multires availability."""

    if len(states) <= limit:
        return states
    ordered = sorted(states, key=lambda s: (s.coverage if s.coverage is not None else -1.0))
    picks: list[State] = []
    step = max(1, len(ordered) // limit)
    for idx in range(0, len(ordered), step):
        if len(picks) >= limit:
            break
        picks.append(ordered[idx])
    if len(picks) < limit:
        for state in ordered:
            if state not in picks:
                picks.append(state)
            if len(picks) >= limit:
                break
    return picks[:limit]


# ------------------------------------------------------------------ policy
def _make_policy(mode: str, *, tools: bool, out_dir: pathlib.Path, key: str, source: str):
    config = RealVLMConfig(
        enable_tools=tools,
        enable_multimodal=False,
        output_dir=str(out_dir / mode),
        name=f"{mode}_vlm",
    )
    if mode == "old":
        return RealVLMPolicy(config, api_key=key, api_key_source=source)
    return GlobalReconstructionPolicy(config, api_key=key, api_key_source=source)


def _run_one(
    policy: Any,
    state: State,
    *,
    world: ReplayWorld,
    log: Any,
) -> dict[str, Any]:
    snapshot = state.snapshot
    meta = dict(snapshot.get("metadata") or {})
    ctx = {
        "world": world,
        "snapshot": snapshot,
        "step": int(meta.get("decision_step", 0)),
        "remaining": int((snapshot.get("task_state") or {}).get("remaining_budget") or 0),
        "evidence": None,
        "pool": None,
        "target_map": None,
        "multires": None,
        "failed_candidates": tuple(
            (snapshot.get("agent_history") or {}).get("failed_candidates") or ()
        ),
        "decision_history": tuple(
            (snapshot.get("agent_history") or {}).get("recent_decisions") or ()
        ),
    }
    policy.bind_live_context(ctx)
    started = time.perf_counter()
    error = None
    decision = None
    validation = None
    try:
        decision = policy.decide(snapshot)
        result = DecisionValidator(snapshot).validate(decision)
        validation = {
            "ok": result.ok,
            "issues": [{"code": i.code, "message": i.message} for i in result.issues],
        }
    except Exception as exc:  # noqa: BLE001 - failures are data in this benchmark
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    record = dict(getattr(policy, "last_record", None) or {})
    audit = dict(getattr(policy, "last_audit", None) or {})
    usage = dict(record.get("usage") or {})
    intent = getattr(policy, "last_intent", None)
    compile_report = getattr(policy, "last_compile", None)
    return {
        "state": {
            "key": state.key,
            "path": str(state.path.relative_to(PROJECT_ROOT)),
            "scene_label": state.scene_label,
            "coverage": state.coverage,
            "unresolved_fraction": state.unresolved_fraction,
            "quality_available": state.quality_available,
            "multires_available": state.multires_available,
            "map_version": meta.get("map_version"),
            "snapshot_id": meta.get("snapshot_id"),
            "region_count": (snapshot.get("target_map") or {}).get("region_count"),
            "candidate_count": len((snapshot.get("candidate_views") or {}).get("candidate_list") or ()),
        },
        "decision": decision.as_dict() if decision is not None else None,
        "validation": validation,
        "intent": intent.as_dict() if intent is not None else None,
        "compile_report": compile_report.report if compile_report is not None else None,
        "tool_usage": audit.get("tool_usage"),
        "usage": usage,
        "latency_s": round(elapsed, 3),
        "error": error,
    }


def _summarise(rows: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    total = len(rows)
    ok = sum(1 for r in rows if r["decision"] is not None and not r["error"])
    valid = sum(1 for r in rows if (r["validation"] or {}).get("ok"))
    errors = [r["error"] for r in rows if r["error"]]
    gaps = 0
    for row in rows:
        intent = row.get("intent") or {}
        gaps += len((intent.get("assessment") or {}).get("structural_gaps") or ())
    prompt = sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in rows)
    completion = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in rows)
    reasoning = sum(int((r.get("usage") or {}).get("reasoning_tokens") or 0) for r in rows)
    tools = sum(
        int(((r.get("tool_usage") or {}).get("call_count")) or 0) for r in rows
    )
    return {
        "mode": mode,
        "states": total,
        "decisions": ok,
        "validator_ok": valid,
        "validator_ok_rate": (valid / total) if total else 0.0,
        "errors": errors,
        "gaps_reported": gaps,
        "tool_calls": tools,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "mean_latency_s": round(
            sum(float(r.get("latency_s") or 0.0) for r in rows) / total, 3
        )
        if total
        else 0.0,
        "note": "offline replay on recorded snapshots; no motion, no GT",
    }


# -------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", default=None, help="session root (repeatable)")
    parser.add_argument("--mode", default="new", help="comma list of old,new,b0,b1")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--label", default="pilot")
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-tools", action="store_true", help="force tools off for b/new modes")
    args = parser.parse_args(argv)

    roots = args.root or list(DEFAULT_ROOTS)
    states = select_states(discover_snapshots(roots), args.limit)
    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    if not states:
        print("no snapshots found under: " + ", ".join(roots))
        return 2
    calls = len(states) * len(modes)
    print(f"states={len(states)} modes={modes} api_calls={calls}")
    for state in states:
        print(
            f"  - {state.key} scene={state.scene_label} "
            f"cov={state.coverage} quality={state.quality_available} "
            f"multires={state.multires_available}"
        )
    if args.dry_run:
        return 0

    key, source = load_api_key()
    out_root = pathlib.Path(args.out or (PROJECT_ROOT / "runs" / "m4_2_3" / "benchmark" / args.label))
    out_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "label": args.label,
        "states": [str(s.path.relative_to(PROJECT_ROOT)) for s in states],
        "modes": {},
        "api_key_source": source,
    }
    for mode in modes:
        tools = mode in ("new", "b1") and not args.no_tools
        policy = _make_policy(
            "old" if mode == "old" else "new",
            tools=tools,
            out_dir=out_root,
            key=key,
            source=source,
        )
        rows: list[dict[str, Any]] = []
        for state in states:
            world = ReplayWorld.from_snapshot(state.snapshot)
            row = _run_one(policy, state, world=world, log=print)
            row["mode"] = mode
            rows.append(row)
            status = "ERROR" if row["error"] else (row["validation"] or {}).get("ok")
            print(f"[{mode}] {state.key} -> {status}")
        summary = _summarise(rows, mode=mode)
        (out_root / f"{mode}.json").write_text(
            json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report["modes"][mode] = summary
    (out_root / "benchmark_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote " + str(out_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
