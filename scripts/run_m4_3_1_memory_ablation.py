"""M4-3.1 D: memory-depth ablation (P0-P3) on recorded real snapshots.

The prompt currently renders exactly four history channels:
``recent_decisions``, ``failed_candidates``, ``recent_gains`` (exploration_progress)
and ``stop_denials``.  We therefore vary only what the prompt can actually see:

  p0_none      - no decisions, no failed candidates
  p1_failures  - failed candidates only (safety memory, no decision trace)
  p2_recent3   - last 3 decisions + failed candidates
  p3_recent12  - last 12 decisions + failed candidates (what production sends today)

There is **no patch-level ledger** in the prompt: this script does not invent one.
A patch ledger (观测次数/失败次数/patch 收益) is a real open gap in M4-3.1 D and is
reported as such.

Real API, tools disabled, no GT.  Metrics: validator rate, structural gaps,
repeat-selection rate (chosen candidate already appears in the visible decision
history), region targeting, prompt tokens, latency.

Usage:
    python scripts/run_m4_3_1_memory_ablation.py --limit 6 --label m431_mem1
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time
from typing import Any, Mapping

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.decisions import DecisionValidator  # noqa: E402
from agent_harness.global_planner.policy import GlobalReconstructionPolicy  # noqa: E402
from agent_harness.vlm_live import RealVLMConfig, load_api_key  # noqa: E402
from scripts.run_m4_2_3_benchmark import ReplayWorld, discover_snapshots, select_states  # noqa: E402

ROOTS = ("runs/m3_2_2/scan_session", "runs/m4_2_2a/sessions", "runs/m4_2_3/sessions", "runs/m4_3_1/sessions")


def _history_variant(snapshot: Mapping[str, Any], *, keep_failures: bool, decisions: int) -> dict[str, Any]:
    snap = copy.deepcopy(dict(snapshot))
    history = dict(snap.get("agent_history") or {})
    if not keep_failures:
        history["failed_candidates"] = []
    history["recent_decisions"] = list(history.get("recent_decisions") or ())[-decisions:] if decisions > 0 else []
    snap["agent_history"] = history
    return snap


def _run(policy: GlobalReconstructionPolicy, snapshot: dict[str, Any]) -> dict[str, Any]:
    world = ReplayWorld.from_snapshot(snapshot)
    meta = dict(snapshot.get("metadata") or {})
    history = dict(snapshot.get("agent_history") or {})
    ctx = {
        "world": world, "snapshot": snapshot,
        "step": int(meta.get("decision_step", 0)),
        "remaining": int((snapshot.get("task_state") or {}).get("remaining_budget") or 0),
        "evidence": None, "pool": None, "target_map": None, "multires": None,
        "failed_candidates": tuple(history.get("failed_candidates") or ()),
        "decision_history": tuple(history.get("recent_decisions") or ()),
    }
    policy.bind_live_context(ctx)
    policy.last_record = None
    started = time.perf_counter()
    row: dict[str, Any] = {"action": None, "candidate_id": None, "target_regions": [],
                           "validator_ok": None, "issues": [], "gaps": 0, "error": None}
    try:
        decision = policy.decide(snapshot)
        spec = decision.action
        kind = getattr(spec, "kind", spec)
        row["action"] = getattr(kind, "value", str(kind))
        row["candidate_id"] = getattr(spec, "candidate_id", None)
        row["target_regions"] = list(getattr(spec, "target_region_ids", ()) or ())
        row["target_patches"] = list(getattr(spec, "target_patch_ids", ()) or ())
        result = DecisionValidator(snapshot).validate(decision)
        row["validator_ok"] = bool(result.ok)
        row["issues"] = [i.code for i in result.issues]
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["latency_s"] = round(time.perf_counter() - started, 3)
    intent = getattr(policy, "last_intent", None)
    if intent is not None:
        payload = intent.as_dict()
        row["gaps"] = len((payload.get("assessment") or {}).get("structural_gaps") or ())
        row["evidence_refs"] = len((payload.get("assessment") or {}).get("evidence_refs") or ())
    record = dict(getattr(policy, "last_record", None) or {})
    usage = record.get("usage") or {}
    row["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
    row["completion_tokens"] = int(usage.get("completion_tokens") or 0)
    prior = {str((d or {}).get("candidate_id")) for d in (history.get("recent_decisions") or ())}
    row["repeat_candidate"] = bool(row["candidate_id"]) and row["candidate_id"] in prior
    prior_patches = {
        patch
        for d in (history.get("recent_decisions") or ())
        for patch in (d.get("target_patch_ids") or ())
    }
    row["repeat_patch"] = bool(prior_patches) and bool(set(row.get("target_patches") or ()) & prior_patches)
    row["repeat_region"] = None
    return row


CONDITIONS = (
    ("p0_none", dict(keep_failures=False, decisions=0)),
    ("p1_failures", dict(keep_failures=True, decisions=0)),
    ("p2_recent3", dict(keep_failures=True, decisions=3)),
    ("p3_recent12", dict(keep_failures=True, decisions=12)),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M4-3.1 memory-depth ablation")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--label", default="m431_mem")
    parser.add_argument("--out", default="runs/m4_3_1/memory")
    parser.add_argument("--sessions-root", default=None)
    parser.add_argument("--episode", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    roots = (args.sessions_root,) if args.sessions_root else ROOTS
    found = discover_snapshots(roots)
    if args.episode:
        found = [item for item in found if args.episode in str(getattr(item, "path", item))]
    states = select_states(found, max(1, args.limit))
    if not states:
        print("no snapshots")
        return 2
    calls = len(states) * len(CONDITIONS)
    print(f"states={len(states)} conditions={len(CONDITIONS)} calls={calls}")
    if args.dry_run:
        return 0

    key, source = load_api_key()
    out_dir = PROJECT_ROOT / args.out / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    config = RealVLMConfig(enable_tools=False, enable_multimodal=False,
                           output_dir=str(out_dir / "api"), name="global_vlm")
    policy = GlobalReconstructionPolicy(config, api_key=key, api_key_source=source)

    rows: dict[str, list[dict[str, Any]]] = {}
    for cond, flags in CONDITIONS:
        rows[cond] = []
        for state in states:
            snap = _history_variant(state.snapshot, **flags)
            try:
                row = _run(policy, snap)
            except Exception as exc:  # noqa: BLE001
                row = {"action": None, "error": f"{type(exc).__name__}: {exc}",
                       "validator_ok": None, "gaps": 0, "prompt_tokens": 0,
                       "completion_tokens": 0, "latency_s": None, "issues": [],
                       "repeat_candidate": None, "repeat_region": None}
            row["state"] = state.key
            rows[cond].append(row)
            print(f"[{cond}] {state.key} action={row['action']} ok={row['validator_ok']} "
                  f"gaps={row['gaps']} repeat_c={row.get('repeat_candidate')} "
                  f"tokens={row['prompt_tokens']} err={row.get('error')}")

    summary: dict[str, Any] = {"label": args.label, "api_key_source": source,
                               "history_channels_rendered": ["recent_decisions", "failed_candidates",
                                                             "recent_gains", "stop_denials"],
                               "no_patch_ledger": True, "conditions": {}}
    for cond, items in rows.items():
        ok = sum(1 for r in items if r.get("validator_ok"))
        repeats = [r for r in items if r.get("repeat_candidate") is not None]
        summary["conditions"][cond] = {
            "states": len(items),
            "validator_ok": ok,
            "validator_rate": round(ok / len(items), 4) if items else None,
            "gaps": sum(int(r.get("gaps") or 0) for r in items),
            "evidence_refs": sum(int(r.get("evidence_refs") or 0) for r in items),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in items),
            "repeat_candidate_rate": (round(sum(1 for r in repeats if r.get("repeat_candidate")) / len(repeats), 4)
                                      if repeats else None),
            "repeat_patch_rate": (round(sum(1 for r in repeats if r.get("repeat_patch")) / len(repeats), 4)
                                  if repeats else None),
            "actions": [r.get("action") for r in items],
            "mean_latency_s": round(
                sum(float(r["latency_s"]) for r in items if r.get("latency_s")) /
                max(1, sum(1 for r in items if r.get("latency_s"))), 3),
            "rows": items,
        }
    (out_dir / "memory_ablation.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
