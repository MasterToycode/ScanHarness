"""M4-3.1 B: candidate-geometry / region-priority prompt ablation.

Three controlled conditions on the same recorded snapshots:
  b0_plain      - strip candidate geometry fields and region priority/coverage
  b1_geometry   - candidate geometry only
  b2_geometry_priority - candidate geometry + region priority/coverage

Real API, tools disabled, no GT.  This measures prompt cost and which targets
the model can name; it does not measure reconstruction quality.

Usage:
    python scripts/run_m4_3_1_geometry_ablation.py --limit 3 --label m431_geom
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
from scripts.run_m4_2_3_benchmark import (  # noqa: E402
    ReplayWorld,
    discover_snapshots,
    select_states,
)

ROOTS = ("runs/m3_2_2/scan_session", "runs/m4_2_2a/sessions", "runs/m4_2_3/sessions", "runs/m4_3_1/sessions")
CAND_GEOM = ("target_point_world", "camera_position_m", "base_position_m", "target_region_ids")
REGION_EXTRA = ("priority", "coverage", "first_observed_step", "last_observed_step",
                "bounds_lo_m", "bounds_hi_m", "priority_basis")


def _strip(snapshot: Mapping[str, Any], *, geometry: bool, priority: bool) -> dict[str, Any]:
    snap = copy.deepcopy(dict(snapshot))
    if not geometry:
        for cand in (snap.get("candidate_views") or {}).get("candidate_list") or ():
            for key in CAND_GEOM:
                cand.pop(key, None)
    if not priority:
        tm = snap.get("target_map") or {}
        for bucket in ("observed_regions", "unknown_regions"):
            for region in tm.get(bucket) or ():
                for key in REGION_EXTRA:
                    region.pop(key, None)
    return snap


def _run(policy: GlobalReconstructionPolicy, snapshot: dict[str, Any]) -> dict[str, Any]:
    world = ReplayWorld.from_snapshot(snapshot)
    meta = dict(snapshot.get("metadata") or {})
    ctx = {
        "world": world, "snapshot": snapshot,
        "step": int(meta.get("decision_step", 0)),
        "remaining": int((snapshot.get("task_state") or {}).get("remaining_budget") or 0),
        "evidence": None, "pool": None, "target_map": None, "multires": None,
        "failed_candidates": tuple((snapshot.get("agent_history") or {}).get("failed_candidates") or ()),
        "decision_history": tuple((snapshot.get("agent_history") or {}).get("recent_decisions") or ()),
    }
    policy.bind_live_context(ctx)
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
        result = DecisionValidator(snapshot).validate(decision)
        row["validator_ok"] = bool(result.ok)
        row["issues"] = [i.code for i in result.issues]
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["latency_s"] = round(time.perf_counter() - started, 3)
    intent = getattr(policy, "last_intent", None)
    if intent is not None:
        row["gaps"] = len((intent.as_dict().get("assessment") or {}).get("structural_gaps") or ())
    record = dict(getattr(policy, "last_record", None) or {})
    usage = record.get("usage") or {}
    row["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
    row["completion_tokens"] = int(usage.get("completion_tokens") or 0)
    return row


CONDITIONS = (
    ("b0_plain", dict(geometry=False, priority=False)),
    ("b1_geometry", dict(geometry=True, priority=False)),
    ("b2_geometry_priority", dict(geometry=True, priority=True)),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M4-3.1 candidate-geometry ablation")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--label", default="m431_geom")
    parser.add_argument("--out", default="runs/m4_3_1/geometry")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sessions-root", default=None)
    parser.add_argument("--episode", default=None)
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
            snap = _strip(state.snapshot, **flags)
            try:
                row = _run(policy, snap)
            except Exception as exc:  # noqa: BLE001
                row = {"action": None, "error": f"{type(exc).__name__}: {exc}",
                       "validator_ok": None, "gaps": 0, "prompt_tokens": 0,
                       "completion_tokens": 0, "latency_s": None, "issues": []}
            row["state"] = state.key
            rows[cond].append(row)
            print(f"[{cond}] {state.key} action={row['action']} ok={row['validator_ok']} "
                  f"gaps={row['gaps']} tokens={row['prompt_tokens']} err={row.get('error')}")

    summary: dict[str, Any] = {"label": args.label, "api_key_source": source, "conditions": {}}
    for cond, items in rows.items():
        ok = sum(1 for r in items if r.get("validator_ok"))
        summary["conditions"][cond] = {
            "states": len(items),
            "validator_ok": ok,
            "validator_rate": round(ok / len(items), 4) if items else None,
            "gaps": sum(int(r.get("gaps") or 0) for r in items),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in items),
            "mean_latency_s": round(
                sum(float(r["latency_s"]) for r in items if r.get("latency_s")) /
                max(1, sum(1 for r in items if r.get("latency_s"))), 3),
            "rows": items,
        }
    (out_dir / "geometry_ablation.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
