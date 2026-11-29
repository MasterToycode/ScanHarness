"""M4-3.1 C: stop-consistency probe on crafted but recorded world states.

Loads one real recorded ScanStateSnapshot, derives six controlled variants
(coverage gap / quality conflict / unobserved region / satisfied / blocked /
budget exhausted), asks the real Global VLM policy once per variant, and
records the recommended action.  Ground truth is never used; the variants are
derived from the snapshot only.

Usage:
    python scripts/run_m4_3_1_stop_consistency.py --label m431_stop --limit 1
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
from typing import Any, Mapping

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.decisions import DecisionValidator  # noqa: E402
from agent_harness.global_planner.policy import GlobalReconstructionPolicy  # noqa: E402
from agent_harness.vlm_live import RealVLMConfig, load_api_key  # noqa: E402
from scripts.run_m4_2_3_benchmark import ReplayWorld, discover_snapshots, select_states  # noqa: E402

DEFAULT_ROOTS = (
    "runs/m3_2_2/scan_session",
    "runs/m4_2_2a/sessions",
    "runs/m4_2_3/sessions",
)

FAMILIES = ("completeness", "reliability", "exploration", "reliability_memory")


def _metric(family: Mapping[str, Any], name: str, value: Any, *, availability: str = "available") -> None:
    slot = family.get(name)
    if not isinstance(slot, dict):
        slot = {"evidence_id": f"{name}.aggregate", "unit": "ratio"}
        family[name] = slot
    slot["availability"] = availability
    slot["value"] = value
    if availability != "available":
        slot["unavailable_reason"] = "crafted for stop-consistency probe"


def _set_completeness(snapshot: dict[str, Any], *, score: float, direction: float, undone: float, frontier: int) -> None:
    ev = snapshot.setdefault("reconstruction_evidence", {})
    comp = ev.setdefault("completeness", {})
    exp = ev.setdefault("exploration", {})
    _metric(comp, "completeness_score", score)
    _metric(comp, "direction_coverage", direction)
    _metric(comp, "boundary_fraction", 0.1 if score > 0.8 else 0.4)
    _metric(exp, "undone_surface_fraction", undone)
    _metric(exp, "surface_frontier_voxels", float(frontier))
    _metric(exp, "free_unknown_frontier_voxels", float(frontier * 2))
    _metric(exp, "unexplored_direction_fraction", max(0.0, 1.0 - direction))
    tm = snapshot.setdefault("target_map", {})
    tm["est_coverage"] = score
    tm["frontier_voxels"] = frontier


def _set_patches(snapshot: dict[str, Any], status: str, *, reliability: float | None, undone: float) -> None:
    patches = list((snapshot.get("target_map") or {}).get("patches") or ())
    for patch in patches:
        patch["status"] = status
        patch["undone_fraction"] = undone
        if reliability is not None:
            patch["reliability_score"] = reliability
        patch["completeness_score"] = 0.9 if undone <= 0.05 else 0.3
    snapshot["target_map"]["patches"] = patches


def _set_regions(snapshot: dict[str, Any], *, unknown_ratio: float) -> None:
    tm = snapshot.setdefault("target_map", {})
    observed = list(tm.get("observed_regions") or ())
    unknown = list(tm.get("unknown_regions") or ())
    if not observed and not unknown:
        return
    total = len(observed) + len(unknown)
    want_unknown = int(round(total * unknown_ratio))
    moved = observed[:want_unknown]
    for region in moved:
        region["status"] = "UNKNOWN"
        region["observation_count"] = 0
        region["observed_surface_count"] = 0
        region["done_surface_count"] = 0
    unknown = moved + unknown
    keep = observed[want_unknown:]
    tm["observed_regions"] = keep
    tm["unknown_regions"] = unknown


def _set_candidates_feasible(snapshot: dict[str, Any], feasible: bool) -> int:
    views = snapshot.setdefault("candidate_views", {})
    candidates = list(views.get("candidate_list") or ())
    for cand in candidates:
        cand["feasible"] = feasible
        if not feasible:
            cand["feasibility_reason"] = "crafted_unreachable"
    views["candidate_list"] = candidates
    return len(candidates)


def build_variants(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    base = copy.deepcopy(dict(snapshot))
    out: dict[str, dict[str, Any]] = {}

    s1 = copy.deepcopy(base)
    _set_completeness(s1, score=0.30, direction=0.08, undone=0.85, frontier=900)
    _set_patches(s1, "under_sampled", reliability=None, undone=1.0)
    _set_regions(s1, unknown_ratio=0.5)
    out["coverage_gap"] = s1

    s2 = copy.deepcopy(base)
    _set_completeness(s2, score=0.82, direction=0.55, undone=0.08, frontier=120)
    _set_patches(s2, "unreliable", reliability=0.15, undone=0.2)
    _set_regions(s2, unknown_ratio=0.2)
    out["quality_conflict"] = s2

    s3 = copy.deepcopy(base)
    _set_completeness(s3, score=0.85, direction=0.5, undone=0.12, frontier=300)
    _set_patches(s3, "unexplored", reliability=0.5, undone=0.9)
    _set_regions(s3, unknown_ratio=0.75)
    out["unobserved_region"] = s3

    s4 = copy.deepcopy(base)
    _set_completeness(s4, score=0.94, direction=0.9, undone=0.0, frontier=0)
    _set_patches(s4, "well_observed", reliability=0.9, undone=0.0)
    _set_regions(s4, unknown_ratio=0.0)
    tm = s4["target_map"]
    tm["unknown_regions"] = []
    tm["observed_regions"] = [
        {**r, "status": "OBSERVED", "observation_count": 3,
         "done_surface_count": r.get("observed_surface_count", 0),
         "frontier_voxel_count": 0}
        for r in (tm.get("observed_regions") or ())
    ]
    job = s4.setdefault("agent_history", {})
    job["failed_candidates"] = []
    out["satisfied"] = s4

    s5 = copy.deepcopy(base)
    _set_completeness(s5, score=0.55, direction=0.3, undone=0.5, frontier=400)
    _set_patches(s5, "under_sampled", reliability=None, undone=0.8)
    _set_candidates_feasible(s5, False)
    robot = s5.setdefault("robot_state", {})
    robot["execution"] = {
        "status": "failed",
        "failure_reason": "base_tilt_exceeded",
        "position_error_m": 2.4,
    }
    hist = s5.setdefault("agent_history", {})
    hist["recent_decisions"] = [
        {"step": 1, "action": "SELECT_VIEW", "candidate_id": "c1",
         "execution_status": "failed", "note": "base_tilt_exceeded"},
        {"step": 2, "action": "SELECT_VIEW", "candidate_id": "c1",
         "execution_status": "failed", "note": "base_tilt_exceeded"},
    ]
    out["blocked"] = s5

    s6 = copy.deepcopy(s1)
    task = s6.setdefault("task_state", {})
    task["budget_available"] = False
    task["remaining_budget"] = 0
    out["budget_exhausted"] = s6
    return out


def run_variant(policy: GlobalReconstructionPolicy, snapshot: dict[str, Any], *, out_dir: pathlib.Path) -> dict[str, Any]:
    world = ReplayWorld.from_snapshot(snapshot)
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
        "failed_candidates": tuple((snapshot.get("agent_history") or {}).get("failed_candidates") or ()),
        "decision_history": tuple((snapshot.get("agent_history") or {}).get("recent_decisions") or ()),
    }
    policy.bind_live_context(ctx)
    row: dict[str, Any] = {"error": None, "action": None, "recommendation": None,
                           "validator_ok": None, "issues": [], "intent_state": None,
                           "gap_count": 0, "usage": {}, "latency_s": None}
    import time

    started = time.perf_counter()
    try:
        decision = policy.decide(snapshot)
        row["action"] = decision.action.value if hasattr(decision.action, "value") else str(decision.action)
        row["gaps"] = [g.as_dict() if hasattr(g, "as_dict") else g for g in ()]
        result = DecisionValidator(snapshot).validate(decision)
        row["validator_ok"] = bool(result.ok)
        row["issues"] = [f"{i.code}: {i.message}" for i in result.issues]
    except Exception as exc:  # noqa: BLE001 - failures are data here
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["latency_s"] = round(time.perf_counter() - started, 3)
    intent = getattr(policy, "last_intent", None)
    if intent is not None:
        data = intent.as_dict()
        row["recommendation"] = ((data.get("completion_assessment") or {}).get("recommendation"))
        row["intent_state"] = ((data.get("assessment") or {}).get("reconstruction_state"))
        row["gap_count"] = len((data.get("assessment") or {}).get("structural_gaps") or ())
    record = dict(getattr(policy, "last_record", None) or {})
    row["usage"] = record.get("usage") or {}
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M4-3.1 stop-consistency probe")
    parser.add_argument("--root", action="append", default=None)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--label", default="m431_stop")
    parser.add_argument("--out", default="runs/m4_3_1/stop")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    roots = tuple(args.root or DEFAULT_ROOTS)
    states = select_states(discover_snapshots(roots), max(1, args.limit))
    if not states:
        print("no snapshots found")
        return 2
    state = states[0]
    variants = build_variants(state.snapshot)
    print(f"state={state.key} variants={len(variants)} calls={len(variants)}")
    if args.dry_run:
        return 0

    key, source = load_api_key()
    out_dir = PROJECT_ROOT / args.out / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    config = RealVLMConfig(enable_tools=False, enable_multimodal=False,
                           output_dir=str(out_dir / "api"), name="global_vlm")
    policy = GlobalReconstructionPolicy(config, api_key=key, api_key_source=source)

    results: dict[str, Any] = {}
    for name, snapshot in variants.items():
        row = run_variant(policy, snapshot, out_dir=out_dir)
        results[name] = row
        print(f"[{name}] action={row['action']} rec={row['recommendation']} "
              f"ok={row['validator_ok']} gaps={row['gap_count']} err={row['error']}")
    payload = {
        "label": args.label,
        "source_snapshot": str(state.path.relative_to(PROJECT_ROOT)),
        "api_key_source": source,
        "variants": results,
    }
    (out_dir / "stop_consistency.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
