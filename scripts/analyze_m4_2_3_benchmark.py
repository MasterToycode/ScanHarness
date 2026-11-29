"""Summarise an M4-2.3 benchmark run into experiment tables + figures.

Reads `<run>/<mode>.json` written by `run_m4_2_3_benchmark.py`, re-checks every
intent/decision against the recorded snapshot (read-only), and writes:

  summary.json        per-mode metrics
  summary_table.md    human-readable table
  figures/*.png       gap counts, actions, grounding, cost

No GT is read. Ratios that cannot be computed are left null, not zero.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
from collections import Counter
from typing import Any, Mapping

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(path: str) -> dict[str, Any] | None:
    target = pathlib.Path(path)
    if not target.is_absolute():
        target = PROJECT_ROOT / target
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _evidence_index(snapshot: Mapping[str, Any] | None) -> set[str]:
    if not snapshot:
        return set()
    return set(((snapshot.get("reconstruction_evidence") or {}).get("evidence_index") or {}).keys())


def _regions(snapshot: Mapping[str, Any] | None) -> set[str]:
    if not snapshot:
        return set()
    target = snapshot.get("target_map") or {}
    ids = set()
    for key in ("observed_regions", "unknown_regions"):
        for item in target.get(key) or ():
            if isinstance(item, Mapping) and item.get("region_id"):
                ids.add(str(item["region_id"]))
    return ids


def _row_metrics(row: Mapping[str, Any], snapshot: Mapping[str, Any] | None) -> dict[str, Any]:
    intent = row.get("intent") or {}
    decision = row.get("decision") or {}
    assessment = intent.get("assessment") or {}
    gaps = list(assessment.get("structural_gaps") or ())
    index = _evidence_index(snapshot)
    refs = [r for gap in gaps for r in (gap.get("evidence_refs") or ())]
    grounded = [r for r in refs if str(r) in index] if index else []
    compile_report = row.get("compile_report") or {}
    target_regions = [r for r in ((intent.get("global_goal") or {}).get("target_regions") or ())]
    known_regions = _regions(snapshot)
    region_ok = [r for r in target_regions if not known_regions or r in known_regions]
    action = (decision.get("action") or {}).get("type")
    usage = row.get("usage") or {}
    tool = row.get("tool_usage") or {}
    return {
        "key": row.get("state", {}).get("key"),
        "scene": row.get("state", {}).get("scene_label"),
        "coverage": row.get("state", {}).get("coverage"),
        "error": row.get("error"),
        "action": action,
        "validator_ok": bool((row.get("validation") or {}).get("ok")),
        "gap_count": len(gaps),
        "gap_kinds": dict(Counter(gap.get("kind") for gap in gaps)),
        "gap_evidence_refs": len(refs),
        "gap_evidence_grounded": len(grounded),
        "gap_grounding_rate": (len(grounded) / len(refs)) if refs else None,
        "dropped_evidence_refs": len(compile_report.get("dropped_evidence_refs") or ()),
        "target_regions": len(target_regions),
        "target_regions_grounded": len(region_ok),
        "stop_recommendation": (intent.get("completion_assessment") or {}).get("recommendation"),
        "state_verdict": assessment.get("reconstruction_state"),
        "tool_calls": int(tool.get("call_count") or 0),
        "latency_s": row.get("latency_s"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(usage.get("reasoning_tokens") or 0),
    }


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    gaps = [r["gap_count"] for r in rows]
    grounded = [r["gap_grounding_rate"] for r in rows if r["gap_grounding_rate"] is not None]

    def _mean(values: list[float]) -> float | None:
        return round(statistics.mean(values), 4) if values else None

    return {
        "states": n,
        "decisions": sum(1 for r in rows if r["action"]),
        "validator_ok": sum(1 for r in rows if r["validator_ok"]),
        "validator_ok_rate": round(sum(1 for r in rows if r["validator_ok"]) / n, 4) if n else None,
        "actions": dict(Counter(r["action"] for r in rows if r["action"])),
        "stop_recommendations": dict(Counter(r["stop_recommendation"] for r in rows if r["stop_recommendation"])),
        "gaps_total": sum(gaps),
        "gaps_per_state_mean": round(statistics.mean(gaps), 2) if gaps else None,
        "states_with_gaps": sum(1 for g in gaps if g > 0),
        "gap_kinds": dict(sum((Counter(r["gap_kinds"]) for r in rows), Counter())),
        "gap_evidence_refs_total": sum(r["gap_evidence_refs"] for r in rows),
        "gap_grounding_rate_mean": _mean(grounded),
        "dropped_evidence_refs": sum(r["dropped_evidence_refs"] for r in rows),
        "target_regions_total": sum(r["target_regions"] for r in rows),
        "target_regions_grounded": sum(r["target_regions_grounded"] for r in rows),
        "tool_calls": sum(r["tool_calls"] for r in rows),
        "tool_calls_per_state": round(sum(r["tool_calls"] for r in rows) / n, 2) if n else None,
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "latency_s_mean": _mean([r["latency_s"] for r in rows if r["latency_s"] is not None]),
        "errors": [r["error"] for r in rows if r["error"]],
        "note": "offline replay on recorded snapshots; grounding = refs present in snapshot evidence index",
    }


def _figure(out: pathlib.Path, modes: dict[str, dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    out.mkdir(parents=True, exist_ok=True)
    names = list(modes)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].bar(names, [modes[m]["gaps_total"] for m in names], color="#2a6fdb")
    axes[0].set_title("structural gaps reported")
    axes[0].set_ylabel("count")
    axes[1].bar(names, [modes[m]["gap_grounding_rate_mean"] or 0.0 for m in names], color="#2e9b62")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("gap evidence grounding rate")
    axes[2].bar(names, [modes[m]["prompt_tokens"] for m in names], color="#c26a29")
    axes[2].set_title("prompt tokens (cost proxy)")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("M4-2.3 offline benchmark — same snapshots, different prompts/tools")
    fig.tight_layout()
    fig.savefig(out / "benchmark_compare.png", dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/m4_2_3/benchmark/run2")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    run_dir = PROJECT_ROOT / args.run
    out_dir = pathlib.Path(args.out) if args.out else run_dir / "analysis"
    mods = {
        p.stem: _load(p)
        for p in sorted(run_dir.glob("*.json"))
        if p.name != "benchmark_report.json" and not p.name.startswith("analysis")
    }
    if not mods:
        print(f"no mode files in {run_dir}")
        return 2
    summary: dict[str, Any] = {"run": str(run_dir), "modes": {}}
    for mode, payload in mods.items():
        rows = []
        for row in payload.get("rows") or ():
            snap = _snapshot(row.get("state", {}).get("path", ""))
            rows.append(_row_metrics(row, snap))
        summary["modes"][mode] = _summarise(rows)
        (run_dir / f"analysis_{mode}.json").write_text(
            json.dumps({"summary": summary["modes"][mode], "rows": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| mode | decisions | validator ok | gaps | grounded | tools | prompt tok | latency s |",
             "|---|---|---|---|---|---|---|---|"]
    for mode, s in summary["modes"].items():
        lines.append(
            f"| {mode} | {s['decisions']} | {s['validator_ok']}/{s['states']} | {s['gaps_total']} | "
            f"{s['gap_grounding_rate_mean']} | {s['tool_calls']} | {s['prompt_tokens']} | {s['latency_s_mean']} |"
        )
    (out_dir / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _figure(out_dir / "figures", summary["modes"])
    print("\n".join(lines))
    print("wrote " + str(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
