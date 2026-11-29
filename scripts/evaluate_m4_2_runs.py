"""Offline GT evaluation for the M4-2 live episodes (GT is read here only).

Reads the ablation summary written by :mod:`scripts.run_m4_2_ablation`, each
episode's ``m4_2_loop.json`` (per-step online metrics) and the saved surface
cloud, then scores every group against the aircraft GT mesh with the shared
``offline_eval`` metrics.  Produces ``eval.json``, ``summary.md`` and figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from offline_eval.metrics import (  # noqa: E402
    evaluate_cloud,
    load_gt_mesh,
    sample_gt_surface,
)

GT_OBJ = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
GT_LIFT_M = 0.45
TOLERANCES = (0.01, 0.02, 0.04)
SHORT = {"A0": "A0 off", "A1": "A1 low", "A2": "A2 high", "A3": "A3 max", "B0": "B0 local", "B1": "B1 mock"}


def _load_episode_loop(episode_dir: Path) -> dict:
    path = episode_dir / "m4_2_loop.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _execution_stats(episode_id: str) -> dict:
    """Sum the base path length and count honest failures from the session records."""

    base = PROJECT_ROOT / "runs" / "m4_2_session" / "scan_session" / f"run_{episode_id}" / episode_id
    distances: list[float] = []
    invalid = 0
    failures = 0
    for path in sorted((base / "execution_results").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        execution = (payload.get("execution") or {}).get("execution") or {}
        detail = execution.get("detail") or {}
        length = detail.get("base_path_length_m")
        if length is not None:
            distances.append(float(length))
        if execution.get("status") not in (None, "ok"):
            failures += 1
        if detail.get("observation_valid") is False:
            invalid += 1
    return {
        "base_path_length_m": round(float(sum(distances)), 3) if distances else None,
        "execution_records": len(distances),
        "honest_failures": failures,
        "invalid_observations": invalid,
    }


def _api_usage(episode_dir: Path) -> dict:
    log = episode_dir / "vlm" / "api_log.jsonl"
    rows: list[dict] = []
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    latency = [float(row.get("latency_s") or 0.0) for row in rows]
    return {
        "calls": len(rows),
        "prompt_tokens": int(sum(int(row.get("prompt_tokens") or 0) for row in rows)),
        "completion_tokens": int(sum(int(row.get("completion_tokens") or 0) for row in rows)),
        "reasoning_tokens": int(sum(int(row.get("reasoning_tokens") or 0) for row in rows)),
        "tool_calls": int(sum(int(row.get("tool_calls") or 0) for row in rows)),
        "latency_mean_s": round(float(np.mean(latency)), 3) if latency else None,
        "latency_p90_s": round(float(np.percentile(latency, 90)), 3) if latency else None,
        "latency_max_s": round(float(np.max(latency)), 3) if latency else None,
        "finish_reasons": sorted({str(row.get("finish_reason")) for row in rows if row.get("finish_reason")}),
    }


def _run_metrics(summary: dict, group: str) -> dict:
    episode_id = summary.get("episode_id") or ""
    episode_dir = PROJECT_ROOT / "runs" / "m4_2" / episode_id
    loop = _load_episode_loop(episode_dir)
    steps = loop.get("loop", {}).get("steps") or summary.get("steps") or []
    step_log = loop.get("step_log") or []
    executed = [s for s in steps if str(s.get("execution_status")) == "executed_ok"]
    failed = [s for s in steps if str(s.get("execution_status")) not in ("executed_ok", "")]
    errors = [float(s.get("position_error_m") or 0.0) for s in executed]
    new_surface = [int(s.get("new_surface_voxels") or 0) for s in steps]
    completeness = [row.get("completeness") for row in step_log if row.get("completeness") is not None]
    reliability = [row.get("reliability") for row in step_log if row.get("reliability") is not None]
    frontier = [
        row.get("surface_frontier_voxels")
        for row in step_log
        if row.get("surface_frontier_voxels") is not None
    ]
    map_summary = loop.get("map_summary") or summary.get("map_summary") or {}
    return {
        "group": group,
        "episode_id": episode_id,
        "policy": summary.get("policy"),
        "thinking_level": summary.get("thinking_level"),
        "steps_run": int(summary.get("steps_run") or len(steps)),
        "termination": summary.get("termination"),
        "executed_ok": len(executed),
        "failed_steps": len(failed),
        "failure_reasons": sorted(
            {str(s.get("execution_status")) for s in failed if s.get("execution_status")}
        ),
        "position_error_mean_m": round(float(np.mean(errors)), 4) if errors else None,
        "position_error_max_m": round(float(np.max(errors)), 4) if errors else None,
        "new_surface_total": int(sum(new_surface)),
        "new_surface_per_step": new_surface,
        "new_surface_per_success": (
            round(float(sum(new_surface)) / max(1, len(executed)), 1) if executed else None
        ),
        "completeness_final": round(float(completeness[-1]), 4) if completeness else None,
        "reliability_final": round(float(reliability[-1]), 4) if reliability else None,
        "frontier_final": float(frontier[-1]) if frontier else None,
        "map_summary": {
            key: map_summary.get(key)
            for key in ("n_surface", "n_done", "n_frontier", "n_free", "est_coverage", "n_frames")
        },
        "wall_time_s": summary.get("elapsed_s"),
        "api": _api_usage(episode_dir),
        "motion": _execution_stats(episode_id),
        "repeated_view_steps": _repeated_view_steps(steps),
    }


def _repeated_view_steps(steps: list[dict]) -> int:
    seen: set[str] = set()
    repeats = 0
    for step in steps:
        candidate_id = str(step.get("candidate_id") or "")
        if not candidate_id:
            continue
        if candidate_id in seen:
            repeats += 1
        seen.add(candidate_id)
    return repeats


def _gt_metrics(surface_path: Path | None, mesh, samples) -> dict:
    if surface_path is None or not surface_path.is_file():
        return {"availability": "unavailable", "reason": "surface map not saved"}
    data = np.load(surface_path)
    points = np.asarray(data["points"], dtype=np.float64) if "points" in data else np.zeros((0, 3))
    result = evaluate_cloud(points, mesh=mesh, samples=samples, tolerances=TOLERANCES)
    return result


def _figure(rows: list[dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [row for row in rows if row.get("gt")]
    if not valid:
        return
    groups = [SHORT.get(row["group"], row["group"]) for row in valid]
    x = np.arange(len(valid))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=160, constrained_layout=True)
    for index, tolerance in enumerate(TOLERANCES):
        values = []
        for row in valid:
            recall = row["gt"].get("recall") or {}
            key = f"{tolerance:g}m"
            values.append(float(recall.get(key) or 0.0))
        ax.bar(x + (index - 1) * width, values, width, label=f"GT coverage @{int(tolerance * 100)} cm")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("fraction of GT surface samples covered")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("M4-2 live episodes: GT surface coverage (offline)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "gt_coverage.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.0, 4.4), dpi=160, constrained_layout=True)
    ax.bar(x - 0.2, [row["new_surface_total"] for row in valid], 0.4, label="new surface voxels (sum)")
    ax.set_ylabel("voxels")
    ax2 = ax.twinx()
    ax2.plot(x, [row.get("completeness_final") or 0.0 for row in valid], "o-", color="#d62728", label="final completeness")
    ax2.set_ylabel("completeness_score")
    ax2.set_ylim(0.0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_title("reconstruction gain vs online completeness")
    ax.grid(axis="y", alpha=0.3)
    lines = [ax.get_legend_handles_labels()[1][0], "final completeness"]
    handles = [ax.get_legend_handles_labels()[0][0], ax2.lines[0]]
    ax.legend(handles, lines, fontsize=8, loc="upper left")
    fig.savefig(out_dir / "surface_gain.png")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", default=str(PROJECT_ROOT / "runs" / "m4_2_ablation" / "ablation_runs.json"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "m4_2_ablation" / "evaluation"))
    parser.add_argument("--gt", default=str(GT_OBJ))
    parser.add_argument("--gt-lift", type=float, default=GT_LIFT_M)
    args = parser.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = load_gt_mesh(args.gt, lift_m=args.gt_lift)
    samples, sampling_meta = sample_gt_surface(
        mesh, count=8000, cache_path=out_dir / "gt_samples_8000.npy"
    )

    rows: list[dict] = []
    for group in ("A0", "A1", "A2", "A3", "B0", "B1"):
        if group not in summary:
            continue
        entry = summary[group]
        metrics = _run_metrics(entry, group)
        surface = PROJECT_ROOT / "runs" / "m4_2" / f"{entry.get('label') or ''}_surface.npz"
        if not surface.is_file() and entry.get("surface_map"):
            surface = PROJECT_ROOT / str(entry["surface_map"])
        metrics["gt"] = _gt_metrics(surface, mesh, samples)
        rows.append(metrics)

    (out_dir / "eval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# M4-2 offline GT evaluation",
        "",
        "GT is read only here; the live loop never sees it.",
        "",
        "| group | policy | steps | ok/fail | term | GT@1cm | GT@2cm | GT@4cm | precision@2cm | F1@2cm | new surf | completeness | API calls | latency mean | tokens in/out |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        gt = row.get("gt") or {}
        recall = gt.get("recall") or {}
        precision = gt.get("precision") or {}
        f1 = gt.get("f1") or {}
        api = row.get("api") or {}
        lines.append(
            "| {group} | {policy}/{level} | {steps} | {ok}/{fail} | {term} | {g1} | {g2} | {g4} | {p2} | {f2} | {new} | {comp} | {calls} | {lat} | {pin}/{pout} |".format(
                group=row["group"],
                policy=row.get("policy"),
                level=row.get("thinking_level"),
                steps=row.get("steps_run"),
                ok=row.get("executed_ok"),
                fail=row.get("failed_steps"),
                term=row.get("termination"),
                g1=_pct(recall, "0.01m"),
                g2=_pct(recall, "0.02m"),
                g4=_pct(recall, "0.04m"),
                p2=_pct(precision, "0.02m"),
                f2=_pct(f1, "0.02m"),
                new=row.get("new_surface_total"),
                comp=_fmt(row.get("completeness_final")),
                calls=api.get("calls"),
                lat=_fmt(api.get("latency_mean_s")),
                pin=api.get("prompt_tokens"),
                pout=api.get("completion_tokens"),
            )
        )
    lines.append("")
    lines.append("Caveats: one episode per group (no repeats yet); @1 cm is near the 2 cm voxel")
    lines.append("quantisation floor; precision/recall are bidirectional proxies, not the M2-B4")
    lines.append("`GT visible` metric; reasoning tokens are delivered, not requested.")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _figure(rows, out_dir)
    print(f"wrote {out_dir / 'eval.json'} and summary.md")
    return 0


def _pct(mapping: dict, key: str) -> str:
    value = mapping.get(key) if isinstance(mapping, dict) else None
    return f"{100.0 * float(value):.1f}%" if value is not None else "n/a"


def _fmt(value: object, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}" if value is not None else "n/a"


if __name__ == "__main__":
    raise SystemExit(main())
