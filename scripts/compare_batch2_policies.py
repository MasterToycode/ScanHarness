"""Offline comparison of Batch-2 scan policies (GT only ever read here).

The online loop never touches ground truth.  This script runs *after* the
episodes and, for each episode directory produced by
``scripts/run_m3_2_batch2_episode.py``, reports:

* GT surface coverage of the fused surface cloud (offline GT metric),
* new surface voxels per decision step (from per-step decision logs),
* duplicate-observation pressure (observed vs new surface voxels),
* motion failure rate, position error, candidate availability,
* decision latency and stop reason,
* candidate source distribution (reliability review / under-sampled / ...).

Usage::

    python scripts/compare_batch2_policies.py \
        --episode runs/m3_2_batch2/batch2_mock12_2026... \
        --episode runs/m3_2_batch2/batch2_legacy12_2026... \
        --out runs/m3_2_batch2/compare
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # allow ``python scripts/compare_...py``
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_GT = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
DEFAULT_GT_LIFT_M = 0.45
GT_SAMPLES = 8000
COVERAGE_TOLERANCES_M = (0.04, 0.02, 0.01)
COVERAGE_TOLERANCE_M = COVERAGE_TOLERANCES_M[0]


def load_episode(directory: Path) -> dict[str, Any]:
    directory = directory.resolve()
    loop_path = directory / "batch2_loop.json"
    if not loop_path.exists():
        raise SystemExit(f"batch2_loop.json missing under {directory}")
    payload = json.loads(loop_path.read_text(encoding="utf-8"))
    steps = payload["loop"]["steps"]
    decisions = []
    decision_dir = directory / "decisions"
    for step in steps:
        path = decision_dir / f"round_{int(step['step']):03d}.json"
        if path.exists():
            decisions.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            decisions.append({})
    surface_path = None
    for candidate in sorted(directory.glob("*.npz")):
        surface_path = candidate
    if surface_path is None:
        # ``--save-map`` writes next to the run label, not inside the episode.
        label = directory.name.split("_2026")[0]
        token = label[len("batch2_"):] if label.startswith("batch2_") else label
        matches = sorted(directory.parent.glob(f"*{token}*surface*.npz"))
        if not matches:
            matches = sorted(directory.parent.glob("*surface*.npz"))
        if matches:
            surface_path = matches[-1]
    return {
        "directory": directory,
        "payload": payload,
        "steps": steps,
        "decisions": decisions,
        "surface_path": surface_path,
    }


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


GT_SAMPLE_CACHE = PROJECT_ROOT / "runs" / "m3_2_batch2" / "gt_samples_8000.npy"


def _cached_gt_samples(mesh):
    """Sample the GT mesh once and reuse, so coverage numbers are comparable."""
    if GT_SAMPLE_CACHE.exists():
        return np.load(GT_SAMPLE_CACHE)
    samples, _ = mesh.sample(GT_SAMPLES, return_index=True)
    GT_SAMPLE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(GT_SAMPLE_CACHE, samples)
    return samples


def _metric_value(context: dict[str, Any], family: str, metric: str) -> float | None:
    evidence = _get(context, "evidence") or {}
    family_payload = _get(evidence, family) or {}
    # EvidenceSummary payloads nest the metrics under ``aggregates``.
    nested = _get(family_payload, "aggregates")
    if isinstance(nested, dict):
        family_payload = nested
    if family == "aggregates":
        family_payload = _get(evidence, "aggregates") or {}
    entry = _get(family_payload, metric)
    if isinstance(entry, dict):
        value = entry.get("value")
        return None if value is None else float(value)
    if entry is None:
        aggregates = _get(evidence, "aggregates") or {}
        entry = _get(aggregates, metric)
        if isinstance(entry, dict):
            value = entry.get("value")
            return None if value is None else float(value)
        return None
    try:
        return float(entry)
    except (TypeError, ValueError):
        return None


def step_metrics(episode: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step, decision in zip(episode["steps"], episode["decisions"]):
        context = _get(decision, "context") or {}
        execution = _get(step, "execution") or {}
        row = {
            "step": int(step["step"]),
            "action": _get(step, "action"),
            "outcome": _get(step, "outcome"),
            "moved": bool(_get(step, "moved", False)),
            "candidate_count": int(_get(step, "candidate_count", 0)),
            "feasible_candidate_count": int(_get(step, "feasible_candidate_count", 0)),
            "wall_time_s": float(_get(step, "wall_time_s", 0.0)),
            "position_error_m": (
                None if not isinstance(execution, dict) else execution.get("position_error_m")
            ),
            "execution_status": None if not isinstance(execution, dict) else execution.get("status"),
            "map_version_after": int(_get(step, "map_version_after", 0)),
            "completeness_score": _metric_value(context, "completeness", "completeness_score"),
            "reliability_score": _metric_value(context, "reliability", "reliability_score"),
            "undone_surface_fraction": _metric_value(
                context, "exploration", "undone_surface_fraction"
            ),
            "unreliable_patch_fraction": _metric_value(
                context, "reliability", "unreliable_patch_fraction"
            ),
            "selected_source": None,
            "base_path_length_m": (
                None
                if not isinstance(execution, dict)
                else (execution.get("detail") or {}).get("base_path_length_m")
            ),
        }
        candidate_id = _get(step, "candidate_id")
        if candidate_id and decision:
            for candidate in _get(decision, "candidate_pool", {}).get("candidates", []) or []:
                if candidate.get("candidate_id") == candidate_id:
                    row["selected_source"] = candidate.get("candidate_source")
                    break
        rows.append(row)
    return rows


def gt_coverage(points: np.ndarray, *, gt_path: Path, lift_m: float) -> dict[str, Any]:
    from rgbd_recon.evaluation import load_reference_mesh

    mesh = load_reference_mesh(str(gt_path), center=(0.0, 0.0, float(lift_m)))
    samples = _cached_gt_samples(mesh)
    samples = np.asarray(samples, dtype=np.float64)
    if points.size == 0:
        return {"coverage": 0.0, "gt_samples": int(len(samples)), "points": 0}
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(points, dtype=np.float64))
    distances, _ = tree.query(samples, k=1)
    coverage_by_tolerance = {
        f"{tol:.2f}": float(np.mean(distances <= tol)) for tol in COVERAGE_TOLERANCES_M
    }
    return {
        "coverage": coverage_by_tolerance[f"{COVERAGE_TOLERANCE_M:.2f}"],
        "coverage_by_tolerance_m": coverage_by_tolerance,
        "gt_samples": int(len(samples)),
        "points": int(len(points)),
        "distance_median_m": float(np.median(distances)),
        "distance_p90_m": float(np.percentile(distances, 90)),
        "tolerance_m": COVERAGE_TOLERANCE_M,
        "note": (
            "Coverage = fraction of GT-surface samples within tolerance of a fused "
            "SURFACE voxel centre. This is a reconstruction-completeness proxy; it is "
            "NOT the M2-B4 'GT visible' coverage metric and must not be compared to it."
        ),
    }


def summarise(episode: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    payload = episode["payload"]
    steps = rows
    failures = [r for r in steps if r["outcome"] not in ("executed_ok", "stop_approved")]
    executed = [r for r in steps if r["outcome"] == "executed_ok"]
    durations = [r["wall_time_s"] for r in steps]
    candidate_counts = [r["candidate_count"] for r in steps]
    feasible_counts = [r["feasible_candidate_count"] for r in steps]
    errors = [
        float(r["position_error_m"])
        for r in steps
        if isinstance(r["position_error_m"], (int, float))
    ]
    surface_points = np.zeros((0, 3))
    if episode["surface_path"] is not None:
        with np.load(episode["surface_path"]) as data:
            key = "surface_points" if "surface_points" in data else list(data.keys())[0]
            surface_points = np.asarray(data[key], dtype=np.float64)
    map_summary = payload.get("map_summary") or {}
    return {
        "episode_id": payload.get("episode_id"),
        "policy": payload.get("policy"),
        "steps_run": len(steps),
        "max_steps": payload.get("max_steps"),
        "stop_code": _get(payload.get("termination") or {}, "code"),
        "stop_reasons": _get(payload.get("termination") or {}, "reasons"),
        "motion_failure_rate": (len(failures) / len(steps)) if steps else 0.0,
        "executed_ok": len(executed),
        "mean_position_error_m": float(np.mean(errors)) if errors else None,
        "max_position_error_m": float(np.max(errors)) if errors else None,
        "decision_latency_mean_s": float(np.mean(durations)) if durations else None,
        "decision_latency_max_s": float(np.max(durations)) if durations else None,
        "candidate_count_mean": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
        "feasible_candidate_count_mean": (
            float(np.mean(feasible_counts)) if feasible_counts else 0.0
        ),
        "selected_sources": {
            str(source): sum(1 for r in steps if r["selected_source"] == source)
            for source in sorted({str(r["selected_source"]) for r in steps})
        },
        "final_map": {
            key: map_summary.get(key)
            for key in ("map_version", "n_surface", "n_done", "n_free", "est_coverage", "n_frames")
        },
        "surface_points": int(len(surface_points)),
        "wall_time_total_s": float(np.sum(durations)) if durations else 0.0,
        "base_path_length_m": (
            float(sum(r["base_path_length_m"] for r in steps if isinstance(r["base_path_length_m"], (int, float))))
            if steps
            else 0.0
        ),
        "collision_count": None,
        "collision_count_note": (
            "The M2-B4 simulator does not instrument contacts; collisions are only "
            "approximated by clearance checks and are NOT counted here."
        ),
    }


def build_figure(curves: dict[str, list[float]], out_path: Path) -> None:
    """Per-step *evidence* completeness -- deliberately NOT GT coverage.

    The y axis used to say "GT surface coverage", which was wrong: the values
    come from ``step_metrics``' ``completeness_score`` (an online evidence
    metric).  GT coverage is a single end-of-run number and is plotted
    separately by :func:`build_gt_coverage_figure`.
    """

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting optional
        return
    fig, axe = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    for label, values in curves.items():
        if not values:
            continue
        axe.plot(range(1, len(values) + 1), values, marker="o", label=label)
    axe.set_xlabel("decision step")
    axe.set_ylabel("Completeness Score\n(evidence metric, not GT)")
    axe.set_ylim(0.0, 1.0)
    axe.grid(alpha=0.3)
    axe.legend()
    axe.set_title("per-step evidence completeness (online metric, no GT)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def build_gt_coverage_figure(report: dict[str, Any], out_path: Path) -> None:
    """Final offline GT coverage / precision / recall per policy."""

    tolerances = sorted(
        {
            tol
            for episode in report.get("episodes", [])
            for tol in (
                (episode.get("summary", {}).get("gt_coverage") or {})
                .get("coverage_by_tolerance_m", {})
                .keys()
            )
        }
    )
    if not tolerances:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting optional
        return
    labels = [str(episode["summary"]["policy"]) for episode in report["episodes"]]
    width = 0.8 / max(1, len(tolerances))
    fig, axe = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    for index, tol in enumerate(tolerances):
        values = [
            float(
                ((episode["summary"].get("gt_coverage") or {}).get("coverage_by_tolerance_m", {}))
                .get(tol, 0.0)
            )
            for episode in report["episodes"]
        ]
        offsets = [i + (index - (len(tolerances) - 1) / 2.0) * width for i in range(len(labels))]
        axe.bar(offsets, values, width=width, label=f"GT coverage @{float(tol) * 100:.0f} cm")
    axe.set_xticks(range(len(labels)))
    axe.set_xticklabels(labels, rotation=10)
    axe.set_ylabel("fraction of GT surface samples covered")
    axe.set_ylim(0.0, 1.0)
    axe.grid(alpha=0.3, axis="y")
    axe.legend(fontsize=8)
    axe.set_title("final GT surface coverage (offline evaluation only)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def build_candidate_figure(episode_dir: Path, out_path: Path) -> None:
    """Top view of the first decision round: feasible vs rejected candidates."""

    payload_path = episode_dir / "decisions" / "round_001.json"
    if not payload_path.exists():
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting optional
        return
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    pool = payload.get("candidate_pool") or {}
    candidates = pool.get("candidates") or []
    if not candidates:
        return
    selected = (payload.get("step") or {}).get("candidate_id")
    fig, axe = plt.subplots(figsize=(5.6, 4.4), dpi=160)
    for candidate in candidates:
        pose = candidate.get("camera_pose_world_optical")
        if not pose:
            continue
        x, y = float(pose[0][3]), float(pose[1][3])
        feasible = candidate.get("feasible")
        colour = "#2a9d8f" if feasible is True else ("#e76f51" if feasible is False else "#adb5bd")
        size = 46 if candidate.get("candidate_id") == selected else 18
        marker = "*" if candidate.get("candidate_id") == selected else "o"
        axe.scatter([x], [y], c=colour, s=size, marker=marker, edgecolors="none", alpha=0.85)
    axe.set_xlabel("world x [m]")
    axe.set_ylabel("world y [m]")
    axe.set_title(f"candidate poses, round 1 ({len(candidates)} candidates)")
    axe.grid(alpha=0.25)
    axe.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", action="append", required=True, help="episode directory")
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument("--gt-lift", type=float, default=DEFAULT_GT_LIFT_M)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs" / "m3_2_batch2" / "compare")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    report: dict[str, Any] = {"gt": str(args.gt), "gt_lift_m": args.gt_lift, "episodes": []}
    curves: dict[str, list[float]] = {}
    for raw in args.episode:
        episode = load_episode(Path(raw))
        rows = step_metrics(episode)
        summary = summarise(episode, rows)
        coverage = {"coverage": None}
        if episode["surface_path"] is not None:
            with np.load(episode["surface_path"]) as data:
                key = "surface_points" if "surface_points" in data else list(data.keys())[0]
                points = np.asarray(data[key], dtype=np.float64)
            coverage = gt_coverage(points, gt_path=args.gt, lift_m=args.gt_lift)
        summary["gt_coverage"] = coverage
        curves[str(summary["policy"])] = [float(step["completeness_score"] or 0.0) for step in rows]
        report["episodes"].append({"summary": summary, "steps": rows})
        print(
            f"{summary['policy']:>18}  steps={summary['steps_run']:>2}  "
            f"stop={summary['stop_code']:<22} GTcov={coverage.get('coverage')}  "
            f"surf={summary['final_map']['n_surface']}  fail={summary['motion_failure_rate']:.2f}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "compare_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    if not args.no_figures:
        build_figure(curves, args.out / "figures" / "completeness_curve.png")
        build_gt_coverage_figure(report, args.out / "figures" / "gt_coverage_compare.png")
        build_candidate_figure(Path(args.episode[0]), args.out / "figures" / "candidates_step1.png")
    print(f"wrote {args.out / 'compare_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
