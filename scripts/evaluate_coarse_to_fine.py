"""Offline Coarse-to-Fine experiment metrics (Isaac not required).

Reads one episode directory produced by ``scripts/run_m4_2_live_scan.py`` plus
its session snapshots, and writes:

* ``COARSE_TO_FINE_METRICS.csv``  -- per decision step metrics, including
  offline GT recall when ``--gt`` is supplied (GT is never read online);
* ``COARSE_TO_FINE_DECISION_TRACE.jsonl`` -- one row per decision attempt with
  the VLM intent and the completion-gate verdicts;
* ``COARSE_TO_FINE_SUMMARY.json`` -- stage/coverage/termination summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_step_cloud(path: Path) -> Any:
    import numpy as np

    with np.load(path) as data:
        return np.asarray(data["points"], dtype=np.float64)


def _step_number(name: str) -> int | None:
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else None


def _find_session(episode_dir: Path, session_root: Path | None) -> Path | None:
    candidates: list[Path] = []
    roots = [session_root] if session_root else []
    roots.append(episode_dir.parent / "sessions")
    for root in roots:
        if root is None or not root.exists():
            continue
        candidates.extend(root.rglob(f"{episode_dir.name}/snapshots"))
    if not candidates:
        for root in roots:
            if root is None:
                continue
            candidates.extend(root.rglob("snapshots"))
    if not candidates:
        return None
    return max((path.parent for path in candidates), key=lambda p: p.stat().st_mtime)


def _snapshot_meta(session_dir: Path | None) -> dict[int, dict[str, Any]]:
    if session_dir is None:
        return {}
    out: dict[int, dict[str, Any]] = {}
    for path in sorted((session_dir / "snapshots").glob("snap_*.json")):
        payload = _read_json(path)
        meta = dict(payload.get("metadata") or {})
        step = meta.get("decision_step")
        if step is not None:
            out[int(step)] = payload
    return out


def _region_stats(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    meta = dict(payload.get("metadata") or {})
    rows = [row for row in (meta.get("region_index") or []) if isinstance(row, dict)]
    observed = [row for row in rows if int(row.get("observed_surface_count", 0) or 0) > 0]
    supports = [
        float(row.get("fine_support_ratio", 0.0) or 0.0)
        for row in observed
        if row.get("fine_support_ratio") is not None
    ]
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[str(row.get("status", "?"))] = statuses.get(str(row.get("status", "?")), 0) + 1
    return {
        "region_count": len(rows),
        "observed_region_count": len(observed),
        "region_coverage": len(observed) / len(rows) if rows else None,
        "mean_fine_support_ratio": sum(supports) / len(supports) if supports else None,
        "region_status_counts": statuses,
        "coarse_model": meta.get("coarse_model") or {},
    }


def _metric(payload: dict[str, Any] | None, family: str, name: str) -> Any:
    if not payload:
        return None
    evidence = payload.get("reconstruction_evidence") or {}
    entry = (evidence.get(family) or {}).get(name)
    return entry.get("value") if isinstance(entry, dict) else None


def _gt_metrics(points: Any, evaluator: Any) -> dict[str, Any]:
    if evaluator is None or points is None or len(points) == 0:
        return {}
    result = evaluator(points)
    if not result:
        return {}
    recall = result.get("recall") or {}
    precision = result.get("precision") or {}
    chamfer = result.get("chamfer") or {}
    return {
        "recall_1cm": recall.get("0.01m"),
        "recall_2cm": recall.get("0.02m"),
        "recall_4cm": recall.get("0.04m"),
        "precision_2cm": precision.get("0.02m"),
        "chamfer_l1_m": chamfer.get("l1_m"),
    }


def _coarse_report_metrics(report: dict[str, Any] | None) -> dict[str, Any]:
    if not report:
        return {}
    for part in report.get("parts") or []:
        if part.get("name") == "structure":
            metrics = dict(part.get("metrics") or {})
            return {
                "coarse_captures": metrics.get("coarse_captures"),
                "coarse_ready": metrics.get("coarse_ready"),
                "azimuth_sectors_seen": metrics.get("azimuth_sectors_seen"),
                "region_coverage": metrics.get("region_coverage"),
                "observed_region_count": metrics.get("observed_region_count"),
                "unresolved_high_confidence": metrics.get("unresolved_high_confidence"),
            }
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--session-root", default=None)
    parser.add_argument("--gt", default=None)
    parser.add_argument("--gt-lift", type=float, default=0.45)
    parser.add_argument("--gt-samples", type=int, default=8000)
    args = parser.parse_args()

    episode_dir = Path(args.episode).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    loop = _read_json(episode_dir / "m4_2_loop.json")
    inner = dict(loop.get("loop") or {})
    steps_payload = list(loop.get("steps") or inner.get("steps") or [])
    session_dir = _find_session(
        episode_dir, Path(args.session_root).resolve() if args.session_root else None
    )
    snapshots = _snapshot_meta(session_dir)

    gt_evaluator = None
    if args.gt:
        from offline_eval.metrics import evaluate_cloud, load_gt_mesh, sample_gt_surface

        gt_mesh = load_gt_mesh(Path(args.gt), lift_m=float(args.gt_lift))
        gt_points, _sampling = sample_gt_surface(gt_mesh, count=int(args.gt_samples))

        def gt_evaluator(points):  # noqa: E306 - local closure
            return evaluate_cloud(
                points,
                mesh=gt_mesh,
                samples=gt_points,
                tolerances=(0.01, 0.02, 0.04),
            )

    coarse_reports = {
        int(row.get("step", -1)): row
        for row in (
            (loop.get("coarse_completion_gate") or {}).get("reports")
            or inner.get("coarse_completion_reports")
            or []
        )
    }
    calibrated_reports = {
        int(row.get("step", -1)): row
        for row in (
            (loop.get("completion_gate") or {}).get("reports")
            or inner.get("completion_reports")
            or []
        )
    }

    metrics_rows: list[dict[str, Any]] = []
    for record in steps_payload:
        step = int(record.get("step", -1))
        snapshot = snapshots.get(step)
        regions = _region_stats(snapshot)
        cloud_path = episode_dir / "clouds" / f"step_{step:03d}.npz"
        points = _load_step_cloud(cloud_path) if cloud_path.exists() else None
        gt = _gt_metrics(points, gt_evaluator)
        coarse = regions.get("coarse_model") or {}
        report_metrics = _coarse_report_metrics(coarse_reports.get(step))
        coarse_captures = coarse.get("coarse_captures")
        if coarse_captures is None:
            coarse_captures = report_metrics.get("coarse_captures")
        coarse_ready = coarse.get("ready")
        if coarse_ready is None:
            coarse_ready = report_metrics.get("coarse_ready")
        azimuth_sectors = coarse.get("azimuth_sectors_seen")
        if azimuth_sectors is None:
            azimuth_sectors = report_metrics.get("azimuth_sectors_seen")
        row = {
            "episode": loop.get("episode_id"),
            "policy": loop.get("policy"),
            "scan_stage": loop.get("scan_stage"),
            "step": step,
            "decision_id": record.get("decision_id"),
            "action": record.get("action"),
            "candidate_id": record.get("candidate_id"),
            "execution_status": record.get("execution_status"),
            "moved": record.get("moved"),
            "position_error_m": record.get("position_error_m"),
            "map_version": record.get("map_version_after"),
            "new_surface_voxels": record.get("new_surface_voxels"),
            "completeness_score": _metric(snapshot, "completeness", "completeness_score"),
            "undone_surface_fraction": _metric(snapshot, "exploration", "undone_surface_fraction"),
            "boundary_fraction": _metric(snapshot, "completeness", "boundary_fraction"),
            "well_observed_patch_fraction": _metric(
                snapshot, "completeness", "well_observed_patch_fraction"
            ),
            "surface_voxel_count": _metric(snapshot, "completeness", "surface_voxel_count"),
            "done_voxels": (snapshot or {}).get("target_map", {}).get("done_voxels"),
            "coarse_captures": coarse_captures,
            "coarse_ready": coarse_ready,
            "azimuth_sectors_seen": azimuth_sectors,
            "observed_region_count": regions.get("observed_region_count"),
            "region_coverage": regions.get("region_coverage"),
            "mean_fine_support_ratio": regions.get("mean_fine_support_ratio"),
            "gate_status": (coarse_reports.get(step) or {}).get("status"),
            "calibrated_gate_status": (calibrated_reports.get(step) or {}).get("status"),
            **gt,
        }
        metrics_rows.append(row)

    with (out_dir / "COARSE_TO_FINE_METRICS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics_rows[0].keys()) if metrics_rows else [])
        if metrics_rows:
            writer.writeheader()
            writer.writerows(metrics_rows)

    trace_rows: list[dict[str, Any]] = []
    for record in steps_payload:
        step = int(record.get("step", -1))
        snapshot = snapshots.get(step) or {}
        meta = dict(snapshot.get("metadata") or {})
        regions = _region_stats(snapshot)
        base = {
            "episode": loop.get("episode_id"),
            "scan_stage": loop.get("scan_stage"),
            "step": step,
            "snapshot_id": meta.get("snapshot_id"),
            "decision_id": record.get("decision_id"),
            "action": record.get("action"),
            "candidate_id": record.get("candidate_id"),
            "execution_status": record.get("execution_status"),
            "gate_status": (coarse_reports.get(step) or {}).get("status"),
            "calibrated_gate_status": (calibrated_reports.get(step) or {}).get("status"),
            "region_coverage": regions.get("region_coverage"),
        }
        attempts = sorted((episode_dir / "vlm" / f"step_{step:03d}").glob("attempt_*"))
        if not attempts:
            trace_rows.append(base | {"vlm": None})
        for attempt in attempts:
            row = dict(base)
            intent_path = attempt / "global_intent.json"
            decision_path = attempt / "decision.json"
            if intent_path.exists():
                row["global_intent"] = _read_json(intent_path)
            if decision_path.exists():
                row["decision"] = _read_json(decision_path)
            trace_rows.append(row)

    with (out_dir / "COARSE_TO_FINE_DECISION_TRACE.jsonl").open("w", encoding="utf-8") as handle:
        for row in trace_rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    complete_rows = [row for row in metrics_rows if row.get("recall_2cm") is not None]
    summary = {
        "episode": loop.get("episode_id"),
        "policy": loop.get("policy"),
        "scan_stage": loop.get("scan_stage"),
        "termination": loop.get("termination"),
        "steps": len(steps_payload),
        "vlm_calls": (loop.get("vlm") or {}).get("calls"),
        "coarse_decisions": loop.get("coarse_decisions"),
        "first_step_gt_recall_2cm": complete_rows[0]["recall_2cm"] if complete_rows else None,
        "last_step_gt_recall_2cm": complete_rows[-1]["recall_2cm"] if complete_rows else None,
        "best_step_gt_recall_2cm": max((row["recall_2cm"] for row in complete_rows), default=None),
        "last_completeness": metrics_rows[-1]["completeness_score"] if metrics_rows else None,
        "last_region_coverage": metrics_rows[-1]["region_coverage"] if metrics_rows else None,
        "coarse_reports": list(coarse_reports.values()),
        "calibrated_reports": list(calibrated_reports.values()),
        "session_dir": str(session_dir) if session_dir else None,
    }
    (out_dir / "COARSE_TO_FINE_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
