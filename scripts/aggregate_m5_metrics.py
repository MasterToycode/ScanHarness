"""Aggregate M5 object metrics and per-step traces (offline, no Isaac)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_pairs(values: list[str]) -> list[tuple[str, Path, Path]]:
    pairs = []
    for value in values:
        object_name, episode, evaluation = value.split("=", 2)
        pairs.append((object_name, Path(episode), Path(evaluation)))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        help="object=<episode dir>=<evaluation dir>",
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict] = []
    trace_rows: list[dict] = []

    for object_name, episode_dir, eval_dir in _parse_pairs(args.pair):
        loop_path = episode_dir / "m4_2_loop.json"
        loop = json.loads(loop_path.read_text(encoding="utf-8")) if loop_path.exists() else {}
        v2 = (loop.get("loop") or {}).get("completion_v2_reports") or []
        v2_last = v2[-1] if v2 else {}
        gt_path = eval_dir / "GT_RECONSTRUCTION_METRICS.csv"
        if gt_path.exists():
            for row in _read_csv(gt_path):
                metric_rows.append(
                    {
                        "object": object_name,
                        "episode": row.get("episode", episode_dir.name),
                        "policy": row.get("policy", ""),
                        "decision_steps": row.get("decision_steps", ""),
                        "point_count": row.get("point_count", ""),
                        "recall_1cm": row.get("recall_1cm", ""),
                        "recall_2cm": row.get("recall_2cm", ""),
                        "recall_4cm": row.get("recall_4cm", ""),
                        "precision_2cm": row.get("precision_2cm", ""),
                        "chamfer_l1_m": row.get("chamfer_l1_m", ""),
                        "recon_to_gt_median_m": row.get("recon_to_gt_median_m", ""),
                        "termination_code": row.get("termination_code", ""),
                        "completion_v2_status": v2_last.get("status", ""),
                        "completion_v2_summary": v2_last.get("summary", ""),
                        "completion_v2_reasons": "|".join(v2_last.get("reasons") or ()),
                    }
                )
        action_path = eval_dir / "COVERAGE_VS_ACTION.csv"
        if action_path.exists():
            v2_by_step = {
                int(report.get("decision_step", report.get("step", -1))): report
                for report in v2
            }
            for row in _read_csv(action_path):
                enriched = dict(row)
                enriched["object"] = object_name
                enriched["episode"] = episode_dir.name
                step = int(row.get("step", -1))
                decision_path = episode_dir / "decisions" / f"decision_{step + 1:04d}_step{step:03d}.json"
                if decision_path.exists():
                    decision = json.loads(decision_path.read_text(encoding="utf-8"))
                    payload = decision.get("decision") or {}
                    enriched["target_region_ids"] = "|".join(payload.get("target_region_ids") or ())
                    enriched["target_patch_ids"] = "|".join(payload.get("target_patch_ids") or ())
                    enriched["based_on_map_version"] = payload.get("based_on_map_version", "")
                report = v2_by_step.get(step) or {}
                enriched["completion_v2_status"] = report.get("status", "")
                enriched["completion_v2_reasons"] = "|".join(report.get("reasons") or ())
                trace_rows.append(enriched)

    metric_fields = list(metric_rows[0].keys()) if metric_rows else []
    with (out_dir / "M5_OBJECT_METRICS.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metric_fields)
        writer.writeheader()
        writer.writerows(metric_rows)

    with (out_dir / "M5_EPISODE_TRACE.jsonl").open("w", encoding="utf-8") as handle:
        for row in trace_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "metrics_rows": len(metric_rows),
                "trace_rows": len(trace_rows),
                "out_dir": str(out_dir),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
