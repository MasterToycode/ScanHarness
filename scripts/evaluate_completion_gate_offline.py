"""Evaluate the calibrated Completion Gate offline against GT-labelled steps.

Reads the CSV produced by ``scripts/evaluate_completion_calibration.py`` (one row
per recorded step, with ``label_complete`` derived from offline GT metrics) and
replays each row through the *real* :class:`agent_harness.completion_gate.CompletionGate`
in step order.  The gate only sees the same evidence fields a live episode would
have: no GT column is passed into the gate.

Outputs (under ``--out``):
- ``completion_gate_steps.csv``: per-step verdict + GT label.
- ``completion_gate_summary.json``: confusion counts, first firing step, and the
  count of premature STOP_COMPLETE decisions the gate denies.

Usage:
    python scripts/evaluate_completion_gate_offline.py \
        --csv runs/m4_vlm_scan/calibration/run_b6y8/completion_calibration_steps.csv \
        --gate configs/completion_gate_calibrated.json \
        --out runs/m4_vlm_scan/calibration/gate_eval
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from types import SimpleNamespace
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent_harness.completion_gate import CompletionGate, load_completion_gate  # noqa: E402

TRUE = {"true", "1", "yes"}


def _float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _truth(value: Any) -> bool:
    return str(value).strip().lower() in TRUE


def _metric(value: float | None) -> Any:
    if value is None:
        return {"value": None, "availability": "unavailable"}
    return {"value": value, "availability": "available"}


def _context(row: dict[str, Any], *, max_steps: int) -> SimpleNamespace:
    completeness = {
        "completeness_score": _metric(_float(row.get("completeness_score"))),
        "surface_voxel_count": _metric(_float(row.get("surface_count"))),
        "boundary_fraction": _metric(_float(row.get("boundary_fraction"))),
        "well_observed_patch_fraction": _metric(
            _float(row.get("well_observed_patch_fraction"))
        ),
        "direction_coverage": _metric(_float(row.get("direction_coverage"))),
        "patch_count": _metric(_float(row.get("patch_count"))),
    }
    exploration = {
        "undone_surface_fraction": _metric(_float(row.get("undone_surface_fraction"))),
        "unexplored_direction_fraction": _metric(
            _float(row.get("unexplored_direction_fraction"))
        ),
        "surface_frontier_voxels": _metric(_float(row.get("surface_frontier_voxels"))),
        "free_unknown_frontier_voxels": _metric(
            _float(row.get("free_unknown_frontier_voxels"))
        ),
    }
    reliability = {
        "reliability_score": _metric(_float(row.get("reliability_score"))),
        "unreliable_patch_fraction": _metric(
            _float(row.get("unreliable_patch_fraction"))
        ),
    }
    gain = _float(row.get("max_feasible_surface_gain"))
    proposals = (
        [SimpleNamespace(feasible=True, predicted_surface_gain=gain)]
        if gain is not None
        else []
    )
    return SimpleNamespace(
        decision_step=int(float(row["step"])),
        map_version=int(float(row["map_version"])),
        evidence={
            "completeness": SimpleNamespace(
                aggregates=completeness, unavailable_metrics=()
            ),
            "exploration": SimpleNamespace(
                aggregates=exploration, unavailable_metrics=()
            ),
            "reliability": SimpleNamespace(
                aggregates=reliability, unavailable_metrics=()
            ),
        },
        candidate_proposals=proposals,
    )


def _load_rows(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for item in reader:
                row = dict(item)
                row["_source"] = str(path)
                rows.append(row)
    if not rows:
        raise SystemExit("no calibration rows")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="append", type=pathlib.Path, required=True)
    parser.add_argument("--gate", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--max-steps", type=int, default=60)
    args = parser.parse_args()

    gate: CompletionGate = load_completion_gate(args.gate)
    rows = _load_rows([p.resolve() for p in args.csv])
    rows.sort(key=lambda r: (str(r["_source"]), int(float(r["map_version"]))))

    out_rows: list[dict[str, Any]] = []
    current_source: str | None = None
    current_gate: CompletionGate | None = None
    for row in rows:
        source = str(row["_source"])
        if source != current_source:
            current_source = source
            current_gate = CompletionGate(gate.config)
        assert current_gate is not None
        step = int(float(row["step"]))
        label = _truth(row.get("label_complete"))
        report = current_gate.evaluate(
            _context(row, max_steps=args.max_steps),
            remaining_steps=max(0, args.max_steps - step),
            feasible_candidate_count=int(_float(row.get("feasible_count")) or 0),
            best_candidate_gain=_float(row.get("max_feasible_total_gain")),
        )
        out_rows.append(
            {
                "source": pathlib.Path(source).name,
                "step": step,
                "map_version": int(float(row["map_version"])),
                "surface_count": _float(row.get("surface_count")),
                "completeness_score": _float(row.get("completeness_score")),
                "undone_surface_fraction": _float(row.get("undone_surface_fraction")),
                "label_complete": label,
                "gate_status": report.status,
                "gate_allowed": report.allowed,
                "growth_voxels": report.growth_voxels,
                "predicted_surface_fraction": report.predicted_surface_fraction,
                "blocking_conditions": " | ".join(report.blocking_conditions),
                "recall_2cm": _float(row.get("recall_2cm")),
                "recall_4cm": _float(row.get("recall_4cm")),
                "precision_2cm": _float(row.get("precision_2cm")),
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    step_csv = args.out / "completion_gate_steps.csv"
    with step_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    positives = [r for r in out_rows if r["label_complete"]]
    negatives = [r for r in out_rows if not r["label_complete"]]
    fired = [r for r in out_rows if r["gate_allowed"]]
    false_positives = [r for r in fired if not r["label_complete"]]
    false_negatives = [r for r in positives if not r["gate_allowed"]]
    summary = {
        "gate_version": gate.config.version,
        "calibration_source": gate.config.calibration_source,
        "rows": len(out_rows),
        "gt_complete_rows": len(positives),
        "gt_incomplete_rows": len(negatives),
        "gate_complete_rows": len(fired),
        "gate_false_positives": len(false_positives),
        "gate_false_negatives": len(false_negatives),
        "first_gt_complete_step": min((r["step"] for r in positives), default=None),
        "first_gate_complete_step": min((r["step"] for r in fired), default=None),
        "premature_stop_complete_denied": sum(
            1 for r in out_rows if not r["label_complete"] and not r["gate_allowed"]
        ),
        "false_positive_rows": [
            {"source": r["source"], "step": r["step"]} for r in false_positives
        ],
        "false_negative_rows": [
            {"source": r["source"], "step": r["step"]} for r in false_negatives[:20]
        ],
        "config": gate.config.as_dict(),
    }
    (args.out / "completion_gate_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not false_positives else 3


if __name__ == "__main__":
    raise SystemExit(main())
