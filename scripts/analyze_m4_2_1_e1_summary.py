"""Summarise E1 per-frame rows: group medians and standoff/incidence effects.

Reads ``runs/m4_2_1/e1_memory/e1_frames.csv`` (produced by
``analyze_m4_2_1_e1.py --source memory``) and writes a compact JSON summary.  It
filters out frames where the aircraft occupies almost no pixels (bootstrap or
cached frames), which otherwise pollute the medians.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
MIN_TARGET_RATIO = 0.03


def _f(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value in (None, "", "None"):
        return None
    return float(value)


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="runs/m4_2_1/e1_memory/e1_frames.csv")
    parser.add_argument("--out", default="runs/m4_2_1/e1_memory/e1_effects.json")
    parser.add_argument("--min-target-ratio", type=float, default=MIN_TARGET_RATIO)
    args = parser.parse_args()

    path = ROOT / args.csv
    rows = []
    for row in csv.DictReader(path.open(encoding="utf-8")):
        ratio = _f(row, "target_pixel_ratio") or 0.0
        if ratio < args.min_target_ratio:
            continue
        acc = _f(row, "accuracy_median_m")
        resid = _f(row, "residual_abs_p50_m")
        standoff = _f(row, "standoff_m")
        incidence = _f(row, "incidence_p50_deg")
        if acc is None:
            continue
        rows.append(
            {
                "group": row["group"],
                "frame": row["frame"],
                "target_ratio": ratio,
                "accuracy": acc,
                "residual": resid,
                "standoff": standoff,
                "incidence": incidence,
            }
        )

    by_group: dict = {}
    for row in rows:
        bucket = by_group.setdefault(row["group"], {"acc": [], "resid": [], "standoff": [], "incidence": []})
        bucket["acc"].append(row["accuracy"])
        if row["residual"] is not None:
            bucket["resid"].append(row["residual"])
        if row["standoff"] is not None:
            bucket["standoff"].append(row["standoff"])
        if row["incidence"] is not None:
            bucket["incidence"].append(row["incidence"])
    summary = {
        "frames_used": len(rows),
        "min_target_ratio": args.min_target_ratio,
        "by_group": {
            group: {
                "frames": len(bucket["acc"]),
                "accuracy_median_m": _stats(bucket["acc"])["median"],
                "accuracy_p90_of_frames_m": _stats(bucket["acc"])["p90"],
                "residual_p50_median_m": _stats(bucket["resid"])["median"],
                "standoff_median_m": _stats(bucket["standoff"])["median"],
                "incidence_median_deg": _stats(bucket["incidence"])["median"],
            }
            for group, bucket in sorted(by_group.items())
        },
        "by_standoff": [],
        "correlations": {},
    }

    edges = [0.0, 0.30, 0.40, 0.50, 0.55, 0.60, 0.75, 1.20]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r in rows if r["standoff"] is not None and lo <= r["standoff"] < hi]
        if not sel:
            continue
        summary["by_standoff"].append(
            {
                "bin_m": [lo, hi],
                "frames": len(sel),
                "accuracy_median_m": _stats([r["accuracy"] for r in sel])["median"],
                "residual_p50_median_m": _stats(
                    [r["residual"] for r in sel if r["residual"] is not None]
                )["median"],
            }
        )

    with_standoff = [r for r in rows if r["standoff"] is not None and r["residual"] is not None]
    if len(with_standoff) >= 8:
        from scipy import stats

        x = np.asarray([r["standoff"] for r in with_standoff])
        y = np.asarray([r["residual"] for r in with_standoff])
        summary["correlations"]["standoff_vs_residual_spearman"] = round(
            float(stats.spearmanr(x, y).statistic), 4
        )
        a = np.asarray([r["accuracy"] for r in with_standoff])
        summary["correlations"]["standoff_vs_accuracy_spearman"] = round(
            float(stats.spearmanr(x, a).statistic), 4
        )

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
