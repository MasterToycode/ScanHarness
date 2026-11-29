"""Fit the M5 Completion Gate thresholds from offline GT calibration rows.

The calibration CSV is produced by ``scripts/evaluate_completion_calibration.py``
from a recorded episode: every row carries the run-time evidence the gate can
see plus an offline GT label (``label_complete``).  The fit enforces:

1. zero false positives on the calibration set - no row whose GT recall is below
   the reconstruction target may be classified COMPLETE;
2. among the configs that satisfy (1), the earliest step at which a true
   positive fires wins;
3. ties are broken toward the stricter thresholds (more conservative).

GT is read here and only here; the gate itself never sees GT.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "runs" / "m4_vlm_scan" / "calibration"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "completion_gate_calibrated.json"

REQUIRED_COLUMNS = (
    "step",
    "map_version",
    "surface_count",
    "completeness_score",
    "undone_surface_fraction",
    "max_feasible_surface_gain",
    "label_complete",
)

# Conservative grid.  Values outside these ranges had no support in the
# calibration episodes; widening them without more data would be fabrication.
GRID_COMPLETENESS = tuple(round(0.55 + 0.02 * i, 2) for i in range(11))
GRID_UNDONE = tuple(round(0.15 + 0.03 * i, 2) for i in range(11))
GRID_BOUNDARY = (None, 0.20, 0.25, 0.30, 0.35)
GRID_WELL = (None, 0.15, 0.25, 0.35, 0.45, 0.55)
GRID_WINDOW = (2, 3, 4)
GRID_GROWTH = (0.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0)
GRID_MIN_STEPS = (6, 7, 8, 9, 10, 12)
GRID_GAIN = (None, 0.05, 0.10, 0.20)


def _float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def load_rows(paths: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = sorted(set(REQUIRED_COLUMNS) - set(reader.fieldnames or ()))
            if missing:
                raise SystemExit(f"{path}: missing columns {missing}")
            for item in reader:
                item = dict(item)
                item["_source"] = str(path)
                rows.append(item)
    if not rows:
        raise SystemExit("no calibration rows")
    return rows


def build_arrays(rows: list[dict[str, object]]) -> dict[str, np.ndarray]:
    step = np.array([int(float(r["step"])) for r in rows], dtype=np.int64)
    map_version = np.array([int(float(r["map_version"])) for r in rows], dtype=np.int64)
    surface = np.array([_float(r["surface_count"]) or 0.0 for r in rows], dtype=np.float64)
    comp = np.array([_float(r["completeness_score"]) for r in rows], dtype=np.float64)
    undone = np.array([_float(r["undone_surface_fraction"]) for r in rows], dtype=np.float64)
    boundary = np.array([_float(r["boundary_fraction"]) for r in rows], dtype=np.float64)
    well = np.array([_float(r["well_observed_patch_fraction"]) for r in rows], dtype=np.float64)
    gain = np.array(
        [_float(r["max_feasible_surface_gain"]) for r in rows], dtype=np.float64
    )
    label = np.array(
        [str(r["label_complete"]).strip().lower() in ("true", "1", "yes") for r in rows],
        dtype=bool,
    )
    remaining = surface * undone
    fraction = np.where(
        np.isfinite(gain) & np.isfinite(remaining) & (remaining > 0),
        gain / np.maximum(remaining, 1e-9),
        np.nan,
    )

    # Per-row growth for every window.  Rows are grouped by source episode and
    # ordered by map_version; a missing history slot is NaN (never "0 growth").
    growth = {}
    for window in GRID_WINDOW:
        values = np.full(len(rows), np.nan, dtype=np.float64)
        for source in {str(r["_source"]) for r in rows}:
            idx = [
                i
                for i, r in enumerate(rows)
                if str(r["_source"]) == source
            ]
            idx.sort(key=lambda i: (map_version[i], step[i]))
            for pos, index in enumerate(idx):
                if pos < window:
                    continue
                previous = idx[pos - window]
                values[index] = surface[index] - surface[previous]
        growth[window] = values

    return {
        "step": step,
        "map_version": map_version,
        "surface": surface,
        "completeness": comp,
        "undone": undone,
        "boundary": boundary,
        "well": well,
        "fraction": fraction,
        "label": label,
        "growth": growth,  # type: ignore[dict-item]
    }


def static_mask(
    arrays: dict[str, np.ndarray],
    *,
    completeness_min: float,
    undone_max: float,
    boundary_max: float | None,
    well_min: float | None,
) -> np.ndarray:
    comp = arrays["completeness"]
    undone = arrays["undone"]
    mask = np.isfinite(comp) & (comp >= completeness_min) & np.isfinite(undone) & (
        undone <= undone_max
    )
    if boundary_max is not None:
        boundary = arrays["boundary"]
        mask &= np.isfinite(boundary) & (boundary <= boundary_max)
    if well_min is not None:
        well = arrays["well"]
        mask &= np.isfinite(well) & (well >= well_min)
    return mask


def full_mask(
    arrays: dict[str, np.ndarray],
    static: np.ndarray,
    *,
    window: int,
    growth_max: float,
    min_steps: int,
    gain_fraction: float | None,
) -> np.ndarray:
    growth = arrays["growth"][window]
    mask = static & (arrays["step"] >= min_steps) & np.isfinite(growth) & (
        growth <= growth_max
    )
    if gain_fraction is not None:
        fraction = arrays["fraction"]
        mask &= np.isfinite(fraction) & (fraction <= gain_fraction)
    return mask


def fit(
    arrays: dict[str, np.ndarray],
    *,
    min_true_positives: int = 1,
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
    label = arrays["label"]
    n_rows = int(label.shape[0])
    negatives = int((~label).sum())
    positives = int(label.sum())
    candidates: list[dict[str, object]] = []

    for completeness_min, undone_max, boundary_max, well_min in itertools.product(
        GRID_COMPLETENESS, GRID_UNDONE, GRID_BOUNDARY, GRID_WELL
    ):
        static = static_mask(
            arrays,
            completeness_min=completeness_min,
            undone_max=undone_max,
            boundary_max=boundary_max,
            well_min=well_min,
        )
        # Cheap prune: a config whose static tests already accept a negative row
        # can never be safe, and no later condition can remove it.
        if bool((static & ~label).any()):
            continue
        if int((static & label).sum()) < min_true_positives:
            continue
        for window in GRID_WINDOW:
            for growth_max in GRID_GROWTH:
                no_growth_hit = static & np.isfinite(arrays["growth"][window]) & (
                    arrays["growth"][window] <= growth_max
                )
                if bool((no_growth_hit & ~label).any()):
                    continue
                if int((no_growth_hit & label).sum()) < min_true_positives:
                    continue
                eligible_steps = sorted(
                    int(arrays["step"][i])
                    for i in np.nonzero(no_growth_hit & label)[0]
                )
                for min_steps in GRID_MIN_STEPS:
                    if eligible_steps and eligible_steps[0] < min_steps:
                        continue
                    step_mask = no_growth_hit & (arrays["step"] >= min_steps)
                    if bool((step_mask & ~label).any()):
                        continue
                    if int((step_mask & label).sum()) < min_true_positives:
                        continue
                    for gain_fraction in GRID_GAIN:
                        mask = step_mask
                        if gain_fraction is not None:
                            fraction = arrays["fraction"]
                            mask = mask & np.isfinite(fraction) & (
                                fraction <= gain_fraction
                            )
                        if bool((mask & ~label).any()):
                            continue
                        hits = mask & label
                        if int(hits.sum()) < min_true_positives:
                            continue
                        first_hit = int(min(int(arrays["step"][i]) for i in np.nonzero(hits)[0]))
                        candidates.append(
                            {
                                "completeness_min": float(completeness_min),
                                "undone_surface_max": float(undone_max),
                                "boundary_max": boundary_max,
                                "well_observed_min": well_min,
                                "growth_window": int(window),
                                "growth_max_voxels": float(growth_max),
                                "min_decision_steps": int(min_steps),
                                "max_surface_gain_fraction": gain_fraction,
                                "reliability_min": None,
                                "first_hit_step": first_hit,
                                "true_positives": int(hits.sum()),
                                "calibration_rows": n_rows,
                                "calibration_false_positives": 0,
                                "calibration_rows_label_complete": positives,
                                "calibration_rows_label_incomplete": negatives,
                            }
                        )

    if not candidates:
        return None, []

    # Earliest firing on GT-complete states wins; ties prefer a gate that uses
    # more evidence (candidate gain and patch quality) and stricter thresholds.
    def rank(item: dict[str, object]) -> tuple:
        return (
            int(item["first_hit_step"]),
            -float(item["completeness_min"]),
            float(item["undone_surface_max"]),
            float(item["growth_max_voxels"]),
            -int(item["min_decision_steps"]),
            0 if item["max_surface_gain_fraction"] is not None else 1,
            0 if item["well_observed_min"] is not None else 1,
            0 if item["boundary_max"] is not None else 1,
            -1.0
            if item["max_surface_gain_fraction"] is None
            else float(item["max_surface_gain_fraction"]),
            -1.0
            if item["well_observed_min"] is None
            else -float(item["well_observed_min"]),
            1.0 if item["boundary_max"] is None else float(item["boundary_max"]),
        )

    candidates.sort(key=rank)
    return candidates[0], candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config-out", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--min-true-positives", type=int, default=1)
    args = parser.parse_args()

    rows = load_rows([path.resolve() for path in args.csv])
    arrays = build_arrays(rows)
    best, candidates = fit(arrays, min_true_positives=max(1, args.min_true_positives))

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "rows": len(rows),
        "label_complete": int(arrays["label"].sum()),
        "label_incomplete": int((~arrays["label"]).sum()),
        "candidate_configs": len(candidates),
        "best": best,
        "top": candidates[:20],
        "sources": sorted({str(r["_source"]) for r in rows}),
    }
    (args.out / "completion_gate_fit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if best is None:
        print(
            "NO CALIBRATED CONFIG: no zero-false-positive configuration fires on a "
            "GT-complete row.  Do not invent thresholds; extend the calibration "
            "episode until it reaches the reconstruction target.",
            flush=True,
        )
        return 2

    config = {
        "version": "m5.completion_gate.1",
        "completeness_min": best["completeness_min"],
        "undone_surface_max": best["undone_surface_max"],
        "boundary_max": best["boundary_max"],
        "well_observed_min": best["well_observed_min"],
        "growth_window": best["growth_window"],
        "growth_max_voxels": best["growth_max_voxels"],
        "min_decision_steps": best["min_decision_steps"],
        "max_surface_gain_fraction": best["max_surface_gain_fraction"],
        "reliability_min": None,
        "max_recent_failures": 2,
        "recent_failure_window": 5,
        "calibration_source": (
            "offline GT calibration on "
            + ", ".join(sorted({Path(str(r["_source"])).name for r in rows}))
        ),
        "calibration_rows": len(rows),
        "calibration_false_positives": 0,
    }
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"config": config, "first_hit_step": best["first_hit_step"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
