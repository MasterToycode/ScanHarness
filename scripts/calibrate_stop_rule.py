"""Offline calibration of the M5 CompletionGateV2 stop rule.

Reads recorded episodes only (snapshots + a GT-recall curve where one exists);
never starts Isaac, never calls an API, never writes into a run directory.  The
single write is the calibration JSON (and, with ``--doc``, a generated Markdown
table).  The curated narrative lives in
``docs/M5_STOP_RULE_CALIBRATION_20261130.md`` and is not overwritten by ``--doc``.

What is calibrated
------------------
1. ``best_gain_relative_fraction`` -- the relative best-gain stop.  The absolute
   ``max_best_gain`` compared a prediction that over-shoots 5-250x, so it never
   fired; the relative rule compares the current best calibrated feasible gain
   with the same run's opening baseline.  The valid band is derived from the
   recorded GT-recall curves: every candidate ``rel`` is accepted only if each
   aircraft episode's first stop keeps at least 99% of its final recall.
2. ``no_progress_fraction`` / ``no_progress_window`` / frontier band -- the
   scanner-yield stop.  Epsilon is a fraction of each run's own opening median
   new-surface voxels (dimensional only through the run itself), so no absolute
   voxel count has to be named.  Grid search keeps the same 99%-recall floor.

The replay at the end instantiates the *real* gate with the shipped config file
and walks every snapshot in order, so the table is what the gate would have
returned, not a re-implementation.

Usage:
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\calibrate_stop_rule.py
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\calibrate_stop_rule.py --doc
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_harness.completion_gate_v2 import (  # noqa: E402
    CompletionGateV2,
    CompletionGateV2Config,
    _candidate_stats,
    _family_value,
    _first,
    _frontier_value,
    _latest_new_surface,
    _mapping,
    _number,
    _region_stats,
    evaluate_from_snapshot,
    load_completion_gate_v2,
)

DEFAULT_OUT = ROOT / "runs" / "m5_v2" / "_logs" / "stop_rule_calibration.json"
DEFAULT_DOC = ROOT / "docs" / "M5_STOP_RULE_CALIBRATION_20261130.auto.md"
SCORES = ROOT / "runs" / "m5_v2" / "_logs"


@dataclass(frozen=True)
class Run:
    tag: str
    path: Path
    object_id: str
    scores: Path | None
    group: str  # "aircraft_full" | "cross_object" | "supplementary"
    note: str = ""


RUNS: tuple[Run, ...] = (
    Run(
        "H_deepseek_aircraft_full_smoke2",
        ROOT / "runs" / "m5_v2" / "m5_H_deepseek_aircraft_full_p0_smoke2_20261129_200508",
        "aircraft_full",
        SCORES / "H_deepseek_smoke2_scores.json",
        "aircraft_full",
        "STOP_BUDGET, 58 snapshots, no gate stop",
    ),
    Run(
        "H_gpt6_aircraft_full_gate1",
        ROOT / "runs" / "m5_v2" / "m5_H_gpt6_aircraft_full_p0_gate1_20261129_222919",
        "aircraft_full",
        SCORES / "H_gpt6_gate1_scores.json",
        "aircraft_full",
        "STOP_QUOTA, 43 snapshots",
    ),
    Run(
        "H_gpt61sol_aircraft_full_gate1b",
        ROOT / "runs" / "m5_v2" / "m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603",
        "aircraft_full",
        SCORES / "H_gpt61sol_cloud_scores.json",
        "aircraft_full",
        "STOP_QUOTA, 126 snapshots",
    ),
    Run(
        "H_deepseek_aircraft_s3_r2",
        ROOT / "runs" / "m4_2" / "m5_H_deepseek_aircraft_s3_p0_r2_20261128_025931",
        "aircraft_s3",
        SCORES / "offline_s3_scores.json",
        "cross_object",
        "STOP_NO_FEASIBLE_VIEW, 46 snapshots, old code",
    ),
    Run(
        "H_deepseek_mug_r2",
        ROOT / "runs" / "m4_2" / "m5_H_deepseek_mug_p0_r2_20261127_233400",
        "mug",
        SCORES / "offline_mug_scores.json",
        "cross_object",
        "STOP_UNCERTAIN, 53 snapshots, old code, no calibration_factor",
    ),
    Run(
        "H_gpt6_chair_r2_named",
        ROOT / "runs" / "m4_2" / "m5_H_gpt6_chair_p0_r2_20261127_233043",
        "chair",
        None,
        "cross_object",
        "ONLY 4 snapshots, no m4_2_loop.json: insufficient coverage",
    ),
    Run(
        "H_deepseek_chair_gfix2",
        ROOT / "runs" / "m4_2" / "m5_H_deepseek_chair_p0_gfix2_20261128_181435",
        "chair",
        SCORES / "offline_chair_scores.json",
        "supplementary",
        "complete same-object run, 75 snapshots",
    ),
    Run(
        "H_deepseek_chair_r2",
        ROOT / "runs" / "m4_2" / "m5_H_deepseek_chair_p0_r2_20261128_010627",
        "chair",
        SCORES / "offline_chair_r2_scores.json",
        "supplementary",
        "STOP_UNCERTAIN (policy validator), 62 snapshots; disclosed as below 99%",
    ),
)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
_SNAPSHOT_CACHE: dict[str, list[tuple[int, dict[str, Any]]]] = {}


def load_snapshots(run: Run) -> list[tuple[int, dict[str, Any]]]:
    cached = _SNAPSHOT_CACHE.get(run.tag)
    if cached is not None:
        return cached
    pattern = run.path / "session" / "scan_session" / "*" / "*" / "snapshots" / "snap_*.json"
    by_step: dict[int, dict[str, Any]] = {}
    for text in sorted(glob.glob(str(pattern))):
        payload = json.loads(Path(text).read_text(encoding="utf-8"))
        metadata = _mapping(payload.get("metadata"))
        step = _number(metadata.get("decision_step"))
        if step is None:
            continue
        by_step.setdefault(int(step), payload)
    rows = sorted(by_step.items())
    _SNAPSHOT_CACHE[run.tag] = rows
    return rows


def drop_snapshots(run: Run) -> None:
    """Free one run's payloads; sensitivity sweeps hold one episode at a time."""

    _SNAPSHOT_CACHE.pop(run.tag, None)


def load_curve(path: Path | None) -> list[tuple[int, float]] | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else data
    points = [
        (int(row["step"]), float(row["recall_2cm"]))
        for row in rows or ()
        if isinstance(row, dict) and _number(row.get("recall_2cm")) is not None
    ]
    return sorted(points) or None


def recall_at(points: list[tuple[int, float]] | None, step: int | None) -> float | None:
    if not points or step is None:
        return None
    if step <= points[0][0]:
        return points[0][1]
    if step >= points[-1][0]:
        return points[-1][1]
    for (s0, r0), (s1, r1) in zip(points, points[1:]):
        if s0 <= step <= s1:
            if s1 == s0:
                return max(r0, r1)
            return r0 + (r1 - r0) * (step - s0) / (s1 - s0)
    return points[-1][1]


def first_baseline(values: list[float | None], window: int = 3) -> float | None:
    seen: list[float] = []
    for value in values:
        if value is None:
            continue
        seen.append(float(value))
        if len(seen) >= window:
            break
    return max(seen) if seen else None


def opening_median(values: list[float | None], window: int = 3) -> float | None:
    seen: list[float] = []
    for value in values:
        if value is None:
            continue
        seen.append(float(value))
        if len(seen) >= window:
            break
    return statistics.median(seen) if seen else None


def frontier_shrink(frontiers: list[float | None], step: int, window: int) -> float | None:
    """(frontier at step-window - frontier now) / frontier at step-window."""

    now = frontiers[step] if 0 <= step < len(frontiers) else None
    if now is None:
        return None
    past = None
    for index in range(step - int(window), -1, -1):
        if frontiers[index] is not None:
            past = frontiers[index]
            break
    if past is None or past <= 0.0:
        return None
    return (past - now) / past


def high_value_count(payload: dict[str, Any], cfg: CompletionGateV2Config) -> float | None:
    """Mirror the adapter's reachability-aware high-value choice."""

    metadata = _mapping(payload.get("metadata"))
    _, high_all, high_reach, _, reachable_known = _region_stats(metadata, cfg)
    metadata_high = _number(metadata.get("high_value_unobserved_count"))
    flag = metadata.get("high_value_unobserved_reachable_only")
    if isinstance(flag, bool) and flag:
        return _first(metadata_high, high_reach)
    if reachable_known:
        return _first(high_reach, metadata_high)
    return _first(metadata_high, high_all)


def extract(run: Run, cfg: CompletionGateV2Config) -> dict[str, Any]:
    snapshots = load_snapshots(run)
    curve = load_curve(run.scores)
    steps: list[int] = []
    best: list[float | None] = []
    feasible: list[float | None] = []
    frontier: list[float | None] = []
    new_surface: list[float | None] = []
    surface: list[float | None] = []
    high_value: list[float | None] = []
    undone: list[float | None] = []
    for step, payload in snapshots:
        evidence = _mapping(payload.get("reconstruction_evidence"))
        target = _mapping(payload.get("target_map"))
        feas, gain = _candidate_stats(payload)
        steps.append(step)
        feasible.append(feas)
        best.append(gain)
        frontier.append(_frontier_value(payload))
        new_surface.append(_latest_new_surface(payload))
        surface.append(_first(
            _family_value(evidence, "completeness", "surface_voxel_count"),
            _family_value(evidence, "exploration", "surface_voxels"),
            target.get("surface_voxels")))
        high_value.append(high_value_count(payload, cfg))
        undone.append(_family_value(evidence, "exploration", "undone_surface_fraction"))
    index_of = {step: index for index, step in enumerate(steps)}
    return {
        "run": run, "steps": steps, "index_of": index_of, "curve": curve,
        "best": best, "feasible": feasible, "frontier": frontier,
        "new": new_surface, "surface": surface, "high_value": high_value,
        "undone": undone,
        "first_gain": first_baseline(best, cfg.best_gain_baseline_window),
        "epsilon": (
            None if opening_median(new_surface, cfg.no_progress_initial_window) is None
            else float(cfg.no_progress_fraction) * opening_median(
                new_surface, cfg.no_progress_initial_window)),
    }


# --------------------------------------------------------------------------- #
# rule simulation (constants only; the real gate replay is authoritative)
# --------------------------------------------------------------------------- #
def gain_stop_step(data: dict[str, Any], rel: float, cfg: CompletionGateV2Config) -> int | None:
    first = data["first_gain"]
    for index, step in enumerate(data["steps"]):
        best = data["best"][index]
        if best is None or first is None or first <= 0.0:
            continue
        if data["surface"][index] is None or data["surface"][index] < cfg.min_surface_voxels:
            continue
        if data["feasible"][index] is None or data["feasible"][index] <= 0.0:
            continue
        if data["high_value"][index] is None or (
                data["high_value"][index] > cfg.max_high_value_unobserved):
            continue
        ok = best <= rel * first or best <= cfg.max_best_gain
        if not ok:
            continue
        shrink = frontier_shrink(data["frontier"], index, cfg.growth_window_steps)
        if shrink is None or shrink > cfg.max_frontier_shrink_fraction:
            continue
        return step
    return None


def no_progress_stop_step(data: dict[str, Any], fraction: float, window: int,
                          cfg: CompletionGateV2Config) -> int | None:
    opening = opening_median(data["new"], cfg.no_progress_initial_window)
    if opening is None:
        return None
    epsilon = fraction * opening
    streak = 0
    for index, step in enumerate(data["steps"]):
        value = data["new"][index]
        if value is not None and value < epsilon:
            streak += 1
        else:
            streak = 0
        if streak < window or step < cfg.min_decision_steps:
            continue
        if data["surface"][index] is None or data["surface"][index] < cfg.min_surface_voxels:
            continue
        if data["feasible"][index] is None or data["feasible"][index] <= 0.0:
            continue
        shrink = frontier_shrink(data["frontier"], index, window)
        if shrink is None or shrink > cfg.max_frontier_shrink_fraction:
            continue
        return step
    return None


def retention(data: dict[str, Any], step: int | None) -> float | None:
    if step is None or not data["curve"]:
        return None
    final = data["curve"][-1][1]
    stop = recall_at(data["curve"], step)
    if not final or stop is None:
        return None
    return stop / final


# --------------------------------------------------------------------------- #
# calibration sweeps
# --------------------------------------------------------------------------- #
def sweep_relative(datasets: list[dict[str, Any]],
                   cfg: CompletionGateV2Config) -> dict[str, Any]:
    aircraft = [data for data in datasets if data["run"].group == "aircraft_full"]
    # A gain rule only ever stops a run whose gain curve collapses; smoke2's
    # tail gain stays >=211 at every step, so no rel in the swept range can
    # stop it -- it is the no-progress rule's job.  Such runs are excluded from
    # the *gain* band, not silently counted as failures.
    reachable = [data for data in aircraft
                 if gain_stop_step(data, 0.120, cfg) is not None]
    unreachable = [data["run"].tag for data in aircraft if data not in reachable]
    rows: list[dict[str, Any]] = []
    for milli in range(40, 121):  # 0.040 .. 0.120
        rel = milli / 1000.0
        stops = [gain_stop_step(data, rel, cfg) for data in aircraft]
        rets = [retention(data, step) for data, step in zip(aircraft, stops)]
        valid = bool(reachable) and all(
            ret is not None and ret >= 0.99
            for data, ret in zip(aircraft, rets) if data in reachable)
        rows.append({
            "rel": rel,
            "stops": {data["run"].tag: step for data, step in zip(aircraft, stops)},
            "retentions": {
                data["run"].tag: (None if ret is None else round(ret, 5))
                for data, ret in zip(aircraft, rets)},
            "valid": valid,
        })
    valid_rels = [row["rel"] for row in rows if row["valid"]]
    chosen = None
    if valid_rels:
        # Midpoint of the widest contiguous valid band.
        bands: list[list[float]] = []
        for rel in valid_rels:
            if bands and abs(rel - bands[-1][-1] - 0.001) < 1e-9:
                bands[-1].append(rel)
            else:
                bands.append([rel])
        widest = max(bands, key=len)
        chosen = round(0.5 * (widest[0] + widest[-1]), 4)
    return {"rows": rows, "valid_band": [valid_rels[0], valid_rels[-1]] if valid_rels else None,
            "gain_unreachable": unreachable, "chosen": chosen}


def sweep_no_progress(datasets: list[dict[str, Any]], rel: float,
                      cfg: CompletionGateV2Config) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for fraction in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10):
        for window in (3, 4, 5, 6, 7, 8):
            for frontier_fraction in (0.03, 0.05, 0.08):
                trial = cfg.__class__(**{**cfg.as_dict(),
                                         "max_frontier_shrink_fraction": frontier_fraction})
                stops: dict[str, int | None] = {}
                rets: dict[str, float | None] = {}
                for data in datasets:
                    saturation = gain_stop_step(data, rel, trial)
                    plateau = no_progress_stop_step(data, fraction, window, trial)
                    candidates = [step for step in (saturation, plateau) if step is not None]
                    step = min(candidates) if candidates else None
                    stops[data["run"].tag] = step
                    rets[data["run"].tag] = retention(data, step)
                # Every episode long enough to stop and carrying a GT curve must
                # actually stop, above the 99% floor.  A rule that stops nothing
                # is not "valid" -- it just has no retention to fail.
                graded = [
                    data for data in datasets
                    if data["curve"] and len(data["steps"]) > cfg.min_decision_steps]
                valid = bool(graded) and all(
                    stops[data["run"].tag] is not None
                    and rets[data["run"].tag] is not None
                    and rets[data["run"].tag] >= 0.99
                    for data in graded)
                saved = 0
                ratios: list[float] = []
                for data in datasets:
                    step = stops[data["run"].tag]
                    last = data["steps"][-1]
                    if step is None:
                        if data["curve"] and len(data["steps"]) > cfg.min_decision_steps:
                            ratios.append(1.0)
                        continue
                    saved += max(0, last - step)
                    ratios.append(step / float(max(1, last)))
                rows.append({
                    "fraction": fraction, "window": window,
                    "frontier_fraction": frontier_fraction, "valid": valid,
                    "saved_steps": saved,
                    "mean_stop_ratio": (round(statistics.fmean(ratios), 4) if ratios else None),
                    "stops": stops,
                    "retentions": {k: (None if v is None else round(v, 5)) for k, v in rets.items()},
                })
    rows.sort(key=lambda row: (not row["valid"], row["mean_stop_ratio"] or 9.9,
                               -row["saved_steps"]))
    return {"rows": rows}


# --------------------------------------------------------------------------- #
# replay with the real gate / shipped config
# --------------------------------------------------------------------------- #
def config_with(cfg: CompletionGateV2Config,
                **changes: Any) -> CompletionGateV2Config:
    return CompletionGateV2Config(**{**cfg.as_dict(), **changes})


def stop_of(snapshots: list[tuple[int, dict[str, Any]]],
            cfg: CompletionGateV2Config) -> tuple[int | None, str | None, int]:
    """First allowed verdict, its status, and the UNCERTAIN snapshot count."""

    gate = CompletionGateV2(cfg)
    stop_step = None
    stop_status = None
    unknown = 0
    for step, payload in snapshots:
        verdict = evaluate_from_snapshot(payload, gate=gate)
        if verdict.status == "UNCERTAIN":
            unknown += 1
        if verdict.allowed and stop_step is None:
            stop_step = step
            stop_status = verdict.status
    return stop_step, stop_status, unknown


def summarize(run: Run, snapshots: list[tuple[int, dict[str, Any]]],
              cfg: CompletionGateV2Config) -> dict[str, Any]:
    stop_step, stop_status, unknown_snapshots = stop_of(snapshots, cfg)
    curve = load_curve(run.scores)
    stop_recall = recall_at(curve, stop_step)
    final_recall = curve[-1][1] if curve else None
    last_step = snapshots[-1][0] if snapshots else None
    return {
        "tag": run.tag,
        "group": run.group,
        "object_id": run.object_id,
        "note": run.note,
        "snapshots": len(snapshots),
        "last_step": last_step,
        "stop_step": stop_step,
        "stop_status": stop_status,
        "stop_ratio": (None if stop_step is None or not last_step
                       else round(stop_step / float(last_step), 4)),
        "saved_steps": (None if stop_step is None or last_step is None
                        else max(0, last_step - stop_step)),
        "recall_at_stop": (None if stop_recall is None else round(stop_recall, 5)),
        "final_recall": (None if final_recall is None else round(final_recall, 5)),
        "retention": (None if stop_recall is None or not final_recall
                      else round(stop_recall / final_recall, 5)),
        "uncertain_snapshots": unknown_snapshots,
    }


def replay(run: Run, cfg: CompletionGateV2Config) -> dict[str, Any]:
    return summarize(run, load_snapshots(run), cfg)


def replay_grid(variants: dict[str, CompletionGateV2Config]) -> dict[str, dict[str, Any]]:
    """Replay several configurations, holding one episode's payloads at a time.

    Iterating runs on the outside keeps peak memory at one episode (~100 MB of
    JSON at most) instead of all seven, which matters for the sensitivity sweep.
    """

    results: dict[str, dict[str, Any]] = {label: {} for label in variants}
    for run in RUNS:
        snapshots = load_snapshots(run)
        for label, cfg in variants.items():
            results[label][run.tag] = summarize(run, snapshots, cfg)
        drop_snapshots(run)
    return results


# --------------------------------------------------------------------------- #
# frontier grid, plateau choice, and one-at-a-time sensitivity
# --------------------------------------------------------------------------- #
#: Wide grid: the sampled optimum must not sit on the grid edge, and adjacent
#: levels must move every episode's stop by at most one step to form a plateau.
FRONTIER_GRID: tuple[float, ...] = (0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35)

#: One-at-a-time perturbations: +/-20% (discrete constants: adjacent level).
SENSITIVITY_GRID: tuple[tuple[str, tuple[Any, Any]], ...] = (
    ("best_gain_relative_fraction", (0.0612, 0.0918)),
    ("max_frontier_shrink_fraction", (0.04, 0.06)),
    ("no_progress_fraction", (0.016, 0.024)),
    ("max_cross_view_residual_m", (0.036, 0.054)),
    ("best_gain_baseline_window", (2, 4)),
    ("growth_window_steps", (1, 3)),
    ("no_progress_window", (3, 5)),
    ("no_progress_initial_window", (2, 4)),
    ("prediction_discount_window", (4, 6)),
    ("prediction_discount_ratio", (8.0, 12.0)),
    ("max_best_gain", (32.0, 48.0)),
    ("max_recent_growth", (32.0, 48.0)),
)


def _graded_runs() -> list[Run]:
    return [run for run in RUNS if run.scores is not None]


def _row_valid(row: dict[str, Any], runs: list[Run] | None = None) -> bool:
    for run in (runs if runs is not None else _graded_runs()):
        step = row["stop_steps"].get(run.tag)
        kept = row["retentions"].get(run.tag)
        if step is None or kept is None or kept < 0.99:
            return False
    return True


def _adjacent_close(left: dict[str, Any], right: dict[str, Any]) -> bool:
    tags = set(left["stop_steps"]) | set(right["stop_steps"])
    for tag in tags:
        a = left["stop_steps"].get(tag)
        b = right["stop_steps"].get(tag)
        if a is None or b is None:
            if a is not b:
                return False
            continue
        if abs(a - b) > 1:
            return False
    return True


def frontier_sweep(cfg: CompletionGateV2Config, fraction: float,
                   window: int) -> dict[str, Any]:
    """Replay the real gate over the frontier grid and pick an interior plateau.
    """

    variants = {
        f"{value:.2f}": config_with(
            cfg,
            no_progress_fraction=fraction,
            no_progress_window=window,
            max_frontier_shrink_fraction=value,
        )
        for value in FRONTIER_GRID
    }
    grid = replay_grid(variants)
    rows = []
    for value in FRONTIER_GRID:
        summary = grid[f"{value:.2f}"]
        rows.append({
            "frontier_fraction": value,
            "stop_steps": {run.tag: summary[run.tag]["stop_step"] for run in RUNS},
            "stop_status": {run.tag: summary[run.tag]["stop_status"] for run in RUNS},
            "retentions": {
                run.tag: summary[run.tag]["retention"] for run in RUNS},
            "valid": False,
            "mean_stop_ratio": (
                round(statistics.fmean(
                    summary[run.tag]["stop_ratio"]
                    for run in _graded_runs()
                    if summary[run.tag]["stop_ratio"] is not None), 4)
                if all(summary[run.tag]["stop_ratio"] is not None
                       for run in _graded_runs()) else None),
        })
    # chair_r2 is disclosed separately: it is below the 99% floor for reasons the
    # gate cannot see (policy validator failure), so it would invalidate every
    # grid row.  Report both the all-graded validity and the core band.
    core_runs = [run for run in _graded_runs() if run.tag != "H_deepseek_chair_r2"]
    for row in rows:
        row["valid"] = _row_valid(row)
        row["valid_core"] = _row_valid(row, core_runs)

    def _band_pick(rows_in: list[dict[str, Any]], key: str) -> tuple[Any, Any]:
        bands: list[tuple[int, int]] = []
        start = 0
        for index in range(1, len(rows_in) + 1):
            if index < len(rows_in) and rows_in[index][key] \
                    and rows_in[index - 1][key] \
                    and _adjacent_close(rows_in[index - 1], rows_in[index]):
                continue
            band = (start, index - 1)
            if rows_in[start][key] and band[1] > band[0]:
                bands.append(band)
            start = index
        interior = [
            band for band in bands
            if band[0] > 0 and band[1] < len(rows_in) - 1
            and band[0] != band[1]
        ]
        pool = interior or bands
        if not pool:
            return bands, None
        def band_ratio(band: tuple[int, int]) -> float:
            ratios = [
                rows_in[index]["mean_stop_ratio"]
                for index in range(band[0], band[1] + 1)
                if rows_in[index]["mean_stop_ratio"] is not None]
            return statistics.fmean(ratios) if ratios else 9.9

        chosen_band = min(pool, key=band_ratio)
        return bands, chosen_band

    bands, chosen_band = _band_pick(rows, "valid")
    core_bands, core_band = _band_pick(rows, "valid_core")
    core_value = None
    if core_band is not None:
        core_value = round(0.5 * (rows[core_band[0]]["frontier_fraction"]
                                  + rows[core_band[1]]["frontier_fraction"]), 4)
    return {"rows": rows, "bands": bands, "interior_bands": [],
            "band": chosen_band, "suggested_band_core": core_band,
            "suggested_value_core": core_value,
            "core_bands": core_bands, "chosen": None}


def sensitivity(base_cfg: CompletionGateV2Config) -> dict[str, Any]:
    """One-at-a-time +/-20% perturbation of every new constant, real-gate replay."""

    variants: dict[str, CompletionGateV2Config] = {"base": base_cfg}
    spec: list[dict[str, Any]] = []
    for name, (down, up) in SENSITIVITY_GRID:
        spec.append({
            "name": name,
            "base": base_cfg.as_dict()[name],
            "down": down,
            "up": up,
        })
        variants[f"{name}@down"] = config_with(base_cfg, **{name: down})
        variants[f"{name}@up"] = config_with(base_cfg, **{name: up})
    grid = replay_grid(variants)
    base = grid["base"]

    results: list[dict[str, Any]] = []
    for row in spec:
        name = row["name"]
        per_episode: dict[str, Any] = {}
        max_delta = 0.0
        stop_to_none = False
        none_to_stop = False
        min_retention: float | None = None
        for run in RUNS:
            base_step = base[run.tag]["stop_step"]
            down_step = grid[f"{name}@down"][run.tag]["stop_step"]
            up_step = grid[f"{name}@up"][run.tag]["stop_step"]
            for step in (down_step, up_step):
                if base_step is not None and step is None:
                    stop_to_none = True
                if base_step is None and step is not None:
                    none_to_stop = True
                if step is not None:
                    max_delta = max(max_delta, float(abs(step - (base_step or step))))
            for label, variant_step in (("down", down_step), ("up", up_step)):
                kept = grid[f"{name}@{label}"][run.tag]["retention"]
                if kept is not None:
                    min_retention = kept if min_retention is None else min(min_retention, kept)
            per_episode[run.tag] = {
                "base": base_step, "down": down_step, "up": up_step,
                "delta_down": (None if base_step is None or down_step is None
                               else down_step - base_step),
                "delta_up": (None if base_step is None or up_step is None
                             else up_step - base_step),
            }
        knife_edge = bool(max_delta > 5 or stop_to_none)
        results.append({
            **row,
            "per_episode": per_episode,
            "max_abs_delta_steps": max_delta,
            "stop_to_none": stop_to_none,
            "none_to_stop": none_to_stop,
            "min_retention": min_retention,
            "knife_edge": knife_edge,
        })
    return {"base": base, "rows": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--doc", action="store_true", help="also write the Markdown table")
    parser.add_argument("--config", default=str(ROOT / "configs" / "completion_gate_v2_main.json"))
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = (load_completion_gate_v2(cfg_path) if cfg_path.exists()
           else CompletionGateV2Config())
    datasets = []
    for run in RUNS:
        datasets.append(extract(run, cfg))
        drop_snapshots(run)  # extract() only needs the series, not the payloads
    datasets = [data for data in datasets if data["steps"]]
    print(f"loaded {len(datasets)} episodes; config={cfg_path.name} "
          f"rel={cfg.best_gain_relative_fraction}")

    relative = sweep_relative(datasets, cfg)
    plateau = sweep_no_progress(datasets, cfg.best_gain_relative_fraction, cfg)
    # P0-3: the script only *suggests* a frontier band; the config value is
    # authoritative and is what gets replayed below.
    frontier = frontier_sweep(cfg, cfg.no_progress_fraction, cfg.no_progress_window)

    print(f"\n== frontier grid (config fraction={cfg.no_progress_fraction}, "
          f"window={cfg.no_progress_window}) ==")
    header = f"{'frontier':>8s} {'valid':>5s} " + " ".join(
        f"{run.tag.split('_')[1][:9]:>9s}" for run in RUNS)
    print(header)
    for row in frontier["rows"]:
        cells = " ".join(
            f"{str(row['stop_steps'][run.tag]):>9s}" for run in RUNS)
        print(f"{row['frontier_fraction']:8.2f} {str(row['valid']):>5s} {cells}")
    print(f"config frontier={cfg.max_frontier_shrink_fraction} "
          f"suggested_band={frontier['band']} "
          f"suggested_band_core={frontier.get('suggested_band_core')} "
          f"(config value is authoritative)")

    rows: list[dict[str, Any]] = []
    for run in RUNS:
        snapshots = load_snapshots(run)
        rows.append(summarize(run, snapshots, cfg))
        drop_snapshots(run)

    # P0-1 proof: the legacy absolute cap must not move any stop.
    absolute_stops: dict[str, dict[str, Any]] = {}
    for value in (32.0, 48.0):
        variant = config_with(cfg, max_best_gain=value)
        stops: dict[str, Any] = {}
        for run in RUNS:
            snapshots = load_snapshots(run)
            stops[run.tag] = summarize(run, snapshots, variant)["stop_step"]
            drop_snapshots(run)
        absolute_stops[str(value)] = stops

    sens = sensitivity(cfg)
    print("\n== sensitivity (+/-20%, real gate) ==")
    for row in sens["rows"]:
        flag = " KNIFE-EDGE" if row["knife_edge"] else ""
        print(f"{row['name']:34s} base={row['base']!s:>8s} "
              f"down={row['down']!s:>8s} up={row['up']!s:>8s} "
              f"max_delta={row['max_abs_delta_steps']:4.0f} "
              f"stop->none={row['stop_to_none']} "
              f"min_ret={row['min_retention']}{flag}")

    payload = {
        "schema": "m5.stop_rule_calibration.2",
        "config_path": str(cfg_path),
        "config_sha256": (
            __import__("hashlib").sha256(cfg_path.read_bytes()).hexdigest()
            if cfg_path.exists() else None),
        "config_values": cfg.as_dict(),
        "constants": {
            "best_gain_relative_fraction": {
                "value": cfg.best_gain_relative_fraction,
                "dimension": "fraction of the run's own opening best calibrated gain",
                "diagnostic_band": relative["valid_band"],
                "role": "vetoes STOP_SATURATED only when the snapshot carries a "
                        "measured prediction discount; COMPLETE always requires it",
            },
            "best_gain_baseline_window": {
                "value": cfg.best_gain_baseline_window,
                "dimension": "decision steps (dimensionless)",
            },
            "growth_window_steps": {
                "value": cfg.growth_window_steps,
                "dimension": "decision steps (dimensionless)",
                "role": "frontier contraction window",
            },
            "max_frontier_shrink_fraction": {
                "value": cfg.max_frontier_shrink_fraction,
                "dimension": "fractional frontier change over growth_window_steps",
                "suggested_band": frontier["band"],
                "suggested_band_core": frontier.get("suggested_band_core"),
                "role": "symmetric: growth and shrink both count as progress",
            },
            "no_progress_fraction": {
                "value": cfg.no_progress_fraction,
                "dimension": "fraction of the run's own opening median new-surface voxels",
                "diagnostic_plateau": plateau["rows"][:10],
            },
            "no_progress_window": {
                "value": cfg.no_progress_window,
                "dimension": "consecutive decision steps (dimensionless)",
            },
            "max_cross_view_residual_m": {
                "value": cfg.max_cross_view_residual_m,
                "dimension": "metres: 0.02 m voxel edge + 0.025 m measured pose-drift floor",
            },
            "max_best_gain": {
                "value": cfg.max_best_gain,
                "dimension": "LEGACY absolute voxel cap; fallback only when the "
                             "snapshot has no frontier field",
            },
            "max_recent_growth": {
                "value": cfg.max_recent_growth,
                "dimension": "LEGACY absolute voxel cap; fallback only when the "
                             "snapshot has no frontier field",
            },
        },
        "provenance": {
            "rule": "constants come only from the run's own opening window, the "
                    "sensor scale (2 cm voxel edge) and the measured pose-drift floor; "
                    "no object dimension, surface count or candidate count enters",
            "dimensionless": [
                "best_gain_relative_fraction", "best_gain_baseline_window",
                "no_progress_fraction", "no_progress_window",
                "no_progress_initial_window", "max_frontier_shrink_fraction",
                "growth_window_steps", "prediction_discount_window",
                "prediction_discount_ratio",
            ],
            "sensor_or_measured_floor": {
                "max_cross_view_residual_m": "0.02 m voxel edge + 0.025 m pose drift",
            },
            "legacy_absolute_fallback": ["max_best_gain", "max_recent_growth"],
            "not_from_object_geometry": True,
        },
        "relative_sweep": relative,
        "no_progress_sweep_top": plateau["rows"][:10],
        "frontier_sweep": frontier,
        "sensitivity": sens,
        "replay": rows,
        "absolute_constant_invariance": {
            "base_max_best_gain": cfg.max_best_gain,
            "base_stops": {row["tag"]: row["stop_step"] for row in rows},
            "variant_stops": absolute_stops,
            "note": "changing the legacy absolute cap must not move any stop",
        },
        "limitations": [
            "chair_r2 (62 snapshots) stops at 28 with 98.78% GT retention, below the "
            "99% floor; it is kept in the table as NOT ADMISSIBLE. Its run ended "
            "STOP_UNCERTAIN because the policy validator rejected decisions at steps "
            "60-61, so the tail is a policy failure the gate cannot see; the same-"
            "object gfix2 run is reported separately as supplementary evidence.",
            "chair_r2_named has only 4 snapshots and no m4_2_loop.json; it cannot stop "
            "and is reported as insufficient coverage, not as a rule failure.",
            "gate1b stops at 74 via STOP_NO_PROGRESS rather than 61 via saturation: "
            "saturation requires raw undone <= max_undone and step 61 has 0.2527. "
            "Retention is 99.95% and 51 decision calls are saved.",
            "mug stops at 18, six steps above min_decision_steps=12; retention 99.60%. "
            "No constant was loosened to move it.",
            "Legacy snapshots without a measured prediction discount (aircraft_s3, "
            "mug, chair_r2) use frontier-only saturation; the prediction channel is "
            "diagnostic there. s3 stops at 29 (99.89%) and mug at 18 (99.60%).",
            "STOP_NO_PROGRESS is allowed=True but scan_loop_v2's enforce branch only "
            "terminates on COMPLETE/STOP_SATURATED; wiring it in is a one-line loop "
            "change outside this task's scope (lead owns it).",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")

    def show(table: list[dict[str, Any]]) -> None:
        print(f"{'episode':42s} {'steps':>5s} {'last':>4s} {'stop':>4s} {'status':18s} "
              f"{'kept':>7s} {'saved':>5s}")
        for row in table:
            print(f"{row['tag']:42s} {row['snapshots']:5d} {str(row['last_step']):>4s} "
                  f"{str(row['stop_step']):>4s} {str(row['stop_status']):18s} "
                  f"{(row['retention'] if row['retention'] is not None else float('nan')):7.4f} "
                  f"{str(row['saved_steps']):>5s}")

    print("\n== shipped config replay ==")
    show(rows)
    print("\n== absolute constant invariance (legacy cap only) ==")
    print("base max_best_gain", cfg.max_best_gain,
          {row["tag"]: row["stop_step"] for row in rows})
    for value, stops in absolute_stops.items():
        print(f"max_best_gain={value}", stops)
    if args.doc:
        write_doc(rows, relative, plateau["rows"][:10], frontier, sens, cfg)
        print(f"wrote {DEFAULT_DOC}")
    return 0


def write_doc(rows: list[dict[str, Any]], relative: dict[str, Any],
              no_progress_rows: list[dict[str, Any]], frontier: dict[str, Any],
              sens: dict[str, Any], cfg: Any) -> None:
    lines: list[str] = [
        "# M5 停规则离线标定（CompletionGateV2）",
        "",
        "只读离线标定：读已录 episode 的 snapshot 与 GT 评分曲线，不跑 Isaac、不调 API。",
        "完整数据见 `runs/m5_v2/_logs/stop_rule_calibration.json`。",
        "本文件由脚本自动生成；人工版见 `docs/M5_STOP_RULE_CALIBRATION_20261130.md`。",
        "",
        "## 常数（config 值）",
        "",
        "| 常数 | 值 | 量纲/来源 |",
        "|---|---|---|",
        f"| `best_gain_relative_fraction` | {cfg.best_gain_relative_fraction} | "
        "本跑自身首窗最大校准增益的比例（无量纲） |",
        f"| `best_gain_baseline_window` | {cfg.best_gain_baseline_window} | 决策步数（无量纲） |",
        f"| `max_frontier_shrink_fraction` | {cfg.max_frontier_shrink_fraction} | "
        "滑窗前后的前沿比例变化（无量纲，对称：增长/收缩都算进展） |",
        f"| `growth_window_steps` | {cfg.growth_window_steps} | 决策步数（无量纲） |",
        f"| `no_progress_fraction` | {cfg.no_progress_fraction} | "
        "本跑自身首窗新增表面体素中位数的比例（无量纲） |",
        f"| `no_progress_window` | {cfg.no_progress_window} | 连续决策步数（无量纲） |",
        f"| `max_cross_view_residual_m` | {cfg.max_cross_view_residual_m} | "
        "2 cm 体素边长 + 2.5 cm 实测位姿漂移噪声地板（米） |",
        f"| `max_best_gain` / `max_recent_growth` | {cfg.max_best_gain} / "
        f"{cfg.max_recent_growth} | 仅当快照缺 frontier 字段时的 legacy 绝对回退 |",
        "",
        "## 真实门回放（shipped config，逐个快照顺序重放，首个 allowed 即停）",
        "",
        "| episode | 实际步数 | 新规则停步 | 停步比例 | 停步时召回/最终 | 是否可信 |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        kept = "n/a" if row["retention"] is None else f"{row['retention']:.4f}"
        ratio = "n/a" if row["stop_ratio"] is None else f"{row['stop_ratio']:.2f}"
        if row["retention"] is not None and row["retention"] < 0.99:
            trust = "不达标（GT 保留 <99%）"
        else:
            trust = {
                "COMPLETE": "可信（五类证据全过）",
                "STOP_SATURATED": "可信（残余价值耗尽，非完成）",
                "STOP_NO_PROGRESS": "可信（自身产出枯竭，非完成）",
            }.get(row["stop_status"] or "", "不可信（未停/覆盖不足）")
        lines.append(
            f"| {row['tag']} | {row['snapshots']} | {row['stop_step']} | {ratio} | "
            f"{kept} | {trust} |")
    lines += [
        "",
        "## 敏感性（每个常数单独 ±20%，离散量取相邻档）",
        "",
        "| 常数 | base | down | up | 最大停步变化 | 停→不停 | 最低 GT 保留 | 刀锋 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sens["rows"]:
        lines.append(
            f"| `{row['name']}` | {row['base']} | {row['down']} | {row['up']} | "
            f"{row['max_abs_delta_steps']:.0f} | {row['stop_to_none']} | "
            f"{row['min_retention']} | {'是' if row['knife_edge'] else '否'} |")
    lines += [
        "",
        "## frontier 网格（脚本仅建议，config 值为准）",
        "",
        "| frontier | 有效 | " + " | ".join(run.tag for run in RUNS) + " |",
        "|---|---|" + "---|" * len(RUNS),
    ]
    for row in frontier["rows"]:
        lines.append(
            f"| {row['frontier_fraction']} | {row['valid']} | " + " | ".join(
                str(row["stop_steps"][run.tag]) for run in RUNS) + " |")
    lines += [
        "",
        "config `max_frontier_shrink_fraction` = "
        f"{cfg.max_frontier_shrink_fraction}；脚本建议 band = {frontier['band']}，"
        f"排除已披露的 chair_r2 后建议 band = {frontier.get('suggested_band_core')}。",
        "",
        "## 说明",
        "",
        "- 常数唯一合法来源：本跑自身首窗、2 cm 体素尺度、实测位姿漂移地板；"
        "不用物体尺寸/体素总数/候选数。",
        "- `legacy_absolute_fallback`：仅在快照缺 frontier 字段时使用绝对 40；"
        "正常快照不触发（重放已验证 32/48 停步不变）。",
        "- `chair_r2` 停止在 28 步、保留 98.78%，低于 99% 门槛，如实标“不达标”："
        "该 run 的尾部是策略 validator 连拒导致的 STOP_UNCERTAIN，门看不到 GT 与策略失败。",
        "- `chair_r2_named` 仅 4 个 snapshot、无 loop 文件，结构上无法满足 12 步下限。",
        "- `gate1b` 停在 74 步（NO_PROGRESS）而非 61：61 步 raw undone=0.2527 > 0.25，"
        "饱和守卫不放行；保留 99.95%。",
        "- 未停的格子不调常数凑停；mug 18 步（99.60%）距下限 6 步，未改 min_decision_steps。",
    ]
    DEFAULT_DOC.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
