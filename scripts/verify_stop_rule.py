#!/usr/bin/env python
"""Independent, read-only verification of the M5 completion/stop gate.

This script is the stop-verifier's tool: it does **not** modify the gate, the
config, or any run artifact.  It replays ``CompletionGateV2`` over the snapshots
an episode already wrote, reports when the gate would first allow a stop, and
runs the reverse checks that guard against a gate loosened until every snapshot
passes.

Usage (read-only; no writes anywhere):
    D:\\isaac\\sim62\\Scripts\\python.exe -B scripts\\verify_stop_rule.py
    D:\\isaac\\sim62\\Scripts\\python.exe -B scripts\\verify_stop_rule.py --check replay
    D:\\isaac\\sim62\\Scripts\\python.exe -B scripts\\verify_stop_rule.py --check reverse
    D:\\isaac\\sim62\\Scripts\\python.exe -B scripts\\verify_stop_rule.py --episode smoke2

The JSON result goes to stdout; ``--pretty`` indents it.
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONFIG_PATH = ROOT / "configs" / "completion_gate_v2_main.json"

# --------------------------------------------------------------------------- #
# episode registry
# --------------------------------------------------------------------------- #
# ``series`` is the per-step recall table for this episode.  Two shapes exist:
#   * scores JSON written by scripts/evaluate_clouds.py: rows carry ``step`` and
#     ``recall_2cm``; ``step`` is the cloud label.
#   * budget-curve CSV written by scripts/evaluate_budget_curve.py: the initial
#     (0-action) cloud is labelled ``-1``; the gate's decision step S sees the
#     map after S actions, i.e. the cloud labelled S-1.
# ``series_offset`` therefore says how to fetch the map the gate actually saw:
# ``label`` mode uses S, ``aligned`` mode uses S + series_offset.
EPISODES = (
    {
        "key": "aircraft_full_smoke2",
        "label": "H deepseek aircraft_full smoke2",
        "dir": "runs/m5_v2/m5_H_deepseek_aircraft_full_p0_smoke2_20261129_200508",
        "series": "runs/m5_v2/_logs/H_deepseek_smoke2_scores.json",
        "series_kind": "scores",
        "aligned_offset": -1,
        "object": "aircraft_full",
    },
    {
        "key": "aircraft_full_gate1",
        "label": "H gpt6 aircraft_full gate1",
        "dir": "runs/m5_v2/m5_H_gpt6_aircraft_full_p0_gate1_20261129_222919",
        "series": "runs/m5_v2/_logs/H_gpt6_gate1_scores.json",
        "series_kind": "scores",
        "aligned_offset": -1,
        "object": "aircraft_full",
    },
    {
        "key": "aircraft_full_gate1b",
        "label": "H gpt6.1-sol aircraft_full gate1b",
        "dir": "runs/m5_v2/m5_H_gpt61sol_aircraft_full_p0_gate1b_20261130_151603",
        "series": "runs/m5_v2/_logs/H_gpt61sol_cloud_scores.json",
        "series_kind": "scores",
        "aligned_offset": -1,
        "object": "aircraft_full",
    },
    {
        "key": "aircraft_s3",
        "label": "H deepseek aircraft_s3 r2 (old code)",
        "dir": "runs/m4_2/m5_H_deepseek_aircraft_s3_p0_r2_20261128_025931",
        "series": "runs/experiments/round2/curve_aircraft_H_deepseek.csv",
        "series_kind": "curve",
        "aligned_offset": -1,
        "object": "aircraft_s3",
    },
    {
        "key": "mug",
        "label": "H deepseek mug r2 (old code)",
        "dir": "runs/m4_2/m5_H_deepseek_mug_p0_r2_20261127_233400",
        "series": "runs/experiments/round2/curve_mug_H_deepseek.csv",
        "series_kind": "curve",
        "aligned_offset": -1,
        "object": "mug",
    },
    {
        "key": "chair_gpt6_aborted",
        "label": "H gpt6 chair r2 (old code, aborted at 4 snapshots)",
        "dir": "runs/m4_2/m5_H_gpt6_chair_p0_r2_20261127_233043",
        "series": None,
        "series_kind": None,
        "aligned_offset": -1,
        "object": "chair",
    },
    # Supplementary cross-object cells, replayed so a single aborted run cannot
    # stand in for the whole chair object.
    {
        "key": "chair_deepseek",
        "label": "H deepseek chair r2 (old code)",
        "dir": "runs/m4_2/m5_H_deepseek_chair_p0_r2_20261128_010627",
        "series": "runs/experiments/round2/curve_chair_H_deepseek.csv",
        "series_kind": "curve",
        "aligned_offset": -1,
        "object": "chair",
    },
    {
        "key": "chair_gfix2",
        "label": "H deepseek chair gfix2 (old code, the calibration doc's substitute)",
        "dir": "runs/m4_2/m5_H_deepseek_chair_p0_gfix2_20261128_181435",
        "series": "runs/m5_v2/_logs/offline_chair_scores.json",
        "series_kind": "scores",
        "aligned_offset": -1,
        "object": "chair",
    },
    {
        "key": "chair_gpt6_later",
        "label": "H gpt6 chair r2 later (old code)",
        "dir": "runs/m4_2/m5_H_gpt6_chair_p0_r2_20261128_151346",
        "series": "runs/experiments/round2/curve_chair_H_gpt6_partial.csv",
        "series_kind": "curve",
        "aligned_offset": -1,
        "object": "chair",
    },
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_paths(episode: Path) -> list[Path]:
    paths = sorted(
        Path(p) for p in glob.glob(str(episode / "session" / "**" / "snapshots" / "*.json"),
                                   recursive=True)
    )
    # The snapshots are zero-padded, but sort on the recorded step as well so a
    # renamed/duplicated directory can never silently reorder the replay.
    def step_of(path: Path) -> int:
        try:
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            value = (payload.get("metadata") or {}).get("decision_step")
            return int(value) if value is not None else -1
        except (OSError, ValueError, json.JSONDecodeError):
            return -1

    return sorted(paths, key=lambda p: (step_of(p), p.name))


def loop_termination(episode: Path) -> dict:
    path = episode / "m4_2_loop.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload.get("termination") or {}


def load_recall_series(path: Path | None, kind: str | None) -> dict[int, float]:
    if path is None or kind is None:
        return {}
    series: dict[int, float] = {}
    if kind == "scores":
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("rows") or ():
            if not isinstance(row, dict):
                continue
            if str(row.get("availability", "ok")) != "ok":
                continue
            try:
                step = int(row["step"])
                value = float(row["recall_2cm"])
            except (KeyError, TypeError, ValueError):
                continue
            series[step] = value
    elif kind == "curve":
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    step = int(row["step"])
                    value = float(row["recall_2cm"])
                except (KeyError, TypeError, ValueError):
                    continue
                series[step] = value
    else:
        raise ValueError(f"unknown series kind {kind!r}")
    return series


def interpolate(series: dict[int, float], step: int) -> float | None:
    """Piecewise-linear interpolation; clamp outside the sampled range."""
    if not series:
        return None
    keys = sorted(series)
    if step <= keys[0]:
        return series[keys[0]]
    if step >= keys[-1]:
        return series[keys[-1]]
    for left, right in zip(keys, keys[1:]):
        if left <= step <= right:
            if right == left:
                return series[left]
            weight = (step - left) / float(right - left)
            return series[left] * (1.0 - weight) + series[right] * weight
    return None  # pragma: no cover - the loop above always returns


def load_gate_module():
    import importlib

    return importlib.import_module("agent_harness.completion_gate_v2")


def load_config(path: Path):
    module = load_gate_module()
    loader = getattr(module, "load_completion_gate_v2", None)
    if loader is not None:
        return loader(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return module.CompletionGateV2Config(**data)


def config_dict(config) -> dict:
    return {
        field: getattr(config, field)
        for field in getattr(config, "__dataclass_fields__", {})
    }


def replay(episode: Path, config, module=None, override_config=None):
    """Replay one episode with a *persistent* gate (stable_rounds is stateful)."""
    module = module or load_gate_module()
    cfg = override_config if override_config is not None else config
    gate = module.CompletionGateV2(cfg)
    rows = []
    for path in snapshot_paths(episode):
        with path.open(encoding="utf-8") as handle:
            snapshot = json.load(handle)
        verdict = module.evaluate_from_snapshot(snapshot, gate=gate, config=cfg)
        evidence = []
        for item in verdict.evidence:
            try:
                evidence.append(item.as_dict())
            except AttributeError:
                evidence.append(str(item))
        rows.append(
            {
                "snapshot": path.name,
                "step": (snapshot.get("metadata") or {}).get("decision_step"),
                "status": verdict.status,
                "allowed": bool(verdict.allowed),
                "reasons": list(verdict.reasons),
                "stable_count": int(getattr(verdict, "stable_count", 0)),
                "evidence": evidence,
            }
        )
    return rows


def first_allowed(rows: list[dict]) -> dict | None:
    for row in rows:
        if row["allowed"]:
            return row
    return None


def status_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def evidence_metrics(row: dict, index: int) -> dict:
    try:
        return dict(row["evidence"][index].get("metrics") or {})
    except (IndexError, AttributeError, TypeError):
        return {}


def episode_summary(spec: dict, config, module=None) -> dict:
    episode = ROOT / spec["dir"]
    rows = replay(episode, config, module=module)
    series = load_recall_series(
        ROOT / spec["series"] if spec["series"] else None, spec["series_kind"]
    )
    termination = loop_termination(episode)
    actual_steps = termination.get("decision_steps")
    if actual_steps is None:
        actual_steps = max((int(row["step"]) for row in rows
                           if row.get("step") is not None), default=None)
    first = first_allowed(rows)
    final_recall = series[max(series)] if series else None
    stop = None
    if first is not None:
        stop_step = int(first["step"])
        label_recall = interpolate(series, stop_step)
        aligned_recall = interpolate(series, stop_step + spec["aligned_offset"])
        stop = {
            "step": stop_step,
            "status": first["status"],
            "reasons": first["reasons"],
            "recall_label": label_recall,
            "recall_aligned": aligned_recall,
            "saved_decisions": (
                None if actual_steps is None else int(actual_steps) - stop_step
            ),
            "retention_label": (
                None if not final_recall or label_recall is None
                else label_recall / final_recall
            ),
            "retention_aligned": (
                None if not final_recall or aligned_recall is None
                else aligned_recall / final_recall
            ),
        }
    return {
        "key": spec["key"],
        "label": spec["label"],
        "object": spec["object"],
        "dir": spec["dir"],
        "n_snapshots": len(rows),
        "actual_steps": actual_steps,
        "termination": termination.get("code"),
        "status_counts": status_counts(rows),
        "first_allowed": stop,
        "final_recall": final_recall,
        "recall_range": [min(series), max(series)] if series else None,
        "recall_available": bool(series),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# reverse checks
# --------------------------------------------------------------------------- #
def _family(snapshot: dict, name: str) -> dict:
    evidence = snapshot.get("reconstruction_evidence")
    if not isinstance(evidence, dict):
        evidence = {}
        snapshot["reconstruction_evidence"] = evidence
    family = evidence.get(name)
    if not isinstance(family, dict):
        family = {}
        evidence[name] = family
    return family


def _region_rows(snapshot: dict) -> list:
    metadata = snapshot.setdefault("metadata", {})
    rows = metadata.get("region_index")
    return rows if isinstance(rows, list) else []


def _set_candidate_gains(snapshot: dict, gain: float) -> None:
    views = snapshot.get("candidate_views")
    candidates = views.get("candidate_list") if isinstance(views, dict) else views
    if not isinstance(candidates, list):
        return
    for index, item in enumerate(candidates):
        if not isinstance(item, dict):
            continue
        item["feasible"] = index < 3
        item["predicted_surface_gain"] = gain
        item["predicted_new_surface_voxels"] = gain
        item["predicted_total_gain"] = gain
        info = item.get("expected_information_gain")
        if isinstance(info, dict):
            info["surface_voxels"] = gain


def _set_frontier(snapshot: dict, value: float, counts: list[int]) -> None:
    exploration = _family(snapshot, "exploration")
    for key in ("surface_frontier_voxels", "free_unknown_frontier_voxels"):
        box = exploration.get(key)
        if isinstance(box, dict):
            box["availability"] = "available"
            box["value"] = value
        else:
            exploration[key] = {"availability": "available", "value": value}
    frontier = _family(snapshot, "frontier")
    rows = frontier.get("surface_frontiers")
    if isinstance(rows, list):
        for index, item in enumerate(rows):
            if isinstance(item, dict):
                item["count"] = counts[index % len(counts)]
    target = snapshot.setdefault("target_map", {})
    bins = target.get("frontier_bins")
    if isinstance(bins, list):
        for index, item in enumerate(bins):
            if isinstance(item, dict):
                item["count"] = counts[index % len(counts)]


def _set_coverage(snapshot: dict, *, surface: float, done: float, undone: float,
                  high_value: int, region_coverage: float,
                  pose_drift: float = 0.005) -> None:
    completeness = _family(snapshot, "completeness")
    completeness["surface_voxel_count"] = surface
    completeness["well_observed_patch_fraction"] = 0.95
    completeness["sampling_adequacy"] = 0.99
    completeness["boundary_fraction"] = 0.05
    completeness["support_observations"] = 10.0
    exploration = _family(snapshot, "exploration")
    exploration["undone_surface_fraction"] = undone
    reliability = _family(snapshot, "reliability")
    reliability["cross_view_depth_residual_m"] = 0.01
    reliability["cross_view_residual_m"] = 0.01
    reliability["point_to_plane_residual_m"] = 0.005
    reliability["overlap_ratio"] = 0.9
    reliability["pose_drift_proxy_m"] = pose_drift
    reliability["depth_valid_ratio"] = 0.9
    reliability["local_plane_stability_m"] = 0.005
    metadata = snapshot.setdefault("metadata", {})
    metadata["high_value_unobserved_count"] = high_value
    metadata["unobserved_region_count"] = high_value
    metadata["region_coverage_fraction"] = region_coverage
    metadata["pose_drift_proxy_m"] = pose_drift
    target = snapshot.setdefault("target_map", {})
    target["surface_voxels"] = surface
    target["done_voxels"] = done


def _set_region_rows(snapshot: dict, *, observed: bool, high_value: bool,
                     feasible_count: int = 1) -> None:
    for row in _region_rows(snapshot):
        if not isinstance(row, dict):
            continue
        row["observed_surface_count"] = 1.0 if observed else 0.0
        row["status"] = "WELL_RECONSTRUCTED" if observed else "UNOBSERVED"
        row["expected_presence"] = 1.0 if observed else (0.9 if high_value else 0.4)
        row["feasible_candidate_count"] = feasible_count


def _set_history(snapshot: dict, *, step: int, new_surface: float, window: int = 3) -> None:
    history = snapshot.setdefault("agent_history", {})
    decisions = []
    for offset in range(window, 0, -1):
        decisions.append(
            {
                "decision_id": f"verify_{step - offset}",
                "step": step - offset,
                "action": "SELECT_VIEW",
                "actual_new_surface_voxels": new_surface,
                "new_surface_voxels": new_surface,
                "actual_new_free_voxels": 0,
                "action_success": True,
            }
        )
    history["recent_decisions"] = decisions
    history["failed_candidates"] = []


def _clear_budget(snapshot: dict, *, step: int) -> None:
    metadata = snapshot.setdefault("metadata", {})
    metadata["decision_step"] = step
    metadata.pop("budget_exhausted", None)
    metadata["execution_failed"] = False
    snapshot.pop("budget_exhausted", None)
    snapshot["execution_failed"] = False
    task = snapshot.setdefault("task_state", {})
    task["budget_exhausted"] = False
    task["remaining_budget"] = 1_000_000
    task["completed_steps"] = step


def _base_snapshot(episode_key: str = "aircraft_full_gate1b") -> dict:
    spec = next(item for item in EPISODES if item["key"] == episode_key)
    episode = ROOT / spec["dir"]
    paths = snapshot_paths(episode)
    with paths[-1].open(encoding="utf-8") as handle:
        return json.load(handle)


def fake_sequence(mode: str, *, start_step: int = 120, count: int = 8,
                  opening: int = 3, opening_new: float = 1000.0) -> list[dict]:
    """Build a synthetic decision sequence for the reverse checks.

    The first ``opening`` steps carry a healthy realised gain (so the per-run
    epsilon is non-zero); the rest carry the mode's signal.  A consistency
    failure (pose drift 5 cm) is kept in every fake so the sequence can only
    reach a *stop*, never a clean ``COMPLETE``.

    ``saturated``: realised gain 0, frontier frozen, candidate gain 0.
    ``no_progress``: realised gain 0, frontier frozen, candidate gain still high
    (so saturation is not justified; only STOP_NO_PROGRESS is).
    ``active``: large realised gain, growing frontier, high-value holes left.
    """
    base = _base_snapshot()
    base_surface = float((base.get("target_map") or {}).get("surface_voxels") or 14117.0)
    sequence = []
    for index in range(count):
        snapshot = copy.deepcopy(base)
        step = start_step + index
        _clear_budget(snapshot, step=step)
        if index < opening:
            new_surface = opening_new
        elif mode == "active":
            new_surface = 5000.0
        else:
            new_surface = 0.0
        _set_coverage(
            snapshot, surface=base_surface, done=base_surface * 0.6, undone=0.4,
            high_value=(10 if mode == "active" else 0), region_coverage=0.6,
            pose_drift=0.05,
        )
        _set_region_rows(snapshot, observed=False, high_value=(mode == "active"),
                         feasible_count=1)
        _set_history(snapshot, step=step, new_surface=new_surface, window=3)
        if mode == "active":
            _set_frontier(
                snapshot, value=3000.0 + 1000.0 * index,
                counts=[100 + 50 * index, 100 + 50 * index, 100, 100],
            )
            _set_candidate_gains(snapshot, 1000.0)
        elif mode == "no_progress":
            _set_frontier(snapshot, value=3000.0, counts=[100, 100, 100, 100])
            _set_candidate_gains(snapshot, 1000.0)
        elif mode == "saturated":
            _set_frontier(snapshot, value=3000.0, counts=[100, 100, 100, 100])
            _set_candidate_gains(snapshot, 0.0)
        else:
            raise ValueError(f"unknown fake mode {mode!r}")
        sequence.append(snapshot)
    return sequence


def reverse_checks(config, module) -> dict:
    episode = ROOT / next(item for item in EPISODES
                          if item["key"] == "aircraft_full_gate1b")["dir"]
    huge = dataclasses.replace(config, min_surface_voxels=1e9)
    huge_rows = replay(episode, config, module=module, override_config=huge)
    huge_counts = status_counts(huge_rows)
    huge_allowed = [row for row in huge_rows if row["allowed"]]

    def run_fake(mode: str) -> list[dict]:
        gate = module.CompletionGateV2(config)
        out = []
        for snapshot in fake_sequence(mode):
            verdict = module.evaluate_from_snapshot(snapshot, gate=gate, config=config)
            out.append({"step": snapshot["metadata"]["decision_step"],
                        "status": verdict.status,
                        "allowed": bool(verdict.allowed),
                        "reasons": list(verdict.reasons)})
        return out

    saturated_statuses = run_fake("saturated")
    no_progress_statuses = run_fake("no_progress")
    active_statuses = run_fake("active")

    # A single fake snapshot with a fresh gate: a consecutive-step rule cannot
    # fire on one sample (the epsilon window has no opening yield either), so
    # this documents the k semantics instead of pretending one sample suffices.
    single_gate = module.CompletionGateV2(config)
    single = fake_sequence("saturated", count=1)[0]
    single_verdict = module.evaluate_from_snapshot(single, gate=single_gate, config=config)

    return {
        "min_surface_1e9": {
            "status_counts": huge_counts,
            "allowed_count": len(huge_allowed),
            "allowed_statuses": sorted({row["status"] for row in huge_allowed}),
            "no_complete_or_saturated": not any(
                row["status"] in ("COMPLETE", "STOP_SATURATED") for row in huge_rows
            ),
        },
        "fake_saturated": {
            "statuses": saturated_statuses,
            "first_allowed_step": next(
                (item["step"] for item in saturated_statuses if item["allowed"]), None
            ),
            "first_allowed_status": next(
                (item["status"] for item in saturated_statuses if item["allowed"]), None
            ),
        },
        "fake_no_progress_only": {
            "statuses": no_progress_statuses,
            "first_allowed_step": next(
                (item["step"] for item in no_progress_statuses if item["allowed"]), None
            ),
            "first_allowed_status": next(
                (item["status"] for item in no_progress_statuses if item["allowed"]), None
            ),
        },
        "fake_active": {
            "statuses": active_statuses,
            "allowed_count": sum(1 for item in active_statuses if item["allowed"]),
        },
        "single_fake_snapshot": {
            "status": single_verdict.status,
            "allowed": bool(single_verdict.allowed),
            "reasons": list(single_verdict.reasons),
        },
    }


# --------------------------------------------------------------------------- #
# defect / branch audit helpers
# --------------------------------------------------------------------------- #
BRANCH_TERMS = ("aircraft", "fuselage", "mug", "chair", "aircraft_s3", "aircraft_full")
GATE_FILES = ("agent_harness/completion_gate_v2.py", "agent_harness/generic_spatial.py")


def branch_audit() -> dict:
    import re

    hits = {}
    for relative in GATE_FILES:
        path = ROOT / relative
        text = path.read_text(encoding="utf-8")
        lines = []
        for number, line in enumerate(text.splitlines(), start=1):
            if any(term in line.lower() for term in BRANCH_TERMS):
                lines.append({"line": number, "text": line.strip()})
        hits[relative] = lines
    object_id_pattern = re.compile(r"\bobject_id\b")
    object_id_hits = {}
    for relative in GATE_FILES:
        path = ROOT / relative
        object_id_hits[relative] = [
            number for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if object_id_pattern.search(line)
        ]
    return {"term_hits": hits, "object_id_line_numbers": object_id_hits}


def d_arm_audit() -> dict:
    path = ROOT / "scripts" / "run_direct_scan.py"
    text = path.read_text(encoding="utf-8")
    gate_mentions = [
        {"line": number, "text": line.strip()}
        for number, line in enumerate(text.splitlines(), start=1)
        if "completion_gate" in line or "CompletionGate" in line
        or "evaluate_from_snapshot" in line or "completion_v2" in line
    ]
    runner = ROOT / "m2b" / "platform" / "runner.py"
    runner_text = runner.read_text(encoding="utf-8")
    runner_mentions = [
        number for number, line in enumerate(runner_text.splitlines(), start=1)
        if "completion_gate" in line or "CompletionGate" in line
    ]
    return {
        "run_direct_scan_gate_mentions": gate_mentions,
        "platform_runner_gate_mentions": runner_mentions,
        "run_direct_scan_sha256": sha256_path(path),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--episode", action="append", default=None,
                        help="limit the replay to these episode keys")
    parser.add_argument("--check", choices=("replay", "reverse", "audit", "all"),
                        default="all")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--include-rows", action="store_true",
                        help="include every per-snapshot verdict (large)")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = load_config(config_path)
    module = load_gate_module()
    selected = [
        spec for spec in EPISODES
        if args.episode is None or spec["key"] in set(args.episode)
    ]
    result: dict = {
        "config_path": str(config_path),
        "config_sha256": sha256_path(config_path),
        "code_sha256": sha256_path(ROOT / "agent_harness" / "completion_gate_v2.py"),
        "config": config_dict(config),
        "episodes": {},
    }
    if args.check in ("replay", "all"):
        for spec in selected:
            summary = episode_summary(spec, config, module=module)
            if not args.include_rows:
                summary.pop("rows", None)
            result["episodes"][spec["key"]] = summary
    if args.check in ("reverse", "all"):
        result["reverse"] = reverse_checks(config, module)
    if args.check in ("audit", "all"):
        result["branch_audit"] = branch_audit()
        result["d_arm"] = d_arm_audit()

    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
