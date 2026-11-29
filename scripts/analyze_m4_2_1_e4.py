#!/usr/bin/env python
"""M4-2.1 E4: did the VLM pick candidates whose predicted gain was real?

This is an *offline* analysis of the six M4-2.1 historical episodes.  It never
starts Isaac, never imports ``agent_harness``/``m2b``, and never writes a GT
number back into an online structure.  The GT mesh is read only here, after all
episodes finished.

What is computed
----------------
1. Per executed step: the chosen candidate's predicted surface / free-unknown /
   total gain, motion cost, feasibility, source, family, its rank inside the
   candidate pool, and the *actually observed* ``new_surface_voxels``.
   Spearman correlations are reported per group and pooled.
2. Selection: was the top-1 predicted-gain candidate chosen?  For the VLM groups
   the prompt order is reconstructed exactly as ``agent_harness/vlm_live.py``
   builds it (feasible-is-not-False, sort by predicted surface, truncate to 14).
3. Family-level calibration: predicted surface sum vs actual new surface sum,
   and the per-candidate actual/predicted ratio.
4. Offline local precision proxy: for each executed candidate, walk its optical
   axis, take the nearest GT surface point (offset <= 5 cm), then measure the
   fraction of final-cloud points within 3 cm of that target whose distance to
   GT is <= 2 cm.  A 6 cm radius is reported as a sensitivity check.
5. Full-cloud GT evaluation per group via ``offline_eval.metrics.evaluate_cloud``.

Outputs (default ``runs/m4_2_1/e4/``)
-------------------------------------
``per_step.csv`` (139 step_log rows, 116 executed_ok), ``candidate_pool.csv``,
``family_stats.csv``, ``prompt_stats.csv``, ``prompt_conformance.csv``,
``vlm_reason_keywords.csv``, ``local_precision.csv``,
``local_precision_summary.csv``, ``cloud_eval.csv``, ``group_summary.csv``,
``summary.json`` and five PNG figures.

Reproduce::

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\analyze_m4_2_1_e4.py \\
        --out runs\\m4_2_1\\e4

GT is read only in this script (``assets/aircraft_fuselage_s3_gt.obj``, lift
0.45 m), exactly as in the other offline evaluators.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import scipy
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from offline_eval.metrics import (  # noqa: E402
    closest_points_on_mesh,
    evaluate_cloud,
    load_gt_mesh,
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
TOLERANCES_M = (0.01, 0.02, 0.04)
LOCAL_RADIUS_M = 0.03
LOCAL_SENS_RADIUS_M = 0.06
LOCAL_TOL_M = 0.02
TARGET_MAX_OFFSET_M = 0.05
RAY_DEPTHS_M = np.arange(0.20, 1.201, 0.01)
MAX_CANDIDATES_IN_PROMPT = 14

FAMILY_ORDER = (
    "section",
    "overview",
    "high",
    "level",
    "side_low",
    "under_low",
    "direction_gap",
    "frontier_expand",
    "reliability_patch",
    "under_sampled_patch",
    "unknown",
)
FAMILY_GROUP_ORDER = ("overview_section", "local_legacy", "patch_evidence", "unknown")
FAMILY_GROUP_OF = {
    "overview": "overview_section",
    "section": "overview_section",
    "high": "local_legacy",
    "level": "local_legacy",
    "side_low": "local_legacy",
    "under_low": "local_legacy",
    "direction_gap": "patch_evidence",
    "frontier_expand": "patch_evidence",
    "reliability_patch": "patch_evidence",
    "under_sampled_patch": "patch_evidence",
}
FAMILY_COLORS = {
    "section": "#1f77b4",
    "overview": "#4c9ed9",
    "high": "#ff7f0e",
    "level": "#ffbb78",
    "side_low": "#d62728",
    "under_low": "#e377c2",
    "direction_gap": "#2ca02c",
    "frontier_expand": "#98df8a",
    "reliability_patch": "#17becf",
    "under_sampled_patch": "#9467bd",
    "unknown": "#7f7f7f",
}
GROUP_COLORS = {
    "overview_section": "#1f77b4",
    "local_legacy": "#ff7f0e",
    "patch_evidence": "#2ca02c",
    "unknown": "#7f7f7f",
}


@dataclass(frozen=True)
class Group:
    tag: str
    slug: str
    npz_stem: str
    policy: str
    kind: str  # vlm | legacy | mock
    thinking: str


GROUPS: tuple[Group, ...] = (
    Group("A0", "A0_thinking_off_20261118_175425", "A0_thinking_off", "deepseek", "vlm", "off"),
    Group("A1", "A1_thinking_low_20261118_180243", "A1_thinking_low", "deepseek", "vlm", "low"),
    Group("A2", "A2_thinking_high_20261118_181824", "A2_thinking_high", "deepseek", "vlm", "high"),
    Group("A3", "A3_thinking_max_20261118_183811", "A3_thinking_max", "deepseek", "vlm", "max"),
    Group("B0", "B0_local_greedy_20261118_192936", "B0_local_greedy", "local_greedy", "legacy", "n/a"),
    Group("B1", "B1_mock_agent_20261118_190534", "B1_mock_agent", "mock_agent", "mock", "n/a"),
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def episode_dir(group: Group) -> Path:
    return ROOT / "runs" / "m4_2" / f"m4_2_{group.slug}"


def session_dir(group: Group) -> Path:
    return (
        ROOT
        / "runs"
        / "m4_2_session"
        / "scan_session"
        / f"run_m4_2_{group.slug}"
        / f"m4_2_{group.slug}"
    )


def surface_npz(group: Group) -> Path:
    return ROOT / "runs" / "m4_2" / f"m4_2_{group.npz_stem}_surface.npz"


def family_of(candidate: Mapping[str, Any]) -> str:
    """Resolve the family from ``pool_family`` or the candidate-id prefix."""
    metadata = candidate.get("metadata") or {}
    pool_family = metadata.get("pool_family")
    if pool_family:
        return str(pool_family)
    candidate_id = str(candidate.get("candidate_id") or "")
    prefix_map = {
        "gc_dir_": "direction_gap",
        "gc_fro_": "frontier_expand",
        "gc_rel_": "reliability_patch",
        "gc_und_": "under_sampled_patch",
    }
    for prefix, family in prefix_map.items():
        if candidate_id.startswith(prefix):
            return family
    return "unknown"


def family_group_of(family: str) -> str:
    return FAMILY_GROUP_OF.get(family, "unknown")


def rank_desc(value: float, values: Sequence[float]) -> int:
    """Competition rank, 1 = largest; ties share the best rank."""
    return 1 + sum(1 for other in values if float(other) > float(value) + 1e-9)


def pct_desc(value: float, values: Sequence[float]) -> float:
    """Fraction of the pool at or below ``value`` (1.0 = pool maximum)."""
    if not values:
        return float("nan")
    return sum(1 for other in values if float(other) <= float(value) + 1e-9) / float(len(values))


def is_top1(value: float, values: Sequence[float]) -> bool:
    return bool(values) and float(value) >= float(max(values)) - 1e-9


def safe_spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    pairs = [
        (float(a), float(b))
        for a, b in zip(x, y)
        if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))
    ]
    n = len(pairs)
    if n < 3:
        return {"n": n, "rho": None, "p": None}
    a = np.asarray([p[0] for p in pairs], dtype=float)
    b = np.asarray([p[1] for p in pairs], dtype=float)
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return {"n": n, "rho": None, "p": None}
    result = spearmanr(a, b)
    rho = float(result.statistic)
    p = float(result.pvalue)
    if not math.isfinite(rho):
        return {"n": n, "rho": None, "p": None}
    return {"n": n, "rho": rho, "p": p}


def mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def snapshot_path(group: Group, step: int) -> Path | None:
    matches = sorted((session_dir(group) / "snapshots").glob(f"snap_{step:03d}_*.json"))
    if not matches:
        return None
    return matches[0]


def candidate_pool_doc(group: Group, step: int) -> dict[str, Any]:
    path = session_dir(group) / "candidates" / f"candidates_s{step:04d}.json"
    return load_json(path)


def build_prompt(snapshot: Mapping[str, Any] | None) -> tuple[list[str], list[str]]:
    """Reproduce ``agent_harness/vlm_live.py:797-805`` exactly.

    Returns ``(visible_ids, prompt_ids)`` where ``visible_ids`` is the snapshot
    candidate list and ``prompt_ids`` the top-14 feasible rows sent to the VLM.
    """
    if not snapshot:
        return [], []
    views = snapshot.get("candidate_views") or {}
    candidates = [
        c for c in (views.get("candidate_list") or []) if isinstance(c, Mapping) and c.get("candidate_id")
    ]
    visible_ids = [str(c["candidate_id"]) for c in candidates]
    feasible = [c for c in candidates if c.get("feasible") is not False]
    feasible.sort(
        key=lambda c: (
            -float(c.get("predicted_surface_gain") or 0.0),
            -float(c.get("predicted_total_gain") or 0.0),
            float(c.get("motion_cost") or 1e9),
        )
    )
    prompt_ids = [str(c["candidate_id"]) for c in feasible[:MAX_CANDIDATES_IN_PROMPT]]
    return visible_ids, prompt_ids


# --------------------------------------------------------------------------- #
# step loading
# --------------------------------------------------------------------------- #
def build_group_rows(group: Group) -> dict[str, Any]:
    loop = load_json(episode_dir(group) / "m4_2_loop.json")
    rows: list[dict[str, Any]] = []
    pools: list[dict[str, Any]] = []

    for step_row in loop.get("step_log") or []:
        step = int(step_row["step"])
        pool_doc = candidate_pool_doc(group, step)
        candidates = list(pool_doc.get("candidates") or [])
        pool_map = {str(c["candidate_id"]): c for c in candidates}
        chosen_id = str(step_row["candidate_id"])
        chosen = pool_map.get(chosen_id)
        if chosen is None:
            raise RuntimeError(
                f"{group.tag} step {step}: chosen candidate {chosen_id!r} not in "
                f"candidates_s{step:04d}.json ({len(pool_map)} candidates)"
            )

        snapshot = None
        snap_file = snapshot_path(group, step)
        if snap_file is not None:
            snapshot = load_json(snap_file)
        visible_ids, prompt_ids = build_prompt(snapshot) if group.kind == "vlm" else ([], [])

        surface_values = [
            float((c.get("expected_information_gain") or {}).get("surface_voxels") or 0.0)
            for c in candidates
        ]
        total_values = [
            float((c.get("expected_information_gain") or {}).get("total") or 0.0)
            for c in candidates
        ]
        surface_by_id = {
            str(c["candidate_id"]): float((c.get("expected_information_gain") or {}).get("surface_voxels") or 0.0)
            for c in candidates
        }
        total_by_id = {
            str(c["candidate_id"]): float((c.get("expected_information_gain") or {}).get("total") or 0.0)
            for c in candidates
        }
        feasible_ids = [str(c["candidate_id"]) for c in candidates if (c.get("motion_feasibility") or {}).get("feasible") is not False]
        feasible_surface_values = [surface_by_id[cid] for cid in feasible_ids]
        feasible_total_values = [total_by_id[cid] for cid in feasible_ids]

        gain = chosen.get("expected_information_gain") or {}
        metadata = chosen.get("metadata") or {}
        feasibility = chosen.get("motion_feasibility") or {}
        family = family_of(chosen)
        family_group = family_group_of(family)
        pred_surface = float(gain.get("surface_voxels") or 0.0)
        pred_free = float(gain.get("free_unknown_voxels") or 0.0)
        pred_total = float(gain.get("total") or 0.0)
        pred_free_used = metadata.get("free_gain_used_in_total")
        motion_cost = chosen.get("motion_cost")
        motion_cost = None if motion_cost is None else float(motion_cost)
        feasible = feasibility.get("feasible")
        status = str(step_row.get("execution_status") or "")
        executed_ok = status == "executed_ok"
        actual = int(step_row.get("new_surface_voxels") or 0)
        target_map = (snapshot or {}).get("target_map") or {}

        prompt_rank = None
        prompt_top1 = False
        prompt_size = len(prompt_ids)
        prompt_surface_pct = None
        prompt_free_pct = None
        prompt_total_pct = None
        if prompt_ids:
            if chosen_id in prompt_ids:
                prompt_rank = prompt_ids.index(chosen_id) + 1
                prompt_top1 = prompt_rank == 1
            free_by_id = {
                str(c["candidate_id"]): float((c.get("expected_information_gain") or {}).get("free_unknown_voxels") or 0.0)
                for c in candidates
            }
            prompt_surface_values = [surface_by_id[cid] for cid in prompt_ids if cid in surface_by_id]
            prompt_free_values = [free_by_id[cid] for cid in prompt_ids if cid in free_by_id]
            prompt_total_values = [total_by_id[cid] for cid in prompt_ids if cid in total_by_id]
            if prompt_surface_values:
                prompt_surface_pct = pct_desc(pred_surface, prompt_surface_values)
            if prompt_free_values:
                prompt_free_pct = pct_desc(pred_free, prompt_free_values)
            if prompt_total_values:
                prompt_total_pct = pct_desc(pred_total, prompt_total_values)

        row: dict[str, Any] = {
            "group": group.tag,
            "group_kind": group.kind,
            "policy": group.policy,
            "thinking": group.thinking,
            "step": step,
            "execution_status": status,
            "executed_ok": executed_ok,
            "candidate_id": chosen_id,
            "family": family,
            "family_group": family_group,
            "candidate_source": chosen.get("source"),
            "provider": metadata.get("provider"),
            "provenance": chosen.get("provenance") or metadata.get("provenance"),
            "pred_surface_voxels": pred_surface,
            "pred_free_unknown_voxels": pred_free,
            "pred_total_gain": pred_total,
            "pred_free_used_in_total": pred_free_used,
            "motion_cost": motion_cost,
            "feasible": None if feasible is None else bool(feasible),
            "feasible_label": "true" if feasible is True else ("false" if feasible is False else "null"),
            "standoff_m": chosen.get("standoff_m"),
            "target_patch_count": len(chosen.get("target_patch_ids") or []),
            "target_frontier_count": len(chosen.get("target_frontier_ids") or []),
            "target_region_count": len(chosen.get("target_region_ids") or []),
            "pool_size": len(candidates),
            "pool_feasible_count": len(feasible_ids),
            "pred_surface_rank_all": rank_desc(pred_surface, surface_values),
            "pred_surface_pct_all": pct_desc(pred_surface, surface_values),
            "pred_surface_rank_feasible": (
                rank_desc(pred_surface, feasible_surface_values) if chosen_id in feasible_ids else None
            ),
            "pred_surface_pct_feasible": (
                pct_desc(pred_surface, feasible_surface_values) if chosen_id in feasible_ids else None
            ),
            "top1_surface_all": is_top1(pred_surface, surface_values),
            "top1_surface_feasible": is_top1(pred_surface, feasible_surface_values),
            "pred_total_rank_all": rank_desc(pred_total, total_values),
            "pred_total_pct_all": pct_desc(pred_total, total_values),
            "top1_total_all": is_top1(pred_total, total_values),
            "prompt_rank": prompt_rank,
            "prompt_top1": prompt_top1,
            "prompt_size": prompt_size,
            "prompt_surface_pct": prompt_surface_pct,
            "prompt_free_pct": prompt_free_pct,
            "prompt_total_pct": prompt_total_pct,
            "actual_new_surface_voxels": actual,
            "actual_pred_ratio": (float(actual) / pred_surface) if executed_ok and pred_surface > 0 else None,
            "actual_rank_in_episode": None,
            "actual_pct_in_episode": None,
            "pred_minus_actual_pct": None,
            "snap_surface_voxels": target_map.get("surface_voxels"),
            "snap_done_voxels": target_map.get("done_voxels"),
            "snap_free_voxels": target_map.get("free_voxels"),
            "snap_frontier_voxels": target_map.get("frontier_voxels"),
            "snap_est_coverage": target_map.get("est_coverage"),
            "snap_accumulated_points": target_map.get("accumulated_points"),
            "map_version": step_row.get("map_version"),
            "completeness": step_row.get("completeness"),
            "reliability": step_row.get("reliability"),
            "moved": step_row.get("moved"),
            "remaining": step_row.get("remaining"),
        }
        rows.append(row)
        pools.append(
            {
                "group": group.tag,
                "step": step,
                "map_version": pool_doc.get("map_version"),
                "candidates": candidates,
                "surface_values": surface_values,
                "total_values": total_values,
                "feasible_ids": feasible_ids,
                "visible_ids": visible_ids,
                "prompt_ids": prompt_ids,
                "chosen_id": chosen_id,
                "executed_ok": executed_ok,
                "snapshot": snapshot,
            }
        )

    # Episode-relative actual-gain rank: only executed_ok rows have an observed
    # actual value.  This is NOT a within-pool counterfactual (unselected
    # candidates were never executed and have no actual gain).
    ok_rows = [r for r in rows if r["executed_ok"]]
    actual_values = [r["actual_new_surface_voxels"] for r in ok_rows]
    for row in ok_rows:
        row["actual_rank_in_episode"] = rank_desc(row["actual_new_surface_voxels"], actual_values)
        row["actual_pct_in_episode"] = pct_desc(row["actual_new_surface_voxels"], actual_values)
        row["pred_minus_actual_pct"] = row["pred_surface_pct_all"] - row["actual_pct_in_episode"]

    return {"group": group, "loop": loop, "rows": rows, "pools": pools}


# --------------------------------------------------------------------------- #
# aggregates
# --------------------------------------------------------------------------- #
def family_stats_rows(all_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    scopes: list[tuple[str, str, list[Mapping[str, Any]]]] = [("ALL", "all", list(all_rows))]
    for group in GROUPS:
        scopes.append((group.tag, "group", [r for r in all_rows if r["group"] == group.tag]))

    for scope_name, scope_kind, rows in scopes:
        for level, order in (("family", FAMILY_ORDER), ("family_group", FAMILY_GROUP_ORDER)):
            names = [name for name in order if any(r[level] == name for r in rows)]
            names += sorted({r[level] for r in rows} - set(names))
            for name in names:
                selected = [r for r in rows if r[level] == name]
                if not selected:
                    continue
                ok = [r for r in selected if r["executed_ok"]]
                pred = [float(r["pred_surface_voxels"]) for r in ok]
                actual = [float(r["actual_new_surface_voxels"]) for r in ok]
                ratios = [
                    float(a) / float(p)
                    for p, a in zip(pred, actual)
                    if p > 0.0 and math.isfinite(float(a) / float(p))
                ]
                pred_sum = float(sum(pred))
                actual_sum = float(sum(actual))
                out.append(
                    {
                        "scope": scope_kind,
                        "scope_name": scope_name,
                        "level": level,
                        "name": name,
                        "n_attempts": len(selected),
                        "n_ok": len(ok),
                        "success_rate": (len(ok) / len(selected)) if selected else None,
                        "pred_surface_sum": pred_sum,
                        "pred_surface_mean": mean(pred),
                        "pred_surface_median": median(pred),
                        "actual_sum": actual_sum,
                        "actual_mean": mean(actual),
                        "actual_median": median(actual),
                        "calibration_sum_ratio": (actual_sum / pred_sum) if pred_sum > 0 else None,
                        "calibration_median_ratio": median(ratios),
                        "n_ratio": len(ratios),
                        "n_zero_pred": sum(1 for p in pred if p <= 0.0),
                        "actual_per_attempt": (actual_sum / len(selected)) if selected else None,
                    }
                )
    return out


def prompt_stats_rows(group_data: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stats: list[dict[str, Any]] = []
    conformance: list[dict[str, Any]] = []
    family_slot = Counter()
    family_group_slot = Counter()
    top1_family = Counter()
    matrix: Counter[tuple[str, str]] = Counter()
    total_slots = 0
    total_steps = 0

    for data in group_data:
        group: Group = data["group"]
        if group.kind != "vlm":
            continue
        pool_by_step = {int(p["step"]): p for p in data["pools"]}
        group_slots = Counter()
        group_group_slots = Counter()
        group_top1 = Counter()
        n_slots = 0
        n_steps = 0
        for pool in data["pools"]:
            step = int(pool["step"])
            prompt_ids = pool["prompt_ids"]
            if not prompt_ids:
                continue
            pool_map = {str(c["candidate_id"]): c for c in pool["candidates"]}
            families = [family_of(pool_map[cid]) if cid in pool_map else "unknown" for cid in prompt_ids]
            n_steps += 1
            n_slots += len(prompt_ids)
            for fam in families:
                family_slot[fam] += 1
                family_group_slot[family_group_of(fam)] += 1
                group_slots[fam] += 1
                group_group_slots[family_group_of(fam)] += 1
            top1 = families[0] if families else "unknown"
            top1_family[top1] += 1
            group_top1[top1] += 1
            chosen = pool_map.get(pool["chosen_id"])
            chosen_family = family_of(chosen) if chosen is not None else "unknown"
            matrix[(top1, chosen_family)] += 1
        total_slots += n_slots
        total_steps += n_steps
        stats.append(
            {
                "scope": "group",
                "scope_name": group.tag,
                "n_steps_with_prompt": n_steps,
                "n_slots": n_slots,
                # filled below with normalized shares
                "slot_share_family": {},
                "slot_share_family_group": {},
                "top1_family_counts": dict(group_top1),
                "family_slot_counts": dict(group_slots),
                "family_group_slot_counts": dict(group_group_slots),
            }
        )

    for row in stats:
        row["slot_share_family"] = {
            name: (count / row["n_slots"]) for name, count in row["family_slot_counts"].items()
        } if row["n_slots"] else {}
        row["slot_share_family_group"] = {
            name: (count / row["n_slots"]) for name, count in row["family_group_slot_counts"].items()
        } if row["n_slots"] else {}

    if total_slots:
        stats.append(
            {
                "scope": "all",
                "scope_name": "ALL",
                "n_steps_with_prompt": total_steps,
                "n_slots": total_slots,
                "slot_share_family": {name: count / total_slots for name, count in family_slot.items()},
                "slot_share_family_group": {
                    name: count / total_slots for name, count in family_group_slot.items()
                },
                "top1_family_counts": dict(top1_family),
                "family_slot_counts": dict(family_slot),
                "family_group_slot_counts": dict(family_group_slot),
            }
        )

    for top1, chosen_family in sorted(matrix):
        conformance.append(
            {
                "top1_family": top1,
                "chosen_family": chosen_family,
                "n": matrix[(top1, chosen_family)],
            }
        )
    return stats, conformance


def reason_keyword_rows(group_data: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Count how often VLM decision reasons mention feasibility-related words.

    This quantifies the qualitative observation that the model skips
    ``direction_gap`` because ``feasible=null`` ("unchecked"), rather than
    because of predicted free-space gain.
    """

    keywords = ("unchecked", "feasibility", "direction_gap", "feasible", "section", "overview", "high")
    rows: list[dict[str, Any]] = []
    total = Counter()
    total_decisions = 0
    for data in group_data:
        group: Group = data["group"]
        if group.kind != "vlm":
            continue
        paths = sorted((episode_dir(group) / "vlm").glob("step_*/decision.json"))
        counts = Counter()
        n_decisions = 0
        for path in paths:
            try:
                decision = load_json(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            reason = str(decision.get("reason") or decision.get("rationale") or "").lower()
            if not reason:
                continue
            n_decisions += 1
            for keyword in keywords:
                if keyword in reason:
                    counts[keyword] += 1
        row = {"group": group.tag, "n_decisions": n_decisions}
        row.update({keyword: counts[keyword] for keyword in keywords})
        rows.append(row)
        total.update(counts)
        total_decisions += n_decisions
    if rows:
        all_row = {"group": "ALL", "n_decisions": total_decisions}
        all_row.update({keyword: total[keyword] for keyword in keywords})
        rows.append(all_row)
    return rows


def group_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    group: Group = data["group"]
    loop = data["loop"]
    rows = data["rows"]
    termination = loop.get("termination") or {}
    vlm_dir = episode_dir(group) / "vlm"
    vlm_steps: list[int] = []
    if vlm_dir.exists():
        for path in sorted(vlm_dir.glob("step_*")):
            if path.is_dir():
                try:
                    vlm_steps.append(int(path.name.split("_")[1]))
                except (IndexError, ValueError):
                    pass
    logged_steps = {int(r["step"]) for r in rows}
    rejected = sorted(set(vlm_steps) - logged_steps)
    ok = [r for r in rows if r["executed_ok"]]
    map_summary = loop.get("map_summary") or {}
    motion_costs = [float(r["motion_cost"]) for r in ok if r["motion_cost"] is not None]
    return {
        "tag": group.tag,
        "slug": group.slug,
        "policy": group.policy,
        "kind": group.kind,
        "thinking": group.thinking,
        "n_step_rows": len(rows),
        "n_ok": len(ok),
        "status_counts": dict(Counter(r["execution_status"] for r in rows)),
        "first_step": min((int(r["step"]) for r in rows), default=None),
        "last_step": max((int(r["step"]) for r in rows), default=None),
        "termination_code": termination.get("code"),
        "termination_reason": termination.get("reason"),
        "decision_steps": termination.get("decision_steps"),
        "vlm_calls": (loop.get("vlm") or {}).get("calls"),
        "vlm_step_dirs": len(vlm_steps),
        "rejected_attempt_steps": rejected,
        "actual_sum_ok": int(sum(int(r["actual_new_surface_voxels"]) for r in ok)),
        "actual_mean_ok": mean([float(r["actual_new_surface_voxels"]) for r in ok]),
        "actual_median_ok": median([float(r["actual_new_surface_voxels"]) for r in ok]),
        "pred_surface_sum_ok": float(sum(float(r["pred_surface_voxels"]) for r in ok)),
        "family_counts_ok": dict(Counter(r["family"] for r in ok)),
        "family_group_counts_ok": dict(Counter(r["family_group"] for r in ok)),
        "map_n_surface": map_summary.get("n_surface"),
        "map_n_done": map_summary.get("n_done"),
        "map_frontier_voxels": map_summary.get("n_frontier"),
        "map_est_coverage": map_summary.get("est_coverage"),
        "map_n_frames": map_summary.get("n_frames"),
        "motion_cost_sum_ok": float(sum(motion_costs)) if motion_costs else None,
        "motion_cost_mean_ok": mean(motion_costs),
        "motion_cost_n_ok": len(motion_costs),
        "final_cloud_points": None,  # filled by cloud evaluation
    }


def spearman_summary(all_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"by_group": {}, "pooled": {}, "by_family_group": {}, "standoff_vs_ratio": {}}
    specs = {
        "surface": ("pred_surface_voxels", "actual_new_surface_voxels"),
        "free_unknown": ("pred_free_unknown_voxels", "actual_new_surface_voxels"),
        "total": ("pred_total_gain", "actual_new_surface_voxels"),
    }
    for group in GROUPS:
        rows = [r for r in all_rows if r["group"] == group.tag and r["executed_ok"]]
        out["by_group"][group.tag] = {
            name: safe_spearman([r[x] for r in rows], [r[y] for r in rows])
            for name, (x, y) in specs.items()
        }
    rows = [r for r in all_rows if r["executed_ok"]]
    out["pooled"] = {name: safe_spearman([r[x] for r in rows], [r[y] for r in rows]) for name, (x, y) in specs.items()}
    for family_group in FAMILY_GROUP_ORDER:
        subset = [r for r in rows if r["family_group"] == family_group]
        if subset:
            out["by_family_group"][family_group] = {
                name: safe_spearman([r[x] for r in subset], [r[y] for r in subset])
                for name, (x, y) in specs.items()
            }
    ratios = [
        (float(r["standoff_m"]), float(r["actual_pred_ratio"]))
        for r in rows
        if r["standoff_m"] is not None and r["actual_pred_ratio"] is not None
    ]
    out["standoff_vs_ratio"] = safe_spearman([p[0] for p in ratios], [p[1] for p in ratios])
    return out


def selection_summary(all_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for group in GROUPS:
        rows = [r for r in all_rows if r["group"] == group.tag]
        ok = [r for r in rows if r["executed_ok"]]
        prompt_ok = [r for r in ok if r["prompt_rank"] is not None]
        out[group.tag] = {
            "n_attempts": len(rows),
            "n_ok": len(ok),
            "top1_surface_all_attempts": sum(bool(r["top1_surface_all"]) for r in rows),
            "top1_surface_all_attempt_rate": (sum(bool(r["top1_surface_all"]) for r in rows) / len(rows)) if rows else None,
            "top1_surface_all_ok": sum(bool(r["top1_surface_all"]) for r in ok),
            "top1_surface_all_ok_rate": (sum(bool(r["top1_surface_all"]) for r in ok) / len(ok)) if ok else None,
            "top1_surface_feasible_ok": sum(bool(r["top1_surface_feasible"]) for r in ok),
            "top1_surface_feasible_ok_rate": (
                sum(bool(r["top1_surface_feasible"]) for r in ok) / len(ok) if ok else None
            ),
            "top1_total_all_ok": sum(bool(r["top1_total_all"]) for r in ok),
            "top1_total_all_ok_rate": (sum(bool(r["top1_total_all"]) for r in ok) / len(ok)) if ok else None,
            "mean_pred_surface_pct_ok": mean([float(r["pred_surface_pct_all"]) for r in ok]),
            "mean_pred_free_pct_ok": mean([float(r["pred_free_unknown_pct_all"]) for r in ok]),
            "mean_pred_total_pct_ok": mean([float(r["pred_total_pct_all"]) for r in ok]),
            "mean_prompt_surface_pct_ok": mean(
                [float(r["prompt_surface_pct"]) for r in prompt_ok if r["prompt_surface_pct"] is not None]
            ),
            "mean_prompt_free_pct_ok": mean(
                [float(r["prompt_free_pct"]) for r in prompt_ok if r["prompt_free_pct"] is not None]
            ),
            "mean_prompt_total_pct_ok": mean(
                [float(r["prompt_total_pct"]) for r in prompt_ok if r["prompt_total_pct"] is not None]
            ),
            "median_pred_surface_rank_all_ok": median([float(r["pred_surface_rank_all"]) for r in ok]),
            "median_actual_gain_rank_ok": median([float(r["actual_rank_in_episode"]) for r in ok]),
            "median_actual_gain_pct_ok": median([float(r["actual_pct_in_episode"]) for r in ok]),
            "median_pred_minus_actual_pct_ok": median([float(r["pred_minus_actual_pct"]) for r in ok]),
            "prompt_index_counts_ok": dict(
                Counter(int(r["prompt_rank"]) for r in prompt_ok if r["prompt_rank"] is not None)
            ),
            "prompt_top1_ok": sum(bool(r["prompt_top1"]) for r in prompt_ok),
            "prompt_top1_ok_rate": (sum(bool(r["prompt_top1"]) for r in prompt_ok) / len(prompt_ok)) if prompt_ok else None,
            "prompt_index_le2_ok": sum(1 for r in prompt_ok if r["prompt_rank"] <= 2),
            "prompt_index_le2_ok_rate": (
                sum(1 for r in prompt_ok if r["prompt_rank"] <= 2) / len(prompt_ok) if prompt_ok else None
            ),
            "chosen_family_counts_ok": dict(Counter(r["family"] for r in ok)),
            "chosen_family_group_counts_ok": dict(Counter(r["family_group"] for r in ok)),
            "chosen_family_counts_attempts": dict(Counter(r["family"] for r in rows)),
        }
        # median rank difference in pool-rank units
        diffs = [
            (float(r["pred_surface_rank_all"]) - float(r["actual_rank_in_episode"]))
            for r in ok
            if r["actual_rank_in_episode"] is not None
        ]
        out[group.tag]["median_pred_rank_minus_actual_rank"] = median(diffs)
    # free percentile is added in main() because it needs a per-row column
    return out


def calibration_summary(family_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"by_family_group": {}, "by_family": {}, "by_group_family_group": {}}
    for row in family_rows:
        if row["scope"] == "all" and row["level"] == "family_group":
            out["by_family_group"][row["name"]] = dict(row)
        if row["scope"] == "all" and row["level"] == "family":
            out["by_family"][row["name"]] = dict(row)
        if row["scope"] == "group" and row["level"] == "family_group":
            out["by_group_family_group"].setdefault(row["scope_name"], {})[row["name"]] = dict(row)
    return out


# --------------------------------------------------------------------------- #
# offline GT: full cloud and local precision
# --------------------------------------------------------------------------- #
def cloud_metrics(group: Group, mesh, out_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    path = surface_npz(group)
    with np.load(path) as data:
        points = np.asarray(data["points"], dtype=float)
        map_version = np.asarray(data["map_version"]).reshape(-1).tolist() if "map_version" in data else []
    result = evaluate_cloud(points, mesh=mesh, tolerances=TOLERANCES_M)
    distances, _, _ = closest_points_on_mesh(mesh, points)
    tol_label = lambda value: f"{value:g}m"
    row = {
        "group": group.tag,
        "n_points": int(points.shape[0]),
        "map_version": map_version[0] if map_version else None,
        "gt_sample_count": result.get("gt_sample_count"),
        "recall_1cm": (result.get("recall") or {}).get(tol_label(0.01)),
        "recall_2cm": (result.get("recall") or {}).get(tol_label(0.02)),
        "recall_4cm": (result.get("recall") or {}).get(tol_label(0.04)),
        "precision_1cm": (result.get("precision") or {}).get(tol_label(0.01)),
        "precision_2cm": (result.get("precision") or {}).get(tol_label(0.02)),
        "precision_4cm": (result.get("precision") or {}).get(tol_label(0.04)),
        "f1_2cm": (result.get("f1") or {}).get(tol_label(0.02)),
        "chamfer_l1_mm": ((result.get("chamfer") or {}).get("l1_m") or 0.0) * 1000.0
        if (result.get("chamfer") or {}).get("l1_m") is not None
        else None,
        "median_gt_dist_mm": float(np.median(distances) * 1000.0) if distances.size else None,
        "mean_gt_dist_mm": float(np.mean(distances) * 1000.0) if distances.size else None,
        "p90_gt_dist_mm": float(np.percentile(distances, 90.0) * 1000.0) if distances.size else None,
        "frac_le_1cm": float(np.mean(distances <= 0.01)) if distances.size else None,
        "frac_le_2cm": float(np.mean(distances <= 0.02)) if distances.size else None,
        "frac_le_4cm": float(np.mean(distances <= 0.04)) if distances.size else None,
    }
    out_rows.append(row)
    return row, (points, distances)


def local_target(mesh, candidate: Mapping[str, Any]) -> tuple[np.ndarray | None, float | None, str | None]:
    pose = candidate.get("camera_pose_world_optical")
    if pose is None:
        return None, None, "missing camera pose"
    matrix = np.asarray(pose, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return None, None, "invalid camera pose"
    origin = matrix[:3, 3]
    axis = matrix[:3, 2]
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        return None, None, "zero optical axis"
    axis = axis / norm
    probe_points = origin[None, :] + RAY_DEPTHS_M[:, None] * axis[None, :]
    distances, closest, _ = closest_points_on_mesh(mesh, probe_points)
    if not distances.size:
        return None, None, "no GT hit"
    index = int(np.argmin(distances))
    offset = float(distances[index])
    target = np.asarray(closest[index], dtype=float)
    if not math.isfinite(offset):
        return None, None, "non-finite offset"
    return target, offset, None


def local_precision_rows(
    group_data: Sequence[Mapping[str, Any]],
    clouds: Mapping[str, tuple[np.ndarray, np.ndarray]],
    mesh,
    out_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for data in group_data:
        group: Group = data["group"]
        points, distances = clouds[group.tag]
        pool_lookup = {
            (int(p["step"]), str(c["candidate_id"])): c for p in data["pools"] for c in p["candidates"]
        }
        for row in data["rows"]:
            if not row["executed_ok"]:
                continue
            candidate = pool_lookup.get((int(row["step"]), str(row["candidate_id"])))
            target, offset, error = local_target(mesh, candidate or {})
            available = target is not None and offset is not None and offset <= TARGET_MAX_OFFSET_M
            record: dict[str, Any] = {
                "group": group.tag,
                "step": int(row["step"]),
                "candidate_id": row["candidate_id"],
                "family": row["family"],
                "family_group": row["family_group"],
                "available": available,
                "unavailable_reason": error if error else (None if available else f"offset>{TARGET_MAX_OFFSET_M:g}m"),
                "target_x": float(target[0]) if target is not None else None,
                "target_y": float(target[1]) if target is not None else None,
                "target_z": float(target[2]) if target is not None else None,
                "target_offset_m": offset,
                "n_points_3cm": None,
                "precision_3cm": None,
                "median_gt_dist_3cm_mm": None,
                "frac_le_2cm_3cm": None,
                "n_points_6cm": None,
                "precision_6cm": None,
                "median_gt_dist_6cm_mm": None,
            }
            if available:
                delta = points - target[None, :]
                radius_sq = np.einsum("ij,ij->i", delta, delta)
                for radius, suffix in ((LOCAL_RADIUS_M, "3cm"), (LOCAL_SENS_RADIUS_M, "6cm")):
                    mask = radius_sq <= (radius * radius)
                    count = int(np.count_nonzero(mask))
                    record[f"n_points_{suffix}"] = count
                    if count:
                        local_distances = distances[mask]
                        record[f"precision_{suffix}"] = float(np.mean(local_distances <= LOCAL_TOL_M))
                        record[f"median_gt_dist_{suffix}_mm"] = float(np.median(local_distances) * 1000.0)
                    else:
                        record[f"precision_{suffix}"] = None
                        record[f"median_gt_dist_{suffix}_mm"] = None
                record["frac_le_2cm_3cm"] = record["precision_3cm"]
            out_rows.append(record)
            rows.append(record)
    return rows


def local_summary_rows(local_rows: Sequence[Mapping[str, Any]], suffix: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    scopes: list[tuple[str, str, list[Mapping[str, Any]]]] = [("ALL", "all", list(local_rows))]
    for group in GROUPS:
        scopes.append((group.tag, "group", [r for r in local_rows if r["group"] == group.tag]))
    for scope_name, scope_kind, rows in scopes:
        for level, order in (("family", FAMILY_ORDER), ("family_group", FAMILY_GROUP_ORDER)):
            names = [name for name in order if any(r[level] == name for r in rows)]
            names += sorted({r[level] for r in rows} - set(names))
            for name in names:
                selected = [r for r in rows if r[level] == name]
                if not selected:
                    continue
                usable = [
                    r
                    for r in selected
                    if r["available"]
                    and r[f"n_points_{suffix}"] is not None
                    and r[f"n_points_{suffix}"] > 0
                    and r[f"precision_{suffix}"] is not None
                ]
                total_points = sum(int(r[f"n_points_{suffix}"]) for r in usable)
                correct = sum(int(r[f"n_points_{suffix}"]) * float(r[f"precision_{suffix}"]) for r in usable)
                out.append(
                    {
                        "scope": scope_kind,
                        "scope_name": scope_name,
                        "level": level,
                        "name": name,
                        "radius": "3cm" if suffix == "3cm" else "6cm",
                        "n_candidates_total": len(selected),
                        "n_candidates_usable": len(usable),
                        "n_candidates_empty": sum(
                            1 for r in selected if r["available"] and r[f"n_points_{suffix}"] == 0
                        ),
                        "n_candidates_unavailable": sum(1 for r in selected if not r["available"]),
                        "n_points": total_points,
                        "micro_precision": (correct / total_points) if total_points else None,
                        "median_precision": median([float(r[f"precision_{suffix}"]) for r in usable]),
                        "median_n_points": median([float(r[f"n_points_{suffix}"]) for r in usable]),
                    }
                )
    return out


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def figure_pred_vs_actual(rows: Sequence[Mapping[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.2))
    for ax, group in zip(axes.flat, GROUPS):
        subset = [r for r in rows if r["group"] == group.tag and r["executed_ok"]]
        for family_group in FAMILY_GROUP_ORDER:
            points = [r for r in subset if r["family_group"] == family_group]
            if not points:
                continue
            ax.scatter(
                [float(r["pred_surface_voxels"]) for r in points],
                [float(r["actual_new_surface_voxels"]) for r in points],
                s=32,
                alpha=0.78,
                color=GROUP_COLORS[family_group],
                edgecolor="white",
                linewidth=0.5,
                label=family_group,
                zorder=3,
            )
        x = [float(r["pred_surface_voxels"]) for r in subset]
        y = [float(r["actual_new_surface_voxels"]) for r in subset]
        limit = max(50.0, max(x + y) * 1.08)
        ax.plot([0, limit], [0, limit], "--", color="0.55", linewidth=1.0, zorder=1)
        stats = safe_spearman(x, y)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_title(
            f"{group.tag} ({group.policy}, {group.thinking})\n"
            f"n={stats['n']}  rho={fmt(stats['rho'], 2)}  p={fmt(stats['p'], 3)}",
            fontsize=8.5,
        )
        ax.set_xlabel("predicted surface gain (voxels)")
        ax.set_ylabel("actual new surface (voxels)")
        ax.grid(alpha=0.25, linewidth=0.6)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=GROUP_COLORS[g], label=g, markersize=6)
        for g in FAMILY_GROUP_ORDER
        if any(r["family_group"] == g for r in rows)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("E4: predicted surface gain vs actually observed new surface (executed_ok only)", fontsize=11)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    path = out_dir / "fig1_pred_vs_actual.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_family_calibration(family_rows: Sequence[Mapping[str, Any]], out_dir: Path) -> Path:
    all_family = [
        r
        for r in family_rows
        if r["scope"] == "all" and r["level"] == "family" and r["n_ok"] > 0
    ]
    names = [name for name in FAMILY_ORDER if any(r["name"] == name for r in all_family)]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    ax = axes[0]
    for index, name in enumerate(names):
        row = next(r for r in all_family if r["name"] == name)
        ratio = row["calibration_median_ratio"]
        color = FAMILY_COLORS.get(name, "#7f7f7f")
        hatch = "//" if row["n_ok"] < 5 else None
        if ratio is not None and math.isfinite(ratio):
            ax.bar(index, ratio, color=color, alpha=0.85, width=0.68, hatch=hatch, edgecolor="white")
            ax.text(
                index,
                ratio + 0.03,
                f"{ratio:.2f}\nn={row['n_ok']}" + ("*" if hatch else ""),
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.axhline(1.0, color="0.2", linestyle="--", linewidth=1.0)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("median actual / predicted surface")
    ax.set_title("(a) Per-candidate calibration ratio", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = axes[1]
    for index, name in enumerate(names):
        subset = [
            r
            for r in family_rows
            if r["scope"] == "all" and r["level"] == "family" and r["name"] == name
        ]
        # The individual per-candidate ratios are not in family_rows; use actual median
        # as the robust location and annotate the count.  This panel deliberately shows
        # the absolute yield, not another ratio.
        row = subset[0]
        hatch = "//" if row["n_ok"] < 5 else None
        ax.bar(
            index,
            row["actual_median"],
            color=FAMILY_COLORS.get(name, "#7f7f7f"),
            alpha=0.85,
            width=0.68,
            hatch=hatch,
            edgecolor="white",
        )
        if row["actual_median"] is not None:
            ax.text(
                index,
                row["actual_median"] + 4,
                f"{row['actual_median']:.0f}\nn={row['n_ok']}" + ("*" if hatch else ""),
                ha="center",
                fontsize=7,
            )
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("median actual new surface (voxels)")
    ax.set_title("(b) Realized absolute yield", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.suptitle(
        "E4: family-level predicted-vs-actual (all groups, executed_ok only; hatched * = n<5)",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out_dir / "fig2_family_calibration.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_selection(rows: Sequence[Mapping[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    ax = axes[0]
    bottoms = np.zeros(len(GROUPS))
    for family_group in FAMILY_GROUP_ORDER:
        counts = []
        for group in GROUPS:
            ok = [r for r in rows if r["group"] == group.tag and r["executed_ok"]]
            counts.append(sum(1 for r in ok if r["family_group"] == family_group))
        counts = np.asarray(counts, dtype=float)
        if counts.sum() == 0:
            continue
        ax.bar(
            range(len(GROUPS)),
            counts,
            bottom=bottoms,
            color=GROUP_COLORS[family_group],
            label=family_group,
            width=0.68,
        )
        bottoms += counts
    for index, group in enumerate(GROUPS):
        total = bottoms[index]
        ax.text(index, total + 0.8, f"n={int(total)}", ha="center", fontsize=7)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([g.tag for g in GROUPS])
    ax.set_ylabel("selected candidates (executed_ok)")
    ax.set_title("(a) Family-group share of selected candidates", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = axes[1]
    prompt_counts = Counter()
    for row in rows:
        if row["group_kind"] == "vlm" and row["executed_ok"] and row["prompt_rank"] is not None:
            prompt_counts[int(row["prompt_rank"])] += 1
    indices = list(range(1, MAX_CANDIDATES_IN_PROMPT + 1))
    values = [prompt_counts.get(index, 0) for index in indices]
    colors = ["#d62728" if index == 1 else "#1f77b4" for index in indices]
    ax.bar(indices, values, color=colors, width=0.75)
    for index, value in zip(indices, values):
        if value:
            ax.text(index, value + 0.3, str(value), ha="center", fontsize=7)
    total_prompt = sum(prompt_counts.values())
    first_prompt = prompt_counts.get(1, 0)
    le2_prompt = prompt_counts.get(1, 0) + prompt_counts.get(2, 0)
    if total_prompt:
        ax.text(
            0.98,
            0.96,
            f"row 1: {first_prompt}/{total_prompt} = {first_prompt / total_prompt:.0%}\n"
            f"row <=2: {le2_prompt}/{total_prompt} = {le2_prompt / total_prompt:.0%}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
        )
    ax.set_xlabel("prompt row (1 = first row sent to the VLM)")
    ax.set_ylabel("executed_ok choices")
    ax.set_title("(b) VLM choices concentrate on the first prompt rows", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.suptitle("E4: selection behaviour (A groups reconstruct the exact 14-row prompt)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out_dir / "fig3_selection.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_local_precision(summary: Mapping[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    groups = [name for name in FAMILY_GROUP_ORDER if name in summary["local_precision"]["by_family_group_3cm"]]
    for ax, suffix, ylim, title in (
        (axes[0], "3cm", (0.90, 1.03), "(a) 3 cm sphere, 2 cm tolerance (primary; axis from 0.90)"),
        (axes[1], "6cm", (0.70, 1.02), "(b) 6 cm sphere sensitivity"),
    ):
        for index, name in enumerate(groups):
            row = summary["local_precision"][f"by_family_group_{suffix}"][name]
            value = row["micro_precision"]
            if value is None:
                continue
            ax.bar(index, value, color=GROUP_COLORS[name], alpha=0.85, width=0.62)
            ax.text(
                index,
                value + (ylim[1] - ylim[0]) * 0.015,
                f"{value:.3f}\n{row['n_candidates_usable']} cand / {row['n_points']} pts\n"
                f"{row['n_candidates_unavailable']} no GT target",
                ha="center",
                fontsize=6.5,
            )
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=15, ha="right", fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_ylabel("fraction of local points with GT dist <= 2 cm")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.suptitle(
        "E4: local precision proxy around the selected candidate target (final cloud, offline GT)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out_dir / "fig4_local_precision.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_free_vs_surface(rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))

    ax = axes[0]
    width = 0.26
    x = np.arange(len(GROUPS))
    for offset, key, label, color in (
        (-width, "mean_pred_surface_pct_ok", "predicted surface percentile", "#1f77b4"),
        (0.0, "mean_pred_free_pct_ok", "predicted free-unknown percentile", "#2ca02c"),
        (width, "mean_pred_total_pct_ok", "predicted total percentile", "#ff7f0e"),
    ):
        values = [summary["selection"][g.tag].get(key) for g in GROUPS]
        ax.bar(x + offset, [0 if v is None else v for v in values], width=width, label=label, color=color, alpha=0.88)
    ax.axhline(0.5, color="0.25", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([g.tag for g in GROUPS])
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("mean percentile of chosen candidate in its pool")
    ax.set_title("(a) Chosen candidate's pool percentile", fontsize=10)
    handles, labels = ax.get_legend_handles_labels()
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)

    ax = axes[1]
    subset = [
        r
        for r in rows
        if r["executed_ok"] and r["actual_pred_ratio"] is not None and r["standoff_m"] is not None
    ]
    # The standoff grid is discrete (0.45/0.55/0.60 m); a tiny deterministic
    # x-jitter keeps overlapping points visible.  It is NOT measurement noise.
    jitter_rng = np.random.default_rng(0)
    for family_group in FAMILY_GROUP_ORDER:
        points = [r for r in subset if r["family_group"] == family_group]
        if not points:
            continue
        x = [float(r["standoff_m"]) for r in points]
        x = [value + float(jitter_rng.uniform(-0.004, 0.004)) for value in x]
        ax.scatter(
            x,
            [float(r["actual_pred_ratio"]) for r in points],
            s=28,
            alpha=0.72,
            color=GROUP_COLORS[family_group],
            edgecolor="white",
            linewidth=0.4,
            label=family_group,
        )
    ax.axhline(1.0, color="0.25", linestyle="--", linewidth=1.0)
    stats = summary["spearman"]["standoff_vs_ratio"]
    ax.set_xlabel("candidate standoff (m); x jitter +/-4 mm for visibility")
    ax.set_ylabel("actual / predicted surface")
    ax.set_title(
        f"(b) Farther views realize less of their prediction (rho={fmt(stats['rho'], 2)}, p={fmt(stats['p'], 3)})",
        fontsize=9,
    )
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.suptitle("E4: the VLM tracks predicted surface, not free-unknown; farther views are over-predicted", fontsize=11)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=3,
        fontsize=7,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    path = out_dir / "fig5_free_vs_surface.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/m4_2_1/e4", help="output directory (relative to project root)")
    parser.add_argument("--gt", default="assets/aircraft_fuselage_s3_gt.obj", help="GT mesh path")
    parser.add_argument("--lift", type=float, default=0.45, help="GT mesh lift in metres")
    args = parser.parse_args(argv)

    started = time.time()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_path = Path(args.gt)
    if not gt_path.is_absolute():
        gt_path = ROOT / gt_path
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)
    mesh = load_gt_mesh(str(gt_path), lift_m=float(args.lift))

    print(f"[e4] GT mesh: {gt_path} lift={args.lift} verts={len(mesh.vertices)} faces={len(mesh.faces)}")
    group_data = []
    for group in GROUPS:
        data = build_group_rows(group)
        group_data.append(data)
        ok = [r for r in data["rows"] if r["executed_ok"]]
        print(
            f"[e4] {group.tag}: steps={len(data['rows'])} ok={len(ok)} "
            f"sum_actual={sum(int(r['actual_new_surface_voxels']) for r in ok)}"
        )

    all_rows = [r for data in group_data for r in data["rows"]]
    # Per-row free-unknown percentile, needed by the selection summary.
    for data in group_data:
        for pool in data["pools"]:
            pool_map = {str(c["candidate_id"]): c for c in pool["candidates"]}
            values = [
                float((c.get("expected_information_gain") or {}).get("free_unknown_voxels") or 0.0)
                for c in pool["candidates"]
            ]
            chosen_free = float(
                (pool_map[pool["chosen_id"]].get("expected_information_gain") or {}).get("free_unknown_voxels") or 0.0
            )
            for row in data["rows"]:
                if int(row["step"]) == int(pool["step"]):
                    row["pred_free_unknown_pct_all"] = pct_desc(chosen_free, values)

    # ---- CSV: per step ---------------------------------------------------- #
    per_step_fields = [
        "group",
        "group_kind",
        "policy",
        "thinking",
        "step",
        "execution_status",
        "executed_ok",
        "candidate_id",
        "family",
        "family_group",
        "candidate_source",
        "provider",
        "provenance",
        "pred_surface_voxels",
        "pred_free_unknown_voxels",
        "pred_total_gain",
        "pred_free_used_in_total",
        "motion_cost",
        "feasible",
        "feasible_label",
        "standoff_m",
        "target_patch_count",
        "target_frontier_count",
        "target_region_count",
        "pool_size",
        "pool_feasible_count",
        "pred_surface_rank_all",
        "pred_surface_pct_all",
        "pred_surface_rank_feasible",
        "pred_surface_pct_feasible",
        "pred_free_unknown_pct_all",
        "pred_total_pct_all",
        "top1_surface_all",
        "top1_surface_feasible",
        "top1_total_all",
        "prompt_rank",
        "prompt_top1",
        "prompt_size",
        "prompt_surface_pct",
        "prompt_free_pct",
        "prompt_total_pct",
        "actual_new_surface_voxels",
        "actual_pred_ratio",
        "actual_rank_in_episode",
        "actual_pct_in_episode",
        "pred_minus_actual_pct",
        "snap_surface_voxels",
        "snap_done_voxels",
        "snap_free_voxels",
        "snap_frontier_voxels",
        "snap_est_coverage",
        "snap_accumulated_points",
        "map_version",
        "completeness",
        "reliability",
        "moved",
        "remaining",
    ]
    write_csv(out_dir / "per_step.csv", all_rows, per_step_fields)

    # ---- CSV: every candidate in every pool ------------------------------- #
    pool_fields = [
        "group",
        "step",
        "map_version",
        "candidate_id",
        "family",
        "family_group",
        "candidate_source",
        "provider",
        "pred_surface_voxels",
        "pred_free_unknown_voxels",
        "pred_total_gain",
        "motion_cost",
        "feasible",
        "standoff_m",
        "target_patch_count",
        "target_frontier_count",
        "target_region_count",
        "pool_size",
        "pred_surface_rank_all",
        "pred_surface_pct_all",
        "pred_total_rank_all",
        "in_snapshot",
        "in_prompt",
        "prompt_rank",
        "chosen",
        "chosen_executed_ok",
        "actual_new_surface_voxels",
    ]
    pool_rows: list[dict[str, Any]] = []
    for data in group_data:
        group: Group = data["group"]
        for pool in data["pools"]:
            pool_map = {str(c["candidate_id"]): c for c in pool["candidates"]}
            visible = set(pool["visible_ids"])
            prompt = set(pool["prompt_ids"])
            prompt_rank = {cid: index + 1 for index, cid in enumerate(pool["prompt_ids"])}
            surface_values = pool["surface_values"]
            total_values = pool["total_values"]
            for candidate in pool["candidates"]:
                cid = str(candidate["candidate_id"])
                gain = candidate.get("expected_information_gain") or {}
                metadata = candidate.get("metadata") or {}
                feasibility = candidate.get("motion_feasibility") or {}
                chosen = cid == pool["chosen_id"]
                chosen_row = next((r for r in data["rows"] if int(r["step"]) == int(pool["step"])), None)
                pool_rows.append(
                    {
                        "group": group.tag,
                        "step": int(pool["step"]),
                        "map_version": pool["map_version"],
                        "candidate_id": cid,
                        "family": family_of(candidate),
                        "family_group": family_group_of(family_of(candidate)),
                        "candidate_source": candidate.get("source"),
                        "provider": metadata.get("provider"),
                        "pred_surface_voxels": float(gain.get("surface_voxels") or 0.0),
                        "pred_free_unknown_voxels": float(gain.get("free_unknown_voxels") or 0.0),
                        "pred_total_gain": float(gain.get("total") or 0.0),
                        "motion_cost": candidate.get("motion_cost"),
                        "feasible": feasibility.get("feasible"),
                        "standoff_m": candidate.get("standoff_m"),
                        "target_patch_count": len(candidate.get("target_patch_ids") or []),
                        "target_frontier_count": len(candidate.get("target_frontier_ids") or []),
                        "target_region_count": len(candidate.get("target_region_ids") or []),
                        "pool_size": len(pool["candidates"]),
                        "pred_surface_rank_all": rank_desc(float(gain.get("surface_voxels") or 0.0), surface_values),
                        "pred_surface_pct_all": pct_desc(float(gain.get("surface_voxels") or 0.0), surface_values),
                        "pred_total_rank_all": rank_desc(float(gain.get("total") or 0.0), total_values),
                        "in_snapshot": cid in visible,
                        "in_prompt": cid in prompt,
                        "prompt_rank": prompt_rank.get(cid),
                        "chosen": chosen,
                        "chosen_executed_ok": bool(chosen and chosen_row and chosen_row["executed_ok"]),
                        "actual_new_surface_voxels": (
                            int(chosen_row["actual_new_surface_voxels"])
                            if chosen and chosen_row and chosen_row["executed_ok"]
                            else None
                        ),
                    }
                )
    write_csv(out_dir / "candidate_pool.csv", pool_rows, pool_fields)

    # ---- family statistics ------------------------------------------------ #
    family_rows = family_stats_rows(all_rows)
    family_fields = [
        "scope",
        "scope_name",
        "level",
        "name",
        "n_attempts",
        "n_ok",
        "success_rate",
        "pred_surface_sum",
        "pred_surface_mean",
        "pred_surface_median",
        "actual_sum",
        "actual_mean",
        "actual_median",
        "calibration_sum_ratio",
        "calibration_median_ratio",
        "n_ratio",
        "n_zero_pred",
        "actual_per_attempt",
    ]
    write_csv(out_dir / "family_stats.csv", family_rows, family_fields)

    # ---- prompt statistics ------------------------------------------------ #
    prompt_rows, conformance_rows = prompt_stats_rows(group_data)
    if prompt_rows:
        prompt_fields = [
            "scope",
            "scope_name",
            "n_steps_with_prompt",
            "n_slots",
            "slot_share_family",
            "slot_share_family_group",
            "top1_family_counts",
            "family_slot_counts",
            "family_group_slot_counts",
        ]
        # Dict cells are JSON-encoded so the CSV stays rectangular.
        encoded_prompt_rows = []
        for row in prompt_rows:
            encoded = dict(row)
            for key in ("slot_share_family", "slot_share_family_group", "top1_family_counts", "family_slot_counts", "family_group_slot_counts"):
                encoded[key] = json.dumps(encoded[key], ensure_ascii=False, sort_keys=True)
            encoded_prompt_rows.append(encoded)
        write_csv(out_dir / "prompt_stats.csv", encoded_prompt_rows, prompt_fields)
        write_csv(
            out_dir / "prompt_conformance.csv",
            conformance_rows,
            ["top1_family", "chosen_family", "n"],
        )
    reason_rows = reason_keyword_rows(group_data)
    write_csv(
        out_dir / "vlm_reason_keywords.csv",
        reason_rows,
        [
            "group",
            "n_decisions",
            "unchecked",
            "feasibility",
            "direction_gap",
            "feasible",
            "section",
            "overview",
            "high",
        ],
    )

    # ---- selection / spearman / calibration summaries --------------------- #
    spearman = spearman_summary(all_rows)
    selection = selection_summary(all_rows)
    calibration = calibration_summary(family_rows)

    # ---- cloud evaluation + local precision ------------------------------- #
    cloud_rows: list[dict[str, Any]] = []
    clouds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for group in GROUPS:
        row, cloud = cloud_metrics(group, mesh, cloud_rows)
        clouds[group.tag] = cloud
        print(
            f"[e4] cloud {group.tag}: n={row['n_points']} median_gt={fmt(row['median_gt_dist_mm'], 2)} mm "
            f"frac<=2cm={fmt(row['frac_le_2cm'], 3)}"
        )
    cloud_fields = [
        "group",
        "n_points",
        "map_version",
        "gt_sample_count",
        "recall_1cm",
        "recall_2cm",
        "recall_4cm",
        "precision_1cm",
        "precision_2cm",
        "precision_4cm",
        "f1_2cm",
        "chamfer_l1_mm",
        "median_gt_dist_mm",
        "mean_gt_dist_mm",
        "p90_gt_dist_mm",
        "frac_le_1cm",
        "frac_le_2cm",
        "frac_le_4cm",
    ]
    write_csv(out_dir / "cloud_eval.csv", cloud_rows, cloud_fields)

    local_rows: list[dict[str, Any]] = []
    local_precision = local_precision_rows(group_data, clouds, mesh, local_rows)
    local_fields = [
        "group",
        "step",
        "candidate_id",
        "family",
        "family_group",
        "available",
        "unavailable_reason",
        "target_x",
        "target_y",
        "target_z",
        "target_offset_m",
        "n_points_3cm",
        "precision_3cm",
        "median_gt_dist_3cm_mm",
        "frac_le_2cm_3cm",
        "n_points_6cm",
        "precision_6cm",
        "median_gt_dist_6cm_mm",
    ]
    write_csv(out_dir / "local_precision.csv", local_rows, local_fields)
    local_summary = local_summary_rows(local_rows, "3cm") + local_summary_rows(local_rows, "6cm")
    local_summary_fields = [
        "scope",
        "scope_name",
        "level",
        "name",
        "radius",
        "n_candidates_total",
        "n_candidates_usable",
        "n_candidates_empty",
        "n_candidates_unavailable",
        "n_points",
        "micro_precision",
        "median_precision",
        "median_n_points",
    ]
    write_csv(out_dir / "local_precision_summary.csv", local_summary, local_summary_fields)

    # ---- summary.json ----------------------------------------------------- #
    group_summaries = {data["group"].tag: group_summary(data) for data in group_data}
    cloud_by_group = {row["group"]: row for row in cloud_rows}
    for row in cloud_rows:
        group_summaries[row["group"]]["final_cloud_points"] = row["n_points"]
        group_summaries[row["group"]]["final_cloud_median_gt_mm"] = row["median_gt_dist_mm"]
        group_summaries[row["group"]]["final_cloud_frac_le_2cm"] = row["frac_le_2cm"]

    summary_rows = []
    for group in GROUPS:
        gs = group_summaries[group.tag]
        cl = cloud_by_group.get(group.tag, {})
        summary_rows.append(
            {
                "group": group.tag,
                "policy": group.policy,
                "kind": group.kind,
                "thinking": group.thinking,
                "n_attempts": gs["n_step_rows"],
                "n_ok": gs["n_ok"],
                "status_ok": gs["status_counts"].get("executed_ok", 0),
                "status_infeasible": gs["status_counts"].get("infeasible", 0),
                "status_failed": gs["status_counts"].get("execution_failed", 0),
                "actual_sum_ok": gs["actual_sum_ok"],
                "actual_mean_ok": gs["actual_mean_ok"],
                "actual_median_ok": gs["actual_median_ok"],
                "pred_surface_sum_ok": gs["pred_surface_sum_ok"],
                "motion_cost_sum_ok": gs["motion_cost_sum_ok"],
                "map_n_surface": gs["map_n_surface"],
                "map_n_done": gs["map_n_done"],
                "map_frontier_voxels": gs["map_frontier_voxels"],
                "map_est_coverage": gs["map_est_coverage"],
                "map_n_frames": gs["map_n_frames"],
                "cloud_n_points": cl.get("n_points"),
                "cloud_recall_2cm": cl.get("recall_2cm"),
                "cloud_precision_2cm": cl.get("precision_2cm"),
                "cloud_f1_2cm": cl.get("f1_2cm"),
                "cloud_median_gt_mm": cl.get("median_gt_dist_mm"),
                "cloud_frac_le_2cm": cl.get("frac_le_2cm"),
                "cloud_chamfer_l1_mm": cl.get("chamfer_l1_mm"),
                "termination_code": gs["termination_code"],
            }
        )
    write_csv(
        out_dir / "group_summary.csv",
        summary_rows,
        [
            "group",
            "policy",
            "kind",
            "thinking",
            "n_attempts",
            "n_ok",
            "status_ok",
            "status_infeasible",
            "status_failed",
            "actual_sum_ok",
            "actual_mean_ok",
            "actual_median_ok",
            "pred_surface_sum_ok",
            "motion_cost_sum_ok",
            "map_n_surface",
            "map_n_done",
            "map_frontier_voxels",
            "map_est_coverage",
            "map_n_frames",
            "cloud_n_points",
            "cloud_recall_2cm",
            "cloud_precision_2cm",
            "cloud_f1_2cm",
            "cloud_median_gt_mm",
            "cloud_frac_le_2cm",
            "cloud_chamfer_l1_mm",
            "termination_code",
        ],
    )

    local_by_group = {}
    for radius in ("3cm", "6cm"):
        local_by_group[radius] = {
            row["name"]: {
                "name": row["name"],
                "n_candidates_usable": row["n_candidates_usable"],
                "n_candidates_unavailable": row["n_candidates_unavailable"],
                "n_points": row["n_points"],
                "micro_precision": row["micro_precision"],
                "median_precision": row["median_precision"],
            }
            for row in local_summary
            if row["scope"] == "all" and row["level"] == "family_group" and row["radius"] == radius
        }
    local_by_family = {}
    for radius in ("3cm", "6cm"):
        local_by_family[radius] = {
            row["name"]: {
                "n_candidates_usable": row["n_candidates_usable"],
                "n_points": row["n_points"],
                "micro_precision": row["micro_precision"],
                "median_precision": row["median_precision"],
            }
            for row in local_summary
            if row["scope"] == "all" and row["level"] == "family" and row["radius"] == radius
        }

    summary = {
        "schema": "m4_2_1.e4.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "D:\\isaac\\sim62\\Scripts\\python.exe scripts\\analyze_m4_2_1_e4.py --out runs\\m4_2_1\\e4",
        "root": str(ROOT),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gt": {
            "path": str(gt_path),
            "lift_m": float(args.lift),
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "bounds": np.asarray(mesh.bounds, dtype=float).tolist(),
        },
        "groups": group_summaries,
        "spearman": spearman,
        "selection": selection,
        "calibration": calibration,
        "prompt": {
            "source": "agent_harness/vlm_live.py:797-805 (feasible is not False; sort -surface, -total, +motion_cost; top 14)",
            "max_candidates_in_prompt": MAX_CANDIDATES_IN_PROMPT,
            "rows": prompt_rows,
            "conformance": conformance_rows,
            "reason_keywords": reason_rows,
        },
        "local_precision": {
            "definition": (
                "offline GT proxy: walk the selected candidate's optical axis, take the nearest GT "
                "surface point (offset <= 5 cm), then measure the fraction of final-cloud points "
                "within 3 cm (primary) / 6 cm (sensitivity) of that target whose GT distance <= 2 cm"
            ),
            "radius_m": LOCAL_RADIUS_M,
            "sensitivity_radius_m": LOCAL_SENS_RADIUS_M,
            "tolerance_m": LOCAL_TOL_M,
            "target_max_offset_m": TARGET_MAX_OFFSET_M,
            "by_family_group_3cm": local_by_group["3cm"],
            "by_family_group_6cm": local_by_group["6cm"],
            "by_family_3cm": local_by_family["3cm"],
            "by_family_6cm": local_by_family["6cm"],
            "rows": local_summary,
        },
        "cloud_eval": {row["group"]: row for row in cloud_rows},
        "notes": [
            "Actual gain is step_log.new_surface_voxels; non-executed steps are excluded from correlation.",
            "The candidate pool JSON has surface_voxels and free_unknown_voxels only; there is no separate unknown field.",
            "Selected candidates' actual rank is relative to executed steps in the same episode, not a within-pool counterfactual.",
            "GT is read only in this analysis script; no online file is modified.",
        ],
    }

    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, default=json_default)

    # ---- figures ---------------------------------------------------------- #
    figures = [
        figure_pred_vs_actual(all_rows, out_dir),
        figure_family_calibration(family_rows, out_dir),
        figure_selection(all_rows, out_dir),
        figure_local_precision(summary, out_dir),
        figure_free_vs_surface(all_rows, summary, out_dir),
    ]

    # ---- console digest --------------------------------------------------- #
    print("\n[e4] Spearman, predicted surface vs actual new surface (executed_ok):")
    for group in GROUPS:
        stats = spearman["by_group"][group.tag]["surface"]
        print(
            f"  {group.tag}: n={stats['n']:3d} rho={fmt(stats['rho'], 3):>7} p={fmt(stats['p'], 4):>8}"
        )
    pooled = spearman["pooled"]["surface"]
    print(f"  ALL: n={pooled['n']:3d} rho={fmt(pooled['rho'], 3):>7} p={fmt(pooled['p'], 4):>8}")

    print("\n[e4] Selection (executed_ok):")
    for group in GROUPS:
        sel = selection[group.tag]
        print(
            f"  {group.tag}: top1_surface={sel['top1_surface_all_ok']}/{sel['n_ok']} "
            f"top1_feasible={sel['top1_surface_feasible_ok']}/{sel['n_ok']} "
            f"prompt_index0={sel['prompt_top1_ok']}/{sel['n_ok']} "
            f"mean_pct(surface/free/total)="
            f"{fmt(sel['mean_pred_surface_pct_ok'], 2)}/{fmt(sel['mean_pred_free_pct_ok'], 2)}/"
            f"{fmt(sel['mean_pred_total_pct_ok'], 2)}"
        )

    print("\n[e4] Family calibration (all groups, executed_ok):")
    for name, row in calibration["by_family"].items():
        print(
            f"  {name:20s} n={row['n_ok']:3d} sum_pred={row['pred_surface_sum']:7.0f} "
            f"sum_actual={row['actual_sum']:6.0f} ratio={fmt(row['calibration_sum_ratio'], 3):>6} "
            f"median_ratio={fmt(row['calibration_median_ratio'], 3):>6}"
        )

    print("\n[e4] Local precision (3 cm sphere, 2 cm tolerance, micro):")
    for name in FAMILY_GROUP_ORDER:
        row = local_by_group["3cm"].get(name)
        if row is None:
            continue
        print(
            f"  {name:18s} {fmt(row['micro_precision'], 4):>7} "
            f"(median {fmt(row['median_precision'], 4)}, n={row['n_candidates_usable']}, "
            f"pts={row['n_points']}, no_gt_target={row['n_candidates_unavailable']})"
        )

    print(f"\n[e4] wrote {out_dir}")
    for path in figures:
        print(f"  figure: {path.name}")
    print(f"[e4] elapsed {time.time() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
