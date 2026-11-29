"""Offline GT evaluation of a recorded scan for Completion-Gate calibration.

Reads a recorded episode (M4-2.2A layout: snapshots + per-step maps), computes
the GT reconstruction metrics of the map each snapshot describes, and joins
them with the online evidence metrics of that snapshot.

Ground truth is read here and nowhere else: this script is offline analysis.

Mapping convention
------------------
Snapshot ``N`` (decision step N) is built on map version N+1.  The map it
describes is:

* snapshot 0            -> ``steps/step_0000/reconstruction/map_before.npz``
* snapshot N (N >= 1)   -> ``steps/step_{N-1:04d}/reconstruction/map_after.npz``

The GT metrics are the same ones used by ``compare_m4_2_1_clouds.py`` and the
M2-B4 evaluation: GT samples -> nearest SURFACE voxel centre (recall), SURFACE
voxel centres -> nearest GT triangle (precision).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_GT = ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
DEFAULT_GT_LIFT = 0.45
DEFAULT_SAMPLES = 8000
TOLERANCES = (0.01, 0.02, 0.04)


def _value(entry: Any) -> float | None:
    """Read a metric value from a bare number or a MetricValue-like mapping."""

    if isinstance(entry, Mapping):
        if str(entry.get("availability", "available")) == "unavailable":
            return None
        value = entry.get("value")
    else:
        value = entry
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _metric(snapshot: Mapping[str, Any], family: str, name: str) -> float | None:
    block = (snapshot.get("reconstruction_evidence") or {}).get(family) or {}
    return _value(block.get(name))


def _candidate_stats(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    candidates = ((snapshot.get("candidate_views") or {}).get("candidate_list")) or []
    feasible = [c for c in candidates if c.get("feasible") is True]
    gains = [
        float((c.get("expected_information_gain") or {}).get("surface_voxels") or 0.0)
        for c in feasible
    ]
    totals = [
        float((c.get("expected_information_gain") or {}).get("total") or 0.0)
        for c in feasible
    ]
    return {
        "candidate_count": len(candidates),
        "feasible_count": len(feasible),
        "max_feasible_surface_gain": max(gains) if gains else None,
        "max_feasible_total_gain": max(totals) if totals else None,
    }


def _surface_points(path: pathlib.Path) -> np.ndarray:
    """SURFACE voxel centres of a recorded target map (state == 2)."""

    data = np.load(path)
    state = np.asarray(data["state"])
    dims = [int(v) for v in np.asarray(data["dims"]).reshape(-1)]
    lo = [float(v) for v in np.asarray(data["lo_m"]).reshape(-1)]
    res = float(np.asarray(data["res_m"]).reshape(-1)[0])
    if len(dims) != 3:
        raise ValueError(f"{path}: dims must have 3 entries, got {dims}")
    nx, ny, nz = dims
    if nx * ny * nz != state.size:
        raise ValueError(f"{path}: dims {dims} do not match state size {state.size}")
    index = np.flatnonzero(state == 2)
    iz = index % nz
    iy = (index // nz) % ny
    ix = index // (ny * nz)
    return np.stack(
        [
            lo[0] + (ix + 0.5) * res,
            lo[1] + (iy + 0.5) * res,
            lo[2] + (iz + 0.5) * res,
        ],
        axis=1,
    ).astype(np.float64)


def _map_for_snapshot(episode: pathlib.Path, step: int, map_version: int, snapshots: list[pathlib.Path]) -> pathlib.Path:
    if step == 0:
        return episode / "steps" / "step_0000" / "reconstruction" / "map_before.npz"
    candidate = episode / "steps" / f"step_{step - 1:04d}" / "reconstruction" / "map_after.npz"
    if candidate.is_file():
        return candidate
    # Fall back to the previous snapshot's own recorded map_before (same version).
    return episode / "steps" / f"step_{step:04d}" / "reconstruction" / "map_before.npz"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", required=True, help="episode directory containing snapshots/ and steps/")
    parser.add_argument("--out", default=None, help="output directory (default: <episode>/gt_calibration)")
    parser.add_argument("--gt", default=str(DEFAULT_GT))
    parser.add_argument("--gt-lift", type=float, default=DEFAULT_GT_LIFT)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--no-precision", action="store_true", help="skip the mesh nearest-point precision")
    parser.add_argument("--target-recall-2cm", type=float, default=0.95)
    parser.add_argument("--target-recall-4cm", type=float, default=0.98)
    parser.add_argument("--target-precision-2cm", type=float, default=0.85)
    args = parser.parse_args()

    episode = pathlib.Path(args.episode)
    if not episode.is_absolute():
        episode = (ROOT / episode).resolve()
    out = pathlib.Path(args.out) if args.out else episode / "gt_calibration"
    out.mkdir(parents=True, exist_ok=True)

    from offline_eval.metrics import closest_points_on_mesh, load_gt_mesh, sample_gt_surface

    mesh = load_gt_mesh(args.gt, lift_m=args.gt_lift)
    gt_points, gt_meta = sample_gt_surface(mesh, count=args.samples)
    gt_points = np.asarray(gt_points, dtype=np.float64)

    snapshots = sorted((episode / "snapshots").glob("snap_*.json"))
    if not snapshots:
        raise SystemExit(f"no snapshots under {episode}")

    rows: list[dict[str, Any]] = []
    for snapshot_path in snapshots:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        meta = snapshot.get("metadata") or {}
        step = int(meta.get("decision_step", -1))
        map_version = int(meta.get("map_version", -1))
        map_path = _map_for_snapshot(episode, step, map_version, snapshots)
        if not map_path.is_file():
            print(f"[warn] step {step}: map not found: {map_path}", file=sys.stderr)
            continue
        surface = _surface_points(map_path)

        tree = cKDTree(surface) if len(surface) else None
        recall: dict[str, float | None] = {}
        for tol in TOLERANCES:
            recall[f"{tol:.2f}"] = (
                float((tree.query(gt_points, k=1)[0] <= tol).mean()) if tree is not None else 0.0
            )
        precision: dict[str, float | None] = {}
        if not args.no_precision and len(surface):
            distances, _, _ = closest_points_on_mesh(mesh, surface)
            for tol in TOLERANCES:
                precision[f"{tol:.2f}"] = float((distances <= tol).mean())
        else:
            for tol in TOLERANCES:
                precision[f"{tol:.2f}"] = None

        exploration = snapshot.get("reconstruction_evidence", {}).get("exploration") or {}
        progress = (snapshot.get("agent_history") or {}).get("exploration_progress") or {}
        stats = _candidate_stats(snapshot)
        row = {
            "step": step,
            "map_version": map_version,
            "snapshot_id": str(meta.get("snapshot_id", "")),
            "surface_count": int(len(surface)),
            "completeness_score": _metric(snapshot, "completeness", "completeness_score"),
            "boundary_fraction": _metric(snapshot, "completeness", "boundary_fraction"),
            "direction_coverage": _metric(snapshot, "completeness", "direction_coverage"),
            "well_observed_patch_fraction": _metric(
                snapshot, "completeness", "well_observed_patch_fraction"
            ),
            "patch_count": _metric(snapshot, "completeness", "patch_count"),
            "undone_surface_fraction": _metric(snapshot, "exploration", "undone_surface_fraction"),
            "unexplored_direction_fraction": _metric(
                snapshot, "exploration", "unexplored_direction_fraction"
            ),
            "surface_frontier_voxels": _metric(snapshot, "exploration", "surface_frontier_voxels"),
            "free_unknown_frontier_voxels": _metric(
                snapshot, "exploration", "free_unknown_frontier_voxels"
            ),
            "reliability_score": _metric(snapshot, "reliability", "reliability_score"),
            "unreliable_patch_fraction": _metric(
                snapshot, "reliability", "unreliable_patch_fraction"
            ),
            "done_voxels": progress.get("done_voxels"),
            "surface_voxels_progress": progress.get("surface_voxels"),
            "est_coverage": progress.get("est_coverage"),
            **stats,
            "recall_1cm": recall["0.01"],
            "recall_2cm": recall["0.02"],
            "recall_4cm": recall["0.04"],
            "precision_1cm": precision["0.01"],
            "precision_2cm": precision["0.02"],
            "precision_4cm": precision["0.04"],
        }
        complete = (
            (row["recall_2cm"] or 0.0) >= args.target_recall_2cm
            and (row["recall_4cm"] or 0.0) >= args.target_recall_4cm
            and (
                row["precision_2cm"] is None
                or row["precision_2cm"] >= args.target_precision_2cm
            )
        )
        row["label_complete"] = bool(complete)
        rows.append(row)
        print(
            f"step {step:3d} map v{map_version:3d} surf={len(surface):5d} "
            f"recall@2={row['recall_2cm']:.3f} @4={row['recall_4cm']:.3f} "
            f"prec@2={(row['precision_2cm'] if row['precision_2cm'] is not None else float('nan')):.3f} "
            f"comp={row['completeness_score']} undone={row['undone_surface_fraction']} "
            f"label={row['label_complete']}",
            flush=True,
        )

    csv_path = out / "completion_calibration_steps.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "episode": str(episode),
        "gt": str(args.gt),
        "gt_lift_m": float(args.gt_lift),
        "gt_samples": int(args.samples),
        "gt_meta": gt_meta,
        "targets": {
            "recall_2cm": float(args.target_recall_2cm),
            "recall_4cm": float(args.target_recall_4cm),
            "precision_2cm": float(args.target_precision_2cm),
        },
        "rows": len(rows),
        "first_complete_step": next((r["step"] for r in rows if r["label_complete"]), None),
        "final": rows[-1] if rows else None,
    }
    (out / "completion_calibration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("rows", "first_complete_step")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
