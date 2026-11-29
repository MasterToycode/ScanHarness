"""Evaluate the M3-2 Batch 2.1 ablation arms (offline; GT is read here only).

Each arm is one 12-step Isaac episode that differs only in ``pool_share`` (the
fraction of the 72-candidate budget taken from the M2-B4 legacy view pool).

For every arm this script reports:

* reconstruction metrics from :mod:`offline_eval.metrics`
  (recall / precision / F1 at 1-2-4 cm, bidirectional distances, Chamfer,
  estimated-normal consistency);
* candidate-pool statistics (source and provenance composition, feasibility);
* motion statistics (outcomes, position error, base path, wall time);
* policy behaviour (selected provenance, viewpoint reuse, patch switching).

Nothing here is imported by the online loop, so the GT red line is intact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_GT = ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
DEFAULT_LIFT_M = 0.45
DEFAULT_GT_CACHE = ROOT / "runs" / "m3_2_batch2" / "gt_samples_8000.npy"
SURFACE_KEYS = ("surface_points", "points", "centres", "centers")
DUPLICATE_POSITION_M = 0.10
DUPLICATE_ANGLE_DEG = 10.0


def load_surface(path: Path) -> np.ndarray:
    with np.load(path) as data:
        key = next((name for name in SURFACE_KEYS if name in data), None)
        if key is None:
            raise KeyError(f"{path} has no surface key (looked for {SURFACE_KEYS})")
        return np.asarray(data[key], dtype=np.float64)


def estimate_normals(points: np.ndarray, *, k: int = 12) -> np.ndarray:
    """Local-PCA normals.  Estimated, not a sensor product -- always labelled."""

    from scipy.spatial import cKDTree

    if len(points) < 3:
        return np.zeros((len(points), 3), dtype=np.float64)
    tree = cKDTree(points)
    kk = min(int(k), len(points))
    _, indices = tree.query(points, k=kk)
    normals = np.zeros_like(points)
    for index, neighbours in enumerate(indices):
        block = points[np.atleast_1d(neighbours)]
        centred = block - block.mean(axis=0)
        try:
            _, _, vh = np.linalg.svd(centred, full_matrices=False)
        except np.linalg.LinAlgError:  # pragma: no cover - degenerate patch
            normals[index] = (0.0, 0.0, 1.0)
            continue
        normal = vh[-1]
        norm = float(np.linalg.norm(normal))
        normals[index] = normal / norm if norm > 1e-12 else (0.0, 0.0, 1.0)
    return normals


def load_loop_episode(episode_dir: Path) -> dict[str, Any] | None:
    payload_path = episode_dir / "batch2_loop.json"
    if not payload_path.exists():
        return None
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    loop = payload.get("loop") or {}
    steps = loop.get("steps") or []
    rows: list[dict[str, Any]] = []
    for step in steps:
        execution = step.get("execution") or {}
        detail = execution.get("detail") or {}
        rows.append(
            {
                "step": int(step.get("step", 0)),
                "outcome": step.get("outcome"),
                "action": step.get("action"),
                "candidate_id": step.get("candidate_id"),
                "wall_time_s": float(step.get("wall_time_s", 0.0) or 0.0),
                "position_error_m": execution.get("position_error_m"),
                "base_path_length_m": detail.get("base_path_length_m"),
                "map_version_after": step.get("map_version_after"),
                "observation_id": step.get("observation_id"),
                "reached_camera_pose": (execution.get("reached_camera_pose_world_optical")),
            }
        )
    errors = [
        float(row["position_error_m"])
        for row in rows
        if isinstance(row["position_error_m"], (int, float))
    ]
    paths = [
        float(row["base_path_length_m"])
        for row in rows
        if isinstance(row["base_path_length_m"], (int, float))
    ]
    walls = [float(row["wall_time_s"]) for row in rows]
    summary = {
        "policy": payload.get("policy") or loop.get("policy"),
        "steps_run": len(rows),
        "max_steps": payload.get("max_steps"),
        "stop_code": (payload.get("termination") or {}).get("code"),
        "stop_reasons": (payload.get("termination") or {}).get("reasons"),
        "map_summary": payload.get("map_summary") or {},
        "executed_ok": sum(1 for row in rows if row["outcome"] == "executed_ok"),
        "motion_failure_rate": (
            sum(1 for row in rows if row["outcome"] not in ("executed_ok", "stop_approved"))
            / len(rows)
            if rows
            else 0.0
        ),
        "mean_position_error_m": float(np.mean(errors)) if errors else None,
        "max_position_error_m": float(np.max(errors)) if errors else None,
        "base_path_length_m": float(np.sum(paths)) if paths else None,
        "wall_time_total_s": float(np.sum(walls)) if walls else None,
        "decision_latency_mean_s": float(np.mean(walls)) if walls else None,
        "decision_latency_max_s": float(np.max(walls)) if walls else None,
    }
    return {"summary": summary, "steps": rows}


def _rotation_deg(matrix_a: Any, matrix_b: Any) -> float:
    a = np.asarray(matrix_a, dtype=np.float64)[:3, :3]
    b = np.asarray(matrix_b, dtype=np.float64)[:3, :3]
    cosine = (np.trace(a.T @ b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, cosine)))))


def load_decision_rounds(episode_dir: Path) -> list[dict[str, Any]]:
    rounds_dir = episode_dir / "decisions"
    if not rounds_dir.exists():
        return []
    rounds: list[dict[str, Any]] = []
    for path in sorted(rounds_dir.glob("round_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        step = payload.get("step") or {}
        pool = payload.get("candidate_pool") or {}
        context = payload.get("context") or {}
        selected_id = step.get("candidate_id")
        selected = None
        for candidate in pool.get("candidates") or []:
            if candidate.get("candidate_id") == selected_id:
                selected = candidate
                break
        evidence = context.get("evidence") or {}

        def _aggregate(family: str, metric: str) -> float | None:
            block = (evidence.get(family) or {}).get("aggregates") or {}
            entry = block.get(metric)
            if isinstance(entry, dict):
                value = entry.get("value")
                return None if value is None else float(value)
            return None

        rounds.append(
            {
                "round": int(payload.get("step", {}).get("step", 0) or 0),
                "candidate_id": selected_id,
                "selected_source": None if selected is None else selected.get("candidate_source"),
                "selected_provenance": (
                    None
                    if selected is None
                    else ((selected.get("metadata") or {}).get("provenance"))
                ),
                "selected_target_patches": tuple((selected or {}).get("target_patch_ids") or ()),
                "selected_pose": (selected or {}).get("camera_pose_world_optical"),
                "predicted_surface_gain": (selected or {}).get("predicted_surface_gain"),
                "predicted_total_gain": (selected or {}).get("predicted_total_gain"),
                "diagnostics": pool.get("diagnostics") or {},
                "completeness": _aggregate("completeness", "completeness_score"),
                "reliability": _aggregate("reliability", "reliability_score"),
                "surface_frontier_voxels": _aggregate("exploration", "surface_frontier_voxels"),
                "free_unknown_frontier_voxels": _aggregate(
                    "exploration", "free_unknown_frontier_voxels"
                ),
                "undone_surface_fraction": _aggregate("exploration", "undone_surface_fraction"),
            }
        )
    return rounds


def candidate_statistics(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, int] = {}
    by_provenance: dict[str, int] = {}
    pool_used: list[int] = []
    legacy_available: list[int] = []
    effective: list[float] = []
    selected_sources: dict[str, int] = {}
    selected_provenance: dict[str, int] = {}
    feasible: list[int] = []
    candidate_counts: list[int] = []
    unchecked: list[int] = []
    for payload in rounds:
        diagnostics = payload.get("diagnostics") or {}
        for name, count in (diagnostics.get("by_source") or {}).items():
            by_source[str(name)] = by_source.get(str(name), 0) + int(count)
        for name, count in (diagnostics.get("by_provenance") or {}).items():
            by_provenance[str(name)] = by_provenance.get(str(name), 0) + int(count)
        if "legacy_pool_seeds_used" in diagnostics:
            pool_used.append(int(diagnostics["legacy_pool_seeds_used"]))
        if "legacy_pool_available" in diagnostics:
            legacy_available.append(int(diagnostics["legacy_pool_available"]))
        if "pool_share_effective" in diagnostics:
            effective.append(float(diagnostics["pool_share_effective"]))
        for key, bucket in (
            ("candidate_count", candidate_counts),
            ("feasible_count", feasible),
            ("unchecked_count", unchecked),
        ):
            value = diagnostics.get(key)
            if value is not None:
                bucket.append(int(value))
        source = payload.get("selected_source")
        if source is not None:
            selected_sources[str(source)] = selected_sources.get(str(source), 0) + 1
        provenance = payload.get("selected_provenance")
        if provenance is not None:
            selected_provenance[str(provenance)] = (
                selected_provenance.get(str(provenance), 0) + 1
            )
    return {
        "rounds": len(rounds),
        "by_source": by_source,
        "by_provenance": by_provenance,
        "selected_sources": selected_sources,
        "selected_provenance": selected_provenance,
        "legacy_pool_seeds_used": pool_used,
        "legacy_pool_available": legacy_available,
        "pool_share_effective": effective,
        "candidate_count_mean": float(np.mean(candidate_counts)) if candidate_counts else None,
        "feasible_count_mean": float(np.mean(feasible)) if feasible else None,
        "unchecked_count_mean": float(np.mean(unchecked)) if unchecked else None,
    }


def behaviour_statistics(rounds: list[dict[str, Any]], steps: list[dict[str, Any]]) -> dict[str, Any]:
    patches: set[str] = set()
    switches = 0
    previous: set[str] = set()
    for payload in rounds:
        current = set(payload.get("selected_target_patches") or ())
        patches.update(current)
        if previous and current and current != previous:
            switches += 1
        previous = current
    duplicates = 0
    seen: list[Any] = []
    # Duplicate-viewpoint detection uses the *executed* camera pose, so it also
    # works for LegacyGreedy (which never emits a candidate_id).
    poses = [
        (step.get("reached_camera_pose"), step)
        for step in steps
        if step.get("reached_camera_pose") is not None
    ]
    if not poses:
        poses = [
            (payload.get("selected_pose"), payload)
            for payload in rounds
            if payload.get("selected_pose") is not None
        ]
    for pose, _ in poses:
        is_duplicate = False
        for earlier in seen:
            try:
                distance = float(
                    np.linalg.norm(
                        np.asarray(pose, dtype=np.float64)[:3, 3]
                        - np.asarray(earlier, dtype=np.float64)[:3, 3]
                    )
                )
                angle = _rotation_deg(pose, earlier)
            except Exception:  # pragma: no cover - malformed pose
                continue
            if distance <= DUPLICATE_POSITION_M and angle <= DUPLICATE_ANGLE_DEG:
                is_duplicate = True
                break
        if is_duplicate:
            duplicates += 1
        seen.append(pose)
    series = {
        key: [payload.get(key) for payload in rounds]
        for key in (
            "completeness",
            "reliability",
            "surface_frontier_voxels",
            "free_unknown_frontier_voxels",
            "undone_surface_fraction",
        )
    }
    return {
        "distinct_target_patches": len(patches),
        "patch_switches": switches,
        "duplicate_viewpoint_steps": duplicates,
        "duplicate_viewpoint_fraction": (duplicates / len(rounds)) if rounds else 0.0,
        "near_duplicate_definition": {
            "position_tolerance_m": DUPLICATE_POSITION_M,
            "rotation_tolerance_deg": DUPLICATE_ANGLE_DEG,
        },
        "series": series,
        "steps_with_new_map_version": len(steps),
    }


def _normalise_tolerance_keys(metrics: dict[str, Any], tolerances: tuple[float, ...]) -> None:
    """offline_eval keys look like ``0.02m``; the ablation tables use ``0.02``."""

    mapping = {f"{tol:.2f}m": f"{tol:.2f}" for tol in tolerances}
    for metric in ("recall", "precision", "f1"):
        block = metrics.get(metric)
        if isinstance(block, dict):
            metrics[metric] = {
                mapping.get(str(key), str(key)): value for key, value in block.items()
            }


def evaluate_arm(
    *,
    arm: str,
    surface_path: Path,
    episode_dir: Path | None,
    pool_share: float | None,
    mesh: Any,
    samples: np.ndarray,
    tolerances: tuple[float, ...],
) -> dict[str, Any]:
    from offline_eval.metrics import evaluate_cloud

    points = load_surface(surface_path)
    normals = estimate_normals(points) if len(points) else np.zeros((0, 3))
    metrics = evaluate_cloud(
        points,
        mesh=mesh,
        samples=samples,
        tolerances=tolerances,
        normals=normals if len(points) else None,
    )
    metrics["normals"]["estimated"] = True
    metrics["normals"]["estimation_method"] = "local PCA over 12 nearest surface voxels"
    _normalise_tolerance_keys(metrics, tolerances)
    payload: dict[str, Any] = {
        "arm": arm,
        "pool_share": pool_share,
        "surface_npz": str(surface_path.relative_to(ROOT)) if surface_path.is_relative_to(ROOT) else str(surface_path),
        "surface_points": int(len(points)),
        "metrics": metrics,
        "episode": None,
        "candidates": None,
        "behaviour": None,
    }
    if episode_dir is not None:
        loop = load_loop_episode(episode_dir)
        rounds = load_decision_rounds(episode_dir)
        if loop is not None:
            payload["episode"] = {
                "episode_dir": str(episode_dir.relative_to(ROOT))
                if episode_dir.is_relative_to(ROOT)
                else str(episode_dir),
                **loop["summary"],
            }
            payload["candidates"] = candidate_statistics(rounds)
            payload["behaviour"] = behaviour_statistics(rounds, loop["steps"])
    return payload


def _short_label(arm: Mapping[str, Any]) -> str:
    """Compact tick label: ``A (0.00)`` instead of ``b21_a_share00 0.00``."""

    name = str(arm.get("arm") or "arm")
    letter = ""
    for part in name.replace("-", "_").split("_"):
        if len(part) == 1 and part.isalpha() and part.upper() in ("A", "B", "C", "D"):
            letter = part.upper()
            break
    share = arm.get("pool_share")
    if letter and share is not None:
        return f"{letter} ({float(share):.2f})"
    return name


def build_figures(payload: dict[str, Any], out_dir: Path) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting optional
        return []
    arms = payload.get("arms") or []
    if not arms:
        return []
    written: list[str] = []
    labels = [_short_label(arm) for arm in arms]

    # 1. precision / recall / F1 at each tolerance
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), dpi=160, sharey=True)
    for axis, metric in zip(axes, ("recall", "precision", "f1")):
        tolerances = sorted((arms[0]["metrics"].get(metric) or {}).keys())
        width = 0.8 / max(1, len(tolerances))
        for index, tol in enumerate(tolerances):
            values = [
                float((arm["metrics"].get(metric) or {}).get(tol) or 0.0) for arm in arms
            ]
            offsets = [
                i + (index - (len(tolerances) - 1) / 2.0) * width for i in range(len(labels))
            ]
            axis.bar(offsets, values, width=width, label=f"@{float(tol) * 100:.0f} cm")
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels)
        axis.set_title(metric)
        axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.suptitle("bidirectional reconstruction metrics (GT offline only)")
    fig.tight_layout()
    path = out_dir / "precision_recall_f1.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(str(path))

    # 2. distance statistics
    fig, axis = plt.subplots(figsize=(7.0, 3.4), dpi=160)
    keys = (("gt_to_recon", "median_m"), ("recon_to_gt", "median_m"), ("recon_to_gt", "p90_m"))
    width = 0.8 / len(keys)
    for index, (direction, stat) in enumerate(keys):
        values = [
            float(((arm["metrics"].get("distance") or {}).get(direction) or {}).get(stat) or 0.0)
            for arm in arms
        ]
        offsets = [i + (index - (len(keys) - 1) / 2.0) * width for i in range(len(labels))]
        axis.bar(offsets, values, width=width, label=f"{direction}.{stat}")
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels)
    axis.set_ylabel("metres")
    axis.grid(alpha=0.3, axis="y")
    axis.legend(fontsize=8)
    axis.set_title("bidirectional nearest-distance statistics")
    fig.tight_layout()
    path = out_dir / "distance_stats.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(str(path))

    # 3. candidate provenance composition + selections
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 3.6), dpi=160)
    provenance_names = ["legacy_pool", "evidence_geometry"]
    for index, name in enumerate(provenance_names):
        values = [
            float(((arm.get("candidates") or {}).get("by_provenance") or {}).get(name, 0))
            for arm in arms
        ]
        left.bar(
            [i + (index - 0.5) * 0.4 for i in range(len(labels))],
            values,
            width=0.4,
            label=name,
        )
    left.set_xticks(range(len(labels)))
    left.set_xticklabels(labels)
    left.set_ylabel("candidates generated")
    left.legend(fontsize=8)
    left.grid(alpha=0.3, axis="y")
    left.set_title("candidate provenance")
    for index, name in enumerate(provenance_names):
        values = [
            float(((arm.get("candidates") or {}).get("selected_provenance") or {}).get(name, 0))
            for arm in arms
        ]
        right.bar(
            [i + (index - 0.5) * 0.4 for i in range(len(labels))],
            values,
            width=0.4,
            label=name,
        )
    right.set_xticks(range(len(labels)))
    right.set_xticklabels(labels)
    right.set_ylabel("steps selecting that provenance")
    right.legend(fontsize=8)
    right.grid(alpha=0.3, axis="y")
    right.set_title("selected provenance")
    fig.suptitle("legacy pool vs evidence geometry")
    fig.tight_layout()
    path = out_dir / "candidate_provenance.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(str(path))
    return written


def markdown_table(payload: dict[str, Any]) -> str:
    lines = [
        "| arm | pool_share | steps | stop | surface | GT@1cm | GT@2cm | GT@4cm | Recall@2cm | Precision@2cm | F1@2cm | median recon→GT | p90 recon→GT |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in payload.get("arms") or []:
        metrics = arm.get("metrics") or {}
        episode = arm.get("episode") or {}
        map_summary = episode.get("map_summary") or {}
        distance = (metrics.get("distance") or {}).get("recon_to_gt") or {}

        def _fmt(value: Any, digits: int = 3) -> str:
            return "—" if value is None else f"{float(value):.{digits}f}"

        lines.append(
            "| {arm} | {share} | {steps} | {stop} | {surface} | {gt1} | {gt2} | {gt4} | {recall} | {precision} | {f1} | {median} | {p90} |".format(
                arm=arm["arm"],
                share=_fmt(arm.get("pool_share"), 2),
                steps=episode.get("steps_run"),
                stop=episode.get("stop_code"),
                surface=map_summary.get("n_surface"),
                gt1=_fmt((metrics.get("recall") or {}).get("0.01")),
                gt2=_fmt((metrics.get("recall") or {}).get("0.02")),
                gt4=_fmt((metrics.get("recall") or {}).get("0.04")),
                recall=_fmt((metrics.get("recall") or {}).get("0.02")),
                precision=_fmt((metrics.get("precision") or {}).get("0.02")),
                f1=_fmt((metrics.get("f1") or {}).get("0.02")),
                median=_fmt(distance.get("median_m"), 4),
                p90=_fmt(distance.get("p90_m"), 4),
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-root", default=str(ROOT / "runs" / "m3_2_batch2_1"))
    parser.add_argument(
        "--arm",
        action="append",
        default=None,
        help="LABEL=NAME=SURFACE_NPZ=EPISODE_DIR override (repeatable)",
    )
    parser.add_argument("--gt", default=str(DEFAULT_GT))
    parser.add_argument("--gt-lift", type=float, default=DEFAULT_LIFT_M)
    parser.add_argument("--gt-cache", default=str(DEFAULT_GT_CACHE))
    parser.add_argument("--gt-samples", type=int, default=8000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    from offline_eval.metrics import load_gt_mesh, sample_gt_surface

    mesh = load_gt_mesh(args.gt, lift_m=float(args.gt_lift))
    samples, sample_meta = sample_gt_surface(
        mesh, count=int(args.gt_samples), cache_path=Path(args.gt_cache)
    )
    out_dir = Path(args.out) if args.out else Path(args.run_root) / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    arms: list[dict[str, Any]] = []
    if args.arm:
        for spec in args.arm:
            parts = str(spec).split("=")
            if len(parts) != 4:
                print(f"bad --arm spec {spec!r}; expected LABEL=NAME=SURFACE=EPISODE")
                return 2
            arm, name, surface, episode = parts
            arms.append(
                evaluate_arm(
                    arm=name or arm,
                    surface_path=Path(surface),
                    episode_dir=Path(episode) if episode else None,
                    pool_share=float(arm) if arm not in ("", "None") else None,
                    mesh=mesh,
                    samples=samples,
                    tolerances=(0.01, 0.02, 0.04),
                )
            )
    else:
        run_root = Path(args.run_root)
        runs_path = run_root / "ablation_runs.json"
        runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else None
        group_map: dict[str, dict[str, Any]] = {}
        if runs:
            for record in runs.get("groups", []):
                group_map[str(record["group"])] = record
        surfaces = sorted(run_root.glob("*_surface.npz"))
        for surface in surfaces:
            letter = surface.name.split("_")[0].upper()
            record = group_map.get(letter) or {}
            episode_dir = None
            if record.get("episode_dir"):
                episode_dir = Path(record["episode_dir"])
                if not episode_dir.is_absolute():
                    episode_dir = ROOT / episode_dir
            arms.append(
                evaluate_arm(
                    arm=str(record.get("label") or letter),
                    surface_path=surface,
                    episode_dir=episode_dir,
                    pool_share=record.get("pool_share"),
                    mesh=mesh,
                    samples=samples,
                    tolerances=(0.01, 0.02, 0.04),
                )
            )
    if not arms:
        print(f"no arms found under {args.run_root}")
        return 2

    payload = {
        "schema_version": "m3-2.1.ablation.eval.1",
        "gt": str(args.gt),
        "gt_lift_m": float(args.gt_lift),
        "gt_samples_cache": str(args.gt_cache) if Path(args.gt_cache).exists() else None,
        "gt_samples": sample_meta,
        "tolerances_m": [0.01, 0.02, 0.04],
        "arms": arms,
    }
    figures = build_figures(payload, out_dir)
    payload["figures"] = [str(Path(path).name) for path in figures]
    table = markdown_table(payload)
    payload["summary_table_markdown"] = table
    (out_dir / "ablation_eval.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out_dir / "summary_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"wrote {out_dir / 'ablation_eval.json'}")
    for arm in arms:
        episode = arm.get("episode") or {}
        candidates = arm.get("candidates") or {}
        print(
            f"[{arm['arm']}] surface={arm['surface_points']} "
            f"stop={episode.get('stop_code')} pool_eff={candidates.get('pool_share_effective')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
