"""M4-2.2C offline coarse+fine combination experiment (C0 / C1 / C2).

Compares, on the **same fixed frame batch**:

- C0: current single-resolution ``VoxelMap`` at ``--base-res`` (default 0.02 m)
- C1: ``MultiResolutionMap`` coarse layer + fine layer allocated to **every**
  coarse cell that contains surface (non-adaptive allocation)
- C2: same map but fine allocation limited to the top ``--max-fine`` coarse
  cells ranked by geometric complexity / boundary / unknown proximity

Ground truth is read **only** in the evaluation section (``--gt``), never on the
integration path.  This is an offline fixed-observation experiment; it is *not*
a live scan and must not be reported as one.

Run:
    python scripts/run_m4_2_2c_multires_experiment.py --label c_run1
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.multires.map import MultiResolutionMap  # noqa: E402
from agent_harness.multires.contracts import MULTIRES_SCHEMA_VERSION  # noqa: E402
from m2b.mapping.voxel_map import SURFACE  # noqa: E402
from offline_eval import metrics as gt_metrics  # noqa: E402
from scripts.run_m4_2_2c_resolution_experiment import (  # noqa: E402
    _bounds_pair,
    _extents,
    _k_matrix,
    _load_frames,
    fuse_frames,
)

SCHEMA_VERSION = "m4-2.2c.multires-experiment.1"


# --------------------------------------------------------------------------- io
def _episode_dirs(memory_root: Path, episodes: list[str] | None, limit: int) -> list[Path]:
    root = memory_root / "episodes"
    if not root.is_dir():
        raise SystemExit(f"missing episode root: {root}")
    if episodes:
        dirs = [root / name for name in episodes]
        missing = [str(d) for d in dirs if not d.is_dir()]
        if missing:
            raise SystemExit("missing episode(s): " + ", ".join(missing))
        return dirs
    dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if not dirs:
        raise SystemExit(f"no episodes under {root}")
    return dirs[:limit]


def _frame_points(frame) -> np.ndarray:
    """Back-project one frame's target pixels to world points (target-only)."""
    depth = np.asarray(frame.depth, dtype=np.float64)
    mask = np.asarray(frame.target_mask, dtype=bool)
    if depth.shape != mask.shape:
        raise ValueError("depth and target_mask shape mismatch")
    h, w = depth.shape
    K = _k_matrix(frame.intrinsics)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    vs, us = np.nonzero(mask)
    z = depth[vs, us]
    keep = np.isfinite(z) & (z > 0.0)
    vs, us, z = vs[keep], us[keep], z[keep]
    x = (us - cx) / fx * z
    y = (vs - cy) / fy * z
    cam = np.stack([x, y, z], axis=1)
    T = np.asarray(frame.world_from_camera, dtype=np.float64).reshape(4, 4)
    return cam @ T[:3, :3].T + T[:3, 3]


# --------------------------------------------------------------------- layers
def _surface_centres(grid, state: np.ndarray) -> np.ndarray:
    flats = np.flatnonzero(np.asarray(state) == SURFACE)
    if flats.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    ijk = grid.ijk_of_flat(flats)
    return grid.centres(ijk)


def _fine_allocated_cells(multires) -> set[tuple[int, int, int]]:
    return {key for key, alloc in multires._allocations.items() if alloc.allocation == "fine"}


def _combined_surface_points(multires) -> tuple[np.ndarray, dict]:
    """Queryable surface: fine centres inside fine cells, coarse centres elsewhere."""
    coarse_centres = _surface_centres(multires.coarse_grid, multires.coarse_state())
    fine_centres = _surface_centres(multires.fine_grid, multires.fine_state())
    if coarse_centres.size == 0:
        return fine_centres, {"fine": int(len(fine_centres)), "coarse_only": 0}
    fine_cells = _fine_allocated_cells(multires)
    if not fine_cells:
        return coarse_centres, {"fine": 0, "coarse_only": int(len(coarse_centres))}
    ijk, ok = multires.coarse_grid.index_of(coarse_centres)
    keys = [tuple(int(v) for v in row) for row in ijk]
    keep_coarse = [
        centre
        for centre, valid, key in zip(coarse_centres, ok, keys)
        if not (valid and key in fine_cells)
    ]
    coarse_only = np.asarray(keep_coarse, dtype=np.float64).reshape(-1, 3)
    points = np.concatenate([fine_centres, coarse_only], axis=0) if coarse_only.size else fine_centres
    return points, {"fine": int(len(fine_centres)), "coarse_only": int(len(coarse_only))}


def build_multires(*, frames, bounds, coarse_res, fine_res, max_fine, adaptive: bool):
    """Two passes on ONE map: coarse-only discovery, then fine fill.

    Pass 1 integrates every frame with ``fine_allowed=False`` so the coarse
    layer reveals which cells contain surface.  Allocation then runs on that
    populated map (the allocator reads ``coarse.state``).  Pass 2 re-integrates
    with new ``map_version`` values and a fine mask; the coarse layer ignores
    duplicates while the fine layer counts them, so neither layer double-counts
    the same voxel.
    """
    lo, hi = _bounds_pair(bounds)
    limit_cells = int(max_fine) if adaptive else 10_000_000
    multires = MultiResolutionMap(
        coarse_res_m=coarse_res,
        fine_res_m=fine_res,
        adaptive=True,
        max_fine_patches=limit_cells,
        bounds=(lo, hi),
    )
    n_frames = len(frames)
    for index, frame in enumerate(frames):
        points = _frame_points(frame)
        multires.integrate_observation(
            points,
            map_version=index + 1,
            fine_allowed=np.zeros(points.shape[0], dtype=bool),
        )

    flats = np.flatnonzero(multires.coarse_state() == SURFACE)
    ijk = multires.coarse_grid.ijk_of_flat(flats)
    keys = sorted({tuple(int(v) for v in row) for row in ijk})
    if keys:
        limit = min(int(max_fine), len(keys)) if adaptive else len(keys)
        multires.allocate_fine_regions(keys, limit=limit)

    timings: list[float] = []
    for index, frame in enumerate(frames):
        points = _frame_points(frame)
        allowed = multires.fine_allowed_mask(points)
        started = time.perf_counter()
        multires.integrate_observation(
            points, map_version=n_frames + index + 1, fine_allowed=allowed
        )
        timings.append((time.perf_counter() - started) * 1000.0)
    return multires, timings


def _allocation_ceiling(multires, samples: np.ndarray) -> float | None:
    """Fraction of GT samples falling in a fine-allocated coarse cell.

    This is the *ceiling* for global recall@any-tolerance: GT outside allocated
    cells can never be reconstructed by the fine layer.  It is a measurement of
    the allocation coverage, not of reconstruction quality.
    """
    fine_cells = _fine_allocated_cells(multires)
    if not fine_cells or samples is None or len(samples) == 0:
        return None
    ijk, ok = multires.coarse_grid.index_of(np.asarray(samples, dtype=np.float64))
    covered = 0
    for row, valid in zip(ijk, ok):
        if valid and tuple(int(v) for v in row) in fine_cells:
            covered += 1
    return covered / len(samples)


# ------------------------------------------------------------------ evaluation
def _evaluate(points: np.ndarray, mesh, samples: np.ndarray) -> dict:
    result = gt_metrics.evaluate_cloud(
        points, mesh=mesh, samples=samples, tolerances=(0.01, 0.02, 0.04)
    )
    out = {"point_count": int(len(points))}
    for key in ("recall", "precision", "f1"):
        block = result.get(key) or {}
        for tol, value in block.items():
            out[f"{key}_{tol}"] = value
    coverage = result.get("coverage") or {}
    for key, value in coverage.items():
        out[key] = value
    distances = result.get("distances") or {}
    for key, value in distances.items():
        out[key] = value
    chamfer = result.get("chamfer") or {}
    out["chamfer_l1_m"] = chamfer.get("l1_m")
    out["chamfer_l2_m2"] = chamfer.get("l2_m2")
    return out


def _npz_roundtrip(multires, out_dir: Path) -> dict:
    path = out_dir / "multires_roundtrip.npz"
    multires.to_npz(path)
    restored = MultiResolutionMap.from_npz(path)
    same_coarse = np.array_equal(restored.coarse_state(), multires.coarse_state())
    same_fine = np.array_equal(restored.fine_state(), multires.fine_state())
    same_counts = np.array_equal(restored.coarse_count(), multires.coarse_count()) and np.array_equal(
        restored.fine_count(), multires.fine_count()
    )
    return {
        "bytes": int(path.stat().st_size),
        "coarse_equal": bool(same_coarse),
        "fine_equal": bool(same_fine),
        "counts_equal": bool(same_counts),
        "allocations_equal": restored._allocations.keys() == multires._allocations.keys(),
        "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


# ------------------------------------------------------------------------ main
def run(args: argparse.Namespace) -> int:
    memory_root = (PROJECT_ROOT / args.memory_root).resolve()
    out_dir = (PROJECT_ROOT / args.out / args.label).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = _episode_dirs(memory_root, args.episodes, args.episode_limit)
    gt_path = (PROJECT_ROOT / args.gt).resolve()
    if not gt_path.is_file():
        raise SystemExit(f"missing GT mesh: {gt_path}")
    mesh = gt_metrics.load_gt_mesh(gt_path)
    if args.gt_lift:
        mesh = mesh.copy()
        mesh.apply_translation((0.0, 0.0, float(args.gt_lift)))
    samples, sample_meta = gt_metrics.sample_gt_surface(mesh, count=args.gt_samples)

    per_episode = []
    for episode_dir in episodes:
        frames = _load_frames(episode_dir, max_frames=args.max_frames)
        if not frames:
            print(f"[skip] no frames: {episode_dir}")
            continue
        bounds = _bounds_pair(_extents(frames))

        base_map, base_timings = fuse_frames(frames, args.base_res, bounds)
        base_points = base_map.surface_points()
        c0 = _evaluate(base_points, mesh, samples)
        c0.update(
            {
                "map_mib": (
                    base_map.state.nbytes + base_map.dirs.nbytes + base_map.done.nbytes
                )
                / (1024 * 1024),
                "fusion_median_ms": statistics.median(base_timings),
                "fusion_total_ms": sum(base_timings),
                "surface_only": int(len(base_points)),
                "memory_mib": (
                    base_map.state.nbytes + base_map.dirs.nbytes + base_map.done.nbytes
                )
                / (1024 * 1024),
            }
        )

        variants = {}
        for name, adaptive, max_fine in (
            ("c1", False, args.max_fine),
            ("c2", True, args.max_fine),
        ):
            multires, timings = build_multires(
                frames=frames,
                bounds=bounds,
                coarse_res=args.coarse_res,
                fine_res=args.fine_res,
                max_fine=max_fine,
                adaptive=adaptive,
            )
            summary = multires.summary()
            points, counts = _combined_surface_points(multires)
            metrics = _evaluate(points, mesh, samples)
            fine_points = _surface_centres(multires.fine_grid, multires.fine_state())
            fine_metrics = _evaluate(fine_points, mesh, samples) if fine_points.size else {}
            observed_cells = int((multires.coarse_state() == SURFACE).sum())
            allocated_cells = len(_fine_allocated_cells(multires))
            ceiling = _allocation_ceiling(multires, samples)
            metrics.update(
                {
                    "fine_only": fine_metrics,
                    "observed_coarse_cells": observed_cells,
                    "allocated_fine_cells": allocated_cells,
                    "allocated_fraction": (
                        allocated_cells / observed_cells if observed_cells else None
                    ),
                    "gt_allocation_ceiling_conservative": ceiling,
                    "recall_0.02m_given_allocation": (
                        (metrics.get("recall_0.02m") / ceiling) if ceiling else None
                    ),
                    "coarse_cells": summary.coarse_cells,
                    "fine_cells": summary.fine_cells,
                    "allocated_regions": summary.allocated_regions,
                    "memory_mib": summary.memory_bytes / (1024 * 1024),
                    "fusion_median_ms": statistics.median(timings),
                    "fusion_total_ms": sum(timings),
                    "representation": counts,
                    "serialized": _npz_roundtrip(multires, out_dir),
                }
            )
            variants[name] = metrics
            del multires

        per_episode.append(
            {
                "episode_id": episode_dir.name,
                "frames": len(frames),
                "bounds": [list(map(float, bounds[0])), list(map(float, bounds[1]))],
                "c0": c0,
                **variants,
            }
        )
        print(
            f"[ok] {episode_dir.name}: frames={len(frames)} "
            f"c0_points={c0['point_count']} c1_points={variants['c1']['point_count']} "
            f"c2_points={variants['c2']['point_count']}"
        )

    if not per_episode:
        raise SystemExit("no episode produced results")

    aggregate = {}
    for name in ("c0", "c1", "c2"):
        rows = [ep[name] for ep in per_episode if name in ep]
        block = {}
        for key in (
            "point_count",
            "recall_0.01m",
            "recall_0.02m",
            "recall_0.04m",
            "precision_0.01m",
            "precision_0.02m",
            "precision_0.04m",
            "f1_0.02m",
            "chamfer_l1_m",
            "distance_recon_to_gt_median_m",
            "distance_recon_to_gt_p90_m",
            "fusion_median_ms",
            "memory_mib",
        ):
            values = [row[key] for row in rows if row.get(key) is not None]
            if values:
                block[key] = {
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "n": len(values),
                }
        aggregate[name] = block

    report = {
        "schema_version": SCHEMA_VERSION,
        "multires_schema_version": MULTIRES_SCHEMA_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": "fixed-observation offline combination (C0/C1/C2)",
        "config": {
            "base_res_m": args.base_res,
            "coarse_res_m": args.coarse_res,
            "fine_res_m": args.fine_res,
            "max_fine": args.max_fine,
            "max_frames": args.max_frames,
            "episodes": [ep["episode_id"] for ep in per_episode],
            "gt": args.gt,
            "gt_lift_m": args.gt_lift,
            "gt_sample_meta": sample_meta,
        },
        "per_episode": per_episode,
        "aggregate": aggregate,
        "notes": [
            "C0 is the existing single-resolution VoxelMap; C1/C2 are a separate representation layer.",
            "C1 allocates fine cells to every coarse surface cell (non-adaptive).",
            "C2 allocates at most max_fine coarse cells, ranked without reliability score.",
            "Combined queryable surface = fine centres inside fine cells + coarse centres elsewhere.",
            "Coarse centres are not surface points; coarse_only areas lower precision by construction.",
            "Ground truth is only read in the evaluation step; integration path has no GT input.",
            "Offline fixed-observation experiment; not a live scan.",
        ],
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== aggregate (median) ===")
    for name, block in aggregate.items():
        print(
            f"{name}: points={block.get('point_count', {}).get('median', 0):.0f} "
            f"R@2cm={block.get('recall_0.02m', {}).get('median', float('nan')):.4f} "
            f"P@2cm={block.get('precision_0.02m', {}).get('median', float('nan')):.4f} "
            f"mem={block.get('memory_mib', {}).get('median', float('nan')):.2f}MiB "
            f"fuse={block.get('fusion_median_ms', {}).get('median', float('nan')):.2f}ms"
        )
    print(f"wrote {report_path.relative_to(PROJECT_ROOT)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-root", default="agent_memory")
    parser.add_argument("--episodes", default="")
    parser.add_argument("--episode-limit", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=6)
    parser.add_argument("--base-res", type=float, default=0.02)
    parser.add_argument("--coarse-res", type=float, default=0.08)
    parser.add_argument("--fine-res", type=float, default=0.02)
    parser.add_argument("--max-fine", type=int, default=64)
    parser.add_argument("--gt", default="assets/aircraft_fuselage_s3_gt.obj")
    parser.add_argument("--gt-lift", type=float, default=0.45)
    parser.add_argument("--gt-samples", type=int, default=8000)
    parser.add_argument("--out", default="runs/m4_2_2c")
    parser.add_argument("--label", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.episodes:
        args.episodes = [name.strip() for name in args.episodes.split(",") if name.strip()]
    else:
        args.episodes = []
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
