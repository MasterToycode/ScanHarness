"""Render M4-2.2C multires artifacts (PNG + PLY) from experiment reports.

Inputs (both optional):
  --multires-report runs/m4_2_2c/c_run2/report.json
  --resolution-report runs/m4_2_2c/resolution/res_isaac3_4f/report.json

Outputs (per run dir):
  multires_coarse_fine.ply       coarse centres (grey) + fine centres (orange)
  figures/coarse_fine_scatter.png
  figures/allocation_map.png
  figures/resolution_curves.png  (needs resolution report)
  figures/memory_tradeoff.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.run_m4_2_2c_multires_experiment import (  # noqa: E402
    _bounds_pair,
    _extents,
    _load_frames,
)
from scripts.run_m4_2_2c_resolution_experiment import _load_frames as load_frames  # noqa: E402
from agent_harness.multires.map import MultiResolutionMap  # noqa: E402
from m2b.mapping.voxel_map import SURFACE  # noqa: E402


def _centres(grid, flats):
    if flats.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return grid.centres(grid.ijk_of_flat(flats))


def _rebuild(episode_id: str, memory_root: Path, max_frames: int):
    episode_dir = memory_root / "episodes" / episode_id
    frames = load_frames(episode_dir, max_frames=max_frames)
    bounds = _bounds_pair(_extents(frames))
    from scripts.run_m4_2_2c_multires_experiment import build_multires

    multires, _ = build_multires(
        frames=frames,
        bounds=bounds,
        coarse_res=0.08,
        fine_res=0.02,
        max_fine=64,
        adaptive=True,
    )
    return multires


def _write_ply(path: Path, coarse: np.ndarray, fine: np.ndarray) -> None:
    """Minimal binary-free PLY (ascii) with per-vertex RGB."""
    rows = []
    for point in coarse:
        rows.append((point[0], point[1], point[2], 150, 150, 150))
    for point in fine:
        rows.append((point[0], point[1], point[2], 255, 140, 0))
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(rows)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for row in rows:
            handle.write(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f} {row[3]} {row[4]} {row[5]}\n")


def _scatter(path: Path, coarse: np.ndarray, fine: np.ndarray, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (a, b, label) in zip(axes, ((0, 1, "x [m]"), (0, 2, "x [m]"))):
        if coarse.size:
            ax.scatter(coarse[:, a], coarse[:, b], s=6, c="#9aa0a6", label="coarse centres")
        if fine.size:
            ax.scatter(fine[:, a], fine[:, b], s=2, c="#ff8c00", label="fine centres")
        ax.set_xlabel(label)
        ax.set_ylabel("y [m]" if a == 0 and b == 1 else "z [m]")
        ax.set_title("XY" if (a, b) == (0, 1) else "XZ")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _allocation_map(path: Path, multires, title: str) -> None:
    allocations = multires._allocations
    fine, coarse_only = [], []
    for key, alloc in allocations.items():
        centre = multires.coarse_grid.centres(np.asarray([key]))[0]
        if alloc.allocation == "fine":
            fine.append(centre)
        elif alloc.allocation == "coarse_only":
            coarse_only.append(centre)
    fine_arr = np.asarray(fine, dtype=np.float64).reshape(-1, 3)
    coarse_arr = np.asarray(coarse_only, dtype=np.float64).reshape(-1, 3)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    if fine_arr.size:
        ax.scatter(fine_arr[:, 0], fine_arr[:, 1], s=90, c="#ff8c00", marker="s", label=f"fine ({len(fine_arr)})")
    if coarse_arr.size:
        ax.scatter(coarse_arr[:, 0], coarse_arr[:, 1], s=60, c="#9aa0a6", marker="s", label=f"coarse_only ({len(coarse_arr)})")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _resolution_curves(path: Path, report: dict) -> None:
    agg = report["aggregate"]
    resolutions = sorted(float(key) for key in agg)
    recall = [agg[f"{res:.2f}"]["recall_0.02m"]["median"] for res in resolutions]
    precision = [agg[f"{res:.2f}"]["precision_0.02m"]["median"] for res in resolutions]
    median = [agg[f"{res:.2f}"]["distance_recon_to_gt_median_m"]["median"] for res in resolutions]
    p90 = [agg[f"{res:.2f}"]["distance_recon_to_gt_p90_m"]["median"] for res in resolutions]
    memory = [agg[f"{res:.2f}"]["map_mib"]["median"] for res in resolutions]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(resolutions, recall, "o-", label="recall@2cm")
    axes[0].plot(resolutions, precision, "s-", label="precision@2cm")
    axes[0].set_xlabel("voxel size [m]")
    axes[0].set_ylabel("ratio")
    axes[0].invert_xaxis()
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_title("accuracy vs resolution")

    axes[1].plot(resolutions, np.asarray(median) * 1000, "o-", label="recon→GT median [mm]")
    axes[1].plot(resolutions, np.asarray(p90) * 1000, "s-", label="p90 [mm]")
    axes[1].set_xlabel("voxel size [m]")
    axes[1].set_ylabel("distance [mm]")
    axes[1].invert_xaxis()
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[1].set_title("distance vs resolution")

    axes[2].plot(resolutions, memory, "o-")
    axes[2].set_xlabel("voxel size [m]")
    axes[2].set_ylabel("map memory [MiB]")
    axes[2].invert_xaxis()
    axes[2].grid(alpha=0.3)
    axes[2].set_title("memory vs resolution")
    fig.suptitle("fixed-observation offline reconstruction (not a live scan)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _memory_tradeoff(path: Path, multires_report: dict, resolution_report: dict | None) -> None:
    rows = multires_report["aggregate"]
    labels = ["C0 single-res", "C1 coarse+fine", "C2 adaptive"]
    keys = ["c0", "c1", "c2"]
    memory = [rows[key]["memory_mib"]["median"] for key in keys]
    recall = [rows[key]["recall_0.02m"]["median"] for key in keys]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(memory, recall, s=90, c=["#1f77b4", "#2ca02c", "#ff7f0e"])
    for label, x, y in zip(labels, memory, recall):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("map memory [MiB] (median)")
    ax.set_ylabel("recall@2cm (median)")
    ax.grid(alpha=0.3)
    ax.set_title("memory vs recall (fixed observations)")
    if resolution_report is not None:
        note = "resolution sweep included separately"
        ax.text(0.02, 0.02, note, transform=ax.transAxes, fontsize=7, color="#666")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(args: argparse.Namespace) -> int:
    memory_root = (PROJECT_ROOT / args.memory_root).resolve()
    out_dir = (PROJECT_ROOT / args.out).resolve()
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    multires_report = None
    if args.multires_report:
        multires_report = json.loads((PROJECT_ROOT / args.multires_report).read_text(encoding="utf-8"))
    resolution_report = None
    if args.resolution_report:
        resolution_report = json.loads((PROJECT_ROOT / args.resolution_report).read_text(encoding="utf-8"))

    if resolution_report:
        _resolution_curves(out_dir / "figures" / "resolution_curves.png", resolution_report)

    if multires_report:
        _memory_tradeoff(out_dir / "figures" / "memory_tradeoff.png", multires_report, resolution_report)
        episode_id = multires_report["per_episode"][0]["episode_id"]
        multires = _rebuild(episode_id, memory_root, args.max_frames)
        coarse = _centres(multires.coarse_grid, np.flatnonzero(multires.coarse_state() == SURFACE))
        fine = _centres(multires.fine_grid, np.flatnonzero(multires.fine_state() == SURFACE))
        _write_ply(out_dir / "multires_coarse_fine.ply", coarse, fine)
        _scatter(
            out_dir / "figures" / "coarse_fine_scatter.png",
            coarse,
            fine,
            f"{episode_id}: coarse {len(coarse)} / fine {len(fine)} surface centres",
        )
        _allocation_map(
            out_dir / "figures" / "allocation_map.png",
            multires,
            f"{episode_id}: fine allocation (top {multires.max_fine_patches} coarse cells)",
        )
        print(f"coarse={len(coarse)} fine={len(fine)} allocations={len(multires._allocations)}")

    print(f"wrote figures to {out_dir / 'figures'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-root", default="agent_memory")
    parser.add_argument("--out", default="runs/m4_2_2c/render")
    parser.add_argument("--multires-report", default="runs/m4_2_2c/c_run2/report.json")
    parser.add_argument("--resolution-report", default="runs/m4_2_2c/resolution/res_isaac3_4f/report.json")
    parser.add_argument("--max-frames", type=int, default=6)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
