"""Render the Coarse-to-Fine experiment figures from one episode.

All GT use is offline and optional (``--gt``); the online episode never read it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STATUS_COLORS = {
    "WELL_RECONSTRUCTED": "#2e7d32",
    "NEEDS_FINE_SCAN": "#f9a825",
    "COARSE_OBSERVED": "#42a5f5",
    "UNOBSERVED": "#9e9e9e",
    "BLOCKED": "#c62828",
    "UNCERTAIN": "#8e24aa",
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _cloud(episode: Path, step: int) -> np.ndarray | None:
    path = episode / "clouds" / f"step_{step:03d}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return np.asarray(data["points"], dtype=np.float64)


def _session(episode: Path) -> Path | None:
    found = sorted((episode.parent / "sessions").rglob(f"{episode.name}/snapshots"))
    if not found:
        return None
    return found[0].parent


def _last_snapshot(session: Path | None) -> dict[str, Any] | None:
    if session is None:
        return None
    paths = sorted((session / "snapshots").glob("snap_*.json"))
    return _json(paths[-1]) if paths else None


def _scatter(ax, points: np.ndarray, *, color="#1e88e5", size=1.0, alpha=0.7) -> None:
    if points is None or len(points) == 0:
        ax.text(0.5, 0.5, "no points", ha="center", va="center", transform=ax.transAxes)
        return
    ax.scatter(points[:, 0], points[:, 1], s=size, c=color, alpha=alpha, linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)


def _views(points: np.ndarray | None, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if points is not None and len(points):
        _scatter(axes[0], points, color=points[:, 2], size=2.0)
        axes[0].set_title("XY (colour = z)")
        axes[1].scatter(points[:, 0], points[:, 2], s=2.0, c=points[:, 2], cmap="viridis", linewidths=0)
        axes[1].set_aspect("equal", adjustable="datalim")
        axes[1].grid(alpha=0.2)
        axes[1].set_title("XZ (colour = z)")
    else:
        for ax in axes:
            _scatter(ax, None)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gt", default=None)
    parser.add_argument("--gt-lift", type=float, default=0.45)
    parser.add_argument("--coarse-step", type=int, default=None)
    args = parser.parse_args()

    episode = Path(args.episode).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    loop = _json(episode / "m4_2_loop.json")
    inner = dict(loop.get("loop") or {})
    steps = list(loop.get("steps") or inner.get("steps") or [])
    session = _session(episode)
    snapshot = _last_snapshot(session)
    coarse_step = args.coarse_step
    if coarse_step is None:
        coarse_step = max(0, int(loop.get("coarse_decisions") or 0) - 1)

    final_points = None
    for index in range(len(steps) - 1, -1, -1):
        final_points = _cloud(episode, index)
        if final_points is not None:
            break
    coarse_points = _cloud(episode, coarse_step)

    # 1) first VLM RGB + point cloud view.
    first_vlm = sorted((episode / "vlm").glob("step_*/attempt_*/rgb.png"))
    if first_vlm:
        rgb_path = first_vlm[0]
        pc_path = rgb_path.parent / "pointcloud_views.png"
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(plt.imread(rgb_path))
        axes[0].set_title("first fine-stage RGB-D colour frame")
        axes[0].axis("off")
        if pc_path.exists():
            axes[1].imshow(plt.imread(pc_path))
            axes[1].set_title("map point-cloud views at that snapshot")
        axes[1].axis("off")
        fig.tight_layout()
        fig.savefig(out / "c2f_initial_observation.png", dpi=150)
        plt.close(fig)

    # 2) coarse vs final cloud.
    _views(coarse_points, f"coarse-ended cloud (step {coarse_step})", out / "c2f_coarse_cloud.png")
    _views(final_points, "final cloud", out / "c2f_final_cloud.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, points, title in (
        (axes[0], coarse_points, "coarse"),
        (axes[1], final_points, "final"),
    ):
        if points is not None and len(points):
            ax.scatter(points[:, 0], points[:, 1], s=1.5, c=points[:, 2], cmap="viridis", linewidths=0)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{title}: {0 if points is None else len(points)} surface voxels")
        ax.grid(alpha=0.2)
    fig.suptitle("coarse -> fine surface growth")
    fig.tight_layout()
    fig.savefig(out / "c2f_coarse_vs_fine.png", dpi=150)
    plt.close(fig)

    # 3) region statuses.
    if snapshot:
        rows = [row for row in (snapshot.get("metadata", {}).get("region_index") or []) if isinstance(row, dict)]
        if rows:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            for status in sorted({str(row.get("status", "?")) for row in rows}):
                subset = [row for row in rows if str(row.get("status", "?")) == status]
                centers = np.asarray([row.get("center") for row in subset if row.get("center")], dtype=np.float64)
                if centers.size:
                    axes[0].scatter(
                        centers[:, 0], centers[:, 1], s=48,
                        c=STATUS_COLORS.get(status, "#607d8b"), label=f"{status} ({len(subset)})",
                    )
                    axes[1].scatter(
                        centers[:, 0], centers[:, 2], s=48,
                        c=STATUS_COLORS.get(status, "#607d8b"),
                    )
            axes[0].set_title("regions: XY")
            axes[0].set_aspect("equal", adjustable="datalim")
            axes[0].legend(fontsize=7)
            axes[1].set_title("regions: XZ")
            axes[1].set_aspect("equal", adjustable="datalim")
            for ax in axes:
                ax.grid(alpha=0.2)
            fig.tight_layout()
            fig.savefig(out / "c2f_region_status.png", dpi=150)
            plt.close(fig)

    # 4) action timeline and latency.
    if steps:
        labels = [f"{s.get('step')}:{s.get('action')}" for s in steps]
        gains = [int(s.get("new_surface_voxels") or 0) for s in steps]
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.bar(range(len(steps)), gains, color=["#66bb6a" if s.get("action") == "REVISIT_REGION" else "#42a5f5" for s in steps])
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("new surface voxels")
        ax.set_title("executed actions and new surface per step")
        ax.grid(alpha=0.2, axis="y")
        fig.tight_layout()
        fig.savefig(out / "c2f_actions.png", dpi=150)
        plt.close(fig)

    # 5) online metrics + offline GT recall.
    rows = []
    for record in steps:
        step = int(record.get("step", -1))
        rows.append(record)
    gate = {int(r.get("step", -1)): r for r in ((loop.get("coarse_completion_gate") or {}).get("reports") or [])}
    metrics_csv = out / "COARSE_TO_FINE_METRICS.csv"
    if not metrics_csv.exists():
        metrics_csv = out.parent / "COARSE_TO_FINE_METRICS.csv"
    if metrics_csv.exists():
        import csv

        with metrics_csv.open(encoding="utf-8") as handle:
            metrics_rows = list(csv.DictReader(handle))
        xs = [int(r["step"]) for r in metrics_rows]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].plot(xs, [float(r["completeness_score"]) for r in metrics_rows], label="completeness")
        axes[0].plot(xs, [float(r["undone_surface_fraction"]) for r in metrics_rows], label="undone")
        axes[0].plot(xs, [float(r["well_observed_patch_fraction"]) for r in metrics_rows], label="well observed")
        axes[0].axhline(0.69, ls="--", c="crimson", lw=1)
        axes[0].axhline(0.27, ls=":", c="crimson", lw=1)
        axes[0].axhline(0.55, ls="-.", c="seagreen", lw=1)
        axes[0].set_title("online completion evidence")
        axes[0].legend(fontsize=7)
        axes[0].grid(alpha=0.2)
        gt_rows = [r for r in metrics_rows if r.get("recall_2cm")]
        if gt_rows:
            gx = [int(r["step"]) for r in gt_rows]
            axes[1].plot(gx, [float(r["recall_2cm"]) for r in gt_rows], label="GT recall@2cm")
            axes[1].plot(gx, [float(r["recall_4cm"]) for r in gt_rows], label="GT recall@4cm")
            axes[1].plot(gx, [float(r["precision_2cm"]) for r in gt_rows], label="GT precision@2cm")
            axes[1].axhline(0.95, ls="--", c="crimson", lw=1)
            axes[1].legend(fontsize=7)
            axes[1].grid(alpha=0.2)
            axes[1].set_title("offline GT metrics (never used online)")
        fig.tight_layout()
        fig.savefig(out / "c2f_metrics.png", dpi=150)
        plt.close(fig)

    # 6) GT vs reconstruction overlay.
    if args.gt and final_points is not None:
        from offline_eval.metrics import load_gt_mesh, sample_gt_surface

        mesh = load_gt_mesh(Path(args.gt), lift_m=float(args.gt_lift))
        gt_points, _ = sample_gt_surface(mesh, count=8000)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].scatter(gt_points[:, 0], gt_points[:, 1], s=1, c="#ff7043", alpha=0.5, label="GT")
        axes[0].scatter(final_points[:, 0], final_points[:, 1], s=1, c="#1e88e5", alpha=0.6, label="recon")
        axes[0].legend(fontsize=7)
        axes[0].set_aspect("equal", adjustable="datalim")
        axes[0].set_title("GT vs reconstruction: XY")
        axes[1].scatter(gt_points[:, 0], gt_points[:, 2], s=1, c="#ff7043", alpha=0.5)
        axes[1].scatter(final_points[:, 0], final_points[:, 2], s=1, c="#1e88e5", alpha=0.6)
        axes[1].set_aspect("equal", adjustable="datalim")
        axes[1].set_title("GT vs reconstruction: XZ")
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "c2f_gt_overlay.png", dpi=150)
        plt.close(fig)

    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
