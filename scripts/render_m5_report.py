"""Render M5 generic-scan report figures (offline; GT optional)."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _cloud(episode: Path, step: int) -> np.ndarray | None:
    path = episode / "clouds" / f"step_{step:03d}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    return np.asarray(data["points"], dtype=np.float64) if "points" in data else None


def _session(episode: Path) -> Path | None:
    local = sorted(episode.glob("sessions/*/*"))
    if local:
        return local[0]
    root = Path(__file__).resolve().parent.parent / "runs" / "m3_2_2" / "scan_session"
    match = sorted(root.glob(f"run_{episode.name}/*"))
    return match[0] if match else None


def _last_snapshot(session: Path | None) -> dict | None:
    if session is None:
        return None
    paths = sorted((session / "snapshots").glob("snap_*.json"))
    return _json(paths[-1]) if paths else None


def _scatter(ax, points: np.ndarray, *, color="#1e88e5", size=1.5, alpha=0.7) -> None:
    ax.scatter(points[:, 0], points[:, 1], s=size, c=color, alpha=alpha, linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gt", default=None)
    parser.add_argument("--gt-lift", type=float, default=0.0)
    args = parser.parse_args()

    episode = Path(args.episode).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    loop = _json(episode / "m4_2_loop.json")
    inner = dict(loop.get("loop") or {})
    steps = list(loop.get("steps") or inner.get("steps") or [])
    coarse_step = max(0, int(loop.get("coarse_decisions") or 0) - 1)
    final_points = None
    final_step = -1
    for index in range(len(steps) - 1, -1, -1):
        points = _cloud(episode, index)
        if points is not None:
            final_points, final_step = points, index
            break
    coarse_points = _cloud(episode, coarse_step)
    first_points = _cloud(episode, 0)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) initial observation (mock runs do not persist RGB; use first fused cloud).
    fig, ax = plt.subplots(figsize=(7, 5))
    if first_points is not None:
        _scatter(ax, first_points, size=3.0)
        ax.set_title(f"first fused surface cloud (step 0): {len(first_points)} voxels")
    else:
        ax.text(0.5, 0.5, "no first cloud", ha="center", va="center")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.tight_layout()
    fig.savefig(out / "m5_initial_observation.png", dpi=150)
    plt.close(fig)

    # 2) coarse and final clouds, 3 views each.
    for name, points, title in (
        ("m5_coarse_cloud.png", coarse_points, f"coarse end (step {coarse_step})"),
        ("m5_final_cloud.png", final_points, f"final (step {final_step})"),
        ("m5_coarse_vs_fine.png", final_points, "coarse -> final"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        if points is not None and len(points):
            for ax, (a, b, label) in zip(
                axes, ((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))
            ):
                ax.scatter(points[:, a], points[:, b], s=1.5, c=points[:, 2], cmap="viridis", linewidths=0)
                ax.set_xlabel("xyz"[a])
                ax.set_ylabel("xyz"[b])
                ax.set_title(label)
                ax.set_aspect("equal", adjustable="datalim")
                ax.grid(alpha=0.2)
            fig.suptitle(f"{title}: {len(points)} surface voxels")
        else:
            for ax in axes:
                ax.text(0.5, 0.5, "no cloud", ha="center", va="center")
        fig.tight_layout()
        fig.savefig(out / name, dpi=150)
        plt.close(fig)

    # 3) region status.
    session = _session(episode)
    snapshot = _last_snapshot(session)
    rows = [
        row
        for row in ((snapshot or {}).get("metadata", {}).get("region_index") or [])
        if isinstance(row, dict) and row.get("center")
    ]
    if rows:
        colors = {
            "UNOBSERVED": "#9e9e9e",
            "COARSE_OBSERVED": "#42a5f5",
            "NEEDS_FINE_SCAN": "#ff9800",
            "WELL_RECONSTRUCTED": "#2e7d32",
            "BLOCKED": "#c62828",
            "UNCERTAIN": "#8e24aa",
        }
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for status in sorted({str(row.get("status", "?")) for row in rows}):
            subset = [row for row in rows if str(row.get("status", "?")) == status]
            centers = np.asarray([row["center"] for row in subset], dtype=np.float64)
            axes[0].scatter(
                centers[:, 0], centers[:, 1], s=42, c=colors.get(status, "#607d8b"),
                label=f"{status} ({len(subset)})",
            )
            axes[1].scatter(centers[:, 0], centers[:, 2], s=42, c=colors.get(status, "#607d8b"))
        axes[0].set_title("generic regions: XY")
        axes[0].legend(fontsize=7)
        axes[0].set_aspect("equal", adjustable="datalim")
        axes[1].set_title("generic regions: XZ")
        axes[1].set_aspect("equal", adjustable="datalim")
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "m5_region_status.png", dpi=150)
        plt.close(fig)

    # 4) actions + metrics from the offline evaluation CSV.
    eval_csv = out / "COVERAGE_VS_ACTION.csv"
    if not eval_csv.exists():
        eval_csv = out.parent / "COVERAGE_VS_ACTION.csv"
    metric_rows: list[dict] = []
    if eval_csv.exists():
        with eval_csv.open(encoding="utf-8") as handle:
            metric_rows = list(csv.DictReader(handle))
    if steps:
        labels = [f"{s.get('step')}:{s.get('action')}" for s in steps]
        gains = [int(s.get("new_surface_voxels") or 0) for s in steps]
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.bar(range(len(steps)), gains, color="#42a5f5")
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("new surface voxels")
        ax.set_title("executed steps and new surface")
        ax.grid(alpha=0.2, axis="y")
        fig.tight_layout()
        fig.savefig(out / "m5_actions.png", dpi=150)
        plt.close(fig)
    if metric_rows:
        xs = [int(row["step"]) for row in metric_rows]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].plot(xs, [float(row["completeness"]) for row in metric_rows], label="completeness")
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("online completeness")
        axes[0].legend(fontsize=7)
        axes[1].plot(xs, [float(row["recall_2cm"]) for row in metric_rows], label="GT recall@2cm")
        axes[1].plot(xs, [float(row["recall_4cm"]) for row in metric_rows], label="GT recall@4cm")
        axes[1].axhline(0.95, ls="--", c="crimson", lw=1, label="target 0.95")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("offline GT (never used online)")
        axes[1].legend(fontsize=7)
        for ax in axes:
            ax.set_xlabel("executed step")
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "m5_metrics.png", dpi=150)
        plt.close(fig)

    # 5) GT overlay.
    if args.gt and final_points is not None:
        metrics = _load_module(
            "offline_eval_metrics", Path(__file__).resolve().parent.parent / "offline_eval" / "metrics.py"
        )
        mesh = metrics.load_gt_mesh(args.gt, lift_m=args.gt_lift)
        samples, _ = metrics.sample_gt_surface(mesh, count=8000)
        samples = np.asarray(samples, dtype=np.float64)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, (a, b, label) in zip(axes, ((0, 1, "XY"), (0, 2, "XZ"))):
            ax.scatter(samples[:, a], samples[:, b], s=0.8, c="#ff6d00", alpha=0.45, label="GT")
            ax.scatter(final_points[:, a], final_points[:, b], s=1.2, c="#1565c0", alpha=0.55, label="recon")
            ax.set_title(f"GT vs reconstruction: {label}")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=0.2)
        axes[0].legend(fontsize=7, markerscale=8)
        fig.tight_layout()
        fig.savefig(out / "m5_gt_overlay.png", dpi=150)
        plt.close(fig)

    print(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
