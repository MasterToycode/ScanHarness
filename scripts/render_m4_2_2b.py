"""Render M4-2.2B experiment figures from ``report.json`` (no Isaac needed)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STATES = ["UNKNOWN", "PROVISIONAL", "SUPPORTED", "INCONSISTENT", "STALE"]
COLORS = {
    "UNKNOWN": "#9e9e9e",
    "PROVISIONAL": "#ffb300",
    "SUPPORTED": "#2e7d32",
    "INCONSISTENT": "#c62828",
    "STALE": "#5c6bc0",
}


def _pairs(report: dict) -> list[dict]:
    rows = []
    for episode in report.get("episodes") or ():
        gt = episode.get("gt_patches") or {}
        snapshot = episode.get("reliability") or {}
        by_patch = {item["patch_id"]: item for item in snapshot.get("patches") or ()}
        for patch_id, error in gt.items():
            item = by_patch.get(patch_id)
            if not item:
                continue
            rows.append(
                {
                    "state": item.get("state", "UNKNOWN"),
                    "score": item.get("score"),
                    "error": float(error["median_m"]),
                    "cross": item.get("cross_view_p90_m"),
                    "density": item.get("density_per_m2"),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report_path = Path(args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out) if args.out else report_path.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _pairs(report)
    states = [row["state"] for row in rows]
    errors = np.asarray([row["error"] for row in rows], dtype=float)

    # 1) state distribution
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    counts = {state: states.count(state) for state in STATES}
    ax.bar(list(counts), list(counts.values()), color=[COLORS[s] for s in counts])
    ax.set_ylabel("patches (with GT error)")
    ax.set_title("reliability states vs GT patch error (offline)")
    for index, (state, count) in enumerate(counts.items()):
        ax.text(index, count, str(count), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_states.png")
    plt.close(fig)

    # 2) score vs GT error, coloured by state
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=140)
    for state in STATES:
        subset = [row for row in rows if row["state"] == state and row["score"] is not None]
        if not subset:
            continue
        ax.scatter(
            [row["score"] for row in subset],
            [row["error"] * 1000 for row in subset],
            s=18,
            color=COLORS[state],
            label=f"{state} (n={len(subset)})",
            alpha=0.8,
        )
    ax.set_xlabel("reliability score")
    ax.set_ylabel("GT patch error median [mm]")
    ax.set_title("reliability score vs offline GT error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "score_vs_gt_error.png")
    plt.close(fig)

    # 3) B4 prediction scatter
    b4 = (report.get("b4_prediction") or {}).get("rows") or []
    xs = [
        row["predicted_visible_known_surface_m2"]
        for row in b4
        if row.get("predicted_visible_known_surface_m2") is not None
    ]
    ys = [row["actual_visible_gt_fraction"] for row in b4][: len(xs)]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=140)
    ax.scatter(xs, ys, s=26, color="#1565c0", alpha=0.85)
    ax.set_xlabel("predicted visible known surface [m²] (map-only, upper bound)")
    ax.set_ylabel("GT visible fraction (offline z-buffer)")
    ax.set_title(
        "B4 candidate quality prediction vs offline GT visibility\n"
        f"Spearman = {report.get('b4_prediction', {}).get('spearman_predicted_vs_gt_visible')}"
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "b4_prediction.png")
    plt.close(fig)

    # 4) per-frame quality cost per episode
    labels, medians, p90s = [], [], []
    for episode in report.get("episodes") or ():
        quality = episode.get("quality") or {}
        if quality.get("median_ms") is None:
            continue
        labels.append(episode["episode_id"][:22])
        medians.append(quality["median_ms"])
        p90s.append(quality.get("p90_ms") or quality["median_ms"])
    fig, ax = plt.subplots(figsize=(max(6.4, 0.7 * len(labels) + 3), 4.2), dpi=140)
    positions = np.arange(len(labels))
    ax.bar(positions, medians, color="#00897b", label="median")
    ax.errorbar(
        positions,
        medians,
        yerr=[np.zeros(len(medians)), np.maximum(np.asarray(p90s) - np.asarray(medians), 0)],
        fmt="none",
        ecolor="#37474f",
        capsize=3,
        label="p90",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("per-frame quality [ms]")
    ax.set_title("M4-2.2B per-frame quality cost (recorded real frames)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "quality_cost.png")
    plt.close(fig)

    summary = {
        "figures": [
            str(out_dir / "reliability_states.png"),
            str(out_dir / "score_vs_gt_error.png"),
            str(out_dir / "b4_prediction.png"),
            str(out_dir / "quality_cost.png"),
        ],
        "patch_samples": len(rows),
        "states": counts,
        "b4_candidates": len(xs),
    }
    (out_dir / "figures.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
