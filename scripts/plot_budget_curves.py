"""Plot the cross-arm cost-coverage curves from ``evaluate_budget_curve.py`` CSVs.

One figure per object: x = cumulative API calls, y = recall@2 cm, one line per
arm.  A step function is drawn (coverage only ever grows) and the model-free
point (0 calls) is marked, because that point is the part of the harness that
does not spend tokens.

Usage::

    python scripts/plot_budget_curves.py --csv runs/experiments/round2/curve_mug.csv \
        --out runs/experiments/round2/fig_mug.png --title "mug (p0)"
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARM_LABEL = {
    "H_gpt6": "H (harness, gpt-6)",
    "D_gpt6": "D (direct, gpt-6)",
    "H_deepseek": "H (harness, DeepSeek)",
    "D_deepseek": "D (direct, DeepSeek)",
}
COLORS = {
    "H_gpt6": "#1f4e79",
    "D_gpt6": "#c0504d",
    "H_deepseek": "#2e75b6",
    "D_deepseek": "#e07b39",
}


def load(path: Path) -> dict[str, list[tuple[int, float]]]:
    """(cumulative calls -> best recall at or below that call count).

    Several steps can share one call count (the whole model-free coarse stage is
    ``calls == 0``); plotting them as a vertical stack would draw a fake jump at
    the origin, so duplicates collapse to the best coverage reached -- the same
    rule the matched-call table uses.
    """

    best: dict[str, dict[int, float]] = defaultdict(dict)
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            calls = row.get("api_calls") or ""
            recall = row.get("recall_2cm") or ""
            if not calls or not recall:
                continue
            key = int(float(calls))
            condition = row["condition"]
            previous = best[condition].get(key)
            value = float(recall)
            best[condition][key] = value if previous is None else max(previous, value)

    series: dict[str, list[tuple[int, float]]] = {}
    for condition, by_calls in best.items():
        running = 0.0
        points: list[tuple[int, float]] = []
        for calls in sorted(by_calls):
            running = max(running, by_calls[calls])
            points.append((calls, running))
        series[condition] = points
    return series


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="")
    parser.add_argument(
        "--annotate-zero",
        action="store_true",
        help="annotate the model-free (0 API calls) coverage point",
    )
    args = parser.parse_args()

    series = load(Path(args.csv))
    if not series:
        print(f"no rows with api_calls in {args.csv}")
        return 2

    figure, axes = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    for condition, points in series.items():
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        # step-like: coverage is monotone but only sampled at calls
        axes.step(xs, ys, where="post", label=ARM_LABEL.get(condition, condition),
                  color=COLORS.get(condition), linewidth=2)
        axes.plot(xs, ys, "o", markersize=3, color=COLORS.get(condition))
        if args.annotate_zero and xs and xs[0] == 0:
            axes.annotate(
                f"{ys[0]:.3f}", xy=(0, ys[0]), xytext=(4, -12),
                textcoords="offset points", fontsize=8,
                color=COLORS.get(condition),
            )

    axes.set_xlabel("cumulative model API calls")
    axes.set_ylabel("recall@2 cm (offline GT)")
    axes.set_ylim(0.0, 1.02)
    axes.set_xlim(left=0)
    axes.grid(True, alpha=0.3)
    axes.legend(loc="lower right", frameon=False, fontsize=9)
    if args.title:
        axes.set_title(args.title, fontsize=11)
    figure.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
