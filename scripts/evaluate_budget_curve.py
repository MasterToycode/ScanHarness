"""Coverage-versus-cost curves from the per-step clouds a run already saved.

Every M5 episode keeps ``clouds/step_NNN.npz`` (``--save-step-clouds`` is on by
default). That means one free-running episode yields the whole budget curve:
score each saved cloud against the same GT and read off recall/precision at any
step, any cumulative API-call count, any wall-clock second.

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\evaluate_budget_curve.py \
        --episode runs\\m4_2\\m5_H_gpt6_p0_free_20261127_212936 \
                     runs\\m4_2\\m5_D_gpt6_p0_free_20261127_220000 \
        --out runs\\experiments\\round1\\budget_curve.csv

GT resolution follows the run's ``object_id`` (``m4_2_loop.json`` or
``direct_loop.json``); an unknown object is an error, never a silent fallback
to the aircraft.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: object_id -> (gt mesh relative path, lift in metres)
GT_REGISTRY: dict[str, tuple[str, float]] = {
    "aircraft_s3": ("assets/aircraft_fuselage_s3_gt.obj", 0.45),
    "mug": ("assets/m5_generic/mug_gt.obj", 0.0),
    "chair": ("assets/m5_generic/chair_gt.obj", 0.0),
}

DEFAULT_TOLERANCES = (0.01, 0.02, 0.04)


def _load_report(episode: pathlib.Path) -> dict[str, Any]:
    for name in ("direct_loop.json", "m4_2_loop.json"):
        path = episode / name
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
    return {}


def _object_id(episode: pathlib.Path, report: dict[str, Any], override: str | None) -> str:
    if override:
        return override
    value = report.get("object_id")
    if value:
        return str(value)
    raise SystemExit(
        f"{episode}: no object_id in the loop report; pass --object-id explicitly"
    )


def _api_calls_by_step(episode: pathlib.Path, report: dict[str, Any]) -> dict[int, int]:
    """Cumulative API attempts keyed by decision step, from the run's own logs."""

    calls: dict[int, int] = {}
    vlm_dir = episode / "vlm"
    if vlm_dir.is_dir():
        for step_dir in sorted(vlm_dir.glob("step_*")):
            try:
                step = int(step_dir.name.split("_")[-1])
            except ValueError:
                continue
            attempts = len(list(step_dir.glob("attempt_*")))
            calls[step] = calls.get(step, 0) + max(1, attempts)
    if calls:
        running = 0
        cumulative: dict[int, int] = {}
        last = max(calls)
        for step in range(last + 1):
            running += calls.get(step, 0)
            cumulative[step] = running
        return cumulative

    records = report.get("vlm_records")
    if isinstance(records, list) and records:
        running = 0
        cumulative = {}
        for index, record in enumerate(records):
            if record.get("stop"):
                break
            running += 1
            cumulative[index] = running
        return cumulative

    # A rule-based arm can run steps with no model call at all (H's COARSE
    # phase); with no log, the honest answer is "unknown", not zero.
    return {}


def _wall_by_step(report: dict[str, Any]) -> dict[int, float]:
    out: dict[int, float] = {}
    for entry in report.get("step_log") or ():
        step = entry.get("step")
        if step is None:
            continue
        elapsed = entry.get("elapsed_s")
        if elapsed is not None:
            out[int(step)] = float(elapsed)
    return out


def _cloud_paths(episode: pathlib.Path) -> list[tuple[int, pathlib.Path]]:
    paths: list[tuple[int, pathlib.Path]] = []
    clouds = episode / "clouds"
    if not clouds.is_dir():
        return paths
    for path in clouds.glob("*.npz"):
        stem = path.stem
        step = -1 if stem == "initial" else int(stem.split("_")[-1])
        paths.append((step, path))
    return sorted(paths)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episode", nargs="+", required=True)
    parser.add_argument("--out", default=None, help="CSV path")
    parser.add_argument("--object-id", default=None, help="override for older runs")
    parser.add_argument("--gt-sample-count", type=int, default=8000)
    parser.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="subsample each cloud to at most N points before scoring (0 = all). "
        "The D arm accumulates hundreds of thousands of raw points per step; "
        "recall@2 cm from a 60k random subset is within a few 1e-4 of the full "
        "cloud while being ~10x faster.",
    )
    parser.add_argument(
        "--match-calls",
        default="0,8,16,32",
        help="comma separated cumulative API-call budgets for the matched comparison; "
        "empty string disables the table",
    )
    args = parser.parse_args()

    from offline_eval.metrics import evaluate_cloud, load_gt_mesh, sample_gt_surface

    rows: list[dict[str, Any]] = []
    for raw in args.episode:
        episode = pathlib.Path(raw).expanduser().resolve()
        if not episode.is_dir():
            raise SystemExit(f"not a directory: {episode}")
        report = _load_report(episode)
        object_id = _object_id(episode, report, args.object_id)
        if object_id not in GT_REGISTRY:
            raise SystemExit(
                f"{episode}: unknown object_id {object_id!r}; known: {sorted(GT_REGISTRY)}"
            )
        gt_rel, lift = GT_REGISTRY[object_id]
        mesh = load_gt_mesh(PROJECT_ROOT / gt_rel, lift_m=lift)
        samples, _sample_meta = sample_gt_surface(mesh, count=int(args.gt_sample_count))
        calls = _api_calls_by_step(episode, report)
        walls = _wall_by_step(report)
        condition = report.get("condition") or episode.name
        termination = (report.get("termination") or {}).get("code")
        for step, path in _cloud_paths(episode):
            import numpy as np

            with np.load(path) as payload:
                points = np.asarray(payload["points"], dtype=float)
            if points.size == 0:
                continue
            if int(args.max_points) and points.shape[0] > int(args.max_points):
                rng = np.random.default_rng(0)  # deterministic: same subset every run
                keep = rng.choice(points.shape[0], size=int(args.max_points), replace=False)
                points = points[np.sort(keep)]
            metrics = evaluate_cloud(points, mesh=mesh, samples=samples)
            recall = {
                f"recall_{int(round(t*100))}cm": metrics["recall"].get(f"{t:.2f}m")
                for t in DEFAULT_TOLERANCES
            }
            rows.append(
                {
                    "condition": condition,
                    "episode": episode.name,
                    "object_id": object_id,
                    "step": step,
                    "api_calls": calls.get(step),
                    "wall_s": walls.get(step),
                    "points": int(points.shape[0]),
                    "recall_1cm": recall.get("recall_1cm"),
                    "recall_2cm": recall.get("recall_2cm"),
                    "recall_4cm": recall.get("recall_4cm"),
                    "precision_2cm": metrics["precision"].get("0.02m"),
                    "chamfer_l1_m": metrics["chamfer"]["l1_m"],
                    "termination": termination,
                }
            )

    if not rows:
        raise SystemExit("no clouds found; was the run started with --save-step-clouds?")

    fieldnames = list(rows[0])
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[budget] wrote {len(rows)} rows -> {out}")

    by_condition: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_condition.setdefault(str(row["condition"]), []).append(row)
    print(f"{'condition':<28}{'step':>5}{'calls':>7}{'R@2cm':>9}{'P@2cm':>9}{'chamfer_mm':>12}")
    for condition, items in by_condition.items():
        items = sorted(items, key=lambda item: item["step"])
        for target in (6, 12, 24, 48):
            pick = [item for item in items if item["step"] == target]
            if not pick:
                continue
            item = pick[0]
            print(
                f"{condition:<28}{item['step']:>5}{str(item['api_calls']):>7}"
                f"{item['recall_2cm']:>9.4f}{item['precision_2cm']:>9.4f}"
                f"{(item['chamfer_l1_m'] or 0.0) * 1000:>12.2f}"
            )
        last = items[-1]
        print(
            f"{condition:<28}{last['step']:>5}{str(last['api_calls']):>7}"
            f"{last['recall_2cm']:>9.4f}{last['precision_2cm']:>9.4f}"
            f"{(last['chamfer_l1_m'] or 0.0) * 1000:>12.2f}  (final)"
        )

    # Pre-registered comparison: recall@2 cm at matched cumulative API calls.
    # A row whose call count is unknown (no VLM log) cannot be placed on this
    # axis and is reported as unplaceable instead of guessed.
    if args.match_calls:
        budgets = [float(value) for value in str(args.match_calls).split(",") if value.strip()]
        print()
        header = "".join(f"{f'@{int(b)}calls':>11}" for b in budgets)
        print(f"{'condition':<28}{'R@2cm at matched cumulative API calls':<40}")
        print(f"{'condition':<28}{header}")
        for condition, items in by_condition.items():
            pairs = [
                (float(item["api_calls"]), float(item["recall_2cm"]))
                for item in sorted(items, key=lambda row: row["step"])
                if item["api_calls"] is not None and item["recall_2cm"] is not None
            ]
            cells = []
            for budget in budgets:
                value = _best_at_or_below(pairs, budget)
                cells.append("     n/a" if value is None else f"{value:>11.4f}")
            print(f"{condition:<28}{''.join(cells)}")
        print(
            "\n(best recall reachable at or below that many API calls; "
            "'n/a' means the run never reached that many API calls)"
        )
    return 0


def _best_at_or_below(pairs: list[tuple[float, float]], budget: float) -> float | None:
    """Best recall achieved with at most ``budget`` cumulative API calls.

    Steps with the same call count are not averaged: a cost axis asks "how good
    could this arm be for this much spend", so the best coverage observed at or
    below the budget is the honest number, and a run that stopped early reports
    ``None`` rather than a value it never paid for.
    """

    if not pairs:
        return None
    eligible = [recall for calls, recall in sorted(pairs) if calls <= budget]
    return max(eligible) if eligible else None


if __name__ == "__main__":
    raise SystemExit(main())
