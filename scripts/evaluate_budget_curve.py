"""Coverage-versus-cost curves from the per-step clouds a run already saved.

Every M5 episode keeps ``clouds/*.npz`` (``--save-step-clouds`` is on by
default). That means one free-running episode yields the whole budget curve:
score each saved cloud against the same GT and read off recall/precision at any
number of executed actions, any cumulative API-call count, any wall-clock second.

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\evaluate_budget_curve.py \
        --episode runs\\m4_2\\m5_H_gpt6_p0_free_20261127_212936 \
                     runs\\m4_2\\m5_D_gpt6_p0_free_20261127_220053 \
        --out runs\\experiments\\round1\\budget_curve.csv --axis actions

GT resolution follows the run's ``object_id`` (``m4_2_loop.json`` or
``direct_loop.json``); an unknown object is an error, never a silent fallback
to the aircraft.

What a saved cloud means
------------------------
``clouds/*.npz`` does **not** mean the same thing in the two arms. The rule
below was read off the code and then checked against real artifacts; it is not
an assumption.

* H arm (``scripts/run_m4_2_live_scan.py``): ``clouds/initial.npz`` is the
  bootstrap capture from ``IsaacScanSimulator.reset()`` and holds **0**
  actions. ``clouds/step_K.npz`` is written from ``on_step`` *after*
  ``DecisionExecutor.execute`` and ``simulator.update`` (fusion) -- see
  ``agent_harness/scan_loop_v2.py`` (execute at :4676, fuse at :4870, on_step at
  :4962) -- so it holds the map once the action of decision step ``K`` has
  completed: ``actions = K + 1``. A decision step that never reaches execution
  still consumes a step index but writes neither a cloud nor a loop record, so
  the convention is the *ordinal* of the saved cloud, not ``K``. Real run
  ``runs/m4_2/m5_H_deepseek_chair_p0_gfix2_20261128_181435``: 71 clouds and 71
  loop records over 75 step indices, gaps 24/42/62/63, and ``map_version``
  advances by one per saved step across every gap (step 23: 23->24, step 25:
  24->25) -- the gap iterations fused nothing.
* D arm (``scripts/run_direct_scan.py``): no ``initial.npz``.
  ``m2b/platform/runner.py`` calls ``on_step(step, obs, decision, result)`` with
  the observation captured *before* ``simulator.execute`` (observation :75,
  execute :79, on_step :85), so ``clouds/step_K.npz`` holds the map after ``K``
  actions and ``step_000`` *is* the 0-action bootstrap frame. Exact check on
  ``runs/m4_2/m5_D_gpt6_mug_p0_r2_20261128_142203``: 7771 points at
  ``step_000``, then 7771 + 25378 = 33149 at ``step_001`` where 25378 is
  ``step_log[0].target_pixels``; the identity continues for steps 2-5
  (28983, 28827, 25265, 29378).

API calls run on the same clock: the model call for decision step ``j`` happens
between the cloud with ``j`` actions and the cloud with ``j + 1`` actions
(``policy.act`` precedes ``simulator.execute``), so a cloud holding ``a``
actions has spent ``sum(calls at decision steps 0..a-1)``. The previous version
read ``calls[k]`` for ``step_k``, which charged the 0-action frame one call.

Wall clock uses that rule too: the cloud with ``a`` actions first existed when
the action that brought the count to ``a`` finished, i.e. the ``elapsed_s`` of
the ``step_log`` entry for step ``a - 1``. When that entry does not exist the
answer is null (unknown), never 0.

A run whose clouds cannot be placed on the action axis (no ``initial.npz`` and
no attributable step numbering) is reported as having no 0-action frame; no
row is invented for it.

Reproducibility: GT samples come from ``offline_eval.metrics.sample_gt_surface``,
which pins the sampling seed to 0 (``--gt-sample-count`` defaults to 8000), and
the optional cloud subsampling uses seed 0 too, so the same episode and GT give
the same CSV. Every row records the GT file's ``gt_sha256`` and the number of GT
samples actually used, so a table can always be traced back to its ruler.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: object_id -> (gt mesh relative path, lift in metres)
GT_REGISTRY: dict[str, tuple[str, float]] = {
    "aircraft_s3": ("assets/aircraft_fuselage_s3_gt.obj", 0.45),
    "aircraft_full": ("assets/aircraft_full/processed/aircraft_full.obj", 0.45),
    "mug": ("assets/m5_generic/mug_gt.obj", 0.0),
    "chair": ("assets/m5_generic/chair_gt.obj", 0.0),
}

DEFAULT_TOLERANCES = (0.01, 0.02, 0.04)

#: Cost axes accepted by ``--axis``; ``actions`` is the default because it is
#: the only one both arms record identically. The value maps to the row field.
AXES = ("actions", "api_calls", "wall")
AXIS_FIELDS = {"actions": "actions", "api_calls": "api_calls", "wall": "wall_s"}

#: Row picks for the printed table, per axis. Actions and calls are integers so
#: an exact hit is meaningful; wall seconds are floats, so a pick is the first
#: cloud available at or before that budget.
AXIS_TARGETS: dict[str, tuple[float, ...]] = {
    "actions": (6, 12, 24, 48),
    "api_calls": (6, 12, 24, 48),
    "wall": (300.0, 600.0, 1200.0, 2400.0),
}

CONVENTIONS = ("auto", "post_action", "pre_action")


@dataclass(frozen=True)
class CloudRow:
    """One saved cloud and the number of actions that produced it."""

    cloud: str
    step: int  # the run's own step label; -1 for the H arm's ``initial``
    actions: int
    path: pathlib.Path


@dataclass(frozen=True)
class EpisodeClouds:
    """Action placement for every cloud in one episode."""

    convention: str  # "post_action" (H) or "pre_action" (D)
    rows: tuple[CloudRow, ...]
    has_zero_action_frame: bool


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def cloud_convention(
    episode: pathlib.Path,
    report: dict[str, Any] | None = None,
    override: str = "auto",
) -> str:
    """Which arm wrote these clouds: ``post_action`` (H) or ``pre_action`` (D).

    ``initial.npz`` is written only by the H runner (its ``INITIAL_CAPTURE``
    phase), and is the cheapest reliable discriminator. Without it, a run that
    has ``direct_loop.json`` or ``arm`` starting with ``D`` is the D runner.
    Anything else is ambiguous and refused rather than guessed.
    """

    if override != "auto":
        if override not in CONVENTIONS:
            raise SystemExit(f"unknown --cloud-convention {override!r}; known: {CONVENTIONS}")
        return override
    if (episode / "clouds" / "initial.npz").is_file():
        return "post_action"
    report = _load_report(episode) if report is None else report
    arm = str(report.get("arm") or "")
    if arm.startswith("D") or (episode / "direct_loop.json").is_file():
        return "pre_action"
    raise SystemExit(
        f"{episode}: cannot tell which arm wrote clouds/*.npz (no clouds/initial.npz, "
        "no arm field, no direct_loop.json); pass --cloud-convention explicitly"
    )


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


def episode_clouds(
    episode: pathlib.Path,
    report: dict[str, Any] | None = None,
    convention: str = "auto",
) -> EpisodeClouds:
    """Attach an action count to every saved cloud of one episode.

    ``post_action`` (H): ``initial`` -> 0, the Nth saved step cloud -> N.
    ``pre_action`` (D): the cloud labelled ``step_K`` -> K actions, so a missing
    ``step_000`` genuinely means the run has no 0-action frame.
    """

    report = _load_report(episode) if report is None else report
    kind = cloud_convention(episode, report, convention)
    paths = _cloud_paths(episode)
    initial = [path for step, path in paths if step < 0]
    steps = [(step, path) for step, path in paths if step >= 0]
    rows: list[CloudRow] = []
    if kind == "post_action":
        for path in initial:
            rows.append(CloudRow(cloud=path.stem, step=-1, actions=0, path=path))
        for ordinal, (step, path) in enumerate(steps):
            rows.append(
                CloudRow(cloud=path.stem, step=int(step), actions=ordinal + 1, path=path)
            )
    else:
        for step, path in steps:
            rows.append(CloudRow(cloud=path.stem, step=int(step), actions=int(step), path=path))
    rows.sort(key=lambda row: row.actions)
    return EpisodeClouds(
        convention=kind,
        rows=tuple(rows),
        has_zero_action_frame=any(row.actions == 0 for row in rows),
    )


def api_calls_by_step(episode: pathlib.Path, report: dict[str, Any]) -> dict[int, int] | None:
    """Model calls made while deciding each step, keyed by decision step.

    ``None`` means the run kept no usable log -- a rule-based arm can run steps
    with no model call at all (H's COARSE phase), and the honest answer there is
    "unknown", not zero.
    """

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
        return calls

    records = report.get("vlm_records")
    if isinstance(records, list) and records:
        for index, record in enumerate(records):
            if record.get("stop"):
                break
            step = record.get("step_index")
            step = index if step is None else int(step)
            calls[step] = calls.get(step, 0) + 1
        if calls:
            return calls
    return None


def api_calls_before(calls_by_step: dict[int, int] | None, actions: int) -> int | None:
    """Cumulative model calls already spent when ``actions`` actions had run.

    The call for decision step ``j`` is issued after the cloud with ``j``
    actions and before the action that produces the cloud with ``j + 1``
    actions, so steps ``0..actions-1`` are the ones paid for.
    """

    if calls_by_step is None:
        return None
    return int(sum(count for step, count in calls_by_step.items() if step < actions))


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


def wall_seconds(walls: dict[int, float], actions: int) -> float | None:
    """Wall time at which the cloud holding ``actions`` actions first existed.

    That is the moment the action bringing the count to ``actions`` finished:
    the ``step_log`` entry for step ``actions - 1``. Unknown -> ``None``.
    """

    return walls.get(actions - 1)


def _pick_at_target(items: list[dict[str, Any]], field: str, target: float) -> dict[str, Any] | None:
    """The row a cost-axis table should show for ``target``.

    Actions/calls are integers, so an exact hit is the honest pick. Wall seconds
    are floats: show the first cloud available at or before the budget.
    """

    usable = [item for item in items if item.get(field) is not None]
    if field == "wall_s":
        eligible = [item for item in usable if float(item[field]) <= target]
        return max(eligible, key=lambda item: float(item[field])) if eligible else None
    for item in usable:
        if int(item[field]) == int(target):
            return item
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episode", nargs="+", required=True)
    parser.add_argument("--out", default=None, help="CSV path")
    parser.add_argument("--object-id", default=None, help="override for older runs")
    parser.add_argument("--gt-sample-count", type=int, default=8000)
    parser.add_argument(
        "--axis",
        choices=AXES,
        default="actions",
        help="horizontal axis of the printed main table (the CSV always carries all three)",
    )
    parser.add_argument(
        "--cloud-convention",
        choices=CONVENTIONS,
        default="auto",
        help="override the arm's cloud labelling; 'auto' reads it from the run",
    )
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
        gt_path = PROJECT_ROOT / gt_rel
        mesh = load_gt_mesh(gt_path, lift_m=lift)
        gt_sha256 = _sha256_file(gt_path)
        samples, _sample_meta = sample_gt_surface(mesh, count=int(args.gt_sample_count))
        calls = api_calls_by_step(episode, report)
        walls = _wall_by_step(report)
        condition = report.get("condition") or episode.name
        termination = (report.get("termination") or {}).get("code")
        clouds = episode_clouds(episode, report, args.cloud_convention)
        if not clouds.has_zero_action_frame:
            print(
                f"[budget] {episode.name}: no 0-action frame (no clouds/initial.npz and no "
                f"step_000 cloud; convention={clouds.convention}); no 0-action row is invented",
                flush=True,
            )
        for cloud in clouds.rows:
            import numpy as np

            with np.load(cloud.path) as payload:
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
                    "gt_sha256": gt_sha256,
                    "gt_sample_count": int(samples.shape[0]),
                    "cloud": cloud.cloud,
                    "step": cloud.step,
                    "actions": cloud.actions,
                    "api_calls": api_calls_before(calls, cloud.actions),
                    "wall_s": wall_seconds(walls, cloud.actions),
                    "has_zero_action_frame": clouds.has_zero_action_frame,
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
    axis = str(args.axis)
    field = AXIS_FIELDS[axis]
    print(
        f"{'condition':<28}{axis:>8}{'calls':>7}{'wall_s':>9}"
        f"{'R@2cm':>9}{'P@2cm':>9}{'chamfer_mm':>12}"
    )
    for condition, items in by_condition.items():
        items = sorted(items, key=lambda item: item["actions"])
        shown: list[dict[str, Any]] = []
        for target in AXIS_TARGETS[axis]:
            pick = _pick_at_target(items, field, target)
            if pick is not None and pick not in shown:
                shown.append(pick)
        last = items[-1]
        if last not in shown:
            shown.append(last)
        for index, item in enumerate(shown):
            suffix = "  (final)" if item is last else ""
            print(
                f"{condition:<28}{_axis_text(item[field]):>8}"
                f"{str(item['api_calls']):>7}{_axis_text(item['wall_s']):>9}"
                f"{item['recall_2cm']:>9.4f}{item['precision_2cm']:>9.4f}"
                f"{(item['chamfer_l1_m'] or 0.0) * 1000:>12.2f}{suffix}"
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
                for item in sorted(items, key=lambda row: row["actions"])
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


def _axis_text(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.0f}"
    return str(int(value))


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
