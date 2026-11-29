"""Build the one table every figure and slide is read from.

Why this exists: after a few rounds the numbers live in per-episode curve CSVs,
``runs/registry.jsonl`` and a dozen loop JSONs.  Writing them into a report by hand
is where transcription errors start.  This script joins the three sources and emits

- ``runs/experiments/matrix_summary.csv`` (machine-readable, one row per cell),
- a markdown table on stdout (paste into a report or a slide),

and never recomputes a metric: every number comes from an evaluator CSV or the
registry.  Cells without an evaluator CSV stay ``n/a`` rather than being guessed.

Usage::

    python scripts/make_matrix_table.py
    python scripts/make_matrix_table.py --markdown-out runs/experiments/matrix_summary.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "runs" / "experiments"
REGISTRY = ROOT / "runs" / "registry.jsonl"

COLUMNS = [
    "object_id",
    "arm",
    "model",
    "condition",
    "episode",
    "decisions",
    "api_calls",
    "retries",
    "fallbacks",
    "prompt_tokens",
    "completion_tokens",
    "wall_s",
    "termination",
    "points",
    "recall_1cm",
    "recall_2cm",
    "recall_4cm",
    "precision_2cm",
    "chamfer_l1_m",
    "recall_2cm_at_8calls",
    "recall_2cm_at_16calls",
    "recall_2cm_at_32calls",
    "final_source",
    "cell_status",
    "protocol_status",
]

#: Where an episode directory can live.  The H/D live runs go under ``runs/m4_2``;
#: the older M5 experiments sit under ``runs/m5_agent/experiments``.
EPISODE_ROOTS = (ROOT / "runs" / "m4_2", ROOT / "runs" / "m5_agent" / "experiments")

#: Below this many API calls a cell cannot be read as a finished trajectory: the
#: chair H/gpt-6 cell died at 3 calls on a validator rejection (see the round-2
#: report §0.4).  Its coverage number is real but its *endpoint* is not.
MIN_CALLS_FOR_FINISHED = 8

MATCH_BUDGETS = (8, 16, 32)


def load_registry() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not REGISTRY.is_file():
        return rows
    for line in REGISTRY.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        episode = row.get("episode_id")
        if episode:
            rows[str(episode)] = row
    return rows


def load_curves() -> tuple[dict[str, list[dict]], int]:
    """episode -> its curve rows, plus how many CSV files were read.

    Several CSVs can describe one episode: the per-episode file, a re-scoring pass,
    and the concatenations written for plotting (``*_merged.csv``,
    ``budget_curve_round1.csv``).  They must never be blended -- a ``--max-points``
    re-scoring and a full-cloud one differ by up to 1.7 pp on dense D clouds -- so a
    file is split into one group per episode and the newest group wins.
    """

    newest: dict[str, tuple[float, list[dict]]] = {}
    files_read = 0
    for path in sorted(EXPERIMENTS.rglob("curve_*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        by_episode: dict[str, list[dict]] = {}
        for row in rows:
            episode = row.get("episode") or ""
            if episode:
                by_episode.setdefault(episode, []).append(row)
        if not by_episode:
            continue
        files_read += 1
        mtime = path.stat().st_mtime
        for episode, group in by_episode.items():
            previous = newest.get(episode)
            if previous is None or mtime > previous[0]:
                newest[episode] = (mtime, group)

    return {episode: group for episode, (_mtime, group) in newest.items()}, files_read


def _float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _calls(row: dict) -> int | None:
    calls = _float(row.get("api_calls"))
    return None if calls is None else int(calls)


def best_at_or_below(rows: list[dict], budget: int) -> float | None:
    best = None
    for row in rows:
        calls = _calls(row)
        recall = _float(row.get("recall_2cm"))
        if calls is None or recall is None or calls > budget:
            continue
        best = recall if best is None else max(best, recall)
    return best


def final_row(rows: list[dict]) -> dict:
    return max(rows, key=lambda row: _float(row.get("step"), -1.0))


def contract_stats(episode: str) -> tuple[int | None, int | None]:
    """How often the model broke its output contract in one episode.

    ``retries``  -- extra model calls inside a step because the answer was
                    rejected (``vlm/step_*/attempt_01..``).
    ``fallbacks`` -- steps where the rule-based planner had to take over after the
                    model failed outright (``fallback_reason`` in the step log).

    These are scaffold capabilities, not noise: a model that violates the JSON
    contract more often makes the harness do more work on its behalf, and a report
    that hides that number is comparing two systems with different amounts of
    human (here: rule) intervention.  ``None`` means the artifacts are missing --
    never 0, which would read as "this model never failed".
    """

    for root in EPISODE_ROOTS:
        candidate = root / episode
        if candidate.is_dir():
            break
    else:
        return None, None

    retries = None
    vlm = candidate / "vlm"
    if vlm.is_dir():
        retries = 0
        for step_dir in vlm.glob("step_*"):
            retries += max(0, len(list(step_dir.glob("attempt_*"))) - 1)

    fallbacks = None
    for name in ("m4_2_loop.json", "direct_loop.json"):
        report = candidate / name
        if not report.is_file():
            continue
        payload = json.loads(report.read_text(encoding="utf-8"))
        steps = payload.get("step_log") or []
        fallbacks = sum(1 for step in steps if step.get("fallback_used"))
        break
    return retries, fallbacks


def load_full_cloud_finals() -> dict[str, dict]:
    """episode -> full-cloud recall endpoints (``_scratch/final_recall_full.py``).

    The curve CSVs are scored with ``--max-points`` so a 1.6M-point cloud does not
    spend minutes on precision; that subsampling costs the D arm up to 1.7 pp.  When
    a full-cloud endpoint exists it wins, and the row says so via ``final_source``.
    """

    path = EXPERIMENTS / "round2" / "final_recall_full.csv"
    if not path.is_file():
        return {}
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            episode = row.get("episode") or ""
            if episode:
                out[episode] = row
    return out


def build_rows() -> tuple[list[dict], list[str], int]:
    registry = load_registry()
    curves, files_read = load_curves()
    full = load_full_cloud_finals()
    out: list[dict] = []
    unregistered: list[str] = []
    for episode, rows in curves.items():
        final = final_row(rows)
        meta = registry.get(episode, {})
        if not meta:
            unregistered.append(episode)
            continue
        condition = final.get("condition") or meta.get("condition") or ""
        arm = "H" if condition.startswith("H") else "D" if condition.startswith("D") else "?"
        full_row = full.get(episode, {})
        retries, fallbacks = contract_stats(episode)
        record = {
            "object_id": final.get("object_id") or meta.get("object_id") or "",
            "arm": arm,
            "model": meta.get("model") or "",
            "condition": condition,
            "episode": episode,
            "decisions": meta.get("steps_run"),
            "api_calls": meta.get("api_calls") if meta.get("api_calls") is not None else _calls(final),
            "retries": retries,
            "fallbacks": fallbacks,
            "prompt_tokens": None,
            "completion_tokens": None,
            "wall_s": meta.get("wall_s"),
            "termination": final.get("termination") or meta.get("termination"),
            "points": _float(full_row.get("points")) or _float(final.get("points")),
            "recall_1cm": _float(full_row.get("recall_1cm")) or _float(final.get("recall_1cm")),
            "recall_2cm": _float(full_row.get("recall_2cm")) or _float(final.get("recall_2cm")),
            "recall_4cm": _float(full_row.get("recall_4cm")) or _float(final.get("recall_4cm")),
            "precision_2cm": _float(final.get("precision_2cm")),
            "chamfer_l1_m": _float(final.get("chamfer_l1_m")),
            "final_source": "full-cloud" if full_row else "curve-csv(60k)",
            "cell_status": (
                "ok"
                if (record_calls := (meta.get("api_calls") if meta.get("api_calls") is not None else _calls(final))) is None
                or int(record_calls) >= MIN_CALLS_FOR_FINISHED
                else f"truncated(<{MIN_CALLS_FOR_FINISHED} calls)"
            ),
            "protocol_status": meta.get("protocol_status"),
        }
        for budget in MATCH_BUDGETS:
            record[f"recall_2cm_at_{budget}calls"] = best_at_or_below(rows, budget)
        out.append(record)
    out.sort(key=lambda r: (r["object_id"], r["arm"], str(r["model"]), r["condition"]))
    return out, unregistered, files_read


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def to_markdown(rows: list[dict]) -> str:
    head = (
        "| object | arm | model | calls | retry | fb | final R@2 | @8 | @16 | @32 | P@2 | chamfer mm | termination |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for row in rows:
        chamfer_mm = None if row["chamfer_l1_m"] is None else row["chamfer_l1_m"] * 1000.0
        lines.append(
            "| {obj} | {arm} | {model} | {calls} | {retry} | {fb} | {final} | {b8} | {b16} | {b32} | {p} | {ch} | {term} |".format(
                obj=row["object_id"],
                arm=row["arm"],
                model=row["model"] or "?",
                calls=_fmt(row["api_calls"], 0),
                retry=_fmt(row["retries"], 0),
                fb=_fmt(row["fallbacks"], 0),
                final=_fmt(row["recall_2cm"]),
                b8=_fmt(row["recall_2cm_at_8calls"]),
                b16=_fmt(row["recall_2cm_at_16calls"]),
                b32=_fmt(row["recall_2cm_at_32calls"]),
                p=_fmt(row["precision_2cm"]),
                ch=_fmt(chamfer_mm, 2),
                term=row["termination"] or "?",
            )
        )
    return head + "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(EXPERIMENTS / "matrix_summary.csv"))
    parser.add_argument("--markdown-out", default=None)
    args = parser.parse_args()

    rows, unregistered, files_read = build_rows()
    if not rows:
        print("no curve CSVs found under runs/experiments")
        return 1
    print(f"read {files_read} curve CSV(s); newest copy wins when an episode has several")
    if unregistered:
        print(f"skipped (no registry row): {', '.join(unregistered)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_path} ({len(rows)} cells)")

    table = to_markdown(rows)
    if args.markdown_out:
        Path(args.markdown_out).write_text(table, encoding="utf-8")
        print(f"wrote {args.markdown_out}")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
