"""Write ``runs/LEDGER.csv`` - one row per run directory, with API evidence.

``runs/`` holds 30k+ files across six experiment epochs and is gitignored, so there
is no history to grep.  This script is the map: for every run directory it records
size, file count, how many ``request_log.json`` files live underneath (the only
reliable "a model was actually called here" marker), whether any tracked file cites
the directory name, and which epoch the name belongs to.

Read-only on ``runs/``; writes ``runs/LEDGER.csv`` (and prints a summary).

Usage::

    python scripts/inventory_runs.py                # summary + CSV
    python scripts/inventory_runs.py --top 20       # longer summary table

Columns::

    path, name, epoch, files, mb, api_calls, cited_by, container

``api_calls`` counts ``request_log.json`` files recursively, so an episode whose
evidence sits in ``experiments/<run>/vlm/...`` is still counted (the earlier
``<run>/vlm`` only scan reported 950 calls and missed 200+).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
LEDGER = RUNS / "LEDGER.csv"

#: Directories whose children are individual runs, so both levels are listed.
CONTAINERS = (
    "m4_2",
    "m4_2_session/scan_session",
    "m5_agent/experiments",
    "m5_generic/experiments",
    "m4_vlm_scan/experiments",
    "m4_vlm_scan/calib_sessions/scan_session",
    "m3_2_2/scan_session",
)

#: Runtime scratch that is not an experiment.
SKIP_TOP = {"experiments", "live_cloud", "registry.jsonl", "LEDGER.csv", "INDEX.md"}


def walk_stats(path: pathlib.Path) -> tuple[int, float, int]:
    files = size = calls = 0
    for base, _dirs, names in os.walk(path):
        for name in names:
            full = os.path.join(base, name)
            try:
                size += os.path.getsize(full)
            except OSError:
                continue
            files += 1
            if name == "request_log.json":
                calls += 1
    return files, round(size / (1024 * 1024), 1), calls


def cited_names() -> str:
    """Concatenated text of every tracked file that mentions ``runs/``."""
    names = subprocess.run(
        ["git", "grep", "-l", "-E", "runs/"],
        cwd=str(ROOT), capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    chunks = []
    for name in names:
        try:
            chunks.append((ROOT / name).read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    return "\n".join(chunks)


def epoch(name: str) -> str:
    if name.startswith("m5"):
        return "m5"
    if name.startswith("m4") or name.startswith("m431"):
        return "m4"
    if name.startswith("m3"):
        return "m3"
    if name.startswith("m2"):
        return "m2"
    if name.startswith("m1"):
        return "m1"
    return "other"


def rows(blob: str) -> list[dict]:
    out: list[dict] = []

    def add(path: pathlib.Path, container: str) -> None:
        files, mb, calls = walk_stats(path)
        out.append(
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "name": path.name,
                "epoch": epoch(path.name),
                "files": files,
                "mb": mb,
                "api_calls": calls,
                "cited_by": int(path.name in blob),
                "container": container,
            }
        )

    for child in sorted(RUNS.iterdir()):
        if child.name in SKIP_TOP or not child.is_dir():
            continue
        add(child, "")
    for container in CONTAINERS:
        base = RUNS / pathlib.Path(container)
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir():
                add(child, container)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    data = rows(cited_names())
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

    api = [r for r in data if r["api_calls"]]
    print(f"rows={len(data)}  dirs_with_api_calls={len(api)}  "
          f"api_calls_total={sum(r['api_calls'] for r in api)}")
    print(f"ledger -> {LEDGER.relative_to(ROOT)}")
    print("\n-- runs with the most model calls --")
    for row in sorted(api, key=lambda r: -r["api_calls"])[: args.top]:
        print(f"  {row['api_calls']:>4} calls {row['mb']:>8} MB  {row['path']}")
    print("\n-- biggest directories --")
    for row in sorted(data, key=lambda r: -r["mb"])[: args.top]:
        flag = "api" if row["api_calls"] else "   "
        print(f"  {row['mb']:>8} MB {row['files']:>6}f {flag}  {row['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
