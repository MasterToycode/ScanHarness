"""Backfill missing provenance fields in ``runs/registry.jsonl``.

Why this exists: the run registry was extended with ``object_id / init_pose_id /
condition / pair_id`` while a run was already in flight, so rows written before
that point carry no arm identity.  Those rows are still evidence -- the episode's
own ``m4_2_loop.json`` / ``direct_loop.json`` records the values -- so this tool
*repairs* them in place instead of dropping or duplicating rows.

Rules:

* only ``null`` / missing / empty-string fields are filled; an existing non-empty
  value is never overwritten (a real disagreement is reported and left alone);
* every change is appended to ``runs/registry_backfill_log.jsonl`` with the old
  and new value plus the file the value came from;
* the row order and all other fields are preserved;
* ``--dry-run`` prints what would change and writes nothing.

Usage::

    python scripts/backfill_registry_pair_ids.py --dry-run
    python scripts/backfill_registry_pair_ids.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "runs" / "registry.jsonl"
LOG = ROOT / "runs" / "registry_backfill_log.jsonl"

PROVENANCE_FIELDS = ("object_id", "init_pose_id", "condition", "pair_id")
#: Episode-level files that may carry the provenance, in priority order.
LOOP_FILES = ("m4_2_loop.json", "direct_loop.json")


def _load_episode_provenance(episode_dir: Path) -> tuple[dict[str, Any], str | None]:
    for name in LOOP_FILES:
        path = episode_dir / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        found = {k: data.get(k) for k in PROVENANCE_FIELDS if data.get(k)}
        return found, str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    return {}, None


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=str(REGISTRY))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    registry = Path(args.registry)
    if not registry.is_file():
        print(f"registry not found: {registry}")
        return 2

    rows = [line for line in registry.read_text(encoding="utf-8").splitlines() if line.strip()]
    changed = 0
    repairs: list[dict[str, Any]] = []

    for index, line in enumerate(rows):
        row = json.loads(line)
        episode_dir = Path(str(row.get("episode_dir") or ""))
        if not episode_dir.is_dir():
            continue
        found, source = _load_episode_provenance(episode_dir)
        if not found:
            continue
        patch: dict[str, Any] = {}
        conflicts: dict[str, Any] = {}
        for name in PROVENANCE_FIELDS:
            new = found.get(name)
            if new is None:
                continue
            old = row.get(name)
            if _blank(old):
                patch[name] = new
            elif str(old) != str(new):
                conflicts[name] = {"registry": old, "episode": new}
        if not patch:
            if conflicts:
                print(
                    f"[CONFLICT] {row.get('episode_id')}: {conflicts} "
                    f"(left as-is; resolve by hand)"
                )
            continue
        row.update(patch)
        rows[index] = json.dumps(row, ensure_ascii=False, default=str)
        changed += 1
        repair = {
            "episode_id": row.get("episode_id"),
            "patched": patch,
            "source": source,
            "conflicts": conflicts or None,
        }
        repairs.append(repair)
        print(f"[PATCH] {row.get('episode_id')}: {patch}")

    if not changed:
        print("nothing to backfill")
        return 0
    if args.dry_run:
        print(f"dry run: {changed} row(s) would be patched")
        return 0

    registry.write_text("\n".join(rows) + "\n", encoding="utf-8")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        for repair in repairs:
            handle.write(json.dumps(repair, ensure_ascii=False) + "\n")
    print(f"patched {changed} row(s); log -> {LOG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
