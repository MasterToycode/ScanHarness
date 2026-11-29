"""Run the M3-2 Batch 2.1 candidate-pool ablation (groups A/B/C/D).

Each group is a separate Isaac process (the simulator may only be reset once per
process), 12 decision steps, identical scene / robot / policy / budgets.  The
only knob that changes is ``pool_share`` -- the fraction of the 72-candidate
budget taken from the M2-B4 legacy view pool:

    A 0.00  pure evidence-geometry candidates
    B 0.30  mostly evidence + a little legacy
    C 0.55  the Batch 2 default mix
    D 0.80  legacy-dominated

Everything is written under ``runs/m3_2_batch2_1/``; the Batch 2 products under
``runs/m3_2_batch2/`` are never touched.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\isaac\sim62\Scripts\python.exe")
DEFAULT_RUNNER = ROOT / "scripts" / "run_m3_2_batch2_episode.py"

GROUPS: tuple[tuple[str, float], ...] = (
    ("A", 0.0),
    ("B", 0.30),
    ("C", 0.55),
    ("D", 0.80),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-root", default=str(ROOT / "runs" / "m3_2_batch2_1"))
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--candidate-limit", type=int, default=72)
    parser.add_argument("--groups", default="A,B,C,D")
    parser.add_argument("--policy", default="mock_global_agent")
    parser.add_argument("--python", default=str(PYTHON))
    parser.add_argument("--runner", default=str(DEFAULT_RUNNER))
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--suppress-failed-candidates", action="store_true")
    parser.add_argument("--max-consecutive-failures", type=int, default=None)
    return parser


def run_group(
    *,
    letter: str,
    share: float,
    args: argparse.Namespace,
    out_root: Path,
) -> dict[str, Any]:
    label = f"b21_{letter.lower()}_share{int(round(share * 100)):02d}"
    surface_path = out_root / f"{letter.lower()}_surface.npz"
    command = [
        args.python,
        str(args.runner),
        "--policy",
        str(args.policy),
        "--max-steps",
        str(int(args.max_steps)),
        "--label",
        label,
        "--episode-root",
        str(out_root),
        "--candidate-limit",
        str(int(args.candidate_limit)),
        "--pool-share",
        f"{share:.3f}",
        "--save-map",
        str(surface_path),
    ]
    if args.suppress_failed_candidates:
        command.append("--suppress-failed-candidates")
    if args.max_consecutive_failures is not None:
        command.extend(["--max-consecutive-failures", str(int(args.max_consecutive_failures))])
    record: dict[str, Any] = {
        "group": letter,
        "pool_share": share,
        "label": label,
        "surface_npz": str(surface_path.relative_to(ROOT)),
        "command": command[1:],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.dry_run:
        record["status"] = "dry_run"
        return record
    started = time.time()
    try:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=float(args.timeout_seconds),
            encoding="utf-8",
            errors="replace",
        )
        record["returncode"] = int(completed.returncode)
        record["tail"] = (completed.stdout or "").strip().splitlines()[-12:]
        record["stderr_tail"] = (completed.stderr or "").strip().splitlines()[-8:]
        record["status"] = "ok" if completed.returncode == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        record["status"] = "timeout"
        record["returncode"] = None
        record["stderr_tail"] = [f"timeout after {exc.timeout}s"]
    record["wall_time_s"] = round(time.time() - started, 1)
    record["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return record


def find_episode(out_root: Path, label: str) -> Path | None:
    matches = sorted(out_root.glob(f"{label}_*"))
    episodes = [path for path in matches if (path / "batch2_loop.json").exists()]
    return episodes[-1] if episodes else None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    wanted = [token.strip().upper() for token in str(args.groups).split(",") if token.strip()]
    groups = [(letter, share) for letter, share in GROUPS if letter in wanted]
    if not groups:
        print(f"no known groups in {args.groups!r}")
        return 2

    print(f"[b21] {len(groups)} groups -> {out_root}")
    records: list[dict[str, Any]] = []
    for letter, share in groups:
        print(f"[b21] group {letter}: pool_share={share:.2f}", flush=True)
        record = run_group(letter=letter, share=share, args=args, out_root=out_root)
        episode = None if args.dry_run else find_episode(out_root, record["label"])
        if episode is not None:
            record["episode_dir"] = str(episode.relative_to(ROOT))
        records.append(record)
        print(
            f"[b21] group {letter}: status={record['status']} "
            f"wall={record.get('wall_time_s')} episode={record.get('episode_dir')}",
            flush=True,
        )
        if record["status"] in ("failed", "timeout"):
            print(f"[b21] group {letter} did not finish cleanly; continuing with the rest")
        # Write the manifest after every group so a crash keeps the evidence.
        manifest = {"schema_version": "m3-2.1.ablation.1", "groups": records}
        (out_root / "ablation_runs.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
