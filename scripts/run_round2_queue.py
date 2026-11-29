"""Run the round-2 cross-arm matrix, one Isaac instance at a time.

Why a driver instead of a shell loop: every run must (a) be launchable from a
single command so a reviewer can reproduce the whole matrix, (b) never overlap
another Isaac process (one GPU, one Kit instance), and (c) skip a cell that
already completed, so re-running after a crash resumes instead of repeating.

Each row is one cell of the pre-registered design (see
``docs/M5_EXPERIMENT_PROTOCOL.md``): arm × object × initial pose × model.

Usage::

    python scripts/run_round2_queue.py --dry-run
    python scripts/run_round2_queue.py --objects mug chair --arms H D
    python scripts/run_round2_queue.py --only m5_H_gpt6_mug_p0_free

The queue writes ``runs/experiments/round2/queue_log.jsonl`` (one row per
attempt: label, command, exit code, wall time) and leaves per-run stdout in
``runs/experiments/round2/logs/<label>.log``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(r"D:\isaac\sim62\Scripts\python.exe")
QUEUE_DIR = ROOT / "runs" / "experiments" / "round2"
REGISTRY = ROOT / "runs" / "registry.jsonl"

SCENES = {
    "aircraft_s3": ROOT / "assets" / "m2b1" / "m2b1_workcell.usd",
    "mug": ROOT / "assets" / "m5_generic" / "mug_scene.usd",
    "chair": ROOT / "assets" / "m5_generic" / "chair_scene.usd",
}

MODELS = {
    "gpt6": ("codex/gpt-6-astra", "http://127.0.0.1:3425/v1"),
    "deepseek": ("deepseek-flash", "https://api.deepseek.com"),
}

#: Completion-token cap the D arm needs per model.  deepseek-flash is a reasoning
#: model: 2000 tokens are spent thinking and the JSON answer never appears, so the
#: pre-registered D_deepseek config uses 6000 (its hash encodes this).
D_MAX_TOKENS = {"gpt6": 2000, "deepseek": 6000}

WALL_BUDGET_S = 3000
COMMON_H = [
    "--gui",
    "--policy",
    "generic_c2f",
    "--thinking",
    "off",
    "--no-tools",
    "--images",
    "--max-steps",
    "0",
    "--generic-spatial",
    "--generic-cell-m",
    "0.10",
    "--generic-max-cells",
    "6",
    "--generic-direction-count",
    "12",
    "--completion-v2-mode",
    "enforce",
    "--completion-v2-config",
    "configs/completion_gate_v2_main.json",
    "--max-attitude-drift-deg",
    "10",
    "--max-yaw-drift-deg",
    "20",
]
COMMON_D = ["--gui", "--max-steps", "0", "--images"]


@dataclass(frozen=True)
class Cell:
    arm: str  # "H" | "D"
    object_id: str
    pose: str
    model_key: str

    @property
    def label(self) -> str:
        return f"m5_{self.arm}_{self.model_key}_{self.object_id}_{self.pose}_r2"

    @property
    def condition(self) -> str:
        return f"{self.arm}_{self.model_key}"

    def command(self) -> list[str]:
        model, base_url = MODELS[self.model_key]
        scene = SCENES[self.object_id]
        if self.arm == "H":
            return [
                str(PYTHON),
                "scripts/run_m4_2_live_scan.py",
                *COMMON_H,
                "--wall-clock-budget-s",
                str(WALL_BUDGET_S),
                "--label",
                self.label,
                "--object-id",
                self.object_id,
                "--init-pose-id",
                self.pose,
                "--condition",
                self.condition,
                "--scene-usd",
                str(scene),
                "--api-model",
                model,
                "--api-base-url",
                base_url,
            ]
        return [
            str(PYTHON),
            "scripts/run_direct_scan.py",
            *COMMON_D,
            "--wall-clock-budget-s",
            str(WALL_BUDGET_S),
            "--max-tokens",
            str(D_MAX_TOKENS[self.model_key]),
            "--scene-usd",
            str(scene),
            "--label",
            self.label,
            "--object-id",
            self.object_id,
            "--init-pose-id",
            self.pose,
            "--condition",
            self.condition,
            "--api-model",
            model,
            "--api-base-url",
            base_url,
        ]


MIN_DECISIONS_FOR_DONE = 8
"""A cell that ended after two decisions produced no science.

Real example: ``m5_D_gpt6_mug_p0_r2`` stopped with ``STOP_POLICY`` on its first
call when the ChatGPT allowance ran out.  It carries a termination record, so the
first version of this function counted the cell as finished and the matrix would
have shipped with a hole.  Eight decisions is comfortably above any smoke and well
below the shortest genuine cell (16 decisions).
"""


def completed_pairs(registry: Path | None = None) -> set[tuple[str, str, str]]:
    """(object_id, init_pose_id, condition) of *finished* free runs in the registry.

    Three conditions, each closing a way a cell can look done without being done:

    - a short smoke (``max_steps > 0``) never counts: it stops on the step budget
      by construction and would silently hide a missing free run;
    - a run whose policy never decided (``STOP_POLICY`` with no API call) carries
      a termination record but no data;
    - anything under :data:`MIN_DECISIONS_FOR_DONE` decisions is treated the same
      way.

    ``registry`` is injectable so the rule can be tested without the real tree.
    """

    path = registry if registry is not None else REGISTRY
    done: set[tuple[str, str, str]] = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("termination"):
            continue  # crashed / still running
        if int(row.get("max_steps") or 0) != 0:
            continue  # smoke, not a free run
        if str(row.get("termination")) == "STOP_POLICY" and not row.get("api_calls"):
            continue  # policy died before doing anything (e.g. quota)
        if int(row.get("steps_run") or 0) < MIN_DECISIONS_FOR_DONE:
            continue  # produced a termination but not enough behaviour to score
        done.add(
            (
                str(row.get("object_id") or ""),
                str(row.get("init_pose_id") or ""),
                str(row.get("condition") or ""),
            )
        )
    return done


def build_queue(objects: list[str], arms: list[str], models: list[str], poses: list[str]) -> list[Cell]:
    return [
        Cell(arm=arm, object_id=obj, pose=pose, model_key=model)
        for obj in objects
        for pose in poses
        for model in models
        for arm in arms
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", nargs="+", default=["mug", "chair"])
    parser.add_argument("--arms", nargs="+", default=["H", "D"], choices=["H", "D"])
    parser.add_argument("--models", nargs="+", default=["gpt6"], choices=sorted(MODELS))
    parser.add_argument("--poses", nargs="+", default=["p0"])
    parser.add_argument("--only", default=None, help="run a single label")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="run even if the cell completed")
    parser.add_argument("--stop-on-failure", action="store_true", default=True)
    args = parser.parse_args()

    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    (QUEUE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    done = completed_pairs() if not args.force else set()
    queue = build_queue(args.objects, args.arms, args.models, args.poses)
    if args.only:
        queue = [cell for cell in queue if cell.label == args.only]
        if not queue:
            print(f"no cell with label {args.only}")
            return 2

    pending = [c for c in queue if (c.object_id, c.pose, c.condition) not in done]
    print(f"queue: {len(queue)} cell(s), {len(pending)} to run, {len(queue) - len(pending)} already done")
    for cell in queue:
        state = "SKIP(done)" if cell not in pending else "RUN"
        print(f"  [{state}] {cell.label}")
    if args.dry_run or not pending:
        return 0

    log_path = QUEUE_DIR / "queue_log.jsonl"
    failures: list[str] = []
    for cell in pending:
        command = cell.command()
        stdout_path = QUEUE_DIR / "logs" / f"{cell.label}.log"
        print(f"\n=== {cell.label} ===")
        print(" ".join(command))
        started = time.time()
        with stdout_path.open("w", encoding="utf-8", errors="replace") as handle:
            process = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
        elapsed = round(time.time() - started, 1)
        record = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "label": cell.label,
            "command": command,
            "exit_code": process.returncode,
            "wall_s": elapsed,
            "log": str(stdout_path.relative_to(ROOT)),
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"exit={process.returncode} wall={elapsed}s log={record['log']}")
        if process.returncode != 0:
            failures.append(cell.label)
            if args.stop_on_failure:
                print(f"stopping queue after failure: {cell.label}")
                break

    if failures:
        print(f"\nFAILED: {failures}")
        return 1
    print("\nqueue complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
