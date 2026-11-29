"""Run the M4-2 ablation ladder: A0-A3 thinking levels, then B0/B1 baselines.

Every group is a fresh Isaac GUI process (clean scene reset), 36-decision budget,
the same seed scene, spawn pose, sensor, motion backend, stop guard and candidate
configuration.  The driver records one JSON entry per finished episode and never
rewrites a previous group's artefacts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
RUNNER = PROJECT_ROOT / "scripts" / "run_m4_2_live_scan.py"

GROUPS: dict[str, dict[str, object]] = {
    "A0": {"policy": "deepseek", "thinking": "off", "label": "m4_2_A0_thinking_off"},
    "A1": {"policy": "deepseek", "thinking": "low", "label": "m4_2_A1_thinking_low"},
    "A2": {"policy": "deepseek", "thinking": "high", "label": "m4_2_A2_thinking_high"},
    "A3": {"policy": "deepseek", "thinking": "max", "label": "m4_2_A3_thinking_max"},
    "B0": {"policy": "legacy", "thinking": "off", "label": "m4_2_B0_local_greedy"},
    "B1": {"policy": "mock_agent", "thinking": "off", "label": "m4_2_B1_mock_agent"},
}


def _parse_result(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith("M4_2_RESULT "):
            try:
                return json.loads(line[len("M4_2_RESULT ") :])
            except json.JSONDecodeError:
                return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--groups", default="A0,A1,A2,A3,B0,B1")
    parser.add_argument("--max-steps", type=int, default=36)
    parser.add_argument("--episode-root", default=str(PROJECT_ROOT / "runs" / "m4_2"))
    parser.add_argument("--log-root", default=str(PROJECT_ROOT / "runs" / "m4_2_ablation" / "logs"))
    parser.add_argument("--summary", default=str(PROJECT_ROOT / "runs" / "m4_2_ablation" / "ablation_runs.json"))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    log_root = Path(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for name in [item.strip().upper() for item in args.groups.split(",") if item.strip()]:
        if name not in GROUPS:
            raise SystemExit(f"unknown group {name!r}; known: {', '.join(GROUPS)}")
        entry = GROUPS[name]
        if args.skip_existing and name in summary and summary[name].get("termination"):
            print(f"[ablate] skip {name} (already finished)", flush=True)
            continue
        label = str(entry["label"])
        map_path = PROJECT_ROOT / "runs" / "m4_2" / f"{label}_surface.npz"
        command = [
            PYTHON,
            str(RUNNER),
            "--policy",
            str(entry["policy"]),
            "--thinking",
            str(entry["thinking"]),
            "--max-steps",
            str(args.max_steps),
            "--label",
            label,
            "--episode-root",
            args.episode_root,
            "--gui",
            "--stop-guard-mode",
            "enforce",
            "--save-map",
            str(map_path),
            "--session-root",
            "runs/m4_2_session",
        ]
        log_path = log_root / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        print(f"[ablate] {name} start -> {log_path}", flush=True)
        started = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            log.write(proc.stdout)
        elapsed = time.time() - started
        parsed = _parse_result(proc.stdout) or {}
        summary[name] = {
            "group": name,
            "policy": entry["policy"],
            "thinking_level": entry["thinking"],
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed, 1),
            "log": str(log_path.relative_to(PROJECT_ROOT)),
            "surface_map": str(map_path.relative_to(PROJECT_ROOT)) if map_path.is_file() else None,
            "episode_id": parsed.get("episode_id"),
            "steps_run": parsed.get("steps_run"),
            "termination": (parsed.get("termination") or {}).get("code"),
            "map_summary": parsed.get("map_summary"),
            "steps": parsed.get("steps"),
            "vlm": parsed.get("vlm"),
            "errors": parsed.get("errors", []),
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[ablate] {name} done rc={proc.returncode} steps={summary[name]['steps_run']} "
            f"term={summary[name]['termination']} in {elapsed:.0f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
