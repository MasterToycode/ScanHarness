"""Run the paired M5 experiment: Local Greedy baseline (A) vs Real VLM (B).

Each episode is a real Isaac Sim run driven by the frozen M2-B4 motion stack and
the calibrated Completion Gate.  A and B share scene, spawn pose, sensor, fusion
and termination authority; they differ only in the high-level policy.  Real VLM
API failures are recorded and stop the remaining B episodes - they are never
silently replaced by a mock policy.

Usage:
    python scripts/run_m5_paired_experiment.py --repeats 3
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYTHON = pathlib.Path(r"D:\isaac\sim62\Scripts\python.exe")
RUNNER = ROOT / "scripts" / "run_m4_2_live_scan.py"


def _relative(path: pathlib.Path) -> str:
    """Harness session roots must stay inside the project (relative path)."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _command(
    args: argparse.Namespace,
    *,
    label: str,
    policy: str,
    extra: list[str],
    episode_root: pathlib.Path,
    session_root: pathlib.Path,
    live_cloud: pathlib.Path,
    surface: pathlib.Path,
) -> list[str]:
    return [
        str(PYTHON),
        str(RUNNER),
        "--headless",
        "--policy",
        policy,
        *extra,
        "--max-steps",
        str(args.max_steps),
        "--completion-gate-config",
        str(args.gate),
        "--completion-gate-mode",
        "enforce",
        "--wall-clock-budget-s",
        str(args.wall_clock_budget_s),
        "--max-attitude-drift-deg",
        str(args.max_attitude_drift_deg),
        "--max-yaw-drift-deg",
        str(args.max_yaw_drift_deg),
        "--region-binding",
        "--label",
        label,
        "--episode-root",
        str(episode_root),
        "--session-root",
        _relative(session_root),
        "--live-cloud-dir",
        str(live_cloud),
        "--save-map",
        str(surface),
    ]


def _latest_episode(root: pathlib.Path, label: str) -> pathlib.Path | None:
    candidates = sorted(
        (
            path
            for path in root.glob(f"{label}*")
            if path.is_dir() and (path / "m4_2_loop.json").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def _termination(episode: pathlib.Path | None) -> dict[str, Any] | None:
    if episode is None:
        return None
    try:
        report = json.loads((episode / "m4_2_loop.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return report.get("termination") or (report.get("loop") or {}).get("termination") or {}


def _run(
    command: list[str], *, log_path: pathlib.Path, timeout_s: float
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("w", encoding="utf-8", errors="replace") as handle:
        try:
            proc = subprocess.run(
                command,
                cwd=str(ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
            code = int(proc.returncode)
            timed_out = False
        except subprocess.TimeoutExpired:
            code = 124
            timed_out = True
    return {
        "command": command,
        "exit_code": code,
        "timed_out": timed_out,
        "duration_s": round(time.time() - started, 3),
        "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--wall-clock-budget-s", type=float, default=3600.0)
    parser.add_argument("--episode-timeout-s", type=float, default=5400.0)
    parser.add_argument("--max-attitude-drift-deg", type=float, default=10.0)
    parser.add_argument("--max-yaw-drift-deg", type=float, default=20.0)
    parser.add_argument("--gate", type=pathlib.Path, default=ROOT / "configs" / "completion_gate_calibrated.json")
    parser.add_argument("--root", type=pathlib.Path, default=ROOT / "runs" / "m4_vlm_scan" / "experiments")
    parser.add_argument("--only", choices=("A", "B", "both"), default="both")
    args = parser.parse_args()

    if not args.gate.is_file():
        raise SystemExit(f"missing calibrated gate config: {args.gate}")
    root = args.root.resolve()
    episode_root = root
    session_root = root / "sessions"
    live_cloud = root / "live_cloud"
    logs = root / "logs"
    status_path = root / "run_status.json"
    root.mkdir(parents=True, exist_ok=True)

    status: dict[str, Any] = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "episodes": []}
    api_failed = False
    for repeat in range(1, args.repeats + 1):
        groups: list[tuple[str, str, list[str]]] = []
        if args.only in ("A", "both"):
            groups.append(
                (
                    f"m5_A_greedy_s{repeat}",
                    "legacy",
                    [],
                )
            )
        if args.only in ("B", "both"):
            groups.append(
                (
                    f"m5_B_vlm_s{repeat}",
                    "global_vlm",
                    ["--no-tools", "--images", "--thinking", "off"],
                )
            )
        for label, policy, extra in groups:
            if api_failed and policy == "global_vlm":
                status["episodes"].append(
                    {"label": label, "skipped": "earlier real-API failure; no mock fallback"}
                )
                continue
            episode_dir = episode_root / label
            if episode_dir.is_dir() and (episode_dir / "m4_2_loop.json").is_file():
                status["episodes"].append({"label": label, "skipped": "already complete"})
                print(f"[m5] {label}: already complete, skipping", flush=True)
                continue
            command = _command(
                args,
                label=label,
                policy=policy,
                extra=extra,
                episode_root=episode_root,
                session_root=session_root,
                live_cloud=live_cloud,
                surface=root / f"{label}_surface.npz",
            )
            print(f"[m5] {label}: starting ({policy})", flush=True)
            record = _run(
                command,
                log_path=logs / f"{label}.log",
                timeout_s=args.episode_timeout_s,
            )
            record["label"] = label
            record["policy"] = policy
            episode = _latest_episode(episode_root, label)
            termination = _termination(episode)
            record["episode_dir"] = str(episode) if episode else None
            record["termination"] = termination
            status["episodes"].append(record)
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(
                f"[m5] {label}: exit={record['exit_code']} "
                f"duration={record['duration_s']}s log={record['log']}",
                flush=True,
            )
            reason = str((termination or {}).get("reason") or "").lower()
            api_failed_here = bool(
                policy == "global_vlm"
                and record["exit_code"] != 0
            ) or ("api" in reason and "failed" in reason)
            if policy == "global_vlm" and api_failed_here:
                api_failed = True
                print(
                    "[m5] real VLM episode failed; stopping remaining B episodes "
                    "(no mock fallback)",
                    flush=True,
                )

    status["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return 1 if api_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
