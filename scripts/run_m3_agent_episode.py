"""Run one scan episode with the M3-1 Agent Harness attached.

This is the **M3 entry point**.  It reuses the M2-B4 loop unchanged
(:func:`m2b.platform.runner.run_scan_episode`), the M2-B4 simulator, the M2-B4
recorder, and the M2-B4 policy wiring; the only difference is that the
simulator is optionally wrapped by
:class:`agent_harness.adapters.InstrumentedSimulator` before the loop starts.

``--harness off`` passes the raw simulator, so the episode is byte-identical to
``scripts/run_m2b3_episode.py`` — same artifacts, same timing, no
``agent_memory/`` directory.  That switch is the regression guarantee, and
``tests/test_agent_harness_integration.py`` checks it without Isaac Sim.

Examples
--------
::

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\run_m3_agent_episode.py ^
        --policy mock_vlm --max-steps 2 --label m3_mock_smoke
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\run_m3_agent_episode.py ^
        --policy fixed --max-steps 2 --harness off --label m3_legacy_regression
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled  # noqa: E402
from agent_harness.config import HarnessConfig  # noqa: E402
from agent_harness.plugins import describe as describe_harness  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from m2b.platform.safety import add_safety_filter_args

    add_safety_filter_args(parser)
    parser.add_argument("--harness", choices=("on", "off"), default="on", help="attach the M3-1 harness")
    parser.add_argument(
        "--harness-config",
        default=str(ROOT / "configs" / "m3_agent.yaml"),
        help="YAML config for the harness (ignored with --harness off)",
    )
    parser.add_argument("--policy", default="local_greedy", choices=("fixed", "local_greedy", "mock_vlm"))
    parser.add_argument("--label", default="m3_agent")
    parser.add_argument("--run-id", default=None, help="run id for the harness memory (default: derived)")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--fixed-stride", type=int, default=1, help="fixed policy: take every Nth view")
    parser.add_argument("--max-consecutive-failures", type=int, default=5)
    parser.add_argument("--episode-root", default=str(ROOT / "runs" / "m3_agent"))
    parser.add_argument("--map-res", type=float, default=0.02)
    parser.add_argument("--scene-usd", default=None)
    parser.add_argument("--quality-gate", action="store_true", help="enable the M2-B4 quality gate")
    parser.add_argument("--max-near-clip-ratio", type=float, default=0.30)
    parser.add_argument("--min-valid-target-points", type=int, default=1000)
    parser.add_argument("--safety-clearance", type=float, default=0.12)
    parser.add_argument("--no-views", action="store_true")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    parser.add_argument("--live-cloud-dir", default=None)
    return parser


def _load_harness_config(args) -> HarnessConfig:
    if args.harness == "off":
        return HarnessConfig.disabled()
    path = Path(args.harness_config)
    if not path.is_file():
        raise SystemExit(f"[m3] harness config not found: {path} (use --harness off for the legacy path)")
    return HarnessConfig.from_yaml(path)


def main() -> int:
    args = _build_parser().parse_args()
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be >= 1")

    harness_config = _load_harness_config(args)
    episode_root = Path(args.episode_root)
    episode_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})
    try:
        import run_m2b3_episode as base
        from m2b.platform.episode import EpisodeRecorder
        from m2b.platform.isaac_sim import DEFAULT_SCENE_USD, IsaacScanConfig, IsaacScanSimulator
        from m2b.platform.runner import run_scan_episode

        episode_id = base._make_unique_episode_id(episode_root, args.label)
        episode_dir = episode_root / episode_id
        run_id = args.run_id or f"run_{episode_id}"

        config = IsaacScanConfig(
            scene_usd=str(args.scene_usd) if args.scene_usd else str(DEFAULT_SCENE_USD),
            map_res_m=float(args.map_res),
            save_views=not args.no_views,
            quality_gate_enabled=bool(args.quality_gate),
            max_near_clip_ratio=float(args.max_near_clip_ratio),
            min_valid_target_points=int(args.min_valid_target_points),
            safety_filter_enabled=bool(args.safety_filter),
            safety_clearance_m=float(args.safety_clearance),
        )
        recorder = EpisodeRecorder(episode_root, episode_id)
        simulator = IsaacScanSimulator(app, episode_dir=episode_dir, episode_id=episode_id, config=config)

        # The policy is built against the *raw* simulator, exactly as in M2-B4:
        # the harness observes from the side and never intercepts decisions.
        policy, policy_meta = base._build_policy(
            args.policy, simulator, SimpleNamespace(fixed_stride=args.fixed_stride, max_steps=args.max_steps)
        )
        task = {
            "task_description": f"scan the S3 aircraft fuselage ({args.policy}, m3 harness {args.harness})",
            "scene_usd": config.scene_usd,
            "policy": args.policy,
            "reference_views": policy_meta.pop("reference_views", []),
        }

        wrapped = wrap_if_enabled(
            simulator,
            harness_config,
            episode_id=episode_id,
            run_id=run_id,
            anchor_episode_dir=str(episode_dir),
        )
        instrumented = isinstance(wrapped, InstrumentedSimulator)

        summary = run_scan_episode(
            simulator=wrapped,
            policy=policy,
            task=task,
            episode_id=episode_id,
            recorder=recorder,
            max_steps=int(args.max_steps),
            max_consecutive_failures=int(args.max_consecutive_failures),
            on_step=(
                None
                if not args.live_cloud_dir
                else base._make_live_cloud_callback(args.live_cloud_dir, simulator)
            ),
        )

        termination = summary.get("termination", {})
        evaluation = summary.get("evaluation", {})
        if instrumented:
            wrapped.finish(termination=termination, evaluation=evaluation)

        harness_report = {
            "enabled": instrumented,
            "run_id": run_id,
            "episode_id": episode_id,
            "config": harness_config.as_dict(),
            "plugins": describe_harness(harness_config),
            "counters": None
            if not instrumented
            else {
                "map_version": wrapped.harness.map_version,
                "decision_step": wrapped.harness.decision_step,
                "motion_step": wrapped.harness.motion_step,
                "observation_count": wrapped.harness.observation_count,
                "valid_observation_count": wrapped.harness.valid_observation_count,
                "invalid_observation_count": wrapped.harness.invalid_observation_count,
            },
            "map_summary": None if not instrumented else wrapped.harness.map_summary().as_dict(),
            "agent_state": None
            if not instrumented
            else (None if wrapped.harness.agent_state() is None else wrapped.harness.agent_state().as_dict()),
        }
        (episode_dir / "m3_harness.json").write_text(
            json.dumps(harness_report, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
        )

        report = {
            "episode_id": episode_id,
            "episode_dir": str(episode_dir),
            "policy": args.policy,
            "harness": args.harness,
            "instrumented": instrumented,
            "steps": int(len(summary.get("steps", ()))),
            "evaluation": evaluation,
            "last_result": summary.get("last_result"),
            "terminated_reason": summary.get("terminated_reason"),
            "consecutive_failures": summary.get("consecutive_failures", 0),
            "harness_counters": harness_report["counters"],
        }
        print("M3_AGENT_RESULT " + json.dumps(report, default=float))
        if args.gui and args.hold_seconds > 0:
            time.sleep(float(args.hold_seconds))
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
