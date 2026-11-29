"""M3-2 batch 2: run one episode through the live agent decision loop.

The loop is deliberately *not* ``run_scan_episode``: an agent policy decides
where to look from a :class:`ScanContext`, the decision is executed through the
M2-B4 motion chain by :class:`IsaacMotionBackend`, and the resulting frame is
fused before the next decision.  Everything below the decision layer -- base
planning, A*, IK, wheel driving, arm motion, capture -- is the unmodified M2-B4
implementation.

Two policies share this script so a comparison is fair:

* ``legacy_greedy``   -- wraps the existing M2-B4 local greedy NBV planner.
* ``mock_global_agent`` -- deterministic rule policy over the global evidence.

Ground truth is never read here.  ``--save-map`` writes the fused *observed*
surface points; the offline comparison script turns them into GT coverage.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled  # noqa: E402
from agent_harness.candidates import (  # noqa: E402
    CandidateGenerationConfig,
    GlobalCandidateProvider,
)
from agent_harness.config import HarnessConfig, PluginSection  # noqa: E402
from agent_harness.executor import DecisionExecutor  # noqa: E402
from agent_harness.motion_wiring import (  # noqa: E402
    HonestExecutionConfig,
    IsaacMotionBackend,
    IsaacPosePlanner,
)
from agent_harness.plugins import describe as describe_harness  # noqa: E402
from agent_harness.policies import LegacyGreedyPolicy, MockGlobalAgent  # noqa: E402
from agent_harness.scan_loop import AgentScanLoop, LoopConfig  # noqa: E402
from agent_harness.stop_guard import StopGuard, StopGuardConfig  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "m3_agent.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    from m2b.platform.safety import add_safety_filter_args

    add_safety_filter_args(parser)
    parser.add_argument("--policy", choices=("legacy_greedy", "mock_global_agent"), default="mock_global_agent")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--label", default="m3_2_batch2")
    parser.add_argument("--episode-root", default=str(ROOT / "runs" / "m3_2_batch2"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--memory-root", default=None, help="override agent_memory (must be relative)")
    parser.add_argument("--map-res", type=float, default=0.02)
    parser.add_argument("--scene-usd", default=None)
    parser.add_argument("--quality-gate", action="store_true")
    parser.add_argument("--max-near-clip-ratio", type=float, default=0.30)
    parser.add_argument("--min-valid-target-points", type=int, default=1000)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    parser.add_argument("--decision-log", default=None, help="directory for per-round decision JSON")
    parser.add_argument("--save-map", default=None, help="path for the fused observed-surface .npz")
    parser.add_argument("--candidate-limit", type=int, default=72)
    parser.add_argument(
        "--pool-share",
        type=float,
        default=None,
        help="fraction of the candidate budget taken from the M2-B4 view pool (0 disables it)",
    )
    parser.add_argument("--no-legacy-pool", action="store_true", help="force use_legacy_view_pool=False")
    parser.add_argument("--no-fuse", action="store_true", help="diagnostic: skip simulator.update")
    parser.add_argument(
        "--suppress-failed-candidates",
        action="store_true",
        help="experiment switch: hide a candidate from later rounds once it failed to execute",
    )
    parser.add_argument("--max-consecutive-failures", type=int, default=None)
    parser.add_argument("--spawn-x", type=float, default=None, help="initial base x (m)")
    parser.add_argument("--spawn-y", type=float, default=None, help="initial base y (m)")
    parser.add_argument("--spawn-yaw-deg", type=float, default=None, help="initial base yaw (deg)")
    return parser


def _harness_config(args) -> HarnessConfig:
    config = HarnessConfig.from_yaml(args.config)
    sections = dict(config.sections)
    evidence = sections.get("reconstruction_evidence", PluginSection(False, {}))
    options = dict(evidence.options)
    options.update({"patch_size_m": 0.15, "max_patches": 256, "reliability": True, "history_observations": 6})
    sections["reconstruction_evidence"] = PluginSection(True, options)
    sections["decision_loop"] = PluginSection(True, {"max_steps": int(args.max_steps)})
    sections["candidate_provider"] = PluginSection(True, {"max_candidates": int(args.candidate_limit)})
    config = dataclasses.replace(config, enabled=True, sections=sections)
    if args.memory_root:
        config = dataclasses.replace(config, memory_root=args.memory_root)
    return config


def _legacy_planner(simulator, base, args):
    """The M2-B4 local greedy planner, wrapped as a ScanContext policy."""

    inner = base._make_local_planner(simulator, log=print)

    def planner(context):
        observation = simulator.observation()
        pose, diagnostic = inner(observation)
        if pose is None:
            print(
                f"[m3-2] legacy planner returned no view: {diagnostic}",
                flush=True,
            )
        diagnostics = {
            "source": "legacy_local_greedy",
            "map_version": int(context.map_version),
            "candidate_meta": {k: v for k, v in dict(diagnostic).items() if k != "reference_views"},
        }
        pose_matrix = None if pose is None else np.asarray(pose.matrix(), dtype=np.float64)
        return pose_matrix, diagnostics

    return LegacyGreedyPolicy(planner)


def main() -> int:
    args = _build_parser().parse_args()
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be >= 1")

    harness_config = _harness_config(args)
    episode_root = Path(args.episode_root)
    episode_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})
    try:
        import run_m2b3_episode as base
        from m2b.platform.isaac_sim import DEFAULT_SCENE_USD, IsaacScanConfig, IsaacScanSimulator

        episode_id = base._make_unique_episode_id(episode_root, args.label)
        episode_dir = episode_root / episode_id
        episode_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"run_{episode_id}"

        isaac_config = IsaacScanConfig(
            scene_usd=str(args.scene_usd) if args.scene_usd else str(DEFAULT_SCENE_USD),
            map_res_m=float(args.map_res),
            safety_filter_enabled=bool(args.safety_filter),
            save_views=False,
            quality_gate_enabled=bool(args.quality_gate),
            max_near_clip_ratio=float(args.max_near_clip_ratio),
            min_valid_target_points=int(args.min_valid_target_points),
        )
        spawn_overrides: dict[str, object] = {}
        if args.spawn_x is not None or args.spawn_y is not None:
            spawn_overrides["spawn_xyz_m"] = (
                float(args.spawn_x if args.spawn_x is not None else 1.35),
                float(args.spawn_y if args.spawn_y is not None else 0.0),
                0.3,
            )
        if args.spawn_yaw_deg is not None:
            spawn_overrides["spawn_yaw_rad"] = float(np.deg2rad(float(args.spawn_yaw_deg)))
        if spawn_overrides:
            isaac_config = dataclasses.replace(isaac_config, **spawn_overrides)
            print(f"[m3-2] spawn override: {spawn_overrides}", flush=True)
        simulator = IsaacScanSimulator(app, episode_dir=episode_dir, episode_id=episode_id, config=isaac_config)
        wrapped = wrap_if_enabled(
            simulator,
            harness_config,
            episode_id=episode_id,
            run_id=run_id,
            anchor_episode_dir=str(episode_dir),
        )
        if not isinstance(wrapped, InstrumentedSimulator):
            raise SystemExit("the batch-2 loop requires the M3-1 harness to be enabled")

        provider_kwargs: dict[str, object] = {"max_candidates": int(args.candidate_limit)}
        if args.pool_share is not None:
            provider_kwargs["pool_share"] = float(args.pool_share)
            # An explicit share only means anything for the legacy pool, whose
            # default is now off; keep the documented ablation CLI working.
            provider_kwargs["use_legacy_view_pool"] = True
        if args.no_legacy_pool:
            provider_kwargs["use_legacy_view_pool"] = False
        provider = GlobalCandidateProvider(CandidateGenerationConfig(**provider_kwargs))
        planner = IsaacPosePlanner(wrapped)
        backend = IsaacMotionBackend(wrapped, planner=planner, execution_config=HonestExecutionConfig())
        guard = StopGuard(StopGuardConfig())
        log_dir = Path(args.decision_log) if args.decision_log else episode_dir / "decisions"
        # The harness is created on reset(), so the executor gets its trace from
        # the loop once the episode has started.
        executor = DecisionExecutor(backend, trace=None, decision_log_dir=log_dir, stop_guard=guard)

        if args.policy == "mock_global_agent":
            policy = MockGlobalAgent()
        else:
            policy = _legacy_planner(wrapped, base, args)

        loop = AgentScanLoop(
            wrapped,
            policy=policy,
            provider=provider,
            executor=executor,
            stop_guard=guard,
            legacy_policy=None,
            config=LoopConfig(
                max_steps=int(args.max_steps),
                fuse_after_execution=not args.no_fuse,
                suppress_failed_candidates=bool(args.suppress_failed_candidates),
                **(
                    {}
                    if args.max_consecutive_failures is None
                    else {"max_consecutive_failures": int(args.max_consecutive_failures)}
                ),
            ),
            decision_log_dir=log_dir,
        )
        result = loop.run(
            {
                "task_description": f"scan the S3 aircraft fuselage with {policy.name}",
                "scene_usd": isaac_config.scene_usd,
                "policy": policy.name,
            }
        )
        wrapped.finish(termination=result.termination, evaluation=None)
        harness = wrapped.harness

        map_summary = harness.map_summary().as_dict()
        report = {
            "episode_id": episode_id,
            "episode_dir": str(episode_dir),
            "policy": policy.name,
            "max_steps": int(args.max_steps),
            "steps_run": len(result.steps),
            "termination": result.termination,
            "map_summary": map_summary,
            "harness_config": harness_config.as_dict(),
            "plugins": describe_harness(harness_config),
            "loop": result.as_dict(),
        }
        (episode_dir / "batch2_loop.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )

        if args.save_map:
            belief = harness.belief
            points = belief.target_map.surface_points()
            np.savez_compressed(
                args.save_map,
                points=np.asarray(points, dtype=np.float64),
                map_version=np.asarray([harness.map_version], dtype=np.int64),
            )

        print("BATCH2_RESULT " + json.dumps(report, default=str), flush=True)
        if args.gui and args.hold_seconds > 0:
            time.sleep(float(args.hold_seconds))
        return 0
    except BaseException as exc:  # noqa: BLE001 - surface the real error to disk
        import traceback

        detail = traceback.format_exc()
        try:
            (episode_root / "batch2_error.txt").write_text(detail, encoding="utf-8")
        except Exception:
            pass
        print("BATCH2_ERROR " + detail, flush=True)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
