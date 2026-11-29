"""Run one scanning episode through the platform loop on Isaac Sim.

The loop is the platform's own
:func:`m2b.platform.runner.run_scan_episode`; this script only builds the Isaac
backend (:class:`m2b.platform.isaac_sim.IsaacScanSimulator`), picks a policy and
records the episode.  One invocation is one episode and one Isaac process: the
simulator has no teleport-based scene reset.

Policies
--------
``fixed``
    The 12 M2-B fixed camera poses from ``scripts/run_m2b1_scan.py``; the base
    pose is derived by the simulator from each camera pose.
``local_greedy``
    The existing ``m2b.nbv.target_nbv.plan_next_view`` stack behind the
    platform's ``LocalGreedyNBVPolicy`` planner callable.  It reads the live
    target/environment maps (never ground truth) and feeds zero-gain groups
    back into ``failed_keys``.
``mock_vlm``
    Scripted :class:`~m2b.platform.policies.mock_vlm.MockView` list.  This is
    not a VLM; it exercises the observation/action/recorder path end to end.

Examples
--------
::

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\run_m2b3_episode.py --policy fixed --max-steps 2 --label m2b3_fixed_smoke
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\run_m2b3_episode.py --policy mock_vlm --max-steps 2 --label m2b3_mock_smoke
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\run_m2b3_episode.py --policy local_greedy --max-steps 1 --label m2b3_local_smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_EPISODE_ROOT = PROJECT_ROOT / "runs" / "m2b3_episodes"
FIXED_CANDIDATES_SCRIPT = PROJECT_ROOT / "scripts" / "run_m2b1_scan.py"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fov_deg_from_intrinsics(intrinsics) -> float:
    """Vertical FOV of the sensor, i.e. what ``m2b.nbv.scoring`` expects."""
    height = float(intrinsics.height)
    fy = float(intrinsics.fy)
    if not np.isfinite(fy) or fy <= 0.0:
        raise ValueError("intrinsics.fy must be positive")
    return float(math.degrees(2.0 * math.atan(height / (2.0 * fy))))


def _load_fixed_candidates():
    """Import the M2-B fixed-view candidates without booting Isaac Sim."""
    spec = importlib.util.spec_from_file_location("run_m2b1_scan", FIXED_CANDIDATES_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {FIXED_CANDIDATES_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._fixed_candidates()


def _scripted_mock_views():
    """Deterministic scripted views for the mock policy (no perception)."""
    from m2b.platform.isaac_sim import base_pose_from_camera_pose
    from m2b.platform.policies.mock_vlm import MockView
    from rgbd_recon.robot.camera_mount import camera_optical_from_look_at

    target = (0.0, 0.0, 0.13)
    eyes = (
        ("mock_front_left", (0.72, -0.55, 0.55)),
        ("mock_top", (0.70, 0.00, 0.95)),
        ("mock_front_right", (0.72, 0.55, 0.55)),
    )
    views = []
    for view_id, eye in eyes:
        camera_pose = camera_optical_from_look_at(eye, target)
        base = base_pose_from_camera_pose(camera_pose, standoff_m=0.60)
        views.append(MockView(view_id=view_id, camera_pose=camera_pose, base_pose=base))
    return views


def _make_unique_episode_id(root: Path, label: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for attempt in range(100):
        candidate = f"{label}_{stamp}" if attempt == 0 else f"{label}_{stamp}_{attempt:02d}"
        if not (root / candidate).exists():
            return candidate
    raise RuntimeError(f"could not allocate an episode id under {root}")


def _make_local_planner(simulator, *, log=print):
    """Bridge ``ObservationBundle`` -> ``m2b.nbv.target_nbv.plan_next_view``.

    The platform observation deliberately carries no map object, so the planner
    closes over the simulator's live (GT-free) target/environment maps.  It
    returns a camera pose plus JSON-safe diagnostics; the base pose is left to
    the simulator, which verifies reachability with A* + IK.
    """
    from m2b.nbv.feasibility import FeasibilityConfig
    from m2b.nbv.target_nbv import TargetNBVConfig, plan_next_view
    from m2b.nbv.view_pool import LowAngleConfig, group_key

    state: dict[str, Any] = {
        "visited": [],
        "failed": [],
        "last_group": None,
        "last_surface": None,
    }

    def planner(observation):
        target_map = simulator.target_env.target
        env_map = simulator.target_env.env
        n_scored = 0
        surface = int(observation.coverage_state.get("target_surface", 0))
        if (
            state["last_group"] is not None
            and state["last_surface"] is not None
            and surface <= state["last_surface"]
        ):
            if state["last_group"] not in state["failed"]:
                state["failed"].append(state["last_group"])
                log(f"[m2b3] zero-gain group retired: {state['last_group']}")
        state["last_surface"] = surface
        fov = _fov_deg_from_intrinsics(observation.sensor.intrinsics)
        width = int(observation.sensor.intrinsics.width)
        height = int(observation.sensor.intrinsics.height)
        try:
            best, scored = plan_next_view(
                target_map=target_map,
                env_map=env_map,
                chain=simulator.robot.chain,
                current_q=np.asarray(observation.robot.joint_positions_rad, dtype=np.float64),
                current_base=observation.robot.base_pose,
                pool_config=LowAngleConfig(base_z_m=0.24),
                nbv_config=TargetNBVConfig(min_gain=0.0, max_gain_candidates=240),
                feasibility_config=FeasibilityConfig(
                    body_check=True,
                    max_arm_joint_delta_rad=5.5,
                    position_tolerance_m=0.15,
                    rotation_tolerance_deg=2.0,
                ),
                fov_deg=fov,
                width=width,
                height=height,
                visited_keys=tuple(state["visited"]),
                failed_keys=tuple(state["failed"]),
                grid=simulator.astar_grid(),
                base_from_arm=observation.robot.base_from_arm,
            )
            n_scored = len(scored)
        except (ValueError, RuntimeError) as exc:  # empty / degenerate map
            log(f"[m2b3] local planner unavailable: {exc}")
            return None, {
                "reason": "planner_unavailable",
                "error": str(exc),
                "map_frames": int(observation.coverage_state.get("map_frames", 0)),
            }
        if best is None:
            return None, {
                "reason": "no_gain_candidate",
                "n_scored": n_scored,
                "n_feasible": 0,
                "visited": list(state["visited"]),
                "failed": list(state["failed"]),
                "fov_deg": float(fov),
            }
        candidate = best.candidate
        group = group_key(candidate)
        diagnostic = {
            "candidate_id": str(candidate.candidate_id),
            "group_key": group,
            "family": str(candidate.metadata.get("family", candidate.kind)),
            "gain": float(best.gain),
            "score": float(best.score),
            "motion_cost": float(best.motion_cost),
            "arm_cost_rad": float(best.feasibility.arm_cost_rad),
            "n_scored": int(n_scored),
            "n_feasible": int(sum(1 for scored_item in scored if scored_item.feasibility.ok)),
            "target_world": [float(v) for v in np.asarray(candidate.target_world).reshape(-1)],
            "camera_xyz": [
                float(v) for v in np.asarray(candidate.camera_pose.translation).reshape(-1)
            ],
            "fov_deg": float(fov),
            "map_frames": int(observation.coverage_state.get("map_frames", 0)),
            "target_surface": surface,
            "failed_groups": len(state["failed"]),
        }
        state["visited"].append(str(candidate.candidate_id))
        state["last_group"] = group
        return candidate.camera_pose, diagnostic

    def retire(diagnostic, action_result):
        """Retire the exact candidate group after a safety/quality failure."""
        group = None if not isinstance(diagnostic, dict) else diagnostic.get("group_key")
        if group and group not in state["failed"]:
            state["failed"].append(str(group))
            log(f"[m2b3] failed group retired: {group} ({action_result.failure_reason})")

    planner.retire = retire
    return planner


# ---------------------------------------------------------------------------
# policy wiring
# ---------------------------------------------------------------------------


def _build_policy(name: str, simulator, args) -> tuple[Any, dict[str, Any]]:
    if name == "fixed":
        from m2b.platform.policies.fixed_view import FixedViewPolicy

        candidates = _load_fixed_candidates()
        stride = max(1, int(args.fixed_stride))
        selected = candidates[::stride][: max(1, int(args.max_steps))]
        if not selected:
            raise RuntimeError("no fixed candidates selected")
        policy = FixedViewPolicy(
            [candidate.camera_pose for candidate in selected],
            standoff_m=0.65,
            action_prefix="fixed",
        )
        meta = {
            "policy": "fixed",
            "view_ids": [str(candidate.candidate_id) for candidate in selected],
            "stride": stride,
        }
        return policy, meta

    if name == "mock_vlm":
        from m2b.platform.policies.mock_vlm import MockVLMPolicy

        views = _scripted_mock_views()
        meta = {
            "policy": "mock_vlm",
            "view_ids": [view.view_id for view in views],
            "reference_views": [(view.view_id, view.camera_pose) for view in views],
        }
        return MockVLMPolicy(views, max_replans=2), meta

    if name == "local_greedy":
        from m2b.platform.policies.local_greedy import LocalGreedyNBVPolicy

        planner = _make_local_planner(simulator)
        meta = {"policy": "local_greedy", "reference_views": []}
        return LocalGreedyNBVPolicy(
            planner,
            standoff_m=0.55,
            on_failure=getattr(planner, "retire", None),
        ), meta

    raise ValueError(f"unknown policy: {name}")


def _write_run_config(episode_dir: Path, payload: dict[str, Any]) -> None:
    (episode_dir / "run_config.json").write_text(
        json.dumps(payload, indent=2, default=float), encoding="utf-8"
    )


def _make_live_cloud_callback(directory, simulator):
    """Push the simulator's accumulated target cloud after every fused step."""
    from publish_live_cloud import publish_frame

    out = Path(directory)

    def callback(step, observation, decision, result):
        points = simulator._points
        colors = simulator._colors
        if points.shape[0] == 0:
            return
        publish_frame(
            out,
            points,
            colors_rgb=colors,
            frame_id=int(step) + 1,
            view_id=str(decision.action.action_id),
            mode="rgb",
        )

    return callback


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    from m2b.platform.safety import add_safety_filter_args
    parser.add_argument("--policy", choices=["fixed", "local_greedy", "mock_vlm"], required=True)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--label", default="m2b3_episode")
    parser.add_argument("--gui", action="store_true", help="run with the Isaac GUI visible")
    parser.add_argument("--hold-seconds", type=float, default=0.0, help="keep the GUI open after the run")
    parser.add_argument("--episode-root", default=str(DEFAULT_EPISODE_ROOT))
    parser.add_argument("--scene-usd", default=None, help="override the workcell USD")
    parser.add_argument("--map-res", type=float, default=0.02)
    parser.add_argument(
        "--fast-motion",
        action="store_true",
        help="demo speed only: higher wheel speed/update budget (changes motion timing, not policy)",
    )
    parser.add_argument("--fixed-stride", type=int, default=4, help="fixed policy: take every Nth M2-B view")
    parser.add_argument(
        "--quality-gate",
        action="store_true",
        help="enable observation quality gate (near-clip / valid target returns)",
    )
    parser.add_argument(
        "--max-near-clip-ratio",
        type=float,
        default=0.30,
        help="quality gate: reject a frame above this target near-clip ratio",
    )
    parser.add_argument(
        "--min-valid-target-points",
        type=int,
        default=1000,
        help="quality gate: minimum usable target returns",
    )
    add_safety_filter_args(parser)
    parser.add_argument(
        "--safety-clearance",
        type=float,
        default=0.12,
        help="shared safety filter: minimum camera-to-known-surface clearance (m)",
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=5,
        help="episode loop: stop after this many consecutive failed observations",
    )
    parser.add_argument("--no-views", action="store_true", help="do not write views/<tag>/ artifacts")
    parser.add_argument("--motion-trace-dir", default=None, help="write passive base-motion CSV traces here")
    parser.add_argument(
        "--live-cloud-dir",
        default=None,
        help="publish latest_cloud.npz here for scripts/live_cloud_viewer.py",
    )
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")

    episode_root = Path(args.episode_root)
    episode_root.mkdir(parents=True, exist_ok=True)
    episode_id = _make_unique_episode_id(episode_root, args.label)
    episode_dir = episode_root / episode_id

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})
    try:
        from m2b.platform.episode import EpisodeRecorder
        from m2b.platform.isaac_sim import DEFAULT_SCENE_USD, IsaacScanConfig, IsaacScanSimulator
        from m2b.platform.runner import run_scan_episode

        config = IsaacScanConfig(
            scene_usd=str(args.scene_usd) if args.scene_usd else str(DEFAULT_SCENE_USD),
            map_res_m=float(args.map_res),
            save_views=not args.no_views,
            quality_gate_enabled=bool(args.quality_gate),
            max_near_clip_ratio=float(args.max_near_clip_ratio),
            min_valid_target_points=int(args.min_valid_target_points),
            safety_filter_enabled=bool(args.safety_filter),
            safety_clearance_m=float(args.safety_clearance),
            motion_trace_dir=str(args.motion_trace_dir) if args.motion_trace_dir else None,
        )
        if args.fast_motion:
            config = dataclasses.replace(
                config,
                drive_max_linear_mps=0.80,
                drive_distance_gain=1.5,
                base_waypoint_tolerance_m=0.10,
                waypoint_max_updates=600,
                retract_updates=100,
                arm_max_updates=240,
            )
        recorder = EpisodeRecorder(episode_root, episode_id)
        simulator = IsaacScanSimulator(
            app, episode_dir=episode_dir, episode_id=episode_id, config=config
        )
        policy, policy_meta = _build_policy(args.policy, simulator, args)
        task = {
            "task_description": f"scan the S3 aircraft fuselage ({args.policy})",
            "scene_usd": config.scene_usd,
            "policy": args.policy,
            "reference_views": policy_meta.pop("reference_views", []),
        }
        summary = run_scan_episode(
            simulator=simulator,
            policy=policy,
            task=task,
            episode_id=episode_id,
            recorder=recorder,
            max_steps=int(args.max_steps),
            max_consecutive_failures=int(args.max_consecutive_failures),
            on_step=(
                None
                if not args.live_cloud_dir
                else _make_live_cloud_callback(args.live_cloud_dir, simulator)
            ),
        )
        _write_run_config(
            episode_dir,
            {
                "episode_id": episode_id,
                "policy": args.policy,
                "policy_meta": policy_meta,
                "task": {k: v for k, v in task.items() if k != "reference_views"},
                "reference_views": [
                    {"view_id": view_id, "camera_pose": pose.as_dict()}
                    for view_id, pose in task.get("reference_views", ())
                ],
                "args": {k: v for k, v in vars(args).items()},
                "simulator_config": dataclasses.asdict(config),
                "steps": int(len(summary.get("steps", ()))),
                "evaluation": summary.get("evaluation", {}),
            },
        )
        report = {
            "episode_id": episode_id,
            "episode_dir": str(episode_dir),
            "policy": args.policy,
            "steps": int(len(summary.get("steps", ()))),
            "evaluation": summary.get("evaluation", {}),
            "last_result": summary.get("last_result"),
            "terminated_reason": summary.get("terminated_reason"),
            "consecutive_failures": summary.get("consecutive_failures", 0),
        }
        print("M2B3_EPISODE_RESULT " + json.dumps(report, default=float))
        if args.gui and args.hold_seconds > 0:
            import time

            time.sleep(float(args.hold_seconds))
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
