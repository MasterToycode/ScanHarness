"""M4-2.1 targeted frame collection.

Replays real candidate poses from a recorded M4-2 run through the production
motion backend and records, per frame:

* RGB, metric depth, aircraft target mask, intrinsics;
* planned / actual / mapping / ground-truth camera poses;
* joint positions, base pose, execution diagnostics;
* single-frame world clouds (all valid pixels, target-only);
* fused target map arrays and surface cloud before/after the frame.

This fills fields M4-2 never persisted (depth, per-step map arrays) and feeds
E1 (single-frame geometry) and E3 (fusion).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import uuid

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_candidates(session: pathlib.Path, step: int, families: tuple[str, ...], limit: int) -> list[dict]:
    path = session / "candidates" / f"candidates_s{step:04d}.json"
    if not path.exists():
        raise SystemExit(f"candidates file not found: {path}")
    pool = json.loads(path.read_text(encoding="utf-8"))
    picked: list[dict] = []
    seen_families: dict[str, int] = {}
    for cand in pool.get("candidates") or []:
        feasibility = cand.get("motion_feasibility") or {}
        if not feasibility.get("feasible"):
            continue
        text = json.dumps({k: cand.get(k) for k in ("candidate_id", "metadata", "source")})
        family = next((f for f in ("overview", "section", "under_low", "side_low", "high", "under") if f in text), "local")
        if families and family not in families:
            continue
        if seen_families.get(family, 0) >= max(2, limit // max(1, len(families))):
            continue
        seen_families[family] = seen_families.get(family, 0) + 1
        picked.append({**cand, "_family": family})
        if len(picked) >= limit:
            break
    return picked


def _intrinsics_dict(sensor) -> dict[str, float]:
    k = sensor.intrinsics
    return {
        "fx": float(k.fx),
        "fy": float(k.fy),
        "cx": float(k.cx),
        "cy": float(k.cy),
        "width": int(k.width),
        "height": int(k.height),
    }


def _transform_dict(transform) -> dict[str, object]:
    return transform.as_dict() if hasattr(transform, "as_dict") else {"matrix": np.asarray(transform).tolist()}


def _map_arrays(target_map) -> dict[str, np.ndarray]:
    return {
        "state": np.array(target_map.state, copy=True),
        "dirs": np.array(target_map.dirs, copy=True),
        "done": np.array(target_map.done, copy=True),
        "lo": np.asarray(target_map.lo, dtype=np.float64),
        "dims": np.asarray(target_map.dims, dtype=np.int64),
        "res": np.asarray([target_map.res], dtype=np.float64),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="replay")
    parser.add_argument("--out", default="runs/m4_2_1/frames")
    parser.add_argument("--source-session", required=True)
    parser.add_argument("--candidate-steps", default="0")
    parser.add_argument("--families", default="overview,section,side_low,under_low,high,local")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--map-res", type=float, default=0.02)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--scene-usd", default="")
    parser.add_argument("--memory-root", default="runs/m4_2_1/agent_memory")
    args = parser.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ["AGENT_HARNESS_MEMORY_ROOT"] = str((ROOT / args.memory_root).resolve())

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})
    try:
        from m2b.platform.isaac_sim import DEFAULT_SCENE_USD, IsaacScanConfig, IsaacScanSimulator
        from rgbd_recon.geometry import depth_to_camera_points, transform_camera_points_to_world
        from rgbd_recon.transforms import Transform

        from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled
        from agent_harness.config import HarnessConfig
        from agent_harness.motion_backend import CameraPoseGoal
        from agent_harness.motion_wiring import HonestExecutionConfig, IsaacMotionBackend, IsaacPosePlanner

        import yaml

        out_root = ROOT / args.out
        out_root.mkdir(parents=True, exist_ok=True)
        episode_dir = out_root / f"{args.label}_{time.strftime('%Y%m%d_%H%M%S')}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        episode_id = episode_dir.name

        raw = yaml.safe_load((ROOT / "configs" / "m3_agent.yaml").read_text(encoding="utf-8")) or {}
        raw.setdefault("reconstruction_evidence", {}).update(
            {"enabled": True, "patch_size_m": 0.15, "max_patches": 256,
             "reliability": True, "history_observations": 6, "persist_sidecar": False}
        )
        raw.setdefault("persistent_memory", {})["enabled"] = True
        raw.setdefault("agent_state", {})["enabled"] = True
        for section in ("session", "world_model", "scan_state", "decision"):
            raw.setdefault(section, {})["enabled"] = False
        config = HarnessConfig.from_mapping(raw, source_path="configs/m3_agent.yaml")

        isaac_config = IsaacScanConfig(
            scene_usd=str(args.scene_usd) if args.scene_usd else str(DEFAULT_SCENE_USD),
            map_res_m=float(args.map_res),
            save_views=False,
        )
        simulator = IsaacScanSimulator(app, episode_dir=episode_dir, episode_id=episode_id, config=isaac_config)
        wrapped = wrap_if_enabled(
            simulator, config, episode_id=episode_id, run_id=f"run_{episode_id}",
            anchor_episode_dir=str(episode_dir),
        )
        if not isinstance(wrapped, InstrumentedSimulator):
            raise SystemExit("harness must be enabled for frame collection")

        session = ROOT / args.source_session
        steps = [int(s) for s in args.candidate_steps.split(",") if s.strip()]
        families = tuple(f.strip() for f in args.families.split(",") if f.strip())
        per_step = max(1, args.limit // max(1, len(steps)))
        chosen: list[dict] = []
        for step in steps:
            chosen.extend(_load_candidates(session, step, families, per_step))
        if not chosen:
            raise SystemExit("no feasible candidates selected")

        planner = IsaacPosePlanner(wrapped)
        backend = IsaacMotionBackend(wrapped, planner=planner, execution_config=HonestExecutionConfig())

        wrapped.reset({"description": "m4_2_1 targeted frame collection", "max_steps": len(chosen)})
        manifest = {
            "episode_id": episode_id,
            "source_session": str(session),
            "source_steps": steps,
            "families": list(families),
            "frames": [],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        for index, cand in enumerate(chosen):
            target_map = wrapped.harness.belief.target_map
            np.savez_compressed(episode_dir / f"frame_{index:03d}_map_before.npz", **_map_arrays(target_map))
            before_points = np.asarray(target_map.surface_points(), dtype=np.float64)
            np.savez_compressed(
                episode_dir / f"frame_{index:03d}_cloud_before.npz",
                points=before_points,
                map_version=int(wrapped.harness.map_version),
            )

            matrix = np.asarray(cand["camera_pose_world_optical"], dtype=np.float64)
            base_matrix = (
                None
                if cand.get("base_pose_world") is None
                else np.asarray(cand["base_pose_world"], dtype=np.float64)
            )
            goal = CameraPoseGoal(
                pose_world_optical=matrix,
                candidate_id=cand.get("candidate_id"),
                map_version=int(cand.get("map_version") or 0),
                base_pose_world=base_matrix,
                standoff_m=float(cand.get("standoff_m") or 0.0),
            )
            started = time.time()
            plan = backend.plan(goal)
            if not getattr(plan.feasibility, "feasible", False):
                manifest["frames"].append(
                    {"index": index, "candidate_id": cand.get("candidate_id"),
                     "family": cand.get("_family"), "status": "infeasible",
                     "reason": getattr(plan.feasibility, "reason", "unknown")}
                )
                print(f"[collect] {index:03d} infeasible: {getattr(plan.feasibility, 'reason', '?')}", flush=True)
                continue
            execution = backend.execute(plan)
            observation = wrapped.observation()
            raw_result = backend.last_result
            if raw_result is not None:
                wrapped.update(observation, raw_result)

            sensor = observation.sensor
            frame_dir = episode_dir / f"frame_{index:03d}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            np.save(frame_dir / "depth.npy", np.asarray(sensor.depth, dtype=np.float32))
            np.save(frame_dir / "target_mask.npy", np.asarray(sensor.target_mask, dtype=bool))
            np.save(frame_dir / "rgb.npy", np.asarray(sensor.rgb, dtype=np.uint8))
            (frame_dir / "intrinsics.json").write_text(json.dumps(_intrinsics_dict(sensor)), encoding="utf-8")
            (frame_dir / "poses.json").write_text(
                json.dumps(
                    {
                        "planned": _transform_dict(sensor.poses.planned),
                        "actual": _transform_dict(sensor.poses.actual),
                        "mapping": _transform_dict(sensor.poses.mapping),
                        "ground_truth": _transform_dict(sensor.poses.ground_truth) if sensor.poses.ground_truth else None,
                        "commanded_candidate": matrix.tolist(),
                    }
                ),
                encoding="utf-8",
            )

            detail = getattr(execution, "detail", {}) or {}
            robot = observation.robot
            meta = {
                "index": index,
                "candidate_id": cand.get("candidate_id"),
                "family": cand.get("_family"),
                "source": cand.get("source"),
                "standoff_m": cand.get("standoff_m"),
                "predicted_gain": (cand.get("expected_information_gain") or {}).get("total"),
                "execution_status": getattr(execution, "status", None),
                "position_error_m": getattr(execution, "position_error_m", None),
                "arm_reached": detail.get("arm_reached"),
                "base_error_m": detail.get("base_error_m"),
                "base_tilt_deg": detail.get("base_tilt_deg"),
                "pose_diagnostics": detail.get("pose_diagnostics"),
                "honest_failures": detail.get("honest_failures"),
                "observation_valid": detail.get("observation_valid"),
                "joint_positions_rad": list(robot.joint_positions_rad),
                "base_pose": _transform_dict(robot.base_pose),
                "map_version": int(wrapped.harness.map_version),
                "frame_id": int(sensor.simulation_frame_id),
                "elapsed_s": round(time.time() - started, 3),
                "depth_stats": {
                    "valid": int(np.isfinite(np.asarray(sensor.depth)).sum()),
                    "target_pixels": int(np.asarray(sensor.target_mask).sum()),
                },
            }
            (frame_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            depth = np.asarray(sensor.depth, dtype=np.float32)
            mask = np.asarray(sensor.target_mask, dtype=bool)
            points_cam, _, stats = depth_to_camera_points(depth, sensor.intrinsics)
            if points_cam.size:
                points_world = transform_camera_points_to_world(points_cam, sensor.poses.mapping)
                np.savez_compressed(
                    frame_dir / "cloud_frame_world.npz",
                    points=np.asarray(points_world, dtype=np.float32),
                    valid_pixels=int(stats.valid_pixels),
                )
                if mask.shape == depth.shape:
                    rows, cols = np.nonzero(np.isfinite(depth))
                    sel = mask[rows, cols]
                    np.savez_compressed(
                        frame_dir / "cloud_frame_target_world.npz",
                        points=np.asarray(points_world[sel], dtype=np.float32),
                        target_pixels=int(sel.sum()),
                    )

            np.savez_compressed(episode_dir / f"frame_{index:03d}_map_after.npz", **_map_arrays(target_map))
            np.savez_compressed(
                episode_dir / f"frame_{index:03d}_cloud_after.npz",
                points=np.asarray(target_map.surface_points(), dtype=np.float64),
                map_version=int(wrapped.harness.map_version),
            )
            manifest["frames"].append(
                {
                    "index": index,
                    "candidate_id": cand.get("candidate_id"),
                    "family": cand.get("_family"),
                    "status": meta["execution_status"],
                    "position_error_m": meta["position_error_m"],
                    "frame_id": meta["frame_id"],
                    "map_version": meta["map_version"],
                }
            )
            print(
                f"[collect] {index:03d} {cand.get('candidate_id')} family={cand.get('_family')} "
                f"status={meta['execution_status']} pos_err={meta['position_error_m']} "
                f"map_v={meta['map_version']}",
                flush=True,
            )

        (episode_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"COLLECT_RESULT {json.dumps({'episode_dir': str(episode_dir), 'frames': len(manifest['frames'])})}", flush=True)
        wrapped.finish(termination={"code": "COLLECT_DONE", "reason": "targeted frame collection"})
        return 0
    except BaseException as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        (ROOT / "runs" / "m4_2_1").mkdir(parents=True, exist_ok=True)
        (ROOT / "runs" / "m4_2_1" / "collect_error.txt").write_text(
            "".join(traceback.format_exception(exc)), encoding="utf-8"
        )
        os._exit(1)
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
