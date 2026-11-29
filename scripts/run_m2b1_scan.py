"""M2-B headless closed-loop Online Greedy NBV scan.

The policy sees only the online VoxelMap and the robot's actual state.  Ground
truth is loaded after the loop and used only for the final report.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from m2b.platform.camera_pipeline import RawCapture, build_sensor_frame, sensor_frame_record
from m2b.platform.target_mask import TargetMaskResult, TargetMaskSource

S3_USD = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3.usd"
S3_GT = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
WORKCELL_USD = PROJECT_ROOT / "assets" / "m2b1" / "m2b1_workcell.usd"
LIFT_H_M = 0.45


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--label", default="m2b1")
    parser.add_argument("--runs-root", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument("--strategy", choices=["greedy", "fixed"], default="greedy")
    parser.add_argument("--local-baseline", action="store_true", help="disable region forcing; pure repaired local greedy")
    parser.add_argument("--no-supports", action="store_true", help="A/B: S3 aircraft on the floor, no stands")
    parser.add_argument("--map-res", type=float, default=0.02)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--live-cloud-dir", default=str(PROJECT_ROOT / "runs" / "live_cloud"))
    parser.add_argument("--hold-seconds", type=float, default=0.0, help="keep the Isaac GUI open after the run")
    args = parser.parse_args()
    if args.gui:
        args.headless = False

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": bool(args.headless), "width": 1280, "height": 720})

    import isaacsim.core.experimental.utils.app as app_utils
    import omni.usd

    from m2b.mapping.target_env import (
        CLASS_ENV,
        CLASS_TARGET,
        TargetEnvMap,
        class_ids_from_instances,
    )
    from m2b.mapping.voxel_map import MapSpec
    from m2b.mobile.robot import spawn_mobile_manipulator
    from m2b.motion.astar import BaseGrid, GridSpec
    from m2b.nbv.feasibility import FeasibilityConfig, check_candidate
    from m2b.nbv.candidates import ViewCandidate
    from m2b.nbv.greedy import GreedyConfig, ScoredCandidate, select_best
    from m2b.nbv.target_nbv import TargetNBVConfig, plan_next_view
    from m2b.nbv.view_pool import LowAngleConfig, group_key
    from m2b.state import DecisionRecord, ScanState
    from rgbd_recon.geometry import reconstruct_frame
    from rgbd_recon.io import create_run_dir, save_pointcloud_ply, save_rgb_png, write_json
    from rgbd_recon.sim.capture import capture_frame
    from rgbd_recon.types import RGBDFrame
    from rgbd_recon.types import PointCloud
    from rgbd_recon.transforms import WORLD_FRAME

    from isaacsim.core.experimental.objects import DomeLight, GroundPlane
    from isaacsim.core.experimental.utils import semantics
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    DomeLight("/World/DomeLight").set_intensities(900.0)
    GroundPlane(
        "/World/Ground",
        sizes=6.0,
        colors="gray",
        templates=None,
        positions=np.array([[0.0, 0.0, 0.0]]),
    )
    workcell_path = "/World/Workcell"
    workcell = UsdGeom.Xform.Define(stage, workcell_path)
    _scene_usd = S3_USD if args.no_supports else WORKCELL_USD
    workcell.GetPrim().GetReferences().AddReference(_scene_usd.resolve().as_posix())
    robot = spawn_mobile_manipulator(app, spawn_xyz_m=(1.35, 0.0, 0.30), yaw_rad=math.pi)
    app_utils.play(commit=True)
    robot.hold_home(3)

    # Semantic labels are an observation-level classification of the *visible
    # first return*, not a GT mask: the policy only learns target vs env at
    # pixels the camera actually sees.  Mesh prims are labelled so the
    # semantic annotator returns a class image for the same RGB-D frame.
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if "SupportStands" in path:
            semantics.add_labels(prim, labels="Support")
        elif "/Aircraft/" in path or path.startswith(workcell_path + "/Aircraft"):
            semantics.add_labels(prim, labels="Aircraft")
        elif path.startswith("/World/Ground"):
            semantics.add_labels(prim, labels="Ground")
        elif path.startswith("/World/Robot") or "UR10e" in path or "carter" in path:
            semantics.add_labels(prim, labels="Environment")
    _mesh_paths = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    print(f"[m2b1] mesh prims={len(_mesh_paths)} sample={_mesh_paths[:6]}", flush=True)

    # Put the wrist camera in a known useful bootstrap pose before the first
    # frame; the NBV loop takes over immediately afterwards.
    from rgbd_recon.robot.camera_mount import camera_optical_from_look_at, tool_from_camera_optical
    from rgbd_recon.robot.ik import solve_ik

    boot_cam = camera_optical_from_look_at((0.55, -0.55, 0.75), (0.0, 0.0, 0.55))
    boot_tool = boot_cam.compose(tool_from_camera_optical().inverse())
    boot_target = robot.world_from_base().compose(robot.base_from_arm()).inverse().compose(boot_tool)
    boot_ik = solve_ik(robot.chain, boot_target, initial_q=robot.read_joint_positions())
    if boot_ik.ok and boot_ik.q is not None:
        robot.set_joint_targets(boot_ik.q)
    for _ in range(240):
        app.update()

    stage = omni.usd.get_context().get_stage()
    run_dir = create_run_dir(args.runs_root, label=args.label)
    simulation_frame_counter = 0
    _save_json(run_dir / "run_config.json", vars(args))
    goal_dir = Path(args.live_cloud_dir)
    goal_dir.mkdir(parents=True, exist_ok=True)
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from publish_live_cloud import publish_frame, publish_plan
    except Exception:
        publish_frame = None
        publish_plan = None

    target_env = TargetEnvMap(
        MapSpec(res=float(args.map_res), min_dirs=2, min_angle_deg=35.0, pad=0.2),
        bounds=[[-1.8, -1.3, -0.2], [1.8, 1.3, 1.2]],
    )
    map = target_env.target
    state = ScanState(
        accumulated_points=np.zeros((0, 3), dtype=np.float32),
        accumulated_colors=np.zeros((0, 3), dtype=np.uint8),
        voxel_map=map,
        current_base_pose=robot.world_from_base(),
        current_camera_pose=robot.camera_pose(),
        current_joints=robot.read_joint_positions(),
        scan_budget=int(args.max_iterations),
    )
    log: list[dict] = []
    started = time.perf_counter()

    def _semantic_classes(sem_ids, sem_info):
        """Map Isaac semantic ids to the 0/1/2 target/environment contract."""
        target_ids, env_ids = set(), set()
        id_to_labels = (sem_info or {}).get("idToLabels", {})
        for raw_id, label in dict(id_to_labels).items():
            name = label.get("class", "") if isinstance(label, dict) else str(label)
            name_l = str(name).lower()
            try:
                class_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            if "aircraft" in name_l:
                target_ids.add(class_id)
            elif any(k in name_l for k in ("support", "ground", "environment", "robot")):
                env_ids.add(class_id)
        if not target_ids:
            print(
                f"[m2b1] no target semantic ids; labels={id_to_labels}",
                flush=True,
            )
            return np.zeros(np.asarray(sem_ids).shape, dtype=np.uint8)
        return class_ids_from_instances(
            sem_ids,
            target_ids=target_ids,
            env_ids=env_ids,
        )

    def _read_labels():
        sem, info = robot.capture_camera.semantic_labels()
        if sem is not None:
            print(
                f"[m2b1] raw semantic unique={np.unique(sem, return_counts=True)} "
                f"info={info}",
                flush=True,
            )
            return _semantic_classes(sem, info)
        # Annotator not ready yet; wait for the same frame's semantic buffer.
        for _ in range(20):
            app.update()
            sem, info = robot.capture_camera.semantic_labels()
            if sem is not None:
                print(
                    f"[m2b1] raw semantic unique={np.unique(sem, return_counts=True)} "
                    f"info={info}",
                    flush=True,
                )
                return _semantic_classes(sem, info)
        return None

    def observe(tag: str) -> dict:
        nonlocal simulation_frame_counter
        frame, capture_info = capture_frame(app, robot.capture_camera, frame_id=tag, max_updates=240)
        robot.capture_camera.refresh()
        fk_pose = robot.camera_pose()
        gt_pose = robot.capture_camera.camera_pose
        labels = _read_labels()
        if labels is None:
            raise RuntimeError("semantic_segmentation annotator returned no data")
        print(
            f"[m2b1] labels unique={np.unique(labels, return_counts=True)}",
            flush=True,
        )
        target_mask = TargetMaskResult(
            mask=(labels == CLASS_TARGET),
            source=TargetMaskSource.ORACLE_SEMANTIC,
            source_detail="isaac semantic_segmentation",
            class_map=labels,
        )
        sensor = build_sensor_frame(
            RawCapture(
                simulation_frame_id=simulation_frame_counter,
                timestamp=float(frame.timestamp),
                rgb=frame.rgb,
                depth=frame.depth,
                intrinsics=frame.intrinsics,
                planned_pose=None,
                actual_pose=fk_pose,
                ground_truth_pose=gt_pose,
            ),
            target_mask=target_mask,
            min_depth_m=0.05,
            min_target_pixels=50,
        )
        simulation_frame_counter += 1
        if not sensor.observation_valid:
            raise RuntimeError(f"invalid observation {tag}: {sensor.invalid_reason}")
        # The cloud is the target only: support/ground pixels stay in the
        # environment map but never enter the fuselage reconstruction.
        target_depth = np.where(sensor.target_mask, sensor.depth, np.inf).astype(
            np.float32, copy=False
        )
        target_frame = replace(frame, depth=target_depth)
        fk_frame = replace(target_frame, camera_pose=fk_pose)
        result = reconstruct_frame(fk_frame, min_depth_m=0.05)
        state.add_points(result.pointcloud_world.points, result.pointcloud_world.colors)
        delta = target_env.update(frame.depth, labels, fk_pose.matrix(), frame.intrinsics.K)
        state.map_revision += 1
        state.current_base_pose = robot.world_from_base()
        state.current_camera_pose = fk_pose
        state.current_joints = robot.read_joint_positions()
        rec = {
            "tag": tag,
            "base": state.current_base_pose.as_dict(),
            "camera_fk": fk_pose.as_dict(),
            "camera_gt": gt_pose.as_dict(),
            "camera_pipeline": sensor_frame_record(sensor),
            "observation_valid": sensor.observation_valid,
            "joints": state.current_joints.tolist(),
            "depth_finite": int(capture_info["depth_finite_pixels"]),
            "depth_valid": sensor.depth_valid_pixels,
            "labels_target_px": int(delta.get("n_target_px", 0)),
            "target_valid_px": sensor.target_valid_pixels,
            "labels_env_px": int(delta.get("n_env_px", 0)),
            "labels_ignore_px": int(delta.get("n_ignore_px", 0)),
            "map_delta": delta,
            "est_coverage": target_env.estimated_coverage(),
            "points_added": int(result.pointcloud_world.size),
        }
        # save a frame-level local cloud and RGB for the record
        view_dir = run_dir / "views" / tag
        view_dir.mkdir(parents=True, exist_ok=True)
        from rgbd_recon.io import save_depth_vis_png, save_intrinsics_json
        save_rgb_png(view_dir / "RGB.png", frame.rgb)
        np.save(view_dir / "Depth.npy", frame.depth)
        np.save(view_dir / "semantic_labels.npy", labels.astype(np.uint8))
        save_depth_vis_png(view_dir / "Depth.png", frame.depth)
        save_intrinsics_json(view_dir / "intrinsics.json", frame.intrinsics)
        save_pointcloud_ply(view_dir / "pointcloud_camera.ply", result.pointcloud_camera)
        save_pointcloud_ply(view_dir / "pointcloud_world_fk.ply", result.pointcloud_world)
        write_json(view_dir / "metadata.json", rec)
        if publish_frame is not None and state.accumulated_points.shape[0]:
            publish_frame(
                goal_dir,
                state.accumulated_points,
                colors_rgb=state.accumulated_colors,
                frame_id=state.map_revision,
                view_id=tag,
                mode="rgb",
            )
        log.append(rec)
        return rec

    observe("init")
    selections: list[dict] = []
    used_candidate_ids: set[str] = set()
    failed_groups: set[str] = set()
    selected_target_counts: dict[int, int] = {}
    selected_side_counts: dict[int, int] = {1: 0, -1: 0}
    fixed = _fixed_candidates() if args.strategy == "fixed" else []
    for iteration in range(int(args.max_iterations)):
        grid = target_env.astar_grid(GridSpec(res_m=0.05, margin_m=2.0, robot_radius_m=0.30))
        if fixed:
            c = fixed.pop(0)
            path = grid.plan(np.asarray(state.current_base_pose.translation[:2]), c.base_xy)
            fe = check_candidate(
                c,
                chain=robot.chain,
                current_q=state.current_joints,
                map=target_env.occupancy_map(),
                world_from_base=c.base_pose.compose(robot.base_from_arm()),
                config=FeasibilityConfig(body_check=True, max_arm_joint_delta_rad=5.5),
            )
            best = ScoredCandidate(c, 1.0, path, fe, path.length_m, 1.0)
            scored = [best]
        else:
            best, scored = plan_next_view(
                target_map=target_env.target,
                env_map=target_env.env,
                chain=robot.chain,
                current_q=state.current_joints,
                current_base=state.current_base_pose,
                pool_config=LowAngleConfig(base_z_m=0.24),
                nbv_config=TargetNBVConfig(min_gain=0.0, max_gain_candidates=240),
                feasibility_config=FeasibilityConfig(
                    body_check=True,
                    max_arm_joint_delta_rad=5.5,
                    position_tolerance_m=0.15,
                    rotation_tolerance_deg=2.0,
                ),
                fov_deg=58.7,
                width=args.width,
                height=args.height,
                visited_keys=used_candidate_ids | {r["tag"] for r in log},
                failed_keys=failed_groups,
                grid=grid,
                base_from_arm=robot.base_from_arm(),
            )
        if best is None:
            _save_json(
                run_dir / "stop_reason.json",
                {
                    "reason": "no_feasible_candidate",
                    "iteration": iteration,
                    "n_scored": len(scored),
                    "top": [
                        {
                            "id": s.candidate.candidate_id,
                            "gain": float(s.gain),
                            "feasible": bool(s.feasibility.ok),
                            "reason": s.feasibility.reason,
                            "path_m": float(s.base_path.length_m) if np.isfinite(s.base_path.length_m) else None,
                            "score": float(s.score) if np.isfinite(s.score) else None,
                        }
                        for s in scored[:20]
                    ],
                },
            )
            break
        # Persist the complete evaluated candidate set, not only the top-20.
        # `scored` is the stratified 240-candidate subset that actually got a
        # feasibility check; pre-truncation pool counts are logged in
        # `summary.json` by view_pool.
        cand_dir = run_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            cand_dir / f"iter_{iteration:02d}.json",
            {
                "iteration": iteration,
                "selected_id": best.candidate.candidate_id,
                "n_scored": len(scored),
                "candidates": [
                    {
                        "id": s.candidate.candidate_id,
                        "family": s.candidate.metadata.get("family"),
                        "target_index": s.candidate.metadata.get("target_index"),
                        "target_world": np.asarray(s.candidate.target_world).tolist(),
                        "base_xy": list(s.candidate.base_xy),
                        "camera_xyz": np.asarray(s.candidate.camera_pose.translation).tolist(),
                        "gain": float(s.gain),
                        "path_m": float(s.base_path.length_m) if np.isfinite(s.base_path.length_m) else None,
                        "arm_cost_rad": float(s.feasibility.arm_cost_rad) if np.isfinite(s.feasibility.arm_cost_rad) else None,
                        "score": float(s.score) if np.isfinite(s.score) else None,
                        "feasible": bool(s.feasibility.ok),
                        "reason": s.feasibility.reason,
                        "position_error_m": float(s.feasibility.position_error_m) if np.isfinite(s.feasibility.position_error_m) else None,
                        "rotation_error_deg": float(s.feasibility.rotation_error_deg) if np.isfinite(s.feasibility.rotation_error_deg) else None,
                        "camera_clearance_m": float(s.feasibility.camera_clearance_m) if np.isfinite(s.feasibility.camera_clearance_m) else None,
                    }
                    for s in scored
                ],
            },
        )
        for _s in scored:
            if _s.candidate.metadata.get("family") in ("section", "overview"):
                print(
                    f"[m2b1][family] {_s.candidate.candidate_id} gain={_s.gain:.1f} "
                    f"ok={_s.feasibility.ok} reason={_s.feasibility.reason} "
                    f"poserr={_s.feasibility.position_error_m:.4f} "
                    f"roterr={_s.feasibility.rotation_error_deg:.4f} "
                    f"camclr={_s.feasibility.camera_clearance_m:.4f}",
                    flush=True,
                )
        # Coverage-diversity guard: the audit showed all 12 selections aimed at
        # the same mid-body target while the nose/tail and opposite flank never
        # entered the aiming set.  Before repeating a target cluster, visit the
        # least-used target cluster and take its best feasible candidate.  The
        # pool and scores are rebuilt every round; this is a coverage constraint
        # on the online argmax, not a precomputed booklet.
        if not fixed and not args.local_baseline and scored:
            feasible_scored = [
                s for s in scored
                if s.feasibility.ok and np.isfinite(s.score)
            ]
            # Four wide whole-body views first: four 90-degree stations at the
            # same height.  These are generated from the current map centre and
            # are deliberately not frontier-gain-ranked, because the audit
            # showed the frontier score has no term that rewards seeing the
            # whole fuselage.
            if iteration < 6:
                sections = [
                    s for s in feasible_scored
                    if s.candidate.metadata.get("family") == "section"
                ]
                if sections:
                    best = max(sections, key=lambda s: (s.gain, s.score))
                else:
                    wanted_az = (0, 3, 6, 9)[iteration % 4]
                    overview = [
                        s for s in feasible_scored
                        if s.candidate.metadata.get("family") == "overview"
                        and int(s.candidate.metadata.get("azimuth_index", -1)) == wanted_az
                    ]
                    if overview:
                        best = max(overview, key=lambda s: (s.gain, s.score))
            if best is None or iteration >= 4:
                pass
        if not fixed and not args.local_baseline and iteration >= 6 and scored:
            feasible_scored = [
                s for s in scored
                if s.feasibility.ok and np.isfinite(s.score) and s.gain >= 1.0
            ]
            if feasible_scored:
                # Alternate the lateral side.  The audit found 10/12 decisions
                # from y<0 and only 2 from y>0; forcing the least-used side is
                # a coverage constraint, not a precomputed route.
                side_of = {
                    id(s): (1 if float(s.candidate.base_xy[1]) > 0.0 else -1)
                    for s in feasible_scored
                }
                min_side = min(selected_side_counts[1], selected_side_counts[-1])
                side_subset = [
                    s for s in feasible_scored
                    if selected_side_counts[side_of[id(s)]] == min_side
                ] or feasible_scored
                counts = {}
                for s in side_subset:
                    ti = int(s.candidate.metadata.get("target_index", -1))
                    counts[ti] = selected_target_counts.get(ti, 0)
                min_use = min(counts.values())
                subset = [
                    s for s in side_subset
                    if selected_target_counts.get(int(s.candidate.metadata.get("target_index", -1)), 0) == min_use
                ]
                best = max(subset, key=lambda s: (s.score, s.gain))
        state.iteration = iteration
        c = best.candidate
        selected_target_counts[int(c.metadata.get("target_index", -1))] = (
            selected_target_counts.get(int(c.metadata.get("target_index", -1)), 0) + 1
        )
        selected_side_counts[1 if float(c.base_xy[1]) > 0.0 else -1] += 1
        print(
            f"[m2b1] selected {c.candidate_id} family={c.metadata.get('family')} "
            f"base={c.base_xy} eye={c.camera_pose.translation} target={c.target_world}",
            flush=True,
        )
        used_candidate_ids.add(c.candidate_id)
        if publish_plan is not None:
            try:
                publish_plan(
                    goal_dir,
                    iteration=iteration,
                    candidate_xy=np.asarray(
                        [s.candidate.base_xy for s in scored if s.feasibility.ok], dtype=np.float32
                    ),
                    camera_xyz=np.asarray(
                        [
                            s.candidate.camera_pose.translation
                            for s in scored
                            if s.feasibility.ok
                        ],
                        dtype=np.float32,
                    ),
                    path_xy=np.asarray(best.base_path.points_xy, dtype=np.float32),
                    selected_xy=c.base_xy,
                    base_xy=np.asarray(state.current_base_pose.translation[:2], dtype=np.float32),
                    gain=best.gain,
                    score=best.score,
                    feasible_count=sum(1 for s in scored if s.feasibility.ok),
                    selected_id=c.candidate_id,
                )
            except Exception as exc:  # noqa: BLE001 - visualization must not stop the scan
                print(f"[m2b] plan publish failed: {exc}", flush=True)
        rec = DecisionRecord(
            iteration=iteration,
            map_revision=state.map_revision,
            candidate_id=c.candidate_id,
            base_pose=c.base_pose,
            camera_pose=c.camera_pose,
            predicted_gain=best.gain,
            base_path_length_m=best.base_path.length_m,
            arm_motion_cost_rad=best.feasibility.arm_cost_rad,
            feasibility={"reason": best.feasibility.reason, "clearance": best.feasibility.clearance_m},
            score=best.score,
            selected=True,
        )
        # Retract, then drive the actual wheels along the planned path.
        robot.set_joint_targets(robot.config.home_joints_rad)
        for _ in range(180):
            app.update()
        path = best.base_path.points_xy
        target_yaw = float(math.atan2(c.base_pose.rotation[1, 0], c.base_pose.rotation[0, 0]))
        for wp in path[1:]:
            for _ in range(900):
                pose = robot.world_from_base()
                dx = float(wp[0] - pose.translation[0])
                dy = float(wp[1] - pose.translation[1])
                dist = math.hypot(dx, dy)
                if dist < 0.06:
                    break
                heading = math.atan2(dy, dx)
                err = _wrap(heading - _yaw_from(pose))
                v = min(0.30, max(0.04, 0.8 * dist))
                omega = max(-0.7, min(0.7, 1.6 * err))
                r = robot.drive.config.wheel_radius_m
                wb = robot.drive.config.wheel_base_m
                robot.drive.set_wheel_velocity((v - omega * wb * 0.5) / r, (v + omega * wb * 0.5) / r)
                robot.drive.step(1)
            else:
                rec.execution_result = "base_timeout"
                rec.failure_reason = "execution_timeout"
                break
        robot.drive.set_wheel_velocity(0.0, 0.0)
        robot.drive.step(20)
        # yaw to the candidate base heading
        for _ in range(300):
            pose = robot.world_from_base()
            err = _wrap(target_yaw - _yaw_from(pose))
            if abs(err) < math.radians(2.0):
                break
            r = robot.drive.config.wheel_radius_m
            wb = robot.drive.config.wheel_base_m
            omega = max(-0.6, min(0.6, 1.2 * err))
            robot.drive.set_wheel_velocity(-omega * wb * 0.5 / r, omega * wb * 0.5 / r)
            robot.drive.step(1)
        robot.drive.set_wheel_velocity(0.0, 0.0)
        robot.drive.step(10)
        actual_base = robot.world_from_base()
        base_err = float(np.linalg.norm(actual_base.translation[:2] - c.base_xy))
        rec.feasibility["base_error_m"] = base_err
        base_ok = base_err <= 0.15
        if not base_ok:
            rec.execution_result = "base_blocked"
            rec.failure_reason = "base_blocked"
        # arm motion
        robot.set_joint_targets(best.feasibility.q_goal)
        arm_ok = False
        for _ in range(360):
            app.update()
            if np.max(np.abs(robot.read_joint_positions() - best.feasibility.q_goal)) < 0.03:
                arm_ok = True
                break
        rec.execution_result = "ok" if (arm_ok and base_ok) else ("arm_timeout" if not arm_ok else "base_blocked")
        if not arm_ok:
            rec.failure_reason = "execution_timeout"
        elif not base_ok:
            rec.failure_reason = "base_blocked"
        obs = observe(f"iter_{iteration:02d}")
        rec.actual_gain = float(obs["map_delta"].get("target", {}).get("n_surface_new", 0))
        if rec.actual_gain <= 0:
            failed_groups.add(group_key(c))
            rec.failure_reason = "zero_information_gain"
        select_json = {
            "iteration": iteration,
            "picked": c.candidate_id,
            "gain": best.gain,
            "score": best.score,
            "motion_cost": best.motion_cost,
            "feasible_reason": best.feasibility.reason,
            "candidate_count": len(scored),
            "feasible_count": int(sum(1 for s in scored if s.feasibility.ok)),
            "selected_rank": int(
                next(
                    i
                    for i, s in enumerate(
                        sorted(
                            [s for s in scored if s.feasibility.ok],
                            key=lambda s: (s.score, s.gain),
                            reverse=True,
                        )
                    )
                    if s is best
                )
                + 1
            ),
            "selected": {
                "id": c.candidate_id,
                "gain": best.gain,
                "score": best.score,
                "path_m": best.base_path.length_m,
                "arm_cost": best.feasibility.arm_cost_rad,
            },
            "candidates": [
                {
                    "id": s.candidate.candidate_id,
                    "gain": s.gain,
                    "feasible": bool(s.feasibility.ok),
                    "reason": s.feasibility.reason,
                    "path_m": float(s.base_path.length_m) if np.isfinite(s.base_path.length_m) else None,
                    "path_start": s.base_path.points_xy[0].tolist() if s.base_path.points_xy.size else None,
                    "path_goal": s.base_path.points_xy[-1].tolist() if s.base_path.points_xy.size else None,
                    "score": float(s.score) if np.isfinite(s.score) else None,
                }
                for s in scored[:20]
            ],
        }
        _save_json(run_dir / "decisions" / f"iter_{iteration:02d}.json", select_json)
        selections.append(
            {
                "iteration": rec.iteration,
                "map_revision": rec.map_revision,
                "candidate_id": rec.candidate_id,
                "base_pose": rec.base_pose.as_dict(),
                "camera_pose": rec.camera_pose.as_dict(),
                "predicted_gain": rec.predicted_gain,
                "base_path_length_m": rec.base_path_length_m,
                "arm_motion_cost_rad": rec.arm_motion_cost_rad,
                "feasibility": rec.feasibility,
                "score": rec.score,
                "selected": rec.selected,
                "actual_gain": rec.actual_gain,
                "execution_result": rec.execution_result,
                "failure_reason": rec.failure_reason,
            }
        )
        write_json(run_dir / "decisions.json", selections)
        print(json.dumps({"iteration": iteration, "picked": c.candidate_id, "gain": best.gain, "score": best.score}), flush=True)
        if rec.execution_result != "ok":
            break

    summary = {
        "run_dir": str(run_dir),
        "iterations": len(selections),
        "state": state.summary(),
        "observations": log,
        "decisions": selections,
        "wall_s": time.perf_counter() - started,
        "gt_used_in_policy": False,
    }
    _save_json(run_dir / "summary.json", summary)
    print(json.dumps({"run_dir": str(run_dir), "iterations": len(selections), "coverage": map.estimated_coverage()}, indent=2), flush=True)
    if not args.headless and args.hold_seconds > 0:
        deadline = time.perf_counter() + float(args.hold_seconds)
        while time.perf_counter() < deadline:
            app.update()
    app.close()
    return 0


def _yaw_from(pose) -> float:
    R = np.asarray(pose.rotation)
    return float(math.atan2(R[1, 0], R[0, 0]))


def _base_pose(x: float, y: float, yaw: float):
    from rgbd_recon.transforms import Transform

    c, s = math.cos(yaw), math.sin(yaw)
    return Transform(
        np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
        np.array([x, y, 0.30]),
        "mobile_base",
        "world",
    )


def _fixed_candidates():
    from rgbd_recon.robot.camera_mount import camera_optical_from_look_at
    from m2b.nbv.candidates import ViewCandidate

    target = np.array([0.0, 0.0, 0.13])
    specs = []
    for side, by in (("left", -0.60), ("top", 0.0), ("right", 0.60)):
        for level, eye in (
            ("low", (0.72, by - 0.10, 0.48)),
            ("mid", (0.72, by - 0.10, 0.62)),
            ("high", (0.62, by - 0.10, 0.82)),
            ("oblique", (0.82, by + 0.10, 0.55)),
        ):
            specs.append((f"fixed_{side}_{level}", (1.30, by, math.pi), eye))
    out = []
    for name, (bx, by, byaw), eye in specs:
        out.append(
            ViewCandidate(
                candidate_id=name,
                base_pose=_base_pose(bx, by, byaw),
                camera_pose=camera_optical_from_look_at(np.asarray(eye), target),
                target_world=target.copy(),
                kind="fixed_baseline",
            )
        )
    return out


if __name__ == "__main__":
    raise SystemExit(main())


