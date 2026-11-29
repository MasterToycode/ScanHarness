"""M2-A.2: UR10e scan of the independent S=3 aircraft with live USD clouds."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

S3_USD = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3.usd"
S3_GT = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"


@dataclass(frozen=True)
class PlannedView:
    view_id: str
    eye_world_m: tuple[float, float, float]
    target_world_m: tuple[float, float, float]
    up_world_m: tuple[float, float, float]
    base_world_m: tuple[float, float, float]
    tool_target: object
    ik: object


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--label", default="m2a2")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    parser.add_argument("--view-hold-seconds", type=float, default=0.0, help="pause after each pose in GUI")
    parser.add_argument("--limit-views", type=int, default=3)
    parser.add_argument("--steps", type=int, default=300, help="joint-target settle updates")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--export-usd", type=Path, default=None)
    return parser.parse_args()


def _quat_angle_deg(q: tuple[float, float, float, float]) -> float:
    import numpy as np

    w = min(1.0, max(0.0, abs(float(q[0]))))
    return float(np.degrees(2.0 * np.arccos(w)))


def _pose_error(a, b) -> dict:
    import numpy as np

    dt = np.asarray(a.translation) - np.asarray(b.translation)
    r = a.rotation @ b.rotation.T
    trace = float(np.trace(r))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return {
        "translation_m": float(np.linalg.norm(dt)),
        "translation_vector_m": dt.tolist(),
        "rotation_deg": float(np.degrees(np.arccos(cos_theta))),
    }


def _set_demo_camera(stage, eye, target) -> None:
    """Frame robot + aircraft in the GUI viewport (not used for reconstruction)."""
    from pxr import Gf, UsdGeom

    from rgbd_recon.transforms import look_at_rotation, quaternion_wxyz_from_matrix

    camera = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
    xform = UsdGeom.Xformable(camera)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, eye)))
    quat = quaternion_wxyz_from_matrix(look_at_rotation(eye, target))
    w, x, y, z = (float(v) for v in quat)
    xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    camera.GetFocalLengthAttr().Set(35.0)
    camera.GetHorizontalApertureAttr().Set(36.0)
    camera.GetVerticalApertureAttr().Set(20.25)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))


def main() -> int:
    args = _parse_args()
    if args.gui:
        args.headless = False

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": bool(args.headless), "width": 1280, "height": 720})

    import numpy as np

    import isaacsim.core.experimental.utils.app as app_utils
    import omni.kit.viewport.utility as viewport_utils
    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdGeom

    from rgbd_recon.transforms import look_at_rotation, quaternion_wxyz_from_matrix

    from rgbd_recon.geometry import reconstruct_frame
    from rgbd_recon.io import (
        create_run_dir,
        save_camera_pose_json,
        save_depth_npy,
        save_depth_vis_png,
        save_intrinsics_json,
        save_pointcloud_ply,
        save_rgb_png,
        write_json,
    )
    from rgbd_recon.multiview.evaluation import MultiViewEvaluationConfig, evaluate_multiview
    from rgbd_recon.multiview.fusion import FusionConfig, fuse_arrays
    from rgbd_recon.robot.camera_mount import camera_optical_from_look_at, tool_target_from_camera_target
    from rgbd_recon.robot.ik import solve_ik
    from rgbd_recon.robot.loader import RobotArm, RobotConfig
    from rgbd_recon.sim.capture import capture_frame
    from rgbd_recon.sim.scene import AircraftSceneSpec, build_aircraft_scene

    from rgbd_recon.types import CameraIntrinsics, PointCloud
    from rgbd_recon.transforms import Transform

    from visualization import PointCloudArrays, UsdPointCloudVisualizer

    usd_path = S3_USD
    gt_path = S3_GT
    aircraft_center = (0.0, 0.0, 0.0)
    scene = build_aircraft_scene(
        AircraftSceneSpec(usd_path=usd_path, center_world_m=aircraft_center)
    )

    views = [
        ("left", (0.0, -1.25, 0.55), (0.0, 0.0, 0.13), (0.0, 0.0, 1.0), (0.0, -1.65, 0.0)),
        ("top", (0.0, 0.0, 1.00), (0.0, 0.0, 0.13), (0.0, 1.0, 0.0), (0.0, -0.70, 0.0)),
        ("right", (0.0, 1.25, 0.55), (0.0, 0.0, 0.13), (0.0, 0.0, 1.0), (0.0, 1.65, 0.0)),
    ][: max(1, min(int(args.limit_views), 3))]

    robot = RobotArm(app, RobotConfig(base_world_m=views[0][4]))
    robot.initialize()
    app_utils.play(commit=True)

    stage = omni.usd.get_context().get_stage()
    visualizer = UsdPointCloudVisualizer(stage)
    if not args.headless:
        _set_demo_camera(stage, (2.0, -2.2, 1.5), (0.0, 0.0, 0.25))
        viewport = viewport_utils.get_active_viewport()
        if viewport is not None:
            viewport.camera_path = Sdf.Path("/World/DemoCamera")
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    aircraft_bbox = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Aircraft")).ComputeAlignedRange()
    aircraft_lo = np.asarray(aircraft_bbox.GetMin(), dtype=np.float64)
    aircraft_hi = np.asarray(aircraft_bbox.GetMax(), dtype=np.float64)
    print(f"S3 AIRCRAFT BOUNDS {aircraft_lo.tolist()} .. {aircraft_hi.tolist()}", flush=True)

    planned = []
    q_initial = robot.read_joint_positions()
    for name, eye, target, up, base in views:
        robot.set_base_pose(base)
        app.update()
        q_initial = robot.read_joint_positions()
        camera_target = camera_optical_from_look_at(eye, target, up_world=up)
        tool_target = tool_target_from_camera_target(
            camera_target,
            world_from_base=robot.base_from_world,
            translation_m=robot.config.camera_mount_translation_m,
        )
        ik = solve_ik(robot.chain, tool_target, initial_q=q_initial, seed=0)
        if not ik.ok:
            raise RuntimeError(
                f"{name}: IK failed (pos={ik.position_error_m:.6f} m, rot={ik.rotation_error_deg:.4f} deg)"
            )
        planned.append(PlannedView(name, eye, target, up, base, tool_target, ik))
        q_initial = ik.q

    run_dir = create_run_dir(args.runs_root, label=args.label)
    views_dir = run_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=False)

    checks: dict[str, bool] = {}
    records = []
    fk_sets, fk_colors, gt_sets, gt_colors = [], [], [], []
    t0 = time.time()
    for index, item in enumerate(planned):
        view_id = f"view_{index:03d}_{item.view_id}"
        view_dir = views_dir / f"view_{index:03d}"
        view_dir.mkdir(parents=True, exist_ok=False)

        print(f"MOVING {view_id} ...", flush=True)
        robot.set_base_pose(item.base_world_m)
        app.update()
        robot.move_to(item.ik.q, steps=max(1, int(args.steps)))
        if not args.headless and args.view_hold_seconds > 0:
            deadline = time.time() + float(args.view_hold_seconds)
            while time.time() < deadline:
                app.update()
                time.sleep(0.02)
        q_actual = robot.read_joint_positions()
        robot.camera.refresh()

        fk_pose = robot.camera_pose()
        gt_pose = robot.camera.camera_pose
        pose_error = _pose_error(fk_pose, gt_pose)
        q_error = np.asarray(q_actual) - np.asarray(item.ik.q)
        frame, capture_info = capture_frame(app, robot.camera, frame_id=view_id, max_updates=120)

        # capture_frame refreshed the sensor after the data became ready; rebuild
        # the FK frame with the same RGB-D payload but the FK pose.
        fk_frame = replace(frame, camera_pose=fk_pose, frame_id=view_id)
        result_fk = reconstruct_frame(fk_frame, min_depth_m=0.25)
        result_gt = reconstruct_frame(frame, min_depth_m=0.25)

        save_rgb_png(view_dir / "RGB.png", frame.rgb)
        save_depth_npy(view_dir / "Depth.npy", frame.depth)
        save_depth_vis_png(view_dir / "Depth.png", frame.depth)
        save_intrinsics_json(view_dir / "intrinsics.json", frame.intrinsics)
        save_camera_pose_json(view_dir / "fk_camera_pose.json", fk_pose)
        save_camera_pose_json(view_dir / "gt_camera_pose.json", gt_pose)
        write_json(
            view_dir / "joint_states.json",
            {
                "joint_names": robot.chain.joint_names,
                "positions_rad": [float(x) for x in q_actual],
                "commanded_positions_rad": [float(x) for x in item.ik.q],
                "position_error_rad": [float(x) for x in q_error],
                "max_abs_position_error_rad": float(np.max(np.abs(q_error))),
            },
        )
        write_json(view_dir / "commanded_joint_positions.json", [float(x) for x in item.ik.q])
        write_json(view_dir / "camera_pose_error.json", pose_error)
        save_pointcloud_ply(view_dir / "pointcloud_camera.ply", result_fk.pointcloud_camera)
        save_pointcloud_ply(view_dir / "pointcloud_world_fk.ply", result_fk.pointcloud_world)
        save_pointcloud_ply(view_dir / "pointcloud_world_gt.ply", result_gt.pointcloud_world)

        metadata = {
            "view_id": view_id,
            "frame_id": view_id,
            "timestamp": float(frame.timestamp),
            "resolution_hw": [int(frame.height), int(frame.width)],
            "intrinsics": frame.intrinsics.as_dict(),
            "coordinate_frames": {
                "world": "world",
                "camera": "camera_optical",
                "fk_camera_pose": "camera_optical -> world",
            },
            "joint_states_rad": [float(x) for x in q_actual],
            "commanded_joint_positions_rad": [float(x) for x in item.ik.q],
            "max_abs_joint_error_rad": float(np.max(np.abs(q_error))),
            "fk_camera_pose": fk_pose.as_dict(),
            "gt_camera_pose": gt_pose.as_dict(),
            "camera_pose_error": pose_error,
            "capture": capture_info,
            "reconstruction_fk": result_fk.stats.as_dict(),
            "reconstruction_gt": result_gt.stats.as_dict(),
            "world_points_fk": int(result_fk.pointcloud_world.points.shape[0]),
            "world_points_gt": int(result_gt.pointcloud_world.points.shape[0]),
            "scene_usd": str(usd_path),
            "base_world_m": list(item.base_world_m),
            "camera_api": "isaacsim.sensors.experimental.rtx.RtxCamera + CameraSensor",
        }
        write_json(view_dir / "metadata.json", metadata)
        required_files = [
            "RGB.png",
            "Depth.npy",
            "Depth.png",
            "intrinsics.json",
            "joint_states.json",
            "commanded_joint_positions.json",
            "fk_camera_pose.json",
            "gt_camera_pose.json",
            "camera_pose_error.json",
            "pointcloud_camera.ply",
            "pointcloud_world_fk.ply",
            "pointcloud_world_gt.ply",
            "metadata.json",
        ]
        checks[f"{view_id}_files"] = bool(
            all((view_dir / name).is_file() and (view_dir / name).stat().st_size > 0 for name in required_files)
        )
        checks[f"{view_id}_world_clouds"] = bool(
            result_fk.pointcloud_world.size > 0 and result_gt.pointcloud_world.size > 0
        )
        records.append(metadata)
        fk_sets.append(result_fk.pointcloud_world)
        fk_colors.append(result_fk.pointcloud_world.colors)
        gt_sets.append(result_gt.pointcloud_world)
        gt_colors.append(result_gt.pointcloud_world.colors)
        visualizer.update(
            "LocalPointCloud",
            PointCloudArrays(result_fk.pointcloud_world.points, result_fk.pointcloud_world.colors),
            width_m=0.004,
        )
        display_points = np.concatenate([p.points for p in fk_sets])
        display_colors = np.concatenate([c for c in fk_colors])
        if display_points.shape[0] > 300000:
            stride = max(1, display_points.shape[0] // 300000)
            display_points = display_points[::stride]
            display_colors = display_colors[::stride]
        visualizer.update(
            "FusedPointCloud",
            PointCloudArrays(display_points, display_colors),
            width_m=0.004,
        )

        checks[f"{view_id}_joint_error"] = bool(np.max(np.abs(q_error)) <= 0.03)
        checks[f"{view_id}_fk_gt_translation"] = bool(pose_error["translation_m"] <= 0.005)
        checks[f"{view_id}_fk_gt_rotation"] = bool(pose_error["rotation_deg"] <= 0.5)
        checks[f"{view_id}_depth_finite"] = bool(capture_info["depth_finite_pixels"] > 0)
        print(
            json.dumps(
                {
                    "view": view_id,
                    "q_actual": [round(float(x), 5) for x in q_actual],
                    "fk_translation": [round(float(x), 6) for x in fk_pose.translation],
                    "gt_translation": [round(float(x), 6) for x in gt_pose.translation],
                    "pose_error": pose_error,
                    "depth_finite": capture_info["depth_finite_pixels"],
                }
            ),
            flush=True,
        )

    if not planned:
        raise RuntimeError("no views planned")

    # Fusion is deliberately a coordinate concatenation + voxel pass; no ICP.
    fused_fk_full = fuse_arrays([p.points for p in fk_sets], [c for c in fk_colors], FusionConfig(voxel_size_m=0.0015))
    fused_gt_full = fuse_arrays([p.points for p in gt_sets], [c for c in gt_colors], FusionConfig(voxel_size_m=0.0015))
    fused_dir = run_dir / "fused"
    fused_dir.mkdir()
    save_pointcloud_ply(fused_dir / "fused_fk_full.ply", fused_fk_full.as_pointcloud())
    save_pointcloud_ply(fused_dir / "fused_gt_full.ply", fused_gt_full.as_pointcloud())

    # Crop to the GT scene region for the aircraft-only deliverables.  The OBJ
    # is stored in aircraft-local metres, so translate it to the scene pose.
    from rgbd_recon.evaluation import load_reference_mesh

    mesh = load_reference_mesh(gt_path, center=(0.0, 0.0, 0.0))
    lo = np.asarray(mesh.bounds[0], dtype=np.float64) - 0.02
    hi = np.asarray(mesh.bounds[1], dtype=np.float64) + 0.02
    fk_region = np.all((fused_fk_full.points >= lo) & (fused_fk_full.points <= hi), axis=1)
    gt_region = np.all((fused_gt_full.points >= lo) & (fused_gt_full.points <= hi), axis=1)
    # The side/top cameras cannot see the fuselage bottom; points at z~0 are
    # the ground plane rather than the target and would otherwise dominate the
    # accuracy tail.  Keep a 3 mm floor for the aircraft deliverable/evaluation.
    fk_region &= fused_fk_full.points[:, 2] > 0.003
    gt_region &= fused_gt_full.points[:, 2] > 0.003
    fk_air = PointCloud(fused_fk_full.points[fk_region], fused_fk_full.colors[fk_region], "world", time.time())
    gt_air = PointCloud(fused_gt_full.points[gt_region], fused_gt_full.colors[gt_region], "world", time.time())
    save_pointcloud_ply(fused_dir / "fused_fk_aircraft.ply", fk_air)
    save_pointcloud_ply(fused_dir / "fused_gt_aircraft.ply", gt_air)

    evaluation = {}
    if not args.skip_eval:
        eval_views_fk = []
        for index, record in enumerate(records):
            record_intrinsics = record["intrinsics"]
            eval_views_fk.append(
                {
                    "view_id": record["view_id"],
                    "camera_pose": Transform.from_matrix(
                        np.asarray(record["fk_camera_pose"]["matrix_to_from"], dtype=np.float64),
                        from_frame=record["fk_camera_pose"]["from_frame"],
                        to_frame=record["fk_camera_pose"]["to_frame"],
                    ),
                    "intrinsics": CameraIntrinsics(
                        **{k: record_intrinsics[k] for k in ("width", "height", "fx", "fy", "cx", "cy")}
                    ),
                    "depth": np.load(views_dir / f"view_{index:03d}" / "Depth.npy"),
                }
            )
        eval_views_gt = [
            {
                "view_id": record["view_id"],
                "camera_pose": Transform.from_matrix(
                    np.asarray(record["gt_camera_pose"]["matrix_to_from"], dtype=np.float64),
                    from_frame=record["gt_camera_pose"]["from_frame"],
                    to_frame=record["gt_camera_pose"]["to_frame"],
                ),
                "intrinsics": view["intrinsics"],
                "depth": view["depth"],
            }
            for record, view in zip(records, eval_views_fk)
        ]
        cfg = MultiViewEvaluationConfig(sample_count=50000)
        evaluation["fk"] = evaluate_multiview(fk_air.points, mesh, eval_views_fk, config=cfg)
        evaluation["gt"] = evaluate_multiview(gt_air.points, mesh, eval_views_gt, config=cfg)
        from rgbd_recon.evaluation import nearest_neighbor_distances

        d_fk_gt = nearest_neighbor_distances(fk_air.points, gt_air.points)
        evaluation["fk_vs_gt_cloud"] = {
            "count": int(fk_air.points.shape[0]),
            "median_m": float(np.median(d_fk_gt)),
            "p95_m": float(np.percentile(d_fk_gt, 95)),
            "max_m": float(np.max(d_fk_gt)),
        }
        write_json(fused_dir / "fusion_evaluation.json", evaluation)

    checks["fusion_aircraft_nonempty"] = bool(fk_air.size > 0 and gt_air.size > 0)
    if "fk_vs_gt_cloud" in evaluation:
        checks["fk_gt_cloud_median_5mm"] = bool(evaluation["fk_vs_gt_cloud"]["median_m"] <= 0.005)

    export_path = Path(args.export_usd) if args.export_usd else (run_dir / "S3_scan_result.usd")
    stage.GetRootLayer().Export(str(export_path))
    checks["usd_result_export"] = bool(export_path.is_file() and export_path.stat().st_size > 0)
    print(f"EXPORTED {export_path}", flush=True)

    stop = time.time()
    summary = {
        "run_dir": str(run_dir),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "views": [
            {
                "view_id": r["view_id"],
                "fk_camera_pose": r["fk_camera_pose"],
                "gt_camera_pose": r["gt_camera_pose"],
                "camera_pose_error": r["camera_pose_error"],
                "joint_states_rad": r["joint_states_rad"],
                "world_points_fk": r["world_points_fk"],
                "world_points_gt": r["world_points_gt"],
            }
            for r in records
        ],
        "fusion": {
            "fk_full": fused_fk_full.stats,
            "gt_full": fused_gt_full.stats,
            "fk_aircraft_points": int(fk_air.points.shape[0]),
            "gt_aircraft_points": int(gt_air.points.shape[0]),
        },
        "evaluation": evaluation,
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "timings_s": {"total": stop - t0},
    }
    write_json(run_dir / "sequence.json", summary)
    print(json.dumps({"run_dir": str(run_dir), "checks": checks, "all_checks_passed": all(checks.values())}, indent=2), flush=True)

    if args.gui and args.hold_seconds > 0:
        deadline = time.time() + float(args.hold_seconds)
        while time.time() < deadline:
            app.update()
            time.sleep(0.05)

    app.close()
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
