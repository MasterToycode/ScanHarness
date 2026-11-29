#!/usr/bin/env python
r"""M1-B0: fixed-camera single-view RGB-D capture of the Eclipson fuselage.

Run with the Isaac Sim Python interpreter::

    $env:OMNI_KIT_ACCEPT_EULA = "YES"
    & D:\isaac\sim62\Scripts\python.exe scripts\run_m1b0.py --headless

Reconstruction uses only RGB, depth, intrinsics and camera pose.  The assembled
mesh GT is loaded after reconstruction and used only for evaluation.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rgbd_recon.evaluation import (  # noqa: E402
    compare_pointclouds,
    evaluate_against_mesh,
    load_reference_mesh,
)
from rgbd_recon.geometry import (  # noqa: E402
    DEFAULT_MAX_DEPTH_M,
    DEFAULT_MIN_DEPTH_M,
    project_camera_points,
    reconstruct_frame,
)
from rgbd_recon.io import (  # noqa: E402
    create_run_dir,
    read_ply_binary,
    update_run_metadata,
    write_json,
    write_run_bundle,
)
from rgbd_recon.transforms import WORLD_FRAME  # noqa: E402
from rgbd_recon.types import CameraIntrinsics  # noqa: E402

USD_PATH = ROOT / "assets" / "aircraft_fuselage" / "isaac" / "aircraft_fuselage.usd"
GT_OBJ = ROOT / "assets" / "aircraft_fuselage" / "processed" / "aircraft_fuselage_gt.obj"
AIRCRAFT_CENTER = (0.0, 0.0, 0.30)


def _aircraft_world_bounds(prim_path: str = "/World/Aircraft") -> tuple[np.ndarray, np.ndarray]:
    """Aligned world bounds of the loaded USD asset (not of the evaluation GT)."""
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"aircraft prim not found: {prim_path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.asarray(bounds.GetMin(), dtype=np.float64), np.asarray(bounds.GetMax(), dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--gui", action="store_true", help="show the Kit window (default: headless)")
    parser.add_argument("--headless", action="store_true", help="explicitly request headless mode")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--label", default="m1b0")
    parser.add_argument("--max-updates", type=int, default=300)
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    parser.add_argument("--skip-gt", action="store_true")
    return parser.parse_args()


def _boot_app(headless: bool):
    from isaacsim import SimulationApp

    return SimulationApp({"headless": headless, "width": 1280, "height": 720})


def _aircraft_corners(bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    lo, hi = bounds
    signs = np.array(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    )
    center = (lo + hi) / 2.0
    half = (hi - lo) / 2.0
    return center + signs * half


def _check_projection(
    intrinsics: CameraIntrinsics,
    camera_pose,
    width: int,
    height: int,
    bounds: tuple[np.ndarray, np.ndarray],
) -> dict:
    corners_world = _aircraft_corners(bounds)
    corners_camera = camera_pose.inverse().apply(corners_world)
    if np.any(corners_camera[:, 2] <= 0.0):
        raise RuntimeError("aircraft corners are not all in front of the camera")
    uv = project_camera_points(corners_camera, intrinsics)
    inside = bool(
        np.all(uv[:, 0] >= 0.0)
        and np.all(uv[:, 0] <= width - 1)
        and np.all(uv[:, 1] >= 0.0)
        and np.all(uv[:, 1] <= height - 1)
    )
    return {
        "corners_world_m": corners_world.tolist(),
        "corners_camera_optical_m": corners_camera.tolist(),
        "corners_uv": uv.tolist(),
        "bbox_uv": [
            float(np.min(uv[:, 0])),
            float(np.max(uv[:, 0])),
            float(np.min(uv[:, 1])),
            float(np.max(uv[:, 1])),
        ],
        "all_corners_inside_image": inside,
    }


def _official_pointcloud(sensor) -> tuple[np.ndarray, dict]:
    data, info = sensor.get_data("pointcloud")
    if data is None:
        return np.empty((0, 3), dtype=np.float32), {"count": 0, "info_keys": sorted(info)}
    points = np.asarray(data.numpy(), dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    resolution = info.get("resolution") if isinstance(info, dict) else None
    return points.astype(np.float32), {
        "count": int(points.shape[0]),
        "info_keys": sorted(info) if isinstance(info, dict) else [],
        "resolution": list(resolution) if resolution is not None else None,
    }


def _inside_aircraft_bbox(
    points: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    margin: float = 0.02,
) -> np.ndarray:
    lo, hi = bounds
    return points[np.all((points >= lo - margin) & (points <= hi + margin), axis=1)]


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    boot_started = time.perf_counter()
    app = _boot_app(headless=not args.gui)
    boot_seconds = time.perf_counter() - boot_started

    import psutil
    import isaacsim.core.experimental.utils.app as app_utils
    import omni.kit.app

    from rgbd_recon.sim import (
        AircraftSceneSpec,
        CameraConfig,
        RGBDCamera,
        build_aircraft_scene,
        capture_frame,
    )

    if not USD_PATH.is_file():
        raise FileNotFoundError(f"missing aircraft USD: {USD_PATH}")

    run_dir = create_run_dir(args.runs_root, args.label)
    logger = logging.getLogger("m1b0")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(run_dir / "run.log", mode="x", encoding="utf-8"))
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.info("run directory: %s", run_dir)
    logger.info("aircraft USD: %s", USD_PATH)
    logger.info("headless=%s resolution=%dx%d", not args.gui, args.width, args.height)

    phase = {"boot_s": boot_seconds}
    scene_started = time.perf_counter()
    scene_spec = AircraftSceneSpec(
        usd_path=USD_PATH,
        center_world_m=AIRCRAFT_CENTER,
        prim_path="/World/Aircraft",
    )
    build_aircraft_scene(scene_spec)
    app.update()
    aircraft_bounds = _aircraft_world_bounds()
    phase["scene_s"] = time.perf_counter() - scene_started
    logger.info("scene built: aircraft center=%s", AIRCRAFT_CENTER)
    logger.info(
        "aircraft USD bounds min=%s max=%s",
        aircraft_bounds[0].tolist(),
        aircraft_bounds[1].tolist(),
    )

    camera_started = time.perf_counter()
    camera = RGBDCamera(
        CameraConfig(
            resolution_hw=(args.height, args.width),
            eye_world_m=(0.75, -1.00, 0.72),
            target_world_m=AIRCRAFT_CENTER,
            up_world=(0.0, 0.0, 1.0),
            focal_length_m=0.050,
            horizontal_aperture_m=0.036,
            vertical_aperture_m=0.027,
        )
    )
    phase["camera_setup_s"] = time.perf_counter() - camera_started
    intrinsics = camera.intrinsics
    camera_pose = camera.camera_pose
    logger.info("camera: fx=%.6f fy=%.6f cx=%.3f cy=%.3f", intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy)
    logger.info("camera pose (optical->world):\n%s", camera_pose.matrix())

    projection = _check_projection(intrinsics, camera_pose, args.width, args.height, aircraft_bounds)
    logger.info("aircraft projection bbox in image: %s", projection["bbox_uv"])
    if not projection["all_corners_inside_image"]:
        raise RuntimeError(
            "the configured camera does not see the whole aircraft; "
            f"projected bbox={projection['bbox_uv']} image=({args.width}, {args.height})"
        )

    play_started = time.perf_counter()
    app_utils.play(commit=True)
    phase["play_s"] = time.perf_counter() - play_started

    capture_started = time.perf_counter()
    frame, capture_info = capture_frame(app, camera, max_updates=args.max_updates)
    phase["capture_s"] = time.perf_counter() - capture_started
    logger.info("capture: %s", json.dumps(capture_info, indent=2, default=str))

    reconstruct_started = time.perf_counter()
    result = reconstruct_frame(
        frame,
        min_depth_m=DEFAULT_MIN_DEPTH_M,
        max_depth_m=DEFAULT_MAX_DEPTH_M,
    )
    phase["reconstruct_s"] = time.perf_counter() - reconstruct_started
    logger.info("reconstruction: %s", json.dumps(result.stats.as_dict(), indent=2))
    if result.stats.valid_pixels == 0:
        raise RuntimeError("no valid depth pixels after filtering")

    official_started = time.perf_counter()
    official, official_info = _official_pointcloud(camera.sensor)
    phase["official_pointcloud_s"] = time.perf_counter() - official_started

    evaluation = {}
    checks = {
        "rgb_dtype_shape_ok": frame.rgb.dtype == np.uint8 and frame.rgb.shape == (args.height, args.width, 3),
        "depth_dtype_shape_ok": frame.depth.dtype == np.float32 and frame.depth.shape == (args.height, args.width),
        "camera_pose_frame_ok": camera_pose.from_frame == "camera_optical" and camera_pose.to_frame == WORLD_FRAME,
        "aircraft_inside_image": projection["all_corners_inside_image"],
        "valid_pixels_positive": result.stats.valid_pixels > 0,
    }

    if not args.skip_gt:
        if not GT_OBJ.is_file():
            raise FileNotFoundError(f"missing GT mesh: {GT_OBJ}")
        gt_mesh = load_reference_mesh(GT_OBJ, center=AIRCRAFT_CENTER)
        gt_eval = evaluate_against_mesh(
            result.pointcloud_world.points,
            gt_mesh,
            region_margin_m=0.02,
            completeness_samples=20000,
            camera_pose=camera_pose,
            intrinsics=intrinsics,
            depth=frame.depth,
            seed=0,
        )
        evaluation["mesh_gt"] = gt_eval
        write_json(run_dir / "gt_evaluation.json", gt_eval)
        logger.info("mesh GT evaluation: %s", json.dumps(gt_eval, indent=2))
        acc = gt_eval["distance_to_mesh_m"]
        checks["gt_accuracy_median_le_2mm"] = acc.get("median_m", 999.0) <= 0.002
        checks["gt_accuracy_p95_le_5mm"] = acc.get("p95_m", 999.0) <= 0.005
        visible = gt_eval.get("visible_completeness", {})
        comp = visible.get("distance_to_cloud_m", {})
        if comp.get("count", 0) > 0:
            checks["gt_visible_completeness_median_le_5mm"] = comp.get("median_m", 999.0) <= 0.005
        else:
            checks["gt_visible_completeness_median_le_5mm"] = False

        if official.shape[0] > 0:
            official_inside = _inside_aircraft_bbox(official, aircraft_bounds)
            cross = compare_pointclouds(
                _inside_aircraft_bbox(result.pointcloud_world.points, aircraft_bounds),
                official_inside,
            )
            evaluation["official_cross_check"] = {
                "official_points": official_info,
                "official_inside_count": int(official_inside.shape[0]),
                "our_to_official": cross,
            }
            checks["official_cross_check_median_le_5mm"] = cross.get("median_m", 999.0) <= 0.005
        else:
            evaluation["official_cross_check"] = {"official_points": official_info}
            checks["official_cross_check_median_le_5mm"] = False

    save_started = time.perf_counter()
    run_info = {
        "project": "M1-B0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "isaac_sim_version": omni.kit.app.get_app().get_build_version(),
        "camera_api": "isaacsim.sensors.experimental.rtx.RtxCamera + CameraSensor",
        "headless": not args.gui,
        "resolution_hw": [args.height, args.width],
        "scene": {
            "target": "Eclipson Model Z fuselage",
            "usd_path": str(USD_PATH),
            "gt_mesh": str(GT_OBJ),
            "target_center_world_m": list(AIRCRAFT_CENTER),
            "ground_size_m": scene_spec.ground_size_m,
            "light_intensity": scene_spec.light_intensity,
        },
        "camera": {
            "eye_world_m": list(camera.config.eye_world_m),
            "target_world_m": list(camera.config.target_world_m),
            "focal_length_m": camera.config.focal_length_m,
            "horizontal_aperture_m": camera.config.horizontal_aperture_m,
            "vertical_aperture_m": camera.config.vertical_aperture_m,
            "near_clip_m": camera.config.near_clip_m,
            "far_clip_m": camera.config.far_clip_m,
        },
        "intrinsics": intrinsics.as_dict(),
        "camera_pose": camera_pose.as_dict(),
        "capture": capture_info,
        "reconstruction": result.stats.as_dict(),
        "projection_check": projection,
        "evaluation": evaluation,
        "checks": checks,
        "all_checks_passed": bool(all(c for c in checks.values())),
        "phase_timings_s": phase,
        "resource_usage": {
            "process_rss_mb": round(psutil.Process().memory_info().rss / 1e6, 1),
            "system_memory_available_mb": round(psutil.virtual_memory().available / 1e6, 1),
        },
    }
    paths = write_run_bundle(run_dir, frame, result, run_info=run_info)
    phase["save_s"] = time.perf_counter() - save_started

    ply_world = Path(paths["world_ply"])
    ply_points, ply_colors = read_ply_binary(ply_world)
    checks["ply_roundtrip_count_ok"] = ply_points.shape[0] == result.pointcloud_world.size
    checks["ply_colors_match"] = bool(
        ply_colors.shape == result.pointcloud_world.colors.shape
        and np.array_equal(ply_colors, result.pointcloud_world.colors)
    )
    phase["total_s"] = time.perf_counter() - started

    run_info["checks"] = checks
    run_info["all_checks_passed"] = bool(all(checks.values()))
    run_info["phase_timings_s"] = phase
    update_run_metadata(run_dir, run_info)

    summary = {
        "run_dir": str(run_dir),
        "intrinsics": intrinsics.as_dict(),
        "camera_pose_matrix": camera_pose.matrix().tolist(),
        "capture": capture_info,
        "reconstruction": result.stats.as_dict(),
        "projection_bbox_uv": projection["bbox_uv"],
        "gt_accuracy": evaluation.get("mesh_gt", {}).get("distance_to_mesh_m"),
        "gt_visible_completeness": evaluation.get("mesh_gt", {})
        .get("visible_completeness", {})
        .get("distance_to_cloud_m"),
        "official_cross_check": evaluation.get("official_cross_check", {}).get("our_to_official"),
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "phase_timings_s": phase,
        "artifacts": paths,
    }
    logger.info("summary:\n%s", json.dumps(summary, indent=2, default=str))
    logger.info("ALL CHECKS PASSED: %s", all(checks.values()))

    if args.gui and args.hold_seconds > 0:
        logger.info("holding Isaac Sim window for %.1f s", args.hold_seconds)
        hold_until = time.time() + args.hold_seconds
        while time.time() < hold_until:
            app.update()
            time.sleep(0.05)

    app.close()
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
