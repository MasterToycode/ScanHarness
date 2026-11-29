#!/usr/bin/env python
r"""M1-A: capture one RGB-D frame in Isaac Sim 6.2 and rebuild a metric cloud.

Run with the Isaac Sim Python interpreter, for example::

    $env:OMNI_KIT_ACCEPT_EULA = "YES"
    & D:\isaac\sim62\Scripts\python.exe scripts\run_m1a.py --headless

The script creates a new ``runs/m1a_<timestamp>/`` directory and writes every
artifact required by the M1-A brief.  Reconstruction itself never sees the
known cube dimensions; those are used only by the evaluation block at the end.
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

import numpy as np  # noqa: E402  (path bootstrap must run first)

from rgbd_recon.evaluation import (  # noqa: E402
    box_surface_distance,
    compare_pointclouds,
    evaluate_against_box,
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
    write_run_bundle,
)
from rgbd_recon.transforms import WORLD_FRAME, Transform  # noqa: E402
from rgbd_recon.types import CameraIntrinsics, RGBDFrame  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--gui", action="store_true", help="show the Kit window (default: headless)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="explicitly request headless mode (already the default)",
    )
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--label", default="m1a")
    parser.add_argument("--max-updates", type=int, default=240)
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=0.0,
        help="keep the Isaac Sim window alive for this many seconds after capture (GUI inspection)",
    )
    parser.add_argument(
        "--skip-gt",
        action="store_true",
        help="skip the known-cube evaluation (only for debugging the camera path)",
    )
    return parser.parse_args()


def _boot_app(headless: bool):
    from isaacsim import SimulationApp

    return SimulationApp(
        {
            "headless": headless,
            "width": 1280,
            "height": 720,
        }
    )


def _cube_corners(center, size: float) -> np.ndarray:
    half = size / 2.0
    signs = np.array(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    )
    return np.asarray(center, dtype=np.float64) + half * signs


def _check_projection(
    intrinsics: CameraIntrinsics,
    camera_pose: Transform,
    center,
    size: float,
    width: int,
    height: int,
) -> dict:
    corners_world = _cube_corners(center, size)
    corners_camera = camera_pose.inverse().apply(corners_world)
    if np.any(corners_camera[:, 2] <= 0.0):
        raise RuntimeError("cube corners are not all in front of the camera")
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
    # The annotator info dict carries warp arrays (pointInstance etc.); keep
    # only JSON-safe metadata here because it is written to metadata.json.
    resolution = info.get("resolution") if isinstance(info, dict) else None
    return points.astype(np.float32), {
        "count": int(points.shape[0]),
        "info_keys": sorted(info) if isinstance(info, dict) else [],
        "resolution": list(resolution) if resolution is not None else None,
    }


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    boot_started = time.perf_counter()
    app = _boot_app(headless=not args.gui)
    boot_seconds = time.perf_counter() - boot_started

    # Isaac modules are imported only after SimulationApp has booted Kit.
    import psutil
    import isaacsim.core.experimental.utils.app as app_utils
    import omni.kit.app

    from rgbd_recon.sim import CameraConfig, RGBDCamera, SceneSpec, build_scene, capture_frame

    run_dir = create_run_dir(args.runs_root, args.label)
    logger = logging.getLogger("m1a")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(run_dir / "run.log", mode="x", encoding="utf-8"))
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.info("run directory: %s", run_dir)
    logger.info("headless=%s resolution=%dx%d", not args.gui, args.width, args.height)

    phase = {"boot_s": boot_seconds}
    scene_started = time.perf_counter()
    spec = SceneSpec()
    build_scene(spec)
    app.update()
    phase["scene_s"] = time.perf_counter() - scene_started
    logger.info("scene built: cube %.3f m at %s", spec.cube_size_m, spec.cube_center_world_m)

    camera_started = time.perf_counter()
    camera = RGBDCamera(
        CameraConfig(
            resolution_hw=(args.height, args.width),
            target_world_m=spec.cube_center_world_m,
        )
    )
    phase["camera_setup_s"] = time.perf_counter() - camera_started
    intrinsics = camera.intrinsics
    camera_pose = camera.camera_pose
    logger.info(
        "camera: fx=%.6f fy=%.6f cx=%.3f cy=%.3f fx/fy=%.9f",
        intrinsics.fx,
        intrinsics.fy,
        intrinsics.cx,
        intrinsics.cy,
        intrinsics.fx / intrinsics.fy,
    )
    logger.info("camera pose (optical->world):\n%s", camera_pose.matrix())

    projection = _check_projection(
        intrinsics,
        camera_pose,
        spec.cube_center_world_m,
        spec.cube_size_m,
        args.width,
        args.height,
    )
    logger.info("cube projection bbox in image: %s", projection["bbox_uv"])
    if not projection["all_corners_inside_image"]:
        raise RuntimeError(
            "the configured camera does not see the whole cube; "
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
        "depth_dtype_shape_ok": frame.depth.dtype == np.float32
        and frame.depth.shape == (args.height, args.width),
        "camera_pose_frame_ok": camera_pose.from_frame == "camera_optical" and camera_pose.to_frame == WORLD_FRAME,
        "cube_inside_image": projection["all_corners_inside_image"],
        "valid_pixels_positive": result.stats.valid_pixels > 0,
    }

    if not args.skip_gt:
        all_points = result.pointcloud_world.points
        distances = box_surface_distance(
            all_points,
            center=spec.cube_center_world_m,
            extents=(spec.cube_size_m,) * 3,
        )
        # Selection by GT is evaluation-only and never touches reconstruction.
        cube_region = all_points[distances <= 0.02]
        all_eval = evaluate_against_box(
            all_points,
            center=spec.cube_center_world_m,
            extents=(spec.cube_size_m,) * 3,
        )
        cube_eval = evaluate_against_box(
            cube_region,
            center=spec.cube_center_world_m,
            extents=(spec.cube_size_m,) * 3,
        )
        evaluation["all_points"] = all_eval
        evaluation["cube_region_2cm"] = cube_eval
        logger.info("GT evaluation (cube region): %s", json.dumps(cube_eval, indent=2))

        checks["gt_cube_region_median_le_2mm"] = (
            cube_eval["distance_to_box_m"].get("median_m", 999.0) <= 0.002
        )
        checks["gt_cube_region_95pct_le_5mm"] = (
            cube_eval["distance_to_box_m"].get("p95_m", 999.0) <= 0.005
        )
        if official.shape[0] > 0:
            cross = compare_pointclouds(all_points, official)
            official_inside = official[
                np.linalg.norm(official - np.asarray(spec.cube_center_world_m), axis=1)
                <= np.linalg.norm([spec.cube_size_m] * 3) / 2.0 + 0.01
            ]
            cross_official_inside = (
                compare_pointclouds(official_inside, all_points)
                if official_inside.shape[0] > 0
                else {"count": 0}
            )
            evaluation["official_cross_check"] = {
                "official_points": official_info,
                "our_to_official": cross,
                "official_inside_cube_to_ours": cross_official_inside,
            }
            checks["official_cross_check_median_le_5mm"] = cross.get("median_m", 999.0) <= 0.005
        else:
            evaluation["official_cross_check"] = {"official_points": official_info}
            checks["official_cross_check_median_le_5mm"] = False

    save_started = time.perf_counter()
    run_info = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "isaac_sim_version": omni.kit.app.get_app().get_build_version(),
        "camera_api": "isaacsim.sensors.experimental.rtx.RtxCamera + CameraSensor",
        "headless": not args.gui,
        "resolution_hw": [args.height, args.width],
        "scene": {
            "cube_size_m": spec.cube_size_m,
            "cube_center_world_m": list(spec.cube_center_world_m),
            "ground_size_m": spec.ground_size_m,
            "light_intensity": spec.light_intensity,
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

    # The PLY check needs the written file, so metadata is finalized only now.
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
        "gt_cube_region": evaluation.get("cube_region_2cm", {}).get("distance_to_box_m"),
        "official_cross_check": evaluation.get("official_cross_check", {}).get("our_to_official", {}),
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
    # ``app.close()`` can terminate the process; keep the exit code explicit.
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
