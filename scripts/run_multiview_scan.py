#!/usr/bin/env python
r"""M1-B1-A: capture a multi-view RGB-D sequence of the static aircraft.

The script moves one Isaac Sim camera through a configurable viewpoint list,
saves each view independently, and records the commanded/actual pose for every
frame.  It does not fuse clouds; run ``fuse_pointclouds.py`` next.

Usage::

    $env:OMNI_KIT_ACCEPT_EULA = "YES"
    & D:\isaac\sim62\Scripts\python.exe scripts\run_multiview_scan.py --headless
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


DEFAULT_CONFIG = ROOT / "configs" / "multiview_scan.toml"


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else (ROOT / path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--label", default=None)
    parser.add_argument("--limit-views", type=int, default=0, help="0 means all configured views")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--warmup-updates", type=int, default=None)
    return parser.parse_args()


def _load_config(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _boot_app(headless: bool):
    from isaacsim import SimulationApp

    return SimulationApp({"headless": headless, "width": 1280, "height": 720})


def _aircraft_world_bounds(prim_path: str = "/World/Aircraft") -> tuple[np.ndarray, np.ndarray]:
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"aircraft prim not found: {prim_path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.asarray(bounds.GetMin(), dtype=np.float64), np.asarray(bounds.GetMax(), dtype=np.float64)


def _resource_usage() -> dict:
    import psutil

    process = psutil.Process()
    memory = psutil.virtual_memory()
    return {
        "process_rss_mb": round(process.memory_info().rss / (1024 * 1024), 1),
        "system_memory_available_mb": round(memory.available / (1024 * 1024), 1),
    }


def main() -> int:
    args = parse_args()
    config_path = _resolve(args.config)
    config = _load_config(config_path)
    scan_cfg = config.get("scan", {})
    scene_cfg = config.get("scene", {})
    camera_cfg = config.get("camera", {})
    viewpoint_cfg = config.get("viewpoints", {})

    width = int(args.width or scan_cfg.get("width", 640))
    height = int(args.height or scan_cfg.get("height", 480))
    max_updates = int(args.max_updates or scan_cfg.get("max_updates", 300))
    warmup_updates = int(args.warmup_updates or scan_cfg.get("warmup_updates", 5))
    label = args.label or str(scan_cfg.get("label", "m1b1"))

    usd_path = _resolve(scene_cfg["usd_path"])
    if not usd_path.is_file():
        raise FileNotFoundError(usd_path)
    aircraft_center = tuple(float(v) for v in scene_cfg.get("center_world_m", (0.0, 0.0, 0.30)))

    started = time.perf_counter()
    boot_started = time.perf_counter()
    app = _boot_app(headless=not args.gui)
    phase = {"boot_s": time.perf_counter() - boot_started}

    import omni.kit.app
    import isaacsim.core.experimental.utils.app as app_utils

    from rgbd_recon.geometry import reconstruct_frame
    from rgbd_recon.io import write_json
    from rgbd_recon.multiview import (
        MultiViewCameraController,
        ViewpointConfig,
        create_sequence_dir,
        generate_viewpoints,
        verify_view_files,
        write_view,
    )
    from rgbd_recon.sim import AircraftSceneSpec, CameraConfig, RGBDCamera, build_aircraft_scene

    sequence_dir = create_sequence_dir(_resolve(args.runs_root), label)
    logger = logging.getLogger("m1b1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(sequence_dir / "run.log", mode="x", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.info("sequence directory: %s", sequence_dir)
    logger.info("config: %s", config_path)
    logger.info("aircraft USD: %s", usd_path)
    logger.info("headless=%s resolution=%dx%d", not args.gui, width, height)

    scene_started = time.perf_counter()
    scene_spec = AircraftSceneSpec(
        usd_path=usd_path,
        center_world_m=aircraft_center,
        prim_path="/World/Aircraft",
        ground_size_m=float(scene_cfg.get("ground_size_m", 6.0)),
        light_intensity=float(scene_cfg.get("light_intensity", 1000.0)),
    )
    build_aircraft_scene(scene_spec)
    app.update()
    bounds = _aircraft_world_bounds("/World/Aircraft")
    phase["scene_s"] = time.perf_counter() - scene_started

    vp_config = ViewpointConfig(
        distance_m=float(viewpoint_cfg.get("distance_m", 0.65)),
        elevation_deg=float(viewpoint_cfg.get("elevation_deg", 25.0)),
        azimuths_deg=tuple(float(v) for v in viewpoint_cfg.get("azimuths_deg", (45, 135, 225, 315))),
        stations_fraction=tuple(float(v) for v in viewpoint_cfg.get("stations_fraction", (0.55, 0.0, -0.55))),
        station_labels=tuple(str(v) for v in viewpoint_cfg.get("station_labels", ("front", "mid", "rear"))),
        end_distance_m=float(viewpoint_cfg.get("end_distance_m", 0.65)),
        end_elevation_deg=float(viewpoint_cfg.get("end_elevation_deg", 12.0)),
        long_axis=str(viewpoint_cfg.get("long_axis", "auto")),
        ground_clearance_m=float(viewpoint_cfg.get("ground_clearance_m", 0.12)),
    )
    layout = generate_viewpoints(bounds[0], bounds[1], vp_config)
    views = list(layout.views)
    if args.limit_views > 0:
        views = views[: args.limit_views]
    if not views:
        raise RuntimeError("no viewpoints selected")
    logger.info("aircraft bounds: %s .. %s", bounds[0].tolist(), bounds[1].tolist())
    logger.info("long axis: %s %s; view count: %d", layout.long_axis_name, layout.long_axis_world, len(views))

    first_view = views[0]
    camera_started = time.perf_counter()
    camera = RGBDCamera(
        CameraConfig(
            resolution_hw=(height, width),
            eye_world_m=first_view.eye_world_m,
            target_world_m=first_view.target_world_m,
            up_world=first_view.up_world_m,
            focal_length_m=float(camera_cfg.get("focal_length_m", 0.050)),
            horizontal_aperture_m=float(camera_cfg.get("horizontal_aperture_m", 0.036)),
            vertical_aperture_m=float(camera_cfg.get("vertical_aperture_m", 0.027)),
            near_clip_m=float(camera_cfg.get("near_clip_m", 0.01)),
            far_clip_m=float(camera_cfg.get("far_clip_m", 100.0)),
            tick_rate_hz=float(camera_cfg.get("tick_rate_hz", 30.0)),
        )
    )
    phase["camera_setup_s"] = time.perf_counter() - camera_started
    logger.info(
        "initial camera: fx=%.6f fy=%.6f cx=%.3f cy=%.3f",
        camera.intrinsics.fx,
        camera.intrinsics.fy,
        camera.intrinsics.cx,
        camera.intrinsics.cy,
    )

    play_started = time.perf_counter()
    app_utils.play(commit=True)
    phase["play_s"] = time.perf_counter() - play_started

    controller = MultiViewCameraController(
        app,
        camera,
        warmup_updates=warmup_updates,
        max_capture_updates=max_updates,
    )

    sequence = {
        "schema_version": "1.0",
        "project": "M1-B1-A",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "isaac_sim_version": omni.kit.app.get_app().get_build_version(),
        "camera_api": "isaacsim.sensors.experimental.rtx.RtxCamera + CameraSensor",
        "config_path": str(config_path),
        "scene": {
            "usd_path": str(usd_path),
            "center_world_m": list(aircraft_center),
            "bounds_min_m": bounds[0].tolist(),
            "bounds_max_m": bounds[1].tolist(),
        },
        "camera": {
            "resolution_hw": [height, width],
            "focal_length_m": camera.config.focal_length_m,
            "horizontal_aperture_m": camera.config.horizontal_aperture_m,
            "vertical_aperture_m": camera.config.vertical_aperture_m,
            "near_clip_m": camera.config.near_clip_m,
            "far_clip_m": camera.config.far_clip_m,
        },
        "viewpoints": layout.as_dict(),
        "selected_view_count": len(views),
        "views": [],
    }

    view_started_all = time.perf_counter()
    for view_index, view in enumerate(views):
        frame_id = f"view_{view_index:03d}"
        view_started = time.perf_counter()
        logger.info("capture %s (%s) eye=%s", frame_id, view.view_id, view.eye_world_m)
        frame, pose_info, capture_info = controller.capture_view(
            view,
            frame_id=frame_id,
            max_updates=max_updates,
        )
        reconstruct_started = time.perf_counter()
        result = reconstruct_frame(frame)
        reconstruct_s = time.perf_counter() - reconstruct_started
        if result.stats.valid_pixels == 0:
            raise RuntimeError(f"{frame_id}: no valid depth pixels")

        record = write_view(sequence_dir, view, frame, result, pose_info, capture_info)
        file_check = verify_view_files(sequence_dir / "views" / frame_id)
        record["files"] = file_check
        record["view_wall_s"] = time.perf_counter() - view_started
        record["reconstruct_s"] = reconstruct_s
        record["intrinsics"] = frame.intrinsics.as_dict()
        record["camera_pose"] = frame.camera_pose.as_dict()
        record["capture"] = capture_info.get("capture", {})
        record["pose_after_capture"] = capture_info.get("pose_after_capture")
        record["pose_drift_during_capture"] = capture_info.get("pose_drift_during_capture")
        if not file_check["ok"]:
            raise RuntimeError(f"{frame_id}: incomplete artifacts: {file_check}")
        if pose_info.moved_from_previous is not None:
            moved = pose_info.moved_from_previous
            if moved["translation_m"] < 1e-4 and moved["rotation_deg"] < 1e-3:
                raise RuntimeError(f"{frame_id}: camera pose did not change")
        sequence["views"].append(record)
        write_json(sequence_dir / "sequence.json", sequence)
        logger.info(
            "wrote %s: points=%d valid=%d wall=%.3fs",
            frame_id,
            result.pointcloud_world.size,
            result.stats.valid_pixels,
            record["view_wall_s"],
        )

    total_s = time.perf_counter() - view_started_all
    sequence["totals"] = {
        "view_count": len(sequence["views"]),
        "valid_pixels": int(sum(v["valid_pixels"] for v in sequence["views"])),
        "world_points": int(sum(v["world_points"] for v in sequence["views"])),
        "view_wall_s_sum": float(sum(v["view_wall_s"] for v in sequence["views"])),
        "scan_wall_s": float(total_s),
    }
    sequence["phase_timings_s"] = {**phase, "scan_wall_s": total_s}
    sequence["resource_usage"] = _resource_usage()
    sequence["checks"] = {
        "at_least_two_views": len(sequence["views"]) >= 2,
        "all_view_files_present": all(v["files"]["ok"] for v in sequence["views"]),
        "all_poses_moved": all(
            v.get("moved_from_previous") is not None
            and (
                v["moved_from_previous"]["translation_m"] >= 1e-4
                or v["moved_from_previous"]["rotation_deg"] >= 1e-3
            )
            for v in sequence["views"][1:]
        ),
        "all_frames_have_valid_depth": all(v["valid_pixels"] > 0 for v in sequence["views"]),
        "all_world_frames": all(v["coordinate_frames"]["world"] == "world" for v in sequence["views"]),
    }
    sequence["all_checks_passed"] = all(sequence["checks"].values())
    write_json(sequence_dir / "sequence.json", sequence)
    logger.info("sequence complete: %s", json.dumps(sequence["totals"], indent=2))
    logger.info("all checks passed: %s", sequence["all_checks_passed"])
    print(json.dumps({"sequence_dir": str(sequence_dir), "checks": sequence["checks"]}, indent=2))
    app.close()
    return 0 if sequence["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
