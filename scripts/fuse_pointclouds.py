#!/usr/bin/env python
r"""M1-B1-B: fuse the per-view world clouds and evaluate them against GT.

Fusion is pose-driven only: every view is already expressed in the Isaac world
frame by ``reconstruct_frame``.  No ICP and no TSDF are involved.

Usage::

    & D:\isaac\sim62\Scripts\python.exe scripts\fuse_pointclouds.py `
        --sequence runs\m1b1_...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import tomllib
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
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=None, help="default: <sequence>/fused")
    parser.add_argument("--voxel-size", type=float, default=None)
    parser.add_argument("--remove-outliers", action="store_true")
    parser.add_argument("--crop-margin", type=float, default=0.02)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-screenshots", action="store_true")
    return parser.parse_args()


def _unique_dir(path: Path) -> Path:
    if not path.exists():
        path.mkdir(parents=True)
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}_{index:02d}")
        if not candidate.exists():
            candidate.mkdir(parents=True)
            return candidate
    raise RuntimeError(f"could not allocate output directory near {path}")


def _load_views_for_evaluation(sequence: dict) -> list[dict]:
    from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
    from rgbd_recon.types import CameraIntrinsics

    views = []
    for record in sequence["views"]:
        view_dir = Path(record["directory"])
        depth = np.load(view_dir / "Depth.npy").astype(np.float64)
        pose_payload = json.loads((view_dir / "camera_pose.json").read_text(encoding="utf-8"))
        intrinsics_payload = json.loads((view_dir / "intrinsics.json").read_text(encoding="utf-8"))
        pose = Transform.from_matrix(
            np.asarray(pose_payload["matrix_to_from"], dtype=np.float64),
            CAMERA_OPTICAL_FRAME,
            WORLD_FRAME,
        )
        intrinsics = CameraIntrinsics(
            width=int(intrinsics_payload["width"]),
            height=int(intrinsics_payload["height"]),
            fx=float(intrinsics_payload["fx"]),
            fy=float(intrinsics_payload["fy"]),
            cx=float(intrinsics_payload["cx"]),
            cy=float(intrinsics_payload["cy"]),
        )
        views.append(
            {
                "view_id": record["view_id"],
                "depth": depth,
                "camera_pose": pose,
                "intrinsics": intrinsics,
            }
        )
    return views


def _crop_to_bounds(points, colors, bounds_min, bounds_max, margin: float):
    lo = np.asarray(bounds_min, dtype=np.float64) - float(margin)
    hi = np.asarray(bounds_max, dtype=np.float64) + float(margin)
    keep = np.all((points >= lo) & (points <= hi), axis=1)
    return points[keep], colors[keep], int(np.count_nonzero(keep))


def _save_geometries_screenshot(
    geometries,
    path: Path,
    *,
    width=1280,
    height=720,
    point_size=2.0,
    eye=None,
    lookat=(0.0, 0.0, 0.3),
    up=(0.0, 0.0, 1.0),
    horizontal_fov_deg: float | None = None,
):
    import open3d as o3d

    visualizer = o3d.visualization.Visualizer()
    if not visualizer.create_window(window_name="M1-B1 fusion", width=width, height=height, visible=False):
        raise RuntimeError("Open3D could not create an off-screen window")
    try:
        for geometry in geometries:
            visualizer.add_geometry(geometry)
        options = visualizer.get_render_option()
        options.background_color = np.array([0.05, 0.05, 0.06], dtype=np.float64)
        options.point_size = float(point_size)
        options.mesh_show_back_face = True
        if eye is not None:
            from rgbd_recon.transforms import look_at_rotation, usd_from_optical

            eye_vec = np.asarray(eye, dtype=np.float64)
            target_vec = np.asarray(lookat, dtype=np.float64)
            rotation_world_usd = look_at_rotation(eye_vec, target_vec, up=up)
            rotation_world_optical = rotation_world_usd @ usd_from_optical().rotation
            rotation_camera_from_world = rotation_world_optical.T
            translation = -rotation_camera_from_world @ eye_vec
            fov = float(horizontal_fov_deg if horizontal_fov_deg is not None else 50.0)
            fx = 0.5 * width / np.tan(0.5 * np.deg2rad(fov))
            parameters = o3d.camera.PinholeCameraParameters()
            parameters.intrinsic = o3d.camera.PinholeCameraIntrinsic(
                int(width), int(height), float(fx), float(fx), (width - 1) / 2.0, (height - 1) / 2.0
            )
            extrinsic = np.eye(4, dtype=np.float64)
            extrinsic[:3, :3] = rotation_camera_from_world
            extrinsic[:3, 3] = translation
            parameters.extrinsic = extrinsic
            visualizer.get_view_control().convert_from_pinhole_camera_parameters(parameters, True)
        else:
            visualizer.reset_view_point(True)
        visualizer.poll_events()
        visualizer.update_renderer()
        visualizer.capture_screen_image(str(path), do_render=True)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Open3D failed to capture {path}")
    finally:
        visualizer.destroy_window()


def _save_views_overview(sequence: dict, path: Path) -> dict:
    import open3d as o3d

    from rgbd_recon.io import read_ply_binary
    from rgbd_recon.visualize import PointCloud, save_screenshot

    scene = sequence["scene"]
    lo = np.asarray(scene["bounds_min_m"], dtype=np.float64) - 0.02
    hi = np.asarray(scene["bounds_max_m"], dtype=np.float64) + 0.02
    palette = np.array(
        [
            [230, 75, 60],
            [245, 160, 50],
            [245, 215, 65],
            [125, 200, 80],
            [55, 185, 150],
            [55, 160, 220],
            [85, 115, 225],
            [145, 95, 220],
            [210, 100, 210],
            [235, 115, 165],
            [175, 175, 175],
            [100, 220, 225],
            [190, 135, 75],
            [120, 120, 220],
        ],
        dtype=np.uint8,
    )
    point_sets = []
    color_sets = []
    for index, record in enumerate(sequence["views"]):
        points, _ = read_ply_binary(Path(record["directory"]) / "pointcloud_world.ply")
        keep = np.all((points >= lo) & (points <= hi), axis=1)
        points = points[keep]
        if points.shape[0] > 25000:
            stride = int(np.ceil(points.shape[0] / 25000))
            points = points[::stride]
        colors = np.tile(palette[index % palette.shape[0]], (points.shape[0], 1))
        point_sets.append(points)
        color_sets.append(colors)
    merged = np.concatenate(point_sets, axis=0)
    colors = np.concatenate(color_sets, axis=0)
    cloud = PointCloud(merged, colors, "world", 0.0)
    save_screenshot(
        cloud,
        path,
        width=1280,
        height=720,
        point_size=2.0,
        background=(0.05, 0.05, 0.06),
        lookat=(0.0, 0.0, 0.30),
        eye=(0.65, -0.65, 0.55),
        horizontal_fov_deg=50.0,
    )
    return {"file": str(path), "points": int(merged.shape[0]), "stride_note": "each view capped near 25k points"}


def main() -> int:
    args = parse_args()
    config = tomllib.loads(_resolve(args.config).read_text(encoding="utf-8"))
    sequence_dir = _resolve(args.sequence)
    sequence = json.loads((sequence_dir / "sequence.json").read_text(encoding="utf-8"))
    if not sequence.get("all_checks_passed", False):
        raise RuntimeError("sequence checks did not pass; refusing to fuse it")

    fusion_cfg = config.get("fusion", {})
    eval_cfg = config.get("evaluation", {})
    voxel_size = float(args.voxel_size if args.voxel_size is not None else fusion_cfg.get("voxel_size_m", 0.0015))
    remove_outliers = bool(args.remove_outliers or fusion_cfg.get("remove_outliers", False))

    out_dir = _unique_dir(_resolve(args.out) if args.out else sequence_dir / "fused")
    logger = logging.getLogger("m1b1-fusion")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(out_dir / "fusion.log", mode="x", encoding="utf-8"))
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.info("sequence: %s", sequence_dir)
    logger.info("output: %s", out_dir)

    from rgbd_recon.evaluation import load_reference_mesh
    from rgbd_recon.io import save_pointcloud_ply, write_json
    from rgbd_recon.multiview import FusionConfig, MultiViewEvaluationConfig, evaluate_multiview, fuse_sequence
    from rgbd_recon.types import PointCloud
    from rgbd_recon.visualize import load_ply  # noqa: F401  (kept for interactive parity)

    started = time.perf_counter()
    fused = fuse_sequence(
        sequence_dir,
        FusionConfig(
            voxel_size_m=voxel_size,
            remove_outliers=remove_outliers,
            outlier_nb_neighbors=int(fusion_cfg.get("outlier_nb_neighbors", 20)),
            outlier_std_ratio=float(fusion_cfg.get("outlier_std_ratio", 2.0)),
        ),
    )
    fusion_s = time.perf_counter() - started
    full_cloud = fused.as_pointcloud()
    save_pointcloud_ply(out_dir / "fused_scene_pointcloud.ply", full_cloud)

    scene = sequence["scene"]
    bounds_min = np.asarray(scene["bounds_min_m"], dtype=np.float64)
    bounds_max = np.asarray(scene["bounds_max_m"], dtype=np.float64)
    crop_points, crop_colors, cropped_count = _crop_to_bounds(
        fused.points.astype(np.float64),
        fused.colors,
        bounds_min,
        bounds_max,
        float(args.crop_margin),
    )
    if cropped_count < 1000:
        raise RuntimeError(f"aircraft crop kept only {cropped_count} points")
    cropped = PointCloud(
        crop_points.astype(np.float32),
        crop_colors.astype(np.uint8),
        "world",
        0.0,
    )
    save_pointcloud_ply(out_dir / "fused_pointcloud.ply", cropped)
    logger.info("fusion: raw=%d after_voxel=%d cropped=%d", fused.stats["raw_points"], fused.stats["after_voxel"], cropped_count)

    metadata = {
        "schema_version": "1.0",
        "project": "M1-B1-B",
        "sequence_dir": str(sequence_dir),
        "source_views": list(fused.source_views),
        "fusion": {
            **fused.stats,
            "fusion_wall_s": fusion_s,
            "crop_margin_m": float(args.crop_margin),
            "cropped_points": int(cropped_count),
        },
        "artifacts": {
            "fused_scene_ply": "fused_scene_pointcloud.ply",
            "fused_ply": "fused_pointcloud.ply",
            "views_overview_png": "views_overview.png",
            "fused_cloud_png": "fused_cloud.png",
            "fused_vs_gt_png": "fused_vs_gt.png",
            "multiview_evaluation_json": "multiview_evaluation.json",
        },
    }
    write_json(out_dir / "fusion_metadata.json", metadata)

    if not args.skip_evaluation:
        eval_started = time.perf_counter()
        gt_path = _resolve(config["scene"]["gt_mesh"])
        center = tuple(float(v) for v in scene["center_world_m"])
        mesh = load_reference_mesh(gt_path, center=center)
        views = _load_views_for_evaluation(sequence)
        evaluation = evaluate_multiview(
            cropped.points,
            mesh,
            views,
            config=MultiViewEvaluationConfig(
                sample_count=int(eval_cfg.get("sample_count", 50000)),
                region_margin_m=float(eval_cfg.get("region_margin_m", 0.02)),
                depth_tolerance_m=float(eval_cfg.get("depth_tolerance_m", 0.008)),
                seed=int(eval_cfg.get("seed", 0)),
            ),
        )
        evaluation["evaluation_wall_s"] = time.perf_counter() - eval_started
        evaluation["gt_mesh_path"] = str(gt_path)
        write_json(out_dir / "multiview_evaluation.json", evaluation)
        metadata["evaluation_wall_s"] = float(evaluation["evaluation_wall_s"])
        logger.info("evaluation: chamfer=%.6f m", evaluation["chamfer_m"])

        if not args.skip_screenshots:
            import open3d as o3d
            from rgbd_recon.visualize import to_open3d

            cloud_o3d = to_open3d(cropped)
            view_eye = (0.65, -0.65, 0.55)
            _save_geometries_screenshot(
                [cloud_o3d],
                out_dir / "fused_cloud.png",
                point_size=3.0,
                eye=view_eye,
                lookat=(0.0, 0.0, 0.30),
                horizontal_fov_deg=50.0,
            )
            gt_o3d = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
                o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
            )
            gt_o3d.compute_vertex_normals()
            gt_o3d.paint_uniform_color([0.55, 0.55, 0.60])
            _save_geometries_screenshot(
                [gt_o3d, cloud_o3d],
                out_dir / "fused_vs_gt.png",
                point_size=3.0,
                eye=view_eye,
                lookat=(0.0, 0.0, 0.30),
                horizontal_fov_deg=50.0,
            )
            metadata["artifacts"]["views_overview"] = _save_views_overview(
                sequence, out_dir / "views_overview.png"
            )
            write_json(out_dir / "fusion_metadata.json", metadata)
    else:
        logger.info("evaluation skipped")

    metadata.pop("total_wall_s", None)
    metadata["processing_wall_s"] = float(
        metadata["fusion"]["fusion_wall_s"] + metadata.get("evaluation_wall_s", 0.0)
    )
    write_json(out_dir / "fusion_metadata.json", metadata)
    print(json.dumps({"fused_dir": str(out_dir), "fused_points": int(cropped.size)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
