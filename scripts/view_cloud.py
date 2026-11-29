#!/usr/bin/env python
r"""Open one M1-A PLY in a separate Open3D process.

Examples::

    & D:\isaac\sim62\Scripts\python.exe scripts\view_cloud.py runs\m1a_...\pointcloud_world.ply
    ... --screenshot cloud.png --no-show
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rgbd_recon.evaluation import box_surface_distance  # noqa: E402
from rgbd_recon.types import PointCloud  # noqa: E402
from rgbd_recon.visualize import (  # noqa: E402
    load_ply,
    save_screenshot,
    show,
    summarize_points_colors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply", type=Path)
    parser.add_argument("--screenshot", type=Path, default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--camera-view", action="store_true", help="use the M1-A RGB-D camera viewpoint")
    parser.add_argument("--camera-eye", nargs=3, type=float, default=None)
    parser.add_argument("--camera-lookat", nargs=3, type=float, default=None)
    parser.add_argument("--camera-hfov", type=float, default=None, help="horizontal FOV in degrees")
    parser.add_argument("--zoom", type=float, default=0.9, help="Open3D zoom; lower values zoom out")
    parser.add_argument("--dark", action="store_true", help="dark background for screenshots")
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument(
        "--crop-half",
        type=float,
        default=None,
        help="keep only points with |x| and |y| below this value (metres)",
    )
    parser.add_argument("--box-center", nargs=3, type=float, default=None)
    parser.add_argument("--box-extent", nargs=3, type=float, default=None)
    parser.add_argument("--box-tol", type=float, default=0.001)
    parser.add_argument("--filter-center", nargs=3, type=float, default=None)
    parser.add_argument("--filter-half", nargs=3, type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    points, colors = load_ply(args.ply)
    if args.crop_half is not None:
        if args.crop_half <= 0.0:
            raise ValueError("--crop-half must be positive")
        keep = (np.abs(points[:, 0]) <= args.crop_half) & (np.abs(points[:, 1]) <= args.crop_half)
        points, colors = points[keep], colors[keep]
    if args.box_center is not None or args.box_extent is not None:
        if args.box_center is None or args.box_extent is None:
            raise ValueError("--box-center and --box-extent must be provided together")
        distances = box_surface_distance(points, args.box_center, args.box_extent)
        keep = distances <= args.box_tol
        points, colors = points[keep], colors[keep]
    if args.filter_center is not None or args.filter_half is not None:
        if args.filter_center is None or args.filter_half is None:
            raise ValueError("--filter-center and --filter-half must be provided together")
        center = np.asarray(args.filter_center, dtype=np.float64)
        half = np.asarray(args.filter_half, dtype=np.float64)
        if np.any(half <= 0.0):
            raise ValueError("--filter-half must be positive")
        keep = np.all(np.abs(points - center) <= half, axis=1)
        points, colors = points[keep], colors[keep]
    frame = "camera_optical" if "camera" in args.ply.name else "world"
    summary = summarize_points_colors(points, colors, coordinate_frame=frame)
    print(json.dumps({"file": str(args.ply), "summary": summary}, indent=2))

    cloud = PointCloud(
        points=points,
        colors=colors,
        coordinate_frame=frame,
        timestamp=time.time(),
    )
    if args.screenshot is not None:
        kwargs = {
            "point_size": args.point_size,
            "background": (0.05, 0.05, 0.06) if args.dark else (1.0, 1.0, 1.0),
        }
        if args.camera_eye is not None or args.camera_lookat is not None or args.camera_hfov is not None:
            if args.camera_eye is None or args.camera_lookat is None or args.camera_hfov is None:
                raise ValueError("--camera-eye, --camera-lookat and --camera-hfov must be provided together")
            kwargs.update(
                lookat=tuple(args.camera_lookat),
                eye=tuple(args.camera_eye),
                zoom=args.zoom,
                horizontal_fov_deg=args.camera_hfov,
            )
        elif args.camera_view:
            kwargs.update(
                lookat=(0.0, 0.0, 0.3),
                eye=(1.4, -1.4, 1.2),
                zoom=args.zoom,
                horizontal_fov_deg=73.7398,
            )
        path = save_screenshot(cloud, args.screenshot, **kwargs)
        print(f"screenshot: {path}")

    if not args.no_show:
        show(cloud, window_name=args.ply.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
