#!/usr/bin/env python
r"""Publish live point-cloud frames for ``scripts/live_cloud_viewer.py`` (no Isaac).

Two jobs:

* reusable ``publish_frame()`` -- the one function the scan main process calls;
* a demo that reads an existing fused PLY, derives depth and normal colours and
  publishes three frames with different colouring and point counts so the
  viewer's live refresh can be verified without Isaac Sim.

Examples::

    & D:\isaac\sim62\Scripts\python.exe scripts\publish_live_cloud.py
    ... --ply runs\m1b1_canonical_20261311_145240\fused\fused_pointcloud.ply --interval 1.5

Every write is atomic: ``latest_cloud.npz.tmp`` is written, flushed and then
``os.replace``-d over ``latest_cloud.npz``.  The viewer therefore always sees
either the previous or the new frame, never a partial file.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for entry in (SCRIPT_DIR, ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from live_cloud_viewer import (  # noqa: E402
    CLOUD_FILENAME,
    DEFAULT_LIVE_DIR,
    normalize_mode,
)

DEFAULT_PLY = ROOT / "runs" / "m1b1_canonical_20261113_145240" / "fused" / "fused_pointcloud.ply"
DEFAULT_EYE = (0.0, -1.25, 0.55)
#: (view_id, mode, stride) -- one demo cycle; stride thins the cloud so the
#: viewer also has to cope with changing point counts.
DEMO_FRAMES = (
    ("rgb_full", "rgb", 1),
    ("depth_half", "depth", 2),
    ("normal_third", "normal", 3),
)


def _validate_points(points) -> np.ndarray:
    arr = np.asarray(points)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"points: expected shape (N, 3), got {arr.shape}")
    if arr.dtype.kind != "f":
        raise ValueError(f"points: expected float32 world coordinates, got dtype {arr.dtype}")
    if arr.size and not np.isfinite(arr).all():
        raise ValueError("points: contains non-finite values")
    return arr.astype(np.float32, copy=False)


def _validate_colors(colors, shape: tuple[int, int], field: str) -> np.ndarray:
    arr = np.asarray(colors)
    if arr.shape != shape:
        raise ValueError(f"{field}: expected shape {shape}, got {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{field}: expected integer RGB in 0..255, got dtype {arr.dtype}")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 255):
        raise ValueError(f"{field}: RGB values must be in 0..255")
    return arr.astype(np.uint8, copy=False)


def write_npz_atomic(path, arrays: dict, *, retries: int = 50, retry_delay: float = 0.02) -> Path:
    """Write *arrays* to *path* via ``.tmp`` + ``os.replace``.

    The retry loop exists because Windows refuses to replace a destination that
    a reader still has open; the viewer closes the file immediately, so a few
    short retries cover the race.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
    for attempt in range(retries):
        try:
            os.replace(tmp, path)
            return path
        except PermissionError:
            if attempt == retries - 1:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            time.sleep(retry_delay)
    raise AssertionError("unreachable")


def publish_frame(
    out_dir,
    points,
    *,
    colors_rgb,
    colors_depth=None,
    colors_normal=None,
    frame_id: int,
    view_id: str = "live",
    mode: str = "rgb",
    timestamp: float | None = None,
    filename: str = CLOUD_FILENAME,
) -> Path:
    """Publish one frame for the live viewer and return the written path.

    ``colors_depth`` / ``colors_normal`` may be omitted; the contract still
    requires those fields, so they are filled with neutral grey (128) and the
    viewer simply shows grey if the user switches to that mode.
    """
    pts = _validate_points(points)
    shape = (int(pts.shape[0]), 3)
    rgb = _validate_colors(colors_rgb, shape, "colors_rgb")
    depth = (
        _validate_colors(colors_depth, shape, "colors_depth")
        if colors_depth is not None
        else np.full(shape, 128, dtype=np.uint8)
    )
    normals = (
        _validate_colors(colors_normal, shape, "colors_normal")
        if colors_normal is not None
        else np.full(shape, 128, dtype=np.uint8)
    )
    payload = {
        "points": pts,
        "colors_rgb": rgb,
        "colors_depth": depth,
        "colors_normal": normals,
        "frame_id": np.asarray(int(frame_id), dtype=np.int64),
        "timestamp": np.asarray(float(time.time() if timestamp is None else timestamp), dtype=np.float64),
        "view_id": np.asarray(str(view_id)),
        "mode": np.asarray(normalize_mode(mode)),
    }
    return write_npz_atomic(Path(out_dir) / filename, payload)


def publish_plan(
    out_dir,
    *,
    iteration: int,
    candidate_xy,
    path_xy,
    selected_xy,
    base_xy,
    camera_xyz=None,
    gain: float,
    score: float,
    feasible_count: int,
    selected_id: str,
    filename: str = "latest_plan.npz",
) -> Path:
    """Publish the current NBV candidate/path overlay for the live viewer."""
    payload = {
        "iteration": np.asarray(int(iteration), dtype=np.int64),
        "candidate_xy": np.asarray(candidate_xy, dtype=np.float32).reshape(-1, 2),
        "path_xy": np.asarray(path_xy, dtype=np.float32).reshape(-1, 2),
        "selected_xy": np.asarray(selected_xy, dtype=np.float32).reshape(2),
        "base_xy": np.asarray(base_xy, dtype=np.float32).reshape(2),
        "gain": np.asarray(float(gain), dtype=np.float64),
        "score": np.asarray(float(score), dtype=np.float64),
        "feasible_count": np.asarray(int(feasible_count), dtype=np.int64),
        "selected_id": np.asarray(str(selected_id)),
        "timestamp": np.asarray(float(time.time()), dtype=np.float64),
    }
    if camera_xyz is not None:
        payload["camera_xyz"] = np.asarray(camera_xyz, dtype=np.float32).reshape(-1, 3)
    return write_npz_atomic(Path(out_dir) / filename, payload)


def depth_colors(points, eye=DEFAULT_EYE) -> np.ndarray:
    """Turbo-map the distance to *eye*; one colour per point (display only)."""
    from matplotlib import colormaps

    pts = np.asarray(points, dtype=np.float64)
    distances = np.linalg.norm(pts - np.asarray(eye, dtype=np.float64), axis=1)
    low, high = np.percentile(distances, [1.0, 99.0])
    span = max(float(high - low), 1e-9)
    rgba = colormaps["turbo"](np.clip((distances - low) / span, 0.0, 1.0))
    return (rgba[:, :3] * 255.0).astype(np.uint8)


def normal_colors(points, *, eye=DEFAULT_EYE, radius: float | None = None, max_nn: int = 30) -> np.ndarray:
    """Estimate per-point normals with Open3D and encode them as RGB."""
    import open3d as o3d

    pts = np.asarray(points, dtype=np.float64)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pts)
    if radius is None:
        spacing = np.asarray(cloud.compute_nearest_neighbor_distance())
        radius = float(np.clip(4.0 * np.median(spacing), 0.002, 0.02))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=int(max_nn)))
    cloud.orient_normals_towards_camera_location(np.asarray(eye, dtype=np.float64))
    normals = np.asarray(cloud.normals, dtype=np.float64)
    return ((np.clip(normals, -1.0, 1.0) * 0.5 + 0.5) * 255.0).astype(np.uint8)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", type=Path, default=DEFAULT_PLY, help="source point cloud (world frame)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_LIVE_DIR)
    parser.add_argument("--interval", type=float, default=1.5, help="seconds between frames")
    parser.add_argument("--eye", nargs=3, type=float, default=list(DEFAULT_EYE), help="viewpoint for depth/normal colours")
    parser.add_argument("--normal-radius", type=float, default=None, help="normal estimation radius (m); auto if omitted")
    parser.add_argument("--loop", action="store_true", help="repeat the three frames until Ctrl+C")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from rgbd_recon.visualize import load_ply

    args = _parse_args(argv)
    points, rgb = load_ply(args.ply)
    if points.shape[0] == 0:
        raise ValueError(f"{args.ply} is empty")
    eye = np.asarray(args.eye, dtype=np.float64)
    print(f"source: {args.ply} ({points.shape[0]} points)", flush=True)
    depth = depth_colors(points, eye)
    normals = normal_colors(points, eye=eye, radius=args.normal_radius)
    print(
        f"colours: rgb={len(np.unique(rgb, axis=0))} depth={len(np.unique(depth, axis=0))} "
        f"normal={len(np.unique(normals, axis=0))} unique per-point values",
        flush=True,
    )

    published = 0
    started = time.monotonic()
    try:
        while True:
            for index, (view_id, mode, stride) in enumerate(DEMO_FRAMES):
                pick = slice(None, None, stride)
                path = publish_frame(
                    args.out_dir,
                    points[pick],
                    colors_rgb=rgb[pick],
                    colors_depth=depth[pick],
                    colors_normal=normals[pick],
                    frame_id=published,
                    view_id=view_id,
                    mode=mode,
                )
                published += 1
                print(
                    f"published frame={published - 1} view={view_id} mode={mode} "
                    f"points={points[pick].shape[0]} bytes={int(path.stat().st_size)} "
                    f"t={time.monotonic() - started:.2f}s",
                    flush=True,
                )
                last_of_cycle = index == len(DEMO_FRAMES) - 1
                if not (last_of_cycle and not args.loop):
                    time.sleep(args.interval)
            if not args.loop:
                break
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    print(f"published {published} frame(s) to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
