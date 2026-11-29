"""Deterministic file output for one M1-A run.

A run directory is created with a timestamp and never reused.  Every writer
refuses to overwrite an existing file, so previous experiments stay intact.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import ReconstructionResult
from .types import CameraIntrinsics, PointCloud, RGBDFrame
from .transforms import Transform

SCHEMA_VERSION = "1.0"
_PLY_HEADER_PROPERTIES = ("x", "y", "z", "red", "green", "blue")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Transform):
        return value.as_dict()
    if isinstance(value, CameraIntrinsics):
        return value.as_dict()
    if isinstance(value, PointCloud):
        return {
            "points_count": value.size,
            "coordinate_frame": value.coordinate_frame,
            "timestamp": value.timestamp,
        }
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default)
        handle.write("\n")
    return path


def create_run_dir(root, label: str = "m1a") -> Path:
    """Create ``root/<label>_<timestamp>`` and return it; never reuse a name."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for attempt in range(100):
        suffix = "" if attempt == 0 else f"_{attempt:02d}"
        candidate = root / f"{label}_{stamp}{suffix}"
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not allocate a unique run directory under {root}")


def _require_new(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    return path


def save_rgb_png(path, rgb) -> Path:
    path = _require_new(Path(path))
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"rgb must be uint8 (H, W, 3), got {arr.dtype} {arr.shape}")
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def save_depth_npy(path, depth) -> Path:
    path = _require_new(Path(path))
    arr = np.asarray(depth)
    if arr.dtype != np.float32 or arr.ndim != 2:
        raise ValueError(f"depth must be float32 (H, W), got {arr.dtype} {arr.shape}")
    with path.open("wb") as handle:
        np.save(handle, arr, allow_pickle=False)
    return path


def save_depth_vis_png(
    path,
    depth,
    min_depth_m: float | None = None,
    max_depth_m: float | None = None,
) -> dict:
    """Save an 8-bit display image; it is **not** metric data.

    Valid depths are linearly mapped to 0..255; invalid pixels are black.
    Returns the display range so it can be recorded in ``metadata.json``.
    """
    path = _require_new(Path(path))
    depth_arr = np.asarray(depth, dtype=np.float64)
    if depth_arr.ndim != 2:
        raise ValueError(f"depth must be 2-D, got {depth_arr.shape}")
    valid = np.isfinite(depth_arr) & (depth_arr > 0.0)
    if min_depth_m is None:
        min_depth = float(np.min(depth_arr[valid])) if np.any(valid) else 0.0
    else:
        min_depth = float(min_depth_m)
    if max_depth_m is None:
        max_depth = float(np.max(depth_arr[valid])) if np.any(valid) else 1.0
    else:
        max_depth = float(max_depth_m)
    if not (np.isfinite(min_depth) and np.isfinite(max_depth)) or max_depth <= min_depth:
        min_depth, max_depth = 0.0, 1.0

    normalized = np.zeros(depth_arr.shape, dtype=np.float64)
    if np.any(valid):
        normalized[valid] = np.clip((depth_arr[valid] - min_depth) / (max_depth - min_depth), 0.0, 1.0)
    image = np.rint(normalized * 255.0).astype(np.uint8)
    Image.fromarray(image, mode="L").save(path)
    return {
        "file": path.name,
        "display_min_m": min_depth,
        "display_max_m": max_depth,
        "note": "8-bit display image only; metric depth is Depth.npy",
    }


def save_intrinsics_json(path, intrinsics: CameraIntrinsics) -> Path:
    if not isinstance(intrinsics, CameraIntrinsics):
        raise TypeError("intrinsics must be a CameraIntrinsics instance")
    return write_json(path, intrinsics.as_dict())


def save_camera_pose_json(path, camera_pose: Transform) -> Path:
    if not isinstance(camera_pose, Transform):
        raise TypeError("camera_pose must be a Transform instance")
    return write_json(path, camera_pose.as_dict())


def write_ply_binary(path, points, colors, comment: str = "") -> Path:
    """Write a binary little-endian PLY with XYZ float32 and RGB uint8."""
    path = _require_new(Path(path))
    pts = np.asarray(points)
    cols = np.asarray(colors)
    if pts.dtype != np.float32 or pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be float32 (N, 3), got {pts.dtype} {pts.shape}")
    if cols.dtype != np.uint8 or cols.shape != pts.shape:
        raise ValueError(f"colors must be uint8 (N, 3), got {cols.dtype} {cols.shape}")

    count = int(pts.shape[0])
    safe_comment = "".join(ch for ch in str(comment) if 32 <= ord(ch) < 127)
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment {safe_comment}" if safe_comment else "comment rgbd_recon",
        f"element vertex {count}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ]
    header = "\n".join(header_lines) + "\n"

    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    records = np.empty(count, dtype=dtype)
    records["x"] = pts[:, 0]
    records["y"] = pts[:, 1]
    records["z"] = pts[:, 2]
    records["red"] = cols[:, 0]
    records["green"] = cols[:, 1]
    records["blue"] = cols[:, 2]

    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        records.tofile(handle)
    return path


def save_pointcloud_ply(path, pointcloud: PointCloud) -> Path:
    if not isinstance(pointcloud, PointCloud):
        raise TypeError("pointcloud must be a PointCloud instance")
    comment = f"coordinate_frame={pointcloud.coordinate_frame}; point_count={pointcloud.size}"
    return write_ply_binary(path, pointcloud.points, pointcloud.colors, comment=comment)


def read_ply_binary(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a binary little-endian PLY written by :func:`write_ply_binary`.

    This is intentionally narrow: it exists for tests and offline checks, while
    interactive viewing uses Open3D.
    """
    path = Path(path)
    with path.open("rb") as handle:
        header_lines: list[str] = []
        while True:
            raw = handle.readline()
            if not raw:
                raise ValueError(f"{path} ended before end_header")
            line = raw.decode("ascii").rstrip("\r\n")
            header_lines.append(line)
            if line == "end_header":
                break

        if header_lines[0] != "ply":
            raise ValueError(f"{path} is not a PLY file")
        if "format binary_little_endian 1.0" not in header_lines:
            raise ValueError(f"{path} is not binary little-endian")

        vertex_count = None
        properties: list[str] = []
        for line in header_lines:
            if line.startswith("element vertex "):
                vertex_count = int(line.split()[2])
            elif line.startswith("property "):
                parts = line.split()
                if len(parts) != 3:
                    raise ValueError(f"unsupported PLY property line: {line!r}")
                properties.append(parts[2])
        if vertex_count is None:
            raise ValueError(f"{path} has no vertex element")
        if tuple(properties) != _PLY_HEADER_PROPERTIES:
            raise ValueError(f"unsupported PLY properties {properties}; expected {_PLY_HEADER_PROPERTIES}")

        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ]
        )
        records = np.fromfile(handle, dtype=dtype, count=vertex_count)
    if records.size != vertex_count:
        raise ValueError(f"{path}: expected {vertex_count} vertices, read {records.size}")
    points = np.stack((records["x"], records["y"], records["z"]), axis=1).astype(np.float32)
    colors = np.stack((records["red"], records["green"], records["blue"]), axis=1).astype(np.uint8)
    return points, colors


def write_run_bundle(
    run_dir,
    frame: RGBDFrame,
    result: ReconstructionResult,
    *,
    run_info: dict | None = None,
) -> dict:
    """Write the eight required artifacts and return their paths."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise NotADirectoryError(f"run directory does not exist: {run_dir}")
    if not isinstance(frame, RGBDFrame) or not isinstance(result, ReconstructionResult):
        raise TypeError("frame and result must be RGBDFrame / ReconstructionResult")

    paths = {}
    paths["rgb"] = save_rgb_png(run_dir / "RGB.png", frame.rgb)
    paths["depth_npy"] = save_depth_npy(run_dir / "Depth.npy", frame.depth)
    depth_vis = save_depth_vis_png(run_dir / "Depth.png", frame.depth)
    paths["depth_png"] = run_dir / depth_vis["file"]
    paths["intrinsics"] = save_intrinsics_json(run_dir / "intrinsics.json", frame.intrinsics)
    paths["camera_pose"] = save_camera_pose_json(run_dir / "camera_pose.json", frame.camera_pose)
    paths["camera_ply"] = save_pointcloud_ply(run_dir / "pointcloud_camera.ply", result.pointcloud_camera)
    paths["world_ply"] = save_pointcloud_ply(run_dir / "pointcloud_world.ply", result.pointcloud_world)

    created = datetime.now(timezone.utc).isoformat()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": created,
        "frame_id": frame.frame_id,
        "timestamp_unix_s": frame.timestamp,
        "depth_type": frame.depth_type,
        "depth_units": "metres",
        "resolution": {"width": frame.width, "height": frame.height},
        "intrinsics": frame.intrinsics.as_dict(),
        "camera_pose": frame.camera_pose.as_dict(),
        "reconstruction": result.stats.as_dict(),
        "depth_png_display": depth_vis,
        "pointclouds": {
            "camera": {
                "file": "pointcloud_camera.ply",
                "coordinate_frame": result.pointcloud_camera.coordinate_frame,
                "points": result.pointcloud_camera.size,
            },
            "world": {
                "file": "pointcloud_world.ply",
                "coordinate_frame": result.pointcloud_world.coordinate_frame,
                "points": result.pointcloud_world.size,
            },
        },
        "artifacts": sorted([path.name for path in paths.values()] + ["metadata.json"]),
        "run_info": run_info or {},
    }
    paths["metadata"] = write_json(run_dir / "metadata.json", metadata)
    return {name: str(path) for name, path in paths.items()}


def update_run_metadata(run_dir, run_info: dict) -> Path:
    """Replace only ``metadata.json`` with the final run record.

    Data artifacts are still write-once.  Metadata is updated after the PLY
    round-trip check and final timings are known, so the record matches the
    checks that determined the process exit code.
    """
    path = Path(run_dir) / "metadata.json"
    if not path.is_file():
        raise FileNotFoundError(f"metadata.json does not exist in {run_dir}")
    with path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    metadata["run_info"] = run_info
    return write_json(path, metadata)
