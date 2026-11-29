"""Merge per-view world point clouds with real camera poses.

No ICP is used: every view is already in the Isaac world frame, so fusion is a
coordinate-consistency check followed by concatenation, voxel downsampling and
an optional gentle statistical outlier pass.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..io import read_ply_binary
from ..types import PointCloud


@dataclass(frozen=True)
class FusionConfig:
    voxel_size_m: float = 0.0015
    remove_outliers: bool = False
    outlier_nb_neighbors: int = 20
    outlier_std_ratio: float = 2.0


@dataclass(frozen=True)
class FusedCloud:
    points: np.ndarray
    colors: np.ndarray
    coordinate_frame: str
    source_views: tuple[str, ...]
    stats: dict

    def as_pointcloud(self) -> PointCloud:
        return PointCloud(
            points=self.points,
            colors=self.colors,
            coordinate_frame=self.coordinate_frame,
            timestamp=0.0,
        )


def _load_view_records(sequence_dir: Path) -> list[dict]:
    views_dir = sequence_dir / "views"
    if not views_dir.is_dir():
        raise FileNotFoundError(f"missing views directory: {views_dir}")
    records = []
    for view_dir in sorted(p for p in views_dir.iterdir() if p.is_dir()):
        metadata_path = view_dir / "metadata.json"
        world_ply = view_dir / "pointcloud_world.ply"
        if not metadata_path.is_file() or not world_ply.is_file():
            raise FileNotFoundError(f"incomplete view directory: {view_dir}")
        records.append(
            {
                "view_dir": view_dir,
                "metadata": json.loads(metadata_path.read_text(encoding="utf-8")),
                "world_ply": world_ply,
            }
        )
    if not records:
        raise ValueError(f"no views found under {views_dir}")
    return records


def load_world_clouds(sequence_dir) -> tuple[list[np.ndarray], list[np.ndarray], list[dict]]:
    """Read each world PLY once and validate its coordinate frame.

    Returns points/colors lists and one validation record per view.  Raw RGB-D
    images are never loaded here.
    """
    sequence_dir = Path(sequence_dir)
    records = _load_view_records(sequence_dir)
    point_sets: list[np.ndarray] = []
    color_sets: list[np.ndarray] = []
    validations: list[dict] = []

    for record in records:
        metadata = record["metadata"]
        frames = metadata.get("coordinate_frames", {})
        world_frame = frames.get("world")
        camera_frame = frames.get("camera")
        camera_pose = metadata.get("camera_pose", {})
        pose_to = camera_pose.get("to_frame")
        if world_frame != "world":
            raise ValueError(
                f"{record['view_dir'].name}: world point-cloud frame is {world_frame!r}, "
                "expected 'world'"
            )
        if camera_frame != "camera_optical":
            raise ValueError(
                f"{record['view_dir'].name}: camera frame is {camera_frame!r}, "
                "expected 'camera_optical'"
            )
        if pose_to != "world":
            raise ValueError(
                f"{record['view_dir'].name}: camera_pose.to_frame is {pose_to!r}, expected 'world'"
            )

        points, colors = read_ply_binary(record["world_ply"])
        if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"{record['view_dir'].name}: bad point array {points.shape}/{points.dtype}")
        if colors.dtype != np.uint8 or colors.shape != points.shape:
            raise ValueError(
                f"{record['view_dir'].name}: colors {colors.shape}/{colors.dtype} "
                f"do not match points {points.shape}"
            )
        expected = int(metadata.get("world_points", -1))
        if expected >= 0 and expected != points.shape[0]:
            raise ValueError(
                f"{record['view_dir'].name}: metadata says {expected} points, PLY has {points.shape[0]}"
            )
        point_sets.append(points)
        color_sets.append(colors)
        validations.append(
            {
                "view_id": metadata.get("view_id", record["view_dir"].name),
                "frame_id": metadata.get("frame_id", record["view_dir"].name),
                "points": int(points.shape[0]),
                "coordinate_frame": world_frame,
                "camera_pose_to_frame": pose_to,
            }
        )

    return point_sets, color_sets, validations


def fuse_arrays(
    point_sets: list[np.ndarray],
    color_sets: list[np.ndarray],
    config: FusionConfig | None = None,
    *,
    source_views: tuple[str, ...] = (),
) -> FusedCloud:
    """Concatenate and voxel-downsample already world-frame clouds."""
    config = config or FusionConfig()
    if not point_sets or len(point_sets) != len(color_sets):
        raise ValueError("point_sets and color_sets must be non-empty and equal length")
    if config.voxel_size_m <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    if config.outlier_nb_neighbors <= 0:
        raise ValueError("outlier_nb_neighbors must be positive")

    points = np.concatenate([np.asarray(p, dtype=np.float32) for p in point_sets], axis=0)
    colors = np.concatenate([np.asarray(c, dtype=np.uint8) for c in color_sets], axis=0)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be (N,3), got {points.shape}")
    if colors.shape != points.shape:
        raise ValueError(f"colors must match points, got {colors.shape} vs {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError("points contain non-finite values")

    raw_points = int(points.shape[0])
    raw_min = points.min(axis=0)
    raw_max = points.max(axis=0)

    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    downsampled = cloud.voxel_down_sample(float(config.voxel_size_m))
    after_voxel = int(np.asarray(downsampled.points).shape[0])
    if after_voxel == 0:
        raise RuntimeError("voxel downsampling removed every point")

    outlier_removed = 0
    if config.remove_outliers:
        before_outlier = after_voxel
        downsampled, _ = downsampled.remove_statistical_outlier(
            nb_neighbors=int(config.outlier_nb_neighbors),
            std_ratio=float(config.outlier_std_ratio),
        )
        after_outlier = int(np.asarray(downsampled.points).shape[0])
        outlier_removed = before_outlier - after_outlier
        if after_outlier == 0:
            raise RuntimeError("outlier removal removed every point")

    out_points = np.asarray(downsampled.points, dtype=np.float32)
    out_colors = np.rint(np.asarray(downsampled.colors, dtype=np.float64) * 255.0).clip(0, 255).astype(np.uint8)
    stats = {
        "source_views": list(source_views),
        "raw_points": raw_points,
        "after_voxel": after_voxel,
        "after_outlier": int(out_points.shape[0]),
        "outlier_removed": int(outlier_removed),
        "voxel_size_m": float(config.voxel_size_m),
        "remove_outliers": bool(config.remove_outliers),
        "outlier_nb_neighbors": int(config.outlier_nb_neighbors),
        "outlier_std_ratio": float(config.outlier_std_ratio),
        "bbox_min_m": raw_min.tolist(),
        "bbox_max_m": raw_max.tolist(),
    }
    return FusedCloud(
        points=out_points,
        colors=out_colors,
        coordinate_frame="world",
        source_views=source_views,
        stats=stats,
    )


def fuse_sequence(sequence_dir, config: FusionConfig | None = None) -> FusedCloud:
    point_sets, color_sets, validations = load_world_clouds(sequence_dir)
    source_views = tuple(v["view_id"] for v in validations)
    fused = fuse_arrays(point_sets, color_sets, config, source_views=source_views)
    stats = dict(fused.stats)
    stats["views"] = validations
    return FusedCloud(
        points=fused.points,
        colors=fused.colors,
        coordinate_frame=fused.coordinate_frame,
        source_views=fused.source_views,
        stats=stats,
    )
