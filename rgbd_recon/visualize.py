"""Open3D visualisation helpers.

Open3D is imported lazily so that the geometry and IO layers can run in an
environment where Open3D is unavailable.  The viewer always runs in a separate
process from Isaac Sim Kit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .types import PointCloud


def summarize_points_colors(points, colors, coordinate_frame: str = "unknown") -> dict:
    pts = np.asarray(points)
    cols = np.asarray(colors)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if cols.shape != pts.shape:
        raise ValueError(f"colors shape {cols.shape} does not match points shape {pts.shape}")
    if pts.shape[0] == 0:
        return {"points": 0, "coordinate_frame": coordinate_frame}
    return {
        "points": int(pts.shape[0]),
        "coordinate_frame": coordinate_frame,
        "bbox_min": np.min(pts, axis=0).tolist(),
        "bbox_max": np.max(pts, axis=0).tolist(),
        "bbox_extent": (np.max(pts, axis=0) - np.min(pts, axis=0)).tolist(),
        "centroid": np.mean(pts, axis=0).tolist(),
        "mean_rgb": np.mean(cols, axis=0).tolist(),
    }


def pointcloud_summary(pointcloud: PointCloud) -> dict:
    if not isinstance(pointcloud, PointCloud):
        raise TypeError("pointcloud must be a PointCloud instance")
    summary = summarize_points_colors(
        pointcloud.points, pointcloud.colors, coordinate_frame=pointcloud.coordinate_frame
    )
    summary["timestamp"] = pointcloud.timestamp
    return summary


def to_open3d(pointcloud: PointCloud):
    import open3d as o3d

    if not isinstance(pointcloud, PointCloud):
        raise TypeError("pointcloud must be a PointCloud instance")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pointcloud.points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(pointcloud.colors.astype(np.float64) / 255.0)
    return cloud


def save_screenshot(
    pointcloud: PointCloud,
    path,
    *,
    width: int = 1280,
    height: int = 720,
    point_size: float = 2.0,
    background=(1.0, 1.0, 1.0),
    lookat=None,
    eye=None,
    up=(0.0, 0.0, 1.0),
    zoom: float = 0.7,
    horizontal_fov_deg: float | None = None,
) -> Path:
    """Render *pointcloud* off-screen and save a PNG."""
    import open3d as o3d

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = to_open3d(pointcloud)
    visualizer = o3d.visualization.Visualizer()
    created = visualizer.create_window(
        window_name="M1-A point cloud",
        width=int(width),
        height=int(height),
        visible=False,
    )
    if not created:
        raise RuntimeError("Open3D could not create an off-screen window")
    try:
        visualizer.add_geometry(cloud)
        options = visualizer.get_render_option()
        options.point_size = float(point_size)
        options.background_color = np.asarray(background, dtype=np.float64)
        if lookat is not None and eye is not None:
            if horizontal_fov_deg is not None:
                # Match the RGB-D camera exactly: place the Open3D camera at
                # ``eye`` with the same optical frame and horizontal FOV.
                from .transforms import look_at_rotation, usd_from_optical

                rotation_world_usd = look_at_rotation(eye, lookat, up=up)
                rotation_world_optical = rotation_world_usd @ usd_from_optical().rotation
                rotation_camera_from_world = rotation_world_optical.T
                translation = -rotation_camera_from_world @ np.asarray(eye, dtype=np.float64)
                fx = 0.5 * width / np.tan(0.5 * np.deg2rad(float(horizontal_fov_deg)))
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
                control = visualizer.get_view_control()
                front = np.asarray(lookat, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
                front /= np.linalg.norm(front)
                control.set_lookat(np.asarray(lookat, dtype=np.float64))
                control.set_front(front)
                control.set_up(np.asarray(up, dtype=np.float64))
                control.set_zoom(float(zoom))
        else:
            visualizer.reset_view_point(True)
        visualizer.poll_events()
        visualizer.update_renderer()
        # Open3D's binding returns None here even on success, so verify the
        # written file instead of trusting the return value.
        visualizer.capture_screen_image(str(path), do_render=True)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Open3D failed to capture screenshot to {path}")
    finally:
        visualizer.destroy_window()
    return path


def show(pointcloud: PointCloud, *, window_name: str = "M1-A point cloud") -> None:
    """Open an interactive Open3D window (blocks until the user closes it)."""
    import open3d as o3d

    o3d.visualization.draw_geometries(
        [to_open3d(pointcloud)],
        window_name=window_name,
        width=1280,
        height=720,
        point_show_normal=False,
    )


def load_ply(path) -> tuple[np.ndarray, np.ndarray]:
    """Load a PLY through Open3D and return float32/uint8 arrays."""
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points, dtype=np.float32)
    if cloud.has_colors():
        colors = np.rint(np.asarray(cloud.colors, dtype=np.float64) * 255.0).clip(0, 255).astype(np.uint8)
    else:
        colors = np.full(points.shape, 200, dtype=np.uint8)
    return points, colors
