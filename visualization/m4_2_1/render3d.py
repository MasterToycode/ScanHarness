"""Open3D offscreen rendering plus matplotlib caption composition.

Every render uses the same fixed world bounds, camera geometry and point size
so the six groups can be compared side by side.  Nothing here opens a window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering

from .data import VIEWS, srgb_to_linear
from .style import apply_style

#: Colours are specified in sRGB and converted because Open3D's renderer
#: treats material/vertex colours as linear and writes sRGB pixels.
RECON_COLOR_SRGB = (0.10, 0.35, 0.65)
BACKGROUND = (2.4, 2.5, 2.7, 1.0)

#: Open3D's offscreen renderer has no exposure control and its default lighting
#: leaves a white PBR material at mid grey.  These linear base colours are the
#: measured equivalents of a light grey GT (roughly sRGB 0.82-0.86 on screen).
GT_LIGHT_BASE_LINEAR = 1.55
GT_OVERLAY_BASE_LINEAR = 1.28

#: view name -> (unit direction from the bounds centre to the eye, world up)
VIEW_DIRECTIONS = {
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "isometric": ((1.0, -1.0, 0.55), (0.0, 0.0, 1.0)),
}
VIEW_CAPTIONS = {
    "front": "Front（从 −Y 看向 +Y）",
    "back": "Back（从 +Y 看向 −Y）",
    "top": "Top（从 +Z 俯视）",
    "bottom": "Bottom（从 −Z 仰视）",
    "isometric": "Isometric（+X, −Y, +Z）",
}


def trimesh_to_open3d(mesh) -> o3d.geometry.TriangleMesh:
    """Wrap a ``trimesh.Trimesh`` (the evaluator's GT type) as an Open3D mesh."""

    result = o3d.geometry.TriangleMesh()
    result.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
    result.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))
    result.compute_vertex_normals()
    return result


def write_cloud_ply(path: Path, points: np.ndarray) -> None:
    """Write the binary PLY that belongs next to the rendered views."""

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64)))
    cloud.paint_uniform_color(np.asarray(RECON_COLOR_SRGB, dtype=np.float64))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(path), cloud, write_ascii=False, compressed=False):
        raise RuntimeError(f"failed to write {path}")


class OffscreenViews:
    """One renderer reused for all PNGs (multiple renderers crash Open3D on exit)."""

    def __init__(self, width: int = 1200, height: int = 900, vfov_deg: float = 40.0):
        self.width = int(width)
        self.height = int(height)
        self.vfov_deg = float(vfov_deg)
        self.renderer = rendering.OffscreenRenderer(self.width, self.height)
        grading = rendering.ColorGrading(
            rendering.ColorGrading.Quality.MEDIUM,
            rendering.ColorGrading.ToneMapping.LINEAR,
        )
        self.renderer.scene.view.set_color_grading(grading)
        self.renderer.scene.view.set_antialiasing(True)
        self.renderer.scene.set_background(list(BACKGROUND))
        self.renderer.scene.set_lighting(
            rendering.Open3DScene.LightingProfile.SOFT_SHADOWS, (0.25, -0.55, -0.80)
        )
        self.renderer.scene.show_ground_plane(False, rendering.Scene.GroundPlane.XZ)
        self.center = np.zeros(3)
        self.cameras: dict[str, dict[str, np.ndarray]] = {}

    # ------------------------------------------------------------------ #
    # camera
    # ------------------------------------------------------------------ #
    def set_bounds(self, lo, hi) -> None:
        """Fix one world AABB and derive a tight camera for each view.

        For every view the eye distance is the smallest value that keeps all
        eight AABB corners inside the frustum (plus a small margin), so the
        cloud fills the frame consistently across groups.
        """

        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        self.center = 0.5 * (lo + hi)
        aspect = self.width / self.height
        tan_v = np.tan(np.radians(self.vfov_deg) / 2.0)
        tan_h = tan_v * aspect
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        )
        self.cameras = {}
        for view, (direction, world_up) in VIEW_DIRECTIONS.items():
            d = np.asarray(direction, dtype=np.float64)
            d /= np.linalg.norm(d)
            forward = -d
            up = np.asarray(world_up, dtype=np.float64)
            right = np.cross(forward, up)
            right /= np.linalg.norm(right)
            camera_up = np.cross(right, forward)
            distance = 0.0
            for corner in corners:
                w = corner - self.center
                ahead = float(np.dot(w, forward))
                distance = max(
                    distance,
                    abs(float(np.dot(w, right))) / tan_h - ahead,
                    abs(float(np.dot(w, camera_up))) / tan_v - ahead,
                )
            distance *= 1.06
            self.cameras[view] = {
                "eye": self.center + distance * d,
                "up": up,
                "distance_m": float(distance),
            }

    def _render(self, view: str) -> np.ndarray:
        if view not in self.cameras:
            raise KeyError(f"call set_bounds() before rendering ({view})")
        camera = self.cameras[view]
        self.renderer.setup_camera(
            self.vfov_deg,
            self.center.tolist(),
            camera["eye"].tolist(),
            camera["up"].tolist(),
            0.01,
            100.0,
        )
        return np.asarray(self.renderer.render_to_image())

    # ------------------------------------------------------------------ #
    # scenes
    # ------------------------------------------------------------------ #
    def render_points(self, points: np.ndarray, view: str, point_size: float) -> np.ndarray:
        self.renderer.scene.clear_geometry()
        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        )
        cloud.paint_uniform_color(srgb_to_linear(RECON_COLOR_SRGB).tolist())
        material = rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = float(point_size)
        material.base_color = [1.0, 1.0, 1.0, 1.0]
        self.renderer.scene.add_geometry("recon", cloud, material)
        return self._render(view)

    def render_gt(self, mesh: o3d.geometry.TriangleMesh, view: str) -> np.ndarray:
        self.renderer.scene.clear_geometry()
        material = rendering.MaterialRecord()
        material.shader = "defaultLit"
        material.base_color = [GT_LIGHT_BASE_LINEAR] * 3 + [1.0]
        material.base_roughness = 0.90
        material.base_reflectance = 0.0
        self.renderer.scene.add_geometry("gt", mesh, material)
        return self._render(view)

    def render_overlay(
        self,
        mesh: o3d.geometry.TriangleMesh,
        points: np.ndarray,
        view: str,
        point_size: float,
    ) -> np.ndarray:
        self.renderer.scene.clear_geometry()
        gt_material = rendering.MaterialRecord()
        gt_material.shader = "defaultLit"
        gt_material.base_color = [GT_OVERLAY_BASE_LINEAR] * 3 + [1.0]
        gt_material.base_roughness = 0.90
        gt_material.base_reflectance = 0.0
        self.renderer.scene.add_geometry("gt", mesh, gt_material)

        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        )
        cloud.paint_uniform_color(srgb_to_linear(RECON_COLOR_SRGB).tolist())
        cloud_material = rendering.MaterialRecord()
        cloud_material.shader = "defaultUnlit"
        cloud_material.point_size = float(point_size)
        cloud_material.base_color = [1.0, 1.0, 1.0, 1.0]
        self.renderer.scene.add_geometry("recon", cloud, cloud_material)
        return self._render(view)


def compose_caption(
    image: np.ndarray,
    out_path: Path,
    title: str,
    subtitle: str = "",
    footer: str = "",
    header_px: int = 82,
    footer_px: int = 0,
    dpi: int = 100,
) -> None:
    """Put a rendered image below a caption band and save exactly 1:1.

    The caption band is filled with the render's own background colour so the
    two halves do not show a seam (Open3D's tone mapper never reaches pure white).
    """

    apply_style()
    import matplotlib.pyplot as plt

    image = np.asarray(image)
    height, width = image.shape[:2]
    total_height = height + header_px + footer_px
    # sample an away-from-edge pixel: Open3D's flat background is a cream tone
    bg_rgb = tuple(float(v) / 255.0 for v in image[2, 2, :3])
    figure = plt.figure(figsize=(width / dpi, total_height / dpi), dpi=dpi)
    figure.patch.set_facecolor(bg_rgb)
    axes = figure.add_axes([0.0, footer_px / total_height, 1.0, height / total_height])
    axes.imshow(image, interpolation="none", aspect="auto")
    axes.set_axis_off()

    figure.text(
        0.018,
        1.0 - 12.0 / total_height,
        title,
        ha="left",
        va="top",
        fontsize=17,
        fontweight="bold",
        color="#111111",
    )
    if subtitle:
        figure.text(
            0.018,
            1.0 - 42.0 / total_height,
            subtitle,
            ha="left",
            va="top",
            fontsize=10.5,
            color="#555555",
        )
    if footer:
        figure.text(
            0.982,
            1.0 - 20.0 / total_height,
            footer,
            ha="right",
            va="top",
            fontsize=9,
            color="#777777",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=dpi, facecolor=bg_rgb)
    plt.close(figure)
