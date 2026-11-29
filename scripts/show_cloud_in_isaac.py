"""Show a saved world-frame point cloud inside the Isaac Sim GUI.

This is a viewer only: it opens the aircraft USD, authors the PLY points as a
``UsdGeom.Points`` prim, and points the active viewport at a camera aimed at
the cloud. It does not run reconstruction, fusion, or evaluation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cloud",
        type=Path,
        default=PROJECT_ROOT / "runs" / "m1b1_canonical_20261113_145240" / "fused" / "fused_pointcloud.ply",
        help="world-frame PLY written by this project",
    )
    parser.add_argument(
        "--usd",
        type=Path,
        default=PROJECT_ROOT / "assets" / "aircraft_fuselage" / "isaac" / "aircraft_fuselage.usd",
        help="USD stage to open",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--mesh-path", default="/World/mesh", help="USD mesh prim to align with the cloud")
    parser.add_argument("--no-align-mesh", action="store_true", help="do not translate the USD mesh to the cloud centre")
    parser.add_argument("--show-mesh", action="store_true", help="also show the USD mesh (default: hide it so points are unobstructed)")
    parser.add_argument("--point-size", type=float, default=0.0012, help="USD point width in metres")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui", action="store_true", help="open the GUI even though that is the default")
    parser.add_argument("--screenshot", type=Path, default=None)
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=0.0,
        help="GUI only: keep the window open this long (0 = wait for Ctrl+C)",
    )
    return parser.parse_args()


def _set_camera(stage, path: str, eye, target, up=(0.0, 0.0, 1.0)) -> None:
    from pxr import Gf, UsdGeom

    from rgbd_recon.transforms import look_at_rotation, quaternion_wxyz_from_matrix

    camera = UsdGeom.Camera.Define(stage, path)
    xform = UsdGeom.Xformable(camera)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, eye)))
    quat = quaternion_wxyz_from_matrix(look_at_rotation(eye, target, up=up))
    w, x, y, z = (float(v) for v in quat)
    xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    camera.GetFocalLengthAttr().Set(35.0)
    camera.GetHorizontalApertureAttr().Set(36.0)
    camera.GetVerticalApertureAttr().Set(20.25)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))


def _align_mesh(stage, mesh_path: str, target_center) -> None:
    """Translate the opened USD mesh so it sits at the cloud's centre."""
    from pxr import Gf, Usd, UsdGeom

    mesh = stage.GetPrimAtPath(mesh_path)
    if not mesh:
        raise RuntimeError(f"mesh prim not found: {mesh_path}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(mesh).ComputeAlignedRange()
    mesh_center = (box.GetMin() + box.GetMax()) * 0.5
    offset = Gf.Vec3d(*map(float, target_center)) - mesh_center
    UsdGeom.Xformable(mesh).AddTranslateOp().Set(offset)
    print(f"aligned {mesh_path} by {tuple(offset)}")


def _author_points(stage, points, colors, point_size: float):
    from pxr import Gf, UsdGeom, Vt

    pts = Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in points])
    cols = Vt.Vec3fArray(
        [Gf.Vec3f(float(c[0]) / 255.0, float(c[1]) / 255.0, float(c[2]) / 255.0) for c in colors]
    )
    widths = Vt.FloatArray([float(point_size)] * len(points))
    extent = Vt.Vec3fArray(
        [
            Gf.Vec3f(*map(float, points.min(axis=0))),
            Gf.Vec3f(*map(float, points.max(axis=0))),
        ]
    )

    cloud = UsdGeom.Points.Define(stage, "/World/FusedCloud")
    cloud.CreatePointsAttr(pts)
    cloud.CreateWidthsAttr(widths)
    cloud.CreateDisplayColorAttr(cols)
    cloud.CreateExtentAttr(extent)
    cloud.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    # ``displayColor`` defaults to constant interpolation; make it per-point.
    gprim = UsdGeom.Gprim(cloud.GetPrim())
    if hasattr(gprim, "SetDisplayColorInterpolation"):
        gprim.SetDisplayColorInterpolation(UsdGeom.Tokens.vertex)
    return cloud


def main() -> int:
    args = _parse_args()
    if args.gui:
        args.headless = False
    if not args.cloud.is_file():
        raise FileNotFoundError(args.cloud)
    if not args.usd.is_file():
        raise FileNotFoundError(args.usd)

    # Import Isaac only after bootstrapping Kit.
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": bool(args.headless),
            "width": int(args.width),
            "height": int(args.height),
        }
    )

    import omni.kit.viewport.utility as viewport_utils
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    from rgbd_recon.io import read_ply_binary

    points, colors = read_ply_binary(args.cloud)
    if points.size == 0:
        raise RuntimeError(f"empty cloud: {args.cloud}")
    print(f"loaded {points.shape[0]} points from {args.cloud}")

    context = omni.usd.get_context()
    if not context.open_stage(str(args.usd.resolve())):
        raise RuntimeError(f"failed to open stage: {args.usd}")
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("no USD stage after open_stage")
    print(f"opened {args.usd}")

    _author_points(stage, points, colors, args.point_size)

    center = (points.min(axis=0) + points.max(axis=0)) * 0.5
    mesh = stage.GetPrimAtPath(args.mesh_path)
    if not args.show_mesh:
        if mesh:
            UsdGeom.Imageable(mesh).MakeInvisible()
        print(f"hid {args.mesh_path}; use --show-mesh to overlay it")
    elif not args.no_align_mesh:
        _align_mesh(stage, args.mesh_path, center)

    # A fixed dome light keeps the USD points readable without a user light.
    light = UsdLux.DomeLight.Define(stage, "/World/ViewerDome")
    light.GetIntensityAttr().Set(600.0)

    extent = points.max(axis=0) - points.min(axis=0)
    distance = max(0.75, 1.7 * float(np.linalg.norm(extent)))
    direction = np.asarray([1.0, -1.0, 0.55], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eye = center + direction * distance
    _set_camera(stage, "/World/ViewerCamera", eye, center)

    viewport = viewport_utils.get_active_viewport()
    if viewport is not None:
        viewport.camera_path = Sdf.Path("/World/ViewerCamera")

    for _ in range(30):
        app.update()

    if args.screenshot is not None:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        viewport_utils.capture_viewport_to_file(viewport, str(args.screenshot))
        for _ in range(60):
            app.update()
        if not args.screenshot.is_file() or args.screenshot.stat().st_size == 0:
            raise RuntimeError(f"screenshot was not written: {args.screenshot}")
        print(f"screenshot: {args.screenshot}")

    if not args.headless:
        if args.hold_seconds > 0:
            end = time.monotonic() + args.hold_seconds
            while time.monotonic() < end:
                app.update()
        else:
            print("viewer open; Ctrl+C closes")
            while True:
                app.update()

    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
