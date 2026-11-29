"""Build simple procedural USD scenes for M5 cross-object tests.

Each scene keeps the workcell contract used by ``IsaacScanSimulator``:
  /Target/...             target meshes  (semantic label "Target")
  /SupportStands/...      support meshes (semantic label "Support")

The geometry is deliberately simple and is *not* tuned for any algorithm; it
only provides three different shape classes (long fuselage reference, compact
mug with a handle, multi-part chair) in the same world frame.  Meshes are
generated as ``UsdGeom.Mesh`` because the semantic labeller only touches Mesh
prims.
"""

from __future__ import annotations

import math
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "m5_generic"


def _mesh(stage, path: str, points, faces, color=(0.6, 0.6, 0.62)):
    if path.startswith('/Target') or path.startswith('/SupportStands'):
        path = '/World' + path
    prim = UsdGeom.Mesh.Define(stage, path)
    prim.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    prim.CreateFaceVertexCountsAttr([len(face) for face in faces])
    prim.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    prim.CreateSubdivisionSchemeAttr("none")
    prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    prim.CreateExtentAttr([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])
    return prim


def _box(stage, path: str, center, size, color=(0.6, 0.6, 0.62)):
    cx, cy, cz = center
    hx, hy, hz = (0.5 * s for s in size)
    pts = [
        (cx - hx, cy - hy, cz - hz), (cx + hx, cy - hy, cz - hz),
        (cx + hx, cy + hy, cz - hz), (cx - hx, cy + hy, cz - hz),
        (cx - hx, cy - hy, cz + hz), (cx + hx, cy - hy, cz + hz),
        (cx + hx, cy + hy, cz + hz), (cx - hx, cy + hy, cz + hz),
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return _mesh(stage, path, pts, faces, color)


def _cylinder(stage, path: str, center, radius: float, height: float, segments: int = 32,
              color=(0.6, 0.6, 0.62)):
    cx, cy, cz = center
    z0, z1 = cz - 0.5 * height, cz + 0.5 * height
    pts = []
    for z in (z0, z1):
        for k in range(segments):
            a = 2.0 * math.pi * k / segments
            pts.append((cx + radius * math.cos(a), cy + radius * math.sin(a), z))
    faces = []
    for k in range(segments):
        k2 = (k + 1) % segments
        faces.append((k, k2, segments + k2, segments + k))
    faces.append(tuple(range(segments - 1, -1, -1)))
    faces.append(tuple(range(segments, 2 * segments)))
    return _mesh(stage, path, pts, faces, color)


def _new_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.Xform.Define(stage, "/World/Target")
    UsdGeom.Xform.Define(stage, "/World/SupportStands")
    return stage


def _pedestal(stage, top_z: float = 0.40, half: float = 0.24):
    _box(stage, "/SupportStands/Pedestal", (0.0, 0.0, 0.5 * top_z),
         (2.0 * half, 2.0 * half, top_z), (0.35, 0.35, 0.38))


def make_mug(path: Path) -> None:
    stage = _new_stage()
    _pedestal(stage)
    z0 = 0.40
    body_h = 0.30
    _cylinder(stage, "/Target/Mug/Body", (0.0, 0.0, z0 + 0.5 * body_h),
              0.13, body_h, color=(0.72, 0.70, 0.66))
    # Handle: three boxes forming a C on the +X side.
    _box(stage, "/Target/Mug/HandleTop", (0.17, 0.0, z0 + 0.25), (0.10, 0.035, 0.035))
    _box(stage, "/Target/Mug/HandleBottom", (0.17, 0.0, z0 + 0.06), (0.10, 0.035, 0.035))
    _box(stage, "/Target/Mug/HandleBack", (0.22, 0.0, z0 + 0.155), (0.035, 0.035, 0.23))
    stage.GetRootLayer().Export(str(path))


def make_chair(path: Path) -> None:
    stage = _new_stage()
    _pedestal(stage, top_z=0.38, half=0.30)
    seat_z = 0.44
    _box(stage, "/Target/Chair/Seat", (0.0, 0.0, seat_z), (0.46, 0.46, 0.07))
    _box(stage, "/Target/Chair/Back", (-0.195, 0.0, seat_z + 0.25), (0.07, 0.46, 0.50))
    for i, (x, y) in enumerate(((-0.18, -0.18), (-0.18, 0.18), (0.18, -0.18), (0.18, 0.18))):
        _box(stage, f"/Target/Chair/Leg{i}", (x, y, 0.5 * (0.38 + seat_z)),
             (0.05, 0.05, seat_z - 0.38))
    # Arm rests make the shape non-trivial without becoming a second object.
    _box(stage, "/Target/Chair/ArmL", (-0.02, -0.235, seat_z + 0.14), (0.40, 0.04, 0.04))
    _box(stage, "/Target/Chair/ArmR", (-0.02, 0.235, seat_z + 0.14), (0.40, 0.04, 0.04))
    stage.GetRootLayer().Export(str(path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_mug(OUT / "mug_scene.usd")
    make_chair(OUT / "chair_scene.usd")
    for p in sorted(OUT.glob("*.usd")):
        print(p, p.stat().st_size)


if __name__ == "__main__":
    main()

