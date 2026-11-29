"""Build the Isaac scene for the complete-aircraft object (``aircraft_full``).

Same contract as ``scripts/make_m5_generic_scenes.py`` so ``IsaacScanSimulator`` needs no
special case:

* ``/World/Target/<part>``     - target meshes, semantic label ``Target``
* ``/World/SupportStands/...`` - support meshes, semantic label ``Support``
* Z up, metres per unit = 1.

Mounting follows the fuselage workcell (``assets/m2b1/m2b1_workcell.usd``): the airframe is
held up on two saddle stands with its lowest skin at ``LIFT_M`` = 0.45 m, the same lift the
S=3 fuselage uses, so both objects sit at the same working height and the wrist camera can
see under the wing and along the belly.  Each pad's top is measured from the mesh at its
own station (the X-57 belly slopes down toward the nose by ~11 cm over the fuselage), so
the aircraft rests on both pads instead of hovering over one of them.  Both stands sit on
the fuselage centre line: nothing is under the wings, so low-angle views stay available.

The target is the normalised mesh produced by
``scripts/prepare_aircraft_full_asset.py`` + ``scripts/normalise_aircraft_asset.py``
(span ~1.70 m, centred on X=Y=0, bottom at Z=0).  The offline GT uses the *same* OBJ with
``lift = LIFT_M``, so what the depth camera sees and what the metric scores are one surface.

Usage::

    python scripts/make_aircraft_full_scene.py
"""

from __future__ import annotations

import pathlib

from pxr import Gf, Usd, UsdGeom

ROOT = pathlib.Path(__file__).resolve().parents[1]
MESH = ROOT / "assets" / "aircraft_full" / "processed" / "aircraft_full.obj"
OUT = ROOT / "assets" / "aircraft_full" / "aircraft_full_scene.usd"

#: Belly height.  Deliberately equal to ``GT_REGISTRY["aircraft_s3"]``'s 0.45 m: the two
#: objects are compared against each other, so they must sit at the same working height.
LIFT_M = 0.45

#: Stand stations along the fuselage, as a fraction of the half length.  Nose and aft
#: fuselage: the belly between them stays clear for the low-angle views, and neither stand
#: is under a wing or a propeller disc.  Fractions, not metres, so rescaling the asset does
#: not silently move a stand under a wing.
STAND_STATIONS_FRAC_X = (0.794, -0.550)

#: Footprint used to find the local underside at a station: the pad must touch the lowest
#: skin it covers, not the fuselage centre line (which is higher on a rounded belly).
STATION_FOOTPRINT_X_M = 0.06
STATION_FOOTPRINT_Y_M = 0.08

STAND_BASE_HALF_M = 0.17          # base plate is 0.34 x 0.34 m
STAND_BASE_H_M = 0.02
STAND_COLUMN_HALF_M = 0.045       # 0.09 x 0.09 m column
STAND_PAD_HALF_M = 0.08           # 0.16 x 0.16 m contact pad
STAND_PAD_H_M = 0.03


def _read_obj(path: pathlib.Path) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    points: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for line in path.read_text(encoding="ascii", errors="ignore").splitlines():
        if line.startswith("v "):
            _, x, y, z = line.split()[:4]
            points.append((float(x), float(y), float(z)))
        elif line.startswith("f "):
            faces.append(tuple(int(tok.split("/")[0]) - 1 for tok in line.split()[1:]))
    if not points or not faces:
        raise SystemExit(f"{path} has no geometry")
    return points, faces


def _underside_z(points, station_x: float) -> float:
    """Lowest skin the pad covers at ``station_x`` (local mesh frame, Z up)."""
    zs = [z for x, y, z in points
          if abs(x - station_x) <= STATION_FOOTPRINT_X_M
          and abs(y) <= STATION_FOOTPRINT_Y_M]
    if not zs:
        raise SystemExit(f"no mesh under station x={station_x}")
    return min(zs)


def _mesh(stage, path: str, points, faces, *, translate_z: float = 0.0,
          color=(0.55, 0.58, 0.62)):
    # Same rewrite as ``make_m5_generic_scenes.py``: callers speak in role paths
    # (``/Target/...``, ``/SupportStands/...``) and everything lives under the
    # stage's default prim.  Writing ``/Target/...`` at the root instead would put
    # the target outside ``/World``, where traversal and the semantic annotator look.
    if path.startswith("/Target") or path.startswith("/SupportStands"):
        path = "/World" + path
    prim = UsdGeom.Mesh.Define(stage, path)
    prim.CreatePointsAttr([Gf.Vec3f(x, y, z + translate_z) for x, y, z in points])
    prim.CreateFaceVertexCountsAttr([len(f) for f in faces])
    prim.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    prim.CreateSubdivisionSchemeAttr("none")
    prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    prim.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    lo[2] += translate_z
    hi[2] += translate_z
    prim.CreateExtentAttr([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])
    return prim


def _box(stage, path: str, lo, hi, *, color) -> None:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    points = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
              (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    _mesh(stage, path, points, faces, color=color)


def _stand(stage, name: str, x: float, pad_top_m: float) -> None:
    """Base plate, column, contact pad.  The pad's top face touches the skin."""
    paint = (0.32, 0.33, 0.35)
    steel = (0.60, 0.62, 0.66)
    pad_bottom = pad_top_m - STAND_PAD_H_M
    if pad_bottom <= STAND_BASE_H_M:
        raise SystemExit(f"{name}: pad would start at {pad_bottom:.3f} m, below the base")
    _box(stage, f"/SupportStands/{name}/Base",
         (x - STAND_BASE_HALF_M, -STAND_BASE_HALF_M, 0.0),
         (x + STAND_BASE_HALF_M, STAND_BASE_HALF_M, STAND_BASE_H_M), color=paint)
    _box(stage, f"/SupportStands/{name}/Column",
         (x - STAND_COLUMN_HALF_M, -STAND_COLUMN_HALF_M, STAND_BASE_H_M),
         (x + STAND_COLUMN_HALF_M, STAND_COLUMN_HALF_M, pad_bottom), color=steel)
    _box(stage, f"/SupportStands/{name}/Pad",
         (x - STAND_PAD_HALF_M, -STAND_PAD_HALF_M, pad_bottom),
         (x + STAND_PAD_HALF_M, STAND_PAD_HALF_M, pad_top_m), color=steel)


def main() -> None:
    points, faces = _read_obj(MESH)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.Xform.Define(stage, "/World/Target")
    UsdGeom.Xform.Define(stage, "/World/SupportStands")

    half_length = max(x for x, _y, _z in points)
    for index, frac in enumerate(STAND_STATIONS_FRAC_X):
        x = frac * half_length
        pad_top = LIFT_M + _underside_z(points, x)
        _stand(stage, "Stand_Nose" if index == 0 else "Stand_Aft", x, pad_top)
        print(f"stand {index}: x={x:+.3f} m  pad top z={pad_top:.3f} m")

    _mesh(stage, "/Target/Aircraft", points, faces, translate_z=LIFT_M)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(OUT))

    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    print(f"mesh: {len(faces)} tris, size=({hi[0]-lo[0]:.3f}, {hi[1]-lo[1]:.3f}, "
          f"{hi[2]-lo[2]:.3f}) m, lowest skin z={lo[2] + LIFT_M:.3f} m")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
