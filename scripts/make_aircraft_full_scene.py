"""Build the Isaac scene for the complete-aircraft object (``aircraft_full``).

Same contract as ``scripts/make_m5_generic_scenes.py`` so ``IsaacScanSimulator`` needs no
special case:

* ``/World/Target/<part>``     - target meshes, semantic label ``Target``
* ``/World/SupportStands/...`` - support meshes, semantic label ``Support``
* Z up, metres per unit = 1.

The target is the normalised mesh produced by
``scripts/prepare_aircraft_full_asset.py`` + ``scripts/normalise_aircraft_asset.py``
(span exactly 1.70 m, centred on X=Y=0, bottom at Z=0), lifted onto the pedestal by
``PEDESTAL_TOP_M``.  The offline GT uses the *same* OBJ with ``lift = PEDESTAL_TOP_M``, so
what the depth camera sees and what the metric scores are the same surface.

Usage::

    python scripts/make_aircraft_full_scene.py
"""

from __future__ import annotations

import pathlib

from pxr import Gf, Usd, UsdGeom

ROOT = pathlib.Path(__file__).resolve().parents[1]
MESH = ROOT / "assets" / "aircraft_full" / "processed" / "aircraft_full.obj"
OUT = ROOT / "assets" / "aircraft_full" / "aircraft_full_scene.usd"
PEDESTAL_TOP_M = 0.40
PEDESTAL_HALF_M = 0.35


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


def _pedestal(stage, top_z: float, half: float) -> None:
    hx = hy = half
    z0, z1 = 0.0, top_z
    pts = [(-hx, -hy, z0), (hx, -hy, z0), (hx, hy, z0), (-hx, hy, z0),
           (-hx, -hy, z1), (hx, -hy, z1), (hx, hy, z1), (-hx, hy, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    _mesh(stage, "/SupportStands/Pedestal", pts, faces, color=(0.35, 0.35, 0.38))


def main() -> None:
    points, faces = _read_obj(MESH)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.Xform.Define(stage, "/World/Target")
    UsdGeom.Xform.Define(stage, "/World/SupportStands")

    _pedestal(stage, PEDESTAL_TOP_M, PEDESTAL_HALF_M)
    _mesh(stage, "/Target/Aircraft", points, faces, translate_z=PEDESTAL_TOP_M)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(OUT))

    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    print(f"mesh: {len(faces)} tris, size=({hi[0]-lo[0]:.3f}, {hi[1]-lo[1]:.3f}, "
          f"{hi[2]-lo[2]:.3f}) m, bottom z={lo[2] + PEDESTAL_TOP_M:.3f}")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
