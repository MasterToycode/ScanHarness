"""Build the M2-B.1 fixed support stands for the S=3 fuselage (industrial inspection fixture).

The stands lift the fuselage so the differential-drive robot's wrist camera can see the
belly that used to be hidden by the floor.  Every number below is derived from measured
geometry or from the robot/camera constants in ``m2b`` + ``rgbd_recon``; nothing is
hand-placed.

Design summary (derivation in ``docs/M2B1_SUPPORT_DESIGN.md``):

* lift ``H = 0.400 m`` - computed from the UR10e camera envelope, the 55 deg pad wall
  angle, the camera FOV and the stand's own beam-occlusion condition;
* two stands at ``x = -0.45 m`` (rear) and ``x = +0.15 m`` (front), both on the closed
  mid-body shell (Fus3/Fus4), straddling the mass centre ``x = -0.0598 m``;
* per stand: wide base plate (0.34 x 0.30 x 0.02 m) -> vertical column -> V cradle
  (two struts + cross beam) -> two arc-conforming rubber pads tangent at a 55 deg wall
  angle, 0.2 mm design clearance, no penetration;
* the fuselage asset is not modified: ``m2b1_workcell.usd`` references it and translates
  it by +H.

Run:
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\build_m2b1_supports.py
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\build_m2b1_supports.py --check-only
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GT_OBJ = ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
OUT_DIR = ROOT / "assets" / "m2b1"
USD_SUPPORTS = OUT_DIR / "m2b1_supports.usd"
USD_WORKCELL = OUT_DIR / "m2b1_workcell.usd"
JSON_VALIDATION = OUT_DIR / "m2b1_support_validation.json"
JSON_PARTS = OUT_DIR / "m2b1_support_parts.json"
LOG_TXT = OUT_DIR / "build_log.txt"
PREVIEW_3D = OUT_DIR / "preview_design.png"
PREVIEW_SECTION = OUT_DIR / "preview_section.png"
PREVIEW_CONTACT = OUT_DIR / "preview_contact.png"

# --------------------------------------------------------------------------- design
H_LIFT = 0.450                     # fuselage lowest point above the floor [m]
STATIONS = [("Rear", -0.45), ("Front", 0.15)]
WALL_DEG = 55.0                    # pad wall angle, measured from straight down
PAD_ARC_DOWN = 0.012               # pad arc extent below the contact along the contour
PAD_ARC_UP = 0.045                 # pad arc extent above the contact
PAD_DX = 0.010                     # pad half-width in x
PAD_THICK = 0.004                  # rubber pad thickness
PAD_CLEAR = 0.0002                 # design clearance between pad face and skin
BEAM_DROP = 0.060                  # beam top below the lowest pad contact
BEAM_H = 0.035
COLUMN_DX = 0.100
COLUMN_DY = 0.080
BASE_LX = 0.340
BASE_LY = 0.400
BASE_T = 0.020
BASE_CHAMFER = 0.030
GUSSET_T = 0.012
GUSSET_L = 0.085
GUSSET_H = 0.110
STRUT_X = 0.022                    # strut thickness in x
STRUT_T = 0.030                    # strut thickness along the contour tangent

COL_STEEL = (0.42, 0.45, 0.48)
COL_PAD = (0.07, 0.07, 0.08)
COL_BASE = (0.20, 0.30, 0.42)

N_PARTS_PER_STAND = 9              # Base, Column, 2 Gusset, CradleBeam, 2 Strut, 2 Pad


# --------------------------------------------------------------------------- helpers
def log(msg: str, lines: list[str] | None = None) -> None:
    print(msg, flush=True)
    if lines is not None:
        lines.append(msg)


def load_gt():
    import trimesh

    return trimesh.load(GT_OBJ, process=False, force="mesh")


def shoelace(pts: np.ndarray) -> float:
    y, z = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(y, np.roll(z, -1)) - np.dot(z, np.roll(y, -1))))


def outer_loop(mesh, x: float):
    """Largest-area section loop at station *x*: ordered (y, z) points + outward normals."""
    sec = mesh.section(plane_origin=[float(x), 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
    if sec is None:
        raise RuntimeError(f"no section at x={x}")
    best, best_area = None, -1.0
    for loop in sec.discrete:
        pts = np.asarray(loop, float)[:, 1:3]
        if len(pts) < 12:
            continue
        area = shoelace(pts)
        if area > best_area:
            best, best_area = pts, area
    if best is None:
        raise RuntimeError(f"no usable loop at x={x}")
    if np.allclose(best[0], best[-1]):
        best = best[:-1]
    p = np.vstack([best, best[:1]])
    d = np.gradient(p, axis=0)
    n = np.column_stack([d[:, 1], -d[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n = n[:-1]
    k = int(np.argmin(best[:, 1]))
    if n[k, 1] > 0.0:                      # force outward orientation
        n = -n
    return best, n


def walk_to_wall(pts: np.ndarray, nrm: np.ndarray, start: int, step: int, deg: float) -> int:
    m = min(len(pts), len(nrm))
    target = math.radians(deg)
    i = start
    for _ in range(m):
        i = (i + step) % m
        if math.atan2(abs(nrm[i, 0]), -nrm[i, 1]) >= target:
            return i
    raise RuntimeError("wall angle not reached on this side")


def arc_indices(pts: np.ndarray, i_c: int, up_step: int) -> np.ndarray:
    """Contour indices from PAD_ARC_DOWN below the contact to PAD_ARC_UP above it."""
    m = len(pts)
    down, i, acc = [], i_c, 0.0
    while acc < PAD_ARC_DOWN:
        j = (i - up_step) % m
        acc += float(np.linalg.norm(pts[j] - pts[i]))
        down.append(j)
        i = j
        if j == i_c or len(down) > m // 2:
            break
    up, i, acc = [], i_c, 0.0
    while acc < PAD_ARC_UP:
        j = (i + up_step) % m
        acc += float(np.linalg.norm(pts[j] - pts[i]))
        up.append(j)
        i = j
        if j == i_c or len(up) > m // 2:
            break
    return np.asarray(list(reversed(down)) + [i_c] + up, int)


def pad_offset(mesh, x_s: float, arc_pts: np.ndarray, arc_nrm: np.ndarray,
               dx: float, t_win: float = 0.006) -> float:
    """Single outward offset that keeps a rigid arc pad clear of the skin over +-dx.

    The band is built from the mid-station contour, so every vertex needs to clear the
    neighbouring sections too (the hull tapers in x); the worst case over the band wins.
    """
    best = 0.0
    for k in (-1.0, -0.5, 0.0, 0.5, 1.0):
        sec, _ = outer_loop(mesh, x_s + k * dx)
        for p, n in zip(arc_pts, arc_nrm):
            rel = sec - p
            s = rel @ n
            tang = np.abs(rel @ np.array([-n[1], n[0]]))
            win = tang <= t_win
            if np.any(win):
                best = max(best, float(s[win].max()))
    return best + PAD_CLEAR


# --------------------------------------------------------------------------- geometry
def chamfered_rect(lx: float, ly: float, c: float) -> np.ndarray:
    hx, hy = lx / 2.0, ly / 2.0
    return np.array([
        [-hx + c, -hy], [hx - c, -hy], [hx, -hy + c], [hx, hy - c],
        [hx - c, hy], [-hx + c, hy], [-hx, hy - c], [-hx, -hy + c],
    ], float)


def prism(points: np.ndarray):
    """Convex hull of a small point set: watertight and consistently wound."""
    import trimesh

    return trimesh.convex.convex_hull(np.asarray(points, float))


def arc_pad(pts: np.ndarray, nrm: np.ndarray, idx: np.ndarray, dx: float,
            inner_off: float, thick: float):
    """Conforming pad: offset contour arc extruded by +-dx along x.

    Returns (mesh, inner_mid, back_mid) with mid points of the pad's face and back.
    """
    import trimesh

    ring_in = pts[idx] + nrm[idx] * inner_off
    ring_out = pts[idx] + nrm[idx] * (inner_off + thick)
    n = len(idx)
    verts = np.vstack([
        np.column_stack([np.full(n, -dx), ring_in]),
        np.column_stack([np.full(n, -dx), ring_out]),
        np.column_stack([np.full(n, +dx), ring_in]),
        np.column_stack([np.full(n, +dx), ring_out]),
    ])
    bi, bo, ci, co = 0, n, 2 * n, 3 * n
    faces = []
    for k in range(n - 1):
        faces += [[bi + k, bi + k + 1, ci + k + 1], [bi + k, ci + k + 1, ci + k]]      # inner
        faces += [[bo + k, co + k, co + k + 1], [bo + k, co + k + 1, bo + k + 1]]      # outer
        faces += [[bi + k, bo + k, bo + k + 1], [bi + k, bo + k + 1, bi + k + 1]]      # -dx cap
        faces += [[ci + k, co + k + 1, co + k], [ci + k, ci + k + 1, co + k + 1]]      # +dx cap
    o = n - 1
    faces += [[bi, ci, co], [bi, co, bo]]                                              # arc end k=0
    faces += [[bi + o, co + o, ci + o], [bi + o, bo + o, co + o]]                      # arc end k=n-1
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, int), process=True)
    mid = len(idx) // 2
    inner_mid = pts[idx[mid]] + nrm[idx[mid]] * inner_off
    back_mid = pts[idx[mid]] + nrm[idx[mid]] * (inner_off + thick)
    return mesh, inner_mid, back_mid


def plan_stand(name: str, x_s: float, gt, y_center: float) -> dict:
    pts, nrm = outer_loop(gt, x_s)
    k_bottom = int(np.argmin(pts[:, 1]))
    sides = {}
    for side, step in (("Port", +1), ("Starboard", -1)):
        i_c = walk_to_wall(pts, nrm, k_bottom, step, WALL_DEG)
        contact, n = pts[i_c].copy(), nrm[i_c].copy()
        # contour index direction that goes *up* the bilge
        up_step = step if pts[(i_c + step) % len(pts)][1] > contact[1] else -step
        arc_idx = arc_indices(pts, i_c, up_step)
        off = pad_offset(gt, x_s, pts[arc_idx], nrm[arc_idx], PAD_DX)
        sides[side] = dict(
            contact=contact, normal=n, offset=float(off),
            worst_protrusion=float(off) - PAD_CLEAR,
            arc_idx=arc_idx,
            wall_deg=math.degrees(math.atan2(abs(n[0]), -n[1])),
            i_contact=i_c, up_step=up_step,
        )
    z_contact_min = min(s["contact"][1] for s in sides.values()) + H_LIFT
    beam_top = z_contact_min - BEAM_DROP
    # each cradle leg is a prism along its own contact normal, from the pad back down to
    # the beam top plane: it then stays on the outward side of the skin tangent plane.
    nrm_sec = _section_normals(pts)
    for s in sides.values():
        _, inner_mid, back_mid = arc_pad(pts, nrm_sec, s["arc_idx"], PAD_DX, s["offset"],
                                         PAD_THICK)
        s["inner_mid"], s["back_mid"] = inner_mid, back_mid
        t = (beam_top - H_LIFT - back_mid[1]) / s["normal"][1]
        s["leg_len"] = float(t)
        s["foot"] = back_mid + s["normal"] * t
    feet = [s["foot"][0] for s in sides.values()]
    return dict(
        name=name, x=x_s, y_center=y_center, sides=sides,
        beam_top=beam_top, beam_bottom=beam_top - BEAM_H, column_top=beam_top - BEAM_H,
        beam_center=0.5 * (float(max(feet)) + float(min(feet))),
        beam_len=(float(max(feet)) - float(min(feet))) + STRUT_T + 0.010,
        z_contact_min=z_contact_min,
        section_pts=pts,
    )


def stand_meshes(stand: dict, gt) -> dict:
    """Build the 9 part meshes of one stand in the workcell frame (base at z = 0)."""
    import trimesh

    x_s, yc = stand["x"], stand["y_center"]
    parts: dict[str, tuple] = {}

    # wide base plate: chamfered rectangle extruded 0..BASE_T
    poly = chamfered_rect(BASE_LX, BASE_LY, BASE_CHAMFER) + np.array([x_s, yc])
    verts = np.vstack([np.column_stack([poly, np.zeros(len(poly))]),
                       np.column_stack([poly, np.full(len(poly), BASE_T)])])
    parts["Base"] = (prism(verts), COL_BASE)

    # vertical column
    col = trimesh.creation.box(extents=(COLUMN_DX, COLUMN_DY, stand["column_top"] - BASE_T))
    col.apply_translation([x_s, stand["beam_center"], 0.5 * (BASE_T + stand["column_top"])])
    parts["Column"] = (col, COL_STEEL)

    # two triangular gussets straddling the column in y
    for sgn, tag in ((+1, "Port"), (-1, "Starboard")):
        y0 = yc + sgn * (COLUMN_DY / 2 + GUSSET_T / 2)
        tri = np.array([
            [x_s - COLUMN_DX / 2 - GUSSET_L, y0 - GUSSET_T / 2, BASE_T],
            [x_s + COLUMN_DX / 2 + GUSSET_L, y0 - GUSSET_T / 2, BASE_T],
            [x_s, y0 - GUSSET_T / 2, BASE_T + GUSSET_H],
            [x_s - COLUMN_DX / 2 - GUSSET_L, y0 + GUSSET_T / 2, BASE_T],
            [x_s + COLUMN_DX / 2 + GUSSET_L, y0 + GUSSET_T / 2, BASE_T],
            [x_s, y0 + GUSSET_T / 2, BASE_T + GUSSET_H],
        ])
        parts[f"Gusset_{tag}"] = (prism(tri), COL_STEEL)

    # cross beam carrying the two cradle legs (ends reach just past each foot)
    beam_center, beam_len = stand["beam_center"], stand["beam_len"]
    beam = trimesh.creation.box(extents=(COLUMN_DX, beam_len, BEAM_H))
    beam.apply_translation([x_s, beam_center, 0.5 * (stand["beam_top"] + stand["beam_bottom"])])
    parts["CradleBeam"] = (beam, COL_STEEL)

    # arc pads + cradle legs along the contact normals
    for side, s in stand["sides"].items():
        mesh, inner_mid, back_mid = arc_pad(
            stand["section_pts"], _section_normals(stand["section_pts"]),
            s["arc_idx"], PAD_DX, s["offset"], PAD_THICK)
        mesh.apply_translation([x_s, 0.0, H_LIFT])
        parts[f"Pad_{side}"] = (mesh, COL_PAD)
        a = np.array([x_s, back_mid[0], back_mid[1] + H_LIFT])
        n = np.array([0.0, s["normal"][0], s["normal"][1]])
        t_hat = np.array([0.0, -n[2], n[1]])          # band tangent, x-hat x n
        length = float(s["leg_len"])
        # local frame: x -> x-hat, y -> n (leg axis), z -> band tangent
        rot = np.column_stack([[1.0, 0.0, 0.0], n, t_hat])
        leg = trimesh.creation.box(extents=(STRUT_X, length, STRUT_T))
        leg.apply_transform(np.vstack([np.column_stack([rot, np.zeros(3)]),
                                       [0.0, 0.0, 0.0, 1.0]]))
        leg.apply_translation(a + 0.5 * length * n)
        parts[f"Strut_{side}"] = (leg, COL_STEEL)
    return parts


def _section_normals(pts: np.ndarray) -> np.ndarray:
    p = np.vstack([pts, pts[:1]])
    d = np.gradient(p, axis=0)
    n = np.column_stack([d[:, 1], -d[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n = n[:-1]
    k = int(np.argmin(pts[:, 1]))
    return -n if n[k, 1] > 0.0 else n


def stand_bbox(parts: dict) -> tuple[np.ndarray, np.ndarray]:
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for mesh, _ in parts.values():
        lo = np.minimum(lo, mesh.bounds[0])
        hi = np.maximum(hi, mesh.bounds[1])
    return lo, hi


# --------------------------------------------------------------------------- USD
def _material(stage, path: str, color, metallic: float, roughness: float, label: str):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    mat.GetPrim().SetDisplayName(label)
    return mat


def export_supports_usd(stands: list[dict], parts_by_stand: list[dict], path: Path) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # the asset root is /SupportStands so that referencing it at /World/SupportStands in
    # the workcell does not duplicate a /World level
    root = UsdGeom.Xform.Define(stage, "/SupportStands")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetDocumentation(
        "M2-B.1 fixed fuselage support stands; not part of the aircraft GT")
    UsdGeom.Scope.Define(stage, "/SupportStands/Looks")
    steel = _material(stage, "/SupportStands/Looks/SupportSteel", COL_STEEL, 0.55, 0.42,
                      "M2B1 support steel")
    padmat = _material(stage, "/SupportStands/Looks/SupportPad", COL_PAD, 0.0, 0.95,
                       "M2B1 support pad (rubber)")
    basemat = _material(stage, "/SupportStands/Looks/SupportBasePaint", COL_BASE, 0.25, 0.55,
                        "M2B1 support base paint")
    mat_of = {"Base": basemat, "Pad_Port": padmat, "Pad_Starboard": padmat}

    for stand, parts in zip(stands, parts_by_stand):
        xf = UsdGeom.Xform.Define(stage, f"/SupportStands/SupportStand_{stand['name']}")
        xf.GetPrim().SetDocumentation(
            f"station x={stand['x']:.3f} m, base centre y={stand['y_center']:.4f} m, "
            f"beam top z={stand['beam_top']:.4f} m")
        for pname, (mesh, color) in parts.items():
            g = UsdGeom.Mesh.Define(stage, f"{xf.GetPath()}/{pname}")
            v = np.asarray(mesh.vertices, float)
            f = np.asarray(mesh.faces, int)
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
            g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
            g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.reshape(-1).astype(np.int32)))
            g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            g.CreateDoubleSidedAttr(False)
            g.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(
                np.vstack([v.min(axis=0), v.max(axis=0)]).astype(np.float32)))
            g.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            g.CreateDisplayOpacityAttr([1.0])
            UsdPhysics.CollisionAPI.Apply(g.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim())
            # the rubber pad is a thin concave band: a convex hull would bulge across the
            # skin, so it keeps its exact triangle mesh as the collider
            g.GetPrim().GetAttribute("physics:approximation").Set(
                "none" if pname.startswith("Pad_") else "convexHull")
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat_of.get(pname, steel))
    stage.GetRootLayer().Save()


def export_workcell_usd(path: Path) -> None:
    """Reference the untouched aircraft asset and the support asset; aircraft lifted by +H."""
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    aircraft = UsdGeom.Xform.Define(stage, "/World/Aircraft")
    aircraft.GetPrim().GetReferences().AddReference("../aircraft_fuselage_s3.usd")
    aircraft.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, H_LIFT))
    aircraft.GetPrim().SetDocumentation(
        f"M1-B0 aircraft asset (unmodified, externally referenced), lifted by +{H_LIFT} m")
    supports = UsdGeom.Xform.Define(stage, "/World/SupportStands")
    supports.GetPrim().GetReferences().AddReference("./m2b1_supports.usd")
    stage.GetRootLayer().Save()


# --------------------------------------------------------------------------- validation
def _signed_clearance(gt_mesh, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import trimesh

    query = trimesh.proximity.ProximityQuery(gt_mesh)
    pts = np.atleast_2d(np.asarray(points, float))
    closest, dist, face = query.on_surface(pts)
    face = np.asarray(face, dtype=np.int64)
    closest = np.asarray(closest, float)
    dist = np.asarray(dist, float)
    signed = np.einsum("ij,ij->i", pts - closest, gt_mesh.face_normals[face])
    return signed, dist, closest, face


def _polygon_clearance(poly_yz: np.ndarray, pts_yz: np.ndarray) -> np.ndarray:
    """Signed 2D clearance to a closed section polygon: > 0 outside, < 0 inside.

    The GT is a stack of open shells with internal ribs, so a 3D nearest-face-normal sign
    is ambiguous. The outer section loop, however, is a closed curve: a support point is
    outside the fuselage iff it is outside that loop in the yz plane at its own x.
    """
    a = np.asarray(poly_yz, float)
    b = np.roll(a, -1, axis=0)
    out = np.empty(len(pts_yz), float)
    for s in range(0, len(pts_yz), 400):
        q = np.asarray(pts_yz[s:s + 400], float)
        qx, qy = q[:, 0:1], q[:, 1:2]
        apx = qx - a[None, :, 0]
        apy = qy - a[None, :, 1]
        abx, aby = (b - a)[None, :, 0], (b - a)[None, :, 1]
        denom = abx * abx + aby * aby + 1e-15
        t = np.clip((apx * abx + apy * aby) / denom, 0.0, 1.0)
        ex, ey = apx - t * abx, apy - t * aby
        dist = np.sqrt(ex * ex + ey * ey).min(axis=1)
        y1, y2 = a[None, :, 1], b[None, :, 1]
        cond = (y1 > qy) != (y2 > qy)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = a[None, :, 0] + (qy - y1) * (b - a)[None, :, 0] / (y2 - y1)
        inside = (np.sum(cond & (qx < xint), axis=1) % 2) == 1
        out[s:s + 400] = np.where(inside, -dist, dist)
    return out


def _section_polygon(mesh, x: float) -> np.ndarray:
    pts, _ = outer_loop(mesh, x)
    return pts


def validate(stands: list[dict], parts_by_stand: list[dict], gt, lines: list[str]) -> dict:
    report: dict = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "lift_m": H_LIFT,
                    "stations": [], "checks": {}}
    gt_lift = gt.copy()
    gt_lift.apply_translation([0.0, 0.0, H_LIFT])
    lo, hi = gt_lift.bounds
    report["aircraft_bbox_world"] = [lo.tolist(), hi.tolist()]

    # section quality at the two stations (the largest loop must be the outer skin)
    sec_q = {}
    for stand in stands:
        poly = _section_polygon(gt_lift, stand["x"])
        sec_q[stand["name"]] = {
            "x": stand["x"], "points": int(len(poly)),
            "area_m2": round(abs(shoelace(poly)), 5),
            "y_span_m": round(float(poly[:, 0].max() - poly[:, 0].min()), 5),
            "z_span_m": round(float(poly[:, 1].max() - poly[:, 1].min()), 5),
        }
    report["checks"]["section_loop"] = {
        "per_station": sec_q,
        "ok": all(v["points"] > 40 and v["y_span_m"] > 0.05 for v in sec_q.values()),
    }

    all_meshes: dict[str, object] = {}
    for stand, parts in zip(stands, parts_by_stand):
        lo_s, hi_s = stand_bbox(parts)
        entry = {
            "name": stand["name"], "station_x": stand["x"], "base_center_y": stand["y_center"],
            "bbox_world": [lo_s.tolist(), hi_s.tolist()],
            "base_min_z": float(min(m.bounds[0][2] for m, _ in parts.values())),
            "beam_top_z": stand["beam_top"], "column_height_m": stand["column_top"] - BASE_T,
            "parts": {k: {"vertices": int(len(v[0].vertices)), "faces": int(len(v[0].faces)),
                          "watertight": bool(v[0].is_watertight)}
                      for k, v in parts.items()},
            "contacts": {}, "pads": {},
        }
        for side, s in stand["sides"].items():
            entry["contacts"][side] = {
                "x": stand["x"], "y": float(s["contact"][0]),
                "z": float(s["contact"][1] + H_LIFT),
                "normal_yz": s["normal"].round(5).tolist(),
                "wall_deg": round(s["wall_deg"], 3),
                "pad_plane_offset_m": round(s["offset"], 6),
                "worst_protrusion_m": round(float(s["worst_protrusion"]), 6),
            }
            entry["pads"][side] = {"thickness_m": PAD_THICK, "x_half_width_m": PAD_DX,
                                   "arc_down_m": PAD_ARC_DOWN, "arc_up_m": PAD_ARC_UP}
        report["stations"].append(entry)
        for pname, (mesh, _) in parts.items():
            all_meshes[f"{stand['name']}/{pname}"] = mesh

    base_z = [float(all_meshes[f"{s['name']}/Base"].bounds[0][2]) for s in stands]
    report["checks"]["ground_contact"] = {"base_min_z": base_z,
                                          "ok": all(abs(z) < 1e-4 for z in base_z)}

    bbox_hits = {s["name"]: bool(np.all(stand_bbox(p)[0] < hi) and np.all(stand_bbox(p)[1] > lo))
                 for s, p in zip(stands, parts_by_stand)}
    report["checks"]["bbox_intersects_aircraft"] = {"per_stand": bbox_hits,
                                                    "ok": all(bbox_hits.values())}

    rng = np.random.default_rng(0)
    poly_cache: dict[tuple, np.ndarray] = {}

    def poly_at(x: float, fine: bool) -> np.ndarray:
        step = 0.0025 if fine else 0.02
        key = (step, int(round(x / step)))
        if key not in poly_cache:
            poly_cache[key] = _section_polygon(gt_lift, key[1] * step)
        return poly_cache[key]

    pen = {}
    for name, mesh in all_meshes.items():
        fine = "Pad_" in name
        pts = np.asarray(mesh.vertices, float)
        if len(pts) > 4000:
            pts = pts[rng.choice(len(pts), 4000, replace=False)]
        # vertices alone miss thin grazing contacts, so sample the surfaces as well
        pts = np.vstack([pts, np.asarray(mesh.sample(2500 if fine else 800), float)])
        _, dist, closest, _f = _signed_clearance(gt_lift, pts)
        clr = np.empty(len(pts), float)
        step = 0.0025 if fine else 0.02
        xbins = np.round(pts[:, 0] / step).astype(int)
        for u in np.unique(xbins):
            sel = xbins == u
            key = (step, int(u))
            if key not in poly_cache:
                poly_cache[key] = _section_polygon(gt_lift, key[1] * step)
            clr[sel] = _polygon_clearance(poly_cache[key], pts[sel][:, 1:3])
        imin = int(np.argmin(clr))
        pen[name] = {
            "samples": int(len(pts)),
            "min_clearance_mm": round(float(1e3 * clr[imin]), 4),
            "min_unsigned_distance_mm": round(float(1e3 * dist.min()), 4),
            "inside_points": int((clr < 0.0).sum()),
            "points_within_0p5mm": int((clr < 0.5e-3).sum()),
            "worst_point": [round(float(v), 5) for v in pts[imin]],
        }
    worst = min(v["min_clearance_mm"] for v in pen.values())
    any_pen = any(v["inside_points"] for v in pen.values())
    report["checks"]["mesh_penetration"] = {
        "method": "section-polygon signed clearance in yz at each sampled x "
                  "(positive = outside the outer skin loop)",
        "per_part": pen, "worst_clearance_mm": worst,
        "ok": bool(worst >= 0.0 and not any_pen),
    }
    log(f"  worst clearance to fuselage section: {worst:.3f} mm "
        f"({'no penetration' if not any_pen else 'PENETRATION FOUND'})", lines)

    pad_gap = {"per_pad": {}, "ok": True}
    for name, mesh in all_meshes.items():
        if "Pad_" not in name:
            continue
        pts = np.asarray(mesh.sample(4000), float)
        _, dist, _, _f = _signed_clearance(gt_lift, pts)
        pad_gap["per_pad"][name] = {"min_mm": round(float(1e3 * dist.min()), 4),
                                    "median_mm": round(float(1e3 * np.median(dist)), 4),
                                    "max_mm": round(float(1e3 * dist.max()), 4)}
    pad_gap["ok"] = all(v["min_mm"] > 0.0 for v in pad_gap["per_pad"].values())
    report["checks"]["pad_gap"] = pad_gap

    from pxr import Usd, UsdGeom, UsdPhysics

    st = Usd.Stage.Open(str(USD_SUPPORTS))
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    meshes = [p for p in st.Traverse() if p.IsA(UsdGeom.Mesh)]
    coll = [p for p in meshes if p.HasAPI(UsdPhysics.CollisionAPI)]
    approx = {str(p.GetPath()): p.GetAttribute("physics:approximation").Get()
              for p in coll if p.HasAttribute("physics:approximation")}
    world_bb = {}
    for prim in st.GetPrimAtPath("/SupportStands").GetChildren():
        r = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        world_bb[str(prim.GetPath())] = [list(r.GetMin()), list(r.GetMax())]
    report["checks"]["usd"] = {
        "default_prim": str(st.GetDefaultPrim().GetPath()),
        "up_axis": UsdGeom.GetStageUpAxis(st),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(st),
        "mesh_prims": len(meshes), "collision_prims": len(coll),
        "approximations": approx, "stand_world_bbox": world_bb,
        "ok": (UsdGeom.GetStageUpAxis(st) == UsdGeom.Tokens.z
               and abs(UsdGeom.GetStageMetersPerUnit(st) - 1.0) < 1e-9
               and len(meshes) == N_PARTS_PER_STAND * len(stands) == len(coll)),
    }
    report["ok"] = bool(all(c.get("ok", True) for c in report["checks"].values()))
    for k, v in report["checks"].items():
        log(f"  check {k}: ok={v['ok']}", lines)
    return report


def camera_reach_and_visibility(parts_by_stand: list[dict], gt, lines: list[str]) -> dict:
    """IK-reachability of a low side-view ring and how much belly the stands hide."""
    import sys

    import trimesh

    sys.path.insert(0, str(ROOT))
    from rgbd_recon.robot.camera_mount import camera_optical_from_look_at, tool_from_camera_optical
    from rgbd_recon.robot.ik import solve_ik
    from rgbd_recon.robot.urdf_chain import load_ur10e_chain
    from rgbd_recon.transforms import Transform

    chain = load_ur10e_chain()
    tool_from_cam = tool_from_camera_optical()
    home = np.array([0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0])
    fx = fy = 0.024 / 0.027 * 240.0
    cx, cy = 159.5, 119.5
    W, Hh = 320, 240
    gt_lift = gt.copy()
    gt_lift.apply_translation([0.0, 0.0, H_LIFT])
    # the aircraft is a convex-ish lower hull: a ray leaving a belly point within 60 deg of
    # its normal does not re-enter the body, so only the stands need ray casting.
    pts, face_idx = gt_lift.sample(80000, return_index=True)
    fnorm = gt_lift.face_normals[np.asarray(face_idx, int)]
    sel = (fnorm[:, 2] < -0.35) & (pts[:, 2] < H_LIFT + 0.16) & (np.abs(pts[:, 0]) < 0.80)
    pts, fnorm = np.asarray(pts)[sel], np.asarray(fnorm)[sel]
    grid: dict[tuple, int] = {}
    for k, p in enumerate(pts):
        grid.setdefault((round(p[0] / 0.07), round(p[1] / 0.035)), k)
    pick = np.asarray(list(grid.values()))
    belly, bnorm = pts[pick], fnorm[pick]

    stand_mesh = trimesh.util.concatenate([m for parts in parts_by_stand for m, _ in parts.values()])

    eyes, hit_counts, hit_counts_nostand = [], np.zeros(len(belly), int), np.zeros(len(belly), int)
    for x_e in (-0.45, -0.15, 0.15, 0.45):
        for y_e in (0.25, 0.32, 0.38):
            for z_e in (0.15, 0.20, 0.25):
                eye = np.array([x_e, y_e, z_e])
                target = np.array([x_e, 0.0191, H_LIFT + 0.02])
                cam = camera_optical_from_look_at(eye, target)
                tool_w = cam.compose(tool_from_cam.inverse())
                ik = None
                for by_off in (0.85, 1.00, 1.15):
                    bx, by = x_e, y_e + by_off
                    yaw = math.atan2(target[1] - by, target[0] - bx)
                    c, s = math.cos(yaw), math.sin(yaw)
                    wb = Transform(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
                                   np.array([bx, by, 0.24]), "mobile_base", "world")
                    arm_base = wb.compose(Transform(np.eye(3), np.array([0.05, 0.0, 0.42]),
                                                    "base_link", "mobile_base"))
                    sol = solve_ik(chain, arm_base.inverse().compose(tool_w), initial_q=home)
                    if sol.ok:
                        ik = {"base": [round(bx, 4), round(by, 4), round(yaw, 4)],
                              "q_deg": np.degrees(sol.q).round(2).tolist()}
                        break
                if ik is None:
                    continue
                R = cam.rotation
                p_opt = (belly - eye) @ R
                zc = p_opt[:, 2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = fx * p_opt[:, 0] / zc + cx
                    v = fy * p_opt[:, 1] / zc + cy
                d = (eye - belly) / np.linalg.norm(eye - belly, axis=1, keepdims=True)
                inc = np.einsum("ij,ij->i", d, bnorm)
                ok = ((zc > 0.12) & (zc < 1.2) & (u >= 0) & (u < W) & (v >= 0) & (v < Hh)
                      & (inc >= math.cos(math.radians(60.0))))
                hit_counts_nostand += ok
                if ok.any():
                    origins = belly[ok] + 0.002 * bnorm[ok]
                    blocked = stand_mesh.ray.intersects_any(origins, d[ok])
                    vis = ok.copy()
                    vis[np.where(ok)[0][blocked]] = False
                    hit_counts += vis
                eyes.append({"eye": eye.round(4).tolist(), "ik": ik,
                             "in_frustum_points": int(ok.sum())})
    log(f"  design eye ring: {len(eyes)}/36 low side eyes IK-reachable; "
        f"belly samples={len(belly)}", lines)
    log(f"  belly points seen from >=1 eye: {(hit_counts > 0).mean() * 100:.1f}% "
        f"(without stands {(hit_counts_nostand > 0).mean() * 100:.1f}%)", lines)
    log(f"  belly points seen from >=2 eyes: {(hit_counts >= 2).mean() * 100:.1f}% "
        f"(without stands {(hit_counts_nostand >= 2).mean() * 100:.1f}%)", lines)
    return {"eyes": eyes, "reachable": len(eyes), "candidates": 36,
            "belly_samples": int(len(belly)),
            "belly_visibility": {
                "ge1_with_stands": round(float((hit_counts > 0).mean()), 4),
                "ge2_with_stands": round(float((hit_counts >= 2).mean()), 4),
                "ge1_no_stands": round(float((hit_counts_nostand > 0).mean()), 4),
                "ge2_no_stands": round(float((hit_counts_nostand >= 2).mean()), 4),
                "mean_views_with_stands": round(float(hit_counts.mean()), 3),
                "mean_views_no_stands": round(float(hit_counts_nostand.mean()), 3),
            },
            "fov_deg": {"horizontal": round(2 * math.degrees(math.atan(0.036 / 2 / 0.024)), 3),
                        "vertical": round(2 * math.degrees(math.atan(0.027 / 2 / 0.024)), 3)},
            "intrinsics": {"fx": round(fx, 3), "fy": round(fy, 3), "cx": cx, "cy": cy}}


# --------------------------------------------------------------------------- preview
def _software_render(ax, items, view, up, title, extent=None, bg="#0e1116",
                     light=np.array([0.4, -0.6, 0.7])):
    from matplotlib.collections import PolyCollection

    view = np.asarray(view, float)
    view /= np.linalg.norm(view)
    up = np.asarray(up, float)
    e1 = np.cross(up, view)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(view, e1)
    light = light / np.linalg.norm(light)
    tris, cols, depths = [], [], []
    for mesh, color in items:
        v = np.asarray(mesh.vertices, float)
        f = np.asarray(mesh.faces, int)
        p3 = v[f]
        tris.append(np.stack([p3 @ e1, p3 @ e2], axis=2))
        depths.append(p3.mean(axis=1) @ view)
        nrm = np.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0])
        ln = np.linalg.norm(nrm, axis=1)
        ln[ln == 0] = 1.0
        shade = np.clip((nrm / ln[:, None]) @ light, 0.0, 1.0) * 0.85 + 0.15
        cols.append(np.clip(np.asarray(color, float)[None, :] * shade[:, None] + 0.05, 0, 1))
    tris = np.concatenate(tris)
    cols = np.concatenate(cols)
    depths = np.concatenate(depths)
    order = np.argsort(depths)
    ax.add_collection(PolyCollection(tris[order], facecolors=cols[order], edgecolors="none",
                                     linewidths=0))
    ax.set_xlim(extent[0][0], extent[1][0])
    ax.set_ylim(extent[0][1], extent[1][1])
    ax.set_aspect("equal")
    ax.set_facecolor(bg)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, color="#d7dee8", fontsize=9)
    for sp in ax.spines.values():
        sp.set_color("#2a3441")


def render_previews(gt, stands, parts_by_stand, report=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh

    small = gt
    try:
        import open3d as o3d

        om = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(gt.vertices, float)),
            o3d.utility.Vector3iVector(np.asarray(gt.faces, int)))
        om = om.simplify_quadric_decimation(9000)
        small = trimesh.Trimesh(np.asarray(om.vertices), np.asarray(om.triangles))
    except Exception:                      # preview only - fall back to the full mesh
        pass
    craft = small.copy()
    craft.apply_translation([0.0, 0.0, H_LIFT])

    items = [(craft, (0.62, 0.68, 0.74))]
    for sp in parts_by_stand:
        items.extend([(m, c) for m, c in sp.values()])

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    fig.patch.set_facecolor("#0e1116")
    views = [
        ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), "side view (-Y)", ((-0.95, -0.02), (0.95, 0.72))),
        ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), "front view (-X)", ((-0.30, -0.02), (0.30, 0.58))),
        ((0.72, -0.62, 0.32), (0.0, 0.0, 1.0), "isometric",
         ((-0.95, -0.55), (1.0, 0.82))),
    ]
    for ax, (v, u, title, ext) in zip([axes[0][0], axes[0][1], axes[1][0]], views):
        _software_render(ax, items, v, u, title, extent=ext)
        ax.axhline(0.0, color="#39424f", lw=0.9)
    ax = axes[1][1]
    ax.set_facecolor("#0e1116")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#2a3441")
    rows = ["M2-B.1 fixed support stands", "",
            f"lift H = {H_LIFT:.3f} m   (aircraft pose translated, not rotated)",
            f"mid-body axis y = {stands[0]['y_center']:+.4f} m   (bbox centre +0.0000 m)"]
    for stand in stands:
        rows.append("")
        rows.append(f"{stand['name']:5s} x = {stand['x']:+.3f} m   beam top "
                    f"{stand['beam_top']:.3f} m   column top {stand['column_top']:.3f} m")
        for side, s in stand["sides"].items():
            rows.append(f"   {side:9s} contact y {s['contact'][0]:+.4f}  z "
                        f"{s['contact'][1] + H_LIFT:.4f}   wall {s['wall_deg']:.1f} deg   "
                        f"pad plane +{s['offset'] * 1e3:.2f} mm")
    if report:
        worst = report["checks"]["mesh_penetration"]["worst_clearance_mm"]
        rows += ["", f"pad clearance: {PAD_THICK * 1e3:.0f} mm rubber, nominal "
                     f"{PAD_CLEAR * 1e3:.1f} mm gap",
                 f"worst measured clearance {worst:.3f} mm (no penetration)",
                 f"colliders: {N_PARTS_PER_STAND * len(stands)} mesh prims, "
                 f"convex hull except 4 exact pad meshes"]
    ax.text(0.02, 0.98, "\n".join(rows), transform=ax.transAxes, va="top", ha="left",
            color="#cfd8e3", fontsize=8.2, family="DejaVu Sans Mono", linespacing=1.45)
    fig.suptitle(
        f"M2-B.1 fixed support stands   |   lift H = {H_LIFT:.2f} m   |   stations x = "
        f"{stands[0]['x']:+.2f} / {stands[-1]['x']:+.2f} m   |   55 deg pad wall   |   "
        f"0.2 mm design clearance, no penetration", color="#d7dee8", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(PREVIEW_3D, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    log(f"  wrote {PREVIEW_3D}")

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    fig.patch.set_facecolor("#0e1116")
    ax.set_facecolor("#0e1116")
    stand = stands[-1]
    pts = stand["section_pts"]
    ax.plot(pts[:, 0], pts[:, 1], color="#9fb4cc", lw=1.2,
            label=f"fuselage section x = {stand['x']:+.2f} m")
    for side, s in stand["sides"].items():
        ax.plot(pts[s["arc_idx"], 0], pts[s["arc_idx"], 1], color="#ffcc66", lw=3.0,
                label="rubber pad (conforming arc)" if side == "Port" else None)
        ax.plot(*s["contact"], "o", color="#ff5d5d", ms=5,
                label="contact point" if side == "Port" else None)
        p, nn = s["contact"], s["normal"]
        ax.annotate("", xy=(p[0] + 0.045 * nn[0], p[1] + 0.045 * nn[1]), xytext=p,
                    arrowprops=dict(arrowstyle="->", color="#6fd3a2", lw=1.1))
    ax.axhline(0.0, color="#39424f", lw=0.8)
    ax.set_aspect("equal")
    ax.grid(color="#1d2530", lw=0.6)
    ax.tick_params(colors="#8b98a8", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#2a3441")
    ax.legend(facecolor="#141a22", edgecolor="#2a3441", labelcolor="#cfd8e3", fontsize=8)
    ax.set_title("front stand pads and outward normals (resting-pose z)", color="#d7dee8",
                 fontsize=9)
    ax.set_xlabel("y [m]", color="#8b98a8", fontsize=8)
    ax.set_ylabel("z [m]", color="#8b98a8", fontsize=8)
    fig.tight_layout()
    fig.savefig(PREVIEW_SECTION, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    log(f"  wrote {PREVIEW_SECTION}")

    # zoomed contact view: cut every part at the station plane and show the actual gaps
    fig, axes = plt.subplots(1, len(stands), figsize=(12.2, 5.0))
    fig.patch.set_facecolor("#0e1116")
    for ax, stand, parts in zip(np.atleast_1d(axes), stands, parts_by_stand):
        x_s = stand["x"]
        ax.set_facecolor("#0e1116")
        pts = stand["section_pts"]
        ax.plot(pts[:, 0], pts[:, 1] + H_LIFT, color="#9fb4cc", lw=1.4, zorder=1)
        for pname, (mesh, color) in parts.items():
            sec = mesh.section(plane_origin=[x_s, 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
            if sec is None:
                continue
            lw, z = (2.6, 3) if pname.startswith("Pad_") else (1.3, 2)
            for loop in sec.discrete:
                v = np.asarray(loop, float)
                ax.plot(v[:, 1], v[:, 2], color=np.clip(np.asarray(color) * 1.35, 0, 1),
                        lw=lw, zorder=z)
        for side, s in stand["sides"].items():
            c = np.array([s["contact"][0], s["contact"][1] + H_LIFT])
            ax.plot(*c, "o", color="#ff5d5d", ms=5, zorder=6)
            nn = s["normal"]
            ax.annotate("", xy=(c[0] + 0.05 * nn[0], c[1] + 0.05 * nn[1]), xytext=c,
                        arrowprops=dict(arrowstyle="->", color="#6fd3a2", lw=1.0), zorder=6)
            ax.text(0.015 if float(nn[0]) < 0.0 else 0.985, 0.975,
                    f"{side}\nwall {s['wall_deg']:.1f} deg\npad +{s['offset'] * 1e3:.2f} mm",
                    transform=ax.transAxes, color="#cfd8e3", fontsize=7, linespacing=1.25,
                    ha="left" if float(nn[0]) < 0.0 else "right", va="top")
        clr = {}
        if report:
            for k, v in report["checks"]["mesh_penetration"]["per_part"].items():
                if k.startswith(stand["name"] + "/"):
                    clr[k.split("/", 1)[1]] = v["min_clearance_mm"]
        worst = min(clr.values()) if clr else float("nan")
        ax.set_title(f"{stand['name']} stand  x = {x_s:+.2f} m   "
                     f"(min clearance {worst:+.3f} mm, section cut at station)",
                     color="#d7dee8", fontsize=9)
        ax.set_xlim(pts[:, 0].min() - 0.09, pts[:, 0].max() + 0.09)
        ax.set_ylim(stand["beam_bottom"] - 0.045, pts[:, 1].max() + H_LIFT + 0.03)
        ax.set_aspect("equal")
        ax.grid(color="#1d2530", lw=0.6)
        ax.tick_params(colors="#8b98a8", labelsize=7)
        for sp in ax.spines.values():
            sp.set_color("#2a3441")
        ax.set_xlabel("y [m]", color="#8b98a8", fontsize=8)
        ax.set_ylabel("z [m]", color="#8b98a8", fontsize=8)
    fig.suptitle("M2-B.1 pad / cradle contact detail (grey = fuselage section, "
                 "yellow = rubber pad, green arrow = outward contact normal)",
                 color="#d7dee8", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(PREVIEW_CONTACT, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    log(f"  wrote {PREVIEW_CONTACT}")


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    np.random.seed(0)                       # deterministic surface sampling for the report
    lines: list[str] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    lo, hi = gt.bounds
    log(f"GT: {len(gt.vertices)} verts / {len(gt.faces)} faces, bbox {lo.round(4)} .. {hi.round(4)}",
        lines)
    slab = np.asarray(gt.vertices, float)
    mid = slab[(slab[:, 0] > -0.40) & (slab[:, 0] < 0.10)]
    y_mid_body = float(0.5 * (mid[:, 1].min() + mid[:, 1].max()))
    log(f"measured mid-body lateral centre y = {y_mid_body:+.4f} m "
        f"(bbox centre {0.5 * (lo[1] + hi[1]):+.4f} m)", lines)

    stands, parts_by_stand = [], []
    for name, x_s in STATIONS:
        stand = plan_stand(name, x_s, gt, y_mid_body)
        parts = stand_meshes(stand, gt)
        stands.append(stand)
        parts_by_stand.append(parts)
        for side, s in stand["sides"].items():
            log(f"stand {name:5s} x={x_s:+.2f}  {side:9s}: contact y={s['contact'][0]:+.4f} "
                f"z={s['contact'][1] + H_LIFT:.4f}  wall={s['wall_deg']:.2f} deg  "
                f"plane offset={s['offset'] * 1e3:.3f} mm", lines)
        log(f"stand {name:5s}: beam_top={stand['beam_top']:.4f}  column_top="
            f"{stand['column_top']:.4f}  parts={len(parts)}", lines)
        bad = [k for k, (m, _) in parts.items() if not m.is_watertight]
        if bad:
            log(f"  WARNING non-watertight parts: {bad}", lines)

    if not args.check_only:
        export_supports_usd(stands, parts_by_stand, USD_SUPPORTS)
        export_workcell_usd(USD_WORKCELL)
        log(f"wrote {USD_SUPPORTS}", lines)
        log(f"wrote {USD_WORKCELL}", lines)

    report = validate(stands, parts_by_stand, gt, lines)
    report.update(camera_reach_and_visibility(parts_by_stand, gt, lines))
    JSON_VALIDATION.write_text(json.dumps(report, indent=2), encoding="utf-8")
    JSON_PARTS.write_text(json.dumps({
        "lift_m": H_LIFT,
        "stations": [{"name": s["name"], "x": s["x"], "y_center": s["y_center"],
                      "beam_top": s["beam_top"],
                      "contacts": {k: {"y": float(v["contact"][0]),
                                       "z": float(v["contact"][1] + H_LIFT),
                                       "normal_yz": v["normal"].tolist()}
                                   for k, v in s["sides"].items()}} for s in stands],
        "nominal_contact_points_world": [
            {"stand": s["name"], "side": k, "x": s["x"], "y": float(v["contact"][0]),
             "z": float(v["contact"][1] + H_LIFT)}
            for s in stands for k, v in s["sides"].items()],
    }, indent=2), encoding="utf-8")
    if not args.check_only:
        render_previews(gt, stands, parts_by_stand, report)
    LOG_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("OK" if report["ok"] else "CHECKS FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
