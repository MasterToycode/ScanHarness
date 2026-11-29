#!/usr/bin/env python
r"""Audit the supplied Eclipson fuselage STLs without modifying them.

Run with the Isaac Sim Python interpreter (trimesh is installed there):

    & D:\isaac\sim62\Scripts\python.exe scripts\audit_aircraft_stl.py

The script writes ``assets/aircraft_fuselage/processed/mesh_validation.json``.
STL stores no unit metadata, so the script reports raw coordinates and a
separately justified millimetre interpretation; it never silently scales.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import trimesh


ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "aircraft_fuselage" / "source" / "eclipson_model_z"
OUT = ROOT / "assets" / "aircraft_fuselage" / "processed" / "mesh_validation.json"

# All six supplied files. Fus1 and Fus1_intake are alternative nose variants.
PARTS = ["Fus1.stl", "Fus1_intake.stl", "Fus2.stl", "Fus3.stl", "Fus4.stl", "Fus5.stl"]

# Candidate assembly inferred from occupied intervals and verified at joints.
# Rear section (Fus3/Fus4) is rotated 180 degrees around the Y axis.
REAR_PARTS = {"Fus3.stl", "Fus4.stl"}
R_Y_180 = np.array(
    [[-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
)


def _round(value, ndigits=6):
    if isinstance(value, (np.floating, float)):
        if not math.isfinite(float(value)):
            return None
        return round(float(value), ndigits)
    return value


def _arr(values, ndigits=6):
    return [_round(v, ndigits) for v in np.asarray(values).reshape(-1)]


def _edge_stats(mesh: trimesh.Trimesh) -> dict:
    if len(mesh.edges_sorted) == 0:
        return {"unique_edges": 0, "boundary_edges": 0, "nonmanifold_edges": 0}
    edges = np.asarray(mesh.edges_sorted, dtype=np.int64)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "unique_edges": int(len(counts)),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
    }


def _duplicate_faces(mesh: trimesh.Trimesh) -> int:
    if len(mesh.faces) == 0:
        return 0
    keyed = np.sort(np.asarray(mesh.faces, dtype=np.int64), axis=1)
    _, counts = np.unique(keyed, axis=0, return_counts=True)
    return int(np.count_nonzero(counts > 1))


def _component_stats(mesh: trimesh.Trimesh) -> list[dict]:
    comps = sorted(mesh.split(only_watertight=False), key=lambda c: len(c.faces), reverse=True)
    out = []
    for i, comp in enumerate(comps[:20]):
        out.append(
            {
                "index": i,
                "vertices": int(len(comp.vertices)),
                "faces": int(len(comp.faces)),
                "watertight": bool(comp.is_watertight),
                "bounds_mm": _arr(comp.bounds),
            }
        )
    return out


def audit_part(path: pathlib.Path) -> dict:
    raw_bytes = path.read_bytes()
    header = raw_bytes[:80].split(b"\x00", 1)[0].decode("ascii", "replace").strip()
    raw = trimesh.load_mesh(path, process=False, validate=False)
    mesh = trimesh.load_mesh(path, process=True, validate=True)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)

    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    ends = {}
    for name, sel in (
        ("z_min", verts[:, 2] <= zmin + 0.8),
        ("z_max", verts[:, 2] >= zmax - 0.8),
    ):
        q = verts[sel]
        ends[name] = {
            "vertex_count": int(len(q)),
            "bbox_mm": _arr([q.min(axis=0), q.max(axis=0)]),
            "centroid_xy_mm": _arr(q[:, :2].mean(axis=0)),
        }

    return {
        "file": path.name,
        "bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "stl_header": header,
        "raw": {
            "vertices": int(len(raw.vertices)),
            "triangles": int(len(raw.faces)),
        },
        "merged": {
            "vertices": int(len(verts)),
            "faces": int(len(faces)),
            "bounds_mm": _arr([verts.min(axis=0), verts.max(axis=0)]),
            "extents_mm": _arr(verts.max(axis=0) - verts.min(axis=0)),
            "centroid_mm": _arr(verts.mean(axis=0)),
            "surface_area_mm2": _round(mesh.area),
            "volume_mm3": _round(mesh.volume),
            "watertight": bool(mesh.is_watertight),
            "winding_consistent": bool(mesh.is_winding_consistent),
            "euler_number": int(mesh.euler_number),
            "body_count": int(mesh.body_count),
            "connected_components": _component_stats(mesh),
            **_edge_stats(mesh),
            "duplicate_faces": _duplicate_faces(mesh),
            "degenerate_faces": int(np.count_nonzero(areas < 1e-10)),
            "face_normals": {
                "count": int(len(normals)),
                "finite": bool(np.isfinite(normals).all()),
                "unit_length_max_error": _round(np.max(np.abs(lengths - 1.0))),
                "zero_area_faces": int(np.count_nonzero(lengths == 0.0)),
            },
        },
        "end_sections": ends,
    }


def candidate_assembly(parts: dict[str, trimesh.Trimesh]) -> dict:
    transforms = {}
    placed = {}
    for name in PARTS:
        mesh = parts[name].copy()
        matrix = np.eye(4)
        if name in REAR_PARTS:
            matrix = R_Y_180.copy()
            mesh.apply_transform(matrix)
        transforms[name] = _arr(matrix.reshape(-1), 9)
        placed[name] = mesh

    def bounds(names):
        v = np.vstack([np.asarray(placed[n].vertices) for n in names])
        return v.min(axis=0), v.max(axis=0)

    # Geometry-only joint checks: both sides' surface samples near each joint.
    joints = []
    pairs = [("Fus1.stl", "Fus2.stl", 353.0), ("Fus2.stl", "Fus3.stl", 500.5),
             ("Fus3.stl", "Fus4.stl", 660.5), ("Fus4.stl", "Fus5.stl", 802.5)]
    for a, b, z in pairs:
        va, vb = np.asarray(placed[a].vertices), np.asarray(placed[b].vertices)
        qa, qb = va[np.abs(va[:, 2] - z) <= 1.0], vb[np.abs(vb[:, 2] - z) <= 1.0]
        joints.append({
            "a": a, "b": b, "z_mm": z,
            "a_near_vertices": int(len(qa)), "b_near_vertices": int(len(qb)),
        })

    active = ["Fus1.stl", "Fus2.stl", "Fus3.stl", "Fus4.stl", "Fus5.stl"]
    lo, hi = bounds(active)
    return {
        "convention": "raw STL coordinates in millimetres; +Z is the fuselage long axis",
        "transforms_4x4_row_major": transforms,
        "active_parts": active,
        "alternative_parts": ["Fus1_intake.stl"],
        "assembled_extents_mm": _arr(hi - lo),
        "assembled_bounds_mm": _arr([lo, hi]),
        "joint_probes": joints,
        "unit_evidence": {
            "raw_units_are": "millimetres",
            "reason": (
                "assembled fuselage is 706.94 raw units nose-to-tail; the published "
                "Eclipson Z wingspan is 1100 mm. Interpreting raw units as mm gives a "
                "707 mm fuselage (0.64 x wingspan); cm would be 7.07 m and m 707 m."
            ),
            "source_wingspan_mm": 1100,
            "assembled_length_mm": 706.941,
        },
    }


def main() -> int:
    missing = [n for n in PARTS if not (SOURCE / n).exists()]
    if missing:
        print(f"missing source files: {missing}", file=sys.stderr)
        return 2

    parts = {}
    records = {}
    for name in PARTS:
        parts[name] = trimesh.load_mesh(SOURCE / name, process=True, validate=True)
        records[name] = audit_part(SOURCE / name)
        print(f"audited {name}")

    result = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(SOURCE),
        "note": (
            "Raw/merged vertex counts differ because STL duplicates vertices per triangle; "
            "topology metrics use the merged mesh. Fus1 and Fus1_intake are alternative "
            "nose variants at the same location."
        ),
        "parts": records,
        "assembly_candidate": candidate_assembly(parts),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
