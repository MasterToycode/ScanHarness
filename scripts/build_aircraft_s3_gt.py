"""Create the S=3 GT mesh from the verified S=1 GT (no STL edits)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "aircraft_fuselage" / "processed" / "aircraft_fuselage_gt.obj"
OUTPUT = ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
REPORT = ROOT / "assets" / "aircraft_fuselage_s3_gt.json"
SCALE = 3.0


def main() -> int:
    mesh = trimesh.load(SOURCE, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * SCALE
    vertices[:, 2] += -float(vertices[:, 2].min())
    mesh.vertices = vertices
    mesh.export(OUTPUT)
    report = {
        "source": str(SOURCE),
        "output": str(OUTPUT),
        "scale": SCALE,
        "description": "3x geometric scale of the original model; not a physical 1.719 m aircraft",
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bbox_min_m": vertices.min(axis=0).tolist(),
        "bbox_max_m": vertices.max(axis=0).tolist(),
        "extent_m": (vertices.max(axis=0) - vertices.min(axis=0)).tolist(),
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
