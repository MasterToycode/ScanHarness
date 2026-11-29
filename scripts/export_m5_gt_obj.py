"""Export the target-object meshes of an M5 generic scene as an offline GT OBJ.

The scene USD is the *simulation asset*; this export exists only for offline
evaluation.  It never runs inside a scan episode.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Usd, UsdGeom


def export(scene_path: Path, out_path: Path, target_root: str = "Aircraft") -> None:
    stage = Usd.Stage.Open(str(scene_path))
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if f"/{target_root}/" not in path:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get() or []
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        indices = mesh.GetFaceVertexIndicesAttr().Get() or []
        offset = len(vertices)
        vertices.extend((float(p[0]), float(p[1]), float(p[2])) for p in points)
        cursor = 0
        for count in counts:
            face = tuple(int(indices[cursor + k]) + offset for k in range(int(count)))
            cursor += int(count)
            if len(face) >= 3:
                for k in range(1, len(face) - 1):
                    faces.append((face[0], face[k], face[k + 1]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# offline GT export of {scene_path.name} /{target_root}\n")
        for x, y, z in vertices:
            handle.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in faces:
            handle.write(f"f {a + 1} {b + 1} {c + 1}\n")
    print(f"{out_path}  vertices={len(vertices)} faces={len(faces)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--target-root", default="Aircraft")
    args = parser.parse_args()
    export(Path(args.scene), Path(args.out), args.target_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
