"""Normalise an aircraft mesh into the harness frame, deterministically.

The Blender stage only decimates and welds; *this* script owns the frame.  One
reference transform is computed from the full-resolution mesh and applied to both the
GT/scene mesh and the reference mesh, so a fidelity measurement compares like with like
(rotating the two independently puts them in different frames and produces a 13 mm
"error" that is pure frame mismatch).

Frame rules, in this order, printed as evidence:

1. up axis = the axis with the smallest extent (an aircraft is flatter than it is wide);
2. span axis = the larger of the two remaining horizontal extents; span becomes +Y,
   nose along +X, up +Z;
3. uniform scale so the span is exactly ``--span`` metres;
4. centre on X=Y=0, lowest vertex at Z=0 (the pedestal's top face).

Usage::

    # reference run: writes the transform next to the output
    python scripts/normalise_aircraft_asset.py --input raw_orig.obj --output out/orig.obj \
        --save-frame out/frame.json
    # apply the same transform to the decimated mesh
    python scripts/normalise_aircraft_asset.py --input raw_dec.obj --output out/dec.obj \
        --frame-from out/frame.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import trimesh

TARGET_SPAN_M = 1.70


def _axes(mesh: trimesh.Trimesh) -> tuple[np.ndarray, int, int, int]:
    ext = mesh.extents
    up = int(np.argmin(ext))
    horizontal = [i for i in range(3) if i != up]
    span_axis = max(horizontal, key=lambda i: ext[i])
    length_axis = [i for i in horizontal if i != span_axis][0]
    rotation = np.eye(3)
    rotation[0] = np.eye(3)[length_axis]
    rotation[1] = np.eye(3)[span_axis]
    rotation[2] = np.eye(3)[up]
    if np.linalg.det(rotation) < 0:   # keep a proper rotation (no mirroring)
        rotation[0] *= -1.0
    return rotation, length_axis, span_axis, up


def build_frame(mesh: trimesh.Trimesh, target_span_m: float) -> dict:
    rotation, length_axis, span_axis, up = _axes(mesh)
    rotated = mesh.copy()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    rotated.apply_transform(transform)
    span = float(rotated.extents[1])
    scale = target_span_m / span
    lo, hi = rotated.bounds
    # translation lives in the *scaled* frame: centre XY, put the lowest point at Z=0
    translation = [-(lo[0] + hi[0]) / 2.0 * scale,
                   -(lo[1] + hi[1]) / 2.0 * scale,
                   -lo[2] * scale]
    return {
        "rotation": rotation.tolist(),
        "axes": {"length": length_axis, "span": span_axis, "up": up},
        "scale": scale,
        "translation": translation,
        "target_span_m": target_span_m,
    }


def apply_frame(mesh: trimesh.Trimesh, frame: dict) -> trimesh.Trimesh:
    out = mesh.copy()
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(frame["rotation"], dtype=float) * float(frame["scale"])
    transform[:3, 3] = np.asarray(frame["translation"], dtype=float)
    out.apply_transform(transform)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--span", type=float, default=TARGET_SPAN_M)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-frame", type=pathlib.Path, default=None)
    group.add_argument("--frame-from", type=pathlib.Path, default=None)
    args = parser.parse_args()

    mesh = trimesh.load(args.input, force="mesh")
    print(f"raw : {len(mesh.faces)} tris extents={np.round(mesh.extents, 3).tolist()}")

    if args.frame_from is not None:
        frame = json.loads(args.frame_from.read_text(encoding="utf-8"))
        out = apply_frame(mesh, frame)
    else:
        frame = build_frame(mesh, args.span)
        out = apply_frame(mesh, frame)

    ext, (lo, hi) = out.extents, out.bounds
    print(f"done: {len(out.faces)} tris extents={np.round(ext, 4).tolist()} "
          f"bottom_z={lo[2]:.4f} centre=({(lo[0]+hi[0])/2:.4f},{(lo[1]+hi[1])/2:.4f})")
    if abs(ext[1] - float(frame["target_span_m"])) > 1e-3:
        message = f"span {ext[1]:.6f} != target {frame['target_span_m']}"
        if args.frame_from is None:
            raise SystemExit(message)
        # A decimated mesh legitimately loses a sliver of span (thin wing tips); report
        # it instead of failing, so the loss stays visible in the build log.
        print(f"WARNING: {message} (decimation shrank the span by "
              f"{100.0 * (1.0 - ext[1] / float(frame['target_span_m'])):.2f}%)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(out.export(file_type="obj").encode("utf-8"))
    print(f"wrote {args.output} ({args.output.stat().st_size // 1024} KB)")

    if args.save_frame is not None:
        args.save_frame.parent.mkdir(parents=True, exist_ok=True)
        args.save_frame.write_text(json.dumps(frame, indent=1), encoding="utf-8")
        print(f"frame -> {args.save_frame}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
