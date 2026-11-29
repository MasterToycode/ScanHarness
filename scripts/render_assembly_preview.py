#!/usr/bin/env python
"""Render the M1-B0 assembly preview and joint sections from assembly_transforms.json.

Run with:
    & D:\\isaac\\sim62\\Scripts\\python.exe scripts/render_assembly_preview.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "aircraft_fuselage" / "source" / "eclipson_model_z"
PROCESSED = ROOT / "assets" / "aircraft_fuselage" / "processed"
COLORS = {
    "Fus1": "tab:red",
    "Fus2": "tab:blue",
    "Fus3": "tab:green",
    "Fus4": "tab:purple",
    "Fus5": "tab:cyan",
}


def load_parts() -> dict[str, trimesh.Trimesh]:
    data = json.loads((PROCESSED / "assembly_transforms.json").read_text(encoding="utf-8"))
    parts: dict[str, trimesh.Trimesh] = {}
    for name, info in data["parts"].items():
        if not info["in_gt"]:
            continue
        mesh = trimesh.load(
            SOURCE / info["source_file"], process=False, force="mesh"
        )
        mesh.apply_transform(np.asarray(info["local_transform_4x4"], dtype=np.float64))
        parts[name] = mesh
    return parts


def main() -> int:
    parts = load_parts()
    fig = plt.figure(figsize=(18, 10))
    for index, (title, axes) in enumerate(
        (("side X-Z", (0, 2)), ("top X-Y", (0, 1)))
    ):
        ax = fig.add_subplot(2, 2, index + 1)
        for name, mesh in parts.items():
            v = mesh.vertices[:, axes]
            ax.scatter(v[:, 0], v[:, 1], s=1, c=COLORS[name], label=name)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.legend(markerscale=5)

    ax = fig.add_subplot(2, 2, 3, projection="3d")
    for name, mesh in parts.items():
        faces = mesh.faces
        if len(faces) > 8000:
            rng = np.random.default_rng(0)
            faces = faces[rng.choice(len(faces), 8000, replace=False)]
        ax.add_collection3d(
            Poly3DCollection(
                mesh.vertices[faces], facecolor=COLORS[name], alpha=0.45, edgecolor="none"
            )
        )
    ax.set_title("isometric")
    ax.set_xlim(-0.4, 0.4)
    ax.set_ylim(-0.1, 0.1)
    ax.set_zlim(-0.1, 0.1)
    ax.set_box_aspect((1, 0.5, 0.5))
    ax.set_axis_off()

    # Joint sections: front shell lower/upper and mid-shell overlap.
    ax = fig.add_subplot(2, 2, 4)
    for x0 in (0.075, 0.100, 0.150, 0.200):
        for name, mesh in parts.items():
            if name not in ("Fus1", "Fus2", "Fus3"):
                continue
            v = mesh.vertices[np.abs(mesh.vertices[:, 0] - x0) < 0.0015]
            if len(v):
                ax.scatter(v[:, 1], v[:, 2], s=1, label=name if x0 == 0.150 else None)
    ax.set_title("sections at x = 75/100/150/200 mm")
    ax.set_xlabel("y (m)")
    ax.set_ylabel("z (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.legend(markerscale=5)

    fig.tight_layout()
    out = PROCESSED / "assembly_preview.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
