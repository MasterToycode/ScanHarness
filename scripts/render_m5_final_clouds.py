"""Render final M5 point clouds to PLY/PNG and a side-by-side comparison figure.

Open3D runs in this standalone script (never inside the Isaac Kit process), which
matches the project rule for the viewer.  Inputs are ``label=path.npz`` pairs as
written by ``run_m4_2_live_scan.py --save-map``.

Usage:
    python scripts/render_m5_final_clouds.py \
        --cloud A=runs/m4_vlm_scan/experiments/m5_A_greedy_s1_surface.npz \
        --cloud B=runs/m4_vlm_scan/experiments/m5_B_vlm_s1_surface.npz \
        --out runs/m4_vlm_scan/figures
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[1]
PYTHON = pathlib.Path(sys.executable)
VIEW = ROOT / "scripts" / "view_cloud.py"


def _colors(points: np.ndarray) -> np.ndarray:
    z = points[:, 2]
    lo, hi = float(np.min(z)), float(np.max(z))
    span = max(hi - lo, 1e-6)
    t = np.clip((z - lo) / span, 0.0, 1.0)
    # Blue -> cyan -> yellow, readable on the dark background.
    r = np.clip(1.6 * t - 0.35, 0.0, 1.0)
    g = np.clip(1.4 * t - 0.05, 0.0, 1.0)
    b = np.clip(1.1 - 1.5 * t, 0.0, 1.0)
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="append", required=True, help="label=path.npz")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "m4_vlm_scan" / "figures")
    parser.add_argument("--point-size", type=float, default=3.0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    shots: list[tuple[str, pathlib.Path, int]] = []
    for spec in args.cloud:
        label, _, raw = spec.partition("=")
        if not raw:
            raise SystemExit(f"bad --cloud {spec!r}, expected label=path.npz")
        source = pathlib.Path(raw)
        if not source.is_absolute():
            source = ROOT / source
        with np.load(source) as data:
            points = np.asarray(data["points"], dtype=np.float64).reshape(-1, 3)
        if points.size == 0:
            print(f"[m5] {label}: empty cloud, skipped", flush=True)
            continue
        points32 = points.astype(np.float32)
        colors = _colors(points)
        ply = args.out / f"{label}.ply"
        if ply.exists():
            ply.unlink()
        sys.path.insert(0, str(ROOT))
        from rgbd_recon.io import write_ply_binary  # local import, after sys.path

        write_ply_binary(ply, points32, colors, comment=f"M5 final cloud {label}")
        png = args.out / f"{label}.png"
        if png.exists():
            png.unlink()
        command = [
            str(PYTHON),
            str(VIEW),
            str(ply),
            "--no-show",
            "--screenshot",
            str(png),
            "--dark",
            "--point-size",
            str(args.point_size),
        ]
        proc = subprocess.run(command, cwd=str(ROOT), check=False)
        if proc.returncode != 0 or not png.is_file():
            print(f"[m5] {label}: render failed rc={proc.returncode}", flush=True)
            continue
        shots.append((label, png, int(points.shape[0])))
        print(f"[m5] {label}: {points.shape[0]} points -> {png}", flush=True)

    if len(shots) >= 2:
        images = [Image.open(path).convert("RGB") for _, path, _ in shots]
        width = max(image.width for image in images)
        height = max(image.height for image in images)
        gap = 12
        canvas = Image.new("RGB", (width * len(images) + gap * (len(images) - 1), height), (16, 16, 16))
        draw = ImageDraw.Draw(canvas)
        for index, (image, (label, _, count)) in enumerate(zip(images, shots)):
            canvas.paste(image, (index * (width + gap), 0))
            draw.text((index * (width + gap) + 12, 12), f"{label}  ({count} pts)", fill=(240, 240, 240))
        combined = args.out / "M5_FINAL_CLOUDS.png"
        canvas.save(combined)
        print(f"[m5] combined -> {combined}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
