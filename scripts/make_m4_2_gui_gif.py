"""Assemble an episode's per-step Isaac viewport captures into a GIF."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--duration-ms", type=int, default=700)
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()

    episode = Path(args.episode)
    shots = sorted((episode / "gui_shots").glob("step_*.png"))
    if not shots:
        raise SystemExit(f"no viewport captures under {episode / 'gui_shots'}")
    frames: list[Image.Image] = []
    for path in shots:
        image = Image.open(path).convert("RGB")
        if image.width > args.width:
            height = int(round(image.height * args.width / image.width))
            image = image.resize((args.width, height), Image.LANCZOS)
        frames.append(image)
    out = Path(args.out) if args.out else episode / "gui_shots" / "motion_preview.gif"
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=args.duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"wrote {out} ({len(frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
