"""Offline GT evaluation for the M4-3.1 A-baseline clouds.

Reads the three ``*_cloud.npz`` files written by ``run_m4_2_live_scan.py --save-map``
and evaluates them against the same fuselage GT mesh and sample set.  GT lives only
in this offline script; no online module reads it.

Usage:
    python scripts/evaluate_m4_3_1_ablation.py --label gt1
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from offline_eval.metrics import evaluate_cloud, load_gt_mesh, sample_gt_surface  # noqa: E402

GT_PATH = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
GT_LIFT_M = 0.45
GT_SAMPLES = 8000
TOLERANCES = (0.01, 0.02, 0.04)


def _load_cloud(path: pathlib.Path) -> np.ndarray:
    with np.load(path) as data:
        key = "points" if "points" in data else list(data.keys())[0]
        return np.asarray(data[key], dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M4-3.1 A-baseline GT evaluation")
    parser.add_argument("--label", default="m431_gt")
    parser.add_argument("--out", default="runs/m4_3_1/eval")
    parser.add_argument("--clouds", nargs="+", default=None)
    args = parser.parse_args(argv)

    if args.clouds:
        paths = [pathlib.Path(item) for item in args.clouds]
    else:
        paths = sorted((PROJECT_ROOT / "runs" / "m4_3_1").glob("m431_GT_*_cloud.npz"))
    if not paths:
        print("no clouds found")
        return 2

    mesh = load_gt_mesh(GT_PATH, lift_m=GT_LIFT_M)
    samples_raw = sample_gt_surface(mesh, count=GT_SAMPLES)
    samples = samples_raw[0] if isinstance(samples_raw, tuple) else samples_raw
    out_dir = PROJECT_ROOT / args.out / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in paths:
        points = _load_cloud(path)
        result = evaluate_cloud(points, mesh=mesh, samples=samples, tolerances=TOLERANCES)
        arm = path.name.replace("m431_GT_", "").replace("_cloud.npz", "")
        rows.append({"arm": arm, "cloud": str(path.relative_to(PROJECT_ROOT)), "points": int(len(points)),
                     "metrics": result})
        r2 = result["recall"].get("0.02m") or {}
        p2 = result["precision"].get("0.02m") or {}
        r2 = r2.get("value", r2) if isinstance(r2, dict) else r2
        p2 = p2.get("value", p2) if isinstance(p2, dict) else p2
        print(f"[{arm}] points={len(points)} R@2={r2} P@2={p2}")

    (out_dir / "gt_eval.json").write_text(json.dumps({"rows": rows}, indent=2, default=str),
                                          encoding="utf-8")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
