"""Compute the M4-2 GT metrics for a list of surface clouds with one GT sample set.

Used for ad-hoc comparisons (e.g. C3 improved vs A0/B0/B1) without depending on
the ablation summary schema.  All clouds share the same GT sample cache so the
coverage numbers are comparable.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GT_OBJ = ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
GT_LIFT = 0.45
GT_SAMPLES = 8000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clouds", nargs="+", required=True, help="label=path")
    parser.add_argument("--out", default="runs/m4_2_1/gt_compare.json")
    args = parser.parse_args()

    from offline_eval.metrics import closest_points_on_mesh, load_gt_mesh, sample_gt_surface

    mesh = load_gt_mesh(GT_OBJ, lift_m=GT_LIFT)
    gt, _gt_meta = sample_gt_surface(mesh, count=GT_SAMPLES)
    gt = np.asarray(gt, dtype=np.float64)
    gt_tree = cKDTree(gt)

    rows = []
    for spec in args.clouds:
        label, path = spec.split("=", 1)
        cloud = np.load(ROOT / path)["points"].astype(np.float64)
        # recall: GT -> recon (distance from each GT sample to the nearest recon point)
        recon_tree = cKDTree(cloud)
        gt_to_recon, _ = recon_tree.query(gt, k=1)
        # precision: recon -> GT true triangles (mesh nearest point, not samples)
        recon_to_gt, _, _ = closest_points_on_mesh(mesh, cloud)
        row = {
            "label": label,
            "points": int(len(cloud)),
            "recall": {f"{t:.2f}": round(float((gt_to_recon <= t).mean()), 4) for t in (0.01, 0.02, 0.04)},
            "precision": {
                f"{t:.2f}": round(float((recon_to_gt <= t).mean()), 4) for t in (0.01, 0.02, 0.04)
            },
            "recon_to_gt_median_mm": round(float(np.median(recon_to_gt)) * 1000, 2),
            "recon_to_gt_p90_mm": round(float(np.percentile(recon_to_gt, 90)) * 1000, 2),
            "gt_to_recon_median_mm": round(float(np.median(gt_to_recon)) * 1000, 2),
        }
        for t in (0.01, 0.02, 0.04):
            p = row["precision"][f"{t:.2f}"]
            r = row["recall"][f"{t:.2f}"]
            row.setdefault("f1", {})[f"{t:.2f}"] = round(2 * p * r / (p + r), 4) if (p + r) else None
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
