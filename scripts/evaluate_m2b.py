"""Offline GT evaluation for one M2-B run; GT never enters the policy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rgbd_recon.multiview.evaluation import MultiViewEvaluationConfig, evaluate_multiview
from rgbd_recon.io import read_ply_binary
from rgbd_recon.types import CameraIntrinsics, RGBDFrame
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
from rgbd_recon.evaluation import load_reference_mesh


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--gt", default=r"D:\isaac\embodied_ai\assets\aircraft_fuselage_s3_gt.obj")
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run = Path(args.run_dir)
    views = []
    clouds = []
    view_dirs = sorted((run / "views").iterdir())
    if args.max_views is not None:
        view_dirs = view_dirs[: int(args.max_views)]
    for view_dir in view_dirs:
        meta = json.loads((view_dir / "metadata.json").read_text(encoding="utf-8"))
        cam = Transform.from_matrix(
            np.asarray(meta["camera_fk"]["matrix_to_from"]),
            from_frame=CAMERA_OPTICAL_FRAME,
            to_frame=WORLD_FRAME,
        )
        depth = np.load(view_dir / "Depth.npy")
        K = CameraIntrinsics(320, 240, 213.333333, 213.333333, 159.5, 119.5)
        views.append({"view_id": view_dir.name, "depth": depth, "camera_pose": cam, "intrinsics": K})
        pts, cols = read_ply_binary(view_dir / "pointcloud_world_fk.ply")
        clouds.append(pts)
    points = np.concatenate(clouds, axis=0)
    # Aircraft-only region; ground and robot are not part of the target.
    keep = (points[:, 0] > -0.90) & (points[:, 0] < 0.90) & (points[:, 1] > -0.20) & (points[:, 1] < 0.20) & (points[:, 2] > 0.003)
    points = points[keep]
    mesh = load_reference_mesh(args.gt)
    result = evaluate_multiview(points, mesh, views, config=MultiViewEvaluationConfig(sample_count=50000, seed=0))
    result["run_dir"] = str(run)
    result["policy_points"] = int(points.shape[0])
    result["gt_used_in_policy"] = False
    out = Path(args.out) if args.out else run / "m2b_gt_evaluation.json"
    out.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("union_visible_fraction", "occluded_fraction", "chamfer_m", "policy_points")}, indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
