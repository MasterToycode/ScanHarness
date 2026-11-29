"""Offline GT evaluation for one M2-B.1 run; GT never enters the policy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rgbd_recon.multiview.evaluation import (
    MultiViewEvaluationConfig,
    _reference_samples,
    _visibility_mask,
    evaluate_multiview,
)
from rgbd_recon.io import read_ply_binary
from rgbd_recon.types import CameraIntrinsics
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
from rgbd_recon.evaluation import load_reference_mesh


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--gt", default=r"D:\isaac\embodied_ai\assets\aircraft_fuselage_s3_gt.obj")
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--lift-h", type=float, default=0.45)
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="deterministically subsample the fused cloud before GT distance evaluation (0 = all)",
    )
    parser.add_argument("--valid-only", action="store_true", help="skip views marked observation.valid=false")
    args = parser.parse_args()
    run = Path(args.run_dir)
    lift = float(args.lift_h)
    views = []
    clouds = []
    view_dirs = sorted((run / "views").iterdir())
    if args.max_views is not None:
        view_dirs = view_dirs[: int(args.max_views)]
    for view_dir in view_dirs:
        meta = json.loads((view_dir / "metadata.json").read_text(encoding="utf-8"))
        if args.valid_only and not bool(meta.get("observation", {}).get("valid", True)):
            continue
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
    # Aircraft-only region; ground and support stands are not target points.
    keep = (
        (points[:, 0] > -0.90) & (points[:, 0] < 0.90)
        & (points[:, 1] > -0.20) & (points[:, 1] < 0.20)
        & (points[:, 2] > lift + 0.003) & (points[:, 2] < lift + 0.30)
    )
    points = points[keep]
    original_point_count = int(points.shape[0])
    if args.max_points and points.shape[0] > int(args.max_points):
        rng = np.random.default_rng(0)
        take = np.sort(rng.choice(points.shape[0], int(args.max_points), replace=False))
        points = points[take]
    mesh = load_reference_mesh(args.gt, center=(0.0, 0.0, lift))
    result = evaluate_multiview(
        points, mesh, views, config=MultiViewEvaluationConfig(sample_count=50000, seed=0)
    )
    result["run_dir"] = str(run)
    result["lift_h_m"] = lift
    result["policy_points"] = int(points.shape[0])
    result["policy_points_before_subsample"] = original_point_count
    result["gt_used_in_policy"] = False
    # Bottom-coverage diagnostic: re-use the exact GT samples and visibility
    # test, but report the underside sub-region separately.  This is still
    # offline GT only; the policy never sees it.
    sample_points, sample_normals = _reference_samples(
        mesh, int(result.get("sample_count", 50000)), 0
    )
    union = np.zeros(sample_points.shape[0], dtype=bool)
    for view in views:
        mask, _ = _visibility_mask(
            sample_points,
            sample_normals,
            view["camera_pose"],
            view["intrinsics"],
            np.asarray(view["depth"], dtype=np.float64),
            depth_tolerance_m=MultiViewEvaluationConfig().depth_tolerance_m,
        )
        union |= mask
    bottom = sample_points[:, 2] <= lift + 0.04
    bottom_visible = union & bottom
    result["bottom_coverage"] = {
        "definition": "GT samples with world z <= lift_h + 0.04 m",
        "sample_count": int(np.count_nonzero(bottom)),
        "sample_fraction": float(np.count_nonzero(bottom)) / float(max(sample_points.shape[0], 1)),
        "visible_count": int(np.count_nonzero(bottom_visible)),
        "visible_fraction_of_bottom": float(np.count_nonzero(bottom_visible))
        / float(max(np.count_nonzero(bottom), 1)),
    }
    out = Path(args.out) if args.out else run / "m2b1_gt_evaluation.json"
    out.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("union_visible_fraction", "occluded_fraction", "chamfer_m", "policy_points")}, indent=2))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
