"""E1: single-frame RGB-D geometry quality against the GT mesh.

Two data sources:

* ``--frames <collection episode>``: the M4-2.1 targeted collection (full depth,
  map pairs).
* ``--source memory``: the 125 per-step frames the M3-1 harness already stored
  under ``agent_memory/episodes/<episode>/observations/obs_*/`` for the six M4-2
  groups (also full depth + intrinsics + mapping pose).

For every frame it measures valid-depth ratio, target-pixel ratio, per-pixel
depth residual against the GT mesh along the measured ray (chunked ray casting),
single-frame surface accuracy/precision, incidence and work distance buckets.
GT is used offline here only.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GT_PATH = ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
GT_LIFT_M = 0.45
PIXEL_SAMPLE_STRIDE = 64

INCIDENCE_BINS = ((0.0, 30.0), (30.0, 45.0), (45.0, 60.0), (60.0, 75.0), (75.0, 90.0))
MEMORY_GROUPS = {
    "A0": "m4_2_A0_thinking_off_20261118_175425",
    "A1": "m4_2_A1_thinking_low_20261118_180243",
    "A2": "m4_2_A2_thinking_high_20261118_181824",
    "A3": "m4_2_A3_thinking_max_20261118_183811",
    "B0": "m4_2_B0_local_greedy_20261118_192936",
    "B1": "m4_2_B1_mock_agent_20261118_190534",
}


def _matrix(value) -> np.ndarray:
    if isinstance(value, dict):
        if "matrix_to_from" in value:
            return np.asarray(value["matrix_to_from"], dtype=np.float64)
        if "matrix" in value:
            return np.asarray(value["matrix"], dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def _frame_list(args) -> list[dict]:
    items: list[dict] = []
    if args.source == "memory":
        memory = ROOT / args.memory_root
        for group, episode in MEMORY_GROUPS.items():
            obs_root = memory / "episodes" / episode / "observations"
            for obs in sorted(obs_root.glob("obs_*")):
                meta_path = obs / "meta.json"
                if not meta_path.exists():
                    continue
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                items.append({"group": group, "episode": episode, "frame": obs.name,
                              "obs_dir": obs, "meta": meta, "kind": "memory"})
    else:
        frames_dir = ROOT / args.frames
        for frame_dir in sorted(frames_dir.glob("frame_*")):
            meta_path = frame_dir / "meta.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            items.append({"group": args.label or "collect", "episode": frames_dir.name,
                          "frame": frame_dir.name, "obs_dir": frame_dir, "meta": meta,
                          "kind": "collect"})
    return items


def _load_frame(item) -> tuple[np.ndarray, np.ndarray, dict, np.ndarray]:
    obs = item["obs_dir"]
    arrays = obs / "arrays.npz"
    if arrays.exists():
        data = np.load(arrays)
        depth = np.asarray(data["depth"], dtype=np.float32)
        mask = np.asarray(data["target_mask"], dtype=bool)
        rgb = np.asarray(data["rgb"], dtype=np.uint8)
        intrinsics = item["meta"]["intrinsics"]
    else:
        depth = np.load(obs / "depth.npy").astype(np.float32)
        mask = np.load(obs / "target_mask.npy").astype(bool)
        rgb = np.load(obs / "rgb.npy")
        intrinsics = json.loads((obs / "intrinsics.json").read_text(encoding="utf-8"))
    if item["kind"] == "memory":
        pose = _matrix(item["meta"]["camera_pose"])
    else:
        poses = json.loads((obs / "poses.json").read_text(encoding="utf-8"))
        pose = _matrix(poses["mapping"])
    return depth, mask, intrinsics, pose, rgb


_GT_TREE_CACHE: dict = {}


def _gt_tree(mesh, samples=200_000, seed=3):
    """KD-tree over sampled GT surface points (memoised, cheap vs ray casting)."""
    key = (id(mesh), samples, seed)
    cached = _GT_TREE_CACHE.get(key)
    if cached is not None:
        return cached
    import trimesh
    from scipy.spatial import cKDTree

    points, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed)
    tree = cKDTree(np.asarray(points, dtype=np.float64))
    _GT_TREE_CACHE[key] = tree
    return tree


def _ray_residual(depth, intrinsics, pose, mesh, stride, batch=3000):
    height, width = depth.shape
    valid = np.isfinite(depth) & (depth >= 0.05) & (depth <= 20.0)
    vs, us = np.nonzero(valid)
    vs, us = vs[::stride], us[::stride]
    z = depth[vs, us].astype(np.float64)
    dirs_cam = np.stack(
        (
            (us.astype(np.float64) - intrinsics["cx"]) / intrinsics["fx"],
            (vs.astype(np.float64) - intrinsics["cy"]) / intrinsics["fy"],
            np.ones_like(z),
        ),
        axis=1,
    )
    rotation = pose[:3, :3]
    eye = pose[:3, 3]
    dirs_world = dirs_cam @ rotation.T
    unit = dirs_world / np.maximum(np.linalg.norm(dirs_world, axis=1, keepdims=True), 1e-12)
    residual = np.full(z.shape[0], np.nan)
    incidence = np.full(z.shape[0], np.nan)
    forward = rotation[:, 2]
    tree = _gt_tree(mesh)

    # world-space points of every sampled pixel (vectorised, chunked)
    points_world = (dirs_world * z[:, None]) + eye[None, :]
    for start in range(0, points_world.shape[0], batch):
        stop = min(start + batch, points_world.shape[0])
        dist, index = tree.query(points_world[start:stop], k=1)
        nearest = tree.data[index]
        along = np.einsum("ij,j->i", nearest - eye[None, :], forward)
        residual[start:stop] = (along - z[start:stop])
        cos_inc = np.clip(
            np.abs(np.einsum("ij,j->i", nearest - points_world[start:stop], forward))
            / np.maximum(dist, 1e-9),
            0.0,
            1.0,
        )
        incidence[start:stop] = np.degrees(np.arccos(cos_inc))
    # keep only pixels whose nearest GT sample lies within a sane radius
    residual[np.abs(residual) > 0.2] = np.nan
    return residual, incidence, valid, z


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("memory", "collect"), default="memory")
    parser.add_argument("--memory-root", default="agent_memory")
    parser.add_argument("--frames", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default="runs/m4_2_1/e1")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from offline_eval.metrics import closest_points_on_mesh, load_gt_mesh

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    mesh = load_gt_mesh(GT_PATH, lift_m=GT_LIFT_M)
    items = _frame_list(args)
    if args.limit:
        items = items[: args.limit]
    print(f"[e1] frames: {len(items)}", flush=True)

    rows, pixel_records = [], []
    for item in items:
        depth, mask, intrinsics, pose, rgb = _load_frame(item)
        residual, incidence, valid, z = _ray_residual(depth, intrinsics, pose, mesh, args.stride)
        got = np.isfinite(residual)
        # work distance proxy: measured depth of valid pixels that hit GT
        standoff = float(np.median(z[got])) if got.any() else None

        # single-frame cloud accuracy (target-only if the frame has a mask)
        points = None
        if item["kind"] == "collect":
            cloud_path = item["obs_dir"] / "cloud_frame_target_world.npz"
            if cloud_path.exists():
                points = np.load(cloud_path)["points"].astype(np.float64)
        if points is None:
            from rgbd_recon.geometry import depth_to_camera_points, transform_camera_points_to_world
            from rgbd_recon.transforms import Transform

            mask_sel = mask if mask.sum() >= 200 else np.ones_like(mask, dtype=bool)
            depth_masked = np.where(mask_sel, depth, np.nan).astype(np.float32)
            depth_masked[~np.isfinite(depth_masked)] = 0.0
            cam_points, _, _ = depth_to_camera_points(depth_masked, _intrinsics_obj(intrinsics))
            if cam_points.size:
                transform = Transform(
                    rotation=pose[:3, :3], translation=pose[:3, 3],
                    from_frame="camera_optical", to_frame="world",
                )
                points = transform_camera_points_to_world(cam_points, transform).astype(np.float64)

        acc = {}
        if points is not None and len(points):
            dist, _, _ = closest_points_on_mesh(mesh, points)
            acc = {
                "accuracy_median_m": round(float(np.median(dist)), 6),
                "accuracy_p90_m": round(float(np.percentile(dist, 90)), 6),
                "precision_1cm": round(float((dist <= 0.01).mean()), 4),
                "precision_2cm": round(float((dist <= 0.02).mean()), 4),
                "precision_4cm": round(float((dist <= 0.04).mean()), 4),
                "points": int(len(points)),
            }
        rows.append(
            {
                "group": item["group"],
                "episode": item["episode"],
                "frame": item["frame"],
                "valid_depth_ratio": round(float(valid.sum()) / float(depth.size), 4),
                "target_pixel_ratio": round(float(mask.sum()) / float(mask.size), 4),
                "standoff_m": round(standoff, 4) if standoff else None,
                "residual_n": int(got.sum()),
                "residual_bias_m": round(float(np.nanmean(residual)), 6) if got.any() else None,
                "residual_std_m": round(float(np.nanstd(residual)), 6) if got.any() else None,
                "residual_abs_p50_m": round(float(np.nanmedian(np.abs(residual))), 6) if got.any() else None,
                "residual_abs_p90_m": round(float(np.nanpercentile(np.abs(residual), 90)), 6) if got.any() else None,
                "incidence_p50_deg": round(float(np.nanmedian(incidence)), 3) if got.any() else None,
                "incidence_p90_deg": round(float(np.nanpercentile(incidence, 90)), 3) if got.any() else None,
                **acc,
            }
        )
        idx = np.nonzero(got)[0]
        if idx.size:
            idx = idx[:: max(1, PIXEL_SAMPLE_STRIDE)]
            pixel_records.append(
                {
                    "group": item["group"],
                    "frame": item["frame"],
                    "standoff_m": standoff,
                    "incidence_deg": incidence[idx],
                    "residual_m": residual[idx],
                }
            )
        print(f"[e1] {item['group']} {item['frame']} resid_p50="
              f"{rows[-1]['residual_abs_p50_m']} acc_med={rows[-1].get('accuracy_median_m')}", flush=True)

    fieldnames = sorted({k for r in rows for k in r})
    with (out / "e1_frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict = {"frames": len(rows), "by_group": {}, "by_incidence": [], "by_standoff": []}
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        summary["by_group"][group] = {
            "frames": len(subset),
            "residual_abs_p50_m": _median([r["residual_abs_p50_m"] for r in subset]),
            "residual_abs_p90_m": _median([r["residual_abs_p90_m"] for r in subset]),
            "accuracy_median_m": _median([r.get("accuracy_median_m") for r in subset]),
            "accuracy_p90_m": _median([r.get("accuracy_p90_m") for r in subset]),
            "precision_2cm": _median([r.get("precision_2cm") for r in subset]),
            "valid_depth_ratio": _median([r["valid_depth_ratio"] for r in subset]),
            "incidence_p50_deg": _median([r["incidence_p50_deg"] for r in subset]),
        }
    def _cat(key):
        chunks = [np.asarray(r[key], dtype=np.float64) for r in pixel_records if len(r[key])]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    residuals = _cat("residual_m")
    incidences = _cat("incidence_deg")
    standoff_chunks = [
        np.full(len(r["residual_m"]), r["standoff_m"] if r["standoff_m"] else np.nan)
        for r in pixel_records
        if len(r["residual_m"])
    ]
    standoffs = np.concatenate(standoff_chunks) if standoff_chunks else np.zeros(0)
    for lo, hi in INCIDENCE_BINS:
        sel = (incidences >= lo) & (incidences < hi)
        summary["by_incidence"].append(
            {"bin_deg": [lo, hi], "pixels": int(sel.sum()),
             "abs_p50_m": _p(np.abs(residuals[sel]), 50), "abs_p90_m": _p(np.abs(residuals[sel]), 90)}
        )
    if np.isfinite(standoffs).any():
        edges = np.nanpercentile(standoffs, [0, 25, 50, 75, 100])
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (standoffs >= lo) & (standoffs <= hi)
            summary["by_standoff"].append(
                {"bin_m": [round(float(lo), 3), round(float(hi), 3)], "pixels": int(sel.sum()),
                 "abs_p50_m": _p(np.abs(residuals[sel]), 50), "abs_p90_m": _p(np.abs(residuals[sel]), 90)}
            )
    (out / "e1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = sorted(summary["by_group"])
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    axes[0].bar(groups, [summary["by_group"][g]["accuracy_median_m"] or 0 for g in groups], color="tab:blue")
    axes[0].set_ylabel("median accuracy [m]")
    axes[0].set_title("single-frame surface accuracy by group")
    axes[1].bar(groups, [summary["by_group"][g]["residual_abs_p50_m"] or 0 for g in groups], color="tab:orange")
    axes[1].set_ylabel("|depth residual| p50 [m]")
    axes[1].set_title("single-frame depth residual by group")
    axes[2].scatter(standoffs, np.abs(residuals), s=1, alpha=0.2, color="tab:green")
    axes[2].set_xlabel("median work distance [m]")
    axes[2].set_ylabel("|depth residual| [m]")
    axes[2].set_ylim(0, 0.15)
    axes[2].set_title("residual vs work distance")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "e1_summary.png", dpi=140)
    plt.close(fig)

    print(json.dumps(summary, indent=2)[:2200])
    return 0


def _p(values, q):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return round(float(np.percentile(arr, q)), 6) if arr.size else None


def _median(values):
    return _p(values, 50)


def _intrinsics_obj(intrinsics):
    from rgbd_recon.types import CameraIntrinsics

    return CameraIntrinsics(
        fx=intrinsics["fx"], fy=intrinsics["fy"], cx=intrinsics["cx"], cy=intrinsics["cy"],
        width=int(intrinsics["width"]), height=int(intrinsics["height"]),
    )


if __name__ == "__main__":
    raise SystemExit(main())
