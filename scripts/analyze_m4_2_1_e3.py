"""E3: fusion error — independent frames vs sequential fusion vs GT-pose fusion.

Uses the M4-2.1 targeted collection (``frame_XXX`` with depth, mask, intrinsics,
mapping/ground-truth poses and the fused map before/after).

Variants
A. independent: every frame scored on its own cloud (no accumulation);
B. sequential replay with the recorded mapping pose (should reproduce the saved
   ``map_after`` surface cloud);
C. sequential replay with the simulator ground-truth camera pose (offline
   oracle, never used online), which isolates pose contribution;
D. thickness: signed offsets of accumulated points to the GT surface, binned in
   5 cm cells; spread across frames = surface thickening.

GT is read offline only; nothing here writes into the online stack.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GT_PATH = ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
GT_LIFT_M = 0.45


def _matrix(value) -> np.ndarray:
    if isinstance(value, dict) and "matrix_to_from" in value:
        return np.asarray(value["matrix_to_from"], dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def _as_transform(matrix):
    return np.asarray(matrix, dtype=np.float64)


def _masked_depth(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.where(mask, depth, 0.0).astype(np.float32)
    out[~np.isfinite(out)] = 0.0
    return out


def _fusion_cloud(frames, key: str):
    from m2b.mapping.voxel_map import MapSpec, VoxelMap

    first = frames[0]["map_before"]
    lo = np.asarray(first["lo"], dtype=np.float64)
    dims = np.asarray(first["dims"], dtype=np.int64)
    res = float(np.asarray(first["res"]).reshape(-1)[0])
    hi = lo + dims * res
    vmap = VoxelMap(spec=MapSpec(res=res), bounds=[lo - res, hi + res])
    per_frame_points = []
    for frame in frames:
        depth = _masked_depth(frame["depth"], frame["mask"])
        matrix = frame["poses"][key]
        if matrix is None:
            per_frame_points.append(None)
            continue
        vmap.update(depth, _as_transform(matrix), frame["K"])
        per_frame_points.append(frame["cloud_target_world"])
    return vmap, per_frame_points


def _signed_offsets(points: np.ndarray, mesh) -> np.ndarray:
    from trimesh.proximity import closest_point

    closest, distance, face_ids = closest_point(mesh, points)
    normals = np.asarray(mesh.face_normals)[face_ids]
    vec = points - closest
    sign = np.sign(np.einsum("ij,ij->i", vec, normals))
    sign[sign == 0] = 1.0
    return distance * sign


def _thickness(points: np.ndarray, mesh, cell_m: float = 0.05) -> dict:
    offsets = _signed_offsets(points, mesh)
    keys = np.floor(points / cell_m).astype(np.int64)
    flat = keys @ np.array([1_000_000, 1_000, 1], dtype=np.int64)
    order = np.argsort(flat)
    flat_sorted = flat[order]
    offsets_sorted = offsets[order]
    bounds = np.flatnonzero(np.diff(flat_sorted)) + 1
    groups = np.split(offsets_sorted, bounds)
    spreads = [float(g.max() - g.min()) for g in groups if g.size >= 8]
    spreads = np.asarray(spreads, dtype=np.float64)
    return {
        "cells": int(spreads.size),
        "thickness_median_m": round(float(np.median(spreads)), 6) if spreads.size else None,
        "thickness_p90_m": round(float(np.percentile(spreads, 90)), 6) if spreads.size else None,
        "offset_abs_median_m": round(float(np.median(np.abs(offsets))), 6) if offsets.size else None,
        "offset_abs_p90_m": round(float(np.percentile(np.abs(offsets), 90)), 6) if offsets.size else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--out", default="runs/m4_2_1/e3")
    args = parser.parse_args()

    from offline_eval.metrics import closest_points_on_mesh, load_gt_mesh

    frames_dir = ROOT / args.frames
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    mesh = load_gt_mesh(GT_PATH, lift_m=GT_LIFT_M)

    frames = []
    for frame_dir in sorted(frames_dir.glob("frame_*")):
        meta_path = frame_dir / "meta.json"
        if not meta_path.exists() or not (frame_dir / "depth.npy").exists():
            continue
        poses = json.loads((frame_dir / "poses.json").read_text(encoding="utf-8"))
        cloud_path = frame_dir / "cloud_frame_target_world.npz"
        if not cloud_path.exists():
            continue
        frames.append(
            {
                "name": frame_dir.name,
                "depth": np.load(frame_dir / "depth.npy"),
                "mask": np.load(frame_dir / "target_mask.npy"),
                "intrinsics": _intrinsics(json.loads((frame_dir / "intrinsics.json").read_text(encoding="utf-8"))),
                "K": _intrinsics(json.loads((frame_dir / "intrinsics.json").read_text(encoding="utf-8"))).K,
                "poses": {
                    "mapping": _matrix(poses["mapping"]),
                    "actual": _matrix(poses["actual"]),
                    "planned": _matrix(poses["planned"]),
                    "ground_truth": _matrix(poses["ground_truth"]) if poses.get("ground_truth") else None,
                },
                "cloud_target_world": np.load(cloud_path)["points"].astype(np.float64),
                "map_before": np.load(frames_dir / f"{frame_dir.name}_map_before.npz"),
                "map_after": np.load(frames_dir / f"{frame_dir.name}_map_after.npz"),
                "cloud_after": np.load(frames_dir / f"{frame_dir.name}_cloud_after.npz")["points"].astype(np.float64),
                "meta": json.loads(meta_path.read_text(encoding="utf-8")),
                "family": json.loads(meta_path.read_text(encoding="utf-8")).get("family"),
                "family": (
                    json.loads(meta_path.read_text(encoding="utf-8")).get("family")
                    or json.loads(meta_path.read_text(encoding="utf-8")).get("candidate_family")
                ),
            }
        )
    if not frames:
        raise SystemExit("no frames with depth + cloud found")

    print(f"[e3] frames: {len(frames)}", flush=True)
    result: dict = {"frames": len(frames), "duration_s": 0.0}

    # A: independent accuracy
    independent = []
    for frame in frames:
        dist, _, _ = closest_points_on_mesh(mesh, frame["cloud_target_world"])
        independent.append(
            {
                "frame": frame["name"],
                "points": int(len(dist)),
                "accuracy_median_m": round(float(np.median(dist)), 6),
                "accuracy_p90_m": round(float(np.percentile(dist, 90)), 6),
                "precision_2cm": round(float((dist <= 0.02).mean()), 4),
            }
        )
    result["independent"] = {
        "frames": len(independent),
        "accuracy_median_m": _median([r["accuracy_median_m"] for r in independent]),
        "accuracy_p90_m": _median([r["accuracy_p90_m"] for r in independent]),
        "precision_2cm": _median([r["precision_2cm"] for r in independent]),
    }

    # B/C: sequential fusion with mapping pose and GT pose
    for key, label in (("mapping", "sequential_mapping_pose"), ("ground_truth", "sequential_gt_pose")):
        if key == "ground_truth" and any(f["poses"]["ground_truth"] is None for f in frames):
            result[label] = {"skipped": "ground_truth pose missing"}
            continue
        vmap, _ = _fusion_cloud(frames, key)
        cloud = np.asarray(vmap.surface_points(), dtype=np.float64)
        dist, _, _ = closest_points_on_mesh(mesh, cloud)
        result[label] = {
            "points": int(len(cloud)),
            "surface_voxels": int(vmap.n_surface),
            "accuracy_median_m": round(float(np.median(dist)), 6),
            "accuracy_p90_m": round(float(np.percentile(dist, 90)), 6),
            "precision_2cm": round(float((dist <= 0.02).mean()), 4),
            **_thickness(cloud, mesh),
        }
        if key == "mapping":
            saved = frames[-1]["map_after"]
            result["reproduce_check"] = {
                "replayed_surface_voxels": int(vmap.n_surface),
                "saved_after_surface_voxels": int((np.asarray(saved["state"]) == 2).sum()),
            }
            np.save(out / "cloud_replay_mapping.npy", cloud)

    # D: per-frame offset spread at GT cells (surface thickening per frame set)
    offsets = []
    for frame in frames:
        pts = frame["cloud_target_world"]
        if len(pts) < 50:
            continue
        offsets.append(_signed_offsets(pts, mesh))
    if offsets:
        all_offsets = np.concatenate(offsets)
        result["offset_distribution"] = {
            "points": int(all_offsets.size),
            "median_abs_m": round(float(np.median(np.abs(all_offsets))), 6),
            "p90_abs_m": round(float(np.percentile(np.abs(all_offsets), 90)), 6),
            "bias_m": round(float(np.mean(all_offsets)), 6),
        }
    # Per-frame contribution quality: which voxels each view *adds* and how far
    # those voxel centres sit from the GT surface (this is what makes a cloud
    # thick, and it is what the coverage-count gain metric cannot see).
    contributions = []
    for frame in frames:
        before = np.asarray(frame["map_before"]["state"]) == 2
        after = np.asarray(frame["map_after"]["state"]) == 2
        new_idx = np.nonzero(after & ~before)[0]
        if not new_idx.size:
            continue
        lo = np.asarray(frame["map_before"]["lo"], dtype=np.float64)
        dims = np.asarray(frame["map_before"]["dims"], dtype=np.int64)
        res = float(frame["map_before"]["res"])
        centres = np.stack(np.unravel_index(new_idx, tuple(int(v) for v in dims)), axis=1)
        centres = lo[None, :] + (centres.astype(np.float64) + 0.5) * res
        dist, _, _ = closest_points_on_mesh(mesh, centres)
        family = frame.get("family") or "unknown"
        contributions.append(
            {
                "frame": frame["name"],
                "family": family,
                "new_voxels": int(new_idx.size),
                "median_m": round(float(np.median(dist)), 6),
                "bad_fraction_2cm": round(float((dist > 0.02).mean()), 4),
                **_thickness(centres, mesh),
            }
        )
    result["per_frame_contributions"] = contributions
    by_family: dict = {}
    for row in contributions:
        bucket = by_family.setdefault(
            row["family"], {"frames": 0, "new_voxels": 0, "bad_fraction_2cm": 0.0, "median_m": 0.0}
        )
        bucket["frames"] += 1
        bucket["new_voxels"] += row["new_voxels"]
        bucket["bad_fraction_2cm"] += row["bad_fraction_2cm"]
        bucket["median_m"] += row["median_m"]
    for bucket in by_family.values():
        frames_n = max(1, bucket["frames"])
        bucket["bad_fraction_2cm"] = round(bucket["bad_fraction_2cm"] / frames_n, 4)
        bucket["median_m"] = round(bucket["median_m"] / frames_n, 6)
    result["contribution_by_family"] = by_family

    # Accumulation curve: how the fused surface degrades as more frames arrive.
    growth = []
    for count in (1, 2, 4, 8, 12, 16, 24):
        if count > len(frames):
            break
        subset = frames[:count]
        vmap, _ = _fusion_cloud(subset, "mapping")
        cloud = np.asarray(vmap.surface_points(), dtype=np.float64)
        dist, _, _ = closest_points_on_mesh(mesh, cloud)
        thickness = _thickness(cloud, mesh)
        growth.append(
            {
                "frames": count,
                "surface_voxels": int(vmap.n_surface),
                "accuracy_median_m": round(float(np.median(dist)), 6),
                "accuracy_p90_m": round(float(np.percentile(dist, 90)), 6),
                "precision_2cm": round(float((dist <= 0.02).mean()), 4),
                "thickness_median_m": thickness.get("thickness_median_m"),
            }
        )
    result["accumulation_curve"] = growth

    # Family breakdown: fuse each candidate family subset separately.
    manifest_path = frames_dir / "manifest.json"
    families: dict[str, list[int]] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for index, frame in enumerate(frames):
            entry = next(
                (f for f in manifest.get("frames", []) if f.get("index") == index), {}
            ) or next(
                (f for f in manifest.get("frames", []) if f.get("candidate_id") == frame["meta"].get("candidate_id")), {}
            )
            family = entry.get("family") or "unknown"
            families.setdefault(family, []).append(index)
    family_result: dict = {}
    for family, indices in sorted(families.items()):
        subset = [frames[i] for i in indices]
        vmap, _ = _fusion_cloud(subset, "mapping")
        cloud = np.asarray(vmap.surface_points(), dtype=np.float64)
        dist, _, _ = closest_points_on_mesh(mesh, cloud)
        per_frame = []
        for frame in subset:
            d, _, _ = closest_points_on_mesh(mesh, frame["cloud_target_world"])
            per_frame.append(float(np.median(d)))
        family_result[family] = {
            "frames": len(subset),
            "frame_accuracy_median_m": round(float(np.median(per_frame)), 6),
            "surface_voxels": int(vmap.n_surface),
            "accuracy_median_m": round(float(np.median(dist)), 6),
            "accuracy_p90_m": round(float(np.percentile(dist, 90)), 6),
            "precision_2cm": round(float((dist <= 0.02).mean()), 4),
            **_thickness(cloud, mesh),
        }
    result["family_breakdown"] = family_result

    # E: does the saved fusion match our replay by geometry?
    if "reproduce_check" in result and (out / "cloud_replay_mapping.npy").exists():
        replay = np.load(out / "cloud_replay_mapping.npy")
        saved_cloud = frames[-1]["cloud_after"]
        if len(saved_cloud) and len(replay):
            from scipy.spatial import cKDTree

            d1, _ = cKDTree(saved_cloud).query(replay)
            result["reproduce_check"]["replay_to_saved_median_m"] = round(float(np.median(d1)), 6)
            result["reproduce_check"]["replay_to_saved_p90_m"] = round(float(np.percentile(d1, 90)), 6)

    (out / "e3_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [k for k in ("independent", "sequential_mapping_pose", "sequential_gt_pose") if k in result]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].bar([k.replace("_", "\n") for k in labels],
                [result[k].get("accuracy_median_m") or 0 for k in labels], color="tab:blue")
    axes[0].set_ylabel("median accuracy [m]")
    axes[0].set_title("A/B/C: single frame vs sequential fusion")
    axes[0].grid(alpha=0.3)
    axes[1].bar([k.replace("_", "\n") for k in labels],
                [result[k].get("thickness_median_m") or 0 for k in labels], color="tab:orange")
    axes[1].set_ylabel("median surface thickness [m]")
    axes[1].set_title("surface thickening (5 cm cells)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "e3_fusion.png", dpi=140)
    plt.close(fig)

    print(json.dumps(result, indent=2)[:2200])
    return 0


def _median(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return round(float(np.median(arr)), 6) if arr.size else None


def _intrinsics(payload: dict):
    from rgbd_recon.types import CameraIntrinsics

    return CameraIntrinsics(
        fx=payload["fx"], fy=payload["fy"], cx=payload["cx"], cy=payload["cy"],
        width=payload["width"], height=payload["height"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
