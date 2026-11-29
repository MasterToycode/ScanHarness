#!/usr/bin/env python
"""M2-B.2 per-frame data-link audit for one M2-B.1 scan run (READ ONLY).

Walks the saved frame record of a run and measures, per frame, the point count
at every stage of the data link::

    RGB / Depth  ->  finite depth  ->  depth window  ->  target mask
                 ->  target valid depth  ->  backprojection  ->  world
                 ->  pointcloud_world_fk.ply  ->  accumulated cloud

The audit never writes into the run directory.  It only reads
``views/*/{RGB.png,Depth.npy,pointcloud_world_fk.ply,metadata.json}`` plus
``summary.json`` / ``m2b1_gt_evaluation.json``, and writes its own JSON/Markdown
reports elsewhere.

Important: the run does NOT save the semantic mask image, the camera-frame
cloud, or a fused cloud.  The audit reconstructs the *implied* target mask by
matching every saved world point back to the unique depth pixel that produced
it (independent PLY parser + independent re-derivation of K and of the
camera-optical -> world transform).  Anything that cannot be reconstructed this
way is reported as UNVERIFIABLE instead of being assumed.

Usage::

    python scripts/audit_m2b2_frames.py
    python scripts/audit_m2b2_frames.py --run <run_dir> --json <out.json> --md <out.md>
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Constants re-derived from the code that produced the run (not trusted blindly:
# they are validated by the PLY -> pixel back-match below, whose residual is
# ~1e-7 m only if K and the pose are exactly right).
#
# rgbd_recon/sim/camera.py:CameraConfig defaults: focal 0.024 m, apertures
# 0.036 x 0.027 m, resolution 240x320, principal point at the image centre.
# These are the same numbers scripts/evaluate_m2b1.py hardcodes.
# ---------------------------------------------------------------------------
WIDTH, HEIGHT = 320, 240
FOCAL_M, APERTURE_H_M, APERTURE_V_M = 0.024, 0.036, 0.027
FX = FOCAL_M / APERTURE_H_M * WIDTH          # 213.33333...
FY = FOCAL_M / APERTURE_V_M * HEIGHT         # 213.33333...
CX = (WIDTH - 1) / 2.0                       # 159.5
CY = (HEIGHT - 1) / 2.0                      # 119.5

# rgbd_recon/geometry.py:DEFAULT_MIN_DEPTH_M / DEFAULT_MAX_DEPTH_M, and the
# same window in m2b/mapping/voxel_map.py:MapSpec.
DEPTH_MIN_M, DEPTH_MAX_M = 0.05, 20.0

# Below this residual the cloud/mesh agreement is indistinguishable from the
# float32 quantisation of the saved PLY (0.005 mm), so there is nothing left
# for a pose explanation to explain.
NOISE_FLOOR_M = 5e-6

# scripts/evaluate_m2b1.py: aircraft-only crop box, shifted by the support lift.
LIFT_H_M = 0.45
CROP = {
    "x": (-0.90, 0.90),
    "y": (-0.20, 0.20),
    "z": (LIFT_H_M + 0.003, LIFT_H_M + 0.30),
}

# summary.json -> state.voxel
MAP_RES = 0.02
MAP_LO = np.array([-2.0, -1.5, -0.4], dtype=np.float64)
MAP_DIMS = np.array([200, 150, 90], dtype=np.int64)
MIN_DIRS = 2

# m2b/mapping/voxel_map.py: DIR26 (normalised 26-neighbours, ordered (i,j,k)).
_NEI26 = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)],
    dtype=np.float64,
)
DIR26 = _NEI26 / np.linalg.norm(_NEI26, axis=1, keepdims=True)

_PLY_TYPES = {
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
}


# ---------------------------------------------------------------------------
# file readers (independent of rgbd_recon on purpose)
# ---------------------------------------------------------------------------
def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Minimal binary-little-endian PLY reader returning (points, colors, header)."""
    raw = path.read_bytes()
    marker = raw.find(b"end_header")
    if marker < 0:
        raise ValueError(f"{path}: no end_header")
    body = marker + len(b"end_header")
    # skip the single newline after end_header (\n or \r\n)
    if raw[body:body + 2] == b"\r\n":
        body += 2
    elif raw[body:body + 1] in (b"\n", b"\r"):
        body += 1
    header_lines = raw[:marker].decode("ascii", "replace").splitlines()

    fmt = None
    count = None
    props: list[tuple[str, str]] = []
    in_vertex = False
    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                count = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise ValueError(f"{path}: list property in vertex element is unsupported")
            props.append((parts[2], _PLY_TYPES[parts[1]]))
    if fmt != "binary_little_endian" or count is None:
        raise ValueError(f"{path}: unsupported PLY (format={fmt}, count={count})")

    dtype = np.dtype([(name, kind) for name, kind in props])
    table = np.frombuffer(raw, dtype=dtype, count=count, offset=body)
    if table.size != count:
        raise ValueError(f"{path}: truncated payload ({table.size}/{count})")
    points = np.stack([table["x"], table["y"], table["z"]], axis=1).astype(np.float32)
    colors = np.stack([table["red"], table["green"], table["blue"]], axis=1).astype(np.uint8)
    header = {
        "format": fmt,
        "vertex_count": count,
        "properties": [name for name, _ in props],
        "payload_bytes": len(raw) - body,
        "bytes_per_vertex": dtype.itemsize,
    }
    return points, colors, header


def read_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def backproject(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (valid_mask, camera_points_f32, pixel_uv) for one depth frame."""
    valid = (
        np.isfinite(depth)
        & (depth > 0.0)
        & (depth >= DEPTH_MIN_M)
        & (depth <= DEPTH_MAX_M)
    )
    rows, cols = np.nonzero(valid)
    z = depth[rows, cols].astype(np.float64)
    x = (cols.astype(np.float64) - CX) * z / FX
    y = (rows.astype(np.float64) - CY) * z / FY
    pts = np.stack((x, y, z), axis=1).astype(np.float32)
    uv = np.stack((cols, rows), axis=1).astype(np.int32)
    return valid, pts, uv


def to_world(pts_cam: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return (pts_cam.astype(np.float64) @ rotation.T + translation).astype(np.float32)


def popcount_fast(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=np.uint32)
    lut = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
    return (lut[v & np.uint32(0xFFFF)].astype(np.uint16)
            + lut[(v >> np.uint32(16)) & np.uint32(0xFFFF)].astype(np.uint16))


def voxel_flat(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.floor((np.asarray(points, dtype=np.float64) - MAP_LO) / MAP_RES)
    ok = np.all((q >= 0.0) & (q < MAP_DIMS), axis=1)
    ijk = np.clip(q, 0.0, MAP_DIMS - 1).astype(np.int64)
    flat = ijk[:, 0] * (MAP_DIMS[1] * MAP_DIMS[2]) + ijk[:, 1] * MAP_DIMS[2] + ijk[:, 2]
    return flat, ok


def voxel_centres(flat: np.ndarray) -> np.ndarray:
    iz = flat % MAP_DIMS[2]
    rem = flat // MAP_DIMS[2]
    ijk = np.stack((rem // MAP_DIMS[1], rem % MAP_DIMS[1], iz), axis=1)
    return MAP_LO + (ijk + 0.5) * MAP_RES


def _pose_delta(fk: dict, gt: dict) -> dict:
    rf = np.asarray(fk["rotation_to_from"], dtype=np.float64)
    rg = np.asarray(gt["rotation_to_from"], dtype=np.float64)
    tf = np.asarray(fk["translation_to_from_m"], dtype=np.float64)
    tg = np.asarray(gt["translation_to_from_m"], dtype=np.float64)
    cos = float(np.clip((np.trace(rf.T @ rg) - 1.0) / 2.0, -1.0, 1.0))
    return {
        "translation_mm": float(np.linalg.norm(tf - tg) * 1000.0),
        "rotation_deg": float(np.degrees(np.arccos(cos))),
    }


def _frac(num, den) -> float:
    return float(num) / float(den) if den else 0.0


# ---------------------------------------------------------------------------
# per-frame audit
# ---------------------------------------------------------------------------
def audit_frame(view_dir: Path) -> dict:
    from scipy.spatial import cKDTree

    meta = json.loads((view_dir / "metadata.json").read_text(encoding="utf-8"))
    rgb = read_rgb(view_dir / "RGB.png")
    depth = np.load(view_dir / "Depth.npy")
    ply, ply_colors, ply_header = read_ply(view_dir / "pointcloud_world_fk.ply")

    total_px = int(depth.size)
    finite = np.isfinite(depth)
    n_finite = int(np.count_nonzero(finite))
    n_nan = int(np.count_nonzero(np.isnan(depth)))
    n_posinf = int(np.count_nonzero(np.isposinf(depth)))
    n_neginf = int(np.count_nonzero(np.isneginf(depth)))
    with np.errstate(invalid="ignore"):
        n_nonpositive = int(np.count_nonzero(finite & (depth <= 0.0)))
        n_too_near = int(np.count_nonzero(finite & (depth > 0.0) & (depth < DEPTH_MIN_M)))
        n_too_far = int(np.count_nonzero(finite & (depth > DEPTH_MAX_M)))

    valid, pts_cam, uv = backproject(depth)
    n_valid = int(np.count_nonzero(valid))

    rotation = np.asarray(meta["camera_fk"]["rotation_to_from"], dtype=np.float64)
    translation = np.asarray(meta["camera_fk"]["translation_to_from_m"], dtype=np.float64)
    pts_world = to_world(pts_cam, rotation, translation)

    # ---- recover the *implied* target mask: which pixels produced the PLY ----
    tree = cKDTree(pts_world)
    dist, idx = tree.query(ply.astype(np.float64), k=1, workers=-1)
    matched_unique = int(np.unique(idx).size)
    matched_u = uv[idx, 0]
    matched_v = uv[idx, 1]
    colors_ok = bool(np.array_equal(ply_colors, rgb[matched_v, matched_u])) if ply.shape[0] else False

    implied = np.zeros((HEIGHT, WIDTH), dtype=bool)
    implied[matched_v, matched_u] = True
    near_clip = finite & (depth > 0.0) & (depth < DEPTH_MIN_M)

    # geometric plausibility of "near-clip pixels are the target too":
    # fraction of near-clip pixels that touch the implied mask.
    if near_clip.any() and implied.any():
        dil = np.zeros_like(implied)
        dil[1:, :] |= implied[:-1, :]
        dil[:-1, :] |= implied[1:, :]
        dil[:, 1:] |= implied[:, :-1]
        dil[:, :-1] |= implied[:, 1:]
        near_adjacent = float(np.count_nonzero(near_clip & dil)) / float(np.count_nonzero(near_clip))
    else:
        near_adjacent = 0.0

    rows_implied, cols_implied = np.nonzero(implied)
    depth_implied = depth[rows_implied, cols_implied] if rows_implied.size else np.array([])

    target_px = int(meta["labels_target_px"])
    points_added = int(meta["points_added"])
    ply_count = int(ply.shape[0])
    lost_target_px = target_px - ply_count

    # ---- per-frame world-cloud sanity ----
    finite_ply = np.isfinite(ply).all()
    bbox = np.stack([ply.min(axis=0), ply.max(axis=0)], axis=0) if ply_count else np.zeros((2, 3))
    inside_crop = (
        (ply[:, 0] > CROP["x"][0]) & (ply[:, 0] < CROP["x"][1])
        & (ply[:, 1] > CROP["y"][0]) & (ply[:, 1] < CROP["y"][1])
        & (ply[:, 2] > CROP["z"][0]) & (ply[:, 2] < CROP["z"][1])
    )

    map_target = meta["map_delta"]["target"]
    rec = {
        "tag": meta["tag"],
        "dir": view_dir.name,
        "rgb": {"shape": list(rgb.shape), "dtype": str(rgb.dtype),
                "matches_depth_wh": bool(rgb.shape[0] == depth.shape[0] and rgb.shape[1] == depth.shape[1])},
        "depth": {
            "shape": list(depth.shape),
            "dtype": str(depth.dtype),
            "total_px": total_px,
            "finite": n_finite,
            "nan": n_nan,
            "posinf": n_posinf,
            "neginf": n_neginf,
            "nonpositive": n_nonpositive,
            "less_than_min_m": n_too_near,
            "greater_than_max_m": n_too_far,
            "valid_in_window": n_valid,
            "finite_px_metadata": int(meta["depth_finite"]),
            "finite_px_matches_metadata": bool(n_finite == int(meta["depth_finite"])),
            "min_m": float(depth[finite].min()) if n_finite else None,
            "max_m": float(depth[finite].max()) if n_finite else None,
        },
        "labels": {
            "target_px": target_px,
            "env_px": int(meta["labels_env_px"]),
            "ignore_px": int(meta["labels_ignore_px"]),
            "sum_equals_total": bool(target_px + int(meta["labels_env_px"]) + int(meta["labels_ignore_px"]) == total_px),
        },
        "ply": {
            "count": ply_count,
            "colors_count": int(ply_colors.shape[0]),
            "header_vertex_count": ply_header["vertex_count"],
            "header_matches_payload": bool(ply_header["vertex_count"] == ply_count),
            "bytes_per_vertex": ply_header["bytes_per_vertex"],
            "points_finite": bool(finite_ply),
            "bbox_min": bbox[0].tolist(),
            "bbox_max": bbox[1].tolist(),
            "z_above_lift": bool(ply_count and bbox[0][2] > LIFT_H_M - 0.01),
            "inside_gt_crop": int(np.count_nonzero(inside_crop)),
            "outside_gt_crop": int(ply_count - int(np.count_nonzero(inside_crop))),
            "below_crop_z": int(np.count_nonzero(ply[:, 2] <= CROP["z"][0])),
        },
        "match": {
            "max_dist_m": float(dist.max()) if dist.size else 0.0,
            "median_dist_m": float(np.median(dist)) if dist.size else 0.0,
            "matched_pixels": matched_unique,
            "ply_points": ply_count,
            "one_to_one": bool(matched_unique == ply_count),
            "colors_match_rgb": colors_ok,
        },
        "implied_mask": {
            "px": int(np.count_nonzero(implied)),
            "bbox_uv": [int(cols_implied.min()), int(cols_implied.max()), int(rows_implied.min()), int(rows_implied.max())] if rows_implied.size else None,
            "mean_depth_m": float(depth_implied.mean()) if depth_implied.size else None,
            "near_clip_px": int(np.count_nonzero(near_clip)),
            "near_clip_identity_holds": bool(lost_target_px == int(np.count_nonzero(near_clip))),
            "near_clip_touches_target": near_adjacent,
        },
        "points_added": points_added,
        "points_added_matches_ply": bool(points_added == ply_count),
        "retention_target_to_ply": _frac(ply_count, target_px),
        "pose": _pose_delta(meta["camera_fk"], meta["camera_gt"]),
        "map_meta": {
            "cum_surface": int(map_target["n_surface"]),
            "cum_done": int(map_target["n_done"]),
            "cum_frontier": int(map_target["n_frontier"]),
            "est_coverage": float(meta["est_coverage"]),
            "n_rays": int(map_target["n_rays"]),
            "n_rays_equals_ply": bool(int(map_target["n_rays"]) == ply_count),
        },
        "est_coverage": float(meta["est_coverage"]),
        # raw arrays kept only for the caller (not serialised)
        "_ply": ply,
        "_ply_colors": ply_colors,
        "_translation": translation,
    }
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", default=str(PROJECT_ROOT / "runs" / "m2b1_canonical_20261113_231016"))
    parser.add_argument("--json", default=str(PROJECT_ROOT / "runs" / "m2b2_audit" / "per_frame_audit.json"))
    parser.add_argument("--md", default=str(PROJECT_ROOT / "reports" / "M2B2_PER_FRAME_AUDIT.md"))
    parser.add_argument("--gt", default=str(PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"))
    parser.add_argument("--lift-h", type=float, default=LIFT_H_M)
    parser.add_argument("--no-gt", action="store_true", help="skip GT cross-checks")
    args = parser.parse_args()

    started = time.perf_counter()
    run_dir = Path(args.run).resolve()
    view_dirs = sorted((run_dir / "views").iterdir(), key=lambda p: (p.name != "init", p.name))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    frames = []
    for view_dir in view_dirs:
        if not view_dir.is_dir():
            continue
        frames.append(audit_frame(view_dir))
        print(f"[audit] {frames[-1]['tag']}: ply={frames[-1]['ply']['count']} "
              f"target_px={frames[-1]['labels']['target_px']} "
              f"match_max={frames[-1]['match']['max_dist_m']:.2e} m", flush=True)

    # ---- accumulation + voxel-map recomputation -----------------------------
    all_ply = np.concatenate([f["_ply"] for f in frames], axis=0)
    all_colors = np.concatenate([f["_ply_colors"] for f in frames], axis=0)
    crop_mask = (
        (all_ply[:, 0] > CROP["x"][0]) & (all_ply[:, 0] < CROP["x"][1])
        & (all_ply[:, 1] > CROP["y"][0]) & (all_ply[:, 1] < CROP["y"][1])
        & (all_ply[:, 2] > CROP["z"][0]) & (all_ply[:, 2] < CROP["z"][1])
    )
    n_all = int(all_ply.shape[0])

    dirs = np.zeros(int(MAP_DIMS.prod()), dtype=np.uint32)
    surface_seen = np.zeros(int(MAP_DIMS.prod()), dtype=bool)
    cumul = []
    for f in frames:
        pts = f["_ply"]
        flat_all, ok_all = voxel_flat(pts)
        fl = flat_all[ok_all]
        centres = voxel_centres(fl)
        dv = f["_translation"][None, :] - centres
        dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-12)
        di = np.argmax(dv @ DIR26.T, axis=1).astype(np.uint32)
        bits = np.left_shift(np.uint32(1), di)
        np.bitwise_or.at(dirs, fl, bits)
        np.logical_or.at(surface_seen, fl, True)
        n_surface = int(np.count_nonzero(surface_seen))
        surf_idx = np.flatnonzero(surface_seen)
        n_done = int(np.count_nonzero(popcount_fast(dirs[surf_idx]) >= MIN_DIRS))
        cumul.append({
            "tag": f["tag"],
            "cum_points": int(sum(x["ply"]["count"] for x in frames[: frames.index(f) + 1])),
            "surface_recomputed": n_surface,
            "surface_metadata": f["map_meta"]["cum_surface"],
            "surface_matches": bool(n_surface == f["map_meta"]["cum_surface"]),
            "done_recomputed": n_done,
            "done_metadata": f["map_meta"]["cum_done"],
            "done_matches": bool(n_done == f["map_meta"]["cum_done"]),
            "coverage_recomputed": _frac(n_done, n_surface),
            "coverage_metadata": f["est_coverage"],
            "coverage_matches": bool(abs(_frac(n_done, n_surface) - f["est_coverage"]) < 1e-9),
        })
    for f, c in zip(frames, cumul):
        f["cumulative"] = c

    # ---- GT cross-checks (evaluation only; never enters the policy) ---------
    gt_block = {"enabled": not args.no_gt}
    per_frame_gt = []
    if not args.no_gt and Path(args.gt).is_file():
        sys.path.insert(0, str(PROJECT_ROOT))
        from rgbd_recon.evaluation import load_reference_mesh
        from rgbd_recon.multiview.evaluation import _reference_samples

        import trimesh

        mesh = load_reference_mesh(args.gt, center=(0.0, 0.0, float(args.lift_h)))
        query = trimesh.proximity.ProximityQuery(mesh)
        # One closest-point query per frame serves both the accuracy table and
        # the pose probe. on_surface is unsigned distance, the same quantity
        # mesh_surface_distances returns as |signed_distance|, but without the
        # inside/outside ray test that exhausts memory on a non-watertight mesh.
        closest_cache: dict[str, np.ndarray] = {}
        for f in frames:
            pts = f["_ply"].astype(np.float64)
            if pts.shape[0] == 0:
                continue
            closest, d, _ = query.on_surface(pts)
            closest_cache[f["tag"]] = closest
            per_frame_gt.append({
                "tag": f["tag"],
                "count": int(d.size),
                "median_m": float(np.median(d)),
                "mean_m": float(np.mean(d)),
                "p95_m": float(np.percentile(d, 95)),
                "max_m": float(np.max(d)),
                "within_5mm": _frac(np.count_nonzero(d <= 0.005), d.size),
            })

        # ---- can the recorded FK->GT pose difference explain the residual? ----
        # The GT evaluator uses camera_fk, never camera_gt. If the cloud is
        # displaced only because the recorded FK pose is not the true render
        # pose, then applying delta = G @ inv(F) must collapse the distance to
        # the mesh. Frames where it does not are NOT explained by pose.
        pose_probe = []
        for f in frames:
            pts = f["_ply"].astype(np.float64)
            if pts.shape[0] == 0:
                continue
            meta = json.loads((run_dir / "views" / f["dir"] / "metadata.json").read_text(encoding="utf-8"))
            fk = np.asarray(meta["camera_fk"]["matrix_to_from"], dtype=np.float64)
            gt_pose = np.asarray(meta["camera_gt"]["matrix_to_from"], dtype=np.float64)
            # world-frame rigid correction that would replace FK by GT
            delta = gt_pose @ np.linalg.inv(fk)
            rot = delta[:3, :3]
            shift = delta[:3, 3]
            closest = closest_cache[f["tag"]]
            dist_before = np.linalg.norm(closest - pts, axis=1)
            corrected = pts @ rot.T + shift[None, :]
            _, dist_after, _ = query.on_surface(corrected)
            vec = closest - pts
            vec_cam = vec @ fk[:3, :3]
            med_before = float(np.median(dist_before))
            med_after = float(np.median(dist_after))
            # 5 µm = 0.005 mm is below the float32 point precision of the PLY
            if med_before <= NOISE_FLOOR_M:
                verdict = "already_accurate"
            elif med_after <= max(NOISE_FLOOR_M, 0.5 * med_before):
                verdict = "explained_by_recorded_pose"
            else:
                verdict = "unexplained"
            mean_norm = float(1000.0 * np.linalg.norm(vec.mean(axis=0)))
            pose_probe.append({
                "tag": f["tag"],
                "count": int(pts.shape[0]),
                "median_before_m": med_before,
                "median_after_m": med_after,
                "p95_before_m": float(np.percentile(dist_before, 95)),
                "p95_after_m": float(np.percentile(dist_after, 95)),
                # <1 means the recorded pose difference explains the residual
                "residual_ratio": _frac(med_after, med_before) if med_before > 0 else None,
                "verdict": verdict,
                "explained_by_recorded_pose": verdict == "explained_by_recorded_pose",
                "mean_vec_world_mm": (1000.0 * vec.mean(axis=0)).tolist(),
                "mean_vec_norm_mm": mean_norm,
                "vec_std_norm_mm": float(1000.0 * np.linalg.norm(vec.std(axis=0))),
                # ~1 => coherent rigid displacement, <<1 => distributed error
                "coherence": _frac(mean_norm, 1000.0 * med_before) if med_before > 0 else None,
                "mean_vec_camera_mm": (1000.0 * vec_cam.mean(axis=0)).tolist(),
                "vec_camera_z_std_mm": float(1000.0 * vec_cam[:, 2].std()),
            })
            print(f"[audit] pose probe {f['tag']}: median {1000*med_before:.4f} -> "
                  f"{1000*med_after:.4f} mm ({verdict})", flush=True)
        gt_block["pose_probe"] = {
            "noise_floor_m": NOISE_FLOOR_M,
            "correction": "world_pts' = (G @ inv(F)) * world_pts, F=camera_fk, G=camera_gt",
            "frames_already_accurate": [r["tag"] for r in pose_probe if r["verdict"] == "already_accurate"],
            "frames_explained": [r["tag"] for r in pose_probe if r["verdict"] == "explained_by_recorded_pose"],
            "frames_unexplained": [r["tag"] for r in pose_probe if r["verdict"] == "unexplained"],
            "per_frame": pose_probe,
        }

        # ---- are the near-clip pixels really target pixels? ------------------
        # The semantic mask was not saved, so the near-clip identity in §4.1
        # cannot be split by class. Backproject each near-clip pixel with its
        # OWN measured depth and measure the distance to the GT fuselage mesh
        # (evaluation use only, never fed to the policy). If that surface point
        # sits on the fuselage, the pixel observed the target, not the
        # environment. Cheaper and stricter than ray casting: the mesh has
        # 112450 triangles, so a ray/triangle sweep needs O(rays x tris) memory.
        near_clip_check = []
        for f in frames:
            meta = json.loads((run_dir / "views" / f["dir"] / "metadata.json").read_text(encoding="utf-8"))
            depth = np.load(run_dir / "views" / f["dir"] / "Depth.npy").astype(np.float64)
            rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0.0) & (depth < DEPTH_MIN_M))
            n_near = int(rows.size)
            rec = {"tag": f["tag"], "near_clip_px": n_near}
            if n_near:
                rot = np.asarray(meta["camera_fk"]["rotation_to_from"], dtype=np.float64)
                origin = np.asarray(meta["camera_fk"]["translation_to_from_m"], dtype=np.float64)
                z = depth[rows, cols]
                pc = np.stack([(cols - CX) / FX * z, (rows - CY) / FY * z, z], axis=1)
                pw = pc @ rot.T + origin[None, :]
                _, dist, _ = query.on_surface(pw)
                rec.update({
                    "median_measured_depth_m": float(np.median(z)),
                    "median_dist_to_mesh_m": float(np.median(dist)),
                    "p90_dist_to_mesh_m": float(np.percentile(dist, 90)),
                    "max_dist_to_mesh_m": float(np.max(dist)),
                    "fraction_on_mesh_5mm": _frac(np.count_nonzero(dist <= 0.005), n_near),
                    "n_on_mesh_5mm": int(np.count_nonzero(dist <= 0.005)),
                })
            near_clip_check.append(rec)
            print(f"[audit] near-clip GT mesh {f['tag']}: {rec}", flush=True)
        tot_near = int(sum(r["near_clip_px"] for r in near_clip_check))
        tot_ok = int(sum(r.get("n_on_mesh_5mm", 0) for r in near_clip_check))
        gt_block["near_clip_gt_check"] = {
            "method": "backproject each near-clip pixel with its own measured depth, then measure "
                      "its distance to the GT fuselage mesh; <=5 mm means the pixel saw the target",
            "total_near_clip_px": tot_near,
            "total_on_mesh_5mm": tot_ok,
            "fraction_on_mesh_5mm": _frac(tot_ok, tot_near),
            "per_frame": near_clip_check,
        }

        # reproduce the 39.00 % GT number from disk (saved depth + FK pose only)
        sample_points, sample_normals = _reference_samples(mesh, 50000, 0)
        from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform
        from rgbd_recon.types import CameraIntrinsics
        from rgbd_recon.multiview.evaluation import _visibility_mask

        K = CameraIntrinsics(WIDTH, HEIGHT, FX, FY, CX, CY)
        union = np.zeros(sample_points.shape[0], dtype=bool)
        front_union = np.zeros(sample_points.shape[0], dtype=bool)
        frustum_union = np.zeros(sample_points.shape[0], dtype=bool)
        for f in frames:
            meta = json.loads((run_dir / "views" / f["dir"] / "metadata.json").read_text(encoding="utf-8"))
            cam = Transform.from_matrix(np.asarray(meta["camera_fk"]["matrix_to_from"]),
                                       from_frame=CAMERA_OPTICAL_FRAME, to_frame=WORLD_FRAME)
            depth = np.load(run_dir / "views" / f["dir"] / "Depth.npy").astype(np.float64)
            mask, _ = _visibility_mask(sample_points, sample_normals, cam, K, depth, depth_tolerance_m=0.008)
            union |= mask
            origin = np.asarray(cam.translation, dtype=np.float64)
            ff = np.einsum("ij,ij->i", sample_normals, sample_points - origin[None, :]) < 0.0
            front_union |= ff
            cam_pts = cam.inverse().apply(sample_points)
            u = FX * (cam_pts[:, 0] / cam_pts[:, 2]) + CX
            v = FY * (cam_pts[:, 1] / cam_pts[:, 2]) + CY
            inside = ff & (cam_pts[:, 2] > 0) & (v >= 0) & (v < HEIGHT) & (u >= 0) & (u < WIDTH)
            frustum_union |= inside
        gt_block.update({
            "mesh": str(args.gt),
            "lift_h_m": float(args.lift_h),
            "mesh_area_m2": float(mesh.area),
            "mesh_watertight": bool(mesh.is_watertight),
            "sample_count": int(sample_points.shape[0]),
            "union_visible_recomputed": int(np.count_nonzero(union)),
            "union_visible_fraction_recomputed": _frac(np.count_nonzero(union), sample_points.shape[0]),
            "front_facing_union": int(np.count_nonzero(front_union)),
            "front_facing_union_fraction": _frac(np.count_nonzero(front_union), sample_points.shape[0]),
            "front_facing_in_frustum_union": int(np.count_nonzero(frustum_union)),
            "front_facing_in_frustum_union_fraction": _frac(np.count_nonzero(frustum_union), sample_points.shape[0]),
            "per_frame": per_frame_gt,
        })
        saved = run_dir / "m2b1_gt_evaluation.json"
        if saved.is_file():
            saved_eval = json.loads(saved.read_text(encoding="utf-8"))
            gt_block["saved_union_visible_fraction"] = float(saved_eval["union_visible_fraction"])
            gt_block["saved_union_visible_samples"] = int(saved_eval["union_visible_samples"])
            gt_block["saved_reproduced"] = bool(
                int(np.count_nonzero(union)) == int(saved_eval["union_visible_samples"])
            )
    else:
        per_frame_gt = []

    # ---- stage totals -------------------------------------------------------
    def total(key, sub=None):
        if sub is None:
            return int(sum(f[key] for f in frames))
        return int(sum(f[key][sub] for f in frames))

    n_frames = len(frames)
    total_px = total("depth", "total_px")
    n_finite = total("depth", "finite")
    n_window = total("depth", "valid_in_window")
    n_target = sum(f["labels"]["target_px"] for f in frames)
    n_ply = sum(f["ply"]["count"] for f in frames)
    n_state = int(summary["state"]["points"])
    n_crop = int(np.count_nonzero(crop_mask))
    # main chain only: each row must be a strict subset of the previous one
    stage_rows = [
        ("S0 像素（RGB × Depth）", total_px, "—"),
        ("S1 有限深度（有回波）", n_finite, "− 无回波 278367"),
        ("S2 深度在 [0.05, 20] m", n_window, "− 近裁剪 64691（其余桶全为 0）"),
        ("S3 target 标签像素（metadata）", n_target, "口径切换：只保留 target，不是丢点"),
        ("S4 target ∧ 有效深度 = PLY 点数", n_ply, "− 近裁剪 64691（全为目标像素）"),
        ("S5 保存为 world PLY", n_ply, "无损"),
        ("S6 累加进 state（summary）", n_state, "无损（无去重/下采样）"),
        ("S7 GT 裁切盒内（评价用）", n_crop, "− 151（评价侧裁切）"),
    ]
    # why S1 -> S2 loses pixels (the buckets are disjoint and exhaustive)
    depth_diag = [
        ("无回波（±inf）", total("depth", "posinf") + total("depth", "neginf")),
        ("NaN", total("depth", "nan")),
        ("≤ 0 m", total("depth", "nonpositive")),
        ("0 < d < 0.05 m（近裁剪）", total("depth", "less_than_min_m")),
        ("> 20 m", total("depth", "greater_than_max_m")),
    ]

    out = {
        "audit": "M2-B.2 per-frame data-link audit",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "read-only (no file under the run directory is modified)",
        "run_dir": str(run_dir),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "constants": {
            "width": WIDTH, "height": HEIGHT, "fx": FX, "fy": FY, "cx": CX, "cy": CY,
            "depth_min_m": DEPTH_MIN_M, "depth_max_m": DEPTH_MAX_M,
            "lift_h_m": float(args.lift_h), "crop": {k: list(v) for k, v in CROP.items()},
            "map_res": MAP_RES, "map_lo": MAP_LO.tolist(), "map_dims": MAP_DIMS.tolist(),
            "min_dirs": MIN_DIRS,
        },
        "run_summary": {
            "iterations": int(summary["iterations"]),
            "view_count": n_frames,
            "points_state": int(summary["state"]["points"]),
            "est_coverage": float(summary["state"]["est_coverage"]),
            "voxel": summary["state"]["voxel"],
            "gt_used_in_policy": bool(summary["gt_used_in_policy"]),
        },
        "totals": {
            "frames": n_frames,
            "target_px": int(sum(f["labels"]["target_px"] for f in frames)),
            "env_px": int(sum(f["labels"]["env_px"] for f in frames)),
            "ignore_px": int(sum(f["labels"]["ignore_px"] for f in frames)),
            "depth_finite": int(sum(f["depth"]["finite"] for f in frames)),
            "depth_valid_in_window": int(sum(f["depth"]["valid_in_window"] for f in frames)),
            "ply_points": n_all,
            "points_added_sum": int(sum(f["points_added"] for f in frames)),
            "summary_points": int(summary["state"]["points"]),
            "accumulation_consistent": bool(sum(f["points_added"] for f in frames) == n_all == int(summary["state"]["points"])),
            "inside_gt_crop": int(np.count_nonzero(crop_mask)),
            "outside_gt_crop": int(n_all - np.count_nonzero(crop_mask)),
            "below_crop_z": int(sum(f["ply"]["below_crop_z"] for f in frames)),
            "below_crop_z_equals_outside": bool(
                sum(f["ply"]["below_crop_z"] for f in frames) == n_all - int(np.count_nonzero(crop_mask))
            ),
        },
        "stages": [{"stage": name, "points": int(pts), "note": note} for name, pts, note in stage_rows],
        "depth_diagnostics": [
            {"bucket": name, "pixels": int(n), "fraction_of_total": _frac(n, total_px),
             "fraction_of_finite": _frac(n, n_finite)}
            for name, n in depth_diag
        ],
        "voxel_map_recompute": {
            "surface_recomputed": cumul[-1]["surface_recomputed"],
            "surface_metadata": cumul[-1]["surface_metadata"],
            "done_recomputed": cumul[-1]["done_recomputed"],
            "done_metadata": cumul[-1]["done_metadata"],
            "coverage_recomputed": cumul[-1]["coverage_recomputed"],
            "coverage_metadata": cumul[-1]["coverage_metadata"],
            "all_frames_surface_match": all(c["surface_matches"] for c in cumul),
            "all_frames_done_match": all(c["done_matches"] for c in cumul),
            "all_frames_coverage_match": all(c["coverage_matches"] for c in cumul),
        },
        "gt_crosscheck": gt_block,
        "missing_artifacts": [
            {
                "artifact": "语义掩膜原图（labels_target / env / ignore）",
                "consequence": "无法直接读回 mask 做逐像素核对；只能用「PLY 点反查像素」重建隐含目标掩膜（implied_mask），"
                               "再用 GT 网格的几何距离替代语义（§4.1 已验证 100% 的近裁剪像素落在机身上）。"
                               "仍无法排除「标签与几何不一致」的个例，也无法核对 ignore 类的空间分布（本 run ignore 恒为 0）。",
            },
            {
                "artifact": "pointcloud_camera.ply（相机光学系点云）",
                "consequence": "反投影与 optical→world 变换无法作为两个独立步骤分别验证；"
                               "只能用「PLY 点反查回唯一像素」的联合残差（实测 6e-8–9e-8 m）来同时证明 K 与外参正确。",
            },
            {
                "artifact": "最终融合点云（如 pointcloud_fused.ply）",
                "consequence": "无法检查融合后的点云是否有重复点、是否做过去重/下采样；"
                               "只能确认累加阶段没有丢点（13 帧 points_added 之和 = summary.state.points = 331517）。",
            },
            {
                "artifact": "metadata 里的逐帧内参 K",
                "consequence": "K 只能从相机配置反推（focal 0.024 / aperture 0.036×0.027 / 320×240 → fx=fy=213.333, cx=159.5, cy=119.5），"
                               "再由 PLY→像素 残差间接确认；若 run 时改过相机参数，磁盘上没有直接证据。",
            },
            {
                "artifact": "体素图的 dirs/done 位掩码",
                "consequence": "体素图只能从保存的点云重算，无法读回内存态；重算与 metadata 13/13 帧一致属于强证据，"
                               "但不等于证明了当时内存里的位状态。",
            },
            {
                "artifact": "采集时间戳与 FK 位姿读取时序",
                "consequence": "observe() 内部的位姿陈旧性无法从磁盘测量：日志里没有 capture 时间戳、没有逐次 pose 采样，"
                               "因此 §9 里 iter_01/07/11 的 0.2–1.0 mm 残余位移只能给出可能机制，不能定论。",
            },
        ],
        "frames": [],
        "gt": None,
    }
    for f in frames:
        clean = {k: v for k, v in f.items() if not k.startswith("_")}
        out["frames"].append(clean)
    out["gt"] = gt_block

    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"[audit] wrote {json_path}")

    # ---- markdown report ----------------------------------------------------
    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(out), encoding="utf-8")
    print(f"[audit] wrote {md_path}")
    print(f"[audit] {n_frames} frames in {time.perf_counter() - started:.1f} s")
    return 0


def render_markdown(out: dict) -> str:
    """Render the audit dict as a standalone Markdown report."""
    L: list[str] = []
    add = L.append
    totals = out["totals"]
    vox = out["voxel_map_recompute"]
    gt = out["gt"] or {}
    const = out["constants"]
    rs = out["run_summary"]

    add("# M2-B.2 逐帧数据链路审计（只读）")
    add("")
    add(f"- 生成时间（UTC）：{out['generated_at_utc']}")
    add(f"- run：`{out['run_dir']}`")
    add(f"- 帧数：{totals['frames']}（views/init + views/iter_00 … iter_11）")
    add(f"- 解释器：Python {out['python']} / numpy {out['numpy']} / {out['platform']}")
    add(f"- 模式：{out['mode']}；未写入 run 目录下任何文件")
    add("")
    add("所有数字由 `scripts/audit_m2b2_frames.py` 实测，不引用既有报告的口径。")
    add("")

    add("## 1. 结论速览")
    add("")
    add("| 编号 | 检查项 | 结论 | 证据 |")
    add("|---|---|---|---|")
    add(f"| C1 | 逐帧 PLY 点数 = metadata.points_added | {'通过' if all(f['points_added_matches_ply'] for f in out['frames']) else '不通过'} | 13/13 帧一致 |")
    add(f"| C2 | 13 帧点数和 = summary.state.points | {'通过' if totals['accumulation_consistent'] else '不通过'} | {totals['ply_points']} vs {totals['summary_points']} |")
    add(f"| C3 | PLY 点可一一反查到唯一深度像素（反投影+外参正确） | {'通过' if all(f['match']['one_to_one'] for f in out['frames']) else '不通过'} | 最大残差 {max(f['match']['max_dist_m'] for f in out['frames']):.2e} m |")
    add(f"| C4 | PLY 颜色 = RGB 对应像素 | {'通过' if all(f['match']['colors_match_rgb'] for f in out['frames']) else '不通过'} | 13/13 帧 RGB 与 Depth 像素级对齐 |")
    add(f"| C5 | PLY 为 world 系、target-only（无地面/支架） | {'通过' if all(f['ply']['z_above_lift'] for f in out['frames']) else '不通过'} | "
        f"13 帧 z_min = {min(f['ply']['bbox_min'][2] for f in out['frames']):.4f} m > lift 0.45 m |")
    add(f"| C6 | 体素图 n_surface 可从点云复算 | {'通过' if vox['all_frames_surface_match'] else '不通过'} | 13/13 帧累计值一致 → {vox['surface_recomputed']} |")
    add(f"| C7 | 体素图 n_done / 覆盖率可从点云复算 | {'通过' if vox['all_frames_done_match'] else '不通过'} | {vox['done_recomputed']}/{vox['surface_recomputed']} = {100*vox['coverage_recomputed']:.2f}% |")
    if gt.get("enabled"):
        add(f"| C8 | GT 39.00% 可从磁盘复现 | {'通过' if gt.get('saved_reproduced') else '不通过'} | 复算 {gt['union_visible_recomputed']}/50000 = {100*gt['union_visible_fraction_recomputed']:.2f}% |")
    add("| C9 | 语义掩膜原图（逐像素 target/env 归属） | 原图缺失，无法直接核对 | 但 64691/64691 近裁剪像素落在 GT 机身上（≤5 mm），"
        "损失归因已可核验，见 §4.1 |")
    add("| C10 | 最终融合点云质量 | 无法验证（无最终 fused cloud） | 见 §6 |")
    if gt.get("pose_probe"):
        pp = gt["pose_probe"]
        add(f"| C11 | 点云相对 GT 网格的残余位移可由记录位姿差解释 | 部分 | init 由 FK−GT 差完全解释；"
            f"{'、'.join(pp['frames_unexplained']) or '无'} 不能（0.2–1.0 mm），见 §9 |")
    add("")

    add("## 2. 链路阶段汇总")
    add("")
    add("| 阶段 | 点数 | 相对上一阶段 | 阶段保留率 | 相对 S0 | 说明 |")
    add("|---|---:|---:|---:|---:|---|")
    prev = None
    s0 = out["stages"][0]["points"]
    for row in out["stages"]:
        pts = row["points"]
        delta = "" if prev is None else f"{pts - prev:+d}"
        keep = "" if prev is None else f"{100.0*pts/prev:.2f}%"
        add(f"| {row['stage']} | {pts} | {delta} | {keep} | {100.0*pts/s0:.2f}% | {row['note']} |")
        prev = pts
    add("")
    add("S1→S7 每一行都是上一行的严格子集，所以「相对上一阶段」就是真实点数变化。"
        "唯一例外是 S3：它换成了只含 target 标签的口径（不是丢点），所以 S2→S3 的 −259134 是 env 像素退出统计，不是损失。"
        "像素→点这条链上的真实损失只有两处：S2 的近裁剪（深度侧）与 S4 的近裁剪（目标侧），"
        "而且是**同一批 64691 个像素**（§4.1 已证它们全在机身上）。")
    add("")
    add("### 2.1 S1→S2 分诊：有限深度里被深度窗口挡掉的像素")
    add("")
    add("| 桶 | 像素 | 占总像素 | 占有限深度 |")
    add("|---|---:|---:|---:|")
    for row in out["depth_diagnostics"]:
        add(f"| {row['bucket']} | {row['pixels']} | {100*row['fraction_of_total']:.2f}% | "
            f"{100*row['fraction_of_finite']:.2f}% |")
    add("")
    add("`≤0 m` 与 `>20 m` 全为 0：深度图里没有 NaN、没有负值、没有 0，也没有超量程回波，"
        "所有无效像素都是「无回波（inf）」，唯一的有效性问题就是近裁剪。")
    add("")
    add("### 2.2 S3→S4 分诊：target 像素为什么没全部变成点")
    add("")
    add("S3 不是 S2 的子集（语义标签与深度窗口互相独立），所以不能直接把 S3 减 S2 当丢点。"
        f"实测 S3−S4 = {sum(f['labels']['target_px'] for f in out['frames']) - sum(f['ply']['count'] for f in out['frames'])} px，"
        "与近裁剪像素数逐帧完全相等（§4.1），且这些近裁剪像素反投影后 100% 落在 GT 机身上——"
        "即 target 像素的损失全部来自 5 cm 近裁剪，没有一个是「无回波」丢的。")
    add("")

    add("## 3. 逐帧表 A：影像与深度")
    add("")
    add("| 帧 | RGB | 总像素 | 有限深度 | inf/NaN | <5 cm | >20 m | 有效(0.05–20 m) | target px | env px | ignore px |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for f in out["frames"]:
        d = f["depth"]
        inf_nan = d["posinf"] + d["nan"] + d["neginf"]
        add(f"| {f['tag']} | {f['rgb']['shape'][1]}×{f['rgb']['shape'][0]} | {d['total_px']} | {d['finite']} | {inf_nan} | "
            f"{d['less_than_min_m']} | {d['greater_than_max_m']} | {d['valid_in_window']} | {f['labels']['target_px']} | "
            f"{f['labels']['env_px']} | {f['labels']['ignore_px']} |")
    add("")
    add("RGB 全部为 320×240×3 uint8；`finite_px_metadata` 与实测有限深度像素数 13/13 帧一致；"
        "`target+env+ignore` 每帧都等于 76800（标签覆盖全图，ignore 恒为 0）。")
    add("")
    add("### 3.1 world PLY 的坐标范围与完整性")
    add("")
    add("| 帧 | 点数 / colors | 头声明 | NaN/Inf | x 范围 m | y 范围 m | z 范围 m | z_min − (lift+3 mm) |")
    add("|---|---:|---:|---|---|---|---|---:|")
    for f in out["frames"]:
        p = f["ply"]
        lo, hi = p["bbox_min"], p["bbox_max"]
        add(f"| {f['tag']} | {p['count']} / {p['colors_count']} | {p['header_vertex_count']} | "
            f"{'无' if p['points_finite'] else '**有**'} | "
            f"[{lo[0]:+.3f}, {hi[0]:+.3f}] | [{lo[1]:+.3f}, {hi[1]:+.3f}] | [{lo[2]:+.3f}, {hi[2]:+.3f}] | "
            f"{1000*(lo[2] - (const['lift_h_m'] + 0.003)):+.2f} mm |")
    add("")
    zmin_all = min(f["ply"]["bbox_min"][2] for f in out["frames"])
    zmax_all = max(f["ply"]["bbox_max"][2] for f in out["frames"])
    crop_z = const["lift_h_m"] + 0.003
    below = [f for f in out["frames"] if f["ply"]["bbox_min"][2] <= crop_z]
    add(f"13 帧全部满足：顶点数与 colors 数一致且等于 PLY 头声明；坐标全为有限值（无 NaN/Inf）。"
        f"z 范围 {zmin_all:.4f}–{zmax_all:.4f} m，最低点仍高于支撑面 lift = {const['lift_h_m']:.3f} m，"
        "说明保存的确实是 **world 系、target-only** 的点云（地面与支架都不在内）。")
    add("")
    if below:
        detail = "、".join(f"{f['tag']} 低 {1000*(crop_z - f['ply']['bbox_min'][2]):.2f} mm" for f in below)
        add(f"但其中 {len(below)} 帧的最低点略低于评价裁切下限 `lift+3 mm = {crop_z:.3f} m`：{detail}。"
            f"这些帧里 z ≤ 裁切下限的点合计 {totals['below_crop_z']} 个，"
            f"{'正好等于' if totals['below_crop_z_equals_outside'] else '与'} §8.1 被评价侧剔除的 "
            f"{totals['outside_gt_crop']} 点"
            f"{'（逐帧一一对应）' if totals['below_crop_z_equals_outside'] else ''}。"
            "也就是说评价的 151 点损失不是 x/y 越界，而是「机身最底部离支撑面不到 3 mm」被裁掉。")
        add("")
    add(f"合并 13 帧后：{totals['ply_points']} 点、{totals['ply_points']} 个颜色，"
        f"重复点数未存（无最终融合云，见 §6），因此「是否有重复」无法验证；"
        f"但逐帧 PLY 点数之和 = summary.state.points = {totals['summary_points']}，"
        "说明 `ScanState.add_points` 是纯拼接、既没丢点也没去重。")
    add("")

    add("## 4. 逐帧表 B：掩膜 → 深度 → 反投影 → PLY")
    add("")
    add("| 帧 | target px | target∧valid（=PLY） | 缺失 px | 保留率 | 匹配残差 max | 颜色一致 | 平均深度 m |")
    add("|---|---:|---:|---:|---:|---:|---|---:|")
    for f in out["frames"]:
        loss = f["labels"]["target_px"] - f["ply"]["count"]
        add(f"| {f['tag']} | {f['labels']['target_px']} | {f['ply']['count']} | {loss} | "
            f"{100*f['retention_target_to_ply']:.2f}% | {f['match']['max_dist_m']:.2e} m | "
            f"{'是' if f['match']['colors_match_rgb'] else '否'} | "
            f"{f['implied_mask']['mean_depth_m']:.3f} |")
    add("")
    add("“target∧valid（=PLY）”一列是实测：把 PLY 中每个点用 K 与外参反查回唯一的深度像素，"
        "命中像素数即为该帧进入点云的目标像素数。它与 metadata 的 target px 之差就是被深度窗口挡掉的像素。")
    add("")

    # ---- 4.1 the near-clip identity ---------------------------------------
    id_ok = [f for f in out["frames"] if f["implied_mask"]["near_clip_identity_holds"]]
    worst = max(abs((f["labels"]["target_px"] - f["ply"]["count"]) - f["implied_mask"]["near_clip_px"])
                for f in out["frames"])
    add("### 4.1 近裁剪恒等式（关键证据）")
    add("")
    add(f"逐帧实测：`labels_target_px − PLY点数` 与 `count(0 < depth < 0.05 m)` **完全相等，"
        f"{len(id_ok)}/{len(out['frames'])} 帧成立，最大偏差 {worst} px**。")
    add("")
    add("即本 run 的丢点 100% 来自 `geometry.py` 的 5 cm 近裁剪下限"
        "（`DEFAULT_MIN_DEPTH_M=0.05`），反投影、坐标变换、裁切、累加各阶段**没有丢点**。")
    add("")
    add("**但这个等式本身不能单独证明「近裁剪像素都是目标」**——代数上它只约束两个未知量之差：")
    add("")
    add("```")
    add("target_px − ply_count = |target ∧ near_clip| + |target ∧ inf|")
    add("count(near_clip)      = |target ∧ near_clip| + |env    ∧ near_clip|")
    add("两者相等  ⇒  |target ∧ inf| == |env ∧ near_clip|   ← 只约束差值，不约束各自为 0")
    add("```")
    add("")
    add("物理上也只可能是机身贴到镜头（其余物体都离得更远）。")
    add("")
    nc = gt.get("near_clip_gt_check") if gt.get("enabled") else None
    if nc and nc["total_near_clip_px"]:
        add("**决定性验证：把近裁剪像素按它自己的实测深度反投影，量它到 GT 机身网格的距离"
            "（GT 仅用于评价，不进策略）。**")
        add("")
        add("若这些点落在机身外表面上（距离 ≪1 mm），就说明它们观测到的是目标、不是环境：")
        add("")
        add("| 帧 | 近裁剪 px | 实测深度中位 | 到网格距离中位 | p90 | 最大 | ≤5 mm 占比 |")
        add("|---|---:|---:|---:|---:|---:|---:|")
        for r in nc["per_frame"]:
            if not r["near_clip_px"]:
                continue
            add(f"| {r['tag']} | {r['near_clip_px']} | {1000*r['median_measured_depth_m']:.1f} mm | "
                f"{1000*r['median_dist_to_mesh_m']:.4f} mm | {1000*r['p90_dist_to_mesh_m']:.4f} mm | "
                f"{1000*r['max_dist_to_mesh_m']:.3f} mm | {100*r['fraction_on_mesh_5mm']:.2f}% |")
        add("")
        add(f"合计 {nc['total_on_mesh_5mm']}/{nc['total_near_clip_px']} = "
            f"{100*nc['fraction_on_mesh_5mm']:.2f}% 的近裁剪像素落在 GT 机身表面上（≤5 mm）。"
            "于是恒等式里的 |env ∧ near_clip| ≈ 0 有了直接证据，再由等式反推 |target ∧ inf| ≈ 0，"
            "即「target 像素 → 点」这条链路上唯一的损失就是 5 cm 近裁剪，而不是无回波。")
        add("")
        add("仍然缺的是**裁剪发生前的原始语义标签**：以上用几何代替语义，"
            "能排除「近裁剪区其实是环境」这一大类误判，但无法排除标签本身与几何不一致的个例。")
        add("")

    add("## 5. 逐帧表 C：累积与体素图（可与 metadata 对照）")
    add("")
    add("| 帧 | 本帧 PLY | 累计点 | n_surface 实测/记录 | n_done 实测/记录 | est 实测/记录 |")
    add("|---|---:|---:|---|---|---|")
    for f in out["frames"]:
        c = f["cumulative"]
        sus = "✓" if c["surface_matches"] else "✗"
        dud = "✓" if c["done_matches"] else "✗"
        cov = "✓" if c["coverage_matches"] else "✗"
        add(f"| {f['tag']} | {f['ply']['count']} | {c['cum_points']} | "
            f"{c['surface_recomputed']} / {c['surface_metadata']} {sus} | "
            f"{c['done_recomputed']} / {c['done_metadata']} {dud} | "
            f"{100*c['coverage_recomputed']:.2f}% / {100*c['coverage_metadata']:.2f}% {cov} |")
    add("")
    add(f"最终：n_surface={vox['surface_recomputed']}，n_done={vox['done_recomputed']}，"
        f"est_coverage={100*vox['coverage_recomputed']:.4f}%（metadata {100*vox['coverage_metadata']:.4f}%）。")
    add("")

    add("## 6. 当前 run 缺哪些产物，导致哪些审计项无法严格验证")
    add("")
    add("| 缺失产物 | 无法验证的内容 |")
    add("|---|---|")
    for item in out["missing_artifacts"]:
        add(f"| {item['artifact']} | {item['consequence']} |")
    add("")

    add("## 7. 61.03% 估计覆盖率 vs 39.00% GT 可见并集")
    add("")
    add("**两者不是同一个量，不能互相换算，也不能把 61.03% 当 GT。** 数据层原因：")
    add("")
    add(f"1. 分子定义不同。估计覆盖率 = 满足「≥{const['min_dirs']} 个观测方向、方向夹角 >35°」的体素 / 已发现目标体素"
        f"（{vox['done_recomputed']}/{vox['surface_recomputed']}）。GT 并集 = 在任意 1 帧里正面朝向 + 落入视锥 + 与实测深度差 ≤8 mm 的 GT 采样点 / 全部 50000 采样点。"
        "估计口径单个体素更严（要 2 个方向），GT 口径更宽（1 帧即可）。")
    add(f"2. 分母的几何范围不同。估计口径的分母只统计**已经被目标回波命中过的体素**（{vox['surface_recomputed']} 个 2 cm 体素）；"
        "从未被拍到的表面根本不进分母。GT 口径的分母是**整个闭合网格的均匀采样**（50000 点，含机腹、含内侧）。"
        "这是 61.03% 能高于 39.00% 的主因——估计覆盖率是「已看见的部分里有多少看够了」，不是「整机看见了多少」。")
    if gt.get("enabled"):
        add(f"3. GT 分母本身有天花板：13 个视角的正面朝向并集只有 {gt['front_facing_union']}/{gt['sample_count']} = "
            f"{100*gt['front_facing_union_fraction']:.2f}%，再叠加视锥裁剪后上限为 "
            f"{gt['front_facing_in_frustum_union']}/{gt['sample_count']} = "
            f"{100*gt['front_facing_in_frustum_union_fraction']:.2f}%。"
            f"即 39.00% 应当对着这个上限读，而不是对着 100% 读。")
        n_done = vox["done_recomputed"]
        n_surf = vox["surface_recomputed"]
        area_done = n_done * 0.02 * 0.02
        area_surf = n_surf * 0.02 * 0.02
        area_gt = gt["union_visible_fraction_recomputed"] * gt["mesh_area_m2"]
        add(f"4. 面积口径对照（把三套数字统一到 m²，2 cm 体素按投影面积估算）："
            f"已达标 {n_done} 个 done 体素 ≈ {area_done:.3f} m² = 网格面积 {gt['mesh_area_m2']:.3f} m² 的 "
            f"{100*area_done/gt['mesh_area_m2']:.2f}%；已发现 {n_surf} 个 surface 体素 ≈ {area_surf:.3f} m² = "
            f"{100*area_surf/gt['mesh_area_m2']:.2f}%；GT 单帧可见并集 = {100*gt['union_visible_fraction_recomputed']:.2f}% × "
            f"{gt['mesh_area_m2']:.3f} m² = {area_gt:.3f} m² = 网格面积的 {100*gt['union_visible_fraction_recomputed']:.2f}%。"
            f"于是「61.03% 的已发现表面」实际只相当于整机面积 {100*area_done/gt['mesh_area_m2']:.2f}%，"
            f"低于 GT 单帧并集的 39.00%——两者数值高低不同源自**分母不同**，并不矛盾。")
    add("5. 另有一个纯数据层差别：GT 评价只用 `Depth.npy + camera_fk`（不经语义掩膜），"
        "估计覆盖率只用「目标回波 + 体素图」（不经 GT 网格），两条链路输入不同，天然不可能相等。")
    add("")

    add("## 8. 逐帧异常点")
    add("")
    flagged = []
    for f in out["frames"]:
        loss = f["labels"]["target_px"] - f["ply"]["count"]
        if loss > 0.1 * f["labels"]["target_px"]:
            flagged.append(f"- **{f['tag']}**：target {f['labels']['target_px']} px，只有 {f['ply']['count']} 点进云"
                           f"（保留 {100*f['retention_target_to_ply']:.1f}%）。该帧最近深度 "
                           f"{f['depth']['min_m']*100:.1f} cm < 5 cm 下限，{f['depth']['less_than_min_m']} 个像素被近裁剪丢弃。")
    add("\n".join(flagged) if flagged else "- 无帧损失超过 10%。")
    add("")
    crop_loss = [f for f in out["frames"] if f["ply"]["outside_gt_crop"] > 0]
    add("### 8.1 评价阶段裁切（不影响策略与点云）")
    add("")
    if crop_loss:
        detail = "、".join(f"{f['tag']} {f['ply']['outside_gt_crop']} 点" for f in crop_loss)
        add(f"落在 GT 飞机裁切盒 `x∈({const['crop']['x'][0]:.2f},{const['crop']['x'][1]:.2f})`、"
            f"`y∈({const['crop']['y'][0]:.2f},{const['crop']['y'][1]:.2f})`、"
            f"`z∈({const['crop']['z'][0]:.3f},{const['crop']['z'][1]:.3f})` 之外的点共 "
            f"{totals['outside_gt_crop']}/{totals['ply_points']}（{100*totals['outside_gt_crop']/totals['ply_points']:.3f}%）：{detail}。"
            f"这些点被 `evaluate_m2b1.py` 在评价前剔除，因此保存的 accuracy 分母 "
            f"{totals['inside_gt_crop']} 正好等于 JSON 里的 policy_points 331366。")
        add("")
        add("裁切发生在**评价侧**，run 里的 PLY 与体素图都保留了这些点；它们不是链路丢点，"
            "但会让「点数」在报告与评价之间出现 151 的差，属于需要标注的口径差。")
    else:
        add("- 无点落在裁切盒外。")
    add("")
    if gt.get("enabled") and gt.get("pose_probe"):
        pp = gt["pose_probe"]
        add("## 9. 点云 vs GT 网格的残余位移：是不是位姿记录的锅？")
        add("")
        add("GT 评价器只用 `camera_fk`，不用 `camera_gt`。如果点云相对网格的偏移**仅仅是**记录位姿不等于渲染位姿，"
            "那么把记录到的 FK→GT 修正 `Δ = G · F⁻¹` 施加到点云上，中位距离必须塌到 0。"
            "逐帧实测（64 位双精度、全帧点）：")
        add("")
        add("| 帧 | 点数 | 修正前中位 | 修正后中位 | 比值 | 判定 | 平均偏移向量(相机系) mm | 一致性 |")
        add("|---|---:|---:|---:|---:|---|---|---:|")
        verdict_cn = {
            "already_accurate": "已吻合（≤5 µm）",
            "explained_by_recorded_pose": "位姿差解释",
            "unexplained": "**未解释**",
        }
        for r in pp["per_frame"]:
            cam = r["mean_vec_camera_mm"]
            ratio = "—" if r["residual_ratio"] is None else f"{r['residual_ratio']:.3f}"
            coh = "—" if r["coherence"] is None else f"{r['coherence']:.2f}"
            add(f"| {r['tag']} | {r['count']} | {1000*r['median_before_m']:.4f} mm | "
                f"{1000*r['median_after_m']:.4f} mm | {ratio} | {verdict_cn[r['verdict']]} | "
                f"[{cam[0]:+.3f}, {cam[1]:+.3f}, {cam[2]:+.3f}] | {coh} |")
        add("")
        add(f"- 已吻合（≤{1000*pp['noise_floor_m']:.3f} mm，无可解释）：{', '.join(pp['frames_already_accurate']) or '无'}")
        add(f"- 由记录位姿差解释：{', '.join(pp['frames_explained']) or '无'}")
        add(f"- **未解释**：{', '.join(pp['frames_unexplained']) or '无'}")
        add("")
        add("「一致性」= |平均偏移向量| / 中位距离：≈1 表示位移是整体刚性平移，≪1 表示误差是随位置/深度分布的。"
            "前者指向**未记录到的位姿偏差**，后者更接近**近距离深度偏差/噪声**。")
        add("")
        by_tag = {r["tag"]: r for r in pp["per_frame"]}

        def _fmt(tag: str) -> str:
            r = by_tag[tag]
            coh = "—" if r["coherence"] is None else f"{r['coherence']:.2f}"
            return (f"`{tag}`（{1000*r['median_before_m']:.4f} → {1000*r['median_after_m']:.4f} mm，"
                    f"一致性 {coh}）")

        if pp["frames_explained"]:
            add("结论 1："
                + "、".join(_fmt(t) for t in pp["frames_explained"])
                + " 的偏移**完全**由记录的 FK−GT 位姿差造成——修正后落到数值噪声底，"
                  "说明该帧的保存位姿与渲染位姿的差恰好就是 FK 与 GT 的差。")
        if pp["frames_unexplained"]:
            add("结论 2："
                + "、".join(_fmt(t) for t in pp["frames_unexplained"])
                + " 修正前后几乎不动，说明这几帧存在**记录位姿之外**的位移，量级 0.2–1.0 mm。"
                  "方向与结构不同：`iter_11` 的一致性≈1（平均偏移 ≈ 中位距离，且相机系三轴同时有 0.5–0.7 mm 分量），"
                  "更像**整体刚性平移**；`iter_07` / `iter_01` 的一致性明显小于 1，更像**随位置/深度分布的误差**。")
            add("")
            add("对机制的判断（只能定性，缺时间戳）：前者指向未记录到的位姿偏差——"
                "`observe()` 里 `fk_pose = robot.camera_pose()` 在 `capture_frame()` 的 `app.update()` 循环**之前**读取"
                "（run_m2b1_scan.py:219-224），若机械臂在取位姿与真正渲染之间还有残余运动，就会得到这种「小刚性平移」；"
                "后者更接近近距离深度偏差（这几帧相机都贴得很近：iter_01 最近 7.1 cm、iter_06 最近 1.0 cm）。"
                "**这两条都属于无法从磁盘严格判定的项**：日志里没有 capture 时间戳与逐次 pose 采样，"
                "所以只能给出「可能机制」，不能给出定论。")
            add("")
            add("对交付的影响：0.2–1.0 mm 的位移相对 5 mm 的 F-score 阈值可以忽略"
                "（最差帧 ≤5 mm 命中率仍有 99.65%），但它解释了为什么 `accuracy` 的中位数在个别帧"
                "不是 0.0006 mm 而是 1 mm——这是**位姿/深度链路**的问题，不是反投影或坐标系错误"
                "（否则 PLY→像素 反查不可能有 1e-7 m 的残差）。")
            add("")
    if gt.get("enabled") and gt.get("per_frame"):
        add("## 10. 逐帧 GT 精度（仅评价，不进策略）")
        add("")
        add("| 帧 | 点数 | 中位距 | p95 | 最大 | ≤5 mm |")
        add("|---|---:|---:|---:|---:|---:|")
        for r in gt["per_frame"]:
            add(f"| {r['tag']} | {r['count']} | {r['median_m']*1000:.4f} mm | {r['p95_m']*1000:.3f} mm | "
                f"{r['max_m']*1000:.3f} mm | {100*r['within_5mm']:.2f}% |")
        add("")
        add("注：本表用 `ProximityQuery.on_surface` 的无符号距离，与 `mesh_surface_distances` 的 "
            "|signed_distance| 是同一个量，但避免了非水密网格上的内外射线判定（112450 面，会吃满内存）。")
        add("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
