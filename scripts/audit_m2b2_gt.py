"""M2-B.2 - offline GT-surface visibility audit for an M2-B.1 canonical run.

Read-only audit.  The GT mesh is used **only** here, offline; nothing in this
module is imported by the online mapping/NBV path.  The script never writes to
the canonical run directory.

What it measures
----------------
1. Uniform GT surface sampling (default 50k, seed 0 - identical to
   ``rgbd_recon.multiview.evaluation``), then for every sample and every
   captured frame the *actual FK pose*, intrinsics, depth validity, frustum
   containment and occlusion are used to decide whether the sample was
   measurably observed.
2. Missing samples are attributed to A (never in frustum), B (aircraft
   self-occlusion), C (support-stand occlusion, real support-mesh depth
   buffer), D (in frustum, depth invalid) and O (other/unknown occluder:
   robot, ground, unrendered surface).  E (semantic mask error) and F
   (generated but lost) are audited separately from the per-frame target PLY
   pixel sets, with explicit "approximate / not directly verifiable" wording.
3. Six-direction and bottom coverage, by GT face-normal dominant axis (main
   definition) and by sample-position offset (secondary definition).
4. Heat maps: ``gt_visibility.png`` (per-sample visible view count) and
   ``gt_missing.png`` (loss class A/B/C/D/O + coverage summaries).
5. A validated VoxelMap rebuild from the per-frame target PLY pixels, to
   explain the map-side ``est_coverage`` = 61.03 % against the GT-side
   visible union = 39.00 %.

Usage
-----
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\audit_m2b2_gt.py
    ... --run-dir runs\\m2b1_canonical_20261113_231016 --out-dir runs\\m2b2_audit

The script is deterministic (seed 0).  It writes only inside ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

from m2b.mapping.voxel_map import SURFACE, MapSpec, VoxelMap  # noqa: E402
from rgbd_recon.evaluation import load_reference_mesh  # noqa: E402
from rgbd_recon.io import read_ply_binary  # noqa: E402
from rgbd_recon.multiview.evaluation import (  # noqa: E402
    _reference_samples,
    _visibility_mask,
)
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform  # noqa: E402
from rgbd_recon.types import CameraIntrinsics  # noqa: E402

# --------------------------------------------------------------------------- #
# Fixed inputs of the M2-B.1 canonical run (all verifiable from the run files)
# --------------------------------------------------------------------------- #
DEFAULT_RUN = PROJECT / "runs" / "m2b1_canonical_20261113_231016"
DEFAULT_OUT = PROJECT / "runs" / "m2b2_audit"
DEFAULT_GT = PROJECT / "assets" / "aircraft_fuselage_s3_gt.obj"
DEFAULT_SUPPORTS = PROJECT / "assets" / "m2b1" / "m2b1_supports.usd"
LIFT_H = 0.45                      # world z of the GT evaluation centre
WIDTH, HEIGHT = 320, 240
FX = FY = 213.33333333333334       # focal 0.024 m / aperture 0.036 (h) * 320
CX, CY = 159.5, 119.5
DEPTH_MIN_M = 0.05                 # reconstruct_frame(min_depth_m=0.05)
SAMPLE_COUNT = 50_000
SEED = 0
TAU = 0.004                        # m, "depth-consistent" / "blocked" band
TAU_EVAL = 0.008                   # m, the evaluator's depth tolerance
NN_COVER = 0.005                   # m, coverage distance threshold

# Map rebuild spec (identical to scripts/run_m2b1_scan.py)
MAP_BOUNDS = [[-1.8, -1.3, -0.2], [1.8, 1.3, 1.2]]
MAP_SPEC = MapSpec(res=0.02, min_dirs=2, min_angle_deg=35.0, pad=0.2)

# Loss classes
A_NEVER = 0
B_SELF = 1
C_SUPPORT = 2
D_DEPTH = 3
O_OTHER = 4
F_LOST = 5
COVERED = 6
CLASS_NAMES = {
    A_NEVER: "A_never_in_frustum",
    B_SELF: "B_self_occlusion",
    C_SUPPORT: "C_support_occlusion",
    D_DEPTH: "D_in_frustum_depth_invalid",
    O_OTHER: "O_other_occluder",
    F_LOST: "F_visible_but_not_in_cloud",
    COVERED: "covered",
}
CLASS_COLORS = {
    A_NEVER: "#8c8c8c",
    B_SELF: "#f2a33c",
    C_SUPPORT: "#d62728",
    D_DEPTH: "#9467bd",
    O_OTHER: "#8c564b",
    F_LOST: "#17becf",
    COVERED: "#d9d9d9",
}
# first-return classes rasterised per frame
HIT_INVALID, HIT_AIRCRAFT, HIT_SUPPORT, HIT_GROUND, HIT_OTHER = 0, 1, 2, 3, 4
HIT_NAMES = {
    HIT_INVALID: "invalid",
    HIT_AIRCRAFT: "aircraft",
    HIT_SUPPORT: "support",
    HIT_GROUND: "ground",
    HIT_OTHER: "other",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def load_usd_triangles(path: Path) -> np.ndarray:
    """Triangulate every ``UsdGeom.Mesh`` of a USD stage in world space."""
    stage = Usd.Stage.Open(str(path))
    tris = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        xf = np.asarray(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
            dtype=np.float64,
        )
        pts = pts @ xf[:3, :3].T + xf[:3, 3]
        off = 0
        for c in counts:
            face = idx[off : off + int(c)]
            off += int(c)
            for k in range(1, int(c) - 1):
                tris.append(pts[[face[0], face[k], face[k + 1]]])
    if not tris:
        return np.zeros((0, 3, 3), dtype=np.float64)
    return np.asarray(tris, dtype=np.float64)


def render_depth_buffer(tris: np.ndarray, K: np.ndarray, T: np.ndarray, shape) -> np.ndarray:
    """Z-buffer of a world-space triangle soup for one optical->world pose.

    ``depth`` is ``distance_to_image_plane`` (optical Z), matching the Isaac
    ``distance_to_image_plane`` render and the evaluator.
    """
    height, width = int(shape[0]), int(shape[1])
    out = np.full((height, width), np.inf, dtype=np.float64)
    if tris.shape[0] == 0:
        return out
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R, t = T[:3, :3], T[:3, 3]
    cam = (tris - t) @ R                     # world -> camera optical (rows)
    z = cam[..., 2]
    keep = np.all(z > 0.01, axis=1)
    cam, z = cam[keep], z[keep]
    if cam.shape[0] == 0:
        return out
    u = fx * cam[..., 0] / z + cx
    v = fy * cam[..., 1] / z + cy
    for m in range(cam.shape[0]):
        x0, x1, x2 = u[m, 0], u[m, 1], u[m, 2]
        y0, y1, y2 = v[m, 0], v[m, 1], v[m, 2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        c0 = int(max(0, np.floor(min(x0, x1, x2))))
        c1 = int(min(width - 1, np.ceil(max(x0, x1, x2))))
        r0 = int(max(0, np.floor(min(y0, y1, y2))))
        r1 = int(min(height - 1, np.ceil(max(y0, y1, y2))))
        if c1 < c0 or r1 < r0:
            continue
        if (c1 - c0 + 1) * (r1 - r0 + 1) > 400_000:
            continue
        xs = np.arange(c0, c1 + 1, dtype=np.float64)[None, :]
        ys = np.arange(r0, r1 + 1, dtype=np.float64)[:, None]
        w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / den
        w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        iz = w0 / z[m, 0] + w1 / z[m, 1] + w2 / z[m, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            zz = np.where(iz > 0.0, 1.0 / iz, np.inf)
        sub = out[r0 : r1 + 1, c0 : c1 + 1]
        np.minimum(sub, np.where(inside, zz, np.inf), out=sub)
    return out


def load_views(run_dir: Path) -> list[dict]:
    views = []
    for meta_path in sorted(run_dir.joinpath("views").glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        T = np.asarray(meta["camera_fk"]["matrix_to_from"], dtype=np.float64)
        T_gt = np.asarray(meta["camera_gt"]["matrix_to_from"], dtype=np.float64)
        depth = np.load(meta_path.parent / "Depth.npy").astype(np.float64)
        pts, _cols = read_ply_binary(meta_path.parent / "pointcloud_world_fk.ply")
        views.append(
            {
                "view_id": str(meta["tag"]),
                "dir": meta_path.parent,
                "T": T,
                "T_gt": T_gt,
                "depth": depth,
                "ply": np.asarray(pts, dtype=np.float64),
                "meta": meta,
            }
        )
    # stable order: init first then iter_XX
    views.sort(key=lambda v: (v["view_id"] != "init", v["view_id"]))
    return views


def ply_pixel_set(points: np.ndarray, K: np.ndarray, T: np.ndarray, shape):
    """Rasterise a frame's PLY points back to their integer pixels."""
    height, width = int(shape[0]), int(shape[1])
    R, t = T[:3, :3], T[:3, 3]
    cam = (points - t) @ R
    z = cam[:, 2]
    ok = z > 1e-6
    u = np.rint(K[0, 0] * cam[:, 0] / np.where(ok, z, 1.0) + K[0, 2]).astype(np.int64)
    v = np.rint(K[1, 1] * cam[:, 1] / np.where(ok, z, 1.0) + K[1, 2]).astype(np.int64)
    ok &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    mask = np.zeros((height, width), dtype=bool)
    mask[v[ok], u[ok]] = True
    return mask, ok


def pose_error(T_ref: np.ndarray, T: np.ndarray) -> tuple[float, float]:
    dR = T_ref[:3, :3].T @ T[:3, :3]
    cos = np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.linalg.norm(T_ref[:3, 3] - T[:3, 3])), float(np.degrees(np.arccos(cos)))


# --------------------------------------------------------------------------- #
# main audit
# --------------------------------------------------------------------------- #
def run_audit(run_dir: Path, out_dir: Path, gt_path: Path, supports_path: Path) -> dict:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "_scratch"
    scratch.mkdir(exist_ok=True)

    intr = CameraIntrinsics(width=WIDTH, height=HEIGHT, fx=FX, fy=FY, cx=CX, cy=CY)
    K = intr.K
    shape = (HEIGHT, WIDTH)

    # ---- GT ---------------------------------------------------------------
    mesh = load_reference_mesh(gt_path, center=(0.0, 0.0, LIFT_H))
    samples, normals = _reference_samples(mesh, SAMPLE_COUNT, SEED)
    samples = np.asarray(samples, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    nrm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nrm, 1e-12)
    n_samples = samples.shape[0]
    print(f"[gt] {n_samples} samples, mesh {len(mesh.faces)} faces, area {mesh.area:.6f} m2")

    # reproducibility cross-check against the earlier scratch sample file
    ref_path = scratch / "gt_samples_50000_seed0.npy"
    if ref_path.exists():
        old = np.load(ref_path)
        if old.shape == samples.shape:
            delta = float(np.max(np.abs(old - samples)))
            print(f"[gt] sample reproducibility vs {ref_path.name}: max|delta| = {delta:.3e} m")
    np.save(ref_path, samples)

    # dense cloud of the same surface, only used to label *first-return* points
    # in the depth images (is the blocker the aircraft itself?)
    gt_probe, _ = trimesh.sample.sample_surface(mesh, 500_000, seed=1)
    gt_probe = np.asarray(gt_probe, dtype=np.float64)
    gt_tree = cKDTree(gt_probe)

    # ---- support stands ---------------------------------------------------
    sup_tris = load_usd_triangles(supports_path)
    sup_area = float(np.sum(0.5 * np.linalg.norm(np.cross(
        sup_tris[:, 1] - sup_tris[:, 0], sup_tris[:, 2] - sup_tris[:, 0]), axis=1)))
    print(f"[supports] {sup_tris.shape[0]} triangles, area {sup_area:.6f} m2")

    views = load_views(run_dir)
    print(f"[views] {len(views)} frames: {[v['view_id'] for v in views]}")

    # ---- per-view support depth buffers ----------------------------------
    sup_zbuf = {}
    for v in views:
        sup_zbuf[v["view_id"]] = render_depth_buffer(sup_tris, K, v["T"], shape)
    print(f"[supports] depth buffers rendered for {len(sup_zbuf)} views")

    # ---- per-view first-return class image -------------------------------
    hit_class = {}
    for v in views:
        depth = v["depth"]
        valid = np.isfinite(depth) & (depth > 0.0)
        rows, cols = np.nonzero(valid)
        z = depth[rows, cols]
        cam = np.stack(
            [(cols - CX) * z / FX, (rows - CY) * z / FY, z], axis=1
        )
        R, t = v["T"][:3, :3], v["T"][:3, 3]
        pw = cam @ R.T + t
        d_gt, _ = gt_tree.query(pw, k=1)
        zb = sup_zbuf[v["view_id"]][rows, cols]
        near_sup = np.isfinite(zb) & (np.abs(z - zb) <= 0.0015) & (z >= zb - 0.0005)
        # 5 mm: the per-frame target clouds of the closest frames carry up to
        # ~3 mm of grazing-incidence depth noise (checked against the GT mesh),
        # so a 2 mm gate would mislabel the aircraft itself as "other".
        near_gt = d_gt <= 0.005
        cls = np.full(rows.shape[0], HIT_OTHER, dtype=np.uint8)
        cls[near_gt] = HIT_AIRCRAFT
        cls[near_sup & ~near_gt] = HIT_SUPPORT
        both = near_gt & near_sup
        cls[both & (d_gt > 0.001)] = HIT_SUPPORT
        # the floor plane reconstructs at |z| < 1 cm at grazing range; ground is
        # only a fallback class after aircraft/support have been ruled out
        ground = np.abs(pw[:, 2]) < 0.03
        cls[(cls == HIT_OTHER) & ground] = HIT_GROUND
        img = np.zeros(shape, dtype=np.uint8)
        img[rows, cols] = cls
        hit_class[v["view_id"]] = img
        print(
            f"[hit] {v['view_id']}: aircraft={int((cls == HIT_AIRCRAFT).sum())} "
            f"support={int((cls == HIT_SUPPORT).sum())} "
            f"ground={int((cls == HIT_GROUND).sum())} other={int((cls == HIT_OTHER).sum())}"
        )
    np.savez_compressed(
        scratch / "hit_class.npz", **{k: v for k, v in hit_class.items()}
    )

    # ---- per-view visibility terms ---------------------------------------
    per_view = []
    vis_geom_count = np.zeros(n_samples, dtype=np.uint8)
    vis_eval_count = np.zeros(n_samples, dtype=np.uint8)
    n_infrustum = np.zeros(n_samples, dtype=np.uint8)
    n_depth_invalid = np.zeros(n_samples, dtype=np.uint8)
    n_block_sup = np.zeros(n_samples, dtype=np.uint8)
    n_block_self = np.zeros(n_samples, dtype=np.uint8)
    n_block_other = np.zeros(n_samples, dtype=np.uint8)
    n_behind = np.zeros(n_samples, dtype=np.uint8)
    n_nearclip = np.zeros(n_samples, dtype=np.uint8)
    geom_union_by_prefix = []
    eval_union_by_prefix = []
    acc_geom = np.zeros(n_samples, dtype=bool)
    acc_eval = np.zeros(n_samples, dtype=bool)
    eval_union = np.zeros(n_samples, dtype=bool)
    geom_union = np.zeros(n_samples, dtype=bool)

    # evaluation-visible (sample, view) pairs that must be checked for E/F
    pair_eval_visible = []      # list of (view_index, sample_index)
    for vi, v in enumerate(views):
        depth = v["depth"]
        R, t = v["T"][:3, :3], v["T"][:3, 3]
        cam = (samples - t) @ R
        z = cam[:, 2]
        zsafe = np.where(z > 0.01, z, 1.0)
        u = K[0, 0] * cam[:, 0] / zsafe + K[0, 2]
        vv = K[1, 1] * cam[:, 1] / zsafe + K[1, 2]
        cols = np.rint(u).astype(np.int64)
        rows = np.rint(vv).astype(np.int64)
        inb = (
            (z > 0.01)
            & np.isfinite(u)
            & np.isfinite(vv)
            & (rows >= 0)
            & (rows < HEIGHT)
            & (cols >= 0)
            & (cols < WIDTH)
        )
        measured = np.full(n_samples, np.nan, dtype=np.float64)
        measured[inb] = depth[rows[inb], cols[inb]]
        zb = np.full(n_samples, np.inf, dtype=np.float64)
        zb[inb] = sup_zbuf[v["view_id"]][rows[inb], cols[inb]]
        hit = np.zeros(n_samples, dtype=np.uint8)
        hit[inb] = hit_class[v["view_id"]][rows[inb], cols[inb]]

        valid = inb & np.isfinite(measured) & (measured > 0.0)
        diff = measured - z
        vis_g = valid & (np.abs(diff) <= TAU)
        blocked = valid & (diff < -TAU)
        behind = valid & (diff > TAU)
        sup_block = blocked & np.isfinite(zb) & (zb <= z - TAU)
        self_block = blocked & (hit == HIT_AIRCRAFT) & ~sup_block
        other_block = blocked & ~sup_block & ~self_block

        # evaluator-identical mask (normal facing + 8 mm tolerance)
        pose = Transform.from_matrix(
            v["T"], from_frame=CAMERA_OPTICAL_FRAME, to_frame=WORLD_FRAME
        )
        vis_e, info = _visibility_mask(
            samples, normals, pose, intr, depth, depth_tolerance_m=TAU_EVAL
        )
        eval_union |= vis_e
        geom_union |= vis_g
        acc_geom |= vis_g
        acc_eval |= vis_e
        geom_union_by_prefix.append(int(acc_geom.sum()))
        eval_union_by_prefix.append(int(acc_eval.sum()))

        vis_geom_count += vis_g.astype(np.uint8)
        vis_eval_count += vis_e.astype(np.uint8)
        n_infrustum += inb.astype(np.uint8)
        n_depth_invalid += (inb & ~valid).astype(np.uint8)
        n_block_sup += sup_block.astype(np.uint8)
        n_block_self += self_block.astype(np.uint8)
        n_block_other += other_block.astype(np.uint8)
        n_behind += behind.astype(np.uint8)

        # near-clip pairs: a valid depth below the reconstruction minimum
        nc = valid & (measured > 0.0) & (measured < DEPTH_MIN_M)
        n_nearclip += nc.astype(np.uint8)

        for si in np.flatnonzero(vis_e):
            pair_eval_visible.append((vi, int(si)))

        per_view.append(
            {
                "view_id": v["view_id"],
                "camera_fk_translation_m": v["T"][:3, 3],
                "camera_forward_world": v["T"][:3, 2],
                "depth_finite_px": int(np.count_nonzero(np.isfinite(depth) & (depth > 0))),
                "ply_points": int(v["ply"].shape[0]),
                "labels_target_px": int(v["meta"]["labels_target_px"]),
                "points_added": int(v["meta"]["points_added"]),
                "visible_geom_samples": int(vis_g.sum()),
                "visible_eval_samples": int(vis_e.sum()),
                "infrustum_samples": int(inb.sum()),
                "depth_invalid_infrustum_samples": int((inb & ~valid).sum()),
                "blocked_support_samples": int(sup_block.sum()),
                "blocked_self_samples": int(self_block.sum()),
                "blocked_other_samples": int(other_block.sum()),
                "behind_surface_samples": int(behind.sum()),
                "nearclip_pairs": int(nc.sum()),
                "eval_front_facing_count": int(info["front_facing_count"]),
                "eval_backface_rejected": int(info["backface_rejected"]),
                "support_zbuf_valid_px": int(np.isfinite(sup_zbuf[v["view_id"]]).sum()),
                "fk_vs_render_translation_err_m": pose_error(v["T_gt"], v["T"])[0],
                "fk_vs_render_rotation_err_deg": pose_error(v["T_gt"], v["T"])[1],
            }
        )
        print(
            f"[view {vi:2d}] {v['view_id']:8s} geom={int(vis_g.sum()):5d} "
            f"eval={int(vis_e.sum()):5d} infrust={int(inb.sum()):6d} "
            f"sup_block={int(sup_block.sum()):5d} self_block={int(self_block.sum()):5d} "
            f"other_block={int(other_block.sum()):5d} behind={int(behind.sum()):5d}"
        )

    print(
        f"[union] geom={int(geom_union.sum())} ({geom_union.mean():.5f})  "
        f"eval={int(eval_union.sum())} ({eval_union.mean():.5f})"
    )

    # ---- cloud, coverage, F ----------------------------------------------
    full_cloud = np.concatenate([v["ply"] for v in views], axis=0)
    keep = (
        (full_cloud[:, 0] > -0.90)
        & (full_cloud[:, 0] < 0.90)
        & (full_cloud[:, 1] > -0.20)
        & (full_cloud[:, 1] < 0.20)
        & (full_cloud[:, 2] > LIFT_H + 0.003)
        & (full_cloud[:, 2] < LIFT_H + 0.30)
    )
    cropped_cloud = full_cloud[keep]
    print(
        f"[cloud] full={full_cloud.shape[0]} cropped={cropped_cloud.shape[0]} "
        f"dropped={int((~keep).sum())}"
    )
    tree_full = cKDTree(full_cloud)
    tree_crop = cKDTree(cropped_cloud)
    d_full, _ = tree_full.query(samples, k=1)
    d_crop, _ = tree_crop.query(samples, k=1)
    covered = d_crop <= NN_COVER
    covered_full = d_full <= NN_COVER

    # ---- thin-skin / paired-surface diagnostic (covered but not visible) ---
    tree_s = cKDTree(samples)
    dk, ik = tree_s.query(samples, k=9)
    nn_idx = ik[:, 1:]
    nn_dist = dk[:, 1:]
    delta = samples[nn_idx] - samples[:, None, :]
    dot_nn = np.einsum("ij,ikj->ik", normals, normals[nn_idx])
    along = np.einsum("ij,ikj->ik", normals, delta)
    paired = (dot_nn < -0.3) & (np.abs(along) < 0.0025) & (nn_dist < 0.0025)
    has_pair = paired.any(axis=1)
    pair_gap = np.where(paired, np.abs(along), np.inf).min(axis=1)

    # ---- intrinsic (trajectory-independent) unobservability --------------
    # A GT sample with another oppositely-oriented GT surface within 3 mm
    # directly in front of it can never be observed from outside the model,
    # whatever the camera trajectory: this bounds GT Surface Coverage < 100 %.
    facing = (dot_nn < -0.3) & (along > 0.0005) & (along < 0.003) & (nn_dist < 0.005)
    facing_shadowed = facing.any(axis=1)
    intrinsic = {
        "definition": "another GT surface (normal dot < -0.3) within 3 mm in front along this sample's normal",
        "shadowed_samples": int(facing_shadowed.sum()),
        "shadowed_fraction": float(facing_shadowed.mean()),
        "ceiling_coverage_fraction": float(1.0 - facing_shadowed.mean()),
        "note": (
            "internal bulkheads / end caps where two component shells abut, and the "
            "inner wall of the hollow shell; no external view can ever observe them, "
            "so the highest attainable GT Surface Coverage on this asset is < 1"
        ),
    }

    # ---- "through-the-wall" diagnostic -----------------------------------
    # For every GT sample, look at its nearest *fused* point.  If that point
    # lies behind the sample's own surface (dot(n, p_cloud - p) < -0.5 mm) the
    # sample is only "covered" because the shell wall between the two surfaces
    # is thinner than the 5 mm gate.  This is the mechanism that makes
    # theoretical_full_coverage@5mm larger than the visible union.
    d_nn_all, nn_cloud_idx = tree_crop.query(samples, k=1)
    off = cropped_cloud[nn_cloud_idx] - samples
    signed_along = np.einsum("ij,ij->i", normals, off)
    through_wall = covered & (signed_along < -0.0005)

    # ---- loss attribution ------------------------------------------------
    # A sample is *reconstructed* when some fused point lies within 5 mm.
    # Loss classes describe the samples that are NOT reconstructed; E and F are
    # assessed separately because they are not expressible as a per-sample
    # visibility failure (F is a "seen but lost" subset, E is not verifiable).
    seen = geom_union | eval_union
    missing = ~covered
    f_mask = missing & seen
    not_seen = missing & ~seen
    smax = np.maximum(np.maximum(n_block_sup, n_block_self), n_block_other)
    loss = np.full(n_samples, COVERED, dtype=np.uint8)
    loss[f_mask] = F_LOST
    loss[not_seen] = A_NEVER
    rest = not_seen & (n_infrustum > 0)
    loss[rest & (smax > 0) & (n_block_sup == smax)] = C_SUPPORT
    loss[rest & (smax > 0) & (n_block_self == smax) & (loss == A_NEVER)] = B_SELF
    loss[rest & (smax > 0) & (n_block_other == smax) & (loss == A_NEVER)] = O_OTHER
    no_block = rest & (smax == 0)
    loss[no_block & ((n_depth_invalid + n_behind) > 0)] = D_DEPTH
    loss[no_block & ((n_depth_invalid + n_behind) == 0)] = O_OTHER

    # evidence overlap: a sample can be blocked by several occluders over views
    overlap = {
        "any_support_block": int((n_block_sup > 0).sum()),
        "any_self_block": int((n_block_self > 0).sum()),
        "any_other_block": int((n_block_other > 0).sum()),
        "only_support_block": int(((n_block_sup > 0) & (n_block_self == 0) & (n_block_other == 0)).sum()),
        "support_and_self": int(((n_block_sup > 0) & (n_block_self > 0)).sum()),
        "max_support_views": int(n_block_sup.max()),
    }
    # samples that no fused point reaches, split by visibility evidence
    confusion = {
        "covered_and_geom_visible": int((covered & geom_union).sum()),
        "covered_and_eval_visible": int((covered & eval_union).sum()),
        "covered_not_eval_visible": int((covered & ~eval_union).sum()),
        "eval_visible_not_covered": int((eval_union & ~covered).sum()),
        "geom_visible_not_covered": int((geom_union & ~covered).sum()),
        "never_visible_not_covered": int(not_seen.sum()),
        "never_visible_but_covered": int((~seen & covered).sum()),
        "missing_total": int(missing.sum()),
    }

    # ---- D subtypes -------------------------------------------------------
    d_sel = loss == D_DEPTH
    d_noreturn = d_sel & (n_depth_invalid == n_infrustum) & (n_infrustum > 0)
    d_behind = d_sel & (n_behind > 0) & ~d_noreturn
    d_other = d_sel & ~d_noreturn & ~d_behind

    # per-frame cloud registration quality (target PLY vs the GT probe cloud)
    frame_accuracy = []
    for v in views:
        if v["ply"].shape[0] == 0:
            continue
        dd, _ = gt_tree.query(v["ply"], k=1)
        frame_accuracy.append(
            {
                "view_id": v["view_id"],
                "points": int(dd.size),
                "nn_to_gt_probe_p50_m": float(np.median(dd)),
                "nn_to_gt_probe_p95_m": float(np.percentile(dd, 95)),
                "nn_to_gt_probe_max_m": float(np.max(dd)),
                "fraction_over_2mm": float(np.mean(dd > 0.002)),
                "fraction_over_5mm": float(np.mean(dd > 0.005)),
            }
        )

    # ---- E / F audit from the per-frame target PLY pixel sets -------------
    e_audit = []
    ply_masks = []
    pair_arr = np.asarray(pair_eval_visible, dtype=np.int64) if pair_eval_visible else np.zeros((0, 2), np.int64)
    for vi, v in enumerate(views):
        mask, ok = ply_pixel_set(v["ply"], K, v["T"], shape)
        ply_masks.append(mask)
        depth = v["depth"]
        sel = pair_arr[pair_arr[:, 0] == vi, 1] if pair_arr.size else np.zeros(0, np.int64)
        R, t = v["T"][:3, :3], v["T"][:3, 3]
        cam = (samples[sel] - t) @ R
        z = cam[:, 2]
        cols = np.rint(K[0, 0] * cam[:, 0] / z + K[0, 2]).astype(np.int64)
        rows = np.rint(K[1, 1] * cam[:, 1] / z + K[1, 2]).astype(np.int64)
        in_ply = mask[rows, cols]
        measured = depth[rows, cols]
        nc = (measured > 0.0) & (measured < DEPTH_MIN_M)
        hitc = hit_class[v["view_id"]][rows, cols]
        e_audit.append(
            {
                "view_id": v["view_id"],
                "eval_visible_pairs": int(sel.size),
                "pixel_in_target_cloud": int(in_ply.sum()),
                "pixel_missing_nearclip": int((~in_ply & nc).sum()),
                "pixel_missing_mask_aircraft_hit": int((~in_ply & ~nc & (hitc == HIT_AIRCRAFT)).sum()),
                "pixel_missing_mask_other_hit": int((~in_ply & ~nc & (hitc != HIT_AIRCRAFT)).sum()),
            }
        )
    # per-frame target-pixel accounting: labels_target_px vs points_added
    frame_account = []
    for v in views:
        depth = v["depth"]
        tgt_px = int(v["meta"]["labels_target_px"])
        added = int(v["meta"]["points_added"])
        hc = hit_class[v["view_id"]]
        nc_ac = int(
            np.count_nonzero(
                (hc == HIT_AIRCRAFT) & (depth > 0.0) & (depth < DEPTH_MIN_M) & np.isfinite(depth)
            )
        )
        frame_account.append(
            {
                "view_id": v["view_id"],
                "labels_target_px": tgt_px,
                "points_added": added,
                "gap": tgt_px - added,
                "aircraft_hit_px_below_min_depth": nc_ac,
                "gap_minus_nearclip": int(tgt_px - added - nc_ac),
                "ply_points": int(v["ply"].shape[0]),
                "nonzero_depth_px": int(np.count_nonzero(np.isfinite(depth) & (depth > 0))),
            }
        )

    # F sub-split: seen (eval or geom) but no fused point within 5 mm
    f_sel = np.flatnonzero(f_mask)
    f_nearclip = np.zeros(f_sel.size, dtype=bool)
    f_kind = np.full(f_sel.size, "other", dtype=object)
    for k, si in enumerate(f_sel):
        best = np.inf
        nc_all = True
        any_vis = False
        in_ply = False
        for vi, v in enumerate(views):
            R, t = v["T"][:3, :3], v["T"][:3, 3]
            cam = (samples[si] - t) @ R
            z = cam[2]
            if z <= 0.01:
                continue
            c = int(round(K[0, 0] * cam[0] / z + K[0, 2]))
            r = int(round(K[1, 1] * cam[1] / z + K[1, 2]))
            if not (0 <= r < HEIGHT and 0 <= c < WIDTH):
                continue
            m = float(v["depth"][r, c])
            if not (np.isfinite(m) and m > 0.0):
                continue
            d = abs(m - z)
            if d > TAU_EVAL:
                continue
            any_vis = True
            best = min(best, d)
            if m >= DEPTH_MIN_M:
                nc_all = False
                if ply_masks[vi][r, c]:
                    in_ply = True
        f_nearclip[k] = any_vis and nc_all
        if not any_vis:
            f_kind[k] = "geom_only_pixel_dropped"
        elif best <= NN_COVER and not in_ply:
            f_kind[k] = "label_drop_e_candidate"
        elif best > NN_COVER:
            f_kind[k] = "depth_tolerance_5_to_8mm"
        elif in_ply:
            f_kind[k] = "other"
    f_kinds = {name: int((f_kind == name).sum()) for name in sorted(set(f_kind.tolist()))}
    d_f_full = tree_full.query(samples[f_sel])[0]
    f_buckets = {
        "le_5mm_covered_by_full_cloud": int((d_f_full <= NN_COVER).sum()),
        "5_to_8mm_evaluator_tolerance": int(((d_f_full > 0.005) & (d_f_full <= 0.008)).sum()),
        "8_to_20mm": int(((d_f_full > 0.008) & (d_f_full <= 0.02)).sum()),
        "gt_20mm": int((d_f_full > 0.02).sum()),
        "nn_max_m": float(d_f_full.max()) if d_f_full.size else 0.0,
        "nearclip_all_visible_views_by_bucket": {
            "le_5mm": int(((d_f_full <= NN_COVER) & f_nearclip).sum()),
            "5_to_8mm": int(((d_f_full > 0.005) & (d_f_full <= 0.008) & f_nearclip).sum()),
            "8_to_20mm": int(((d_f_full > 0.008) & (d_f_full <= 0.02) & f_nearclip).sum()),
            "gt_20mm": int(((d_f_full > 0.02) & f_nearclip).sum()),
        },
    }
    f_detail = {
        "total": int(f_sel.size),
        "nearclip_all_visible_views": int(f_nearclip.sum()),
        "kinds": f_kinds,
        "nn_distance_to_full_cloud": f_buckets,
    }

    # ---- direction coverage ----------------------------------------------
    # position split is measured from the GT area centroid, not from the
    # bounding-box corner, so all six half-spaces are populated
    center = np.average(mesh.triangles_center, weights=mesh.area_faces, axis=0)
    center = np.asarray(center, dtype=np.float64)
    axis = np.argmax(np.abs(normals), axis=1)
    sign = np.sign(normals[np.arange(n_samples), axis])
    sign[sign == 0] = 1.0
    dir_normal = np.where(axis == 0, np.where(sign > 0, 0, 1),
                          np.where(axis == 1, np.where(sign > 0, 2, 3),
                                   np.where(sign > 0, 4, 5))).astype(np.int8)
    pos = samples - center
    paxis = np.argmax(np.abs(pos), axis=1)
    psign = np.sign(pos[np.arange(n_samples), paxis])
    psign[psign == 0] = 1.0
    dir_pos = np.where(paxis == 0, np.where(psign > 0, 0, 1),
                       np.where(paxis == 1, np.where(psign > 0, 2, 3),
                                np.where(psign > 0, 4, 5))).astype(np.int8)
    dir_names = ["+X_nose", "-X_tail", "+Y_left", "-Y_right", "+Z_top", "-Z_bottom"]

    def _dir_table(labels):
        table = {}
        for k, name in enumerate(dir_names):
            sel = labels == k
            n = int(sel.sum())
            table[name] = {
                "samples": n,
                "fraction_of_gt": float(n) / n_samples,
                "visible_geom": int(geom_union[sel].sum()),
                "visible_eval": int(eval_union[sel].sum()),
                "covered_5mm": int(covered[sel].sum()),
                "rate_geom": float(geom_union[sel].sum()) / max(n, 1),
                "rate_eval": float(eval_union[sel].sum()) / max(n, 1),
                "rate_covered": float(covered[sel].sum()) / max(n, 1),
            }
        return table

    dir_table_normal = _dir_table(dir_normal)
    dir_table_pos = _dir_table(dir_pos)
    loss_by_dir = {}
    for k, name in enumerate(dir_names):
        sel = dir_normal == k
        row = {CLASS_NAMES[c]: int((loss[sel] == c).sum()) for c in CLASS_NAMES}
        row["samples"] = int(sel.sum())
        loss_by_dir[name] = row

    bottom_band = samples[:, 2] <= LIFT_H + 0.04
    bottom_normal = normals[:, 2] <= -0.5
    bottom_any = bottom_band | bottom_normal

    def _bottom(sel):
        n = int(sel.sum())
        return {
            "samples": n,
            "fraction_of_gt": float(n) / n_samples,
            "visible_geom": int(geom_union[sel].sum()),
            "visible_eval": int(eval_union[sel].sum()),
            "covered_5mm": int(covered[sel].sum()),
            "rate_geom": float(geom_union[sel].sum()) / max(n, 1),
            "rate_eval": float(eval_union[sel].sum()) / max(n, 1),
            "rate_covered": float(covered[sel].sum()) / max(n, 1),
        }

    bottom = {
        "definition_band": "world z <= lift_h + 0.04 m (evaluator-compatible)",
        "definition_normal": "GT face normal z <= -0.5 (down-facing)",
        "band": _bottom(bottom_band),
        "normal": _bottom(bottom_normal),
        "union": _bottom(bottom_any),
        "intersection": _bottom(bottom_band & bottom_normal),
    }

    # ---- covered-but-not-visible composition ------------------------------
    cnv = covered & ~eval_union
    cnv_dir = {}
    for k, name in enumerate(dir_names):
        sel = cnv & (dir_normal == k)
        cnv_dir[name] = int(sel.sum())
    covered_not_visible = {
        "samples": int(cnv.sum()),
        "fraction_of_gt": float(cnv.mean()),
        "definition": "within 5 mm of a fused point but never accepted by the evaluator's front-facing + 8 mm test",
        "by_direction_normal": cnv_dir,
        "fraction_on_bottom_band": float((cnv & (samples[:, 2] <= LIFT_H + 0.04)).sum()) / max(int(cnv.sum()), 1),
        "fraction_with_opposite_surface_within_2p5mm": float(has_pair[cnv].sum()) / max(int(cnv.sum()), 1),
        "median_opposite_gap_m": float(np.median(pair_gap[cnv])) if int(cnv.sum()) else None,
        "median_nn_m": float(np.median(d_crop[cnv])) if int(cnv.sum()) else None,
        "through_wall_samples": int(through_wall[cnv].sum()),
        "through_wall_fraction": float(through_wall[cnv].sum()) / max(int(cnv.sum()), 1),
        "median_through_wall_depth_m": (
            float(np.median(np.abs(signed_along[cnv & through_wall])))
            if int(through_wall[cnv].sum())
            else None
        ),
        "through_wall_fraction_of_all_covered": float(through_wall.sum()) / max(int(covered.sum()), 1),
        "note": (
            "these samples inflate theoretical_full_coverage@5mm (52.7 %) above the "
            "visible union (39.0 %): they are within 5 mm of a point but were never "
            "measured themselves"
        ),
    }

    # ---- support occlusion spot-check with true mesh ray casts -----------
    def ray_blocked_by_tris(origin, target, tris, eps=0.001):
        d = target - origin
        length = float(np.linalg.norm(d))
        if length <= eps:
            return False, None
        d = d / length
        v0 = tris[:, 0]
        e1 = tris[:, 1] - v0
        e2 = tris[:, 2] - v0
        p = np.cross(np.broadcast_to(d[None, :], e2.shape), e2)
        det = np.einsum("ij,ij->i", p, e1)
        ok = np.abs(det) > 1e-12
        if not ok.any():
            return False, None
        inv = 1.0 / det[ok]
        s = origin[None, :] - v0[ok]
        u = np.einsum("ij,ij->i", s, p[ok]) * inv
        q = np.cross(s, e1[ok])
        v = np.einsum("ij,ij->i", np.broadcast_to(d[None, :], q.shape), q) * inv
        t = np.einsum("ij,ij->i", e2[ok], q) * inv
        hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (t > eps) & (t < length - eps)
        if not hit.any():
            return False, None
        return True, float(np.min(t[hit]))

    c_idx = np.flatnonzero(loss == C_SUPPORT)
    rng = np.random.default_rng(0)
    pick = (
        np.sort(rng.choice(c_idx, size=min(80, c_idx.size), replace=False))
        if c_idx.size
        else np.zeros(0, dtype=np.int64)
    )
    ray_checks = {"picked": int(pick.size), "blocked_confirmed": 0, "blocked_refuted": 0, "no_blocking_view": 0}
    for si in pick:
        p = samples[si]
        found = False
        for v in views:
            R, t = v["T"][:3, :3], v["T"][:3, 3]
            cam = (p - t) @ R
            z = cam[2]
            if z <= 0.01:
                continue
            c = int(round(K[0, 0] * cam[0] / z + K[0, 2]))
            r = int(round(K[1, 1] * cam[1] / z + K[1, 2]))
            if not (0 <= r < HEIGHT and 0 <= c < WIDTH):
                continue
            m = float(v["depth"][r, c])
            if not (np.isfinite(m) and m > 0 and m < z - TAU):
                continue
            zb = float(sup_zbuf[v["view_id"]][r, c])
            if not (np.isfinite(zb) and zb <= z - TAU):
                continue
            blocked, t_hit = ray_blocked_by_tris(t, p, sup_tris)
            found = True
            if blocked:
                ray_checks["blocked_confirmed"] += 1
            else:
                ray_checks["blocked_refuted"] += 1
            break
        if not found:
            ray_checks["no_blocking_view"] += 1

    # ---- VoxelMap rebuild from the per-frame target PLY pixels -----------
    vmap = VoxelMap(spec=MAP_SPEC, bounds=MAP_BOUNDS)
    rebuild_frames = []
    for v in views:
        mask, _ok = ply_pixel_set(v["ply"], K, v["T"], shape)
        tgt_depth = np.where(mask, v["depth"], np.inf)
        delta = vmap.update(tgt_depth, v["T"], K)
        rebuild_frames.append(
            {
                "view_id": v["view_id"],
                "n_rays": int(delta["n_rays"]),
                "n_surface_new": int(delta["n_surface_new"]),
                "n_done_new": int(delta["n_done_new"]),
                "est_coverage": float(delta["est_coverage"]),
            }
        )
    print(
        f"[map] rebuilt n_surface={vmap.n_surface} n_done={vmap.n_done} "
        f"coverage={vmap.estimated_coverage():.6f} dims={vmap.dims.tolist()}"
    )

    # GT sample -> voxel bridge
    flat, inside = vmap._flat(samples)
    st = vmap.state[flat]
    dn = vmap.done[flat]
    in_surface = inside & (st == SURFACE)
    bridge = {
        "samples_inside_map": int(inside.sum()),
        "samples_in_surface_voxel": int(in_surface.sum()),
        "samples_in_done_voxel": int((in_surface & (dn != 0)).sum()),
        "samples_in_frontier_voxel": int((in_surface & (dn == 0)).sum()),
        "samples_in_free_voxel": int((inside & (st == 1)).sum()),
        "samples_in_unknown_voxel": int((inside & (st == 0)).sum()),
        "fraction_all_in_surface": float(in_surface.sum()) / n_samples,
        "fraction_all_in_done": float((in_surface & (dn != 0)).sum()) / n_samples,
        "fraction_surface_in_done": float((in_surface & (dn != 0)).sum()) / max(int(in_surface.sum()), 1),
    }
    # of the visible samples, how many land in a done voxel?
    bridge["fraction_visible_in_done"] = float((in_surface & (dn != 0) & geom_union).sum()) / max(int(geom_union.sum()), 1)
    bridge["fraction_surface_samples_visible"] = float((in_surface & geom_union).sum()) / max(int(in_surface.sum()), 1)

    # ---- summary numbers -------------------------------------------------
    counts = {CLASS_NAMES[k]: int((loss == k).sum()) for k in CLASS_NAMES}
    fracs = {k: v / n_samples for k, v in counts.items()}
    summary = {
        "generated_at": _now(),
        "script": str(Path(__file__).resolve()),
        "mode": "offline GT diagnostic only; GT never enters the online policy",
        "run_dir": str(run_dir),
        "gt_path": str(gt_path),
        "supports_path": str(supports_path),
        "sample_count": n_samples,
        "seed": SEED,
        "tau_m": TAU,
        "tau_eval_m": TAU_EVAL,
        "nn_cover_m": NN_COVER,
        "gt": {
            "faces": int(len(mesh.faces)),
            "area_m2": float(mesh.area),
            "bounds": mesh.bounds,
            "components": len(mesh.split(only_watertight=False)),
        },
        "support_mesh": {"triangles": int(sup_tris.shape[0]), "area_m2": sup_area},
        "union": {
            "visible_geom_samples": int(geom_union.sum()),
            "visible_geom_fraction": float(geom_union.mean()),
            "visible_eval_samples": int(eval_union.sum()),
            "visible_eval_fraction": float(eval_union.mean()),
            "eval_reference_union_samples": 19502,
            "eval_reference_fraction": 0.39004,
            "eval_match": bool(int(eval_union.sum()) == 19502),
        },
        "loss": {"counts": counts, "fractions": fracs, "overlap": overlap, "confusion": confusion},
        "covered_not_visible": covered_not_visible,
        "intrinsic_unobservable": intrinsic,
        "support_ray_check": ray_checks,
        "frame_cloud_accuracy": frame_accuracy,
        "d_subtypes": {
            "no_return_all_infrustum_views": int(d_noreturn.sum()),
            "first_return_behind_sample": int(d_behind.sum()),
            "other": int(d_other.sum()),
        },
        "coverage": {
            "covered_5mm_full_cloud": int(covered_full.sum()),
            "covered_5mm_full_fraction": float(covered_full.mean()),
            "covered_5mm_cropped_cloud": int(covered.sum()),
            "covered_5mm_cropped_fraction": float(covered.mean()),
            "nn_median_visible_m": float(np.median(d_crop[eval_union])),
            "nn_median_all_m": float(np.median(d_crop)),
            "cloud_full_points": int(full_cloud.shape[0]),
            "cloud_cropped_points": int(cropped_cloud.shape[0]),
            "cloud_dropped_by_crop": int((~keep).sum()),
        },
        "visible_completeness_5mm": {
            "numerator": int((eval_union & covered).sum()),
            "denominator": int(eval_union.sum()),
            "rate": float((eval_union & covered).sum()) / max(int(eval_union.sum()), 1),
        },
        "theoretical_full_5mm": {
            "numerator": int(covered.sum()),
            "denominator": n_samples,
            "rate": float(covered.mean()),
        },
        "visible_and_covered_over_all": {
            "numerator": int((eval_union & covered).sum()),
            "denominator": n_samples,
            "rate": float((eval_union & covered).sum()) / n_samples,
        },
        "metric_definitions": {
            "accuracy_precision": {
                "numerator": "cloud points with a GT sample within 5 mm",
                "denominator": "cloud points inside the evaluator crop box (331366 of 331517)",
                "stored_value": 0.999843,
            },
            "visible_completeness_recall": {
                "numerator": "evaluator-visible GT samples with a cloud point within 5 mm",
                "denominator": "union-visible GT samples (19502)",
                "stored_value": 0.97226,
            },
            "theoretical_full_coverage": {
                "numerator": "GT samples with a cloud point within 5 mm",
                "denominator": "all GT samples (50000)",
                "stored_value": 0.52678,
            },
            "recommended_gt_surface_coverage": {
                "definition": (
                    "GT samples that are both evaluator-visible and reconstructed within "
                    "5 mm, divided by all GT samples"
                ),
                "numerator": int((eval_union & covered).sum()),
                "denominator": n_samples,
                "rate": float((eval_union & covered).sum()) / n_samples,
                "why": (
                    "the theoretical 52.68 % counts GT samples whose nearest cloud point is "
                    "BEHIND their own surface (through-wall) or which the evaluator itself "
                    "calls not visible; multiplying visible-union by visible-completeness "
                    "gives the honest one-number coverage and keeps the denominator equal "
                    "to the full GT surface, which the intrinsic-unobservable ceiling "
                    "(97.5 %) does not change materially"
                ),
                "companions": {
                    "visible_union_fraction": float(eval_union.mean()),
                    "visible_completeness_5mm": float((eval_union & covered).sum()) / max(int(eval_union.sum()), 1),
                    "intrinsic_ceiling": 1.0 - float(facing_shadowed.mean()),
                },
            },
        },
        "thin_skin": {
            "description": "sample has an opposite-facing GT sample within 2.5 mm (thin shell / abutted section)",
            "fraction_visible": float(has_pair[eval_union].sum()) / max(int(eval_union.sum()), 1),
            "fraction_covered_not_visible": float(has_pair[covered & ~eval_union].sum()) / max(int((covered & ~eval_union).sum()), 1),
            "fraction_never_visible": float(has_pair[~eval_union].sum()) / max(int((~eval_union).sum()), 1),
            "covered_not_visible_samples": int((covered & ~eval_union).sum()),
            "median_gap_m_covered_not_visible": float(np.median(pair_gap[covered & ~eval_union])) if int((covered & ~eval_union).sum()) else None,
        },
        "e_audit": {
            "verifiable": False,
            "note": (
                "canonical run stores no semantic mask images; E is only "
                "approximated from the target-pixel accounting and from "
                "eval-visible pixels that are missing from the target PLY"
            ),
            "per_view": e_audit,
            "frame_account": frame_account,
        },
        "f_audit": {
            "note": (
                "no fused PLY is stored; F is measured against the concatenated "
                "per-frame target clouds (full and evaluator-cropped)"
            ),
            "seen_but_not_in_cloud": int(f_mask.sum()),
            "of_which_all_visible_views_nearclip": int(f_nearclip.sum()),
            "breakdown": f_detail,
        },
        "directions": {
            "definition": "GT face-normal dominant axis (main); sample-position dominant offset from the GT area centroid (secondary)",
            "by_normal": dir_table_normal,
            "by_position": dir_table_pos,
        },
        "loss_by_direction": loss_by_dir,
        "bottom": bottom,
        "per_view": per_view,
        "union_by_prefix": {
            "views": [v["view_id"] for v in views],
            "geom": geom_union_by_prefix,
            "eval": eval_union_by_prefix,
        },
        "map_rebuild": {
            "spec": {
                "res": MAP_SPEC.res,
                "min_dirs": MAP_SPEC.min_dirs,
                "min_angle_deg": MAP_SPEC.min_angle_deg,
                "pad": MAP_SPEC.pad,
                "bounds": MAP_BOUNDS,
                "dims": vmap.dims.tolist(),
            },
            "n_surface": int(vmap.n_surface),
            "n_done": int(vmap.n_done),
            "est_coverage": float(vmap.estimated_coverage()),
            "reported_n_surface": 2030,
            "reported_n_done": 1239,
            "reported_est_coverage": 0.6103448275862069,
            "map_side_vs_gt_side": {
                "map_est_coverage_definition": "n_done / n_surface over map-discovered SURFACE voxels only",
                "map_est_coverage": float(vmap.estimated_coverage()),
                "gt_analogue_done_over_surface": bridge.get("fraction_surface_in_done"),
                "gt_samples_in_surface_voxel_fraction": bridge.get("samples_in_surface_voxel", 0) / max(n_samples, 1),
                "gt_samples_in_done_voxel_fraction": bridge.get("samples_in_done_voxel", 0) / max(n_samples, 1),
                "map_surface_area_m2": int(vmap.n_surface) * MAP_SPEC.res ** 2,
                "map_surface_area_over_gt_area": (int(vmap.n_surface) * MAP_SPEC.res ** 2) / float(mesh.area),
                "explanation": (
                    "61.03 % is directional completeness ON THE SURFACE THE MAP ITSELF DISCOVERED "
                    "(denominator = 2030 surface voxels), so it cannot be compared with a fraction "
                    "of the GT surface. The GT-side analogue is done/surface = "
                    "fraction_surface_in_done; the fraction of the whole GT surface that the map "
                    "ever observed is samples_in_surface_voxel/50000, and n_surface*res^2/GT_area "
                    "is the area ratio."
                ),
            },
            "frames": rebuild_frames,
            "gt_to_voxel": bridge,
        },
    }

    # ---- console digest ---------------------------------------------------
    print("\n=== loss classes ===")
    for k in [A_NEVER, B_SELF, C_SUPPORT, D_DEPTH, O_OTHER, F_LOST, COVERED]:
        print(f"  {CLASS_NAMES[k]:32s} {counts[CLASS_NAMES[k]]:6d}  {fracs[CLASS_NAMES[k]]:.4f}")
    print("\n=== observed / covered matrix ===")
    for k, val in confusion.items():
        print(f"  {k:34s} {val:6d}")
    print("\n=== blocker evidence overlap ===")
    for k, val in overlap.items():
        print(f"  {k:22s} {val:6d}")
    print("\n=== covered but not visible ===")
    print(f"  samples {covered_not_visible['samples']}  by dir {covered_not_visible['by_direction_normal']}")
    print(f"  opposite-surface-within-2.5mm {covered_not_visible['fraction_with_opposite_surface_within_2p5mm']:.4f}"
          f"  median gap {covered_not_visible['median_opposite_gap_m']}")
    print(f"  through-wall (cloud point behind own surface): {covered_not_visible['through_wall_samples']}"
          f" ({covered_not_visible['through_wall_fraction']:.4f}) median depth "
          f"{covered_not_visible['median_through_wall_depth_m']}")
    print(f"\n=== support occlusion ray check === {ray_checks}")
    print("\n=== directions (normal) ===")
    for name in dir_names:
        row = dir_table_normal[name]
        print(
            f"  {name:10s} n={row['samples']:6d} geom={row['rate_geom']:.4f} "
            f"eval={row['rate_eval']:.4f} covered={row['rate_covered']:.4f}"
        )
    print("\n=== bottom ===")
    for key in ("band", "normal", "union"):
        row = bottom[key]
        print(
            f"  {key:7s} n={row['samples']:6d} geom={row['rate_geom']:.4f} "
            f"eval={row['rate_eval']:.4f} covered={row['rate_covered']:.4f}"
        )

    # ---- plots -----------------------------------------------------------
    _plot_visibility(samples, vis_geom_count, vis_eval_count, geom_union, eval_union,
                     covered, dir_table_normal, dir_names, out_dir / "gt_visibility.png")
    _plot_missing(samples, loss, counts, d_noreturn, d_behind, d_other,
                  summary, dir_names, out_dir / "gt_missing.png")
    _plot_hit_classes(views, hit_class, out_dir / "per_view_first_return.png")

    # ---- dump ------------------------------------------------------------
    np.savez_compressed(
        out_dir / "gt_sample_labels.npz",
        samples=samples,
        normals=normals,
        visible_geom_count=vis_geom_count,
        visible_eval_count=vis_eval_count,
        visible_geom=geom_union,
        visible_eval=eval_union,
        covered_5mm=covered,
        loss=loss,
        nn_dist_cropped=d_crop,
        nn_dist_full=d_full,
        n_infrustum=n_infrustum,
        n_depth_invalid=n_depth_invalid,
        n_block_support=n_block_sup,
        n_block_self=n_block_self,
        n_block_other=n_block_other,
        dir_normal=dir_normal,
        dir_position=dir_pos,
    )
    payload = _jsonable(summary)
    (out_dir / "gt_visibility.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[done] {out_dir / 'gt_visibility.json'}")
    print(f"[done] elapsed {time.time() - t_start:.1f} s")
    return summary


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def _scatter(ax, x, y, c, *, title, xlabel, ylabel, cmap, norm, s=0.35, colorbar_label=None):
    sc = ax.scatter(x, y, c=c, s=s, cmap=cmap, norm=norm, linewidths=0, rasterized=False)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_aspect("equal", adjustable="box")
    return sc


def _plot_visibility(samples, vis_geom_count, vis_eval_count, geom_union, eval_union,
                     covered, dir_table, dir_names, path):
    fig = plt.figure(figsize=(15.5, 11.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.55, 0.55, 1.55])
    ax_side = fig.add_subplot(gs[0, :])
    ax_top = fig.add_subplot(gs[1, :])
    ax_hist = fig.add_subplot(gs[2, 0])
    ax_along = fig.add_subplot(gs[2, 1])
    ax_dir = fig.add_subplot(gs[2, 2])
    cmap = ListedColormap(plt.get_cmap("viridis")(np.linspace(0.05, 0.95, 7)))
    norm = BoundaryNorm(np.arange(0.5, 8.5, 1.0), cmap.N)

    def _map_panel(ax, x, y, count, title, xlabel, ylabel):
        seen = count >= 1
        ax.scatter(x, y, c="#e2e2e2", s=0.3, linewidths=0, rasterized=False)
        sc = ax.scatter(x[seen], y[seen], c=np.minimum(count[seen], 7), s=0.5,
                        cmap=cmap, norm=norm, linewidths=0, rasterized=False)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=7)
        return sc

    sc = _map_panel(ax_side, samples[:, 0], samples[:, 2], vis_geom_count,
                    "(a) GT visibility, side XZ  [geom, tau=4 mm;  light grey = never observed]",
                    "world x [m]", "world z [m]")
    _map_panel(ax_top, samples[:, 0], samples[:, 1], vis_geom_count,
               "(b) GT visibility, top XY  [geom; light grey = never observed]",
               "world x [m]", "world y [m]")
    cb = fig.colorbar(sc, ax=[ax_side, ax_top], orientation="horizontal",
                      shrink=0.55, pad=0.015, aspect=45)
    cb.set_ticks(np.arange(1, 8))
    cb.set_label("number of frames with a valid observation  (light grey = 0, never observed)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    # histogram of visible counts
    ax = ax_hist
    bins = np.arange(0, 15) - 0.5
    ax.hist(vis_geom_count, bins=bins, color="#1f77b4", alpha=0.75, label="geom (tau=4 mm)")
    ax.hist(vis_eval_count, bins=bins, color="#d62728", alpha=0.40,
            label="evaluator mask (8 mm + normal test)")
    ax.set_yscale("log")
    ax.set_title("(c) per-sample visible frame count", fontsize=9)
    ax.set_xlabel("frames with a valid observation", fontsize=8)
    ax.set_ylabel("GT samples (log)", fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)

    # coverage along x
    ax = ax_along
    edges = np.arange(-0.90, 0.91, 0.05)
    centres = 0.5 * (edges[1:] + edges[:-1])
    frac_g, frac_e, frac_c, ns = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (samples[:, 0] >= lo) & (samples[:, 0] < hi)
        n = max(int(sel.sum()), 1)
        ns.append(n)
        frac_g.append(geom_union[sel].sum() / n)
        frac_e.append(eval_union[sel].sum() / n)
        frac_c.append(covered[sel].sum() / n)
    ax.plot(centres, frac_g, "o-", ms=3, label="geom visible")
    ax.plot(centres, frac_e, "s-", ms=3, label="evaluator-visible")
    ax.plot(centres, frac_c, "^-", ms=3, label="covered @5 mm")
    ax2 = ax.twinx()
    ax2.bar(centres, ns, width=0.045, color="#dddddd", zorder=0)
    ax2.set_ylabel("GT samples per bin", fontsize=7, color="#777777")
    ax2.tick_params(labelsize=6, colors="#777777")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_title("(d) coverage along the fuselage (5 cm x bins)", fontsize=9)
    ax.set_xlabel("world x [m]   (nose at +x, tail at -x)", fontsize=8)
    ax.set_ylabel("fraction of GT samples in bin", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")
    ax.tick_params(labelsize=7)

    # direction bars
    ax = ax_dir
    xpos = np.arange(len(dir_names))
    vals_g = [dir_table[n]["rate_geom"] for n in dir_names]
    vals_e = [dir_table[n]["rate_eval"] for n in dir_names]
    vals_c = [dir_table[n]["rate_covered"] for n in dir_names]
    ax.bar(xpos - 0.27, vals_g, 0.27, label="geom", color="#1f77b4")
    ax.bar(xpos, vals_e, 0.27, label="evaluator", color="#d62728")
    ax.bar(xpos + 0.27, vals_c, 0.27, label="covered @5 mm", color="#2ca02c")
    ax.set_xticks(xpos)
    ax.set_xticklabels(dir_names, rotation=25, ha="right", fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.set_title("(e) six-direction coverage (GT normal dominant axis)", fontsize=9)
    ax.set_ylabel("fraction of samples in direction", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")
    ax.tick_params(labelsize=7)

    fig.suptitle(
        "M2-B.2 GT visibility heat map — canonical run m2b1_canonical_20261113_231016 "
        "(13 frames, FK poses, 50k GT samples, seed 0)",
        fontsize=11,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def _plot_missing(samples, loss, counts, d_noreturn, d_behind, d_other, summary, dir_names, path):
    fig = plt.figure(figsize=(15.5, 11.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[0.55, 0.55, 1.55])
    ax_side = fig.add_subplot(gs[0, :])
    ax_top = fig.add_subplot(gs[1, :])
    ax_yz = fig.add_subplot(gs[2, 0])
    ax_counts = fig.add_subplot(gs[2, 1])
    ax_prefix = fig.add_subplot(gs[2, 2])

    order = [A_NEVER, B_SELF, C_SUPPORT, D_DEPTH, O_OTHER, F_LOST, COVERED]
    colors = [CLASS_COLORS[k] for k in order]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, len(order) + 0.5, 1.0), cmap.N)
    code = np.full(loss.shape, 0, dtype=np.int8)
    for i, k in enumerate(order):
        code[loss == k] = i

    def _panel(ax, x, y, title, xlabel, ylabel):
        sc = ax.scatter(x, y, c=code, s=0.5, cmap=cmap, norm=norm, linewidths=0, rasterized=False)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=7)
        return sc

    sc = _panel(ax_side, samples[:, 0], samples[:, 2], "(a) loss class, side XZ",
                "world x [m]", "world z [m]")
    _panel(ax_top, samples[:, 0], samples[:, 1], "(b) loss class, top XY",
           "world x [m]", "world y [m]")
    cb = fig.colorbar(sc, ax=[ax_side, ax_top], orientation="horizontal",
                      shrink=0.75, pad=0.015, aspect=60)
    cb.set_ticks(range(len(order)))
    cb.set_ticklabels(
        [f"{CLASS_NAMES[k].split('_')[0]}  {counts[CLASS_NAMES[k]]}" for k in order],
        fontsize=7,
    )
    cb.ax.tick_params(labelsize=7)

    _panel(ax_yz, samples[:, 1], samples[:, 2], "(c) loss class, YZ (cross-section)",
           "world y [m]", "world z [m]")

    # counts
    ax = ax_counts
    labels = [CLASS_NAMES[k].split("_")[0] for k in order]
    vals = [counts[CLASS_NAMES[k]] for k in order]
    ax.bar(range(len(order)), vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.015, f"{v}\n{100.0 * v / loss.size:.1f}%",
                ha="center", fontsize=7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_title(
        f"(d) loss-class counts of {loss.size} GT samples  (D split: no-return {int(np.sum(d_noreturn))}, "
        f"behind {int(np.sum(d_behind))}, other {int(np.sum(d_other))})",
        fontsize=8,
    )
    ax.set_ylabel("samples", fontsize=8)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(alpha=0.3, axis="y")
    ax.tick_params(labelsize=7)

    # cumulative union by prefix
    ax = ax_prefix
    pref = summary["union_by_prefix"]
    n_total = float(loss.size)
    ax.plot(range(len(pref["geom"])), np.asarray(pref["geom"]) / n_total, "o-", ms=4, label="geom")
    ax.plot(range(len(pref["eval"])), np.asarray(pref["eval"]) / n_total, "s-", ms=4, label="evaluator")
    ax.set_xticks(range(len(pref["views"])))
    ax.set_xticklabels(pref["views"], rotation=60, fontsize=6)
    ax.set_title("(e) cumulative GT union by frame prefix", fontsize=9)
    ax.set_ylabel("GT samples / 50k", fontsize=8)
    ax.set_ylim(0, 0.55)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)

    fig.suptitle(
        "M2-B.2 GT missing-region heat map — A never in frustum / B aircraft self-occlusion / "
        "C support occlusion / D depth invalid / F seen-but-lost",
        fontsize=11,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[plot] {path}")


def _plot_hit_classes(views, hit_class, path):
    n = len(views)
    cols = 4
    rows = int(np.ceil((n + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.5 * rows), constrained_layout=True)
    axes = np.atleast_2d(axes).ravel()
    cmap = ListedColormap(["#ffffff", "#4c78a8", "#d62728", "#bcbd22", "#8c564b"])
    norm = BoundaryNorm(np.arange(-0.5, 5.5, 1.0), cmap.N)
    for ax, v in zip(axes, views):
        ax.imshow(hit_class[v["view_id"]], cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(f"{v['view_id']}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(views):]:
        ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=axes[len(views):], shrink=0.7, pad=0.02)
    cb.set_ticks([0, 1, 2, 3, 4])
    cb.set_ticklabels(["no return", "aircraft", "support", "ground", "other"], fontsize=7)
    fig.suptitle("first-return class per frame (depth image + support z-buffer + GT cloud)", fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"[plot] {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--gt", default=str(DEFAULT_GT))
    ap.add_argument("--supports", default=str(DEFAULT_SUPPORTS))
    args = ap.parse_args(argv)
    run_audit(Path(args.run_dir), Path(args.out_dir), Path(args.gt), Path(args.supports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
