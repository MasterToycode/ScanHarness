"""M2-B.2 NBV selection-bias audit for one M2-B.1 scan run (read-only).

Collects, per iteration, the candidate pool that was actually *evaluated* and
the view that was *picked*, then measures the spatial bias of that choice and
cross-checks predicted information gain against GT visibility.

What this script may and may not claim
--------------------------------------
* ``decisions/iter_XX.json`` stores only ``scored[:20]`` (``run_m2b1_scan.py``
  decides on line 489), and ``scored`` itself is already truncated by
  ``TargetNBVConfig.max_gain_candidates = 60`` over a pool that
  ``LowAngleConfig.max_candidates = 60`` truncated again.  The 720-point
  lattice (6 targets x 5 eye deltas x 12 azimuths x 2 radii) is therefore
  *never fully scored and never fully persisted*; this audit reads the top-20
  and says so instead of reconstructing anything.
* The two voxel maps are not persisted, so predicted gains cannot be recomputed
  and the candidate pool cannot be regenerated.  Only the executed geometry is
  auditable.
* GT is used offline only, exactly like ``evaluate_m2b1.py``: it never enters a
  decision and it is never written into the run directory.

Usage
-----
    D:\\isaac\\sim62\\Scripts\\python.exe scripts/audit_m2b2_nbv.py \
        --run runs/m2b1_canonical_20261113_231016 \
        --out runs/m2b2_audit/nbv_selection.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rgbd_recon.evaluation import load_reference_mesh  # noqa: E402
from rgbd_recon.multiview.evaluation import (  # noqa: E402
    MultiViewEvaluationConfig,
    _reference_samples,
    _visibility_mask,
)
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform  # noqa: E402
from rgbd_recon.types import CameraIntrinsics  # noqa: E402

# ``m2b1_t0_side_low_r1.15_a08_d-0.04``: the M2-B.1 low-angle lattice.
_POOL_ID = re.compile(
    r"^m2b1_t(?P<target>\d+)_(?P<family>[a-z_]+)_r(?P<radius>[\d.]+)"
    r"_a(?P<azimuth>\d+)_d(?P<delta>[+-][\d.]+)$"
)
# ``t0_frontier_r1.25_a00_h0.10``: legacy bootstrap pool from candidates.py.
_BOOT_ID = re.compile(
    r"^t(?P<target>\d+)_(?P<kind>[a-z_]+)_r(?P<radius>[\d.]+)"
    r"_a(?P<azimuth>\d+)_h(?P<height>[\d.]+)$"
)

#: Lattice constants of ``m2b.nbv.view_pool`` (read from the module, not assumed).
AZIMUTH_COUNT = 12
EYE_DELTAS = (-0.10, -0.04, 0.02, 0.12, 0.26)
RADII = (1.15, 1.45)
STADOFF_M = 0.55
POOL_CAP = 60
MAX_GAIN_CANDIDATES = 60
TOP_STORED = 20


def parse_candidate_id(candidate_id: str) -> dict:
    """Decode a candidate id into its lattice coordinates."""
    match = _POOL_ID.match(candidate_id)
    if match:
        azimuth_index = int(match.group("azimuth"))
        delta = float(match.group("delta"))
        return {
            "schema": "m2b1",
            "target_index": int(match.group("target")),
            "family": match.group("family"),
            "radius_m": float(match.group("radius")),
            "azimuth_index": azimuth_index,
            "azimuth_deg": azimuth_index * 360.0 / AZIMUTH_COUNT,
            "eye_height_delta_m": delta,
            "nominal_elevation_deg": math.degrees(math.atan2(delta, STADOFF_M)),
        }
    match = _BOOT_ID.match(candidate_id)
    if match:
        return {
            "schema": "legacy-bootstrap",
            "target_index": int(match.group("target")),
            "family": match.group("kind"),
            "radius_m": float(match.group("radius")),
            "azimuth_index": int(match.group("azimuth")),
            "azimuth_deg": int(match.group("azimuth")) * 360.0 / AZIMUTH_COUNT,
            "eye_height_delta_m": None,
            "nominal_elevation_deg": None,
        }
    return {"schema": "unparsed", "id": candidate_id}


def _yaw_deg(rotation) -> float:
    matrix = np.asarray(rotation, dtype=np.float64)
    return math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))


def _pose_xyz(pose: dict) -> np.ndarray:
    return np.asarray(pose["translation_to_from_m"], dtype=np.float64)


def _pose_rotation(pose: dict) -> np.ndarray:
    return np.asarray(pose["rotation_to_from"], dtype=np.float64)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3:
        return None
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _summary_stats(values) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "sum": float(arr.sum()),
    }


# --------------------------------------------------------------------------- #
# 1. decisions: pool composition + picked view, per iteration
# --------------------------------------------------------------------------- #
def collect_iterations(run_dir: Path) -> tuple[list[dict], list[dict]]:
    decisions = _load_json(run_dir / "decisions.json")
    rows: list[dict] = []
    pool_rows: list[dict] = []
    for record in decisions:
        iteration = int(record["iteration"])
        select_path = run_dir / "decisions" / f"iter_{iteration:02d}.json"
        select = _load_json(select_path) if select_path.exists() else {}

        candidate_id = record["candidate_id"]
        parsed = parse_candidate_id(candidate_id)
        base = _pose_xyz(record["base_pose"])
        camera = _pose_xyz(record["camera_pose"])
        cam_rotation = _pose_rotation(record["camera_pose"])
        view_dir = cam_rotation[:, 2]  # camera optical +Z is the view direction
        # The camera aims at the cluster centre, STADOFF_M in front of the eye.
        implied_target = camera + STADOFF_M * view_dir

        predicted = float(record["predicted_gain"])
        actual = float(record["actual_gain"])
        path_m = float(record["base_path_length_m"])
        arm_cost = float(record["arm_motion_cost_rad"])
        motion = path_m + 0.15 * arm_cost

        row = {
            "iteration": iteration,
            "candidate_id": candidate_id,
            "parse": parsed,
            "target_index": parsed.get("target_index"),
            "family": parsed.get("family"),
            "radius_m": parsed.get("radius_m"),
            "azimuth_index": parsed.get("azimuth_index"),
            "azimuth_deg": parsed.get("azimuth_deg"),
            "eye_height_delta_m": parsed.get("eye_height_delta_m"),
            "nominal_elevation_deg": parsed.get("nominal_elevation_deg"),
            "base_xy": [float(base[0]), float(base[1])],
            "base_yaw_deg": _yaw_deg(record["base_pose"]["rotation_to_from"]),
            "base_side_y": "y<0" if base[1] < 0 else "y>0",
            "camera_xyz": [float(v) for v in camera],
            "camera_side_y": "y<0" if camera[1] < 0 else "y>0",
            "implied_target_xyz": [float(v) for v in implied_target],
            "target_side_y": "y<0" if implied_target[1] < 0 else "y>0",
            "view_pitch_deg": math.degrees(math.asin(float(np.clip(view_dir[2], -1.0, 1.0)))),
            "predicted_gain": predicted,
            "actual_new_voxels": actual,
            "actual_over_predicted": (actual / predicted) if predicted > 0 else None,
            "points_added_px": None,  # filled from observations below
            "score": float(record["score"]),
            "path_m": path_m,
            "arm_cost_rad": arm_cost,
            "motion_cost": motion,
            "execution_result": record.get("execution_result"),
            "failure_reason": record.get("failure_reason"),
            "candidate_count": select.get("candidate_count"),
            "feasible_count": select.get("feasible_count"),
            "selected_rank": select.get("selected_rank"),
            "n_candidates_stored": len(select.get("candidates", [])),
        }
        rows.append(row)

        stored = select.get("candidates", [])
        parsed_stored = [parse_candidate_id(c["id"]) for c in stored]
        gains = [float(c["gain"]) for c in stored]
        pool_rows.append(
            {
                "iteration": iteration,
                "candidate_count": select.get("candidate_count"),
                "feasible_count": select.get("feasible_count"),
                "selected_rank": select.get("selected_rank"),
                "n_stored": len(stored),
                "target_indices": sorted({p.get("target_index") for p in parsed_stored}),
                "families": sorted({p.get("family") for p in parsed_stored}),
                "azimuth_indices": sorted({p.get("azimuth_index") for p in parsed_stored}),
                # per-candidate (duplicates kept) so histograms count candidates, not iterations
                "targets_all": [p.get("target_index") for p in parsed_stored],
                "families_all": [p.get("family") for p in parsed_stored],
                "azimuths_all": [p.get("azimuth_deg") for p in parsed_stored],
                "base_sides_all": [
                    "y<0" if (c.get("path_goal") and c["path_goal"][1] < 0) else "y>0" for c in stored
                ],
                "eye_deltas_m": sorted(
                    {p.get("eye_height_delta_m") for p in parsed_stored if p.get("eye_height_delta_m") is not None}
                ),
                "radii_m": sorted({p.get("radius_m") for p in parsed_stored}),
                "base_side_y_counts": {
                    side: sum(1 for c in stored if c.get("path_goal") and (c["path_goal"][1] < 0) == (side == "y<0"))
                    for side in ("y<0", "y>0")
                },
                "gain_stored": _summary_stats(gains),
                "infeasible_stored": [
                    {"id": c["id"], "gain": c["gain"], "reason": c["reason"], "score": c["score"]}
                    for c in stored
                    if not c["feasible"]
                ],
                "delta_x_targets": {  # how far the pool reaches along the fuselage axis
                    "min": None,
                    "max": None,
                },
            }
        )
        if parsed_stored:
            xs = [c["path_goal"][0] for c in stored if c.get("path_goal")]
            if xs:
                pool_rows[-1]["delta_x_targets"] = {"min": float(min(xs)), "max": float(max(xs))}
    return rows, pool_rows


def attach_observations(run_dir: Path, rows: list[dict]) -> dict:
    """Per-view map delta + coverage trajectory from ``views/*/metadata.json``."""
    observations = {}
    for view_dir in sorted((run_dir / "views").iterdir()):
        meta = _load_json(view_dir / "metadata.json")
        observations[view_dir.name] = meta
    trajectory = []
    for name in sorted(observations):
        meta = observations[name]
        delta = meta["map_delta"]
        target = delta.get("target", {})
        trajectory.append(
            {
                "view_id": name,
                "target_px": int(meta.get("labels_target_px", 0)),
                "points_added_px": int(meta.get("points_added", 0)),
                "target_surface": int(target.get("n_surface", 0)),
                "target_surface_new": int(target.get("n_surface_new", 0)),
                "target_done_new": int(target.get("n_done_new", 0)),
                "target_frontier": int(target.get("n_frontier", 0)),
                "target_est_coverage": float(target.get("est_coverage", 0.0)),
            }
        )
    for row in rows:
        key = f"iter_{int(row['iteration']):02d}"
        if key in observations:
            row["points_added_px"] = int(observations[key].get("points_added", 0))
            row["target_px"] = int(observations[key].get("labels_target_px", 0))
            row["target_est_coverage"] = float(
                observations[key]["map_delta"].get("target", {}).get("est_coverage", 0.0)
            )
            row["target_frontier_after"] = int(
                observations[key]["map_delta"].get("target", {}).get("n_frontier", 0)
            )
    return {"trajectory": trajectory}


# --------------------------------------------------------------------------- #
# 2. GT: per-view marginal visibility + region breakdown
# --------------------------------------------------------------------------- #
REGIONS = {
    # name: predicate on world GT samples (fuselage is centred at (0, 0, lift))
    "belly_z<=lift+0.04": lambda p, lift: p[:, 2] <= lift + 0.04,
    "low_band_z<=lift+0.09": lambda p, lift: p[:, 2] <= lift + 0.09,
    "top_z>=lift+0.20": lambda p, lift: p[:, 2] >= lift + 0.20,
    "flank_left_y>+0.02": lambda p, lift: p[:, 1] > 0.02,
    "flank_right_y<-0.02": lambda p, lift: p[:, 1] < -0.02,
    "nose_x>=+0.60": lambda p, lift: p[:, 0] >= 0.60,
    "tail_x<=-0.60": lambda p, lift: p[:, 0] <= -0.60,
    "mid_absx<0.60": lambda p, lift: np.abs(p[:, 0]) < 0.60,
}


def load_views(run_dir: Path, width: int, height: int) -> list[dict]:
    views = []
    for view_dir in sorted((run_dir / "views").iterdir()):
        meta = _load_json(view_dir / "metadata.json")
        pose = Transform.from_matrix(
            np.asarray(meta["camera_fk"]["matrix_to_from"], dtype=np.float64),
            from_frame=CAMERA_OPTICAL_FRAME,
            to_frame=WORLD_FRAME,
        )
        views.append(
            {
                "view_id": view_dir.name,
                "depth": np.load(view_dir / "Depth.npy"),
                "camera_pose": pose,
                "intrinsics": CameraIntrinsics(
                    width, height, 213.333333, 213.333333, 159.5, 119.5
                ),
            }
        )
    return views


def _inside_image_mask(points, normals, pose) -> np.ndarray:
    """Samples that project inside the 320x240 frame and face the camera.

    Same front-facing test as :func:`_visibility_mask`, without the depth test:
    it answers "was this surface even in the picture", which separates a framing
    failure from a depth/segmentation failure.
    """
    camera_points = pose.inverse().apply(points)
    front = (camera_points[:, 2] > 0.0) & (
        np.einsum("ij,ij->i", normals, points - np.asarray(pose.translation)) < 0.0
    )
    fx = fy = 213.333333
    cx, cy = 159.5, 119.5
    safe_z = np.where(camera_points[:, 2] > 0.0, camera_points[:, 2], 1.0)
    u = fx * camera_points[:, 0] / safe_z + cx
    v = fy * camera_points[:, 1] / safe_z + cy
    return front & (u >= 0) & (u < 320) & (v >= 0) & (v < 240)


def _region_counts(mask: np.ndarray, points: np.ndarray, lift: float) -> dict:
    return {
        name: int(np.count_nonzero(mask & predicate(points, lift)))
        for name, predicate in REGIONS.items()
    }


def gt_analysis(run_dir: Path, gt_path: Path, lift: float, width: int, height: int) -> dict:
    cfg = MultiViewEvaluationConfig(sample_count=50000, seed=0)
    mesh = load_reference_mesh(str(gt_path), center=(0.0, 0.0, lift))
    points, normals = _reference_samples(mesh, cfg.sample_count, cfg.seed)
    views = load_views(run_dir, width, height)

    union = np.zeros(points.shape[0], dtype=bool)
    per_view = []
    for view in views:
        mask, info = _visibility_mask(
            points,
            normals,
            view["camera_pose"],
            view["intrinsics"],
            np.asarray(view["depth"], dtype=np.float64),
            depth_tolerance_m=cfg.depth_tolerance_m,
        )
        inside = _inside_image_mask(points, normals, view["camera_pose"])
        new = mask & ~union
        union |= mask
        per_view.append(
            {
                "view_id": view["view_id"],
                "camera_xyz": [float(v) for v in view["camera_pose"].translation],
                "visible_samples": int(np.count_nonzero(mask)),
                "visible_fraction": float(np.count_nonzero(mask)) / points.shape[0],
                "new_samples": int(np.count_nonzero(new)),
                "new_fraction": float(np.count_nonzero(new)) / points.shape[0],
                "cumulative_visible_samples": int(np.count_nonzero(union)),
                "cumulative_fraction": float(np.count_nonzero(union)) / points.shape[0],
                "front_facing_count": info["front_facing_count"],
                "inside_image_count": info["inside_image_count"],
                "inside_by_region": _region_counts(inside, points, lift),
                "visible_by_region": _region_counts(mask, points, lift),
                "new_by_region": _region_counts(new, points, lift),
            }
        )

    total = int(points.shape[0])
    regions = {}
    for name, predicate in REGIONS.items():
        mask = predicate(points, lift)
        count = int(np.count_nonzero(mask))
        covered = int(np.count_nonzero(union & mask))
        regions[name] = {
            "sample_count": count,
            "sample_fraction": count / total,
            "covered": covered,
            "covered_fraction": (covered / count) if count else None,
        }

    # Octant cross-tab: nose/mid/tail x flank side x z band.
    x_band = np.where(points[:, 0] >= 0.60, "nose", np.where(points[:, 0] <= -0.60, "tail", "mid"))
    y_side = np.where(points[:, 1] > 0.02, "y+", np.where(points[:, 1] < -0.02, "y-", "y0"))
    z_band = np.where(
        points[:, 2] <= lift + 0.04,
        "belly",
        np.where(points[:, 2] >= lift + 0.20, "top", "side"),
    )
    octants = {}
    for xb in ("nose", "mid", "tail"):
        for ys in ("y+", "y-", "y0"):
            for zb in ("belly", "side", "top"):
                mask = (x_band == xb) & (y_side == ys) & (z_band == zb)
                count = int(np.count_nonzero(mask))
                if count == 0:
                    continue
                octants[f"{xb}|{ys}|{zb}"] = {
                    "sample_count": count,
                    "covered": int(np.count_nonzero(union & mask)),
                    "covered_fraction": float(np.count_nonzero(union & mask)) / count,
                }

    uncovered = ~union
    uncovered_by_region = {}
    for name, predicate in REGIONS.items():
        mask = predicate(points, lift) & uncovered
        uncovered_by_region[name] = {
            "uncovered_samples": int(np.count_nonzero(mask)),
            "share_of_uncovered": float(np.count_nonzero(mask)) / max(int(np.count_nonzero(uncovered)), 1),
        }

    return {
        "gt_path": str(gt_path),
        "sample_count": total,
        "union_visible_samples": int(np.count_nonzero(union)),
        "union_visible_fraction": float(np.count_nonzero(union)) / total,
        "per_view": per_view,
        "sum_visible_samples": int(sum(v["visible_samples"] for v in per_view)),
        "duplicate_visibility_ratio": float(sum(v["visible_samples"] for v in per_view))
        / max(int(np.count_nonzero(union)), 1),
        "regions": regions,
        "octants": octants,
        "uncovered_by_region": uncovered_by_region,
        "samples": points,  # popped before serialisation
        "normals": normals,
        "union": union,
        "mesh_centroid": np.asarray(mesh.centroid, dtype=np.float64).tolist(),
        "mesh_bounds": np.asarray(mesh.bounds, dtype=np.float64).tolist(),
    }


def hypothetical_lattice(gt: dict, lift: float) -> dict:
    """Score the full 12x5 low-angle lattice around the fuselage in GT terms.

    Rebuilds the *design* eye positions of ``view_pool`` (aim at the mesh
    centroid, standoff 0.55 m, 12 azimuths x 5 eye deltas, clamped to
    ``eye_z_min_m = 0.12``) and measures GT-visible / GT-new samples.  Radius is
    not a free parameter: for a fixed target the eye position depends only on
    the azimuth, so r=1.15 and r=1.45 duplicate the same camera pose.
    """
    from rgbd_recon.robot.camera_mount import camera_optical_from_look_at

    points, normals, union = gt["samples"], gt["normals"], gt["union"]
    aim = np.asarray(gt["mesh_centroid"], dtype=np.float64)
    rows = []
    for delta in EYE_DELTAS:
        for azimuth_index in range(AZIMUTH_COUNT):
            theta = 2.0 * math.pi * azimuth_index / AZIMUTH_COUNT
            eye = np.array(
                [
                    aim[0] + STADOFF_M * math.cos(theta),
                    aim[1] + STADOFF_M * math.sin(theta),
                    float(np.clip(aim[2] + delta, 0.12, 0.95)),
                ],
                dtype=np.float64,
            )
            pose = camera_optical_from_look_at(eye, aim)
            # No depth image exists for a view that was never executed, so this
            # uses the frustum + front-facing test only.  Occlusion is ignored,
            # which makes the numbers a strict upper bound; the report says so.
            mask = _geometric_visibility(points, normals, pose)
            rows.append(
                {
                    "family": classify_family(theta, delta),
                    "eye_delta_m": delta,
                    "azimuth_index": azimuth_index,
                    "azimuth_deg": azimuth_index * 30.0,
                    "eye_xyz": [float(v) for v in eye],
                    "visible_samples": int(np.count_nonzero(mask)),
                    "visible_fraction": float(np.count_nonzero(mask)) / points.shape[0],
                    "new_vs_actual_union": int(np.count_nonzero(mask & ~union)),
                    "new_fraction_vs_actual_union": float(np.count_nonzero(mask & ~union))
                    / points.shape[0],
                }
            )
    rows.sort(key=lambda r: -r["new_vs_actual_union"])
    return {
        "definition": (
            "GT-only upper bound, no depth/occlusion test (frustum + front-facing only); "
            "upper-bounds what one extra view of the shipped lattice could reveal"
        ),
        "lattice_size": len(rows),
        "per_family_best": {
            family: max((r["new_vs_actual_union"] for r in rows if r["family"] == family), default=0)
            for family in ("side_low", "under_low", "level", "high")
        },
        "top10": rows[:10],
        "all": rows,
    }


def _geometric_visibility(points, normals, pose) -> np.ndarray:
    """Frustum + front-facing test only (no occlusion), a GT upper bound."""
    camera_points = pose.inverse().apply(points)
    front = camera_points[:, 2] > 0.0
    front &= np.einsum("ij,ij->i", normals, points - np.asarray(pose.translation)) < 0.0
    fx = fy = 213.333333
    cx, cy = 159.5, 119.5
    safe_z = np.where(camera_points[:, 2] > 0.0, camera_points[:, 2], 1.0)
    u = fx * camera_points[:, 0] / safe_z + cx
    v = fy * camera_points[:, 1] / safe_z + cy
    inside = front & (u >= 0) & (u < 320) & (v >= 0) & (v < 240)
    return inside


def classify_family(theta_rad: float, delta: float) -> str:
    lateral = abs(math.sin(theta_rad))
    if lateral >= math.cos(math.radians(30.0)) and delta <= 0.02:
        return "side_low"
    if delta <= -0.04:
        return "under_low"
    if delta >= 0.20:
        return "high"
    return "level"


# --------------------------------------------------------------------------- #
# 3. bias statistics over the pool that was persisted
# --------------------------------------------------------------------------- #
def selected_geometry(rows: list[dict]) -> dict:
    """Where the 12 chosen views actually stood and what they aimed at."""
    aims = np.asarray([r["implied_target_xyz"] for r in rows], dtype=np.float64)
    cameras = np.asarray([r["camera_xyz"] for r in rows], dtype=np.float64)
    bases = np.asarray([r["base_xy"] for r in rows], dtype=np.float64)
    azimuths = sorted({float(r["azimuth_deg"]) for r in rows})
    # circular span: 0/300/330 is a 60 deg arc, not 330 deg
    gaps = [(azimuths[(i + 1) % len(azimuths)] - azimuths[i]) % 360.0 for i in range(len(azimuths))]
    span = 360.0 - max(gaps) if len(azimuths) > 1 else 0.0
    return {
        "aim_point_mean_xyz": aims.mean(axis=0).tolist(),
        "aim_point_std_m": aims.std(axis=0).tolist(),
        "aim_point_spread_xy_m": float(
            np.max(np.linalg.norm(aims[:, :2] - aims[:, :2].mean(axis=0), axis=1))
        ),
        "camera_xyz_min": cameras.min(axis=0).tolist(),
        "camera_xyz_max": cameras.max(axis=0).tolist(),
        "camera_z_range_m": float(cameras[:, 2].max() - cameras[:, 2].min()),
        "base_xy_min": bases.min(axis=0).tolist(),
        "base_xy_max": bases.max(axis=0).tolist(),
        "base_total_path_m": float(sum(r["path_m"] for r in rows)),
        "base_path_per_iteration_m": [r["path_m"] for r in rows],
        "azimuth_degrees_visited": azimuths,
        "azimuth_arc_span_deg": float(span),
        "azimuth_span_deg_if_naive_max_minus_min": float(
            max(azimuths) - min(azimuths) if azimuths else 0.0
        ),
        "view_pitch_deg_range": [
            float(min(r["view_pitch_deg"] for r in rows)),
            float(max(r["view_pitch_deg"] for r in rows)),
        ],
        "note": (
            "aim point is recovered as camera_xyz + standoff(0.55 m) * optical +Z; "
            "the run never stores target_world"
        ),
    }


def gain_versus_cost(run_dir: Path) -> dict:
    """Would a pure-gain rule have picked the same view as score = gain/motion?

    The stored ``candidates`` list is the top-20 by predicted gain, so its
    argmax gain *is* the pool's argmax gain (the other candidates have lower
    gain by construction).  The pick itself is the argmax of gain/motion over
    all scored candidates and may fall outside that top-20.
    """
    rows = []
    for iteration in range(64):
        path = run_dir / "decisions" / f"iter_{iteration:02d}.json"
        if not path.exists():
            continue
        select = _load_json(path)
        candidates = select.get("candidates", [])
        if not candidates:
            continue
        feasible = [c for c in candidates if c["feasible"]]
        best_gain = max(feasible, key=lambda c: c["gain"]) if feasible else None
        chosen = next((c for c in candidates if c["id"] == select["picked"]), None)
        rows.append(
            {
                "iteration": iteration,
                "pick": select["picked"],
                "pick_in_stored_top20": chosen is not None,
                "pick_rank_by_gain": (
                    sorted((c["gain"] for c in candidates), reverse=True).index(chosen["gain"]) + 1
                    if chosen is not None
                    else None
                ),
                "pick_gain": select["gain"],
                "pick_score": select["score"],
                "pick_path_m": select["selected"]["path_m"],
                "max_gain_candidate": best_gain["id"] if best_gain else None,
                "max_gain": best_gain["gain"] if best_gain else None,
                "max_gain_path_m": best_gain["path_m"] if best_gain else None,
                "max_gain_score": best_gain["score"] if best_gain else None,
                "gain_ratio_max_over_pick": (
                    (best_gain["gain"] / select["gain"]) if best_gain and select["gain"] else None
                ),
                "same_choice": bool(best_gain and best_gain["id"] == select["picked"]),
            }
        )
    ratios = [r["gain_ratio_max_over_pick"] for r in rows if r["gain_ratio_max_over_pick"]]
    return {
        "per_iteration": rows,
        "n_iterations": len(rows),
        "n_pick_outside_stored_top20": int(sum(1 for r in rows if not r["pick_in_stored_top20"])),
        "n_pure_gain_would_differ": int(sum(1 for r in rows if not r["same_choice"])),
        "gain_ratio_max_over_pick": _summary_stats(ratios),
        "note": (
            "score = predicted_gain / (path_m + 0.15 * arm_cost_rad); a pure-gain rule "
            "would have taken the max-gain candidate in the persisted top-20"
        ),
    }


def pool_bias(pool_rows: list[dict], rows: list[dict]) -> dict:
    all_azimuths: list[int] = []
    all_families: list[str] = []
    all_targets: list[int] = []
    all_sides: list[str] = []
    per_iteration_azimuth_span: list[int] = []
    per_iteration_family_sets: list[list[str]] = []
    for entry in pool_rows:
        all_azimuths.extend(entry["azimuths_all"])
        all_families.extend(entry["families_all"])
        all_targets.extend(entry["targets_all"])
        all_sides.extend(entry["base_sides_all"])
        azimuths = [a for a in entry["azimuths_all"] if a is not None]
        if azimuths:
            per_iteration_azimuth_span.append(max(azimuths) - min(azimuths))
        per_iteration_family_sets.append(entry["families"])

    def hist(values):
        out: dict[str, int] = {}
        for value in values:
            out[str(value)] = out.get(str(value), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: kv[0]))

    selected = [
        {
            "iteration": r["iteration"],
            "family": r["family"],
            "azimuth_deg": r["azimuth_deg"],
            "base_side": r["base_side_y"],
            "target_index": r["target_index"],
            "view_pitch_deg": r["view_pitch_deg"],
        }
        for r in rows
    ]
    return {
        "stored_candidates_total": int(sum(e["n_stored"] for e in pool_rows)),
        "stored_family_histogram": hist(all_families),
        "stored_azimuth_histogram": hist(all_azimuths),
        "stored_target_index_set": sorted({t for t in all_targets if t is not None}),
        "stored_base_side_counts": hist(all_sides),
        "stored_azimuth_span_per_iteration_deg": {
            "min": min(per_iteration_azimuth_span) if per_iteration_azimuth_span else None,
            "max": max(per_iteration_azimuth_span) if per_iteration_azimuth_span else None,
        },
        "stored_family_sets_per_iteration": per_iteration_family_sets,
        "selected_family_histogram": hist([s["family"] for s in selected]),
        "selected_azimuth_histogram": hist([s["azimuth_deg"] for s in selected]),
        "selected_base_side_counts": hist([s["base_side"] for s in selected]),
        "selected_target_index_set": sorted({s["target_index"] for s in selected}),
        "selected_view_pitch_deg": _summary_stats([s["view_pitch_deg"] for s in selected]),
        "selected_rows": selected,
        "pool_cap": POOL_CAP,
        "max_gain_candidates": MAX_GAIN_CANDIDATES,
        "top_stored": TOP_STORED,
        "lattice_size_full": 6 * len(EYE_DELTAS) * AZIMUTH_COUNT * len(RADII),
        "note": (
            "candidate_count = len(scored) (gain>=1.0 after a 60-candidate gain cap); "
            "candidates[] in decisions/iter_XX.json = the top-20 of that list by predicted gain. "
            "The 720-point lattice is never fully scored and is not recoverable."
        ),
    }


def prediction_quality(rows: list[dict]) -> dict:
    predicted = np.asarray([r["predicted_gain"] for r in rows], dtype=np.float64)
    actual = np.asarray([r["actual_new_voxels"] for r in rows], dtype=np.float64)
    ratio = np.where(predicted > 0, actual / np.maximum(predicted, 1e-9), np.nan)
    return {
        "predicted_vs_actual_pearson": _pearson(predicted, actual),
        "predicted_vs_actual_spearman": _spearman(predicted, actual),
        "predicted_total": float(predicted.sum()),
        "actual_total": float(actual.sum()),
        "predicted_mean": float(predicted.mean()),
        "actual_mean": float(actual.mean()),
        "ratio_actual_over_predicted": _summary_stats(ratio.tolist()),
        "over_predicted_rounds": [
            {"iteration": r["iteration"], "predicted": r["predicted_gain"], "actual": r["actual_new_voxels"]}
            for r in rows
            if r["actual_new_voxels"] < 0.5 * r["predicted_gain"]
        ],
        "under_predicted_rounds": [
            {"iteration": r["iteration"], "predicted": r["predicted_gain"], "actual": r["actual_new_voxels"]}
            for r in rows
            if r["actual_new_voxels"] > 1.5 * r["predicted_gain"]
        ],
        "zero_gain_rounds": [
            {"iteration": r["iteration"], "family": r["family"], "predicted": r["predicted_gain"]}
            for r in rows
            if r["actual_new_voxels"] <= 0
        ],
    }


def camera_clearance(run_dir: Path, rows: list[dict], gt_path: Path, lift_h: float) -> dict:
    """Planned vs executed camera pose and the clearance to the GT surface.

    The standoff in ``view_pool`` is measured from the target point, and that
    target is the frontier centroid, i.e. a point *inside* the aircraft.  The
    distance from the camera to the visible surface is therefore not controlled
    by ``standoff_m``; this function measures it.
    """
    import trimesh
    from scipy.spatial import cKDTree

    mesh = load_reference_mesh(str(gt_path), center=(0.0, 0.0, lift_h))
    surface = trimesh.sample.sample_surface(mesh, 200000)[0]
    tree = cKDTree(surface)

    per_view = []
    for row in rows:
        meta = _load_json(run_dir / "views" / f"iter_{row['iteration']:02d}" / "metadata.json")
        executed = np.asarray(meta["camera_fk"]["translation_to_from_m"], dtype=np.float64)
        planned = np.asarray(row["camera_xyz"], dtype=np.float64)
        per_view.append(
            {
                "iteration": row["iteration"],
                "planned_clearance_m": float(tree.query(planned)[0]),
                "executed_clearance_m": float(tree.query(executed)[0]),
                "executed_minus_planned_m": float(
                    tree.query(executed)[0] - tree.query(planned)[0]
                ),
                "execution_error_m": float(np.linalg.norm(executed - planned)),
            }
        )
    return {
        "per_view": per_view,
        "planned_clearance_m": _summary_stats([v["planned_clearance_m"] for v in per_view]),
        "executed_clearance_m": _summary_stats([v["executed_clearance_m"] for v in per_view]),
        "execution_error_m": _summary_stats([v["execution_error_m"] for v in per_view]),
        "n_planned_below_2cm": int(sum(1 for v in per_view if v["planned_clearance_m"] < 0.02)),
        "n_executed_below_2cm": int(sum(1 for v in per_view if v["executed_clearance_m"] < 0.02)),
        "note": (
            "clearance = distance from the camera origin to the GT surface sampled at "
            "200k points; view_pool only guarantees a 0.55 m standoff from the target "
            "point, and the occupancy map resolves 0.02 m, so sub-centimetre gaps are "
            "outside both the geometry model and the collision check"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=r"runs\m2b1_canonical_20261113_231016")
    parser.add_argument("--gt", default=r"assets\aircraft_fuselage_s3_gt.obj")
    parser.add_argument("--lift-h", type=float, default=0.45)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--out", default=r"runs\m2b2_audit\nbv_selection.json")
    parser.add_argument("--skip-gt", action="store_true")
    args = parser.parse_args()

    run_dir = (PROJECT_ROOT / args.run).resolve() if not Path(args.run).is_absolute() else Path(args.run)
    gt_path = (PROJECT_ROOT / args.gt).resolve() if not Path(args.gt).is_absolute() else Path(args.gt)
    out_path = (PROJECT_ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run_config = _load_json(run_dir / "run_config.json")
    summary = _load_json(run_dir / "summary.json")
    rows, pool_rows = collect_iterations(run_dir)
    observation_info = attach_observations(run_dir, rows)

    payload: dict = {
        "audit": {
            "run_dir": str(run_dir),
            "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "script": str(Path(__file__).relative_to(PROJECT_ROOT)),
            "read_only": True,
            "gt_used_in_policy": False,
            "lift_h_m": args.lift_h,
        },
        "run_config": run_config,
        "run_result": {
            "iterations": summary.get("iterations"),
            "map_points": summary.get("state", {}).get("points"),
            "map_est_coverage": summary.get("state", {}).get("est_coverage"),
            "wall_s": summary.get("wall_s"),
            "gt_used_in_policy": summary.get("gt_used_in_policy"),
        },
        "iterations": rows,
        "pool": pool_rows,
        "pool_bias": pool_bias(pool_rows, rows),
        "selected_geometry": selected_geometry(rows),
        "gain_versus_cost": gain_versus_cost(run_dir),
        "coverage_trajectory": observation_info["trajectory"],
        "prediction_quality": prediction_quality(rows),
    }

    if not args.skip_gt:
        cfg = MultiViewEvaluationConfig(sample_count=50000, seed=0)
        gt = gt_analysis(run_dir, gt_path, args.lift_h, args.width, args.height)
        payload["gt_analysis"] = {
            key: value
            for key, value in gt.items()
            if key not in ("samples", "normals", "union")
        }
        payload["gt_hypothetical_lattice"] = hypothetical_lattice(gt, args.lift_h)
        payload["camera_clearance"] = camera_clearance(run_dir, rows, gt_path, args.lift_h)

    payload["audit"]["out"] = str(out_path)
    out_path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print_report(payload)
    return 0


def print_report(payload: dict) -> None:
    """Compact console tables so the JSON is not the only way to read a run."""
    print(f"run: {payload['audit']['run_dir']}")
    print(f"out: {payload['audit'].get('out', '')}")
    print("\n== decisions ==")
    print(
        "it  family    r     az   d      base_xy            cam_z  pitch  pred  actual  ratio"
        "  score   path_m  exec"
    )
    for row in payload["iterations"]:
        ratio = row["actual_over_predicted"]
        print(
            f"{row['iteration']:2d}  {str(row['family']):9s} {row['radius_m']:.2f}"
            f"  {row['azimuth_deg']:4.0f} {row['eye_height_delta_m']:+.2f}"
            f"  ({row['base_xy'][0]:+.2f},{row['base_xy'][1]:+.2f})"
            f"  {row['camera_xyz'][2]:.2f}"
            f"  {row['view_pitch_deg']:+6.1f}"
            f"  {row['predicted_gain']:5.0f} {row['actual_new_voxels']:5.0f}"
            f"  {(f'{ratio:.2f}' if ratio is not None else '  n/a'):>5s}"
            f"  {row['score']:7.1f} {row['path_m']:6.2f}  {row['execution_result']}"
        )

    bias = payload["pool_bias"]
    print("\n== pool (persisted top-20 only) ==")
    print(f"stored candidates total: {bias['stored_candidates_total']}")
    print(f"target indices seen:     {bias['stored_target_index_set']}")
    print(f"family histogram:        {bias['stored_family_histogram']}")
    print(f"base side y<0 / y>0:     {bias['stored_base_side_counts']}")
    print(f"azimuth histogram:       {bias['stored_azimuth_histogram']}")
    print(f"selected families:       {bias['selected_family_histogram']}")
    print(f"selected base sides:     {bias['selected_base_side_counts']}")
    print(f"selected pitch (deg):    {bias['selected_view_pitch_deg']}")

    geometry = payload.get("selected_geometry")
    if geometry:
        print("\n== where the 12 views stood ==")
        print(f"aim point mean xyz:      {[round(v, 3) for v in geometry['aim_point_mean_xyz']]}")
        print(f"aim point std (m):       {[round(v, 3) for v in geometry['aim_point_std_m']]}")
        print(f"aim point max drift xy:  {geometry['aim_point_spread_xy_m']:.3f} m")
        print(f"camera xyz min/max:      {[round(v, 2) for v in geometry['camera_xyz_min']]} .."
              f" {[round(v, 2) for v in geometry['camera_xyz_max']]}")
        print(f"base xy min/max:         {[round(v, 2) for v in geometry['base_xy_min']]} .."
              f" {[round(v, 2) for v in geometry['base_xy_max']]}")
        print(f"base total path:         {geometry['base_total_path_m']:.2f} m")
        print(f"azimuths visited:        {geometry['azimuth_degrees_visited']}"
              f"  arc {geometry['azimuth_arc_span_deg']:.0f} deg")
        print(f"view pitch range:        {[round(v, 1) for v in geometry['view_pitch_deg_range']]} deg")

    cost = payload.get("gain_versus_cost")
    if cost:
        print("\n== gain vs cost (pure-gain counterfactual) ==")
        print("it  pick_gain pick_rank  max_gain  max_gain_path  gain_ratio  same_choice")
        for row in cost["per_iteration"]:
            print(
                f"{row['iteration']:2d} {row['pick_gain']:9.0f} {str(row['pick_rank_by_gain']):>9s}"
                f" {str(row['max_gain']):>9s} {str(round(row['max_gain_path_m'], 2)):>13s}"
                f" {row['gain_ratio_max_over_pick']:10.2f}  {row['same_choice']}"
            )
        print(f"pick outside stored top-20: {cost['n_pick_outside_stored_top20']}/{cost['n_iterations']}")
        print(f"pure-gain rule would differ: {cost['n_pure_gain_would_differ']}/{cost['n_iterations']}")
        print(f"gain ratio max/pick: {cost['gain_ratio_max_over_pick']}")

    quality = payload["prediction_quality"]
    print("\n== predicted vs actual ==")
    print(f"pearson={quality['predicted_vs_actual_pearson']} spearman={quality['predicted_vs_actual_spearman']}")
    print(f"predicted_total={quality['predicted_total']:.0f} actual_total={quality['actual_total']:.0f}")
    print(f"ratio actual/predicted: {quality['ratio_actual_over_predicted']}")
    print(f"over-predicted rounds:  {[r['iteration'] for r in quality['over_predicted_rounds']]}")
    print(f"under-predicted rounds: {[r['iteration'] for r in quality['under_predicted_rounds']]}")
    print(f"zero-gain rounds:       {[r['iteration'] for r in quality['zero_gain_rounds']]}")

    if "gt_analysis" not in payload:
        return
    gt = payload["gt_analysis"]
    print("\n== GT visibility (offline) ==")
    print(f"union visible: {gt['union_visible_fraction']*100:.2f}%  duplicate ratio: {gt['duplicate_visibility_ratio']:.2f}")
    for view in gt["per_view"]:
        print(
            f"  {view['view_id']:8s} vis={view['visible_samples']:5d}"
            f"  new={view['new_samples']:5d}  cum={view['cumulative_fraction']*100:6.2f}%"
        )
    print("\n-- regions --")
    for name, region in gt["regions"].items():
        print(
            f"  {name:24s} n={region['sample_count']:6d}"
            f"  covered={region['covered_fraction']*100:6.2f}%"
        )
    print("\n-- uncovered share --")
    for name, region in sorted(
        gt["uncovered_by_region"].items(), key=lambda kv: -kv[1]["share_of_uncovered"]
    ):
        print(f"  {name:24s} n={region['uncovered_samples']:6d}  {region['share_of_uncovered']*100:5.1f}%")
    print("\n-- octants (nose/mid/tail | y+/-/0 | belly/side/top) --")
    for name, region in gt["octants"].items():
        print(
            f"  {name:20s} n={region['sample_count']:5d}"
            f"  covered={region['covered_fraction']*100:6.2f}%"
        )

    print("\n-- per-view composition (in-frame / visible / new) --")
    print("view      in_frame  vis   new | in_frame by region: nose mid tail  y+  y-  belly top")
    for view in gt["per_view"]:
        inside = view["inside_by_region"]
        print(
            f"{view['view_id']:8s} {view['inside_image_count']:6d} {view['visible_samples']:5d}"
            f" {view['new_samples']:5d} |"
            f" {inside.get('nose_x>=+0.60', 0):5d} {inside.get('mid_absx<0.60', 0):5d}"
            f" {inside.get('tail_x<=-0.60', 0):5d} {inside.get('flank_left_y>+0.02', 0):5d}"
            f" {inside.get('flank_right_y<-0.02', 0):5d} {inside.get('belly_z<=lift+0.04', 0):5d}"
            f" {inside.get('top_z>=lift+0.20', 0):5d}"
        )

    clearance = payload.get("camera_clearance")
    if clearance:
        print("\n== camera clearance to the GT surface ==")
        print("it  planned_m  executed_m  exec_err_m")
        for row in clearance["per_view"]:
            print(f"{row['iteration']:2d} {row['planned_clearance_m']:10.3f} {row['executed_clearance_m']:11.3f}"
                  f" {row['execution_error_m']:10.3f}")
        print(f"planned:  {clearance['planned_clearance_m']}")
        print(f"executed: {clearance['executed_clearance_m']}")
        print(f"exec error m: {clearance['execution_error_m']}")
        print(f"below 2 cm: planned {clearance['n_planned_below_2cm']}/12"
              f"  executed {clearance['n_executed_below_2cm']}/12")

    lattice = payload["gt_hypothetical_lattice"]
    print("\n== hypothetical lattice (frustum+front-facing only, UPPER BOUND) ==")
    print(f"per-family best new-vs-actual: {lattice['per_family_best']}")
    for row in lattice["top10"][:5]:
        print(
            f"  {row['family']:9s} d={row['eye_delta_m']:+.2f} az={row['azimuth_deg']:5.0f}"
            f"  visible={row['visible_samples']:5d}"
            f"  new={row['new_vs_actual_union']:5d}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
