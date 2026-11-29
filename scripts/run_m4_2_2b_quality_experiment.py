"""M4-2.2B shadow experiment: quality layers on recorded real frames.

Replays real recorded RGB-D frames (``agent_memory/episodes/*/observations``)
through the observation-quality pipeline and validates the evidence *offline*
against GT.  Nothing here changes the map, the fusion result or the policy:
the arms differ only in which evidence is computed.

Arms
----
B0  baseline: map + cloud only (no quality)
B1  sensor + geometric
B2  B1 + cross-view consistency
B3  B2 + reliability memory
B4  B3 + predicted candidate quality, validated against an offline GT
    visibility estimate (synthetic candidate set, GT never enters the
    predictor)

Usage
-----
python scripts/run_m4_2_2b_quality_experiment.py --max-episodes 6 --max-frames 8
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.evidence.patches import SurfacePatchIndex  # noqa: E402
from agent_harness.quality.contracts import (  # noqa: E402
    QUALITY_SCHEMA_VERSION,
    RELIABILITY_STATES,
    ObservationQualityReport,
    QualityConfig,
    ReliabilitySnapshot,
)
from agent_harness.quality.pipeline import QualityPipeline  # noqa: E402
from agent_harness.quality.predicted import predict_candidate_quality  # noqa: E402
from agent_harness.quality.reliability import ReliabilityMemory  # noqa: E402
from m2b.mapping.voxel_map import MapSpec, VoxelMap  # noqa: E402
from offline_eval.metrics import closest_points_on_mesh, load_gt_mesh, sample_gt_surface  # noqa: E402

DEFAULT_GT = "assets/aircraft_fuselage_s3_gt.obj"
GT_LIFT_M = 0.45
MAP_RES_M = 0.02
PATCH_SIZE_M = 0.15
TOLERANCES = ("0.01", "0.02", "0.04")


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
@dataclass
class Frame:
    episode_id: str
    observation_id: str
    index: int
    depth: np.ndarray
    target_mask: np.ndarray
    intrinsics: dict[str, float]
    world_from_camera: np.ndarray
    step: int
    map_version: int


def _load_frames(episode_dir: Path, *, max_frames: int) -> list[Frame]:
    observations = episode_dir / "observations"
    if not observations.is_dir():
        return []
    frames: list[Frame] = []
    for obs_dir in sorted(observations.glob("obs_*")):
        meta_path = obs_dir / "meta.json"
        arrays_path = obs_dir / "arrays.npz"
        if not (meta_path.is_file() and arrays_path.is_file()):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not bool(meta.get("valid", True)):
            continue
        arrays = np.load(arrays_path)
        depth = np.asarray(arrays["depth"], dtype=np.float32)
        mask = np.asarray(arrays["target_mask"], dtype=bool)
        pose = meta.get("camera_pose") or {}
        matrix = pose.get("matrix_to_from")
        if matrix is None:
            continue
        intrinsics = {str(k): float(v) for k, v in (meta.get("intrinsics") or {}).items()}
        if not intrinsics:
            continue
        frames.append(
            Frame(
                episode_id=str(meta.get("episode_id", episode_dir.name)),
                observation_id=str(meta.get("observation_id", obs_dir.name)),
                index=int(meta.get("index", len(frames))),
                depth=depth,
                target_mask=mask,
                intrinsics=intrinsics,
                world_from_camera=np.asarray(matrix, dtype=float),
                step=int(meta.get("decision_step", len(frames))),
                map_version=int(meta.get("map_version_after", len(frames) + 1) or 0),
            )
        )
        if len(frames) >= max_frames:
            break
    return frames


def _extents(frames: list[Frame]) -> tuple[np.ndarray, np.ndarray]:
    lows, highs = [], []
    for frame in frames[: min(len(frames), 4)]:
        height, width = frame.depth.shape
        yy, xx = np.mgrid[0:height:16, 0:width:16]
        z = frame.depth[yy, xx]
        keep = np.isfinite(z) & (z > 0) & (z < 5.0)
        if not np.any(keep):
            continue
        z = z[keep]
        x = (xx[keep] - frame.intrinsics["cx"]) * z / frame.intrinsics["fx"]
        y = (yy[keep] - frame.intrinsics["cy"]) * z / frame.intrinsics["fy"]
        camera = np.stack([x, y, z, np.ones_like(z)], axis=1)
        world = camera @ frame.world_from_camera.T
        lows.append(world[:, :3].min(axis=0))
        highs.append(world[:, :3].max(axis=0))
    if not lows:
        raise RuntimeError("no finite depth in the selected frames")
    lo = np.min(np.stack(lows), axis=0) - 0.15
    hi = np.max(np.stack(highs), axis=0) + 0.15
    return lo, hi


def _k_matrix(intrinsics: dict[str, float]) -> np.ndarray:
    return np.array(
        [
            [float(intrinsics["fx"]), 0.0, float(intrinsics["cx"])],
            [0.0, float(intrinsics["fy"]), float(intrinsics["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _make_map(lo: np.ndarray, hi: np.ndarray) -> VoxelMap:
    return VoxelMap(spec=MapSpec(res=MAP_RES_M, pad=0.0), bounds=(lo, hi))


# --------------------------------------------------------------------------- #
# metrics helpers
# --------------------------------------------------------------------------- #
def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or y.size < 3:
        return None
    xr = np.argsort(np.argsort(x)).astype(float)
    yr = np.argsort(np.argsort(y)).astype(float)
    xr -= xr.mean()
    yr -= yr.mean()
    denom = math.sqrt(float((xr**2).sum()) * float((yr**2).sum()))
    if denom <= 0:
        return None
    return float((xr * yr).sum() / denom)


def _patch_errors(
    patch_index: SurfacePatchIndex, target_map: VoxelMap, gt_mesh
) -> dict[str, dict[str, float | None]]:
    surface = np.flatnonzero(target_map.state == 2)
    if surface.size == 0:
        return {}
    centres = target_map._centres(surface)
    ordinals = patch_index.voxel_patch_ordinals()[surface]
    result: dict[str, dict[str, float | None]] = {}
    distances, _, _ = closest_points_on_mesh(gt_mesh, centres)
    patch_ids = patch_index.patch_ids
    for ordinal in np.unique(ordinals):
        if ordinal < 0:
            continue
        sel = ordinals == ordinal
        values = distances[sel]
        if values.size == 0:
            continue
        result[str(patch_ids[int(ordinal)])] = {
            "voxels": int(values.size),
            "median_m": float(np.median(values)),
            "p90_m": float(np.quantile(values, 0.9)),
        }
    return result


def _gt_points(mesh, count: int = 8000) -> np.ndarray:
    samples, _ = sample_gt_surface(mesh, count=count)
    return np.asarray(samples, dtype=float)


def _visible_gt_area(
    gt_points: np.ndarray,
    *,
    world_from_camera: np.ndarray,
    intrinsics: dict[str, float],
    cell: float = 0.02,
) -> float:
    """Offline visibility estimate: z-buffered GT samples inside the frustum."""

    inv = np.linalg.inv(world_from_camera)
    homogeneous = np.concatenate([gt_points, np.ones((gt_points.shape[0], 1))], axis=1)
    camera = homogeneous @ inv.T
    z = camera[:, 2]
    keep = z > 0.05
    if not np.any(keep):
        return 0.0
    u = camera[keep, 0] / z[keep] * intrinsics["fx"] + intrinsics["cx"]
    v = camera[keep, 1] / z[keep] * intrinsics["fy"] + intrinsics["cy"]
    width = int(intrinsics["width"])
    height = int(intrinsics["height"])
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(inside):
        return 0.0
    u, v, zz = u[inside], v[inside], z[keep][inside]
    cols = np.clip((u / width * (width / cell * MAP_RES_M)).astype(int), 0, 10_000)
    rows = np.clip((v / height * (height / cell * MAP_RES_M)).astype(int), 0, 10_000)
    # coarse z-buffer: min depth per (row, col)
    zbuf: dict[int, dict[int, float]] = {}
    for row, col, depth in zip(rows, cols, zz):
        bucket = zbuf.setdefault(int(row), {})
        prev = bucket.get(int(col))
        if prev is None or depth < prev:
            bucket[int(col)] = float(depth)
    visible = 0
    for row, col, depth in zip(rows, cols, zz):
        if abs(depth - zbuf[int(row)][int(col)]) <= 0.02:
            visible += 1
    # GT surface area per sample (mesh area approximation)
    return float(visible) / float(gt_points.shape[0])


def _candidate_poses(target_map: VoxelMap, patch_index: SurfacePatchIndex, *, limit: int = 12):
    """Deterministic synthetic candidate set derived from the reconstructed map."""

    patches = sorted(patch_index.patch_ids)[:limit]
    candidates = []
    for patch_id in patches:
        record = patch_index.record(patch_id)
        if record is None or record.centroid_world_m is None:
            continue
        centre = np.asarray(record.centroid_world_m, dtype=float)
        normal = record.normal_world
        normal = (
            np.asarray(normal, dtype=float)
            if normal is not None
            else np.array([0.0, 0.0, 1.0])
        )
        norm = float(np.linalg.norm(normal)) or 1.0
        normal = normal / norm
        for standoff in (0.45, 0.65):
            eye = centre + normal * standoff
            z = centre - eye
            z /= np.linalg.norm(z)
            down = np.array([0.0, 0.0, -1.0])
            if abs(float(np.dot(z, down))) > 0.95:
                down = np.array([1.0, 0.0, 0.0])
            x = np.cross(down, z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            pose = np.eye(4)
            pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, z, eye
            candidates.append(
                {
                    "candidate_id": f"pred_{patch_id}_{standoff:.2f}",
                    "camera_pose_world_optical": pose,
                    "target_patch_ids": [patch_id],
                    "standoff_m": standoff,
                }
            )
    return candidates


# --------------------------------------------------------------------------- #
# replay
# --------------------------------------------------------------------------- #
@dataclass
class ArmResult:
    name: str
    frames: int = 0
    report_ms: list[float] = field(default_factory=list)
    statuses: dict[str, int] = field(default_factory=dict)
    cross_view_p90: list[float] = field(default_factory=list)


def _materialise_report(payload: dict[str, Any]) -> ObservationQualityReport:
    from agent_harness.quality.contracts import (
        CrossViewReport,
        GeometricQualityReport,
        PatchQualityStats,
        SensorQualityReport,
    )

    sensor = SensorQualityReport(**payload["sensor"])
    geometric = (
        None if payload.get("geometric") is None else GeometricQualityReport(**payload["geometric"])
    )
    cross = None if payload.get("cross_view") is None else CrossViewReport(**payload["cross_view"])
    patches = tuple(PatchQualityStats(**item) for item in payload.get("patch_stats") or ())
    return ObservationQualityReport(
        observation_id=payload["observation_id"],
        frame_id=payload["frame_id"],
        decision_step=payload["decision_step"],
        map_version=payload["map_version"],
        sensor=sensor,
        geometric=geometric,
        cross_view=cross,
        patch_stats=patches,
        status=payload["status"],
        cost_ms=payload.get("cost_ms"),
        unavailable=tuple(payload.get("unavailable") or ()),
    )


def replay(
    frames: list[Frame],
    *,
    enable_cross_view: bool,
    enable_reliability: bool,
    label: str,
) -> tuple[VoxelMap, SurfacePatchIndex, ReliabilityMemory | None, dict[str, Any]]:
    lo, hi = _extents(frames)
    target_map = _make_map(lo, hi)
    patch_index = SurfacePatchIndex(patch_size_m=PATCH_SIZE_M)
    pipeline = QualityPipeline(QualityConfig())
    memory = ReliabilityMemory(episode_id=label) if enable_reliability else None
    quality_history: list[ObservationQualityReport] = []
    costs: list[float] = []
    states: dict[str, int] = {}
    cross_p90: list[float] = []
    timings: dict[str, float] = {}

    for frame in frames:
        started = time.perf_counter()
        report = pipeline.assess(
            observation_id=f"{frame.observation_id}_{label}",
            frame_id=f"frm_{frame.index:06d}",
            decision_step=frame.step,
            map_version=int(target_map.n_frames) + 1,
            depth=frame.depth,
            target_mask=frame.target_mask,
            intrinsics=frame.intrinsics,
            world_from_camera=frame.world_from_camera,
            target_map=target_map,
            patch_index=patch_index,
            enable_cross_view=enable_cross_view,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        costs.append(elapsed_ms)
        quality_history.append(report)
        states[report.status] = states.get(report.status, 0) + 1
        if report.cross_view is not None and report.cross_view.p2p_p90_m is not None:
            cross_p90.append(float(report.cross_view.p2p_p90_m))
        if memory is not None:
            memory.update(
                report,
                step=frame.step,
                map_version=int(target_map.n_frames) + 1,
                evidence_version=int(target_map.n_frames) + 1,
                current_camera_pose=frame.world_from_camera,
            )
        # fuse exactly as the online loop does: target-only depth
        mask = frame.target_mask
        fused = np.where(mask, frame.depth, 0.0).astype(np.float32)
        timings_s = target_map.update(fused, frame.world_from_camera, _k_matrix(frame.intrinsics))
        patch_index.update(target_map)

    summary = {
        "label": label,
        "frames": len(frames),
        "median_ms": float(np.median(costs)) if costs else None,
        "p90_ms": float(np.quantile(costs, 0.9)) if costs else None,
        "statuses": states,
        "cross_view_p90_median": float(np.median(cross_p90)) if cross_p90 else None,
        "map": {
            "surface": int(target_map.n_surface),
            "done": int(target_map.n_done),
            "free": int(target_map.n_free),
            "frames": int(target_map.n_frames),
            "res_m": float(target_map.res),
        },
        "last_update": timings_s,
        "patches": len(patch_index.patch_ids),
    }
    return target_map, patch_index, memory, {"summary": summary, "reports": quality_history}


def _write_report(
    out_dir: Path,
    *,
    args: argparse.Namespace,
    episodes: list[dict[str, Any]],
    gt_metrics: dict[str, Any],
    b4: dict[str, Any],
) -> None:
    payload = {
        "schema_version": QUALITY_SCHEMA_VERSION,
        "kind": "m4-2.2b-quality-experiment",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "patch_size_m": PATCH_SIZE_M,
            "map_res_m": MAP_RES_M,
            "max_episodes": args.max_episodes,
            "max_frames": args.max_frames,
            "gt_mesh": args.gt,
            "gt_lift_m": GT_LIFT_M,
            "gt_samples": args.gt_samples,
            "tolerances_m": list(TOLERANCES),
        },
        "episodes": episodes,
        "gt": gt_metrics,
        "b4_prediction": b4,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _goals(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate evidence-vs-GT relations across episodes."""

    pairs = {"reliability_score": [], "cross_view_p90_m": [], "valid_depth_ratio": []}
    errors = []
    states: dict[str, int] = {state: 0 for state in RELIABILITY_STATES}
    for episode in episodes:
        gt = episode.get("gt_patches") or {}
        snapshot = episode.get("reliability") or {}
        by_patch = {item["patch_id"]: item for item in snapshot.get("patches") or ()}
        for patch_id, error in gt.items():
            if patch_id not in by_patch:
                continue
            item = by_patch[patch_id]
            state = str(item.get("state", "UNKNOWN"))
            states[state] = states.get(state, 0) + 1
            errors.append(float(error["median_m"]))
            score = item.get("score")
            if score is not None:
                pairs["reliability_score"].append(float(score))
            else:
                pairs["reliability_score"].append(float("nan"))
            cross = item.get("cross_view_p90_m")
            pairs["cross_view_p90_m"].append(float("nan") if cross is None else float(cross))
            valid = item.get("valid_depth_ratio")
            pairs["valid_depth_ratio"].append(float("nan") if valid is None else float(valid))
    error_array = np.asarray(errors, dtype=float)
    result: dict[str, Any] = {"patch_samples": int(error_array.size), "states": states}
    for key, values in pairs.items():
        array = np.asarray(values, dtype=float)
        keep = np.isfinite(array)
        result[key] = {
            "usable": int(keep.sum()),
            "spearman_vs_error": (
                None if keep.sum() < 3 else _spearman(array[keep], error_array[keep])
            ),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-root", default="agent_memory")
    parser.add_argument("--episode", action="append", default=[])
    parser.add_argument("--max-episodes", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--gt", default=DEFAULT_GT)
    parser.add_argument("--gt-samples", type=int, default=8000)
    parser.add_argument("--out", default="runs/m4_2_2b/quality")
    parser.add_argument("--label", default="")
    parser.add_argument("--skip-b4", action="store_true")
    args = parser.parse_args(argv)

    root = PROJECT_ROOT / args.memory_root
    if not root.is_dir():
        raise SystemExit(f"memory root not found: {root}")
    wanted = set(args.episode)
    candidates = [path for path in sorted(root.glob("episodes/*")) if path.is_dir()]
    if wanted:
        candidates = [path for path in candidates if path.name in wanted]

    gt_mesh = load_gt_mesh(PROJECT_ROOT / args.gt, lift_m=GT_LIFT_M)
    gt_points = _gt_points(gt_mesh, count=int(args.gt_samples))

    label = args.label or time.strftime("b_quality_%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / args.out / label
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes: list[dict[str, Any]] = []
    b4_rows: list[dict[str, Any]] = []
    for episode_dir in candidates:
        frames = _load_frames(episode_dir, max_frames=int(args.max_frames))
        if len(frames) < 3:
            continue
        if len(episodes) >= int(args.max_episodes):
            break
        print(f"[b] episode {episode_dir.name}: {len(frames)} frames")
        try:
            target_map, patch_index, memory, b3 = replay(
                frames, enable_cross_view=True, enable_reliability=True, label=episode_dir.name
            )
        except Exception as exc:  # pragma: no cover - report, never fake
            print(f"[b] episode {episode_dir.name} failed: {type(exc).__name__}: {exc}")
            episodes.append({"episode_id": episode_dir.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        gt_patches = _patch_errors(patch_index, target_map, gt_mesh)
        snapshot = memory.snapshot().as_dict() if memory is not None else {}
        episode_payload = {
            "episode_id": episode_dir.name,
            "frames": len(frames),
            "quality": b3["summary"],
            "reliability": snapshot,
            "gt_patches": gt_patches,
            "patch_ids_with_gt": len(gt_patches),
        }
        episodes.append(episode_payload)

        if not args.skip_b4:
            for candidate in _candidate_poses(target_map, patch_index):
                predicted = predict_candidate_quality(
                    candidate,
                    target_map=target_map,
                    patch_index=patch_index,
                    reliability=memory.snapshot() if memory is not None else None,
                    intrinsics=frames[0].intrinsics,
                )
                actual = _visible_gt_area(
                    gt_points,
                    world_from_camera=np.asarray(candidate["camera_pose_world_optical"], dtype=float),
                    intrinsics=frames[0].intrinsics,
                )
                b4_rows.append(
                    {
                        "episode_id": episode_dir.name,
                        "candidate_id": candidate["candidate_id"],
                        "predicted_visible_known_surface_m2": predicted.predicted_visible_known_surface_m2,
                        "predicted_confidence": predicted.prediction_confidence,
                        "actual_visible_gt_fraction": actual,
                        "unavailable": list(predicted.unavailable),
                    }
                )
        print(
            f"[b]   patches={len(patch_index.patch_ids)} surface={target_map.n_surface} "
            f"median={b3['summary']['median_ms']:.1f} ms"
        )

    gt_metrics = _goals(episodes)
    predicted_values = np.asarray(
        [
            float(row["predicted_visible_known_surface_m2"])
            for row in b4_rows
            if row.get("predicted_visible_known_surface_m2") is not None
        ],
        dtype=float,
    )
    actual_values = np.asarray(
        [float(row["actual_visible_gt_fraction"]) for row in b4_rows],
        dtype=float,
    )[: predicted_values.size]
    b4_summary = {
        "candidates": len(b4_rows),
        "usable": int(predicted_values.size),
        "spearman_predicted_vs_gt_visible": (
            None if predicted_values.size < 3 else _spearman(predicted_values, actual_values)
        ),
        "rows": b4_rows[:400],
    }
    _write_report(out_dir, args=args, episodes=episodes, gt_metrics=gt_metrics, b4=b4_summary)
    print(json.dumps({"out_dir": str(out_dir), "gt": gt_metrics, "b4": {
        "candidates": b4_summary["candidates"],
        "usable": b4_summary["usable"],
        "spearman": b4_summary["spearman_predicted_vs_gt_visible"],
    }}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
