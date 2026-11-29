"""M4-2.2C offline resolution sweep on recorded real RGB-D frames.

The same frames, poses and world bounds are fused at several voxel resolutions;
only the voxel size changes, so the sweep isolates quantization from coverage.
This is a **fixed-observation offline reconstruction**, not an online scan (no
NBV / closed loop / extra capture).  Ground truth is read only in the evaluation
stage, after every fusion has finished; :func:`fuse_frames` neither accepts nor
reads a GT mesh.

Usage::

    python scripts/run_m4_2_2c_resolution_experiment.py --episodes <ep> \
        --max-frames 6 --resolutions 0.08,0.04,0.02,0.01 \
        --gt assets/aircraft_fuselage_s3_gt.obj --gt-lift 0.45 \
        --out runs/m4_2_2c/resolution --label res_isaac3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from m2b.mapping.voxel_map import MapSpec, VoxelMap  # noqa: E402
from offline_eval.metrics import (  # noqa: E402
    closest_distance_to_samples,
    closest_points_on_mesh,
    load_gt_mesh,
    sample_gt_surface,
)
from scripts.run_m4_2_2b_quality_experiment import (  # noqa: E402
    Frame, _extents, _k_matrix, _load_frames,
)

SCHEMA_VERSION = "m4-2.2c.resolution.1"
MODE_NOTE = "固定观测离线重建（不是在线扫描）"
DEFAULT_RESOLUTIONS = "0.08,0.04,0.02,0.01"
DEFAULT_GT = "assets/aircraft_fuselage_s3_gt.obj"
DEFAULT_GT_LIFT_M = 0.45
DEFAULT_GT_SAMPLES = 8000
TOLERANCES_M = (0.01, 0.02, 0.04)
TOLERANCE_LABELS = tuple(f"{value:g}m" for value in TOLERANCES_M)
MIN_RELIABLE_GT_SAMPLES = 1000

CSV_FIELDS = (
    "episode_id", "resolution_m", "resolution_mm", "n_frames", "n_voxels",
    "surface_voxels", "surface_points", "map_bytes", "map_mib",
    "fusion_median_ms", "fusion_total_ms", "recall_0.01m", "recall_0.02m",
    "recall_0.04m", "precision_0.01m", "precision_0.02m", "precision_0.04m",
    "f1_0.02m", "distance_recon_to_gt_median_m", "distance_recon_to_gt_p90_m",
    "distance_gt_to_recon_median_m", "distance_gt_to_recon_p90_m",
    "chamfer_l1_m", "chamfer_l2_m2",
)
AGGREGATE_FIELDS = tuple(
    field for field in CSV_FIELDS
    if field not in ("episode_id", "resolution_m", "resolution_mm")
)
EPISODE_FIELDS = (
    "resolution_m", "resolution_mm", "n_frames", "n_voxels", "surface_voxels",
    "surface_points", "map_bytes", "map_mib", "fusion_median_ms", "fusion_total_ms",
)


# --- small helpers -----------------------------------------------------------
def resolution_label(resolution_m: float) -> str:
    """Canonical dict key for a resolution, e.g. ``0.08`` for 8 cm."""
    return f"{float(resolution_m):g}"


def parse_resolutions(text: str) -> tuple[float, ...]:
    """Parse ``"0.08,0.04,0.02,0.01"`` into positive finite floats, de-duplicated."""
    values: list[float] = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except ValueError as exc:
            raise ValueError(f"not a number: {part!r}") from exc
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"resolution must be finite and > 0, got {part!r}")
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("no resolution given")
    return tuple(values)


def _bounds_pair(bounds) -> tuple[np.ndarray, np.ndarray]:
    """Normalise ``[lo, hi]`` bounds to two float64 ``(3,)`` arrays."""
    array = np.asarray(bounds, dtype=np.float64)
    array = array.T if array.shape == (3, 2) else array  # also accept per-axis (lo, hi)
    if array.shape != (2, 3) or not np.all(np.isfinite(array)):
        raise ValueError(f"bounds must be finite [lo, hi] with shape (2,3), got {array.shape}")
    if np.any(array[1] <= array[0]):
        raise ValueError("bounds hi must be greater than lo on every axis")
    return array[0].copy(), array[1].copy()


def map_memory_bytes(voxel_map: VoxelMap) -> int:
    """Bytes actually used by the per-voxel map arrays (``state``+``dirs``+``done``)."""
    return int(voxel_map.state.nbytes + voxel_map.dirs.nbytes + voxel_map.done.nbytes)


def estimate_map_memory_bytes(bounds, resolution_m: float, *, pad: float = 0.0) -> int:
    """Pre-allocation estimate of :func:`map_memory_bytes` from bounds + resolution."""
    lo, hi = _bounds_pair(bounds)
    res = float(resolution_m)
    if not math.isfinite(res) or res <= 0.0:
        raise ValueError("resolution_m must be finite and > 0")
    dims = np.maximum(np.ceil((hi - lo + 2.0 * float(pad)) * (1.0 / res)).astype(np.int64), 1)
    return int(np.prod(dims, dtype=np.int64)) * (1 + 4 + 1)  # state+dirs+done = 6 B/voxel


# --- fusion (no GT in this path) ---------------------------------------------
def fuse_frames(frames: list[Frame], resolution: float, bounds) -> tuple[VoxelMap, list[float]]:
    """Fuse the fixed frame batch at one resolution and return ``(map, per-frame ms)``.

    Every frame contributes target-only depth (``np.where(target_mask, depth, 0)``)
    with its recorded ``world_from_camera`` pose and intrinsics.  The signature
    deliberately has no ground-truth argument: ground truth is never available
    on this path.
    """
    lo, hi = _bounds_pair(bounds)
    res = float(resolution)
    if not math.isfinite(res) or res <= 0.0:
        raise ValueError("resolution must be finite and > 0")
    voxel_map = VoxelMap(spec=MapSpec(res=res, pad=0.0), bounds=(lo, hi))
    timings_ms: list[float] = []
    for frame in frames:
        fused = np.where(frame.target_mask, frame.depth, 0.0).astype(np.float32)
        started = time.perf_counter()
        voxel_map.update(fused, frame.world_from_camera, _k_matrix(frame.intrinsics))
        timings_ms.append((time.perf_counter() - started) * 1000.0)
    return voxel_map, timings_ms


def fuse_one_resolution(frames: list[Frame], resolution: float, bounds) -> dict[str, Any]:
    """Fuse one resolution and keep only lightweight stats plus surface centres."""
    voxel_map, timings_ms = fuse_frames(frames, resolution, bounds)
    points = voxel_map.surface_points()
    map_bytes = map_memory_bytes(voxel_map)
    stats = {
        "resolution_m": float(resolution),
        "resolution_mm": float(resolution) * 1000.0,
        "n_frames": int(voxel_map.n_frames),
        "n_voxels": int(voxel_map.n),
        "dims": [int(value) for value in voxel_map.dims],
        "surface_voxels": int(voxel_map.n_surface),
        "surface_points": int(points.shape[0]),
        "n_free": int(voxel_map.n_free),
        "n_unknown": int(voxel_map.summary()["n_unknown"]),
        "map_bytes": map_bytes,
        "map_mib": map_bytes / (1024.0 * 1024.0),
        "fusion_median_ms": float(np.median(timings_ms)) if timings_ms else None,
        "fusion_total_ms": float(np.sum(timings_ms)) if timings_ms else None,
        "quantisation_upper_bound_m": 0.5 * math.sqrt(3.0) * float(resolution),
    }
    return {"resolution_m": float(resolution), "stats": stats, "surface_points": points}


# --- offline GT evaluation (the only place GT is read) -----------------------
def _distance_summary(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"count": 0, "mean_m": None, "median_m": None, "p90_m": None}
    return {
        "count": int(values.size), "mean_m": float(np.mean(values)),
        "median_m": float(np.median(values)), "p90_m": float(np.percentile(values, 90.0)),
    }


def evaluate_against_gt(points, *, gt_mesh, gt_samples, tolerances=TOLERANCES_M) -> dict[str, Any]:
    """Score surface-voxel centres against the GT mesh, in both directions.

    Definitions follow :func:`offline_eval.metrics.evaluate_cloud` exactly:
    ``gt -> recon`` uses a cKDTree over the reconstruction (recall / chamfer
    forward term), ``recon -> gt`` uses the true closest point on a GT triangle
    (precision / chamfer backward term).  An empty cloud yields ``None``
    metrics instead of zeros.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] and not np.all(np.isfinite(pts)):
        raise ValueError("points contain non-finite values")
    samples = np.asarray(gt_samples, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 3 or samples.shape[0] == 0:
        raise ValueError("gt_samples must be a non-empty (N, 3) array")
    tol = tuple(float(value) for value in tolerances)
    if not tol or any(value <= 0.0 for value in tol):
        raise ValueError("tolerances must be positive metres")
    labels = [f"{value:g}m" for value in tol]
    base = {
        "point_count": int(pts.shape[0]), "gt_sample_count": int(samples.shape[0]),
        "tolerances_m": [float(value) for value in tol],
    }
    if pts.shape[0] == 0:
        empty = _distance_summary(np.empty((0,), dtype=np.float64))
        return {
            **base, "recall": dict.fromkeys(labels), "precision": dict.fromkeys(labels),
            "f1": dict.fromkeys(labels),
            "distance": {"gt_to_recon": empty, "recon_to_gt": dict(empty)},
            "chamfer": None, "availability": "unavailable",
        }

    gt_to_recon = closest_distance_to_samples(samples, pts)
    recon_to_gt, _closest, _face_ids = closest_points_on_mesh(gt_mesh, pts)
    recall: dict[str, float] = {}
    precision: dict[str, float] = {}
    f1: dict[str, float | None] = {}
    for tau, label in zip(tol, labels):
        r = float(np.count_nonzero(gt_to_recon <= tau)) / float(samples.shape[0])
        p = float(np.count_nonzero(recon_to_gt <= tau)) / float(pts.shape[0])
        recall[label], precision[label] = r, p
        f1[label] = None if (p + r) == 0.0 else (2.0 * p * r) / (p + r)
    fwd_mean, bwd_mean = float(np.mean(gt_to_recon)), float(np.mean(recon_to_gt))
    return {
        **base, "recall": recall, "precision": precision, "f1": f1,
        "distance": {"gt_to_recon": _distance_summary(gt_to_recon),
                     "recon_to_gt": _distance_summary(recon_to_gt)},
        "chamfer": {"l1_m": 0.5 * (fwd_mean + bwd_mean),
                    "l2_m2": 0.5 * (float(np.mean(np.square(gt_to_recon)))
                                    + float(np.mean(np.square(recon_to_gt))))},
        "availability": "degraded" if samples.shape[0] < MIN_RELIABLE_GT_SAMPLES else "available",
    }


# --- tabular / aggregate output ----------------------------------------------
def build_row(episode_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """Flatten one ``(episode, resolution)`` result into a CSV/aggregate row."""
    stats, gt = result["stats"], result["gt"]
    distance = gt.get("distance") or {}
    recon, gt_to_recon = distance.get("recon_to_gt") or {}, distance.get("gt_to_recon") or {}
    chamfer = gt.get("chamfer") or {}
    row: dict[str, Any] = {"episode_id": str(episode_id)}
    row.update({field: stats.get(field) for field in EPISODE_FIELDS})
    for label in TOLERANCE_LABELS:
        row[f"recall_{label}"] = (gt.get("recall") or {}).get(label)
        row[f"precision_{label}"] = (gt.get("precision") or {}).get(label)
    row.update({
        "f1_0.02m": (gt.get("f1") or {}).get("0.02m"),
        "distance_recon_to_gt_median_m": recon.get("median_m"),
        "distance_recon_to_gt_p90_m": recon.get("p90_m"),
        "distance_gt_to_recon_median_m": gt_to_recon.get("median_m"),
        "distance_gt_to_recon_p90_m": gt_to_recon.get("p90_m"),
        "chamfer_l1_m": chamfer.get("l1_m"),
        "chamfer_l2_m2": chamfer.get("l2_m2"),
    })
    return row


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per resolution: mean/median of every numeric field across episodes."""
    groups: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(float(row["resolution_m"]), []).append(row)
    aggregate: dict[str, dict[str, Any]] = {}
    for resolution in sorted(groups):
        items = groups[resolution]
        entry: dict[str, Any] = {"resolution_m": float(resolution), "episodes": len(items)}
        for field in AGGREGATE_FIELDS:
            values = [float(row[field]) for row in items if row.get(field) is not None]
            entry[field] = {
                "mean": float(np.mean(values)) if values else None,
                "median": float(np.median(values)) if values else None,
                "n": len(values),
            }
        aggregate[resolution_label(resolution)] = entry
    return aggregate


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in CSV_FIELDS})


# --- figures -----------------------------------------------------------------
def figure_series(aggregate: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Reduce the aggregate to the four plotted series (median per resolution)."""
    def median(entry: dict[str, Any], field: str, scale: float = 1.0) -> float | None:
        block = entry.get(field)
        value = None if not isinstance(block, dict) else block.get("median")
        return None if value is None else float(value) * scale

    series: list[dict[str, Any]] = []
    for _label, entry in sorted(aggregate.items(), key=lambda item: float(item[0])):
        series.append({
            "resolution_m": float(entry["resolution_m"]),
            "recall_0.02m": median(entry, "recall_0.02m"),
            "precision_0.02m": median(entry, "precision_0.02m"),
            "distance_median_mm": median(entry, "distance_recon_to_gt_median_m", 1000.0),
            "distance_p90_mm": median(entry, "distance_recon_to_gt_p90_m", 1000.0),
            "map_mib": median(entry, "map_mib"),
            "fusion_median_ms": median(entry, "fusion_median_ms"),
            "fusion_total_ms": median(entry, "fusion_total_ms"),
        })
    return series


def make_figures(out_dir: Path, series: list[dict[str, Any]]) -> list[Path]:
    """Write the four resolution-sweep PNGs (titles carry the fixed-observation note)."""
    if not series:
        raise ValueError("cannot draw figures from an empty series")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    x_cm = [item["resolution_m"] * 100.0 for item in series]
    columns = {
        "recall": [item["recall_0.02m"] for item in series],
        "precision": [item["precision_0.02m"] for item in series],
        "distance_median": [item["distance_median_mm"] for item in series],
        "distance_p90": [item["distance_p90_mm"] for item in series],
        "memory": [item["map_mib"] for item in series],
        "fusion_median": [item["fusion_median_ms"] for item in series],
        "fusion_total": [item["fusion_total_ms"] for item in series],
    }

    def _plot(name: str, title: str, ylabel: str, lines: list[tuple[str, str, list]]) -> Path:
        fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=140)
        for label, color, values in lines:
            pairs = [(x, y) for x, y in zip(x_cm, values) if y is not None]
            if not pairs:
                continue
            xs, ys = zip(*pairs)
            ax.plot(xs, ys, marker="o", linewidth=1.6, markersize=5, color=color, label=label)
        ax.set_xlabel("体素分辨率 [cm]（越左越细）")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{MODE_NOTE}\n{title}")
        ax.grid(alpha=0.3)
        if sum(1 for _l, _c, values in lines if any(v is not None for v in values)) > 1:
            ax.legend(fontsize=8)
        fig.tight_layout()
        path = figures_dir / name
        fig.savefig(path)
        plt.close(fig)
        return path

    specs = [
        ("recall_precision_2cm.png", "表面覆盖率 @ 2 cm vs 体素分辨率", "recall / precision @ 2 cm", [
            ("recall@2cm", "#1565c0", columns["recall"]),
            ("precision@2cm", "#2e7d32", columns["precision"]),
        ]),
        ("distance_median_p90.png", "表面体素中心到 GT 网格距离 vs 体素分辨率", "recon→GT 距离 [mm]", [
            ("median", "#6a1b9a", columns["distance_median"]),
            ("p90", "#ef6c00", columns["distance_p90"]),
        ]),
        ("memory.png", "地图内存 vs 体素分辨率", "state+dirs+done 数组 [MiB]", [
            ("map memory", "#00897b", columns["memory"]),
        ]),
        ("runtime.png", "逐帧融合耗时 vs 体素分辨率", "融合耗时 [ms]", [
            ("median / frame", "#c62828", columns["fusion_median"]),
            ("total", "#5c6bc0", columns["fusion_total"]),
        ]),
    ]
    return [_plot(*spec) for spec in specs]


# --- main --------------------------------------------------------------------
def _resolve_episodes(
    root: Path, *, requested: list[str], max_frames: int, max_episodes: int
) -> list[tuple[str, list[Frame]]]:
    episodes_root = root / "episodes"
    if not episodes_root.is_dir():
        raise SystemExit(f"episodes directory not found: {episodes_root}")
    def load(name: str) -> list[Frame]:
        episode_dir = episodes_root / name
        if not episode_dir.is_dir():
            raise SystemExit(f"episode not found: {episode_dir}")
        frames = _load_frames(episode_dir, max_frames=int(max_frames))
        if not frames:
            raise SystemExit(f"episode has no usable recorded frames: {name}")
        return frames

    if requested:
        return [(name, load(name)) for name in requested]
    selected = []
    for episode_dir in sorted(episodes_root.glob("*")):
        if not episode_dir.is_dir():
            continue
        frames = _load_frames(episode_dir, max_frames=int(max_frames))
        if frames:
            selected.append((episode_dir.name, frames))
        if len(selected) >= int(max_episodes):
            break
    if not selected:
        raise SystemExit(f"no episode with usable recorded frames under {episodes_root}; "
                         "pass --episodes explicitly or check agent_memory")
    return selected


def _build_config(
    args: argparse.Namespace, *, resolutions, gt_path: Path, episodes, gt_sampling
) -> dict[str, Any]:
    spec = MapSpec()
    spec_fields = ("min_dirs", "min_angle_deg", "near", "free_stride",
                   "n_free_samples", "depth_min_m", "depth_max_m")
    return {
        "mode": "fixed_observation_offline_reconstruction", "mode_note": MODE_NOTE,
        "memory_root": str(args.memory_root),
        "episodes": [name for name, _frames in episodes],
        "max_frames": int(args.max_frames), "max_episodes": int(args.max_episodes),
        "resolutions_m": [float(value) for value in resolutions],
        "gt_mesh": str(gt_path), "gt_lift_m": float(args.gt_lift),
        "gt_samples": int(args.gt_samples), "gt_sampling": gt_sampling,
        "tolerances_m": list(TOLERANCES_M),
        "map_spec": {"res_m": [float(value) for value in resolutions], "pad": 0.0,
                     **{field: getattr(spec, field) for field in spec_fields}},
        "fusion": "target-only depth: np.where(target_mask, depth, 0.0); VoxelMap.update(fused, pose, K)",
    }


def _report_notes() -> list[str]:
    return [
        "每档使用同一批真实帧、同一 recorded pose、同一 world bounds；只有体素分辨率（及其体素数、内存、耗时）不同。",
        "这是固定观测的离线重建，不是在线扫描：没有 NBV、没有闭环、没有额外采集。",
        "量化误差理论值 sqrt(3)*r/2 只是单点误差上界（体素中心到真实表面的最大距离），不解释表面覆盖、遮挡、深度噪声与采样密度的差异。",
        "不同分辨率的表面体素总数不同（表面体素≈表面积/r²），点数、内存与耗时不能脱离分辨率直接比较；recall/precision 使用同一组 GT 采样点（固定 seed），跨分辨率可比。",
        "GT 只在评价段读取：fuse_frames(frames, resolution, bounds) 不接收也不读取 GT，GT 网格在所有融合完成后才加载。",
        "chamfer l1 = 0.5*(mean(gt_sample→recon) + mean(recon→GT mesh))；gt→recon 用 GT 采样 cKDTree，recon→gt 用三角面最近点（与 offline_eval 同定义）。",
        "target-only depth：mask 外像素置 0 后交给 VoxelMap.update；free-space carving 仍按 VoxelMap 语义执行，只影响 FREE/UNKNOWN，不改变 surface 判定。",
        "GT 采样点数见 config.gt_samples；少于 1000 时 recall/chamfer 标 degraded。",
    ]


def _write_report(
    out_dir: Path, *, config: dict[str, Any],
    per_episode: list[dict[str, Any]], aggregate: dict[str, dict[str, Any]],
) -> Path:
    payload = {
        "schema_version": SCHEMA_VERSION, "kind": "m4-2.2c-resolution-experiment",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": config, "per_episode": per_episode, "aggregate": aggregate,
        "notes": _report_notes(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "report.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-root", default="agent_memory")
    parser.add_argument("--episodes", default="",
                        help="comma-separated episode directory names; default: auto-discover")
    parser.add_argument("--max-episodes", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=6)
    parser.add_argument("--resolutions", default=DEFAULT_RESOLUTIONS)
    parser.add_argument("--gt", default=DEFAULT_GT)
    parser.add_argument("--gt-lift", type=float, default=DEFAULT_GT_LIFT_M)
    parser.add_argument("--gt-samples", type=int, default=DEFAULT_GT_SAMPLES)
    parser.add_argument("--out", default="runs/m4_2_2c/resolution")
    parser.add_argument("--label", default="")
    args = parser.parse_args(argv)

    if int(args.max_frames) < 1:
        raise SystemExit("--max-frames must be >= 1")
    if int(args.gt_samples) < 1:
        raise SystemExit("--gt-samples must be >= 1")
    try:
        resolutions = parse_resolutions(args.resolutions)
    except ValueError as exc:
        raise SystemExit(f"invalid --resolutions: {exc}") from exc

    gt_path = Path(args.gt)
    gt_path = gt_path if gt_path.is_absolute() else PROJECT_ROOT / gt_path
    if not gt_path.is_file():
        raise SystemExit(f"GT mesh not found: {gt_path}")
    memory_root = PROJECT_ROOT / args.memory_root
    if not memory_root.is_dir():
        raise SystemExit(f"memory root not found: {memory_root}")

    requested = [name.strip() for name in str(args.episodes).split(",") if name.strip()]
    episodes = _resolve_episodes(
        memory_root, requested=requested,
        max_frames=int(args.max_frames), max_episodes=int(args.max_episodes),
    )
    label = args.label or time.strftime("res_%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / args.out / label
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: fuse every episode at every resolution (GT is absent).
    fused_episodes: list[dict[str, Any]] = []
    for episode_name, frames in episodes:
        try:
            lo, hi = _extents(frames)
        except Exception as exc:  # noqa: BLE001 - surface the real cause, never fake
            raise SystemExit(f"episode {episode_name}: cannot derive bounds: {exc}") from exc
        print(f"[c] {episode_name}: {len(frames)} frames, bounds {lo.round(3)} .. {hi.round(3)}")
        results = []
        for resolution in resolutions:
            item = fuse_one_resolution(frames, resolution, (lo, hi))
            stats = item["stats"]
            print(f"[c]   {resolution:g} m: surface={stats['surface_voxels']} voxels={stats['n_voxels']} "
                  f"map={stats['map_mib']:.1f} MiB fusion_median={stats['fusion_median_ms']:.1f} ms")
            results.append(item)
        fused_episodes.append({"episode_id": episode_name, "frames": len(frames),
                               "bounds": {"lo": lo.tolist(), "hi": hi.tolist()}, "results": results})

    # Stage 2: GT is read only now, after every fusion finished.
    print(f"[c] loading GT mesh and sampling surface: {gt_path}")
    gt_mesh = load_gt_mesh(gt_path, lift_m=float(args.gt_lift))
    gt_samples, gt_sampling = sample_gt_surface(gt_mesh, count=int(args.gt_samples))
    rows: list[dict[str, Any]] = []
    for episode in fused_episodes:
        for item in episode["results"]:
            started = time.perf_counter()
            item["gt"] = evaluate_against_gt(
                item["surface_points"], gt_mesh=gt_mesh, gt_samples=gt_samples
            )
            item["gt"]["eval_ms"] = (time.perf_counter() - started) * 1000.0
            rows.append(build_row(episode["episode_id"], item))
            item.pop("surface_points", None)  # never serialise point clouds

    aggregate = aggregate_rows(rows)
    config = _build_config(args, resolutions=resolutions, gt_path=gt_path,
                           episodes=episodes, gt_sampling=gt_sampling)
    per_episode_payload = [{
        "episode_id": episode["episode_id"], "frames": episode["frames"], "bounds": episode["bounds"],
        "results": [{"resolution_m": item["resolution_m"], "stats": item["stats"], "gt": item["gt"]}
                    for item in episode["results"]],
    } for episode in fused_episodes]
    report_path = _write_report(out_dir, config=config,
                                per_episode=per_episode_payload, aggregate=aggregate)
    csv_path = out_dir / "per_resolution.csv"
    _write_csv(csv_path, rows)
    figure_paths = make_figures(out_dir, figure_series(aggregate))
    highlights = {
        key: {"episodes": entry["episodes"], "recall_0.02m_median": entry["recall_0.02m"]["median"],
              "precision_0.02m_median": entry["precision_0.02m"]["median"],
              "map_mib_median": entry["map_mib"]["median"],
              "fusion_median_ms_median": entry["fusion_median_ms"]["median"],
              "surface_voxels_median": entry["surface_voxels"]["median"]}
        for key, entry in aggregate.items()
    }
    print(json.dumps({"out_dir": str(out_dir), "report": str(report_path), "csv": str(csv_path),
                      "figures": [str(path) for path in figure_paths],
                      "episodes": [episode["episode_id"] for episode in fused_episodes],
                      "resolutions_m": [float(value) for value in resolutions],
                      "highlights": highlights}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
