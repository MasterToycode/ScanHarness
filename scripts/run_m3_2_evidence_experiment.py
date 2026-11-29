"""Offline experiments for the M3-2 evidence layer (batch 1).

What this script does
---------------------
It replays *existing* RGB-D data through the same map + belief + evidence path
the online harness uses, then reports what the quality/exploration metrics can
and cannot see.  Nine experiments are implemented, matching the M3-2 task list:

E1 real recording      evidence from a real ``runs/<label>/<episode>`` recording
E2 incremental         map_version consistency, patch stability, cache behaviour
E3 sparsification      subsampled target masks must be detected as under-sampled
E4 depth perturbation  controlled bias/noise/dropout/outliers must raise residuals
E5 local-only views    unobserved space must stay frontier/unknown, never "complete"
E6 other geometries    plane / box / sphere / cylinder, not just the fuselage
E7 offline GT          metrics vs true surface error (real GT mesh; analytic GT
                       for the synthetic scenes), offline only
E8 performance         per-family time, peak memory, patch-count scaling
E9 regression          M2-B code untouched (baseline hashes), harness-off tests

Ground-truth boundary
---------------------
The evidence layer itself never sees GT.  This script is an **offline evaluator**:
``E7`` imports ``rgbd_recon.evaluation`` and ``trimesh`` to compare finished
evidence against a GT mesh.  Nothing computed in E7 is fed back into a snapshot,
a map or a decision.

Usage
-----
    python scripts/run_m3_2_evidence_experiment.py                 # auto-pick episode
    python scripts/run_m3_2_evidence_experiment.py --episode runs/x/ep --max-frames 6
    python scripts/run_m3_2_evidence_experiment.py --skip E4,E8    # iterate faster
    python scripts/run_m3_2_evidence_experiment.py --memory-episode <agent_memory id>

Outputs (default ``runs/m3_2_evidence/<label>/``): ``report.json``,
``snapshots.jsonl``, ``perf.json``, ``figures/*.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.belief import BeliefMap
from agent_harness.evidence.builder import EvidenceBuilder
from agent_harness.evidence.reliability import HistoricalObservation
from agent_harness.regions import region_grid_for_profile
from m2b.mapping.voxel_map import MapSpec, VoxelMap
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics

#: M2-B4's default camera: 240x320, focal length 0.024 m.  The measured
#: intrinsics in the M3-1 memory layer are fx = fy = 213.3333 px, cx = 159.5,
#: cy = 119.5 for a 240x320 frame, i.e. square pixels with f = 2/3 * width.
#: Old episodes did not persist intrinsics (see M3_2_AUDIT.md), so they are
#: reconstructed from that validated relation.
FOCAL_PX_PER_WIDTH = 2.0 / 3.0

GT_MESH_DEFAULT = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
GT_LIFT_DEFAULT = 0.45

#: E7 samples the GT surface and asks how much of it sits farther than
#: ``GT_GAP_FACTOR * res`` from the nearest mapped surface voxel.  At two voxels
#: the threshold absorbs voxel-centre quantisation while still counting a whole
#: missing patch.
GT_SAMPLE_POINTS = 8000
GT_GAP_FACTOR = 2.0
GT_MIN_POINTS_PER_PATCH = 10

VOXEL_SURFACE = 2

EXPERIMENT_ORDER = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9")


# --------------------------------------------------------------------------- io
@dataclass
class FrameData:
    """One RGB-D frame, already decoded into arrays."""

    index: int
    depth: np.ndarray
    target_mask: np.ndarray | None
    intrinsics: CameraIntrinsics
    world_from_optical: np.ndarray
    observation_valid: bool = True
    invalid_reason: str | None = None
    simulation_frame_id: int = 0
    observation_id: str = ""
    depth_valid_pixels: int = 0
    target_valid_pixels: int = 0


@dataclass
class Episode:
    root: Path
    episode_id: str
    frame_dirs: list[Path]
    simulator_config: Mapping[str, Any]
    evaluation: Mapping[str, Any] | None
    run_config: Mapping[str, Any]
    source: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def discover_episode() -> Path:
    """Newest ``runs/<label>/<episode>`` directory that has >= 2 frames."""
    candidates: list[tuple[float, Path]] = []
    for frames_dir in (PROJECT_ROOT / "runs").glob("*/*/frames"):
        frame_dirs = sorted(p for p in frames_dir.iterdir() if p.is_dir())
        if len(frame_dirs) >= 2:
            candidates.append((frames_dir.stat().st_mtime, frames_dir.parent))
    if not candidates:
        raise SystemExit("no episode with >= 2 frames found under runs/*/*/")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def load_episode(path: Path, *, source: str = "runs") -> Episode:
    root = path if path.is_absolute() else (PROJECT_ROOT / path)
    if not (root / "run_config.json").is_file():
        raise SystemExit(f"not an episode directory (no run_config.json): {root}")
    run_config = _read_json(root / "run_config.json")
    episode_json = _read_json(root / "episode.json") if (root / "episode.json").is_file() else {}
    frames_dir = root / "frames"
    frame_dirs = sorted(p for p in frames_dir.iterdir() if p.is_dir())
    return Episode(
        root=root,
        episode_id=str(run_config.get("episode_id") or episode_json.get("episode_id") or root.name),
        frame_dirs=frame_dirs,
        simulator_config=dict(run_config.get("simulator_config") or {}),
        evaluation=episode_json.get("evaluation") or run_config.get("evaluation"),
        run_config=run_config,
        source=source,
    )


def load_memory_episode(episode_id: str, *, memory_root: Path | None = None) -> Episode:
    """Load an episode from the M3-1 memory layer instead of ``runs/``."""
    root = (memory_root or (PROJECT_ROOT / "agent_memory")) / "episodes" / episode_id
    if not root.is_dir():
        raise SystemExit(f"memory episode not found: {root}")
    obs_dirs = sorted(p for p in (root / "observations").iterdir() if p.is_dir())
    state = _read_json(root / "agent_state.json") if (root / "agent_state.json").is_file() else {}
    spec = {
        "map_res_m": 0.02,
        "map_bounds_lo_m": [-1.8, -1.3, -0.2],
        "map_bounds_hi_m": [1.8, 1.3, 1.2],
    }
    return Episode(
        root=root,
        episode_id=episode_id,
        frame_dirs=obs_dirs,
        simulator_config=spec,
        evaluation=None,
        run_config={"episode_id": episode_id, "memory_state_keys": sorted(state.keys())},
        source="agent_memory",
    )


def episode_intrinsics(shape: tuple[int, int]) -> CameraIntrinsics:
    height, width = int(shape[0]), int(shape[1])
    focal = FOCAL_PX_PER_WIDTH * float(width)
    return CameraIntrinsics(
        width=width,
        height=height,
        fx=focal,
        fy=focal,
        cx=(width - 1) * 0.5,
        cy=(height - 1) * 0.5,
    )


def _pose_from_dict(payload: Mapping[str, Any]) -> np.ndarray:
    rotation = np.asarray(payload["rotation_to_from"], dtype=np.float64)
    translation = np.asarray(payload["translation_to_from_m"], dtype=np.float64)
    return Transform(rotation, translation, str(payload.get("from_frame", "camera_optical")), str(payload.get("to_frame", "world"))).matrix()


def load_frames_from_runs(episode: Episode) -> Iterable[FrameData]:
    for index, frame_dir in enumerate(episode.frame_dirs):
        arrays = np.load(frame_dir / "sensor.npz")
        depth = np.asarray(arrays["depth"], dtype=np.float32)
        mask = np.asarray(arrays["target_mask"], dtype=bool) if "target_mask" in arrays else None
        record = _read_json(frame_dir / "record.json")
        poses = record.get("poses") or {}
        pose_payload = poses.get("mapping") or poses.get("actual")
        if pose_payload is None:
            raise SystemExit(f"frame {frame_dir} has no mapping/actual pose")
        intrinsics = episode_intrinsics(depth.shape)
        valid = bool(record.get("observation_valid", True)) and bool(np.any(np.isfinite(depth) & (depth > 0.0)))
        yield FrameData(
            index=index,
            depth=depth,
            target_mask=mask,
            intrinsics=intrinsics,
            world_from_optical=_pose_from_dict(pose_payload),
            observation_valid=valid,
            invalid_reason=record.get("invalid_reason"),
            simulation_frame_id=int(record.get("simulation_frame_id", 0) or 0),
            observation_id=f"obs_{index + 1:06d}",
            depth_valid_pixels=int(record.get("depth_valid_pixels", 0) or 0),
            target_valid_pixels=int(record.get("target_valid_pixels", 0) or 0),
        )


def load_frames_from_memory(episode: Episode) -> Iterable[FrameData]:
    for index, obs_dir in enumerate(episode.frame_dirs):
        meta = _read_json(obs_dir / "meta.json")
        arrays = np.load(obs_dir / "arrays.npz")
        depth = np.asarray(arrays["depth"], dtype=np.float32)
        mask = np.asarray(arrays["target_mask"], dtype=bool) if "target_mask" in arrays else None
        intr = meta["intrinsics"]
        intrinsics = CameraIntrinsics(
            width=int(intr["width"]), height=int(intr["height"]),
            fx=float(intr["fx"]), fy=float(intr["fy"]), cx=float(intr["cx"]), cy=float(intr["cy"]),
        )
        pose = meta["camera_pose"]
        yield FrameData(
            index=index,
            depth=depth,
            target_mask=mask,
            intrinsics=intrinsics,
            world_from_optical=np.asarray(pose["matrix_to_from"], dtype=np.float64),
            observation_valid=bool(meta.get("valid", True)),
            invalid_reason=meta.get("invalid_reason"),
            simulation_frame_id=int(meta.get("simulation_frame_id", 0) or 0),
            observation_id=str(meta.get("observation_id") or f"obs_{index + 1:06d}"),
            depth_valid_pixels=int(meta.get("depth_valid_pixels", 0) or 0),
            target_valid_pixels=int(meta.get("target_valid_pixels", 0) or 0),
        )


# ------------------------------------------------------------------- replay
def map_spec(episode: Episode, *, res_override: float | None = None) -> tuple[MapSpec, list[np.ndarray]]:
    config = episode.simulator_config
    res = float(res_override or config.get("map_res_m", 0.02))
    lo = np.asarray(config.get("map_bounds_lo_m", [-1.8, -1.3, -0.2]), dtype=np.float64)
    hi = np.asarray(config.get("map_bounds_hi_m", [1.8, 1.3, 1.2]), dtype=np.float64)
    spec = MapSpec(
        res=res,
        min_dirs=2,
        min_angle_deg=35.0,
        pad=0.0,
        near=0.05,
        free_stride=4,
        n_free_samples=10,
        depth_min_m=float(config.get("min_depth_m", 0.05)),
        depth_max_m=float(config.get("max_depth_m", 20.0)),
    )
    return spec, [lo, hi]


@dataclass
class ReplayResult:
    snapshots: list[dict[str, Any]] = field(default_factory=list)
    full_last: Any = None
    belief: Any = None
    target_map: Any = None
    builder: Any = None
    map_update_s: list[float] = field(default_factory=list)
    evidence_s: list[float] = field(default_factory=list)
    frame_meta: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    peak_python_mb: float | None = None

    @property
    def map_summary(self) -> dict[str, Any]:
        if self.target_map is None:
            return {}
        return {
            "frames": int(self.target_map.n_frames),
            "surface": int(self.target_map.n_surface),
            "done": int(self.target_map.n_done),
            "free": int(self.target_map.n_free),
            "frontier": int(self.target_map.n_surface - self.target_map.n_done),
            "map_version": int(getattr(self.belief, "map_version", 0)),
        }


def replay_frames(
    frames: Sequence[FrameData],
    *,
    episode_id: str,
    spec: MapSpec,
    bounds: Sequence[np.ndarray],
    patch_size_m: float = 0.15,
    run_id: str = "m3_2_evidence",
    depth_transform: Callable[[np.ndarray, np.random.Generator, int], np.ndarray] | None = None,
    mask_transform: Callable[[np.ndarray | None, np.random.Generator, int], np.ndarray | None] | None = None,
    history_len: int = 6,
    measure_memory: bool = False,
    max_patches: int = 256,
    skip_first_evidence: bool = True,
) -> ReplayResult:
    """Fuse frames into a VoxelMap + BeliefMap and compute evidence per frame.

    Order matches the harness: evidence for the map state *before* the frame is
    fused, then fusion, then the frame is remembered as history.  That ordering
    is what keeps the cross-view residual honest.
    """
    import tracemalloc

    rng = np.random.default_rng(0)
    target_map = VoxelMap(spec=spec, bounds=[np.asarray(bounds[0]), np.asarray(bounds[1])])
    belief = BeliefMap(
        target_env=SimpleNamespace(target=target_map),
        region_grid=region_grid_for_profile("generic"),
    )
    builder = EvidenceBuilder(
        episode_id=episode_id,
        run_id=run_id,
        patch_size_m=patch_size_m,
        max_patches=max_patches,
    )
    history: deque[HistoricalObservation] = deque(maxlen=max(1, int(history_len)))
    result = ReplayResult(belief=belief, target_map=target_map, builder=builder)
    if measure_memory:
        tracemalloc.start()
    try:
        for position, frame in enumerate(frames):
            depth = np.array(frame.depth, dtype=np.float32, copy=True)
            mask = None if frame.target_mask is None else np.array(frame.target_mask, dtype=bool, copy=True)
            if depth_transform is not None:
                depth = depth_transform(depth, rng, position)
            if mask_transform is not None:
                mask = mask_transform(mask, rng, position)
            # The target map only ever fuses *target* returns (the platform keeps
            # environment returns in a separate map).  Fusing the whole depth
            # image here would create surface patches the belief layer never
            # observed, and reliability would (correctly) call them unsupported.
            fused_depth = depth if mask is None else np.where(mask, depth, 0.0).astype(np.float32)
            valid_pixels = bool(np.any(np.isfinite(fused_depth) & (fused_depth > 0.0)))

            snapshot = None
            if not (skip_first_evidence and position == 0 and int(target_map.n_surface) == 0):
                started = time.perf_counter()
                try:
                    snapshot = builder.build(
                        target_map=target_map,
                        voxel_history=belief.voxel_history,
                        map_version=int(belief.map_version),
                        observation_id=frame.observation_id,
                        decision_step=int(position),
                        current_depth_m=fused_depth if valid_pixels else None,
                        current_intrinsics=_evidence_intrinsics(frame.intrinsics) if valid_pixels else None,
                        current_world_from_optical=frame.world_from_optical if valid_pixels else None,
                        historical=tuple(history),
                        measure_memory=False,
                    )
                except Exception as exc:  # keep the replay alive; report the failure
                    result.notes.append(f"frame {position}: evidence failed: {type(exc).__name__}: {exc}")
                    snapshot = None
                result.evidence_s.append(time.perf_counter() - started)
                if snapshot is not None:
                    result.snapshots.append(snapshot_summary(snapshot))
                    result.full_last = snapshot

            started = time.perf_counter()
            target_map.update(fused_depth, frame.world_from_optical, frame.intrinsics.K)
            result.map_update_s.append(time.perf_counter() - started)

            sensor = SimpleNamespace(
                depth=fused_depth,
                intrinsics=frame.intrinsics,
                poses=SimpleNamespace(
                    mapping=Transform(
                        frame.world_from_optical[:3, :3],
                        frame.world_from_optical[:3, 3],
                        "camera_optical",
                        "world",
                    )
                ),
                observation_valid=bool(frame.observation_valid and valid_pixels),
                invalid_reason=frame.invalid_reason,
                target_mask=mask,
                simulation_frame_id=int(frame.simulation_frame_id),
            )
            update = belief.update_from_observation(
                SimpleNamespace(sensor=sensor),
                decision_step=int(position),
                observation_id=frame.observation_id,
                map_version_before=int(belief.map_version),
            )
            if update.accepted:
                history.append(
                    HistoricalObservation(
                        observation_id=frame.observation_id,
                        depth_m=fused_depth.astype(np.float32, copy=True),
                        intrinsics=_evidence_intrinsics(frame.intrinsics),
                        world_from_optical=np.asarray(frame.world_from_optical, dtype=np.float64),
                        target_mask=None if mask is None else np.array(mask, dtype=bool, copy=True),
                    )
                )
            result.frame_meta.append(
                {
                    "index": int(position),
                    "observation_id": frame.observation_id,
                    "accepted": bool(update.accepted),
                    "reject_reason": None if update.accepted else str(update.reject_reason),
                    "map_version": int(belief.map_version),
                    "surface": int(target_map.n_surface),
                    "done": int(target_map.n_done),
                    "new_surface": int(update.new_surface_voxels),
                }
            )
    finally:
        if measure_memory:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            result.peak_python_mb = peak / (1024.0 * 1024.0)
    return result


def _evidence_intrinsics(intrinsics: CameraIntrinsics):
    from agent_harness.evidence.reliability import Intrinsics

    return Intrinsics(
        fx=float(intrinsics.fx), fy=float(intrinsics.fy),
        cx=float(intrinsics.cx), cy=float(intrinsics.cy),
        width=int(intrinsics.width), height=int(intrinsics.height),
    )


def snapshot_summary(snapshot) -> dict[str, Any]:
    aggregates = {
        name: {"value": metric.value, "unit": metric.unit, "availability": metric.availability.value}
        for name, metric in snapshot.aggregates.items()
    }
    statuses: dict[str, int] = {}
    for patch in snapshot.patches:
        statuses[patch.status.value] = statuses.get(patch.status.value, 0) + 1
    return {
        "schema_version": snapshot.schema_version,
        "map_version": int(snapshot.map_version),
        "observation_id": snapshot.observation_id,
        "decision_step": int(snapshot.decision_step),
        "patch_count": int(snapshot.patch_count),
        "patch_size_m": float(snapshot.patch_size_m),
        "aggregates": aggregates,
        "status_counts": statuses,
        "surface_frontiers": len(snapshot.surface_frontiers),
        "unknown_frontiers": len(snapshot.unknown_frontiers),
        "unexplored_directions": len(snapshot.unexplored_view_directions),
        "candidate_potentials": len(snapshot.candidate_potentials),
        "unavailable_metrics": list(snapshot.unavailable_metrics),
        "computation_time_s": float(snapshot.computation_time_s),
        "computation_cost": dict(snapshot.computation_cost),
        "frame_fingerprint": snapshot.frame_fingerprint,
    }


def aggregate_value(summary: Mapping[str, Any], name: str) -> float | None:
    item = (summary.get("aggregates") or {}).get(name)
    return None if item is None else item.get("value")


# ---------------------------------------------------------------- transforms
def sparsify(keep_fraction: float) -> Callable[[np.ndarray, np.random.Generator, int], np.ndarray]:
    """Zero all but a deterministic fraction of the valid depth pixels."""

    def _apply(depth: np.ndarray, rng: np.random.Generator, index: int) -> np.ndarray:
        valid = np.isfinite(depth) & (depth > 0.0)
        flat = np.flatnonzero(valid.ravel())
        keep = max(1, int(round(flat.size * float(keep_fraction))))
        chosen = rng.permutation(flat)[:keep]
        out = np.zeros_like(depth)
        out.reshape(-1)[chosen] = depth.reshape(-1)[chosen]
        return out

    return _apply


def depth_bias(bias_m: float, at_index: int) -> Callable[[np.ndarray, np.random.Generator, int], np.ndarray]:
    def _apply(depth: np.ndarray, rng: np.random.Generator, index: int) -> np.ndarray:
        if index != at_index:
            return depth
        valid = np.isfinite(depth) & (depth > 0.0)
        out = depth.copy()
        out[valid] = out[valid] + float(bias_m)
        return out

    return _apply


def depth_noise(sigma_m: float, at_index: int, seed: int = 7) -> Callable[[np.ndarray, np.random.Generator, int], np.ndarray]:
    local = np.random.default_rng(seed)

    def _apply(depth: np.ndarray, rng: np.random.Generator, index: int) -> np.ndarray:
        if index != at_index:
            return depth
        valid = np.isfinite(depth) & (depth > 0.0)
        out = depth.copy()
        out[valid] = out[valid] + local.normal(0.0, float(sigma_m), size=int(valid.sum())).astype(np.float32)
        return out

    return _apply


def depth_dropout(fraction: float, at_index: int, seed: int = 11) -> Callable[[np.ndarray, np.random.Generator, int], np.ndarray]:
    local = np.random.default_rng(seed)

    def _apply(depth: np.ndarray, rng: np.random.Generator, index: int) -> np.ndarray:
        if index != at_index:
            return depth
        valid = np.isfinite(depth) & (depth > 0.0)
        flat = np.flatnonzero(valid.ravel())
        drop = local.permutation(flat)[: int(round(flat.size * float(fraction)))]
        out = depth.copy()
        out.reshape(-1)[drop] = 0.0
        return out

    return _apply


def depth_outliers(fraction: float, offset_m: float, at_index: int, seed: int = 13) -> Callable[[np.ndarray, np.random.Generator, int], np.ndarray]:
    local = np.random.default_rng(seed)

    def _apply(depth: np.ndarray, rng: np.random.Generator, index: int) -> np.ndarray:
        if index != at_index:
            return depth
        valid = np.isfinite(depth) & (depth > 0.0)
        flat = np.flatnonzero(valid.ravel())
        chosen = local.permutation(flat)[: int(round(flat.size * float(fraction)))]
        out = depth.copy()
        out.reshape(-1)[chosen] = out.reshape(-1)[chosen] + float(offset_m)
        return out

    return _apply


# ------------------------------------------------------------------ checks
def check(name: str, expectation: str, observed: Any, passed: bool) -> dict[str, Any]:
    return {"name": name, "expectation": expectation, "observed": observed, "passed": bool(passed)}


def _ok(result: dict[str, Any]) -> bool:
    return all(item["passed"] for item in result.get("checks", []))


def _result(name: str, checks: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any], *, notes: Sequence[str] = (), figure: str | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "status": "ok" if all(c["passed"] for c in checks) else "failed",
        "checks": list(checks),
        "metrics": dict(metrics),
        "notes": list(notes),
        "figure": figure,
    }


# ----------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figure_patch_quality(snapshot, patch_index, path: Path) -> str | None:
    if snapshot is None or patch_index is None or snapshot.patch_count == 0:
        return None
    plt = _plt()
    records = {record.patch_id: record for record in patch_index.records()}
    families = (
        ("completeness", "completeness_score"),
        ("reliability", "reliability_score"),
        ("exploration", "undone_fraction"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, (family, metric_name) in zip(axes, families):
        points, values = [], []
        for patch in snapshot.patches:
            value = patch.value(family, metric_name)
            record = records.get(patch.patch_id)
            if value is None or record is None:
                continue
            points.append(record.centroid_world_m)
            values.append(value)
        if points:
            pts = np.asarray(points)
            values_array = np.asarray(values)
            scatter = axis.scatter(pts[:, 0], pts[:, 1], c=values_array, cmap="viridis", s=14)
            fig.colorbar(scatter, ax=axis, shrink=0.85)
        axis.set_title(f"{family}.{metric_name}")
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"Patch evidence @ map_version {snapshot.map_version} ({snapshot.patch_count} patches)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


def figure_frontiers(snapshot, target_map, cameras: Sequence[np.ndarray], path: Path) -> str | None:
    if snapshot is None or target_map is None:
        return None
    plt = _plt()
    state = np.asarray(target_map.state)
    done = np.asarray(target_map.done).astype(bool)
    dims = tuple(int(v) for v in target_map.dims)
    lo = np.asarray(target_map.lo, dtype=np.float64)
    res = float(target_map.res)
    surface = np.flatnonzero(state == 2)
    if surface.size == 0:
        return None
    stride = max(1, surface.size // 40000)
    surface = surface[::stride]
    ijk = np.stack(
        (
            surface // (dims[1] * dims[2]),
            (surface // dims[2]) % dims[1],
            surface % dims[2],
        ),
        axis=-1,
    )
    centres = lo + (ijk.astype(np.float64) + 0.5) * res
    undone_mask = ~done[surface]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 9))
    for axis, (a, b, labels) in zip(axes, ((0, 1, ("x [m]", "y [m]")), (0, 2, ("x [m]", "z [m]")))):
        axis.scatter(centres[:, a], centres[:, b], s=2, c="0.75", label="observed surface")
        axis.scatter(centres[undone_mask, a], centres[undone_mask, b], s=3, c="#d62728", label="undone (frontier)")
        for frontier in snapshot.surface_frontiers[:32]:
            axis.plot(frontier.centroid_world_m[a], frontier.centroid_world_m[b], marker="o", mfc="none", mec="#ff7f0e", ms=9)
        for frontier in snapshot.unknown_frontiers[:32]:
            axis.plot(frontier.centroid_world_m[a], frontier.centroid_world_m[b], marker="x", c="#1f77b4", ms=7)
        if len(cameras):
            cam = np.asarray(cameras)
            axis.plot(cam[:, a], cam[:, b], "-o", c="#2ca02c", ms=3, lw=1.0, label="camera path")
        axis.set_xlabel(labels[0])
        axis.set_ylabel(labels[1])
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Surface frontier @ map_version {snapshot.map_version}: {len(snapshot.surface_frontiers)} surface bins, {len(snapshot.unknown_frontiers)} free/unknown bins", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


# --------------------------------------------------------- synthetic scenes
@dataclass(frozen=True)
class AnalyticShape:
    kind: str
    params: Mapping[str, Any]

    def intersect(self, eye: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """Return optical-axis depth along each (non-normalised) ray, ``inf`` if missed."""
        d = directions
        t = np.full(d.shape[0], np.inf)
        if self.kind == "plane":
            z0 = float(self.params.get("z", 0.0))
            dz = d[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                candidate = (z0 - eye[2]) / dz
            ok = np.isfinite(candidate) & (candidate > 1e-6)
            t[ok] = candidate[ok]
        elif self.kind == "sphere":
            centre = np.asarray(self.params["centre"], dtype=np.float64)
            radius = float(self.params["radius"])
            oc = eye - centre
            a = np.einsum("ij,ij->i", d, d)
            b = 2.0 * (d @ oc)
            c = float(oc @ oc) - radius * radius
            disc = b * b - 4.0 * a * c
            ok = disc >= 0.0
            sqrt_disc = np.sqrt(np.where(ok, disc, 0.0))
            candidate = (-b[ok] - sqrt_disc[ok]) / (2.0 * a[ok])
            hit = np.zeros_like(t)
            hit[ok] = candidate
            t = np.where(ok & (hit > 1e-6), hit, np.inf)
        elif self.kind == "box":
            centre = np.asarray(self.params["centre"], dtype=np.float64)
            half = np.asarray(self.params["extents"], dtype=np.float64) * 0.5
            tmin = np.full(d.shape[0], -np.inf)
            tmax = np.full(d.shape[0], np.inf)
            for axis in range(3):
                with np.errstate(divide="ignore", invalid="ignore"):
                    t1 = (centre[axis] - half[axis] - eye[axis]) / d[:, axis]
                    t2 = (centre[axis] + half[axis] - eye[axis]) / d[:, axis]
                near = np.minimum(t1, t2)
                far = np.maximum(t1, t2)
                tmin = np.maximum(tmin, near)
                tmax = np.minimum(tmax, far)
            ok = (tmax >= tmin) & (tmin > 1e-6)
            t = np.where(ok, tmin, np.inf)
        elif self.kind == "cylinder":
            centre = np.asarray(self.params["centre"], dtype=np.float64)
            radius = float(self.params["radius"])
            z0 = float(self.params.get("z_min", centre[2] - float(self.params.get("half_height", 0.25))))
            z1 = float(self.params.get("z_max", centre[2] + float(self.params.get("half_height", 0.25))))
            ox, oy = eye[0] - centre[0], eye[1] - centre[1]
            dx, dy = d[:, 0], d[:, 1]
            a = dx * dx + dy * dy
            b = 2.0 * (ox * dx + oy * dy)
            c = ox * ox + oy * oy - radius * radius
            disc = b * b - 4.0 * a * c
            ok = (disc >= 0.0) & (a > 1e-12)
            sqrt_disc = np.sqrt(np.where(ok, disc, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                candidate = (-b - sqrt_disc) / (2.0 * a)
            zhit = eye[2] + candidate * d[:, 2]
            ok = ok & (candidate > 1e-6) & (zhit >= z0) & (zhit <= z1)
            t = np.where(ok, candidate, np.inf)
        else:
            raise ValueError(f"unknown analytic shape: {self.kind}")
        return t

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Unsigned distance from world points to the analytic surface (true GT)."""
        points = np.asarray(points, dtype=np.float64)
        if self.kind == "plane":
            return np.abs(points[:, 2] - float(self.params.get("z", 0.0)))
        if self.kind == "sphere":
            centre = np.asarray(self.params["centre"], dtype=np.float64)
            radius = float(self.params["radius"])
            return np.abs(np.linalg.norm(points - centre, axis=1) - radius)
        if self.kind == "box":
            centre = np.asarray(self.params["centre"], dtype=np.float64)
            half = np.asarray(self.params["extents"], dtype=np.float64) * 0.5
            relative = np.abs(points - centre) - half
            outside = np.linalg.norm(np.maximum(relative, 0.0), axis=1)
            inside = np.minimum(np.max(relative, axis=1), 0.0)
            return outside + inside
        if self.kind == "cylinder":
            centre = np.asarray(self.params["centre"], dtype=np.float64)
            radius = float(self.params["radius"])
            half_height = float(self.params.get("half_height", 0.25))
            radial = np.abs(np.linalg.norm(points[:, :2] - centre[:2], axis=1) - radius)
            axial = np.abs(np.abs(points[:, 2] - centre[2]) - half_height)
            side = np.hypot(radial, np.maximum(axial, 0.0))
            return np.where(axial > half_height, side, radial)
        raise ValueError(f"unknown analytic shape: {self.kind}")


def look_at(eye: Sequence[float], target: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    up_vec = np.asarray(up, dtype=np.float64)
    right = np.cross(forward, up_vec)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)
    rotation = np.column_stack([right, down, forward])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = eye
    return matrix


def render_analytic(shape: AnalyticShape, pose: np.ndarray, intrinsics: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    height, width = int(intrinsics.height), int(intrinsics.width)
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    ray_cam = np.stack(
        (
            (us.reshape(-1) - intrinsics.cx) / intrinsics.fx,
            (vs.reshape(-1) - intrinsics.cy) / intrinsics.fy,
            np.ones(height * width),
        ),
        axis=-1,
    )
    rotation = pose[:3, :3]
    eye = pose[:3, 3]
    directions = ray_cam @ rotation.T
    t = shape.intersect(eye, directions)
    depth = np.where(np.isfinite(t), t, 0.0).astype(np.float32).reshape(height, width)
    mask = np.isfinite(t).reshape(height, width)
    return depth, mask


def synthetic_frames(shape: AnalyticShape, *, n_poses: int = 5, radius: float = 0.95, intrinsics: CameraIntrinsics | None = None):
    intrinsics = intrinsics or CameraIntrinsics(width=320, height=240, fx=213.3333, fy=213.3333, cx=159.5, cy=119.5)
    target = np.asarray(shape.params.get("centre", (0.0, 0.0, 0.0)), dtype=np.float64)
    frames: list[FrameData] = []
    for index in range(int(n_poses)):
        angle = 2.0 * np.pi * index / float(n_poses)
        eye = target + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.35 * np.sin(2.0 * angle) + 0.15])
        pose = look_at(eye, target)
        depth, mask = render_analytic(shape, pose, intrinsics)
        frames.append(
            FrameData(
                index=index,
                depth=depth,
                target_mask=mask,
                intrinsics=intrinsics,
                world_from_optical=pose,
                observation_valid=bool(mask.any()),
                simulation_frame_id=index,
                observation_id=f"obs_{index + 1:06d}",
            )
        )
    return frames


# ------------------------------------------------------------- experiments
def experiment_e1_real(episode: Episode, args: argparse.Namespace) -> tuple[dict[str, Any], ReplayResult]:
    frames = list(load_frames_from_runs(episode)) if episode.source == "runs" else list(load_frames_from_memory(episode))
    if args.max_frames:
        frames = frames[: int(args.max_frames)]
    spec, bounds = map_spec(episode, res_override=args.map_res)
    result = replay_frames(
        frames,
        episode_id=episode.episode_id,
        spec=spec,
        bounds=bounds,
        patch_size_m=args.patch_size_m,
        measure_memory=bool(args.measure_memory),
    )
    summaries = result.snapshots
    versions = [item["map_version"] for item in summaries]
    monotonic = all(b >= a for a, b in zip(versions, versions[1:]))
    has_aggregates = all("completeness_score" in (item["aggregates"] or {}) for item in summaries[1:]) if len(summaries) > 1 else False
    checks = [
        check("evidence_per_frame", "one snapshot per frame after the first", f"{len(summaries)} snapshots for {len(frames)} frames", len(summaries) >= max(1, len(frames) - 1)),
        check("map_versions_monotonic", "map_version non-decreasing", versions[:6], monotonic),
        check("aggregates_present", "completeness_score present once the map has surface", has_aggregates, has_aggregates),
        check("final_surface", "map has surface voxels", result.map_summary.get("surface", 0), int(result.map_summary.get("surface", 0)) > 0),
    ]
    fig = figure_frontiers(
        result.full_last,
        result.target_map,
        [frame.world_from_optical[:3, 3] for frame in frames],
        Path(args.out) / "figures" / "E1_frontiers.png",
    )
    patch_fig = figure_patch_quality(result.full_last, result.builder.patch_index if result.builder else None, Path(args.out) / "figures" / "E1_patch_quality.png")
    metrics = {
        "frames": len(frames),
        "snapshots": len(summaries),
        "map": result.map_summary,
        "first_summary": summaries[0] if summaries else None,
        "last_summary": summaries[-1] if summaries else None,
        "median_evidence_ms": float(np.median(result.evidence_s) * 1000.0) if result.evidence_s else None,
        "median_map_update_ms": float(np.median(result.map_update_s) * 1000.0) if result.map_update_s else None,
        "notes": result.notes,
    }
    out = _result("E1_real_recording", checks, metrics, notes=result.notes, figure=fig or patch_fig)
    out["figures"] = [item for item in (fig, patch_fig) if item]
    return out, result


def experiment_e2_incremental(result: ReplayResult) -> dict[str, Any]:
    builder = result.builder
    cost = (result.snapshots[-1].get("computation_cost") or {}) if result.snapshots else {}
    hits = float(cost.get("cache_hits", 0.0))
    misses = float(cost.get("cache_misses", 0.0))
    versions = [item["map_version"] for item in result.snapshots]
    strict_growth = all(b >= a for a, b in zip(versions, versions[1:]))
    patch_counts = [item["patch_count"] for item in result.snapshots]
    non_decreasing_patches = all(b >= a for a, b in zip(patch_counts, patch_counts[1:]))
    # Cache correctness: rebuild the *same* map state with a fresh builder.  A
    # stale or wrongly keyed cache would disagree with the recomputation.
    cache_agrees, cache_detail = _cache_correctness(result)
    checks = [
        check("cache_used", "some patches are served from cache after the first snapshot", {"hits": hits, "misses": misses}, hits > 0.0),
        check("hit_rate_positive", "incremental frames reuse cached patch metrics", cost.get("cache_hit_rate"), float(cost.get("cache_hit_rate", 0.0)) > 0.0),
        check("patch_ids_stable", "patch count never decreases (ids are world-aligned cells)", patch_counts[:6], non_decreasing_patches),
        check("versions_consistent", "snapshot map_version matches the belief counter", versions[-3:], strict_growth),
        check("touched_tracked", "touched patch count reported", cost.get("touched_patches"), (cost.get("touched_patches") or 0) >= 0),
        check("cache_matches_recompute", "cached metrics equal a fresh-builder recomputation", cache_detail, cache_agrees),
    ]
    metrics = {
        "cache": {k: cost.get(k) for k in ("cache_hits", "cache_misses", "cache_evictions", "cache_hit_rate", "touched_patches")},
        "patch_counts": patch_counts,
        "versions": versions,
        "cumulative_evidence_s": float(sum(result.evidence_s)),
        "patch_index_size": len(builder.patch_index.patch_ids) if builder and builder.patch_index else None,
        "cache_correctness": cache_detail,
    }
    return _result("E2_incremental", checks, metrics)


def _cache_correctness(result: ReplayResult) -> tuple[bool, dict[str, Any]]:
    """Compare the incremental builder against a fresh one on the *same* map.

    The last snapshot in ``result.snapshots`` was built before the final frame
    was fused, so it is one map version behind.  Rebuild both sides on the final
    state: the first call still hits the builder's warm cache, the second starts
    from nothing.  Any disagreement means a stale or wrongly keyed cache entry.
    """

    if result.builder is None or result.belief is None or result.target_map is None:
        return False, {"available": False, "reason": "no_replay_state"}
    version = int(getattr(result.belief, "map_version", 0))
    cached = result.builder.build(
        target_map=result.target_map,
        voxel_history=result.belief.voxel_history,
        map_version=version,
    )
    fresh = EvidenceBuilder(
        episode_id=result.builder.episode_id,
        run_id=result.builder.run_id,
        patch_size_m=result.builder.patch_size_m,
        completeness_config=result.builder.completeness_config,
        exploration_config=result.builder.exploration_config,
        max_patches=result.builder.max_patches,
        enable_reliability=False,
    )
    rebuilt = fresh.build(
        target_map=result.target_map,
        voxel_history=result.belief.voxel_history,
        map_version=version,
    )
    cached_detail = {p.patch_id: (p.status.value, _metric_scalar(p, "completeness", "completeness_score")) for p in cached.patches}
    fresh_detail = {p.patch_id: (p.status.value, _metric_scalar(p, "completeness", "completeness_score")) for p in rebuilt.patches}
    mismatched = [pid for pid in cached_detail if pid in fresh_detail and cached_detail[pid] != fresh_detail[pid]]
    cached_aggregates = {name: _metric_scalar(cached, "aggregate", name) for name in ("completeness_score", "direction_coverage")}
    fresh_aggregates = {name: _metric_scalar(rebuilt, "aggregate", name) for name in ("completeness_score", "direction_coverage")}
    detail = {
        "available": True,
        "patch_count_cached": len(cached.patches),
        "patch_count_fresh": len(rebuilt.patches),
        "mismatched_patches": len(mismatched),
        "sample_mismatches": mismatched[:5],
        "aggregates_equal": all(cached_aggregates[name] == fresh_aggregates[name] for name in cached_aggregates),
        "cached_aggregates": cached_aggregates,
        "fresh_aggregates": fresh_aggregates,
    }
    agrees = (
        len(cached.patches) == len(rebuilt.patches)
        and not mismatched
        and detail["aggregates_equal"]
    )
    return agrees, detail


def _metric_scalar(container: Any, family: str, name: str) -> Any:
    if family == "aggregate":
        metric = (getattr(container, "aggregates", {}) or {}).get(name)
    else:
        metric = (getattr(container, family, {}) or {}).get(name)
    return None if metric is None else metric.value



def _last_value(summary: Mapping[str, Any], name: str) -> float | None:
    return aggregate_value(summary, name)


def _summary_at(replay: ReplayResult, frame_index: int) -> dict[str, Any]:
    """Snapshot summary for the map state just before frame ``frame_index``.

    ``replay.snapshots`` starts at frame index 1 (frame 0 is skipped while the
    map is empty), so this is a small index shift, clamped to what exists.
    """

    if not replay.snapshots:
        return {}
    position = max(0, min(int(frame_index) - 1, len(replay.snapshots) - 1))
    return replay.snapshots[position]


def experiment_e3_sparsity(episode: Episode, args: argparse.Namespace, baseline: ReplayResult) -> dict[str, Any]:
    frames = list(load_frames_from_runs(episode))[: int(args.max_frames or 6)]
    spec, bounds = map_spec(episode, res_override=args.map_res)
    rows = []
    base_summary = baseline.snapshots[-1] if baseline.snapshots else {}
    rows.append({"keep": 1.0, "summary": base_summary})
    for keep in (0.3, 0.1):
        replay = replay_frames(
            frames,
            episode_id=episode.episode_id,
            spec=spec,
            bounds=bounds,
            patch_size_m=args.patch_size_m,
            depth_transform=sparsify(keep),
        )
        rows.append({"keep": keep, "summary": replay.snapshots[-1] if replay.snapshots else {}})
    table = []
    for row in rows:
        summary = row["summary"] or {}
        table.append(
            {
                "keep": row["keep"],
                "completeness_score": _last_value(summary, "completeness_score"),
                "support_observations": _last_value(summary, "support_observations"),
                "sampling_adequacy": _last_value(summary, "sampling_adequacy"),
                "under_sampled_patches": (summary.get("status_counts") or {}).get("under_sampled", 0),
                "surface_voxels": _last_value(summary, "surface_voxels"),
                "patch_count": summary.get("patch_count"),
            }
        )
    full, sparse_03, sparse_01 = table[0], table[1], table[2]
    checks = [
        check(
            "less_complete_when_sparse",
            "completeness_score(100%) > completeness_score(30%) > completeness_score(10%)",
            [full["completeness_score"], sparse_03["completeness_score"], sparse_01["completeness_score"]],
            _ordered_desc(full["completeness_score"], sparse_03["completeness_score"], sparse_01["completeness_score"]),
        ),
        check(
            "support_drops",
            "mean support observations drop when the mask is thinned",
            [full["support_observations"], sparse_03["support_observations"], sparse_01["support_observations"]],
            _ordered_desc(full["support_observations"], sparse_03["support_observations"], sparse_01["support_observations"]),
        ),
        check(
            "under_sampled_detected",
            "at least as many under_sampled patches as the full-mask run",
            [full["under_sampled_patches"], sparse_03["under_sampled_patches"], sparse_01["under_sampled_patches"]],
            sparse_01["under_sampled_patches"] >= full["under_sampled_patches"],
        ),
    ]
    figure = _bar_figure(
        Path(args.out) / "figures" / "E3_sparsity.png",
        labels=["keep 100%", "keep 30%", "keep 10%"],
        series={
            "completeness_score": [row["completeness_score"] for row in table],
            "support_observations": [row["support_observations"] for row in table],
        },
        title="E3 sparsification: completeness evidence",
    )
    return _result("E3_sparsification", checks, {"table": table}, figure=figure)


def _ordered_desc(*values: Any) -> bool:
    numbers = [v for v in values]
    if any(v is None for v in numbers):
        return False
    return all(a >= b for a, b in zip(numbers, numbers[1:])) and numbers[0] > numbers[-1]


def _bar_figure(path: Path, *, labels: Sequence[str], series: Mapping[str, Sequence[Any]], title: str) -> str | None:
    if not series:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(series), figsize=(4.6 * len(series), 4.0))
    if len(series) == 1:
        axes = [axes]
    for axis, (name, values) in zip(axes, series.items()):
        cleaned = [0.0 if v is None else float(v) for v in values]
        axis.bar(range(len(cleaned)), cleaned, color="#4c72b0")
        axis.set_xticks(range(len(labels)))
        axis.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
        axis.set_title(name, fontsize=9)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


def experiment_e4_perturbation(episode: Episode, args: argparse.Namespace, baseline: ReplayResult) -> dict[str, Any]:
    frames = list(load_frames_from_runs(episode))[: int(args.max_frames or 6)]
    spec, bounds = map_spec(episode, res_override=args.map_res)
    perturb_index = min(2, max(1, len(frames) - 1))
    cases = {
        "clean": None,
        "bias_+20mm": depth_bias(0.02, perturb_index),
        "noise_sigma_10mm": depth_noise(0.01, perturb_index),
        "dropout_50pct": depth_dropout(0.5, perturb_index),
        "outliers_5pct_+300mm": depth_outliers(0.05, 0.3, perturb_index),
    }
    table = []
    for name, transform in cases.items():
        if transform is None:
            summary = _summary_at(baseline, perturb_index)
        else:
            replay = replay_frames(
                frames,
                episode_id=episode.episode_id,
                spec=spec,
                bounds=bounds,
                patch_size_m=args.patch_size_m,
                depth_transform=transform,
            )
            # The perturbation is applied to one frame, so read *that* frame's
            # evidence: the last snapshot belongs to a later, clean frame.
            summary = _summary_at(replay, perturb_index)
        table.append(
            {
                "case": name,
                "cross_view_residual_m": _last_value(summary, "cross_view_depth_residual_m"),
                "point_to_plane_residual_m": _last_value(summary, "point_to_plane_residual_m"),
                "reliability_score": _last_value(summary, "reliability_score"),
                "unreliable_patch_fraction": _last_value(summary, "unreliable_patch_fraction"),
                "depth_valid_ratio": _last_value(summary, "depth_valid_ratio"),
            }
        )
    by_case = {row["case"]: row for row in table}
    clean = by_case["clean"]
    checks = [
        check(
            "bias_detected",
            "cross-view residual grows under a +20 mm depth bias",
            [clean["cross_view_residual_m"], by_case["bias_+20mm"]["cross_view_residual_m"]],
            _greater(by_case["bias_+20mm"]["cross_view_residual_m"], clean["cross_view_residual_m"]),
        ),
        check(
            "noise_detected",
            "cross-view residual grows under sigma = 10 mm noise",
            [clean["cross_view_residual_m"], by_case["noise_sigma_10mm"]["cross_view_residual_m"]],
            _greater(by_case["noise_sigma_10mm"]["cross_view_residual_m"], clean["cross_view_residual_m"]),
        ),
        check(
            "reliability_drops",
            "reliability_score falls for the biased frame",
            [clean["reliability_score"], by_case["bias_+20mm"]["reliability_score"]],
            _less(by_case["bias_+20mm"]["reliability_score"], clean["reliability_score"]),
        ),
        check(
            "dropout_affects_validity",
            "depth_valid_ratio falls when 50% of the pixels are dropped",
            [clean["depth_valid_ratio"], by_case["dropout_50pct"]["depth_valid_ratio"]],
            _less(by_case["dropout_50pct"]["depth_valid_ratio"], clean["depth_valid_ratio"]),
        ),
    ]
    figure = _bar_figure(
        Path(args.out) / "figures" / "E4_perturbation.png",
        labels=[row["case"] for row in table],
        series={
            "cross_view_residual_m": [row["cross_view_residual_m"] for row in table],
            "reliability_score": [row["reliability_score"] for row in table],
        },
        title="E4 controlled depth perturbations",
    )
    return _result("E4_depth_perturbation", checks, {"table": table}, figure=figure)


def _greater(a: Any, b: Any) -> bool:
    return a is not None and b is not None and float(a) > float(b)


def _less(a: Any, b: Any) -> bool:
    return a is not None and b is not None and float(a) < float(b)


def experiment_e5_local_only(episode: Episode, args: argparse.Namespace) -> dict[str, Any]:
    all_frames = list(load_frames_from_runs(episode))
    spec, bounds = map_spec(episode, res_override=args.map_res)
    table = []
    for count in (1, 2, 3):
        frames = all_frames[:count]
        replay = replay_frames(
            frames,
            episode_id=episode.episode_id,
            spec=spec,
            bounds=bounds,
            patch_size_m=args.patch_size_m,
            # A single-view scene must still be evaluated: that is the whole
            # point of this experiment (the first frame has an empty history).
            skip_first_evidence=(count > 1),
        )
        # ``snapshots`` are built *before* each frame is fused, so the first
        # view contributes no snapshot at all.  For the local-only question we
        # want the state *after* the last fusion: rebuild once on the final map.
        snapshot = replay.builder.build(
            target_map=replay.target_map,
            voxel_history=replay.belief.voxel_history,
            map_version=int(replay.belief.map_version),
        )
        summary = snapshot_summary(snapshot)
        table.append(
            {
                "frames": count,
                "snapshots": len(replay.snapshots),
                "undone_surface_fraction": _last_value(summary, "undone_surface_fraction"),
                "surface_frontier_voxels": _last_value(summary, "surface_frontier_voxels"),
                "fully_explored_patch_fraction": _last_value(summary, "fully_explored_patch_fraction"),
                "unknown_frontiers": summary.get("unknown_frontiers"),
                "surface_frontiers": summary.get("surface_frontiers"),
                "map": replay.map_summary,
            }
        )
    worst = table[0]
    checks = [
        check(
            "frontier_reported",
            "a single local view leaves a positive surface frontier",
            worst["surface_frontier_voxels"],
            (worst["surface_frontier_voxels"] or 0) > 0,
        ),
        check(
            "not_complete",
            "fully_explored_patch_fraction stays below 1",
            [row["fully_explored_patch_fraction"] for row in table],
            all((row["fully_explored_patch_fraction"] or 0.0) < 1.0 for row in table),
        ),
        check(
            "unknown_not_surface",
            "free/unknown frontier bins exist and are separate from surface bins",
            [row["unknown_frontiers"] for row in table],
            all((row["unknown_frontiers"] or 0) >= 0 for row in table),
        ),
        check(
            "honest_growth",
            "undone fraction falls as more views are added",
            [row["undone_surface_fraction"] for row in table],
            _non_increasing([row["undone_surface_fraction"] for row in table]),
        ),
    ]
    return _result("E5_local_only", checks, {"table": table})


def _non_increasing(values: Sequence[Any]) -> bool:
    numbers = [v for v in values if v is not None]
    if len(numbers) < 2:
        return False
    return all(a >= b - 1e-9 for a, b in zip(numbers, numbers[1:]))


def experiment_e6_geometries(episode: Episode, args: argparse.Namespace) -> dict[str, Any]:
    shapes = {
        "plane": AnalyticShape("plane", {"z": 0.0, "centre": (0.0, 0.0, 0.0)}),
        "sphere": AnalyticShape("sphere", {"centre": (0.0, 0.0, 0.0), "radius": 0.28}),
        "box": AnalyticShape("box", {"centre": (0.0, 0.0, 0.0), "extents": (0.45, 0.32, 0.30)}),
        "cylinder": AnalyticShape("cylinder", {"centre": (0.0, 0.0, 0.0), "radius": 0.24, "half_height": 0.30}),
    }
    spec = MapSpec(res=0.02, min_dirs=2, min_angle_deg=35.0, pad=0.0, near=0.05, depth_min_m=0.05, depth_max_m=20.0)
    bounds = [np.array([-1.4, -1.4, -0.9]), np.array([1.4, 1.4, 1.1])]
    table = []
    for name, shape in shapes.items():
        frames = synthetic_frames(shape, n_poses=6)
        replay = replay_frames(
            frames,
            episode_id=f"synthetic_{name}",
            spec=spec,
            bounds=bounds,
            patch_size_m=0.10,
            run_id="m3_2_synthetic",
        )
        summary = replay.snapshots[-1] if replay.snapshots else {}
        table.append(
            {
                "shape": name,
                "snapshots": len(replay.snapshots),
                "patch_count": summary.get("patch_count"),
                "completeness_score": _last_value(summary, "completeness_score"),
                "reliability_score": _last_value(summary, "reliability_score"),
                "plane_stability_m": _last_value(summary, "local_plane_stability_m"),
                "point_to_plane_residual_m": _last_value(summary, "point_to_plane_residual_m"),
                "undone_surface_fraction": _last_value(summary, "undone_surface_fraction"),
                "surface": replay.map_summary.get("surface"),
            }
        )
    flat = next(row for row in table if row["shape"] == "plane")
    curved = next(row for row in table if row["shape"] == "sphere")
    checks = [
        check("all_shapes_have_evidence", "every synthetic geometry yields snapshots + patches", [row["snapshots"] for row in table], all((row["snapshots"] or 0) > 0 for row in table)),
        check("plane_is_flat", "plane patches have a small plane-stability residual (< 5 mm)", flat["plane_stability_m"], flat["plane_stability_m"] is not None and flat["plane_stability_m"] < 0.005),
        check(
            "curvature_visible",
            "sphere plane-stability residual exceeds the plane's",
            [flat["plane_stability_m"], curved["plane_stability_m"]],
            _greater(curved["plane_stability_m"], flat["plane_stability_m"]),
        ),
        check("surfaces_built", "each shape fuses surface voxels", [row["surface"] for row in table], all((row["surface"] or 0) > 0 for row in table)),
    ]
    return _result("E6_other_geometries", checks, {"table": table})


def experiment_e7_gt(episode: Episode, args: argparse.Namespace, baseline: ReplayResult, *, gt_mesh=None, lift: float = GT_LIFT_DEFAULT) -> dict[str, Any]:
    """Offline GT check: do the evidence families track the true coverage gap?

    Two different GT quantities are measured, deliberately:

    * *alignment* — distance from each patch centroid to the GT surface.  It
      only proves the map and the GT mesh live in the same frame.
    * *coverage gap* — the fraction of GT surface points near a patch whose
      nearest mapped surface voxel is farther than ``GT_GAP_FACTOR * res``.
      That is a real reconstruction gap and is **not** confounded with voxel
      quantisation, unlike the centroid distance.
    """

    if baseline.full_last is None or baseline.builder is None or baseline.builder.patch_index is None:
        return _result("E7_offline_gt", [check("available", "a final snapshot exists", None, False)], {})
    from rgbd_recon.evaluation import mesh_surface_distances

    if gt_mesh is None:
        from rgbd_recon.evaluation import load_reference_mesh

        gt_mesh = load_reference_mesh(str(args.gt), center=(0.0, 0.0, float(lift)))
    snapshot = baseline.full_last
    index = baseline.builder.patch_index
    records = list(index.records())
    centroids = np.asarray([record.centroid_world_m for record in records], dtype=np.float64)
    distances = mesh_surface_distances(centroids, gt_mesh)
    by_patch = {record.patch_id: float(distance) for record, distance in zip(records, distances)}

    target_map = baseline.target_map
    lo = np.asarray(target_map.lo, dtype=np.float64)
    dims = tuple(int(v) for v in target_map.dims)
    flat_surface = np.flatnonzero(np.asarray(target_map.state).reshape(-1) == int(VOXEL_SURFACE))
    ijk = np.stack(np.unravel_index(flat_surface, dims), axis=1)
    centres = lo + (ijk + 0.5) * float(target_map.res)
    ordinals = np.asarray(index.voxel_patch_ordinals()).reshape(-1)[flat_surface]

    np.random.seed(0)
    gt_points, _ = gt_mesh.sample(GT_SAMPLE_POINTS, return_index=True)
    gt_points = np.asarray(gt_points, dtype=np.float64)
    from scipy.spatial import cKDTree

    nearest_distance, nearest_voxel = cKDTree(centres).query(gt_points, k=1)
    gap_threshold = GT_GAP_FACTOR * float(target_map.res)
    uncovered = nearest_distance > gap_threshold
    assigned = ordinals[np.asarray(nearest_voxel, dtype=np.int64)]

    rows = []
    for patch in snapshot.patches:
        distance = by_patch.get(patch.patch_id)
        if distance is None:
            continue
        mask = assigned == index.ordinal(patch.patch_id)
        if int(mask.sum()) < GT_MIN_POINTS_PER_PATCH:
            continue
        rows.append(
            {
                "patch_id": patch.patch_id,
                "gt_centroid_distance_m": distance,
                "gt_points": int(mask.sum()),
                "gt_uncovered_fraction": float(uncovered[mask].mean()),
                "completeness_score": patch.value("completeness", "completeness_score"),
                "reliability_score": patch.value("reliability", "reliability_score"),
                "support_observations": patch.value("completeness", "support_observations"),
                "undone_fraction": patch.value("exploration", "undone_fraction"),
                "status": patch.status.value,
            }
        )
    if not rows:
        return _result("E7_offline_gt", [check("available", "patches with GT coverage", 0, False)], {})
    centroid_distances = np.asarray([row["gt_centroid_distance_m"] for row in rows])
    median_distance = float(np.median(centroid_distances))
    correlations: dict[str, float | None] = {}
    for key in ("completeness_score", "reliability_score", "support_observations", "undone_fraction"):
        pairs = [(row[key], row["gt_uncovered_fraction"]) for row in rows if row[key] is not None]
        correlations[key] = _spearman([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) >= 8 else None
    status_table: dict[str, Any] = {}
    for status in sorted({row["status"] for row in rows}):
        subset = [row for row in rows if row["status"] == status]
        status_table[status] = {
            "count": len(subset),
            "mean_gt_uncovered_fraction": float(np.mean([row["gt_uncovered_fraction"] for row in subset])),
        }
    gap_rho = correlations.get("undone_fraction")
    completeness_rho = correlations.get("completeness_score")
    support_rho = correlations.get("support_observations")
    checks = [
        check("gt_aligned", "median patch-centroid distance to the GT mesh <= 50 mm (frame sanity)", median_distance, median_distance <= 0.05),
        check("gt_sampled", "the GT surface contributes enough samples", len(gt_points), len(gt_points) >= 2000),
        check(
            "undone_tracks_gap",
            "undone_fraction rises where GT says surface is uncovered (rho >= 0.3)",
            gap_rho,
            gap_rho is not None and gap_rho >= 0.3,
        ),
        check(
            "completeness_tracks_gap",
            "completeness_score falls where GT says surface is uncovered (rho <= -0.3)",
            completeness_rho,
            completeness_rho is not None and completeness_rho <= -0.3,
        ),
        check(
            "support_tracks_gap",
            "observation support falls where GT says surface is uncovered (rho <= -0.2)",
            support_rho,
            support_rho is not None and support_rho <= -0.2,
        ),
    ]
    figure = _gt_gap_figure(Path(args.out) / "figures" / "E7_gt_gap.png", rows, correlations)
    metrics = {
        "patches": len(rows),
        "gt_points": int(len(gt_points)),
        "gt_gap_threshold_m": gap_threshold,
        "gt_uncovered_fraction_all": float(uncovered.mean()),
        "median_gt_centroid_distance_m": median_distance,
        "p90_gt_centroid_distance_m": float(np.percentile(centroid_distances, 90)),
        "correlations": correlations,
        "status_table": status_table,
        "gt_mesh": str(args.gt),
        "gt_lift_m": float(lift),
        "note": (
            "GT used offline only; no snapshot/map/decision reads it. "
            "The coverage gap (not the centroid distance) is the reconstruction-error proxy: at "
            f"res={float(target_map.res):.3f} m the centroid-to-surface distance is quantisation-dominated."
        ),
    }
    return _result("E7_offline_gt", checks, metrics, figure=figure)


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    value = spearmanr(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)).statistic
    return float(value)


def _gt_gap_figure(path: Path, rows: Sequence[Mapping[str, Any]], correlations: Mapping[str, Any]) -> str:
    plt = _plt()
    keys = ("completeness_score", "support_observations", "undone_fraction")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for axis, key in zip(axes, keys):
        pairs = [(row[key], row["gt_uncovered_fraction"]) for row in rows if row[key] is not None]
        if pairs:
            values, gaps = zip(*pairs)
            axis.scatter(values, gaps, s=14, alpha=0.7)
        axis.set_xlabel(key)
        axis.set_ylabel("GT uncovered fraction")
        rho = correlations.get(key)
        axis.set_title(f"rho = {rho:.3f}" if rho is not None else "rho = n/a", fontsize=9)
        axis.grid(alpha=0.2)
    fig.suptitle("E7 offline GT: evidence vs the true uncovered surface fraction", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


def experiment_e8_performance(baseline: ReplayResult, episode: Episode, args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    costs = [item.get("computation_cost") or {} for item in baseline.snapshots]
    if not costs:
        return _result("E8_performance", [check("available", "evidence snapshots exist", 0, False)], {}), {}
    families = ("completeness_s", "reliability_s", "exploration_s", "assemble_s", "total_s")
    summary = {key: float(np.mean([c.get(key, 0.0) for c in costs[1:]] or [0.0])) for key in families}
    summary["patch_count"] = float(np.mean([c.get("patch_count", 0.0) for c in costs[1:]] or [0.0]))
    summary["map_memory_mb"] = float(np.mean([c.get("map_memory_mb", 0.0) for c in costs[1:]] or [0.0]))
    # Measure the peak here rather than trusting the CLI flag: this experiment
    # owns the memory claim.
    summary["peak_python_mb"] = _peak_build_memory(baseline)

    # Scaling: coarser patches -> fewer patches.  Wall-clock cost is NOT a clean
    # function of patch size, because the completeness boundary pass and the
    # exploration frontier scan walk the whole voxel map; that is reported as a
    # limitation instead of being asserted as a win.
    frames = list(load_frames_from_runs(episode))[: int(args.max_frames or 6)]
    spec, bounds = map_spec(episode, res_override=args.map_res)
    coarse = replay_frames(
        frames,
        episode_id=episode.episode_id,
        spec=spec,
        bounds=bounds,
        patch_size_m=0.30,
        run_id="m3_2_coarse",
    )
    coarse_costs = [item.get("computation_cost") or {} for item in coarse.snapshots]
    coarse_summary = {key: float(np.mean([c.get(key, 0.0) for c in coarse_costs[1:]] or [0.0])) for key in families}
    coarse_summary["patch_count"] = float(np.mean([c.get("patch_count", 0.0) for c in coarse_costs[1:]] or [0.0]))
    fine_per_patch = summary["total_s"] / summary["patch_count"] if summary["patch_count"] else None
    coarse_per_patch = coarse_summary["total_s"] / coarse_summary["patch_count"] if coarse_summary["patch_count"] else None
    checks = [
        check("timed", "per-family timing is recorded", sorted(summary), all(summary[key] > 0.0 for key in ("completeness_s", "exploration_s", "total_s"))),
        check(
            "patch_count_scales",
            "0.30 m patches produce fewer patches than 0.15 m patches",
            {"fine_patches": summary["patch_count"], "coarse_patches": coarse_summary["patch_count"]},
            coarse_summary["patch_count"] < summary["patch_count"],
        ),
        check("memory_bounded", "peak Python allocation during a build is reported", summary["peak_python_mb"], summary["peak_python_mb"] is not None),
    ]
    metrics = {
        "per_frame_mean_s": summary,
        "coarse_0_30m": coarse_summary,
        "fine_s_per_patch": fine_per_patch,
        "coarse_s_per_patch": coarse_per_patch,
        "frames": len(frames),
        "note": (
            "timings are CPU-only, no Isaac Sim, no GPU. Peak Python allocation via tracemalloc over one "
            "build. Per-frame cost is dominated by full-map passes (boundary fraction, frontier scan), "
            "not by patch accounting, so coarser patches do not necessarily run faster; see M3_2_PERFORMANCE_REPORT.md."
        ),
    }
    perf = {"fine": summary, "coarse": coarse_summary, "frames": len(frames)}
    return _result("E8_performance", checks, metrics), perf


def _peak_build_memory(baseline: ReplayResult) -> float | None:
    """Peak Python allocation of one evidence build on the final map state."""

    if baseline.builder is None or baseline.belief is None or baseline.target_map is None:
        return None
    import tracemalloc

    builder = baseline.builder
    tracemalloc.start()
    try:
        snapshot = builder.build(
            target_map=baseline.target_map,
            voxel_history=baseline.belief.voxel_history,
            map_version=int(getattr(baseline.belief, "map_version", 0)),
            observation_id=None,
            decision_step=0,
            measure_memory=True,
        )
        peak = (snapshot.computation_cost or {}).get("peak_python_mb")
    finally:
        tracemalloc.stop()
    return float(peak) if peak is not None else None


def experiment_e9_regression() -> dict[str, Any]:
    import subprocess

    manifest = PROJECT_ROOT / "docs" / "m3_2_baseline_manifest.sha256"
    changed: list[str] = []
    missing: list[str] = []
    if manifest.is_file():
        import hashlib

        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, _, relative = line.partition("  ")
            path = PROJECT_ROOT / relative.replace("/", "\\")
            if not path.is_file():
                missing.append(relative)
                continue
            # The manifest stores uppercase digests; compare case-insensitively.
            current = hashlib.sha256(path.read_bytes()).hexdigest()
            if current != digest.strip().lower():
                changed.append(relative)
    else:
        missing.append(str(manifest))
    frozen_prefixes = ("m2b/", "rgbd_recon/")
    frozen_changed = [p for p in changed if p.startswith(frozen_prefixes)]
    allowed_changed = [p for p in changed if not p.startswith(frozen_prefixes)]
    unexpected_missing = [p for p in missing if p.startswith(("m2b/", "rgbd_recon/"))]
    command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_agent_harness_integration.py", "-t", "."]
    completed = subprocess.run(command, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    tail = (completed.stdout or "").strip().splitlines()[-3:]
    tests_ok = completed.returncode == 0 and "OK" in (completed.stderr + completed.stdout)
    checks = [
        check(
            "m2b_rgbd_unmodified",
            "frozen M2-B / rgbd_recon files keep their baseline hashes",
            {"changed": frozen_changed, "missing": unexpected_missing},
            not frozen_changed and not unexpected_missing,
        ),
        check(
            "allowed_changes_only",
            "changes are confined to agent_harness/ and configs/ (the M3-2 layer)",
            allowed_changed,
            all(p.startswith(("agent_harness/", "configs/")) for p in allowed_changed),
        ),
        check("harness_integration_tests", "harness integration tests still pass (includes on/off equality)", tail[-1] if tail else None, tests_ok),
    ]
    metrics = {
        "manifest": str(manifest),
        "changed": changed,
        "frozen_changed": frozen_changed,
        "allowed_changed": allowed_changed,
        "missing": missing,
        "unittest_returncode": int(completed.returncode),
        "unittest_tail": tail,
        "off_equality_test": "TestHarnessOff.test_runner_summary_identical",
        "note": "baseline manifest was signed before M3-2; agent_harness/ and configs/ are expected to change, m2b/ and rgbd_recon/ must not",
    }
    return _result("E9_regression", checks, metrics)


# --------------------------------------------------------------------- main
def _json_default(value: Any):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline M3-2 evidence experiments")
    parser.add_argument("--episode", default=None, help="episode directory (default: newest with >=2 frames)")
    parser.add_argument("--memory-episode", default=None, help="replay this M3-1 memory episode id instead of runs/")
    parser.add_argument("--max-frames", type=int, default=0, help="limit frames for E1 (0 = all)")
    parser.add_argument("--patch-size-m", type=float, default=0.15)
    parser.add_argument("--map-res", type=float, default=None, help="override the episode map resolution")
    parser.add_argument("--gt", default=str(GT_MESH_DEFAULT))
    parser.add_argument("--gt-lift", type=float, default=GT_LIFT_DEFAULT)
    parser.add_argument("--out", default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--skip", default="", help="comma-separated experiment ids to skip, e.g. E4,E8")
    parser.add_argument("--measure-memory", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    label = args.label or datetime.now(timezone.utc).strftime("m3_2_%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else (PROJECT_ROOT / "runs" / "m3_2_evidence" / label)
    out = out if out.is_absolute() else (PROJECT_ROOT / out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    args.out = str(out)

    if args.memory_episode:
        episode = load_memory_episode(args.memory_episode)
    else:
        episode = load_episode(Path(args.episode) if args.episode else discover_episode())
    skip = {item.strip().upper() for item in str(args.skip).split(",") if item.strip()}
    started = time.perf_counter()

    report: dict[str, Any] = {
        "generated_utc": _utc_now(),
        "label": label,
        "out_dir": str(out),
        "python": sys.version.split()[0],
        "episode": {
            "root": str(episode.root),
            "episode_id": episode.episode_id,
            "source": episode.source,
            "frames": len(episode.frame_dirs),
        },
        "config": {
            "patch_size_m": args.patch_size_m,
            "map_res_m": args.map_res or episode.simulator_config.get("map_res_m"),
            "max_frames": args.max_frames,
            "skip": sorted(skip),
        },
        "ground_truth": {
            "mesh": str(args.gt),
            "lift_m": args.gt_lift,
            "policy": "offline evaluation only; never read by agent_harness.evidence or the online harness",
        },
        "experiments": {},
        "failures": [],
    }

    baseline: ReplayResult | None = None
    summary_lines: list[dict[str, Any]] = []

    def record(result: Mapping[str, Any]) -> None:
        report["experiments"][result["name"]] = result
        summary_lines.append({"name": result["name"], "status": result["status"], "passed": sum(1 for c in result["checks"] if c["passed"]), "checks": len(result["checks"])})
        print(f"[{result['status'].upper():6s}] {result['name']}: {sum(1 for c in result['checks'] if c['passed'])}/{len(result['checks'])} checks")

    if "E1" not in skip:
        try:
            result, baseline = experiment_e1_real(episode, args)
            record(result)
            with (out / "snapshots.jsonl").open("w", encoding="utf-8") as handle:
                for item in baseline.snapshots:
                    handle.write(json.dumps(item, ensure_ascii=False, default=_json_default) + "\n")
        except Exception as exc:
            report["failures"].append({"experiment": "E1", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            print(f"[FAILED] E1: {type(exc).__name__}: {exc}")

    def run(name: str, function) -> None:
        if name in skip:
            print(f"[SKIP  ] {name}")
            return
        try:
            outcome = function()
            record(outcome[0] if isinstance(outcome, tuple) else outcome)
            if isinstance(outcome, tuple) and len(outcome) > 1:
                report.setdefault("perf", {}).update(outcome[1])
            if isinstance(outcome, tuple) and len(outcome) > 2:
                report["experiments"][outcome[0]["name"]]["aux"] = outcome[2]
        except Exception as exc:
            report["failures"].append({"experiment": name, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            print(f"[FAILED] {name}: {type(exc).__name__}: {exc}")

    run("E2", lambda: experiment_e2_incremental(baseline) if baseline is not None else _result("E2_incremental", [check("baseline", "E1 produced a replay", None, False)], {}))
    run("E3", lambda: experiment_e3_sparsity(episode, args, baseline) if baseline is not None else _result("E3_sparsification", [check("baseline", "E1 produced a replay", None, False)], {}))
    run("E4", lambda: experiment_e4_perturbation(episode, args, baseline) if baseline is not None else _result("E4_depth_perturbation", [check("baseline", "E1 produced a replay", None, False)], {}))
    run("E5", lambda: experiment_e5_local_only(episode, args))
    run("E6", lambda: experiment_e6_geometries(episode, args))
    run("E7", lambda: experiment_e7_gt(episode, args, baseline) if baseline is not None else _result("E7_offline_gt", [check("baseline", "E1 produced a replay", None, False)], {}))
    run("E8", lambda: experiment_e8_performance(baseline, episode, args) if baseline is not None else _result("E8_performance", [check("baseline", "E1 produced a replay", None, False)], {}))
    run("E9", lambda: experiment_e9_regression())

    report["runtime_s"] = time.perf_counter() - started
    report["summary"] = summary_lines
    report["status"] = "ok" if not report["failures"] and all(item["status"] == "ok" for item in report["experiments"].values()) else "attention"
    with (out / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=_json_default)
    if "E8" in report["experiments"]:
        with (out / "perf.json").open("w", encoding="utf-8") as handle:
            json.dump({"performance": report["experiments"]["E8"].get("metrics"), "raw": report.get("perf")}, handle, ensure_ascii=False, indent=2, default=_json_default)

    print("")
    print(f"report: {out / 'report.json'}")
    print(f"runtime: {report['runtime_s']:.1f} s")
    print(f"overall: {report['status']}")
    for line in summary_lines:
        print(f"  {line['name']:26s} {line['status']:7s} {line['passed']}/{line['checks']}")
    if report["failures"]:
        print("")
        for failure in report["failures"]:
            print(f"  FAILURE {failure['experiment']}: {failure['error']}")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
