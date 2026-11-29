"""Persistent belief map for the M3-1 agent harness.

``BeliefMap`` is the agent-facing view of the *existing* target voxel map
(:class:`m2b.mapping.voxel_map.VoxelMap`).  The simulator owns fusion; this
module owns memory.  During normal operation it never fuses and never writes
the map:

* the per-frame hit set is recomputed from the observation with the *same*
  reverse projection and voxel quantisation as ``VoxelMap.update()`` (see
  ``m2b/mapping/voxel_map.py``), because ``VoxelMap.update()`` does not return
  the hit indices;
* surface / free / done counts reported in :class:`MapSummary` are read from
  the authoritative ``VoxelMap`` counters, so the belief view can never drift
  from the map the planner uses;
* per-voxel evidence (how often, when and by which observation a surface voxel
  was hit) lives here, because the map does not store it.

GT isolation
------------
Only ``target_env.target`` (``state`` / ``dirs`` / ``done`` / ``lo`` / ``hi`` /
``dims`` / ``res`` / ``spec`` / counters) and the ``ObservationBundle`` are
read.  Neither ``poses.ground_truth`` nor any simulator-private attribute is
touched.

Version semantics
-----------------
``map_version`` counts *accepted* fusions.  An accepted observation (even one
that adds zero voxels, e.g. a re-observation) returns
``map_version_before + 1``.  A rejected observation is one the map did not
fuse - ``sensor.observation_valid`` is false, or the depth image has no valid
pixel at all - and returns the unchanged ``map_version_before`` with a
``reason`` of the form ``"observation_invalid: <cause>"``.

Region status
-------------
Regions are derived from map data only (contract requirement):

* no surface voxel in the region -> ``UNKNOWN``;
* some surface voxel is not ``done`` (fewer than ``spec.min_dirs`` separated
  observation directions) -> ``UNRESOLVED``;
* every surface voxel is ``done`` -> ``OBSERVED``.

``angular_diversity`` is ``popcount(OR of the recorded 26-direction masks of
the region's surface voxels) / 26`` in ``[0, 1]``: the fraction of the 26
discrete observation directions the region's surface has actually been seen
from.  It is ``None`` for ``UNKNOWN`` regions.  ``confidence`` and
``confidence_basis`` stay ``None`` because no calibrated uncertainty model
exists.

Snapshots
---------
``VoxelMap`` has no serialiser, so :meth:`BeliefMap.export_snapshot` writes the
minimal recoverable set itself: the grid fingerprint (res/dims/lo/hi), the nine
``MapSpec`` scalars, ``state`` / ``dirs`` / ``done``, the map counters, and the
belief-owned per-voxel evidence plus observation history.  :meth:`restore_snapshot`
validates the fingerprint, the spec and the counters *before* writing anything,
then restores both the belief memory and the target map arrays.  That restore is
the only place where this module writes the target map: without it a resumed
episode would silently start from an empty map and region memory would be
inconsistent with it.  It must therefore only be called while no simulator is
concurrently updating the map.
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from m2b.mapping import FREE, SURFACE, UNKNOWN

from .contracts import (
    SCHEMA_VERSION,
    MapSummary,
    MapUpdateResult,
    RegionStatus,
    RegionSummary,
)
from .regions import RegionGrid

#: Version tag of the on-disk belief snapshot layout.
SNAPSHOT_SCHEMA = "m3-1-belief-snapshot.1"
#: Name of the array archive inside a snapshot directory.
VOXEL_ARRAY_FILE = "belief_voxels.npz"
#: Name of the JSON metadata file inside a snapshot directory.
META_FILE = "belief_snapshot.json"

_EPS = 1e-12
_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
#: Number of discrete observation directions recorded by ``VoxelMap.dirs``.
_N_DIRECTIONS = 26
#: Largest valid ``dirs`` bitmask (26 bits used).
_DIRS_MASK_LIMIT = (1 << _N_DIRECTIONS) - 1

_SPEC_FIELDS = (
    "res",
    "min_dirs",
    "min_angle_deg",
    "pad",
    "near",
    "free_stride",
    "n_free_samples",
    "depth_min_m",
    "depth_max_m",
)

_ARRAY_DTYPES = {
    "state": np.uint8,
    "dirs": np.uint32,
    "done": np.uint8,
    "obs_count": np.int32,
    "first_step": np.int32,
    "last_step": np.int32,
    "first_obs": np.int32,
    "last_obs": np.int32,
    "free_seen": np.uint8,
}

_INT_ARRAYS = ("obs_count", "first_step", "last_step", "first_obs", "last_obs")


def _popcount(bits: np.ndarray) -> np.ndarray:
    """Number of set bits in each ``uint32`` mask (same table as ``VoxelMap``)."""
    b = np.asarray(bits, dtype=np.uint32)
    return (
        _POP16[b & np.uint32(0xFFFF)].astype(np.uint16)
        + _POP16[(b >> np.uint32(16)) & np.uint32(0xFFFF)].astype(np.uint16)
    )


def _spec_dict(spec) -> dict[str, Any]:
    """JSON-safe copy of the nine ``MapSpec`` scalars."""
    data = asdict(spec)
    return {
        key: (int(data[key]) if isinstance(data[key], (int, np.integer)) and not isinstance(data[key], bool) else float(data[key]))
        for key in _SPEC_FIELDS
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON through ``<name>.tmp`` + ``os.replace`` (no half file on disk)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class BeliefMap:
    """Per-episode belief over the target voxel map (see module docstring)."""

    def __init__(self, target_env, region_grid: RegionGrid, map_version: int = 0) -> None:
        target = getattr(target_env, "target", None)
        if target is None:
            raise TypeError("target_env must expose the target VoxelMap as .target")
        for name in ("state", "dirs", "done", "lo", "hi", "dims", "res", "spec", "n"):
            if not hasattr(target, name):
                raise TypeError(f"target map is missing required attribute {name!r}")
        if not isinstance(region_grid, RegionGrid):
            raise TypeError("region_grid must be a regions.RegionGrid")
        size = int(target.n)
        if size <= 0:
            raise ValueError("target map must hold at least one voxel")
        state = np.asarray(target.state)
        if state.shape != (size,):
            raise ValueError(f"target map state must be flat with shape ({size},), got {state.shape}")

        version = int(map_version)
        if version < 0:
            raise ValueError(f"map_version must be >= 0, got {map_version!r}")

        self._target_env = target_env
        self._target = target
        self._grid = region_grid
        self._map_version = version
        self._inv_res = 1.0 / float(target.res)

        # Per-voxel evidence, flat and in the same order as the map arrays.
        # ``*_step`` / ``*_obs`` use -1 as "never observed"; ``*_obs`` are
        # indices into ``_history`` where the observation ids live.
        self._obs_count = np.zeros(size, dtype=np.int32)
        self._first_step = np.full(size, -1, dtype=np.int32)
        self._last_step = np.full(size, -1, dtype=np.int32)
        self._first_obs = np.full(size, -1, dtype=np.int32)
        self._last_obs = np.full(size, -1, dtype=np.int32)
        self._free_seen = np.zeros(size, dtype=np.uint8)
        self._history: list[dict[str, Any]] = []
        self._region_cache: tuple[RegionSummary, ...] | None = None

    # ------------------------------------------------------------------ state
    @property
    def map_version(self) -> int:
        """Version of the last accepted observation (0 before any fusion)."""
        return int(self._map_version)

    @property
    def target_env(self):
        """The wrapped ``TargetEnvMap`` (held so tools can find the target map)."""
        return self._target_env

    @property
    def target_map(self):
        """The authoritative target ``VoxelMap`` (read-only for this module)."""
        return self._target

    @property
    def region_grid(self) -> RegionGrid:
        """The spatial partition currently backing region queries."""
        return self._grid

    @property
    def spec(self):
        """The map's ``MapSpec`` (exposed for the memory layer's fingerprint)."""
        return self._target.spec

    @property
    def n_estimates(self) -> int:
        """Number of voxels that carry at least one recorded observation."""
        return int(np.count_nonzero(self._obs_count))

    @property
    def voxel_history(self) -> dict[str, np.ndarray]:
        """Per-voxel observation history, flat arrays indexed like ``target_map``.

        Keys: ``obs_count`` (accepted observations that hit the voxel),
        ``first_step`` / ``last_step`` (decision steps), ``first_obs`` /
        ``last_obs`` (indices into :meth:`get_observation_history`),
        ``free_seen`` (1 if the voxel was ever seen as free along a ray).

        The arrays are **read-only views** onto the live buffers (no copy, no
        allocation); copy them before mutating.  Added in M3-2 for the evidence
        layer -- the update path is unchanged.
        """
        buffers = {
            "obs_count": self._obs_count,
            "first_step": self._first_step,
            "last_step": self._last_step,
            "first_obs": self._first_obs,
            "last_obs": self._last_obs,
            "free_seen": self._free_seen,
        }
        views: dict[str, np.ndarray] = {}
        for key, buffer in buffers.items():
            view = buffer.view()
            view.setflags(write=False)
            views[key] = view
        return views

    # -------------------------------------------------------------- indexing
    def _dims(self) -> tuple[int, int, int]:
        dims = np.asarray(self._target.dims, dtype=np.int64)
        return int(dims[0]), int(dims[1]), int(dims[2])

    def _lo(self) -> np.ndarray:
        return np.asarray(self._target.lo, dtype=np.float64)

    def _flat(self, points: np.ndarray) -> np.ndarray:
        """World points -> flat voxel index (identical to ``VoxelMap._flat``)."""
        nx, ny, nz = self._dims()
        dims = np.array([nx, ny, nz], dtype=np.int64)
        qf = np.floor((np.asarray(points, dtype=np.float64) - self._lo()) * self._inv_res)
        inside = np.all((qf >= 0.0) & (qf < dims), axis=-1)
        ijk = np.clip(qf, 0.0, dims - 1.0).astype(np.int64)
        flat = ijk[..., 0] * (ny * nz) + ijk[..., 1] * nz + ijk[..., 2]
        return flat[inside]

    def _centres(self, flat: np.ndarray) -> np.ndarray:
        """Flat voxel indices -> world voxel centres (float64, identical to map)."""
        flat = np.asarray(flat, dtype=np.int64)
        nx, ny, nz = self._dims()
        iz = flat % nz
        rem = flat // nz
        ijk = np.stack((rem // ny, rem % ny, iz), axis=-1)
        return self._lo() + (ijk.astype(np.float64) + 0.5) * float(self._target.res)

    # ---------------------------------------------------------------- update
    def update_from_observation(
        self,
        observation,
        *,
        decision_step: int,
        observation_id: str,
        map_version_before: int,
        map_deltas: Mapping[str, int] | None = None,
    ) -> MapUpdateResult:
        """Merge one observation into the belief memory (never into the map).

        ``hit_voxels`` is the number of distinct voxels this frame's target
        rays land on.  ``new_surface_voxels`` counts those never recorded as
        surface by an earlier *accepted* belief update, so the numbers stay
        meaningful even though the simulator fused the frame before the belief
        sees it.  ``observed_surface_voxels = hit_voxels - new_surface_voxels``
        is the already-known surface re-observed by this frame.
        ``new_free_voxels`` counts voxels first believed free by this frame
        (distinct voxels, not the duplicated free-space sample slots that
        ``VoxelMap.update()`` reports).  ``regions_touched`` lists the regions
        that contain at least one hit surface voxel, in region-index order;
        regions only crossed by free space are not counted as observed.
        """
        step = int(decision_step)
        obs_id = str(observation_id)
        if not obs_id:
            raise ValueError("observation_id must be a non-empty string")
        before = int(map_version_before)
        sensor = getattr(observation, "sensor", None)
        if sensor is None:
            return self._reject(before, step, obs_id, "missing_sensor", map_deltas)

        raw_depth = getattr(sensor, "depth", None)
        if raw_depth is None:
            raise ValueError("observation sensor has no depth image")
        depth = np.asarray(raw_depth, dtype=np.float64)
        if depth.ndim != 2:
            raise ValueError(f"depth must be 2-D, got shape {depth.shape}")
        intrinsics = getattr(getattr(sensor, "intrinsics", None), "K", None)
        if intrinsics is None:
            raise ValueError("observation intrinsics are required")
        k = np.asarray(intrinsics, dtype=np.float64)
        if k.shape != (3, 3) or not np.all(np.isfinite(k)):
            raise ValueError("intrinsics K must be a finite 3x3 matrix")
        pose = getattr(getattr(sensor, "poses", None), "mapping", None)
        if pose is None:
            pose = getattr(getattr(sensor, "poses", None), "actual", None)
        if pose is None:
            raise ValueError("observation has no mapping (or actual) camera pose")
        matrix = np.asarray(pose.matrix(), dtype=np.float64)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("camera pose matrix must be a finite 4x4 matrix")
        fx, fy = float(k[0, 0]), float(k[1, 1])
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError("intrinsics fx and fy must be positive")

        if not bool(getattr(sensor, "observation_valid", False)):
            reason = getattr(sensor, "invalid_reason", None)
            return self._reject(
                before, step, obs_id, str(reason or "sensor_reported_invalid"), map_deltas, sensor=sensor
            )

        spec = self._target.spec
        valid = (
            np.isfinite(depth)
            & (depth > 0.0)
            & (depth >= float(spec.depth_min_m))
            & (depth <= float(spec.depth_max_m))
        )
        if not bool(np.any(valid)):
            return self._reject(before, step, obs_id, "no_valid_depth", map_deltas, sensor=sensor)

        target_mask = getattr(sensor, "target_mask", None)
        if target_mask is not None:
            mask = np.asarray(target_mask, dtype=bool)
            if mask.shape != depth.shape:
                raise ValueError(f"target_mask shape {mask.shape} does not match depth {depth.shape}")
            valid = valid & mask

        rotation = matrix[:3, :3]
        eye = matrix[:3, 3]
        cx, cy = float(k[0, 2]), float(k[1, 2])
        history_index = len(self._history)

        # ---- surface voxels, same projection as VoxelMap.update() -----------
        v, u = np.nonzero(valid)
        hit_flat = np.zeros((0,), dtype=np.int64)
        if v.size:
            z = depth[v, u]
            ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(z)], axis=-1)
            p_world = (ray * z[:, None]) @ rotation.T + eye
            hit_flat = np.unique(self._flat(p_world))

        hit_voxels = int(hit_flat.size)
        new_surface = 0
        if hit_voxels:
            # ``state`` already contains this frame (the simulator fused it), so
            # "new" is decided from the belief's own observation record instead.
            unseen = self._obs_count[hit_flat] == 0
            new_surface = int(np.count_nonzero(unseen))
            self._obs_count[hit_flat] += 1
            self._first_step[hit_flat[unseen]] = step
            self._last_step[hit_flat] = step
            self._first_obs[hit_flat[unseen]] = history_index
            self._last_obs[hit_flat] = history_index

        # ---- free-space voxels along the same rays ---------------------------
        stride = max(1, int(spec.free_stride))
        if stride == 1:
            fv, fu = v, u
        else:
            fv_sub, fu_sub = np.nonzero(valid[::stride, ::stride])
            fv, fu = fv_sub * stride, fu_sub * stride
        new_free_flat = np.zeros((0,), dtype=np.int64)
        if fv.size:
            zf = depth[fv, fu]
            ray_f = np.stack([(fu - cx) / fx, (fv - cy) / fy, np.ones_like(zf)], axis=-1)
            ray_len = np.linalg.norm(ray_f, axis=1)
            range_m = zf * ray_len
            direction = (ray_f / np.maximum(ray_len[:, None], _EPS)) @ rotation.T
            keep = range_m > float(spec.near) + _EPS
            if bool(np.any(keep)):
                near = float(spec.near)
                samples = int(spec.n_free_samples)
                fractions = (np.arange(samples, dtype=np.float64) + 0.5) / samples
                range_k = range_m[keep]
                tt = near + (range_k - near)[:, None] * fractions[None, :]
                positions = eye + direction[keep][:, None, :] * tt[:, :, None]
                free_flat = np.unique(self._flat(positions.reshape(-1, 3)))
                unseen_free = (self._obs_count[free_flat] == 0) & (self._free_seen[free_flat] == 0)
                new_free_flat = free_flat[unseen_free]
                self._free_seen[new_free_flat] = 1

        # ---- regions ---------------------------------------------------------
        if not self._grid.frozen:
            self._freeze_region_grid(self._centres(hit_flat))
        regions_touched = self._regions_touched(hit_flat)

        version = before + 1
        self._map_version = version
        self._region_cache = None
        self._append_history(
            history_index=history_index,
            observation_id=obs_id,
            decision_step=step,
            sensor=sensor,
            accepted=True,
            reason=None,
            map_version_before=before,
            map_version_after=version,
            hit_voxels=hit_voxels,
            new_surface_voxels=new_surface,
            new_free_voxels=int(new_free_flat.size),
            observed_surface_voxels=hit_voxels - new_surface,
            regions_touched=regions_touched,
            map_deltas=map_deltas,
        )
        return MapUpdateResult(
            accepted=True,
            map_version=version,
            reason=None,
            hit_voxels=hit_voxels,
            new_surface_voxels=new_surface,
            new_free_voxels=int(new_free_flat.size),
            observed_surface_voxels=hit_voxels - new_surface,
            regions_touched=regions_touched,
        )

    def _reject(
        self,
        map_version_before: int,
        decision_step: int,
        observation_id: str,
        cause: str,
        map_deltas: Mapping[str, int] | None,
        *,
        sensor=None,
    ) -> MapUpdateResult:
        """Record a frame the map did not fuse; version and memory stay put."""
        reason = f"observation_invalid: {cause}"
        self._append_history(
            history_index=len(self._history),
            observation_id=observation_id,
            decision_step=decision_step,
            sensor=sensor,
            accepted=False,
            reason=reason,
            map_version_before=map_version_before,
            map_version_after=map_version_before,
            hit_voxels=0,
            new_surface_voxels=0,
            new_free_voxels=0,
            observed_surface_voxels=0,
            regions_touched=(),
            map_deltas=map_deltas,
        )
        return MapUpdateResult(accepted=False, map_version=int(map_version_before), reason=reason)

    def _append_history(self, *, history_index: int, observation_id: str, decision_step: int, sensor,
                        accepted: bool, reason: str | None, map_version_before: int, map_version_after: int,
                        hit_voxels: int, new_surface_voxels: int, new_free_voxels: int,
                        observed_surface_voxels: int, regions_touched: tuple[str, ...],
                        map_deltas: Mapping[str, int] | None) -> None:
        if history_index != len(self._history):
            raise RuntimeError("belief history index is out of sync")
        frame_id = -1
        timestamp = 0.0
        if sensor is not None:
            try:
                frame_id = int(getattr(sensor, "simulation_frame_id", -1))
            except (TypeError, ValueError):
                frame_id = -1
            try:
                timestamp = float(getattr(sensor, "timestamp", 0.0))
            except (TypeError, ValueError):
                timestamp = 0.0
        self._history.append(
            {
                "index": int(history_index),
                "observation_id": str(observation_id),
                "decision_step": int(decision_step),
                "simulation_frame_id": frame_id,
                "timestamp": timestamp,
                "accepted": bool(accepted),
                "reason": reason,
                "map_version_before": int(map_version_before),
                "map_version_after": int(map_version_after),
                "hit_voxels": int(hit_voxels),
                "new_surface_voxels": int(new_surface_voxels),
                "new_free_voxels": int(new_free_voxels),
                "observed_surface_voxels": int(observed_surface_voxels),
                "regions_touched": list(regions_touched),
                "sim_map_deltas": (
                    None
                    if map_deltas is None
                    else {str(key): int(value) for key, value in dict(map_deltas).items()}
                ),
            }
        )

    # ---------------------------------------------------------------- regions
    def _freeze_region_grid(self, hit_centres: np.ndarray) -> None:
        """Freeze the grid from the observed-surface bounding box (map data only)."""
        points = []
        if hit_centres.size:
            points.append(np.asarray(hit_centres, dtype=np.float64).reshape(-1, 3))
        if int(self._target.n_surface) > 0:
            surface = np.asarray(self._target.surface_points(), dtype=np.float64).reshape(-1, 3)
            if surface.size:
                points.append(surface)
        if not points:
            return
        all_points = np.concatenate(points, axis=0)
        lo = all_points.min(axis=0)
        hi = all_points.max(axis=0)
        res = float(self._target.res)
        # A single-plane first frame has a zero extent on one axis; inflate to one
        # voxel so the grid stays a proper box (ids remain deterministic).
        for axis in range(3):
            if hi[axis] - lo[axis] < res:
                centre = 0.5 * (float(lo[axis]) + float(hi[axis]))
                lo[axis] = centre - 0.5 * res
                hi[axis] = centre + 0.5 * res
        self._grid.freeze(lo, hi)

    def _regions_touched(self, hit_flat: np.ndarray) -> tuple[str, ...]:
        """Regions holding at least one surface voxel hit by this frame.

        Free-space-only regions are deliberately excluded: carving a ray
        through a region is not evidence about the surface there, so it must
        not raise a region's observation count.
        """
        if not self._grid.frozen or not hit_flat.size:
            return ()
        ids = self._grid.region_ids()
        unique = np.unique(np.asarray(self._grid.assign(self._centres(hit_flat)), dtype=np.int64))
        return tuple(ids[int(i)] for i in unique)

    # --------------------------------------------------------------- queries
    def get_map_summary(self) -> MapSummary:
        """Global digest; counters come straight from the authoritative map."""
        target = self._target
        regions = self.get_region_summaries() if self._grid.frozen else ()
        unresolved = sum(1 for region in regions if region.status is RegionStatus.UNRESOLVED)
        unknown = sum(1 for region in regions if region.status is RegionStatus.UNKNOWN)
        n_surface = int(target.n_surface)
        n_free = int(target.n_free)
        return MapSummary(
            map_version=int(self._map_version),
            res_m=float(target.res),
            bounds_lo=tuple(float(value) for value in np.asarray(target.lo).reshape(-1)),
            bounds_hi=tuple(float(value) for value in np.asarray(target.hi).reshape(-1)),
            dims=tuple(int(value) for value in self._dims()),
            n_voxels=int(target.n),
            n_surface=n_surface,
            n_done=int(target.n_done),
            n_frontier=n_surface - int(target.n_done),
            n_free=n_free,
            n_unknown=int(target.n) - n_surface - n_free,
            est_coverage=float(target.estimated_coverage()),
            n_frames=int(target.n_frames),
            region_count=len(regions),
            unresolved_region_count=unresolved,
            unknown_region_count=unknown,
        )

    def get_region_summaries(self) -> tuple[RegionSummary, ...]:
        """All region summaries in region-index order (empty before freezing)."""
        if not self._grid.frozen:
            return ()
        if self._region_cache is None:
            self._region_cache = self._build_region_summaries()
        return self._region_cache

    def get_region_summary(self, region_id: str) -> RegionSummary:
        """One region summary; raises ``KeyError`` for an unknown/frozen-away id."""
        key = str(region_id)
        if not self._grid.frozen:
            raise KeyError(key)
        for region in self.get_region_summaries():
            if region.region_id == key:
                return region
        raise KeyError(key)

    def get_unknown_regions(self) -> tuple[RegionSummary, ...]:
        """Regions with no surface voxel yet."""
        return tuple(region for region in self.get_region_summaries() if region.status is RegionStatus.UNKNOWN)

    def get_unresolved_regions(self) -> tuple[RegionSummary, ...]:
        """Regions holding surface voxels that are not ``done`` yet."""
        return tuple(region for region in self.get_region_summaries() if region.status is RegionStatus.UNRESOLVED)

    def get_observation_history(self, region_id: str | None = None) -> tuple[dict[str, Any], ...]:
        """Observation records (newest last), optionally filtered by region."""
        if region_id is None:
            return tuple(copy.deepcopy(entry) for entry in self._history)
        key = str(region_id)
        if not self._grid.frozen or key not in self._grid.region_ids():
            raise KeyError(key)
        return tuple(
            copy.deepcopy(entry) for entry in self._history if key in entry["regions_touched"]
        )

    def _build_region_summaries(self) -> tuple[RegionSummary, ...]:
        target = self._target
        ids = self._grid.region_ids()
        n_regions = len(ids)
        state = np.asarray(target.state)
        dirs = np.asarray(target.dirs)
        done = np.asarray(target.done)
        surface_flat = np.flatnonzero(state == SURFACE)

        counts = np.zeros(n_regions, dtype=np.int64)
        done_counts = np.zeros(n_regions, dtype=np.int64)
        direction_or = np.zeros(n_regions, dtype=np.uint32)
        if surface_flat.size:
            region_of_voxel = np.asarray(
                self._grid.assign(self._centres(surface_flat)), dtype=np.int64
            ).ravel()
            counts = np.bincount(region_of_voxel, minlength=n_regions).astype(np.int64)
            done_mask = done[surface_flat] != 0
            done_counts = np.bincount(region_of_voxel[done_mask], minlength=n_regions).astype(np.int64)
            np.bitwise_or.at(direction_or, region_of_voxel, dirs[surface_flat])

        observation_counts = np.zeros(n_regions, dtype=np.int64)
        first_steps: list[int | None] = [None] * n_regions
        last_steps: list[int | None] = [None] * n_regions
        index_of = {region_id: index for index, region_id in enumerate(ids)}
        for entry in self._history:
            if not entry["accepted"]:
                continue
            step = int(entry["decision_step"])
            for region_id in entry["regions_touched"]:
                index = index_of.get(str(region_id))
                if index is None:
                    continue
                observation_counts[index] += 1
                if first_steps[index] is None or step < first_steps[index]:
                    first_steps[index] = step
                if last_steps[index] is None or step > last_steps[index]:
                    last_steps[index] = step

        summaries: list[RegionSummary] = []
        for index, region_id in enumerate(ids):
            count = int(counts[index])
            done_count = int(done_counts[index])
            if count == 0:
                status = RegionStatus.UNKNOWN
                angular: float | None = None
            else:
                status = RegionStatus.OBSERVED if done_count >= count else RegionStatus.UNRESOLVED
                angular = float(_popcount(np.array([direction_or[index]], dtype=np.uint32))[0]) / float(_N_DIRECTIONS)
            lo, hi = self._grid.bounds(index)
            summaries.append(
                RegionSummary(
                    region_id=region_id,
                    status=status,
                    observed_surface_count=count,
                    observation_count=int(observation_counts[index]),
                    first_observed_step=first_steps[index],
                    last_observed_step=last_steps[index],
                    angular_diversity=angular,
                    confidence=None,
                    confidence_basis=None,
                    frontier_voxel_count=count - done_count,
                    done_surface_count=done_count,
                    bounds_lo=lo,
                    bounds_hi=hi,
                )
            )
        return tuple(summaries)

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe digest for logs and the persistent-memory layer."""
        return {
            "map_version": int(self._map_version),
            "summary": self.get_map_summary().as_dict(),
            "region_grid": self._grid.to_dict(),
            "regions": [region.as_dict() for region in self.get_region_summaries()],
            "n_estimates": int(self.n_estimates),
            "n_observations": len(self._history),
            "n_accepted_observations": sum(1 for entry in self._history if entry["accepted"]),
        }

    # -------------------------------------------------------------- snapshot
    def export_snapshot(self, output_dir) -> str:
        """Write the belief memory and the target map state into ``output_dir``."""
        out = Path(output_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        target = self._target
        arrays = {
            "state": np.asarray(target.state),
            "dirs": np.asarray(target.dirs),
            "done": np.asarray(target.done),
            "obs_count": self._obs_count,
            "first_step": self._first_step,
            "last_step": self._last_step,
            "first_obs": self._first_obs,
            "last_obs": self._last_obs,
            "free_seen": self._free_seen,
        }
        npz_path = out / VOXEL_ARRAY_FILE
        tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
        try:
            with tmp_npz.open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            os.replace(tmp_npz, npz_path)
        except BaseException:
            tmp_npz.unlink(missing_ok=True)
            raise

        spec = _spec_dict(target.spec)
        grid = {
            "res": float(target.res),
            "res_m": float(target.res),
            "dims": [int(value) for value in self._dims()],
            "lo": [float(value) for value in np.asarray(target.lo).reshape(-1)],
            "hi": [float(value) for value in np.asarray(target.hi).reshape(-1)],
            "bounds_lo": [float(value) for value in np.asarray(target.lo).reshape(-1)],
            "bounds_hi": [float(value) for value in np.asarray(target.hi).reshape(-1)],
            "spec": spec,
        }
        metadata = {
            "snapshot_schema": SNAPSHOT_SCHEMA,
            "contracts_schema": SCHEMA_VERSION,
            "map_version": int(self._map_version),
            "region_profile": self._grid.profile,
            "region_grid": self._grid.to_dict(),
            "n_voxels": int(target.n),
            "n_surface": int(target.n_surface),
            "n_done": int(target.n_done),
            "n_free": int(target.n_free),
            "n_frames": int(target.n_frames),
            "n_estimates": int(self.n_estimates),
            "history": copy.deepcopy(self._history),
            "array_file": VOXEL_ARRAY_FILE,
            "array_keys": sorted(arrays),
            **grid,
        }
        _atomic_write_json(out / META_FILE, metadata)
        return str(out)

    def restore_snapshot(self, snapshot_path) -> int:
        """Restore a snapshot written by :meth:`export_snapshot`; return its version.

        The target map and the belief memory are overwritten, so this is a
        deliberate exception to the "never write the map" rule of the update
        path.  Every fingerprint, spec and counter check runs before the first
        write, and a mismatch raises ``ValueError`` without touching anything.
        """
        meta_path, npz_path = _resolve_snapshot_paths(snapshot_path)
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise FileNotFoundError(f"cannot read snapshot metadata: {meta_path}") from exc
        except ValueError as exc:
            raise ValueError(f"corrupt snapshot metadata: {meta_path}") from exc
        if not isinstance(metadata, dict):
            raise ValueError("snapshot metadata must be a JSON object")
        if metadata.get("snapshot_schema") != SNAPSHOT_SCHEMA:
            raise ValueError(
                f"unsupported snapshot schema {metadata.get('snapshot_schema')!r}; "
                f"expected {SNAPSHOT_SCHEMA!r}"
            )

        profile = str(metadata.get("region_profile", ""))
        if profile != self._grid.profile:
            raise ValueError(
                f"snapshot region profile {profile!r} does not match the live grid "
                f"profile {self._grid.profile!r}"
            )
        self._check_fingerprint(metadata)
        version = int(metadata.get("map_version", -1))
        if version < 0:
            raise ValueError("snapshot map_version must be >= 0")

        target = self._target
        size = int(target.n)
        arrays: dict[str, np.ndarray] = {}
        try:
            with np.load(npz_path) as archive:
                for key, dtype in _ARRAY_DTYPES.items():
                    if key not in archive:
                        raise ValueError(f"snapshot array archive is missing {key!r}")
                    value = np.asarray(archive[key])
                    if value.shape != (size,):
                        raise ValueError(
                            f"snapshot array {key!r} has shape {value.shape}, expected ({size},)"
                        )
                    arrays[key] = value.astype(dtype, copy=True)
        except OSError as exc:
            raise FileNotFoundError(f"cannot read snapshot arrays: {npz_path}") from exc

        state = arrays["state"]
        dirs = arrays["dirs"]
        done = arrays["done"]
        if int(state.max()) > SURFACE or int(state.min()) < UNKNOWN:
            raise ValueError("snapshot state contains values outside {UNKNOWN, FREE, SURFACE}")
        if int(dirs.max()) > _DIRS_MASK_LIMIT:
            raise ValueError("snapshot dirs uses more than the 26 recorded directions")
        if int(done.max()) > 1:
            raise ValueError("snapshot done must be a 0/1 array")

        n_surface = int(np.count_nonzero(state == SURFACE))
        n_free = int(np.count_nonzero(state == FREE))
        n_done = int(np.count_nonzero((done != 0) & (state == SURFACE)))
        stored = {
            "n_surface": int(metadata.get("n_surface", -1)),
            "n_free": int(metadata.get("n_free", -1)),
            "n_done": int(metadata.get("n_done", -1)),
        }
        for key, value in (("n_surface", n_surface), ("n_free", n_free), ("n_done", n_done)):
            if stored[key] != value:
                raise ValueError(
                    f"snapshot counter {key} says {stored[key]}, arrays say {value}; refusing to restore"
                )

        history = metadata.get("history")
        if not isinstance(history, list) or any(not isinstance(entry, dict) for entry in history):
            raise ValueError("snapshot history must be a list of JSON objects")
        self._check_belief_arrays(arrays, history)

        grid_metadata = metadata.get("region_grid")
        if not isinstance(grid_metadata, dict):
            raise ValueError("snapshot has no region grid description")
        if bool(grid_metadata.get("frozen")):
            grid_lo = np.asarray(grid_metadata.get("lo"), dtype=np.float64).reshape(-1)
            grid_hi = np.asarray(grid_metadata.get("hi"), dtype=np.float64).reshape(-1)
            if grid_lo.shape != (3,) or grid_hi.shape != (3,):
                raise ValueError("snapshot region grid bounds must be two length-3 vectors")
            self._grid.freeze(grid_lo, grid_hi)
            stored_ids = tuple(str(value) for value in grid_metadata.get("region_ids", ()))
            if stored_ids != self._grid.region_ids():
                raise ValueError("snapshot region ids do not match the rebuilt region grid")
        elif self._grid.frozen:
            raise ValueError("snapshot has no frozen region grid but the live grid is frozen")

        # ---- all checks passed: apply --------------------------------------
        target.state[:] = state
        target.dirs[:] = dirs
        target.done[:] = done
        target.n_frames = int(metadata.get("n_frames", 0))
        recount = getattr(target, "_recount", None)
        if callable(recount):
            recount()
            if (
                int(target.n_surface) != n_surface
                or int(target.n_free) != n_free
                or int(target.n_done) != n_done
            ):
                raise RuntimeError("target map recount disagrees with the restored arrays")

        for key in _INT_ARRAYS:
            getattr(self, f"_{key}")[:] = arrays[key]
        self._free_seen[:] = arrays["free_seen"]
        self._history = copy.deepcopy(history)
        self._map_version = version
        self._region_cache = None
        return version

    def _check_fingerprint(self, metadata: Mapping[str, Any]) -> None:
        target = self._target
        try:
            res = float(metadata["res"])
            dims = tuple(int(value) for value in metadata["dims"])
            lo = np.asarray(metadata["lo"], dtype=np.float64).reshape(-1)
            hi = np.asarray(metadata["hi"], dtype=np.float64).reshape(-1)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("snapshot is missing its grid fingerprint (res/dims/lo/hi)") from exc
        if not math.isclose(res, float(target.res), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"snapshot res {res!r} does not match map res {float(target.res)!r}")
        if dims != self._dims():
            raise ValueError(f"snapshot dims {dims} do not match map dims {self._dims()}")
        if not np.allclose(lo, np.asarray(target.lo).reshape(-1), rtol=0.0, atol=1e-9):
            raise ValueError("snapshot bounds_lo does not match the map bounds (grid changed?)")
        if not np.allclose(hi, np.asarray(target.hi).reshape(-1), rtol=0.0, atol=1e-9):
            raise ValueError("snapshot bounds_hi does not match the map bounds (grid changed?)")
        if int(metadata.get("n_voxels", -1)) != int(target.n):
            raise ValueError("snapshot n_voxels does not match the map")

        stored_spec = metadata.get("spec")
        if not isinstance(stored_spec, Mapping):
            raise ValueError("snapshot is missing its MapSpec")
        current_spec = _spec_dict(target.spec)
        for key, value in current_spec.items():
            if key not in stored_spec:
                raise ValueError(f"snapshot MapSpec is missing {key!r}")
            stored_value = stored_spec[key]
            if isinstance(value, int):
                if int(stored_value) != value:
                    raise ValueError(f"snapshot MapSpec {key}={stored_value!r} does not match {value!r}")
            else:
                if not math.isclose(float(stored_value), float(value), rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f"snapshot MapSpec {key}={stored_value!r} does not match {value!r}")

    @staticmethod
    def _check_belief_arrays(arrays: Mapping[str, np.ndarray], history: list[dict[str, Any]]) -> None:
        """Validate per-voxel evidence before any of it is applied."""
        if int(np.min(arrays["obs_count"])) < 0:
            raise ValueError("snapshot obs_count must be non-negative")
        first_obs = arrays["first_obs"]
        last_obs = arrays["last_obs"]
        count = int(len(history))
        if int(first_obs.max()) >= count or int(last_obs.max()) >= count:
            raise ValueError("snapshot per-voxel observation indices point past its history")
        observed = arrays["obs_count"] > 0
        if not np.array_equal(observed, first_obs >= 0) or not np.array_equal(observed, last_obs >= 0):
            raise ValueError("snapshot obs_count and first/last observation indices disagree")
        first_step = arrays["first_step"]
        last_step = arrays["last_step"]
        if not np.array_equal(observed, first_step >= 0) or not np.array_equal(observed, last_step >= 0):
            raise ValueError("snapshot obs_count and first/last decision steps disagree")
        if np.any(last_step[observed] < first_step[observed]):
            raise ValueError("snapshot last_step precedes first_step for some voxel")
        if np.any(arrays["free_seen"] > 1):
            raise ValueError("snapshot free_seen must be a 0/1 array")


def _resolve_snapshot_paths(snapshot_path) -> tuple[Path, Path]:
    """Accept a snapshot directory, the metadata JSON or the array NPZ."""
    path = Path(snapshot_path).expanduser()
    if path.is_dir():
        return path / META_FILE, path / VOXEL_ARRAY_FILE
    if path.is_file() and path.suffix.lower() == ".json":
        return path, path.with_name(VOXEL_ARRAY_FILE)
    if path.is_file() and path.suffix.lower() == ".npz":
        return path.with_name(META_FILE), path
    raise FileNotFoundError(f"snapshot not found: {path}")
