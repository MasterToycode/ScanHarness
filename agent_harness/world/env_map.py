"""Environment layer (M3-2.2): a read-only adapter plus a deterministic npz form.

Why this file exists
--------------------
``TargetEnvMap`` already owns a three-state ``VoxelMap`` for the environment
(stands, floor, robot body), but that map has no version number and cannot be
serialised: the audit (``docs/M3_2_2_audit/WORLD_AND_STATE.md`` §3.2, §8.1
item 7) records "incrementally updated, has UNKNOWN, but never persisted and
never versioned".  This module adds exactly those two missing things:

* :meth:`EnvironmentMapAdapter.snapshot` renders an
  :class:`~agent_harness.world.types.EnvironmentLayerSnapshot` from the live
  counters and surface points, without touching the map.
* :meth:`EnvironmentMapAdapter.export_npz` /
  :meth:`EnvironmentMapAdapter.restore_npz` give the env arrays a deterministic
  on-disk form, so a resumed episode does not have to rescan the floor and the
  stands (which is exactly what happens today).

Read-only contract
------------------
The adapter never writes ``target_env.target``, ``target_env.env`` or its
``MapSpec``.  It only reads ``.env``, ``.target`` and ``.spec``.  The single
place that writes voxels is :meth:`EnvironmentMapAdapter.restore_npz`, which
builds a **new** ``TargetEnvMap`` and fills it; nothing else is touched.

UNKNOWN is a first-class state: it has its own counter and is never folded into
free space (``types.py`` design rule; audit §3.3 notes that every existing
consumer drops it).

Known fidelity limits (deliberate, reported rather than hidden)
---------------------------------------------------------------
* The npz key set is fixed, so it stores the grid (res/dims/lo) but not the
  observation rules of ``MapSpec``.  A restored map rebuilds them from the
  defaults (``pad=0``, ``near``/``free_stride``/``n_free_samples`` and the
  depth window at their defaults).  Snapshot arrays and counters are exact;
  only *future* ``update()`` calls could differ from a map built with a
  non-default spec.
* ``n_frames`` is not persisted (fixed key set).  The restored map starts at
  ``n_frames=0`` while ``env_version`` is preserved.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from m2b.mapping.target_env import TargetEnvMap
from m2b.mapping.voxel_map import FREE, SURFACE, UNKNOWN, MapSpec, VoxelMap

from .types import (
    LAYER_ENVIRONMENT,
    STATUS_AVAILABLE,
    EnvironmentLayerSnapshot,
    LayerMeta,
)

__all__ = [
    "OBSTACLE_Z_LO_M",
    "OBSTACLE_Z_HI_M",
    "NPZ_KEYS",
    "EnvironmentMapAdapter",
]

#: Height band used for the 2-D base obstacles, identical to
#: ``TargetEnvMap.obstacle_points``: the floor is observed geometry, not an
#: obstacle, and the fuselage below 0.70 m is a genuine base obstacle.
OBSTACLE_Z_LO_M = 0.05
OBSTACLE_Z_HI_M = 0.70

#: The exact, ordered key set written by :meth:`EnvironmentMapAdapter.export_npz`.
NPZ_KEYS = ("state", "dirs", "done", "lo_m", "dims", "res_m", "env_version", "fingerprint")

_ARRAY_KEYS = ("state", "dirs", "done")
_ARRAY_DTYPES = {"state": np.uint8, "dirs": np.uint32, "done": np.uint8}
_DIRS_MASK_LIMIT = (1 << 26) - 1
_SOURCE = "m2b.mapping.target_env:env"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _grid_fingerprint(res_m, dims, lo_m) -> str:
    """SHA-256 over ``(res, dims, lo)`` only — the part ``restore_npz`` rebuilds.

    ``%.17g`` round-trips a float64 exactly, so the digest is stable across
    processes and platforms for the same grid.
    """
    d = [int(v) for v in np.asarray(dims).reshape(-1)[:3]]
    lo = [float(v) for v in np.asarray(lo_m, dtype=np.float64).reshape(-1)[:3]]
    prefix = (
        f"res_m={float(res_m):.17g};"
        f"dims={d[0]},{d[1]},{d[2]};"
        f"lo_m={lo[0]:.17g},{lo[1]:.17g},{lo[2]:.17g}"
    )
    return hashlib.sha256(prefix.encode("utf-8")).hexdigest()


def _bounds_from_grid(lo_m, dims, res_m) -> np.ndarray:
    """Bounds for which ``VoxelMap`` reproduces ``dims`` exactly.

    ``VoxelMap`` recomputes ``dims = ceil((hi - lo) / res)``; handing it
    ``hi = lo + dims * res`` can round up to ``dims + 1`` on unlucky floats.
    Half a voxel short is enough (``ceil(dims - 0.5) == dims``) and
    ``VoxelMap`` then recomputes the real ``hi = lo + dims * res`` itself.
    """
    lo = np.asarray(lo_m, dtype=np.float64).reshape(3)
    d = np.asarray(dims, dtype=np.float64).reshape(3)
    hi = lo + (d - 0.5) * float(res_m)
    return np.stack((lo, hi), axis=0)


def _validate_positive(value, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return result


def _validate_optional_radius(value, name: str) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 when present")
    return result


def _validate_workspace_bounds(bounds) -> np.ndarray | None:
    if bounds is None:
        return None
    arr = np.asarray(bounds, dtype=np.float64)
    if arr.shape != (2, 3):
        raise ValueError("workspace_bounds must be [lo, hi] with shape (2, 3)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("workspace_bounds must be finite")
    if np.any(arr[1] <= arr[0]):
        raise ValueError("workspace_bounds hi must be greater than lo on every axis")
    return arr


def _as_scalar(archive: "np.lib.npyio.NpzFile", key: str):
    value = np.asarray(archive[key])
    if value.size != 1:
        raise ValueError(f"snapshot field {key!r} must be a scalar, got shape {value.shape}")
    return value.reshape(-1)[0]


class EnvironmentMapAdapter:
    """Read-only environment-layer view over a live ``TargetEnvMap``.

    Parameters
    ----------
    target_env:
        Anything exposing ``.env`` and ``.target`` as :class:`VoxelMap` and
        ``.spec`` as :class:`MapSpec` (normally a ``TargetEnvMap``).
    workspace_bounds:
        Optional ``[lo, hi]`` (2, 3) box for the *agent-facing* snapshot.  This
        is a task description, not a measurement, so it is carried through
        verbatim instead of being derived from observed voxels.
    robot_footprint_radius_m:
        Optional base radius used by later base-feasibility checks.
    res_override:
        Optional display resolution for ``snapshot().res_m`` only.  Export and
        restore always use the map's true voxel edge; ``unknown_fraction`` is
        resolution independent, so nothing derived from counts changes.
    """

    def __init__(
        self,
        target_env: TargetEnvMap,
        *,
        workspace_bounds=None,
        robot_footprint_radius_m=None,
        res_override=None,
    ) -> None:
        env = getattr(target_env, "env", None)
        target = getattr(target_env, "target", None)
        spec = getattr(target_env, "spec", None)
        if not isinstance(env, VoxelMap) or not isinstance(target, VoxelMap):
            raise TypeError("target_env must expose .env and .target as VoxelMap instances")
        if not isinstance(spec, MapSpec):
            raise TypeError("target_env must expose .spec as a MapSpec")
        self._target_env = target_env
        self._env = env
        self._target = target
        self._map_res = float(env.res)
        self._workspace_bounds = _validate_workspace_bounds(workspace_bounds)
        self._footprint = _validate_optional_radius(robot_footprint_radius_m, "robot_footprint_radius_m")
        self._res_override = (
            None if res_override is None else _validate_positive(res_override, "res_override")
        )
        self._version = 0
        self._last_signature = self._signature()

    # ------------------------------------------------------------- accessors
    @property
    def target_env(self) -> TargetEnvMap:
        return self._target_env

    @property
    def env(self) -> VoxelMap:
        return self._env

    @property
    def target(self) -> VoxelMap:
        return self._target

    @property
    def version(self) -> int:
        """Environment-map content version, starting at 0 for a fresh map.

        Reading the property performs the same O(1) counter check as
        :meth:`refresh`, so a caller can never observe a stale stamp.
        """
        return self.refresh()

    # -------------------------------------------------------------- version
    def _signature(self) -> tuple[int, int, int, int]:
        return (
            int(self._env.n_surface),
            int(self._env.n_done),
            int(self._env.n_free),
            int(self._env.n_frames),
        )

    def refresh(self) -> int:
        """Bump the version iff the env counters moved since the last check.

        The signature is ``(n_surface, n_done, n_free, n_frames)`` — four O(1)
        reads, deliberately not a hash of the arrays (the audit calls a
        per-frame full hash too slow).  ``n_frames`` makes the version advance
        once per ingested frame even when that frame changed no voxel, the same
        way ``VoxelMap.update`` counts frames rather than writes.

        Limitation: a change confined to ``dirs`` that adds no surface voxel,
        no free voxel and no newly done voxel leaves the signature unchanged,
        so it does not bump the version.  Every ``VoxelMap.update`` path that
        changes what an agent can see (surface / free / done) changes at least
        one of the four counters.  Direct array edits must be followed by
        ``env._recount()``, otherwise every counter-based check — including this
        one — is stale by construction.
        """
        signature = self._signature()
        if signature != self._last_signature:
            self._version += 1
            self._last_signature = signature
        return self._version

    # ------------------------------------------------------------- snapshot
    def _display_res(self) -> float:
        return float(self._map_res if self._res_override is None else self._res_override)

    def _target_clearance(self, env_points: np.ndarray) -> float | None:
        """Minimum distance from any target surface voxel to the nearest env voxel."""
        target_points = self._target.surface_points()
        if env_points.shape[0] == 0 or target_points.shape[0] == 0:
            return None
        distances, _indices = cKDTree(env_points).query(target_points, k=1)
        return float(np.min(distances))

    def snapshot(self) -> EnvironmentLayerSnapshot:
        """Render the current environment layer; never mutates the maps."""
        env = self._env
        dims = tuple(int(v) for v in np.asarray(env.dims).reshape(3))
        n_voxels = int(env.n)
        occupied = int(env.n_surface)
        free = int(env.n_free)
        unknown = n_voxels - occupied - free
        if unknown < 0:
            raise RuntimeError(
                "environment counters are stale: "
                f"n_surface={occupied} + n_free={free} exceeds n={n_voxels}; "
                "call env._recount() after editing arrays directly"
            )

        points = env.surface_points()
        if points.shape[0] == 0:
            obstacle_count = 0
            bbox_lo = bbox_hi = None
            floor_voxels = 0
            elevated_voxels = 0
        else:
            z = points[:, 2]
            band = (z >= OBSTACLE_Z_LO_M) & (z <= OBSTACLE_Z_HI_M)
            obstacle_count = int(np.count_nonzero(band))
            if obstacle_count:
                band_points = points[band]
                bbox_lo = tuple(float(v) for v in band_points.min(axis=0))
                bbox_hi = tuple(float(v) for v in band_points.max(axis=0))
            else:
                bbox_lo = bbox_hi = None
            floor_voxels = int(np.count_nonzero(z < OBSTACLE_Z_LO_M))
            elevated_voxels = int(points.shape[0] - floor_voxels)

        notes = [
            "occupied/free/unknown come from the live three-state map; UNKNOWN is never counted as free",
            "support_objects_identified=False: stands/supports have no semantic label in this build",
            (
                f"obstacles use the {OBSTACLE_Z_LO_M:.2f}..{OBSTACLE_Z_HI_M:.2f} m height band; "
                f"floor_voxels counts z < {OBSTACLE_Z_LO_M:.2f} m"
            ),
            "target_clearance_m = min distance from target surface voxels to the nearest env surface voxel",
        ]
        if self._res_override is not None and self._res_override != self._map_res:
            notes.append(
                f"res_m is a display override ({self._res_override:.6f} m); "
                f"the map itself is {self._map_res:.6f} m"
            )

        meta = LayerMeta(
            layer=LAYER_ENVIRONMENT,
            version=self.version,
            status=STATUS_AVAILABLE,
            source=_SOURCE,
            updated_utc=_utc_now(),
        )
        bounds = self._workspace_bounds
        return EnvironmentLayerSnapshot(
            meta=meta,
            res_m=self._display_res(),
            bounds_lo_m=tuple(float(v) for v in np.asarray(env.lo).reshape(3)),
            bounds_hi_m=tuple(float(v) for v in np.asarray(env.hi).reshape(3)),
            dims=dims,
            occupied_voxels=occupied,
            free_voxels=free,
            unknown_voxels=unknown,
            unknown_fraction=(float(unknown) / float(n_voxels)) if n_voxels else None,
            obstacle_count=obstacle_count,
            obstacle_z_lo_m=OBSTACLE_Z_LO_M,
            obstacle_z_hi_m=OBSTACLE_Z_HI_M,
            obstacle_bbox_lo_m=bbox_lo,
            obstacle_bbox_hi_m=bbox_hi,
            floor_voxels=floor_voxels,
            elevated_voxels=elevated_voxels,
            support_objects_identified=False,
            workspace_bounds_lo_m=None if bounds is None else tuple(float(v) for v in bounds[0]),
            workspace_bounds_hi_m=None if bounds is None else tuple(float(v) for v in bounds[1]),
            robot_footprint_radius_m=self._footprint,
            target_clearance_m=self._target_clearance(points),
            occupancy_ref=None,
            notes=tuple(notes),
        )

    # -------------------------------------------------------------- summary
    def summary(self) -> dict:
        """Small JSON-safe digest for logs (no paths, no GT)."""
        env = self._env
        n_voxels = int(env.n)
        occupied = int(env.n_surface)
        free = int(env.n_free)
        unknown = n_voxels - occupied - free
        return {
            "version": int(self.version),
            "res_m": float(self._display_res()),
            "dims": [int(v) for v in np.asarray(env.dims).reshape(3)],
            "n_voxels": n_voxels,
            "occupied": occupied,
            "free": free,
            "unknown": unknown,
            "unknown_fraction": (float(unknown) / float(n_voxels)) if n_voxels else None,
            "n_frames": int(env.n_frames),
        }

    # ---------------------------------------------------------------- npz io
    def export_npz(self, path) -> str:
        """Write ``state/dirs/done`` plus the grid and version to ``path``.

        The archive holds exactly :data:`NPZ_KEYS`.  The write is atomic
        (``.tmp`` then ``os.replace``), matching ``agent_harness.belief``.
        """
        env = self._env
        version = self.refresh()
        lo_m = np.asarray(env.lo, dtype=np.float64).reshape(3)
        dims = np.asarray([int(v) for v in np.asarray(env.dims).reshape(3)], dtype=np.int64)
        res_m = float(env.res)
        arrays = {
            "state": np.asarray(env.state, dtype=np.uint8),
            "dirs": np.asarray(env.dirs, dtype=np.uint32),
            "done": np.asarray(env.done, dtype=np.uint8),
            "lo_m": lo_m,
            "dims": dims,
            "res_m": np.float64(res_m),
            "env_version": np.int64(version),
            "fingerprint": np.asarray(_grid_fingerprint(res_m, dims, lo_m)),
        }
        target = Path(path)
        if target.parent != Path(""):
            target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        try:
            with tmp.open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return str(target)

    @classmethod
    def restore_npz(cls, path) -> "EnvironmentMapAdapter":
        """Rebuild an adapter from a file written by :meth:`export_npz`.

        The returned adapter wraps a **new** ``TargetEnvMap``: the env arrays are
        exact, the target map is empty (export only stores the environment
        layer), and ``env_version`` is restored so a resumed episode keeps a
        monotone version.  Every check runs before the first voxel is written;
        a mismatch raises ``ValueError`` and leaves nothing half-restored.
        """
        npz_path = Path(path)
        try:
            handle = np.load(npz_path)
        except OSError as exc:
            raise FileNotFoundError(f"cannot read environment snapshot: {npz_path}") from exc
        with handle as archive:
            keys = set(archive.files)
            missing = [key for key in NPZ_KEYS if key not in keys]
            if missing:
                raise ValueError(f"environment snapshot is missing keys {missing}")
            unexpected = sorted(keys - set(NPZ_KEYS))
            if unexpected:
                raise ValueError(f"environment snapshot has unexpected keys {unexpected}")

            lo_m = np.asarray(archive["lo_m"], dtype=np.float64).reshape(-1)
            dims = np.asarray(archive["dims"]).reshape(-1)
            res_m = float(_as_scalar(archive, "res_m"))
            version = int(_as_scalar(archive, "env_version"))
            stored_fingerprint = str(np.asarray(archive["fingerprint"]).reshape(-1)[0])
            arrays = {key: np.asarray(archive[key]) for key in _ARRAY_KEYS}

        if lo_m.shape != (3,):
            raise ValueError(f"snapshot lo_m must have 3 values, got {lo_m.tolist()}")
        if not np.all(np.isfinite(lo_m)):
            raise ValueError("snapshot lo_m must be finite")
        if dims.shape != (3,) or np.any(dims < 1):
            raise ValueError(f"snapshot dims must be three positive integers, got {dims.tolist()}")
        expected_dims = [int(v) for v in dims]
        expected_n = int(np.prod(expected_dims))
        if not np.isfinite(res_m) or res_m <= 0.0:
            raise ValueError("snapshot res_m must be finite and > 0")
        if version < 0:
            raise ValueError("snapshot env_version must be >= 0")

        for key in _ARRAY_KEYS:
            value = arrays[key]
            if value.dtype.kind not in "iu":
                raise ValueError(f"snapshot array {key!r} must be an integer array")
            if value.shape != (expected_n,):
                raise ValueError(
                    f"array {key!r} has shape {value.shape} but dims {expected_dims} "
                    f"imply ({expected_n},)"
                )
        state_raw = arrays["state"]
        if int(state_raw.min()) < UNKNOWN or int(state_raw.max()) > SURFACE:
            raise ValueError("snapshot state contains values outside {UNKNOWN, FREE, SURFACE}")
        if int(arrays["done"].min()) < 0 or int(arrays["done"].max()) > 1:
            raise ValueError("snapshot done must be a 0/1 array")
        if int(arrays["dirs"].min()) < 0 or int(arrays["dirs"].max()) > _DIRS_MASK_LIMIT:
            raise ValueError("snapshot dirs uses more than the 26 recorded directions")

        spec = MapSpec(res=res_m, pad=0.0)
        target_env = TargetEnvMap(spec, bounds=_bounds_from_grid(lo_m, expected_dims, res_m))
        env = target_env.env
        actual_dims = [int(v) for v in np.asarray(env.dims).reshape(3)]
        if actual_dims != expected_dims:
            raise ValueError(
                f"restored grid dims {actual_dims} do not match stored dims {expected_dims}"
            )
        rebuilt = _grid_fingerprint(float(env.res), actual_dims, np.asarray(env.lo).reshape(3))
        if rebuilt != stored_fingerprint:
            raise ValueError(
                "grid fingerprint mismatch: stored "
                f"{stored_fingerprint!r}, rebuilt {rebuilt!r} (res/dims/lo disagree)"
            )

        # ---- every check passed: fill the fresh map ------------------------
        env.state[:] = arrays["state"].astype(_ARRAY_DTYPES["state"])
        env.dirs[:] = arrays["dirs"].astype(_ARRAY_DTYPES["dirs"])
        env.done[:] = arrays["done"].astype(_ARRAY_DTYPES["done"])
        env._recount()

        adapter = cls(target_env)
        adapter._version = int(version)
        adapter._last_signature = adapter._signature()
        return adapter
