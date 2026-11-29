"""Episode-scoped, versioned persistence for the target and environment maps (M4-2.2A).

One episode owns ``<root>/maps/<episode_tag>/``::

    index.json                              # every MapVersionRecord (+ the MapSpec)
    target/target_v000000.npz               # full checkpoint: state/dirs/done + grid
    target/target_v000001.npz               # delta: changed flat indices + new values
    environment/environment_v000000.npz

What the format guarantees
--------------------------
* A version is written once: versions increase, and writing an existing version
  raises ``FileExistsError`` (no silent overwrite, same rule as the run dirs).
* Every artefact is written through :mod:`agent_harness.recording.atomic`
  (temp file + ``os.replace``), so a killed process never leaves a readable
  half-file.
* ``content_hash`` is the SHA256 of the canonical voxel bytes
  (``state``/``dirs``/``done`` little-endian, length-framed, in that order);
  a map edited behind the store's back fails the hash on load and in
  :meth:`EpisodeMapStore.verify`.
* A **delta** stores, per array, only the changed flat indices and their new
  values relative to ``parent_version``.  It never repeats unchanged voxels.
* Loading replays ``nearest checkpoint <= version`` plus the deltas that follow,
  so a 36-decision episode costs one full read plus a handful of small deltas.
* ``record.file`` is stored relative to the store root and resolved through
  ``ensure_inside``: no absolute path reaches the index, and a tampered record
  cannot read outside the episode root.
* The index is the only mutable file.  An unreadable index is quarantined
  (renamed to ``index.json.corrupt-<stamp>``), never deleted, and the store
  restarts empty; data files are left untouched.

Known limits (deliberate, see the task report): environment versions carry
``dims``/``res`` but no ``lo`` (the API has no such argument), so the world
origin of an environment grid is not recoverable from this store; branch
histories are not supported (each kind is one linear chain); and the store
does not fsync the directory entry (file contents are fsynced by ``atomic``).
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .atomic import (
    ensure_inside,
    quarantine_corrupt,
    read_npz_checked,
    relative_posix,
    write_json_atomic,
    write_npz_atomic,
)
from .ids import episode_tag

MAP_STORE_SCHEMA_VERSION = "m4-2.2a.map-store.1"
TARGET_KIND = "target"
ENVIRONMENT_KIND = "environment"
KINDS: tuple[str, ...] = (TARGET_KIND, ENVIRONMENT_KIND)

MAPS_DIR = "maps"
INDEX_FILE = "index.json"

#: Voxel arrays of each map kind and their on-disk dtype.  ``dirs`` is the
#: 26-direction bitmask of ``m2b.mapping.voxel_map``; the little-endian dtype
#: keeps ``content_hash`` reproducible across machines.
_FIELD_DTYPES: dict[str, tuple[tuple[str, str], ...]] = {
    TARGET_KIND: (("state", "u1"), ("dirs", "<u4"), ("done", "u1")),
    ENVIRONMENT_KIND: (("occupancy", "u1"),),
}

#: Grid arrays stored next to every version (checkpoint and delta alike) so a
#: delta cannot be replayed onto a different grid unnoticed.
_GEOMETRY_KEYS: dict[str, tuple[str, ...]] = {
    TARGET_KIND: ("lo", "dims", "res"),
    ENVIRONMENT_KIND: ("dims", "res"),
}

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _content_hash(kind: str, arrays: Mapping[str, np.ndarray]) -> str:
    """SHA256 over the canonical voxel bytes of one map version."""

    digest = hashlib.sha256()
    for name, dtype in _FIELD_DTYPES[kind]:
        payload = np.ascontiguousarray(
            np.asarray(arrays[name]).reshape(-1), dtype=dtype
        ).tobytes()
        digest.update(name.encode("ascii"))
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def _require_kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown map kind {kind!r}; expected one of {KINDS}")
    return kind


def _validate_version(value: Any, name: str = "version") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    version = int(value)
    if version < 0:
        raise ValueError(f"{name} must be >= 0, got {version}")
    return version


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}")
    return out


def _validate_frame(frame: Any) -> str:
    text = str(frame or "").strip()
    if not text:
        raise ValueError("coordinate_frame must be a non-empty string")
    return text


def _validate_dims(dims: Any, name: str = "dims") -> np.ndarray:
    arr = np.asarray(dims).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"{name} must have three entries, got {arr.size}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.isfinite(arr)) or np.any(arr != np.round(arr)):
            raise ValueError(f"{name} must be integer-valued, got {arr.tolist()}")
    out = arr.astype(np.int64)
    if np.any(out <= 0):
        raise ValueError(f"{name} must be positive, got {out.tolist()}")
    if np.any(out > np.iinfo(np.int32).max):
        raise ValueError(f"{name} does not fit int32: {out.tolist()}")
    return out


def _validate_res(res: Any, name: str = "res") -> np.float32:
    value = float(res)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    stored = np.float32(value)
    if not np.isfinite(stored) or float(stored) <= 0.0:
        raise ValueError(f"{name} underflows float32: {value!r}")
    return stored


def _validate_lo(lo: Any) -> np.ndarray:
    arr = np.asarray(lo, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"lo must have three entries, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"lo must be finite, got {arr.tolist()}")
    return arr


@dataclass
class MapVersionRecord:
    """One row of ``index.json``: where a map version lives and what it hashes to.

    ``file`` is relative to the store root (POSIX separators).  ``checkpoint``
    is True for a full map, False for a delta against ``parent_version``; a
    delta's ``n_changed`` counts changed voxels (any of the arrays), while a
    checkpoint always carries ``None``.  ``created_utc`` is
    ``YYYY-MM-DDTHH:MM:SSZ``.
    """

    kind: str
    episode_id: str
    version: int
    parent_version: int | None
    file: str
    content_hash: str
    size_bytes: int
    n_voxels: int
    coordinate_frame: str
    voxel_resolution_m: float
    checkpoint: bool
    n_changed: int | None
    created_utc: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_RECORD_FIELDS = tuple(field.name for field in fields(MapVersionRecord))


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def _record_from_dict(entry: Mapping[str, Any]) -> MapVersionRecord:
    missing = [name for name in _RECORD_FIELDS if name not in entry]
    if missing:
        raise ValueError(f"record is missing fields {missing}")
    try:
        record = MapVersionRecord(
            kind=str(entry["kind"]),
            episode_id=str(entry["episode_id"]),
            version=_as_int(entry["version"], "version"),
            parent_version=(
                None
                if entry["parent_version"] is None
                else _as_int(entry["parent_version"], "parent_version")
            ),
            file=str(entry["file"]),
            content_hash=str(entry["content_hash"]),
            size_bytes=_as_int(entry["size_bytes"], "size_bytes"),
            n_voxels=_as_int(entry["n_voxels"], "n_voxels"),
            coordinate_frame=str(entry["coordinate_frame"]),
            voxel_resolution_m=float(entry["voxel_resolution_m"]),
            checkpoint=entry["checkpoint"],
            n_changed=(
                None if entry["n_changed"] is None else _as_int(entry["n_changed"], "n_changed")
            ),
            created_utc=str(entry["created_utc"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed map version record: {exc}") from exc
    if record.checkpoint is not True and record.checkpoint is not False:
        raise ValueError("record field 'checkpoint' must be a JSON boolean")
    if record.kind not in KINDS:
        raise ValueError(f"record kind {record.kind!r} is not one of {KINDS}")
    if record.version < 0:
        raise ValueError("record version must be >= 0")
    if record.parent_version is not None and record.parent_version >= record.version:
        raise ValueError("record parent_version must be < version")
    if not record.file:
        raise ValueError("record file must not be empty")
    if not np.isfinite(record.voxel_resolution_m) or record.voxel_resolution_m <= 0.0:
        raise ValueError("record voxel_resolution_m must be finite and > 0")
    if record.n_voxels < 0:
        raise ValueError("record n_voxels must be >= 0")
    return record


def _spec_payload(spec: Any) -> dict[str, Any] | None:
    """JSON-friendly ``MapSpec`` fields for the index (``None`` when absent)."""

    if spec is None:
        return None
    if hasattr(spec, "__dataclass_fields__"):
        payload = asdict(spec)
    else:
        names = (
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
        payload = {name: getattr(spec, name) for name in names if hasattr(spec, name)}
    if not payload:
        return None
    return payload


def _geometry_from_archive(kind: str, archive: Mapping[str, np.ndarray]) -> dict[str, Any]:
    missing = [key for key in _GEOMETRY_KEYS[kind] if key not in archive]
    if missing:
        raise ValueError(f"{kind} map file is missing geometry {missing}")
    raw_dims = np.asarray(archive["dims"]).reshape(-1)
    if raw_dims.size != 3 or not np.issubdtype(raw_dims.dtype, np.integer):
        raise ValueError(f"{kind} map dims must be three integers, got {raw_dims.tolist()}")
    dims = raw_dims.astype(np.int64)
    if np.any(dims <= 0):
        raise ValueError(f"{kind} map dims must be positive, got {dims.tolist()}")
    raw_res = np.asarray(archive["res"]).reshape(-1)
    if raw_res.size != 1:
        raise ValueError(f"{kind} map res must be a scalar, got {raw_res.size} values")
    res = float(raw_res[0])
    if not np.isfinite(res) or res <= 0.0:
        raise ValueError(f"{kind} map res must be finite and > 0, got {res!r}")
    geometry: dict[str, Any] = {"dims": dims, "res": np.float32(res)}
    if kind == TARGET_KIND:
        if "lo" not in archive:
            raise ValueError("target map file is missing geometry ['lo']")
        lo = np.asarray(archive["lo"], dtype=np.float64).reshape(-1)
        if lo.size != 3 or not np.all(np.isfinite(lo)):
            raise ValueError(f"target map lo must be three finite numbers, got {lo.tolist()}")
        geometry["lo"] = lo
    return geometry


def _same_grid(kind: str, left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    if not np.array_equal(np.asarray(left["dims"]), np.asarray(right["dims"])):
        return False
    if float(left["res"]) != float(right["res"]):
        return False
    if kind == TARGET_KIND:
        return np.array_equal(
            np.asarray(left["lo"], dtype=np.float64),
            np.asarray(right["lo"], dtype=np.float64),
        )
    return True


class EpisodeMapStore:
    """Versioned map persistence for one episode.

    ``root`` is the episode root; this class owns ``root/maps/<episode_tag>/``
    and nothing outside it.  ``checkpoint_every`` forces a full map every N
    versions; ``delta_max_versions`` (optional) additionally caps the number of
    consecutive deltas since the last checkpoint.  ``coordinate_frame`` is the
    default frame stamped on records (``save_environment`` can override it).
    """

    def __init__(
        self,
        root: str | Path,
        episode_id: str,
        *,
        checkpoint_every: int = 5,
        coordinate_frame: str = "world",
        delta_max_versions: int | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        text = str(episode_id or "").strip()
        if not text:
            raise ValueError("episode_id must be a non-empty string")
        self.episode_id = text
        self.tag = episode_tag(text)
        self.directory = ensure_inside(self.root / MAPS_DIR / self.tag, self.root)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint_every = _validate_positive_int(checkpoint_every, "checkpoint_every")
        self.delta_max_versions = (
            None
            if delta_max_versions is None
            else _validate_positive_int(delta_max_versions, "delta_max_versions")
        )
        self.coordinate_frame = _validate_frame(coordinate_frame)
        self._quarantined_index: str | None = None
        self._index: dict[str, Any] = self._read_index()

    # ------------------------------------------------------------- read-only
    @property
    def index_path(self) -> Path:
        return self.directory / INDEX_FILE

    def index(self) -> dict[str, Any]:
        """Detached copy of the on-disk index (records + ``spec`` payloads)."""

        return copy.deepcopy(self._index)

    def versions(self, kind: str) -> tuple[int, ...]:
        _require_kind(kind)
        return tuple(sorted(record.version for record in self._records(kind)))

    def latest_version(self, kind: str) -> int | None:
        versions = self.versions(kind)
        return versions[-1] if versions else None

    def get_record(self, kind: str, version: int) -> MapVersionRecord | None:
        _require_kind(kind)
        want = _validate_version(version)
        found: MapVersionRecord | None = None
        for record in self._records(kind):
            if record.version == want:
                found = record
        return found

    # ------------------------------------------------------------------ save
    def save_target(
        self,
        target_map: Any,
        *,
        version: int,
        parent_version: int | None = None,
        force_checkpoint: bool = False,
    ) -> MapVersionRecord:
        """Persist ``target_map`` (anything with VoxelMap's public attributes)."""

        state = _voxel_array(target_map, "state", np.uint8)
        dirs = _voxel_array(target_map, "dirs", np.uint32)
        done = _voxel_array(target_map, "done", np.uint8)
        dims = _validate_dims(getattr(target_map, "dims", None), "target_map.dims")
        lo = _validate_lo(getattr(target_map, "lo", None))
        res = _validate_res(getattr(target_map, "res", None), "target_map.res")
        n_voxels = int(state.size)
        if dirs.size != n_voxels or done.size != n_voxels:
            raise ValueError(
                "target_map state/dirs/done must have the same length, got "
                f"{state.size}/{dirs.size}/{done.size}"
            )
        if int(np.prod(dims)) != n_voxels:
            raise ValueError(
                f"target_map dims {dims.tolist()} do not multiply to {n_voxels} voxels"
            )
        geometry = {"lo": lo, "dims": dims.astype(np.int32), "res": res}
        return self._save(
            kind=TARGET_KIND,
            version=version,
            parent_version=parent_version,
            force_checkpoint=force_checkpoint,
            arrays={"state": state, "dirs": dirs, "done": done},
            geometry=geometry,
            spec=_spec_payload(getattr(target_map, "spec", None)),
            coordinate_frame=None,
        )

    def save_environment(
        self,
        occupancy: Any,
        *,
        version: int,
        parent_version: int | None = None,
        dims: Any,
        res: Any,
        coordinate_frame: str | None = None,
        force_checkpoint: bool = False,
    ) -> MapVersionRecord:
        """Persist an environment occupancy grid (tri-state uint8 or bool)."""

        grid = np.asarray(occupancy)
        if grid.dtype == np.bool_:
            grid = grid.astype(np.uint8)
        elif not np.issubdtype(grid.dtype, np.integer):
            raise TypeError(
                "occupancy must be a bool or integer array, got dtype "
                f"{grid.dtype}"
            )
        dims_arr = _validate_dims(dims)
        res_value = _validate_res(res)
        n_voxels = int(np.prod(dims_arr))
        if grid.size != n_voxels:
            raise ValueError(
                f"occupancy has {grid.size} voxels but dims {dims_arr.tolist()} "
                f"need {n_voxels}"
            )
        flat = np.ascontiguousarray(grid.reshape(-1), dtype=np.uint8)
        if np.any(flat > 2):
            raise ValueError("occupancy must be tri-state in {0, 1, 2}")
        geometry = {"dims": dims_arr.astype(np.int32), "res": res_value}
        return self._save(
            kind=ENVIRONMENT_KIND,
            version=version,
            parent_version=parent_version,
            force_checkpoint=force_checkpoint,
            arrays={"occupancy": flat},
            geometry=geometry,
            spec=None,
            coordinate_frame=coordinate_frame,
        )

    # ------------------------------------------------------------------ load
    def load_target(self, version: int) -> dict[str, Any]:
        """Restored target arrays, grid and record for ``version``."""

        return self._load(TARGET_KIND, version)

    def load_environment(self, version: int) -> dict[str, Any]:
        """Restored occupancy grid and record for ``version``."""

        return self._load(ENVIRONMENT_KIND, version)

    # ----------------------------------------------------------------- verify
    def verify(self) -> list[str]:
        """Content-level check of every record; empty list means all good.

        Reports a missing/unreadable file, a size or content-hash mismatch, a
        delta whose parent is missing or not the preceding version, a duplicate
        version, an index whose append order is not version-monotonic, and any
        record file that would escape the store root.
        """

        problems: list[str] = []
        for kind in KINDS:
            entries = [entry for entry in self._index["records"] if entry.get("kind") == kind]
            order = [entry.get("version") for entry in entries]
            numeric = [value for value in order if isinstance(value, int) and not isinstance(value, bool)]
            if len(numeric) != len(order):
                problems.append(f"{kind}: non-integer version in index: {order}")
            elif numeric != sorted(numeric):
                problems.append(f"{kind}: index record order is not version-monotonic: {numeric}")
            records: list[MapVersionRecord] = []
            for entry in entries:
                try:
                    records.append(_record_from_dict(entry))
                except Exception as exc:
                    problems.append(f"{kind}: malformed record: {exc}")
            records.sort(key=lambda record: record.version)
            versions = [record.version for record in records]
            if len(set(versions)) != len(versions):
                problems.append(f"{kind}: duplicate versions in index: {versions}")
            for record in records:
                problems.extend(self._verify_record(kind, record))
        return problems

    # -------------------------------------------------------------- internals
    def _verify_record(self, kind: str, record: MapVersionRecord) -> list[str]:
        problems: list[str] = []
        where = f"{kind} v{record.version}"
        try:
            path = self._data_path(record)
        except ValueError as exc:
            return [f"{where}: {exc}"]
        if not path.is_file():
            return [f"{where}: missing file {record.file}"]
        size = int(path.stat().st_size)
        if size != record.size_bytes:
            problems.append(f"{where}: size {size} != recorded {record.size_bytes}")
        if not record.checkpoint and record.parent_version is not None:
            if self.get_record(kind, record.parent_version) is None:
                problems.append(f"{where}: parent v{record.parent_version} is missing")
                return problems
        try:
            self._reconstruct(kind, record.version)
        except Exception as exc:
            problems.append(f"{where}: {exc}")
        return problems

    def _read_index(self) -> dict[str, Any]:
        path = self.index_path
        if not path.is_file():
            return self._blank_index()
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise ValueError("index payload is not a JSON object")
            if payload.get("schema_version") != MAP_STORE_SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported index schema_version {payload.get('schema_version')!r}"
                )
            if str(payload.get("episode_id")) != self.episode_id:
                raise ValueError(
                    f"index belongs to episode {payload.get('episode_id')!r}, "
                    f"not {self.episode_id!r}"
                )
            records = payload.get("records")
            if not isinstance(records, list):
                raise ValueError("index payload has no records list")
            for entry in records:
                if not isinstance(entry, dict):
                    raise ValueError("index record entry is not an object")
                _record_from_dict(entry)
            return payload
        except Exception as exc:
            # Keep the damaged file for forensics; never silently delete it.
            self._quarantined_index = quarantine_corrupt(path, reason=str(exc))
            return self._blank_index()

    def _blank_index(self) -> dict[str, Any]:
        return {
            "schema_version": MAP_STORE_SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "episode_tag": self.tag,
            "checkpoint_every": int(self.checkpoint_every),
            "coordinate_frame": self.coordinate_frame,
            "created_utc": _utc_now(),
            "updated_utc": None,
            "records": [],
        }

    def _entries(self, kind: str) -> list[dict[str, Any]]:
        _require_kind(kind)
        return [entry for entry in self._index["records"] if entry.get("kind") == kind]

    def _records(self, kind: str) -> list[MapVersionRecord]:
        return [_record_from_dict(entry) for entry in self._entries(kind)]

    def _delta_depth(self, kind: str) -> int:
        """Number of consecutive trailing deltas after the last checkpoint."""

        depth = 0
        for record in sorted(self._records(kind), key=lambda item: item.version, reverse=True):
            if record.checkpoint:
                break
            depth += 1
        return depth

    def _spec_for(self, kind: str, version: int) -> dict[str, Any] | None:
        found: dict[str, Any] | None = None
        for entry in self._entries(kind):
            if _as_int(entry.get("version"), "version") == version:
                spec = entry.get("spec")
                found = copy.deepcopy(spec) if isinstance(spec, dict) else None
        return found

    def _data_path(self, record: MapVersionRecord) -> Path:
        rel = Path(str(record.file))
        if rel.is_absolute():
            raise ValueError(f"record file {record.file!r} is absolute")
        return ensure_inside(self.root / rel, self.root)

    def _save(
        self,
        *,
        kind: str,
        version: int,
        parent_version: int | None,
        force_checkpoint: bool,
        arrays: dict[str, np.ndarray],
        geometry: dict[str, Any],
        spec: dict[str, Any] | None,
        coordinate_frame: str | None,
    ) -> MapVersionRecord:
        _require_kind(kind)
        version = _validate_version(version)
        if parent_version is not None:
            parent_version = _validate_version(parent_version, "parent_version")
            if parent_version >= version:
                raise ValueError(
                    f"parent_version {parent_version} must be < version {version}"
                )
        frame = self.coordinate_frame if coordinate_frame is None else _validate_frame(coordinate_frame)
        latest = self.latest_version(kind)
        if self.get_record(kind, version) is not None:
            raise FileExistsError(
                f"{kind} map version {version} already recorded for episode "
                f"{self.episode_id!r}"
            )
        if latest is not None and version <= latest:
            raise ValueError(
                f"{kind} map versions must increase: {version} <= latest {latest}"
            )
        data_rel = f"{kind}/{kind}_v{int(version):06d}.npz"
        data_path = ensure_inside(self.directory / data_rel, self.root)
        if data_path.exists():
            raise FileExistsError(
                f"{kind} map file already exists: {relative_posix(data_path, self.root)}"
            )

        # ---- checkpoint or delta? ---------------------------------------
        checkpoint = bool(force_checkpoint) or latest is None
        base_version: int | None = None
        if not checkpoint:
            if parent_version is not None and parent_version == latest:
                base_version = parent_version
            elif parent_version is not None:
                checkpoint = True          # declared parent is missing or not the tip
            else:
                base_version = latest      # default chain: delta against the tip
        if not checkpoint and version % self.checkpoint_every == 0:
            checkpoint = True
        if (
            not checkpoint
            and self.delta_max_versions is not None
            and self._delta_depth(kind) >= self.delta_max_versions
        ):
            checkpoint = True

        base_arrays: dict[str, np.ndarray] | None = None
        if not checkpoint:
            base_arrays, base_geometry = self._reconstruct(kind, base_version)
            if not _same_grid(kind, geometry, base_geometry):
                # The grid changed since the parent; a delta would be replayed
                # onto the wrong geometry, so fall back to a full checkpoint.
                checkpoint = True
                base_arrays = None

        record_parent = parent_version if checkpoint else base_version
        n_voxels = int(next(iter(arrays.values())).size)
        content = _content_hash(kind, arrays)
        if checkpoint:
            data_payload: dict[str, np.ndarray] = {
                name: arrays[name] for name, _ in _FIELD_DTYPES[kind]
            }
            n_changed: int | None = None
        else:
            if base_arrays is None:  # pragma: no cover - invariant
                raise RuntimeError("internal error: delta without a base map")
            data_payload = {}
            changed = np.zeros(n_voxels, dtype=bool)
            for name, dtype in _FIELD_DTYPES[kind]:
                changed_flat = np.flatnonzero(base_arrays[name] != arrays[name]).astype(np.int64)
                data_payload[f"{name}_idx"] = changed_flat
                data_payload[f"{name}_val"] = np.ascontiguousarray(
                    arrays[name][changed_flat], dtype=dtype
                )
                changed[changed_flat] = True
            n_changed = int(np.count_nonzero(changed))
        data_payload.update(geometry)
        data_payload["kind"] = np.asarray(kind)
        data_payload["version"] = np.int64(version)
        data_payload["checkpoint"] = np.asarray(bool(checkpoint))
        data_payload["parent_version"] = np.int64(
            -1 if record_parent is None else int(record_parent)
        )
        write_npz_atomic(data_path, data_payload)

        record = MapVersionRecord(
            kind=kind,
            episode_id=self.episode_id,
            version=version,
            parent_version=record_parent,
            file=relative_posix(data_path, self.root),
            content_hash=content,
            size_bytes=int(data_path.stat().st_size),
            n_voxels=n_voxels,
            coordinate_frame=frame,
            voxel_resolution_m=float(np.float32(float(geometry["res"]))),
            checkpoint=bool(checkpoint),
            n_changed=n_changed,
            created_utc=_utc_now(),
        )
        entry = record.as_dict()
        entry["spec"] = copy.deepcopy(spec)
        updated = copy.deepcopy(self._index)
        updated["records"].append(entry)
        updated["updated_utc"] = _utc_now()
        write_json_atomic(self.index_path, updated)
        self._index = updated
        return record

    def _load(self, kind: str, version: int) -> dict[str, Any]:
        version = _validate_version(version)
        record = self.get_record(kind, version)
        if record is None:
            raise KeyError(
                f"no {kind} map version {version} for episode {self.episode_id!r}"
            )
        arrays, geometry = self._reconstruct(kind, version)
        payload: dict[str, Any] = {
            "kind": kind,
            "version": version,
            "record": record,
            "coordinate_frame": record.coordinate_frame,
            "voxel_resolution_m": record.voxel_resolution_m,
            "spec": self._spec_for(kind, version),
        }
        payload.update(arrays)
        payload.update(geometry)
        return payload

    def _reconstruct(
        self, kind: str, version: int | None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        _require_kind(kind)
        version = _validate_version(version)
        record = self.get_record(kind, version)
        if record is None:
            raise KeyError(f"no {kind} map version {version}")
        records = sorted(self._records(kind), key=lambda item: item.version)
        upto = [item for item in records if item.version <= version]
        checkpoint_index: int | None = None
        for position, item in enumerate(upto):
            if item.checkpoint:
                checkpoint_index = position
        if checkpoint_index is None:
            raise ValueError(f"no checkpoint at or before {kind} v{version}")
        chain = upto[checkpoint_index:]
        base = chain[0]
        arrays, geometry = self._read_checkpoint(base)
        if any(int(array.size) != base.n_voxels for array in arrays.values()):
            raise ValueError(
                f"{kind} v{base.version}: arrays do not match recorded n_voxels "
                f"{base.n_voxels}"
            )
        previous = base.version
        for delta in chain[1:]:
            if delta.parent_version != previous:
                raise ValueError(
                    f"delta {kind} v{delta.version} declares parent "
                    f"v{delta.parent_version} but the previous version is v{previous}"
                )
            self._apply_delta(kind, arrays, geometry, delta)
            previous = delta.version
        expected = _content_hash(kind, arrays)
        if expected != record.content_hash:
            raise ValueError(
                f"content hash mismatch for {kind} v{version}: "
                f"replayed {expected} != recorded {record.content_hash}"
            )
        if any(int(array.size) != record.n_voxels for array in arrays.values()):
            raise ValueError(
                f"{kind} v{version}: arrays do not match recorded n_voxels "
                f"{record.n_voxels}"
            )
        return arrays, geometry

    def _read_checkpoint(
        self, record: MapVersionRecord
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        archive = read_npz_checked(self._data_path(record))
        _check_embedded_identity(record, archive, expected_checkpoint=True)
        arrays = _arrays_from_archive(record, archive)
        geometry = _geometry_from_archive(record.kind, archive)
        expected = _content_hash(record.kind, arrays)
        if expected != record.content_hash:
            raise ValueError(
                f"content hash mismatch for {record.kind} v{record.version} "
                f"checkpoint: {expected} != {record.content_hash}"
            )
        if int(np.prod(geometry["dims"])) != record.n_voxels:
            raise ValueError(
                f"{record.kind} v{record.version}: dims {geometry['dims'].tolist()} "
                f"do not multiply to recorded n_voxels {record.n_voxels}"
            )
        return arrays, geometry

    def _apply_delta(
        self,
        kind: str,
        arrays: dict[str, np.ndarray],
        geometry: dict[str, Any],
        record: MapVersionRecord,
    ) -> None:
        archive = read_npz_checked(self._data_path(record))
        _check_embedded_identity(record, archive, expected_checkpoint=False)
        stored_geometry = _geometry_from_archive(kind, archive)
        if not _same_grid(kind, geometry, stored_geometry):
            raise ValueError(
                f"delta {kind} v{record.version} was written on a different grid"
            )
        n_voxels = int(next(iter(arrays.values())).size)
        changed = np.zeros(n_voxels, dtype=bool)
        for name, dtype in _FIELD_DTYPES[kind]:
            idx_key, val_key = f"{name}_idx", f"{name}_val"
            if idx_key not in archive or val_key not in archive:
                raise ValueError(
                    f"delta {kind} v{record.version} is missing {idx_key!r}/{val_key!r}"
                )
            indices = np.asarray(archive[idx_key]).reshape(-1).astype(np.int64)
            values = np.ascontiguousarray(np.asarray(archive[val_key]).reshape(-1), dtype=dtype)
            if indices.size != values.size:
                raise ValueError(
                    f"delta {kind} v{record.version} {name}: {indices.size} indices "
                    f"but {values.size} values"
                )
            if indices.size:
                if int(indices.min()) < 0 or int(indices.max()) >= n_voxels:
                    raise ValueError(
                        f"delta {kind} v{record.version} {name}: index outside "
                        f"[0, {n_voxels})"
                    )
                arrays[name][indices] = values
                changed[indices] = True
        if record.n_changed is not None and int(np.count_nonzero(changed)) != record.n_changed:
            raise ValueError(
                f"delta {kind} v{record.version}: n_changed "
                f"{int(np.count_nonzero(changed))} != recorded {record.n_changed}"
            )


def _voxel_array(owner: Any, name: str, dtype: Any) -> np.ndarray:
    if not hasattr(owner, name):
        raise TypeError(f"target_map has no {name!r} array")
    raw = np.asarray(getattr(owner, name))
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"target_map.{name} must be an integer array, got {raw.dtype}")
    flat = raw.reshape(-1)
    info = np.iinfo(np.dtype(dtype))
    if flat.size:
        low, high = int(flat.min()), int(flat.max())
        if low < info.min or high > info.max:
            raise ValueError(
                f"target_map.{name} values [{low}, {high}] do not fit {np.dtype(dtype)}"
            )
    return np.ascontiguousarray(flat, dtype=dtype)


def _arrays_from_archive(
    record: MapVersionRecord, archive: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for name, dtype in _FIELD_DTYPES[record.kind]:
        if name not in archive:
            raise ValueError(f"{record.kind} v{record.version}: missing array {name!r}")
        arrays[name] = np.ascontiguousarray(
            np.asarray(archive[name]).reshape(-1), dtype=dtype
        )
        if arrays[name].size != record.n_voxels:
            raise ValueError(
                f"{record.kind} v{record.version}: {name} has {arrays[name].size} "
                f"voxels, recorded {record.n_voxels}"
            )
    return arrays


def _check_embedded_identity(
    record: MapVersionRecord, archive: Mapping[str, np.ndarray], *, expected_checkpoint: bool
) -> None:
    flag = bool(np.asarray(archive.get("checkpoint", np.asarray(False))).reshape(-1)[0])
    if flag != expected_checkpoint:
        kind = "checkpoint" if expected_checkpoint else "delta"
        raise ValueError(
            f"{record.kind} v{record.version}: file is not a {kind} "
            f"(embedded checkpoint flag is {flag})"
        )
    if "kind" in archive:
        stored = str(np.asarray(archive["kind"]).reshape(-1)[0])
        if stored != record.kind:
            raise ValueError(
                f"{record.kind} v{record.version}: file says kind {stored!r}"
            )
    if "version" in archive:
        stored_version = int(np.asarray(archive["version"]).reshape(-1)[0])
        if stored_version != record.version:
            raise ValueError(
                f"{record.kind} v{record.version}: file says version {stored_version}"
            )


__all__ = [
    "ENVIRONMENT_KIND",
    "EpisodeMapStore",
    "KINDS",
    "MAP_STORE_SCHEMA_VERSION",
    "MapVersionRecord",
    "TARGET_KIND",
]
