"""Episode-scoped environment-map persistence (checkpoint + delta).

The environment map was never persisted before Batch 2A: sessions recorded
``environment/occupancy.file = null`` and could not restore it.  This store
follows the same discipline as ``recording.map_store`` (content hash, checkpoint
every N versions, deltas in between, atomic index update) but stores the real
voxel arrays ``state/dirs/done`` instead of a single occupancy grid.

Layout::

    <root>/<episode_id>/environment/index.json
    <root>/<episode_id>/environment/env_v000000.npz     # checkpoint
    <root>/<episode_id>/environment/env_d000001.npz     # delta (indices+values)

Recovery = nearest checkpoint <= version, then every delta in order.  A missing
or corrupt file surfaces as ``EnvironmentStoreError``; nothing is silently
repaired or overwritten.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

INDEX_FILE = "index.json"
SCHEMA = "m4-3.2.b2a.env_store.1"
FIELDS = (("state", "u1"), ("dirs", "<u4"), ("done", "u1"))


class EnvironmentStoreError(RuntimeError):
    pass


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _arrays(env_map) -> dict[str, np.ndarray]:
    try:
        return {
            "state": np.ascontiguousarray(np.asarray(env_map.state), dtype=np.uint8).reshape(-1),
            "dirs": np.ascontiguousarray(np.asarray(env_map.dirs), dtype=np.uint32).reshape(-1),
            "done": np.ascontiguousarray(np.asarray(env_map.done), dtype=np.uint8).reshape(-1),
        }
    except Exception as exc:  # pragma: no cover - defensive
        raise EnvironmentStoreError(f"env map is missing voxel arrays: {exc}") from exc


def _content_hash(arrays: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name, dtype in FIELDS:
        payload = np.ascontiguousarray(np.asarray(arrays[name]), dtype=dtype).tobytes()
        digest.update(name.encode("ascii"))
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


@dataclass(frozen=True)
class EnvVersionRecord:
    version: int
    checkpoint: bool
    parent_version: int | None
    file: str
    content_hash: str
    n_changed: int | None
    dims: tuple[int, int, int]
    res: float
    lo: tuple[float, float, float]
    created_utc: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "checkpoint": bool(self.checkpoint),
            "parent_version": self.parent_version,
            "file": self.file,
            "content_hash": self.content_hash,
            "n_changed": self.n_changed,
            "dims": list(self.dims),
            "res": float(self.res),
            "lo": list(self.lo),
            "created_utc": self.created_utc,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EnvVersionRecord":
        return cls(
            version=int(payload["version"]),
            checkpoint=bool(payload["checkpoint"]),
            parent_version=None if payload.get("parent_version") is None else int(payload["parent_version"]),
            file=str(payload["file"]),
            content_hash=str(payload["content_hash"]),
            n_changed=None if payload.get("n_changed") is None else int(payload["n_changed"]),
            dims=tuple(int(x) for x in payload["dims"]),
            res=float(payload["res"]),
            lo=tuple(float(x) for x in payload.get("lo", (0.0, 0.0, 0.0))),
            created_utc=str(payload["created_utc"]),
        )


class EnvironmentMapStore:
    def __init__(
        self,
        root: str | Path,
        *,
        episode_id: str,
        checkpoint_every: int = 5,
    ) -> None:
        self.root = Path(root)
        self.directory = self.root / str(episode_id) / "environment"
        self.episode_id = str(episode_id)
        self.checkpoint_every = max(1, int(checkpoint_every))
        self._index: dict[str, Any] = {"schema_version": SCHEMA, "episode_id": self.episode_id, "records": []}
        self.quarantine_note: str | None = None

    # ------------------------------------------------------------------ index
    @property
    def index_path(self) -> Path:
        return self.directory / INDEX_FILE

    def load_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return self._index
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception:
            stamp = _utc_now().replace(":", "")
            quarantine = self.index_path.with_name(f"index.corrupt-{stamp}.json")
            try:
                os.replace(self.index_path, quarantine)
                self.quarantine_note = str(quarantine)
            except OSError:
                pass
            raise EnvironmentStoreError(f"unreadable env index: {quarantine}")
        if str(payload.get("episode_id")) != self.episode_id:
            raise EnvironmentStoreError(
                f"env store belongs to episode {payload.get('episode_id')!r}, expected {self.episode_id!r}"
            )
        self._index = payload
        return payload

    def records(self) -> tuple[EnvVersionRecord, ...]:
        return tuple(EnvVersionRecord.from_dict(row) for row in self._index.get("records", []))

    def versions(self) -> tuple[int, ...]:
        return tuple(record.version for record in self.records())

    def latest_version(self) -> int | None:
        versions = self.versions()
        return max(versions) if versions else None

    def get_record(self, version: int) -> EnvVersionRecord | None:
        for record in self.records():
            if record.version == int(version):
                return record
        return None

    def _write_index(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.index_path)

    # ------------------------------------------------------------------- save
    def save(
        self,
        env_map,
        *,
        version: int,
        parent_version: int | None = None,
        force_checkpoint: bool = False,
    ) -> EnvVersionRecord:
        version = int(version)
        self.load_index()
        if self.get_record(version) is not None:
            raise FileExistsError(f"env version {version} already stored for {self.episode_id!r}")
        arrays = _arrays(env_map)
        dims = tuple(int(x) for x in np.asarray(getattr(env_map, "dims", (0, 0, 0))).reshape(-1))
        res = float(getattr(env_map, "res", 0.0))
        lo = tuple(float(x) for x in np.asarray(getattr(env_map, "lo", (0.0, 0.0, 0.0))).reshape(-1))
        if len(dims) != 3 or any(d <= 0 for d in dims):
            raise EnvironmentStoreError(f"invalid env dims {dims}")
        if arrays["state"].size != int(np.prod(dims)):
            raise EnvironmentStoreError(
                f"env arrays have {arrays['state'].size} voxels, dims imply {int(np.prod(dims))}"
            )
        checkpoint = bool(force_checkpoint or version == 0 or version % self.checkpoint_every == 0)
        self.directory.mkdir(parents=True, exist_ok=True)

        if checkpoint:
            archive: dict[str, Any] = dict(arrays)
            archive.update({"dims": np.asarray(dims, np.int64), "res": np.asarray(res), "lo": np.asarray(lo)})
            filename = f"env_v{version:06d}.npz"
            n_changed = None
        else:
            base_arrays, base_version = self._reconstruct(version - 1) if version > 0 else (None, None)
            if base_arrays is None:
                raise EnvironmentStoreError(f"cannot write delta v{version}: no parent v{version - 1}")
            archive = {"dims": np.asarray(dims, np.int64), "res": np.asarray(res), "lo": np.asarray(lo)}
            changed_any = np.zeros(arrays["state"].size, dtype=bool)
            for name, dtype in FIELDS:
                changed = np.flatnonzero(base_arrays[name] != arrays[name]).astype(np.int64)
                archive[f"{name}_idx"] = changed
                archive[f"{name}_val"] = np.ascontiguousarray(arrays[name][changed], dtype=dtype)
                if changed.size:
                    changed_any[changed] = True
            n_changed = int(np.count_nonzero(changed_any))
            filename = f"env_d{version:06d}.npz"
            parent_version = int(base_version if parent_version is None else parent_version)

        target_path = self.directory / filename
        tmp = target_path.with_name(target_path.name + ".tmp")
        with open(tmp, "wb") as handle:
            np.savez(handle, **archive)
        os.replace(tmp, target_path)

        record = EnvVersionRecord(
            version=version,
            checkpoint=checkpoint,
            parent_version=None if checkpoint else parent_version,
            file=filename,
            content_hash=_content_hash(arrays),
            n_changed=n_changed,
            dims=dims,  # type: ignore[arg-type]
            res=res,
            lo=lo,  # type: ignore[arg-type]
            created_utc=_utc_now(),
        )
        self._index.setdefault("records", []).append(record.as_dict())
        self._write_index()
        return record

    # ------------------------------------------------------------------- load
    def _reconstruct(self, version: int) -> tuple[dict[str, np.ndarray] | None, int | None]:
        records = sorted(self.records(), key=lambda item: item.version)
        upto = [item for item in records if item.version <= int(version)]
        if not upto:
            return None, None
        checkpoint = None
        for record in upto:
            if record.checkpoint:
                checkpoint = record
        if checkpoint is None:
            raise EnvironmentStoreError(f"no checkpoint <= version {version}")
        archive = np.load(self.directory / checkpoint.file, allow_pickle=False)
        arrays = {name: np.asarray(archive[name]).reshape(-1) for name, _ in FIELDS}
        for record in upto:
            if record.version < checkpoint.version:
                continue
            if record.checkpoint:
                continue
            delta = np.load(self.directory / record.file, allow_pickle=False)
            for name, dtype in FIELDS:
                idx = np.asarray(delta[f"{name}_idx"]).reshape(-1).astype(np.int64)
                val = np.ascontiguousarray(np.asarray(delta[f"{name}_val"]).reshape(-1), dtype=dtype)
                if idx.size != val.size:
                    raise EnvironmentStoreError(f"delta v{record.version} {name}: index/value size mismatch")
                arrays[name][idx] = val
        if _content_hash(arrays) != upto[-1].content_hash:
            raise EnvironmentStoreError(
                f"env replay hash mismatch at v{upto[-1].version} (store is corrupt)"
            )
        return arrays, upto[-1].version

    def load(self, version: int) -> dict[str, Any]:
        self.load_index()
        record = self.get_record(version)
        if record is None:
            raise KeyError(f"no env version {version} for episode {self.episode_id!r}")
        arrays, replayed = self._reconstruct(int(version))
        assert arrays is not None
        return {
            "version": int(version),
            "arrays": arrays,
            "dims": tuple(int(x) for x in record.dims),
            "res": float(record.res),
            "lo": tuple(float(x) for x in record.lo),
            "record": record,
            "replayed_from": replayed,
        }

    def restore_latest(self) -> dict[str, Any] | None:
        latest = self.latest_version()
        return None if latest is None else self.load(latest)

    # ----------------------------------------------------------------- verify
    def verify(self) -> list[str]:
        problems: list[str] = []
        try:
            self.load_index()
        except EnvironmentStoreError as exc:
            return [str(exc)]
        records = self.records()
        versions = [record.version for record in records]
        if versions != sorted(versions):
            problems.append(f"index order not version-monotonic: {versions}")
        if len(set(versions)) != len(versions):
            problems.append(f"duplicate versions: {versions}")
        for record in records:
            path = self.directory / record.file
            if not path.exists():
                problems.append(f"missing file for v{record.version}: {record.file}")
                continue
            if not record.file.startswith("env_"):
                problems.append(f"unexpected filename v{record.version}: {record.file}")
        if problems:
            return problems
        for record in records:
            try:
                self._reconstruct(record.version)
            except Exception as exc:
                problems.append(f"replay v{record.version} failed: {exc}")
        return problems

    def snapshot(self) -> dict[str, Any]:
        return {
            "directory": str(self.directory),
            "episode_id": self.episode_id,
            "versions": list(self.versions()),
            "latest": self.latest_version(),
            "checkpoint_every": self.checkpoint_every,
        }


def occupancy_summary(env_map) -> dict[str, int]:
    """Small, stable summary used in session records (no file contents)."""

    arrays = _arrays(env_map)
    state = arrays["state"]
    return {
        "occupied_voxels": int(np.count_nonzero(state == 1)),
        "free_voxels": int(np.count_nonzero(state == 0)),
        "unknown_voxels": int(np.count_nonzero(state == 2)),
        "n_frames": int(getattr(env_map, "n_frames", 0) or 0),
    }
