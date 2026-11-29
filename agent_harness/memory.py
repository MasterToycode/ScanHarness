"""Level-1/2/3 persistent memory for the M3-1 agent harness.

The memory layer is a self-contained side-car: it never imports Isaac Sim,
Open3D or ``m2b.platform``, and it never touches the legacy
``m2b/platform/episode.py`` recordings.  Both layouts can coexist for the same
run because the harness memory root is a separate directory.

On-disk layout (every path below is relative to ``root``)
---------------------------------------------------------
``manifest.json``
    Root index: episode list, per-episode counters, latest map version.
``episodes/<episode_id>/observations/<observation_id>/meta.json``
    Level 1 metadata, exactly ``ObservationRecord.as_dict()`` with
    ``artifacts`` filled with root-relative POSIX paths.
``episodes/<episode_id>/observations/<observation_id>/arrays.npz``
    Level 1 pixels: ``rgb``, ``depth`` (float32 metres), ``target_mask``
    (bool, shaped ``(0, 0)`` when the sensor had no mask).
``episodes/<episode_id>/agent_state.json``
    Level 3 authoritative checkpoint: the latest agent-state snapshot.
``episodes/<episode_id>/agent_state_log.jsonl``
    Level 3 diagnostic log: one JSON object per decision step.
``maps/map_v<NNNNNN>/``
    Level 2 global map: whatever ``BeliefMap.export_snapshot()`` writes, plus
    ``summary.json`` with ``MapSummary.as_dict()`` and provenance.

Grid fingerprint
----------------
``summary.json`` additionally copies the grid fingerprint so a reader can
check "which grid, which map version" without decoding the voxel arrays::

    "grid": {"res_m": ..., "dims": [...], "bounds_lo": [...],
             "bounds_hi": [...], "spec": {...}},
    "n_surface": ..., "n_done": ..., "n_free": ..., "n_estimates": ...

Values are taken from the metadata the belief export left next to its arrays
(any sidecar ``*.json`` in the map directory, e.g. ``res``/``lo``/``hi`` plus
``spec``/``n_estimates``), falling back to the live ``MapSummary`` and to
optional ``belief.spec`` / ``belief.n_estimates`` attributes.  A restore path
must compare this fingerprint before accepting a snapshot and fail loudly on a
mismatch — silently loading ``state/dirs/done`` of a different grid is the bug
the fingerprint exists to prevent (``M3_INTERFACE_AUDIT.md`` §10 risk 6).

Cross-level rule
----------------
Level 1 holds only "this frame", Level 2 holds only "the belief's own snapshot";
the two are aligned by ``map_version`` and are never used to explain each other.
In particular, the legacy ``episode.json``/``record.json`` counters
(``coverage_state`` vs ``map_snapshot``) are sampled at different moments and
are *not* a source for either level.

Write rules
-----------
* Nothing persisted contains an absolute path: artifact references are POSIX
  paths relative to ``root``.  A path that escapes the root is rejected.
* Every JSON/state file goes through ``<name>.tmp`` + ``os.replace`` (atomic on
  one filesystem); a failed write removes the temporary file.
* Level 1 is keyed by ``observation_id``: re-saving the same id replaces the
  two files in place and never creates a second directory.
* Level 2 is write-once per ``map_version``: an existing version (recognised by
  its ``summary.json``) is never overwritten, so a repeated snapshot call can
  not corrupt a map that already fed a decision.  A failing
  ``export_snapshot()`` is recorded in ``summary.json`` as ``export_error``
  instead of aborting the scan.
* Level 3 keeps the latest snapshot in one constant-size file.  The JSONL log
  keeps the *terminal* state of each decision step only (a newer checkpoint for
  the same ``decision_step`` replaces that line) and is capped at
  :data:`LOG_MAX_LINES` lines.

Read rules
----------
Loading is defensive because resume must survive a half-written run: a corrupt
or missing ``meta.json``, a missing ``arrays.npz`` or a missing declared
artifact makes :meth:`PersistentMemory.load_episode` skip that record and list
it under ``"skipped"``; it never aborts the whole episode.  Only file presence
is verified (the NPZ payload is not decoded), which keeps resume cheap.  A
corrupt root ``manifest.json`` is quarantined to ``manifest.corrupt.json`` and
the index is rebuilt, so the evidence survives a rebuild.
"""

from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contracts import ObservationRecord, SCHEMA_VERSION

#: Hard cap for ``agent_state_log.jsonl``; the oldest decision steps are dropped.
LOG_MAX_LINES = 512


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _json_default(obj: Any) -> Any:
    """Serialise NumPy scalars/arrays that leak in from sensor metadata."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serialisable")


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON through ``<name>.tmp`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(
                payload,
                fh,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
                default=_json_default,
            )
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_lines_atomic(path: Path, lines: Sequence[str]) -> None:
    """Write a whole JSONL file through ``<name>.tmp`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = "".join(line + "\n" for line in lines)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _safe_component(value: Any, what: str) -> str:
    """Validate one path component so memory can never escape its root."""
    text = str(value)
    if not text or text in (".", ".."):
        raise ValueError(f"{what} must be a non-empty path component, got {value!r}")
    if any(ch in text for ch in ("/", "\\", ":", "\x00")):
        raise ValueError(f"{what} must not contain path separators, got {value!r}")
    return text


def _map_dir_version(path: Path) -> int:
    """``maps/map_v000003`` -> ``3``; ``-1`` when the name does not match."""
    name = path.name
    if not name.startswith("map_v"):
        return -1
    try:
        return int(name[len("map_v"):])
    except ValueError:
        return -1


def _first_present(metadata: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in metadata and metadata[name] is not None:
            return metadata[name]
    return None


def _coalesce(value: Any, fallback: Any) -> Any:
    return fallback if value is None else value


def _as_plain(value: Any) -> Any:
    """Convert a ``MapSpec``-like object into a JSON-friendly value."""
    if value is None:
        return None
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    return value


def _optional_attr(obj: Any, name: str) -> Any:
    """Read an optional attribute/method that the duck-typed backend may expose."""
    try:
        value = getattr(obj, name, None)
        if callable(value):
            value = value()
    except Exception:  # noqa: BLE001 - optional metadata must never break a snapshot
        return None
    return value


def _read_snapshot_metadata(map_dir: Path) -> dict[str, Any]:
    """Collect flat metadata that the belief export left next to its arrays.

    The snapshot file format is owned by the belief module; only top-level keys
    of sidecar ``*.json`` files are read (never ``summary.json``, never voxel
    arrays), so a changing snapshot layout cannot break the memory layer.
    """
    metadata: dict[str, Any] = {}
    for path in sorted(map_dir.glob("*.json")):
        if path.name == "summary.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            metadata.setdefault(str(key), value)
    return metadata


def _same_decision_step(line: str, payload: Mapping[str, Any]) -> bool:
    """True when the last JSONL line belongs to the same decision step."""
    try:
        previous = json.loads(line)
    except ValueError:
        return False
    return isinstance(previous, dict) and previous.get("decision_step") == payload.get("decision_step")


class PersistentMemory:
    """Three-level persistent memory rooted at one directory.

    Args:
        root: memory root; created on demand, everything is stored below it.
        episode_id: the episode this instance writes to.
        run_id: scan-run identifier recorded in the manifest and map summaries.
    """

    def __init__(self, root: Path | str, *, episode_id: str, run_id: str) -> None:
        if not str(episode_id):
            raise ValueError("episode_id is required")
        self._root = Path(root).expanduser().resolve()
        self._episode_id = _safe_component(episode_id, "episode_id")
        self._run_id = str(run_id)
        self._episodes_dir = self._root / "episodes"
        self._episode_dir = self._episodes_dir / self._episode_id
        self._observations_dir = self._episode_dir / "observations"
        self._maps_dir = self._root / "maps"
        self._checkpoint_path = self._episode_dir / "agent_state.json"
        self._state_log_path = self._episode_dir / "agent_state_log.jsonl"
        self._manifest_path = self._root / "manifest.json"

        self._observations_dir.mkdir(parents=True, exist_ok=True)
        self._maps_dir.mkdir(parents=True, exist_ok=True)
        self._manifest = self._load_manifest()
        self._episode_entry = self._ensure_episode_entry()
        self._flush_manifest()

    # ---------------------------------------------------------------- public
    def save_observation(self, observation, record: ObservationRecord) -> ObservationRecord:
        """Write one Level-1 record and return it with ``artifacts`` filled.

        ``observation`` is duck-typed: anything exposing ``sensor.rgb``,
        ``sensor.depth`` and (optionally) ``sensor.target_mask`` works, which is
        exactly what ``ObservationBundle`` provides.
        """
        if not isinstance(record, ObservationRecord):
            raise TypeError("record must be an ObservationRecord")
        if str(record.episode_id) != self._episode_id:
            raise ValueError(
                f"record.episode_id={record.episode_id!r} does not match "
                f"memory episode {self._episode_id!r}"
            )
        observation_id = _safe_component(record.observation_id, "observation_id")

        sensor = getattr(observation, "sensor", observation)
        rgb = np.asarray(sensor.rgb)
        if rgb.dtype == np.float64:
            rgb = rgb.astype(np.float32)  # never bloat the archive with float64 pixels
        depth = np.asarray(sensor.depth, dtype=np.float32)
        if rgb.shape[:2] != depth.shape:
            raise ValueError(f"rgb shape {rgb.shape} does not match depth shape {depth.shape}")
        mask = getattr(sensor, "target_mask", None)
        mask = np.zeros((0, 0), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)

        observation_dir = self._observations_dir / observation_id
        observation_dir.mkdir(parents=True, exist_ok=True)
        arrays_path = observation_dir / "arrays.npz"
        meta_path = observation_dir / "meta.json"

        tmp = observation_dir / (arrays_path.name + ".tmp")
        try:
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, rgb=rgb, depth=depth, target_mask=mask)
            os.replace(tmp, arrays_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

        relative_arrays = self._relative(arrays_path)
        artifacts = {
            "rgb": relative_arrays,
            "depth": relative_arrays,
            "target_mask": relative_arrays,
            "meta": self._relative(meta_path),
        }
        updated = replace(record, artifacts=artifacts)
        _write_json_atomic(meta_path, updated.as_dict())

        self._episode_entry["observation_count"] = self._count_observations(self._episode_dir)
        self._episode_entry["last_observation_id"] = observation_id
        self._episode_entry["updated_utc"] = _utc_now()
        self._flush_manifest()
        return updated

    def write_global_map(self, belief, *, map_version: int) -> None:
        """Write the Level-2 snapshot for ``map_version`` (write-once per version).

        ``belief`` needs ``export_snapshot(output_dir)`` (returns a path or
        ``None``) and ``get_map_summary()``; ``spec`` / ``n_estimates`` are read
        when the backend exposes them.  ``summary.json`` receives a copy of the
        grid fingerprint (see the module docstring) so a resume can reject a
        snapshot taken on a different grid.  An export failure is recorded, not
        raised: a side-car memory write must never kill a scan.
        """
        version = int(map_version)
        if version < 0:
            raise ValueError(f"map_version must be >= 0, got {map_version!r}")

        map_dir = self._maps_dir / f"map_v{version:06d}"
        summary_path = map_dir / "summary.json"
        if summary_path.is_file():
            self._record_map(version, map_dir)
            self._flush_manifest()
            return

        map_dir.mkdir(parents=True, exist_ok=True)
        export_error: str | None = None
        exported: str | None = None
        try:
            exported = belief.export_snapshot(str(map_dir))
        except Exception as exc:  # noqa: BLE001 - recorded, never fatal
            export_error = f"{type(exc).__name__}: {exc}"

        live_summary = dict(belief.get_map_summary().as_dict())
        grid, counters = self._map_metadata(belief, map_dir, live_summary, version)

        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self._run_id,
            "episode_id": self._episode_id,
            "map_version": version,
            "written_utc": _utc_now(),
            "snapshot_path": self._relative_or_none(exported),
            "export_error": export_error,
            "grid": grid,
            "n_surface": counters["n_surface"],
            "n_done": counters["n_done"],
            "n_free": counters["n_free"],
            "n_estimates": counters["n_estimates"],
            "summary": live_summary,
        }
        _write_json_atomic(summary_path, payload)
        self._record_map(version, map_dir)
        self._flush_manifest()

    def write_checkpoint(self, payload: dict[str, Any]) -> None:
        """Write the Level-3 checkpoint (latest state) and append the step log."""
        if not isinstance(payload, Mapping):
            raise TypeError("checkpoint payload must be a mapping")
        data = dict(payload)
        _write_json_atomic(self._checkpoint_path, data)
        self._append_state_log(data)

        self._episode_entry["has_checkpoint"] = True
        self._episode_entry["checkpoint_updated_utc"] = _utc_now()
        if "decision_step" in data:
            self._episode_entry["decision_step"] = data["decision_step"]
        if "episode_status" in data:
            self._episode_entry["episode_status"] = data["episode_status"]
        self._episode_entry["updated_utc"] = _utc_now()
        self._flush_manifest()

    def load_latest_checkpoint(self) -> dict[str, Any] | None:
        """Return the Level-3 checkpoint, or ``None`` when absent/corrupt."""
        try:
            data = json.loads(self._checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def list_episodes(self) -> tuple[dict[str, Any], ...]:
        """Return one entry per known episode, cross-checked against disk."""
        entries: dict[str, dict[str, Any]] = {}
        for raw in self._manifest.get("episodes", []):
            episode_id = str(raw.get("episode_id", ""))
            if episode_id:
                entries[episode_id] = dict(raw)
        if self._episodes_dir.is_dir():
            for path in self._episodes_dir.iterdir():
                if path.is_dir():
                    entries.setdefault(path.name, {"episode_id": path.name, "run_id": None})

        described: list[dict[str, Any]] = []
        for episode_id in sorted(entries):
            entry = entries[episode_id]
            episode_dir = self._episodes_dir / episode_id
            entry["episode_id"] = episode_id
            entry["path"] = self._relative(episode_dir)
            entry["present"] = episode_dir.is_dir()
            entry["observation_count"] = self._count_observations(episode_dir)
            entry["has_checkpoint"] = (episode_dir / "agent_state.json").is_file()
            described.append(entry)
        return tuple(described)

    def load_episode(self, episode_id: str) -> dict[str, Any]:
        """Load Level-1 records plus the Level-2/3 state of one episode.

        Unreadable observations are skipped (see the module docstring) and
        reported under ``"skipped"`` so a resume can continue instead of
        failing on one damaged frame.
        """
        episode_id = _safe_component(episode_id, "episode_id")
        episode_dir = self._episodes_dir / episode_id
        if not episode_dir.is_dir():
            raise FileNotFoundError(f"episode {episode_id!r} is not present in the memory root")

        records: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        observations_dir = episode_dir / "observations"
        if observations_dir.is_dir():
            for observation_dir in sorted(p for p in observations_dir.iterdir() if p.is_dir()):
                meta, reason = self._read_observation_meta(observation_dir)
                if meta is None:
                    skipped.append(
                        {
                            "observation_id": observation_dir.name,
                            "path": self._relative(observation_dir),
                            "reason": reason,
                        }
                    )
                else:
                    records.append(meta)
        records.sort(key=lambda meta: (_observation_index(meta), str(meta.get("observation_id", ""))))

        return {
            "episode_id": episode_id,
            "path": self._relative(episode_dir),
            "records": records,
            "skipped": skipped,
            "record_count": len(records),
            "skipped_count": len(skipped),
            "global_map": self.load_global_map(),
            "checkpoint": self.load_latest_checkpoint(),
        }

    def load_global_map(self, *, map_version: int | None = None) -> dict[str, Any] | None:
        """Return one Level-2 snapshot (the newest written one by default)."""
        if map_version is None:
            candidates = sorted(
                (
                    path
                    for path in self._maps_dir.glob("map_v*")
                    if path.is_dir() and (path / "summary.json").is_file()
                ),
                key=_map_dir_version,
                reverse=True,
            )
        else:
            candidates = [self._maps_dir / f"map_v{int(map_version):06d}"]

        for map_dir in candidates:
            try:
                summary = json.loads((map_dir / "summary.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(summary, dict):
                continue
            files = sorted(
                path.name for path in map_dir.iterdir() if path.is_file() and path.name != "summary.json"
            )
            return {
                "map_version": int(summary.get("map_version", _map_dir_version(map_dir))),
                "path": self._relative(map_dir),
                "summary": summary,
                "grid": summary.get("grid"),
                "counters": {
                    "map_version": int(summary.get("map_version", _map_dir_version(map_dir))),
                    "n_surface": summary.get("n_surface"),
                    "n_done": summary.get("n_done"),
                    "n_free": summary.get("n_free"),
                    "n_estimates": summary.get("n_estimates"),
                },
                "files": files,
                "written_utc": summary.get("written_utc"),
                "export_error": summary.get("export_error"),
            }
        return None

    def manifest(self) -> dict[str, Any]:
        """Return the root manifest as last written by this instance."""
        return copy.deepcopy(self._manifest)

    def root(self) -> Path:
        """Absolute memory root (runtime value only; never persisted)."""
        return self._root

    # --------------------------------------------------------------- private
    def _load_manifest(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self._run_id,
            "updated_utc": _utc_now(),
            "latest_map_version": None,
            "episodes": [],
            "maps": [],
        }
        if not self._manifest_path.is_file():
            return base
        try:
            data = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._quarantine_manifest()
            return base
        if not isinstance(data, dict):
            self._quarantine_manifest()
            return base

        base["schema_version"] = str(data.get("schema_version", SCHEMA_VERSION))
        base["run_id"] = str(data.get("run_id", self._run_id))
        episodes = data.get("episodes")
        if isinstance(episodes, list):
            base["episodes"] = [dict(entry) for entry in episodes if isinstance(entry, Mapping)]
        maps = data.get("maps")
        if isinstance(maps, list):
            base["maps"] = [dict(entry) for entry in maps if isinstance(entry, Mapping)]
        latest = data.get("latest_map_version")
        if latest is not None:
            try:
                base["latest_map_version"] = int(latest)
            except (TypeError, ValueError):
                base["latest_map_version"] = None
        return base

    def _ensure_episode_entry(self) -> dict[str, Any]:
        now = _utc_now()
        for entry in self._manifest["episodes"]:
            if entry.get("episode_id") == self._episode_id:
                entry["created_utc"] = entry.get("created_utc", now)
                entry["run_id"] = entry.get("run_id", self._run_id)
                entry["path"] = self._relative(self._episode_dir)
                entry.setdefault("observation_count", self._count_observations(self._episode_dir))
                entry.setdefault("last_observation_id", None)
                entry.setdefault("has_checkpoint", self._checkpoint_path.is_file())
                return entry
        entry = {
            "episode_id": self._episode_id,
            "run_id": self._run_id,
            "path": self._relative(self._episode_dir),
            "created_utc": now,
            "updated_utc": now,
            "observation_count": self._count_observations(self._episode_dir),
            "last_observation_id": None,
            "has_checkpoint": self._checkpoint_path.is_file(),
        }
        self._manifest["episodes"].append(entry)
        return entry

    def _flush_manifest(self) -> None:
        self._manifest["run_id"] = self._run_id
        self._manifest["updated_utc"] = _utc_now()
        self._manifest["latest_map_version"] = self._latest_map_version()
        self._manifest["episodes"] = sorted(
            self._manifest["episodes"], key=lambda entry: str(entry.get("episode_id", ""))
        )
        self._manifest["maps"] = sorted(
            self._manifest["maps"], key=lambda entry: int(entry.get("map_version", -1))
        )
        _write_json_atomic(self._manifest_path, self._manifest)

    def _quarantine_manifest(self) -> None:
        """Rename an unreadable ``manifest.json`` instead of silently discarding it.

        The rebuilt index starts empty (a corrupt index must never abort a scan),
        but the original bytes stay next to it as ``manifest.corrupt.json`` so a
        later diagnosis keeps the evidence.  Repeated corruption gets a numbered
        suffix rather than overwriting the earlier file.
        """
        target = self._root / "manifest.corrupt.json"
        suffix = 0
        while target.exists():
            suffix += 1
            target = self._root / f"manifest.corrupt.{suffix}.json"
        try:
            os.replace(self._manifest_path, target)
        except OSError:
            return

    def _record_map(self, version: int, map_dir: Path) -> None:
        entry = {"map_version": version, "path": self._relative(map_dir), "written_utc": _utc_now()}
        kept = [item for item in self._manifest["maps"] if int(item.get("map_version", -1)) != version]
        kept.append(entry)
        self._manifest["maps"] = kept

    def _map_metadata(
        self,
        belief,
        map_dir: Path,
        live_summary: Mapping[str, Any],
        version: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build the grid fingerprint and the counter copy stored in ``summary.json``.

        Precedence per field: metadata written by the belief export (it describes
        the snapshot actually on disk) -> the live ``MapSummary`` -> optional
        ``belief.spec`` / ``belief.n_estimates`` attributes.
        """
        metadata = _read_snapshot_metadata(map_dir)
        spec = _first_present(metadata, ("spec",))
        if spec is None:
            spec = _as_plain(_optional_attr(belief, "spec"))

        grid = {
            "res_m": _coalesce(_first_present(metadata, ("res_m", "res")), live_summary.get("res_m")),
            "dims": _coalesce(_first_present(metadata, ("dims", "dims_xyz")), live_summary.get("dims")),
            "bounds_lo": _coalesce(
                _first_present(metadata, ("bounds_lo", "lo")), live_summary.get("bounds_lo")
            ),
            "bounds_hi": _coalesce(
                _first_present(metadata, ("bounds_hi", "hi")), live_summary.get("bounds_hi")
            ),
            "spec": spec,
        }
        counters = {
            "map_version": version,
            "n_surface": _coalesce(_first_present(metadata, ("n_surface",)), live_summary.get("n_surface")),
            "n_done": _coalesce(_first_present(metadata, ("n_done",)), live_summary.get("n_done")),
            "n_free": _coalesce(_first_present(metadata, ("n_free",)), live_summary.get("n_free")),
            "n_estimates": _coalesce(
                _first_present(metadata, ("n_estimates",)), _optional_attr(belief, "n_estimates")
            ),
        }
        return grid, counters

    def _latest_map_version(self) -> int | None:
        versions = [
            _map_dir_version(path)
            for path in self._maps_dir.glob("map_v*")
            if path.is_dir() and (path / "summary.json").is_file()
        ]
        versions = [version for version in versions if version >= 0]
        return max(versions) if versions else None

    def _append_state_log(self, payload: Mapping[str, Any]) -> None:
        lines = self._read_state_log()
        text = json.dumps(
            dict(payload),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
        if lines and _same_decision_step(lines[-1], payload):
            lines[-1] = text  # keep the terminal state of this decision step only
        else:
            lines.append(text)
        if len(lines) > LOG_MAX_LINES:
            lines = lines[-LOG_MAX_LINES:]
        _write_lines_atomic(self._state_log_path, lines)

    def _read_state_log(self) -> list[str]:
        try:
            text = self._state_log_path.read_text(encoding="utf-8")
        except OSError:
            return []
        return [line for line in text.splitlines() if line.strip()]

    def _read_observation_meta(self, observation_dir: Path) -> tuple[dict[str, Any] | None, str | None]:
        meta_path = observation_dir / "meta.json"
        try:
            text = meta_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None, "missing_meta_json"
        except OSError as exc:
            return None, f"unreadable_meta_json: {exc}"
        try:
            meta = json.loads(text)
        except ValueError as exc:
            return None, f"corrupt_meta_json: {exc}"
        if not isinstance(meta, dict):
            return None, "corrupt_meta_json: not a JSON object"

        artifacts = meta.get("artifacts")
        if not isinstance(artifacts, Mapping) or not artifacts:
            return None, "missing_artifacts"
        for name, relative in artifacts.items():
            try:
                path = self._resolve_relative(str(relative))
            except ValueError as exc:
                return None, f"bad_artifact_path: {name}: {exc}"
            if not path.is_file():
                return None, f"missing_artifact: {name} -> {relative}"
        return meta, None

    def _count_observations(self, episode_dir: Path) -> int:
        observations_dir = episode_dir / "observations"
        if not observations_dir.is_dir():
            return 0
        return sum(1 for _ in observations_dir.glob("*/meta.json"))

    def _relative(self, path: Path | str) -> str:
        """Absolute path -> root-relative POSIX string (persisted form)."""
        resolved = Path(path).resolve()
        try:
            return resolved.relative_to(self._root).as_posix()
        except ValueError:
            raise ValueError(f"path is outside the memory root: {path}") from None

    def _relative_or_none(self, path: Path | str | None) -> str | None:
        if path is None:
            return None
        candidate = Path(str(path))
        if not candidate.is_absolute():
            candidate = self._root / candidate
        try:
            return self._relative(candidate)
        except ValueError:
            return None

    def _resolve_relative(self, relative: str) -> Path:
        """Root-relative POSIX string -> absolute path, guarded against escapes."""
        candidate = Path(relative)
        if candidate.is_absolute():
            raise ValueError("absolute paths are not allowed in memory artifacts")
        resolved = (self._root / candidate).resolve()
        try:
            resolved.relative_to(self._root)
        except ValueError:
            raise ValueError(f"artifact path escapes the memory root: {relative!r}") from None
        return resolved


def _observation_index(meta: Mapping[str, Any]) -> int:
    try:
        return int(meta.get("index", -1))
    except (TypeError, ValueError):
        return -1
