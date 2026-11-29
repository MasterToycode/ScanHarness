"""Per-``map_version`` evidence sidecar for the M3-2 evidence layer.

Layout (all paths relative to the memory root, e.g. ``agent_memory``)::

    <root>/episodes/<episode_id>/evidence/
        index.json                       # manifest of written versions
        builder_state.json               # optional incremental-cache checkpoint
        map_v000001/evidence.json        # one ReconstructionEvidenceSnapshot
        map_v000007/evidence.json

One directory per accepted map version, written once and never rewritten
(``overwrite=True`` is the explicit opt-in).  The JSON is
``ReconstructionEvidenceSnapshot.as_dict()``, so it carries its own
``schema_version``; :meth:`EvidenceSidecar.write` refuses a snapshot whose
``schema_version`` is not
:data:`agent_harness.evidence.contracts.EVIDENCE_SCHEMA_VERSION`.

Rules encoded here
------------------
* **Atomic writes.** Every JSON file is written to ``<name>.tmp`` and moved into
  place with :func:`os.replace`, so a crash leaves either the old file or the
  new one -- never a half-written one.
* **Relative paths only.** The index stores paths relative to the memory root
  (POSIX separators, e.g.
  ``episodes/scan_0001/evidence/map_v000004/evidence.json``).  No absolute path
  is ever persisted; :meth:`write` returns that same relative string so a
  manifest or report can record it directly.
* **A corrupt index is quarantine-and-rebuild, never a crash.**  A malformed
  ``index.json`` is renamed to ``index.json.corrupt-<utcstamp>`` (numbered if
  that name already exists) and an empty index is returned, mirroring the M3-1
  memory manifest behaviour.  Evidence files themselves are *not* silently
  repaired: a corrupt ``evidence.json`` raises ``ValueError`` so the damage is
  visible.
* **No point clouds.** Only JSON metrics are written; nothing here allocates or
  stores per-point geometry.  Patch geometry is a centroid/count/normal triple
  inside the snapshot.

History queries tolerate patches appearing and disappearing between versions:
:meth:`EvidenceSidecar.patch_history` reports ``None`` for a version where the
patch (or the metric) was absent instead of skipping the version.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .contracts import EVIDENCE_SCHEMA_VERSION, ReconstructionEvidenceSnapshot

#: Directory name under ``<root>/episodes/<episode_id>/`` holding the evidence.
EVIDENCE_DIR_NAME = "evidence"
#: File name of one version's snapshot.
EVIDENCE_FILE_NAME = "evidence.json"
#: File name of the per-episode evidence manifest.
INDEX_FILE_NAME = "index.json"
#: File name of the optional incremental-builder checkpoint.
STATE_FILE_NAME = "builder_state.json"
#: Format tag of ``index.json`` (independent of the evidence schema).
INDEX_SCHEMA = "m3-2-evidence-index.1"

#: ``map_v`` + six decimal digits; :meth:`EvidenceSidecar.list_versions` only
#: recognises this exact width so a version always maps to exactly one directory.
_VERSION_DIR_FORMAT = "map_v{:06d}"


class EvidenceSidecar:
    """Evidence storage for one episode under a M3-1 memory root."""

    def __init__(self, root: str | Path, *, episode_id: str) -> None:
        episode = str(episode_id)
        if not episode or episode != episode.strip():
            raise ValueError("episode_id must be a non-empty string without surrounding whitespace")
        if "/" in episode or "\\" in episode or ".." in episode:
            raise ValueError(f"episode_id must be a single path component, got {episode_id!r}")
        if Path(episode).is_absolute():
            raise ValueError(f"episode_id must not be absolute, got {episode_id!r}")
        self._root = Path(root).expanduser()
        self._episode_id = episode
        self._evidence_dir = self._root / "episodes" / episode / EVIDENCE_DIR_NAME
        self._index_path = self._evidence_dir / INDEX_FILE_NAME
        self._state_path = self._evidence_dir / STATE_FILE_NAME

    # ------------------------------------------------------------ properties
    @property
    def episode_id(self) -> str:
        """Episode this sidecar belongs to."""
        return self._episode_id

    @property
    def root(self) -> Path:
        """Memory root the sidecar was created with (as given, not resolved)."""
        return self._root

    @property
    def evidence_dir(self) -> Path:
        """Directory holding every version of this episode's evidence."""
        return self._evidence_dir

    def __repr__(self) -> str:
        return f"EvidenceSidecar(episode_id={self._episode_id!r}, evidence_dir={str(self._evidence_dir)!r})"

    # ---------------------------------------------------------------- writing
    def write(self, snapshot: ReconstructionEvidenceSnapshot, *, overwrite: bool = False) -> str:
        """Write one snapshot atomically and register it in ``index.json``.

        Returns the snapshot path relative to the memory root.  Raises
        ``FileExistsError`` when the version already exists and ``overwrite`` is
        false, ``ValueError`` for a foreign schema or a mismatched episode id.
        """
        if not isinstance(snapshot, ReconstructionEvidenceSnapshot):
            raise TypeError("snapshot must be a ReconstructionEvidenceSnapshot")
        if snapshot.schema_version != EVIDENCE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported evidence schema {snapshot.schema_version!r}; "
                f"expected {EVIDENCE_SCHEMA_VERSION!r}"
            )
        version = int(snapshot.map_version)
        if version < 0:
            raise ValueError("map_version must be >= 0")
        if snapshot.episode_id and str(snapshot.episode_id) != self._episode_id:
            raise ValueError(
                f"snapshot episode_id {snapshot.episode_id!r} does not match sidecar episode "
                f"{self._episode_id!r}"
            )
        path = self._version_path(version)
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"evidence for map_version {version} already exists: {self._relative(path)}"
            )
        _atomic_write_json(path, snapshot.as_dict())
        self._register(snapshot, path)
        return self._relative(path)

    def _register(self, snapshot: ReconstructionEvidenceSnapshot, path: Path) -> None:
        """Insert/replace one version entry in the per-episode manifest."""
        index = self.index()
        version = int(snapshot.map_version)
        entry = {
            "map_version": version,
            "path": self._relative(path),
            "written_utc": _utc_now(),
            "schema_version": snapshot.schema_version,
            "observation_id": snapshot.observation_id,
            "decision_step": int(snapshot.decision_step),
            "patch_count": int(snapshot.patch_count),
        }
        entries = [item for item in index["versions"] if int(item.get("map_version", -1)) != version]
        entries.append(entry)
        entries.sort(key=lambda item: int(item["map_version"]))
        index["versions"] = entries
        index["latest_map_version"] = entries[-1]["map_version"] if entries else None
        index["updated_utc"] = _utc_now()
        _atomic_write_json(self._index_path, index)

    def index(self) -> dict:
        """Parsed ``index.json``, or the empty default structure.

        A malformed file is quarantined (never raised) and replaced by the
        default, so a scan can continue after a half-written index.
        """
        payload = self._read_index_payload()
        if payload is None:
            return self._default_index()
        try:
            return self._normalise_index(payload)
        except (TypeError, ValueError, KeyError):
            self._quarantine(self._index_path)
            return self._default_index()

    def _default_index(self) -> dict:
        return {
            "schema": INDEX_SCHEMA,
            "episode_id": self._episode_id,
            "evidence_root": self._relative(self._evidence_dir),
            "updated_utc": None,
            "latest_map_version": None,
            "versions": [],
        }

    def _normalise_index(self, payload: Mapping[str, Any]) -> dict:
        """Coerce a stored index into the canonical shape, rejecting absolutes."""
        entries: list[dict[str, Any]] = []
        for raw in payload.get("versions") or ():
            if not isinstance(raw, Mapping):
                raise ValueError("index version entries must be objects")
            version = int(raw["map_version"])
            if version < 0:
                raise ValueError("index map_version must be >= 0")
            path = str(raw.get("path", ""))
            if not path or Path(path).is_absolute() or path.startswith(("\\", "/")):
                raise ValueError("index entry path must be relative")
            entries.append(
                {
                    "map_version": version,
                    "path": path.replace("\\", "/"),
                    "written_utc": raw.get("written_utc"),
                    "schema_version": raw.get("schema_version"),
                    "observation_id": raw.get("observation_id"),
                    "decision_step": None if raw.get("decision_step") is None else int(raw["decision_step"]),
                    "patch_count": None if raw.get("patch_count") is None else int(raw["patch_count"]),
                }
            )
        entries.sort(key=lambda item: int(item["map_version"]))
        return {
            "schema": INDEX_SCHEMA,
            "episode_id": self._episode_id,
            "evidence_root": self._relative(self._evidence_dir),
            "updated_utc": payload.get("updated_utc"),
            "latest_map_version": entries[-1]["map_version"] if entries else None,
            "versions": entries,
        }

    def _read_index_payload(self) -> dict | None:
        """Read raw index JSON; quarantine and return ``None`` when unusable."""
        if not self._index_path.is_file():
            return None
        try:
            payload = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._quarantine(self._index_path)
            return None
        if not isinstance(payload, dict):
            self._quarantine(self._index_path)
            return None
        return payload

    # ---------------------------------------------------------------- reading
    def read(self, map_version: int) -> ReconstructionEvidenceSnapshot | None:
        """Load one version's snapshot, or ``None`` when it was never written."""
        version = int(map_version)
        if version < 0:
            raise ValueError("map_version must be >= 0")
        path = self._version_path(version)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"corrupt evidence file: {self._relative(path)}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError(f"corrupt evidence file (not a JSON object): {self._relative(path)}")
        snapshot = ReconstructionEvidenceSnapshot.from_dict(payload)
        if snapshot.schema_version != EVIDENCE_SCHEMA_VERSION:
            raise ValueError(
                f"{self._relative(path)} has evidence schema {snapshot.schema_version!r}; "
                f"expected {EVIDENCE_SCHEMA_VERSION!r}"
            )
        if int(snapshot.map_version) != version:
            raise ValueError(
                f"{self._relative(path)} declares map_version {snapshot.map_version} but lives in "
                f"the {version} directory"
            )
        return snapshot

    def latest(self) -> ReconstructionEvidenceSnapshot | None:
        """Newest written snapshot, or ``None`` when the episode has none."""
        versions = self.list_versions()
        return None if not versions else self.read(versions[-1])

    def list_versions(self) -> tuple[int, ...]:
        """Written map versions, ascending, from the filesystem (not the index)."""
        if not self._evidence_dir.is_dir():
            return ()
        versions: list[int] = []
        for child in self._evidence_dir.iterdir():
            if not child.is_dir():
                continue
            name = child.name
            if not name.startswith("map_v"):
                continue
            suffix = name[len("map_v"):]
            if len(suffix) != 6 or not suffix.isdigit():
                continue
            if not (child / EVIDENCE_FILE_NAME).is_file():
                continue
            versions.append(int(suffix))
        return tuple(sorted(versions))

    def patch_history(
        self,
        patch_id: str,
        family: str,
        metric: str,
    ) -> tuple[tuple[int, float | None], ...]:
        """``(map_version, value)`` for one patch metric, ascending by version.

        ``None`` marks a version where the patch existed but the metric was
        unavailable, and also a version where the patch did not exist at all
        (patches may appear after a map update and disappear if the index is
        rebuilt).  Unknown family/metric names yield ``None`` values rather than
        raising, so a caller can probe without knowing the exact key.
        """
        key = str(patch_id)
        family_name = str(family)
        metric_name = str(metric)
        history: list[tuple[int, float | None]] = []
        for version in self.list_versions():
            snapshot = self.read(version)
            value: float | None = None
            if snapshot is not None:
                patch = snapshot.patch(key)
                if patch is not None:
                    metric_value = patch.metric(family_name, metric_name)
                    if metric_value is not None and metric_value.value is not None:
                        value = float(metric_value.value)
            history.append((version, value))
        return tuple(history)

    def query_patches(self, *, status: str | None = None, limit: int = 64) -> tuple[dict, ...]:
        """Compact patch rows from the latest snapshot, sorted by ``patch_id``.

        Intended for tool/VLM consumption: ids, status and raw metric values per
        family -- no ranges, provenance or provenance-free prose.  Returns ``()``
        when nothing has been written yet or ``limit <= 0``.
        """
        snapshot = self.latest()
        if snapshot is None:
            return ()
        max_rows = int(limit)
        if max_rows <= 0:
            return ()
        wanted = None if status is None else str(status)
        rows: list[dict] = []
        for patch in snapshot.patches:
            if wanted is not None and patch.status.value != wanted:
                continue
            rows.append(
                {
                    "patch_id": patch.patch_id,
                    "status": patch.status.value,
                    "completeness": {name: value.value for name, value in patch.completeness.items()},
                    "reliability": {name: value.value for name, value in patch.reliability.items()},
                    "exploration": {name: value.value for name, value in patch.exploration.items()},
                }
            )
        rows.sort(key=lambda row: str(row["patch_id"]))
        return tuple(rows[:max_rows])

    # ---------------------------------------------------------------- state
    def save_state(self, payload: Mapping[str, Any]) -> None:
        """Atomically checkpoint JSON-serialisable builder state.

        The payload is stored verbatim (no injected timestamp), so
        :meth:`load_state` returns exactly what was saved.
        """
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        self._evidence_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self._state_path, dict(payload))

    def load_state(self) -> dict | None:
        """Load the builder checkpoint, or ``None`` when absent/corrupt."""
        if not self._state_path.is_file():
            return None
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._quarantine(self._state_path)
            return None
        if not isinstance(payload, dict):
            self._quarantine(self._state_path)
            return None
        return payload

    # ---------------------------------------------------------------- paths
    def _version_dir(self, version: int) -> Path:
        return self._evidence_dir / _VERSION_DIR_FORMAT.format(int(version))

    def _version_path(self, version: int) -> Path:
        return self._version_dir(version) / EVIDENCE_FILE_NAME

    def _relative(self, path: Path) -> str:
        """Path relative to the memory root, POSIX separators (never absolute)."""
        try:
            relative = Path(path).relative_to(self._root)
        except ValueError as exc:
            raise ValueError(f"path {path} is not inside the memory root {self._root}") from exc
        text = relative.as_posix()
        if not text or Path(text).is_absolute() or text.startswith(("\\", "/")):
            raise ValueError(f"refusing to store a non-relative path: {text!r}")
        return text

    def _quarantine(self, path: Path) -> Path | None:
        """Rename an unreadable file aside instead of deleting its bytes."""
        if not path.exists():
            return None
        stamp = _utc_stamp()
        target = path.with_name(f"{path.name}.corrupt-{stamp}")
        counter = 0
        while target.exists():
            counter += 1
            target = path.with_name(f"{path.name}.corrupt-{stamp}-{counter}")
        try:
            os.replace(path, target)
        except OSError:
            return None
        return target


# --------------------------------------------------------------------- helpers
def _utc_now() -> str:
    """UTC timestamp in ISO-8601 with a ``Z`` suffix (seconds resolution)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _utc_stamp() -> str:
    """Compact UTC stamp for quarantine file names (``20261116T173941Z``)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON through ``<name>.tmp`` + ``os.replace`` (mirrors M3-1 memory)."""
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


__all__ = [
    "EVIDENCE_DIR_NAME",
    "EVIDENCE_FILE_NAME",
    "INDEX_FILE_NAME",
    "INDEX_SCHEMA",
    "STATE_FILE_NAME",
    "EvidenceSidecar",
]
