"""Content-level integrity verification for one recorded scan session (M4-2.2A).

The validator never accepts a file merely because it exists.  For every step
index (``steps/step_NNNN/step.json``) it re-parses the artefacts that index
references, re-computes their SHA256 and walks the identifier / version /
reference chain across the whole episode.

Coverage (issue ``code`` -> what is proven):

====== ========================== ==========================================
 #     code                       check
====== ========================== ==========================================
 1     ``file_unparseable``       JSON cannot be decoded, NPZ cannot be read
 2     ``step_schema``            index lacks schema/step/ids/versions/sections
 3     ``duplicate_id``           decision/observation/execution/snapshot id reuse
 4     ``decision_ref``           decision snapshot id outside this step / missing
 5     ``observation_ref``        observation.json ids disagree with step index
 6     ``execution_ref``          execution decision id not in this step
 7     ``map_chain``              map_before != previous step's map_after
 8     ``version_monotonic``      map/env/state/evidence versions regress / skip
 9     ``rejected_attempt``       rejected attempt without validation/reason
 10    ``sha256_mismatch``        recorded hash != actual file hash
 11    ``missing_file``           referenced file does not exist
 12    ``orphan_file``            file present but not referenced (warning)
 13    ``partial_write``          leftover ``*.tmp-partial`` file
 14    ``map_store``              ``EpisodeMapStore.verify()`` reported damage
 15    ``episode_mismatch``       step index episode id != validator episode
====== ========================== ==========================================

Additional codes emitted by this implementation (documented deviations):

- ``empty_session`` (error): no ``steps/step_*`` directory at all.
- ``missing_hash`` (warning): ``require_hashes=True`` but a reference carries
  no SHA256; the session is still considered complete.
- ``path_not_relative`` (warning): a reference uses an absolute path.
- ``report_write_failed`` (error): the report JSON could not be written.

Status rules (``COMPLETE`` requires zero errors; an ``orphan_file`` warning also
downgrades to ``INCOMPLETE`` per the task contract):

    CORRUPTED  -> any error of {file_unparseable, sha256_mismatch, map_store}
    INCOMPLETE -> any error, or an orphan_file warning
    COMPLETE   -> zero errors

Tolerances (needed because the recorder and the validator are separate
modules): the step index may keep its file list under ``sections``, ``files``
or ``artifacts``; every nested mapping that exposes ``path``/``file``/
``relpath`` (plus optional ``sha256``/``bytes``) is treated as a reference, and
a mapping key that itself looks like a file path is accepted too.  Paths are
resolved against the step directory first, then against the session root.
Attempt directories are discovered by scanning ``decisions/*/`` rather than
assuming the ``attempt_NN`` name, so rejected attempts stay visible.

Two content-level details follow from how the real recorder writes data.  The
``map_chain`` check compares the NPZ array content (names, dtypes, shapes and
bytes), not the raw file hashes, because identical arrays serialised twice are
not byte-identical.  ``versions["map"]`` in ``step.json`` holds only the
post-fusion version, so ``reconstruction.json``'s ``map_version_before`` /
``map_version_after`` complete the pair; a disagreement between the two files is
itself reported as ``version_monotonic``.

The validator is read-only with respect to the recorded artefacts; the only
write is ``<root>/session_integrity_report.json`` (atomic, relative paths).
``root`` is ``session.session_dir`` when a
:class:`agent_harness.world.session.ScanSession` is injected.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .atomic import find_partial_writes, read_npz_checked, sha256_file, write_json_atomic
from .schema import (
    CLOUDS_NPZ,
    DECISION_DIR,
    ENV_JSON,
    ENV_NPZ,
    EXECUTION_JSON,
    MAP_AFTER_NPZ,
    MAP_BEFORE_NPZ,
    MAP_DELTA_NPZ,
    OBSERVATION_JSON,
    OBSERVATION_NPZ,
    PLAN_JSON,
    RECON_JSON,
    ROBOT_JSON,
    STEP_INDEX_FILE,
    STEP_RECORD_SCHEMA_VERSION,
)

INTEGRITY_SCHEMA_VERSION = "m4-2.2a.integrity.1"
REPORT_FILE = "session_integrity_report.json"

STATUS_COMPLETE = "COMPLETE"
STATUS_INCOMPLETE = "INCOMPLETE"
STATUS_CORRUPTED = "CORRUPTED"
STATUSES = (STATUS_COMPLETE, STATUS_INCOMPLETE, STATUS_CORRUPTED)
SEVERITIES = ("error", "warning")

FILE_UNPARSEABLE = "file_unparseable"
STEP_SCHEMA = "step_schema"
DUPLICATE_ID = "duplicate_id"
DECISION_REF = "decision_ref"
OBSERVATION_REF = "observation_ref"
EXECUTION_REF = "execution_ref"
MAP_CHAIN = "map_chain"
VERSION_MONOTONIC = "version_monotonic"
REJECTED_ATTEMPT = "rejected_attempt"
SHA256_MISMATCH = "sha256_mismatch"
MISSING_FILE = "missing_file"
ORPHAN_FILE = "orphan_file"
PARTIAL_WRITE = "partial_write"
MAP_STORE = "map_store"
EPISODE_MISMATCH = "episode_mismatch"
# -- documented additions -------------------------------------------------
EMPTY_SESSION = "empty_session"
MISSING_HASH = "missing_hash"
PATH_NOT_RELATIVE = "path_not_relative"
REPORT_WRITE_FAILED = "report_write_failed"

CORRUPTED_CODES = frozenset({FILE_UNPARSEABLE, SHA256_MISMATCH, MAP_STORE})
_DOWNGRADE_WARNING_CODES = frozenset({ORPHAN_FILE})

_FILE_SUFFIXES = (
    ".json",
    ".npz",
    ".npy",
    ".png",
    ".jpg",
    ".jpeg",
    ".txt",
    ".csv",
    ".ply",
    ".bin",
)

#: Files the recorder owns by layout; they never count as orphans even when a
#: particular step index happens to omit them from its ``sections`` block.
_CANONICAL_FILES = frozenset(
    {
        OBSERVATION_NPZ,
        OBSERVATION_JSON,
        ROBOT_JSON,
        MAP_BEFORE_NPZ,
        MAP_AFTER_NPZ,
        MAP_DELTA_NPZ,
        CLOUDS_NPZ,
        RECON_JSON,
        ENV_NPZ,
        ENV_JSON,
        PLAN_JSON,
        EXECUTION_JSON,
    }
)

_VERSION_KINDS = ("map", "env", "state", "evidence")

_ID_ALIASES: dict[str, tuple[str, ...]] = {
    "snapshot": ("snapshot", "snapshot_id", "snapshots", "snapshot_ids"),
    "observations": ("observations", "observation_ids", "observation"),
    "decision_ids": ("decision_ids", "decisions", "decision"),
    "executions": ("executions", "execution_ids", "execution"),
    "frame": ("frame", "frame_id", "frame_ids"),
}


# ---------------------------------------------------------------------------
# public data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntegrityIssue:
    """One finding; ``severity`` is deliberately restricted to two values."""

    code: str
    severity: str
    message: str
    path: str | None = None
    step: int | None = None

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "path": self.path,
            "step": self.step,
        }


@dataclass
class IntegrityReport:
    """Outcome of one ``validate()`` call.

    ``issues_by_code`` maps a code to the *list* of its issues so callers can
    inspect individual messages; ``counts['by_code']`` holds the same numbers.
    """

    episode_id: str
    status: str
    checked_files: int = 0
    issues: list[IntegrityIssue] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)
    generated_utc: str = ""
    schema_version: str = INTEGRITY_SCHEMA_VERSION
    report_path: str | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")

    @property
    def ok(self) -> bool:
        return self.status == STATUS_COMPLETE

    @property
    def errors(self) -> list[IntegrityIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[IntegrityIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def issues_by_code(self) -> dict[str, list[IntegrityIssue]]:
        grouped: dict[str, list[IntegrityIssue]] = {}
        for issue in self.issues:
            grouped.setdefault(issue.code, []).append(issue)
        return grouped

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "status": self.status,
            "checked_files": self.checked_files,
            "counts": dict(self.counts),
            "generated_utc": self.generated_utc,
            "report_path": self.report_path,
            "issues": [issue.as_dict() for issue in self.issues],
        }


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FileRef:
    path: str
    sha256: str | None = None
    bytes: int | None = None


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _looks_like_file(text: Any) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    lowered = text.strip().lower()
    return any(lowered.endswith(suffix) for suffix in _FILE_SUFFIXES)


def _is_sha256(text: Any) -> bool:
    if not isinstance(text, str) or len(text) != 64:
        return False
    try:
        int(text, 16)
    except ValueError:
        return False
    return True


def _hash_of(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key in ("sha256", "hash", "digest", "content_hash"):
            candidate = value.get(key)
            if _is_sha256(candidate):
                return candidate
        return None
    if _is_sha256(value):
        return value
    return None


def _size_of(value: Any) -> int | None:
    if isinstance(value, Mapping):
        for key in ("bytes", "n_bytes", "size_bytes"):
            candidate = value.get(key)
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                return candidate
    return None


def _collect_file_refs(node: Any, out: list[_FileRef]) -> None:
    """Recursively pull file references out of a loosely specified JSON block."""

    if isinstance(node, Mapping):
        direct = None
        for key in ("path", "file", "relpath", "relative_path"):
            candidate = node.get(key)
            if _looks_like_file(candidate):
                direct = candidate
                break
        if direct is not None:
            out.append(_FileRef(path=direct, sha256=_hash_of(node), bytes=_size_of(node)))
            return
        for key, value in node.items():
            if _looks_like_file(key):
                out.append(_FileRef(path=key, sha256=_hash_of(value), bytes=_size_of(value)))
                continue
            _collect_file_refs(value, out)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _collect_file_refs(item, out)
    elif _looks_like_file(node):
        out.append(_FileRef(path=node))


def _dedupe_refs(refs: list[_FileRef]) -> list[_FileRef]:
    merged: dict[str, _FileRef] = {}
    for ref in refs:
        previous = merged.get(ref.path)
        if previous is None:
            merged[ref.path] = ref
        elif previous.sha256 is None and ref.sha256 is not None:
            merged[ref.path] = ref
    return list(merged.values())


def _step_number(value: Any = None, name: Any = None) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    if name is not None:
        digits = "".join(ch for ch in str(name) if ch.isdigit())
        if digits:
            return int(digits)
    return None


def _as_id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Mapping):
        for key in (
            "id",
            "value",
            "snapshot_id",
            "decision_id",
            "observation_id",
            "execution_id",
            "frame_id",
        ):
            found = value.get(key)
            if isinstance(found, str) and found.strip():
                return [found]
        for key in ("ids", "items", "values"):
            if key in value:
                return _as_id_list(value[key])
        return []
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for item in value:
            result.extend(_as_id_list(item))
        return result
    return []


def _normalize_ids(data: Mapping[str, Any]) -> dict[str, Any]:
    raw = data.get("ids")
    block: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    normalized: dict[str, Any] = {}
    for canonical, aliases in _ID_ALIASES.items():
        value: Any = None
        for alias in aliases:
            if alias in block:
                value = block[alias]
                break
        values = _as_id_list(value)
        if canonical == "frame":
            normalized[canonical] = values[0] if values else None
        else:
            normalized[canonical] = values
    return normalized


def _lookup_str(payload: Any, keys: tuple[str, ...], *, depth: int = 0) -> str | None:
    if not isinstance(payload, Mapping) or depth > 3:
        return None
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for container in ("decision", "execution", "ids", "meta", "attempt"):
        nested = payload.get(container)
        if isinstance(nested, Mapping):
            found = _lookup_str(nested, keys, depth=depth + 1)
            if found:
                return found
    return None


def _decision_snapshot_id(decision: Any) -> str | None:
    if not isinstance(decision, Mapping):
        return None
    based_on = decision.get("based_on")
    if isinstance(based_on, Mapping):
        found = _lookup_str(based_on, ("snapshot_id",))
        if found:
            return found
    if isinstance(based_on, str) and based_on.strip():
        return based_on.strip()
    return _lookup_str(decision, ("snapshot_id",))


def _decision_is_rejected(decision: Any, *, depth: int = 0) -> bool:
    if not isinstance(decision, Mapping) or depth > 2:
        return False
    if decision.get("rejected") is True:
        return True
    status = decision.get("status")
    if isinstance(status, str) and status.strip().lower() in {"rejected", "discarded", "refused"}:
        return True
    nested = decision.get("decision")
    if isinstance(nested, Mapping):
        return _decision_is_rejected(nested, depth=depth + 1)
    return False


def _validation_ok(validation: Any) -> bool | None:
    if not isinstance(validation, Mapping):
        return None
    for key in ("ok", "valid", "passed"):
        value = validation.get(key)
        if isinstance(value, bool):
            return value
    nested = validation.get("validation")
    if isinstance(nested, Mapping):
        return _validation_ok(nested)
    return None


def _rejected_reason(*payloads: Any) -> str | None:
    keys = (
        "rejected_reason",
        "rejection_reason",
        "reject_reason",
        "reason",
    )
    for payload in payloads:
        if not isinstance(payload, Mapping):
            continue
        found = _lookup_str(payload, keys)
        if found:
            return found
    return None


def _as_number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _first_number(
    mapping: Mapping[str, Any], keys: tuple[str, ...], suffix: str | None = None
) -> int | None:
    for key in keys:
        number = _as_number(mapping.get(key))
        if number is not None:
            return number
    if suffix:
        for key, value in mapping.items():
            if isinstance(key, str) and key.endswith(suffix):
                number = _as_number(value)
                if number is not None:
                    return number
    return None


def _version_pair(entry: Any) -> tuple[int | None, int | None]:
    """Return ``(before, after)`` for one ``versions`` entry.

    Accepted shapes: plain integer (``after``), ``{"before": 2, "after": 3}``,
    ``{"map_before": 2, "map_after": 3}`` or a full ``VersionPair`` dump.
    """

    number = _as_number(entry)
    if number is not None:
        return None, number
    if isinstance(entry, Mapping):
        before = _first_number(entry, ("before", "from", "parent", "previous"), suffix="_before")
        after = _first_number(
            entry,
            ("after", "to", "new", "version", "current", "value"),
            suffix="_after",
        )
        if after is None and before is not None:
            after = before
        return before, after
    return None, None


def _is_accepted(data: Mapping[str, Any]) -> bool:
    status = data.get("status")
    if not isinstance(status, str):
        return True
    lowered = status.strip().lower()
    if any(token in lowered for token in ("reject", "skip", "fail", "abort", "cancel", "discard")):
        return False
    return True


def _step_relative_text(ref_text: str, step_dir: Path) -> str:
    text = str(ref_text).replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    prefix = f"steps/{step_dir.name}/"
    if text.startswith(prefix):
        return text[len(prefix) :]
    marker = f"/steps/{step_dir.name}/"
    if marker in text:
        return text.split(marker, 1)[1]
    if text.startswith(step_dir.name + "/"):
        return text[len(step_dir.name) + 1 :]
    return text


# ---------------------------------------------------------------------------
# internal checker
# ---------------------------------------------------------------------------


class _Checker:
    def __init__(
        self,
        root: Path,
        episode_id: str,
        *,
        require_hashes: bool,
        map_store: Any,
    ) -> None:
        self.root = Path(root)
        self.episode_id = episode_id
        self.require_hashes = require_hashes
        self.map_store = map_store
        self.issues: list[IntegrityIssue] = []
        self.checked: set[str] = set()
        self.steps = 0
        self.generated_utc = _utc_now()
        self._issue_keys: set[tuple[Any, ...]] = set()
        self._sha_cache: dict[str, str | None] = {}
        self._json_cache: dict[str, Any] = {}
        self._npz_cache: dict[str, bool] = {}
        self._npz_digest_cache: dict[str, str | None] = {}

    # -- bookkeeping ---------------------------------------------------
    def add(
        self,
        code: str,
        severity: str,
        message: str,
        *,
        path: str | None = None,
        step: int | None = None,
    ) -> None:
        key = (code, severity, path, step, message)
        if key in self._issue_keys:
            return
        self._issue_keys.add(key)
        self.issues.append(
            IntegrityIssue(code=code, severity=severity, message=message, path=path, step=step)
        )

    def rel(self, path: Any) -> str:
        candidate = Path(path)
        try:
            return candidate.resolve().relative_to(self.root.resolve()).as_posix()
        except (ValueError, OSError):
            return f"<external>/{candidate.name}"

    def mark_checked(self, rel_path: str) -> None:
        self.checked.add(rel_path)

    def _key(self, path: Any) -> str:
        try:
            return str(Path(path).resolve())
        except OSError:  # pragma: no cover - Windows path oddities
            return str(path)

    # -- content access -------------------------------------------------
    def read_json(self, path: Any, *, step: int | None = None) -> Any:
        key = self._key(path)
        if key in self._json_cache:
            return self._json_cache[key]
        self.mark_checked(self.rel(path))
        payload: Any = None
        try:
            text = Path(path).read_text(encoding="utf-8")
            payload = json.loads(text)
        except FileNotFoundError:
            payload = None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.add(
                FILE_UNPARSEABLE,
                "error",
                f"JSON unreadable: {exc}",
                path=self.rel(path),
                step=step,
            )
            payload = None
        self._json_cache[key] = payload
        return payload

    def check_npz(self, path: Any, *, step: int | None = None) -> bool:
        key = self._key(path)
        if key in self._npz_cache:
            return self._npz_cache[key]
        self.mark_checked(self.rel(path))
        ok = True
        try:
            read_npz_checked(path)
        except FileNotFoundError:
            ok = False
        except (ValueError, OSError) as exc:
            ok = False
            self.add(
                FILE_UNPARSEABLE,
                "error",
                f"NPZ unreadable: {exc}",
                path=self.rel(path),
                step=step,
            )
        self._npz_cache[key] = ok
        return ok

    def check_npy(self, path: Any, *, step: int | None = None) -> bool:
        import numpy as np

        self.mark_checked(self.rel(path))
        try:
            np.load(path, allow_pickle=False)
        except FileNotFoundError:
            return False
        except Exception as exc:  # noqa: BLE001 - any NumPy failure means damage
            self.add(
                FILE_UNPARSEABLE,
                "error",
                f"NPY unreadable: {exc}",
                path=self.rel(path),
                step=step,
            )
            return False
        return True

    def file_hash(self, path: Any) -> str | None:
        key = self._key(path)
        if key in self._sha_cache:
            return self._sha_cache[key]
        self.mark_checked(self.rel(path))
        try:
            digest: str | None = sha256_file(path)
        except OSError:
            digest = None
        self._sha_cache[key] = digest
        return digest

    def npz_digest(self, path: Any) -> str | None:
        """Content digest of an NPZ (array names, dtypes, shapes and bytes).

        Two NPZs written from identical arrays are not byte-identical (the zip
        container stamps the write time), so the map chain is compared at the
        array-content level rather than by raw file hash.
        """

        key = self._key(path)
        if key in self._npz_digest_cache:
            return self._npz_digest_cache[key]
        self.mark_checked(self.rel(path))
        digest: str | None = None
        try:
            arrays = read_npz_checked(path)
        except FileNotFoundError:
            arrays = None
        except (ValueError, OSError):
            arrays = None
        if arrays is not None:
            hasher = hashlib.sha256()
            for name in sorted(arrays):
                array = arrays[name]
                hasher.update(str(name).encode("utf-8"))
                hasher.update(b"\0")
                hasher.update(str(array.dtype).encode("ascii"))
                hasher.update(str(array.shape).encode("ascii"))
                hasher.update(np.ascontiguousarray(array).tobytes())
            digest = hasher.hexdigest()
        self._npz_digest_cache[key] = digest
        return digest

    # -- path resolution ------------------------------------------------
    def _candidates(self, step_dir: Path, ref_text: str) -> list[Path]:
        text = str(ref_text).replace("\\", "/")
        candidate = Path(text)
        if candidate.is_absolute():
            return [candidate]
        if text.startswith("steps/"):
            return [self.root / candidate, step_dir / candidate]
        return [step_dir / candidate, self.root / candidate]

    def resolve(self, step_dir: Path, ref_text: str) -> tuple[Path | None, str]:
        candidates = self._candidates(step_dir, ref_text)
        for candidate in candidates:
            if candidate.is_file():
                return candidate, self.rel(candidate)
        return None, self.rel(candidates[0])

    def _hash_if_file(self, path: Path) -> str | None:
        return self.file_hash(path) if path.is_file() else None

    def _snapshots_dir(self) -> Path | None:
        snapshots = self.root / "snapshots"
        return snapshots if snapshots.is_dir() else None

    # -- step index handling -------------------------------------------
    def check_steps(self, entries: list[tuple[Path, Mapping[str, Any]]]) -> None:
        self.steps = len(entries)
        sightings: dict[str, list[tuple[str, int]]] = {
            "snapshot": [],
            "observations": [],
            "decision_ids": [],
            "executions": [],
        }
        prev_after_hash: str | None = None
        prev_versions: dict[str, int] = {}

        for step_dir, data in entries:
            step_no = _step_number(data.get("step"), step_dir.name)
            step_number = step_no if step_no is not None else 0
            self.check_step_schema(step_dir, data, step_number)
            self.check_episode(data, step_number)

            ids = _normalize_ids(data)
            for kind, values in ids.items():
                if kind == "frame":
                    continue
                for value in values:
                    sightings[kind].append((value, step_number))

            refs = _dedupe_refs(self.collect_refs(data))
            self.check_file_refs(step_dir, refs, step_number)

            self.check_observation_ref(step_dir, ids, step_number)
            self.check_decision_attempts(step_dir, ids, step_number)
            self.check_execution_ref(step_dir, ids, step_number)

            before_hash = self.npz_digest(step_dir / MAP_BEFORE_NPZ)
            after_hash = self.npz_digest(step_dir / MAP_AFTER_NPZ)
            if (
                prev_after_hash is not None
                and before_hash is not None
                and before_hash != prev_after_hash
            ):
                self.add(
                    MAP_CHAIN,
                    "error",
                    "map_before content differs from the previous step's map_after",
                    path=self.rel(step_dir / MAP_BEFORE_NPZ),
                    step=step_number,
                )
            if after_hash is not None:
                prev_after_hash = after_hash

            self.check_versions(
                step_dir,
                data,
                step_number,
                prev_versions,
                accepted=_is_accepted(data),
                map_after_exists=(step_dir / MAP_AFTER_NPZ).is_file(),
            )
            self.check_orphans(step_dir, refs, step_number)

        self.check_duplicates(sightings)

    def collect_refs(self, data: Mapping[str, Any]) -> list[_FileRef]:
        refs: list[_FileRef] = []
        for key in ("sections", "files", "artifacts"):
            if key in data:
                _collect_file_refs(data[key], refs)
        return refs

    def check_step_schema(self, step_dir: Path, data: Mapping[str, Any], step_no: int) -> None:
        problems: list[str] = []
        schema = data.get("schema_version")
        if not isinstance(schema, str) or not schema.strip():
            schema = data.get("schema")
        if not isinstance(schema, str) or not schema.strip():
            problems.append("schema_version")
        elif schema != STEP_RECORD_SCHEMA_VERSION:
            self.add(
                STEP_SCHEMA,
                "warning",
                f"step index schema_version {schema!r} != {STEP_RECORD_SCHEMA_VERSION!r}",
                path=self.rel(step_dir / STEP_INDEX_FILE),
                step=step_no,
            )
        if _step_number(data.get("step")) is None:
            problems.append("step")
        if not isinstance(data.get("ids"), Mapping):
            problems.append("ids")
        if not isinstance(data.get("versions"), Mapping):
            problems.append("versions")
        sections = data.get("sections")
        if not isinstance(sections, (Mapping, list, tuple)):
            problems.append("sections")
        if problems:
            self.add(
                STEP_SCHEMA,
                "error",
                "step index is missing or has invalid keys: " + ", ".join(problems),
                path=self.rel(step_dir / STEP_INDEX_FILE),
                step=step_no,
            )
        name_step = _step_number(name=step_dir.name)
        index_step = _step_number(data.get("step"))
        if name_step is not None and index_step is not None and name_step != index_step:
            self.add(
                STEP_SCHEMA,
                "error",
                f"step directory {step_dir.name!r} disagrees with step index number {index_step}",
                path=self.rel(step_dir / STEP_INDEX_FILE),
                step=step_no,
            )

    def check_episode(self, data: Mapping[str, Any], step_no: int) -> None:
        episode = data.get("episode_id")
        if not isinstance(episode, str) or not episode.strip():
            self.add(
                EPISODE_MISMATCH,
                "error",
                "step index carries no episode_id",
                step=step_no,
            )
            return
        if episode != self.episode_id:
            self.add(
                EPISODE_MISMATCH,
                "error",
                f"step episode_id {episode!r} != validator episode {self.episode_id!r}",
                step=step_no,
            )

    def check_file_refs(
        self, step_dir: Path, refs: list[_FileRef], step_no: int
    ) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for ref in refs:
            if not isinstance(ref.path, str) or not ref.path.strip():
                continue
            resolved, report_path = self.resolve(step_dir, ref.path)
            step_relative = _step_relative_text(ref.path, step_dir)
            if resolved is None:
                self.add(
                    MISSING_FILE,
                    "error",
                    "referenced file is missing",
                    path=report_path,
                    step=step_no,
                )
                continue
            if Path(ref.path).is_absolute():
                self.add(
                    PATH_NOT_RELATIVE,
                    "warning",
                    "referenced path is absolute; session artefacts must stay relative",
                    path=report_path,
                    step=step_no,
                )
            actual = self.file_hash(resolved)
            if actual is None:
                self.add(
                    MISSING_FILE,
                    "error",
                    "referenced file became unreadable",
                    path=report_path,
                    step=step_no,
                )
                continue
            if ref.sha256 is not None:
                if actual != ref.sha256:
                    self.add(
                        SHA256_MISMATCH,
                        "error",
                        f"recorded sha256 {ref.sha256[:12]}... != actual {actual[:12]}...",
                        path=report_path,
                        step=step_no,
                    )
            elif self.require_hashes:
                self.add(
                    MISSING_HASH,
                    "warning",
                    "referenced file has no recorded sha256",
                    path=report_path,
                    step=step_no,
                )
            hashes.setdefault(step_relative, actual)
            suffix = resolved.suffix.lower()
            if suffix == ".json":
                self.read_json(resolved, step=step_no)
            elif suffix == ".npz":
                self.check_npz(resolved, step=step_no)
            elif suffix == ".npy":
                self.check_npy(resolved, step=step_no)
        return hashes

    def check_observation_ref(
        self, step_dir: Path, ids: Mapping[str, Any], step_no: int
    ) -> None:
        path = step_dir / OBSERVATION_JSON
        if not path.is_file():
            return
        payload = self.read_json(path, step=step_no)
        if not isinstance(payload, Mapping):
            return
        observation_id = _lookup_str(payload, ("observation_id",))
        frame_id = _lookup_str(payload, ("frame_id",))
        known_observations = list(ids.get("observations") or ())
        if observation_id and known_observations and observation_id not in known_observations:
            self.add(
                OBSERVATION_REF,
                "error",
                f"observation.json observation_id {observation_id!r} not listed in step index",
                path=self.rel(path),
                step=step_no,
            )
        expected_frame = ids.get("frame")
        if frame_id and expected_frame and frame_id != expected_frame:
            self.add(
                OBSERVATION_REF,
                "error",
                f"observation.json frame_id {frame_id!r} != step frame_id {expected_frame!r}",
                path=self.rel(path),
                step=step_no,
            )

    def check_decision_attempts(
        self, step_dir: Path, ids: Mapping[str, Any], step_no: int
    ) -> None:
        decisions_dir = step_dir / DECISION_DIR
        if not decisions_dir.is_dir():
            return
        snapshot_ids = set(ids.get("snapshot") or ())
        snapshots_dir = self._snapshots_dir()
        for attempt in sorted(path for path in decisions_dir.iterdir() if path.is_dir()):
            base_rel = self.rel(attempt)
            decision_path = attempt / "decision.json"
            decision: Any = None
            if decision_path.is_file():
                decision = self.read_json(decision_path, step=step_no)
            else:
                self.add(
                    MISSING_FILE,
                    "error",
                    "attempt directory has no decision.json",
                    path=f"{base_rel}/decision.json",
                    step=step_no,
                )
            validation_path = attempt / "validation.json"
            validation: Any = None
            if validation_path.is_file():
                validation = self.read_json(validation_path, step=step_no)

            rejected = (
                "reject" in attempt.name.lower()
                or _validation_ok(validation) is False
                or _decision_is_rejected(decision)
            )
            if rejected:
                if validation is None:
                    self.add(
                        REJECTED_ATTEMPT,
                        "error",
                        "rejected attempt has no validation.json",
                        path=f"{base_rel}/validation.json",
                        step=step_no,
                    )
                elif not _rejected_reason(validation, decision):
                    self.add(
                        REJECTED_ATTEMPT,
                        "error",
                        "rejected attempt records no rejected_reason",
                        path=f"{base_rel}/validation.json",
                        step=step_no,
                    )

            if decision is None:
                continue
            snapshot_id = _decision_snapshot_id(decision)
            if snapshot_id and snapshot_ids and snapshot_id not in snapshot_ids:
                self.add(
                    DECISION_REF,
                    "error",
                    f"decision snapshot_id {snapshot_id!r} is not among this step's snapshots",
                    path=f"{base_rel}/decision.json",
                    step=step_no,
                )
            if snapshot_id and snapshots_dir is not None:
                if not (snapshots_dir / f"{snapshot_id}.json").is_file():
                    self.add(
                        DECISION_REF,
                        "error",
                        f"snapshot file {snapshot_id}.json is missing from snapshots/",
                        path=f"{base_rel}/decision.json",
                        step=step_no,
                    )

    def check_execution_ref(self, step_dir: Path, ids: Mapping[str, Any], step_no: int) -> None:
        path = step_dir / EXECUTION_JSON
        if not path.is_file():
            return
        payload = self.read_json(path, step=step_no)
        decision_id = _lookup_str(payload, ("decision_id",))
        known = set(ids.get("decision_ids") or ())
        if decision_id and known and decision_id not in known:
            self.add(
                EXECUTION_REF,
                "error",
                f"execution decision_id {decision_id!r} not listed in step index",
                path=self.rel(path),
                step=step_no,
            )

    def _reconstruction_versions(self, step_dir: Path) -> tuple[int | None, int | None]:
        """Read ``map_version_before/after`` from ``reconstruction.json``."""

        path = step_dir / RECON_JSON
        if not path.is_file():
            return None, None
        payload = self.read_json(path)
        if not isinstance(payload, Mapping):
            return None, None
        return (
            _as_number(payload.get("map_version_before")),
            _as_number(payload.get("map_version_after")),
        )

    def _resolve_map_versions(
        self,
        step_dir: Path,
        entry: Any,
        before: int | None,
        after: int | None,
        step_no: int,
    ) -> tuple[int | None, int | None]:
        """Complete a ``versions["map"]`` entry with ``reconstruction.json`` values.

        ``step_recorder`` stores only the post-fusion version in ``step.json``; the
        before version lives in ``reconstruction.json``. Both are content-level
        sources, so a disagreement between them is itself a finding.
        """

        recon_before, recon_after = self._reconstruction_versions(step_dir)
        scalar = _as_number(entry)
        if scalar is not None:
            if recon_after is not None and scalar != recon_after:
                self.add(
                    VERSION_MONOTONIC,
                    "error",
                    "step index map version "
                    f"{scalar} disagrees with reconstruction.json map_version_after {recon_after}",
                    path=self.rel(step_dir / RECON_JSON),
                    step=step_no,
                )
            after = scalar if recon_after is None else recon_after
        else:
            if after is None:
                after = recon_after
            elif recon_after is not None and after != recon_after:
                self.add(
                    VERSION_MONOTONIC,
                    "error",
                    f"map version after={after} disagrees with "
                    f"reconstruction.json map_version_after {recon_after}",
                    path=self.rel(step_dir / RECON_JSON),
                    step=step_no,
                )
        if before is None:
            before = recon_before
        elif recon_before is not None and before != recon_before:
            self.add(
                VERSION_MONOTONIC,
                "error",
                f"map version before={before} disagrees with "
                f"reconstruction.json map_version_before {recon_before}",
                path=self.rel(step_dir / RECON_JSON),
                step=step_no,
            )
        return before, after

    def check_versions(
        self,
        step_dir: Path,
        data: Mapping[str, Any],
        step_no: int,
        prev: dict[str, int],
        *,
        accepted: bool,
        map_after_exists: bool,
    ) -> None:
        versions = data.get("versions")
        if not isinstance(versions, Mapping):
            return
        for kind in _VERSION_KINDS:
            entry = versions.get(kind)
            if entry is None:
                if kind != "map":
                    continue
                before, after = self._resolve_map_versions(
                    step_dir, entry, None, None, step_no
                )
            else:
                before, after = _version_pair(entry)
                if kind == "map":
                    before, after = self._resolve_map_versions(
                        step_dir, entry, before, after, step_no
                    )
            if kind == "map" and accepted and before is not None and after is not None:
                if after == before and map_after_exists:
                    self.add(
                        VERSION_MONOTONIC,
                        "error",
                        "accepted step kept the same map version although map_after.npz exists",
                        step=step_no,
                    )
                elif after != before and after != before + 1:
                    self.add(
                        VERSION_MONOTONIC,
                        "error",
                        f"map version after={after} is not before+1 ({before}+1)",
                        step=step_no,
                    )
            current = after if after is not None else before
            if current is None:
                continue
            previous = prev.get(kind)
            if previous is not None and current < previous:
                self.add(
                    VERSION_MONOTONIC,
                    "error",
                    f"{kind} version regressed {previous} -> {current}",
                    step=step_no,
                )
            prev[kind] = current if previous is None else max(previous, current)

    def check_duplicates(self, sightings: Mapping[str, list[tuple[str, int]]]) -> None:
        for kind, values in sightings.items():
            seen: dict[str, int] = {}
            for value, step_no in values:
                if value in seen:
                    if seen[value] != step_no:
                        message = (
                            f"duplicate {kind} id {value!r} across steps "
                            f"{seen[value]} and {step_no}"
                        )
                    else:
                        message = f"duplicate {kind} id {value!r} within step {step_no}"
                    self.add(DUPLICATE_ID, "error", message, step=step_no)
                else:
                    seen[value] = step_no

    def check_orphans(self, step_dir: Path, refs: list[_FileRef], step_no: int) -> None:
        referenced = {
            _step_relative_text(ref.path, step_dir).lstrip("./")
            for ref in refs
            if isinstance(ref.path, str)
        }
        for path in sorted(step_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(step_dir).as_posix()
            if relative == STEP_INDEX_FILE:
                continue
            if relative in referenced or relative in _CANONICAL_FILES:
                continue
            parts = relative.split("/")
            if len(parts) >= 3 and parts[0] == DECISION_DIR and parts[1].startswith("attempt"):
                continue
            self.add(
                ORPHAN_FILE,
                "warning",
                "file exists but is not referenced by step.json",
                path=self.rel(path),
                step=step_no,
            )

    # -- session-wide checks -------------------------------------------
    def check_partial_writes(self) -> None:
        for relative in find_partial_writes(self.root):
            self.add(
                PARTIAL_WRITE,
                "error",
                "leftover temporary file from an interrupted atomic write",
                path=relative,
            )

    def _open_auto_map_store(self) -> Any:
        if not (self.root / "maps").exists():
            return None
        try:
            from .map_store import EpisodeMapStore
        except Exception as exc:  # noqa: BLE001 - module may not exist yet
            self.add(
                MAP_STORE,
                "warning",
                f"maps/ exists but map_store cannot be imported: {exc}",
                path="maps",
            )
            return None
        try:
            return EpisodeMapStore(self.root, self.episode_id)
        except Exception as exc:  # noqa: BLE001 - corrupt index must be visible
            self.add(
                MAP_STORE,
                "error",
                f"episode map store cannot be opened: {exc}",
                path="maps",
            )
            return None

    def check_map_store(self) -> None:
        store = self.map_store
        if store is None:
            store = self._open_auto_map_store()
            if store is None:
                return
        try:
            problems = list(store.verify())
        except Exception as exc:  # noqa: BLE001 - a raising verify is damage too
            self.add(
                MAP_STORE,
                "error",
                f"map store verification raised: {exc}",
                path="maps",
            )
            return
        if problems:
            preview = "; ".join(str(problem) for problem in problems[:5])
            more = "" if len(problems) <= 5 else f" (+{len(problems) - 5} more)"
            self.add(
                MAP_STORE,
                "error",
                f"map store reported {len(problems)} problem(s): {preview}{more}",
                path="maps",
            )

    # -- report ---------------------------------------------------------
    def build_report(self) -> IntegrityReport:
        errors = [issue for issue in self.issues if issue.severity == "error"]
        warnings = [issue for issue in self.issues if issue.severity == "warning"]
        if any(issue.code in CORRUPTED_CODES for issue in errors):
            status = STATUS_CORRUPTED
        elif errors or any(
            issue.code in _DOWNGRADE_WARNING_CODES for issue in self.issues
        ):
            status = STATUS_INCOMPLETE
        else:
            status = STATUS_COMPLETE
        by_code: dict[str, int] = {}
        for issue in self.issues:
            by_code[issue.code] = by_code.get(issue.code, 0) + 1
        counts = {
            "steps": self.steps,
            "errors": len(errors),
            "warnings": len(warnings),
            "by_code": dict(sorted(by_code.items())),
        }
        return IntegrityReport(
            episode_id=self.episode_id,
            status=status,
            checked_files=len(self.checked),
            issues=list(self.issues),
            counts=counts,
            generated_utc=self.generated_utc,
        )


# ---------------------------------------------------------------------------
# public validator
# ---------------------------------------------------------------------------


class SessionIntegrityValidator:
    """Verify one recorded session, content first, existence second.

    Parameters
    ----------
    root:
        Session root that contains ``steps/`` (and optionally ``maps/``,
        ``snapshots/``).  Ignored when ``session`` exposes ``session_dir``.
    episode_id:
        Episode the session is expected to belong to; every step index must
        agree with it.
    session:
        Optional :class:`agent_harness.world.session.ScanSession` (or any
        object with a ``session_dir`` attribute).  Its directory becomes the
        validator root.
    map_store:
        Optional injected ``EpisodeMapStore``; when omitted the validator
        auto-discovers ``<root>/maps/`` if the recording module is importable.
    require_hashes:
        When true, a referenced file without a recorded SHA256 yields a
        ``missing_hash`` warning (files themselves are always re-hashed when a
        hash is recorded).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        episode_id: str,
        session: Any = None,
        map_store: Any = None,
        require_hashes: bool = True,
    ) -> None:
        self._root = Path(root)
        self.episode_id = str(episode_id)
        self.session = session
        self.map_store = map_store
        self.require_hashes = bool(require_hashes)

    @property
    def root(self) -> Path:
        session_dir = getattr(self.session, "session_dir", None)
        if session_dir is not None:
            return Path(session_dir)
        return self._root

    def _step_dirs(self) -> list[Path]:
        steps_dir = self.root / "steps"
        if not steps_dir.is_dir():
            return []
        found = [path for path in steps_dir.iterdir() if path.is_dir()]

        def sort_key(path: Path) -> tuple[int, str]:
            number = _step_number(name=path.name)
            return ((1 << 60) if number is None else number, path.name)

        found.sort(key=sort_key)
        return found

    def validate(self, *, write_report: bool = True) -> IntegrityReport:
        checker = _Checker(
            self.root,
            self.episode_id,
            require_hashes=self.require_hashes,
            map_store=self.map_store,
        )
        step_dirs = self._step_dirs()
        if not step_dirs:
            checker.add(
                EMPTY_SESSION,
                "error",
                "no recorded steps under steps/",
            )
        entries: list[tuple[Path, Mapping[str, Any]]] = []
        for step_dir in step_dirs:
            step_no = _step_number(name=step_dir.name)
            index_path = step_dir / STEP_INDEX_FILE
            index_rel = f"steps/{step_dir.name}/{STEP_INDEX_FILE}"
            checker.mark_checked(index_rel)
            if not index_path.is_file():
                checker.add(
                    MISSING_FILE,
                    "error",
                    "step index file is missing",
                    path=index_rel,
                    step=step_no,
                )
                continue
            data = checker.read_json(index_path, step=step_no)
            if data is None:
                # read_json already recorded file_unparseable (or the file
                # vanished between is_file() and read).
                continue
            if not isinstance(data, Mapping):
                checker.add(
                    FILE_UNPARSEABLE,
                    "error",
                    "step index JSON is not an object",
                    path=index_rel,
                    step=step_no,
                )
                continue
            entries.append((step_dir, data))

        checker.check_steps(entries)
        checker.check_partial_writes()
        checker.check_map_store()
        report = checker.build_report()

        if write_report:
            report.report_path = REPORT_FILE
            try:
                write_json_atomic(self.root / REPORT_FILE, report.as_dict())
            except OSError as exc:
                checker.add(
                    REPORT_WRITE_FAILED,
                    "error",
                    f"cannot write {REPORT_FILE}: {exc}",
                    path=REPORT_FILE,
                )
                report = checker.build_report()
        return report
