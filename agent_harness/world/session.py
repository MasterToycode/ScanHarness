"""Session persistence for the M3-2.2 unified world model.

One scan session = one directory tree plus one self-describing manifest.  The
layout is fixed and is the *only* place the world model writes to::

    <root>/scan_session/<run_id>/<episode_id>/
        manifest.json            # step links (current truth, atomically replaced)
        manifest.json.bak        # previous good manifest (rollback source)
        manifest.jsonl           # append-only link log (diagnostics)
        world_states/world_sNNNN.json
        snapshots/<snapshot_id>.json
        decisions/<decision_id>.json
        execution_results/<execution_id>.json
        candidates/candidates_sNNNN.json
        environment_map/env_vNNNNNN.npz
        evidence/                # reserved: evidence sidecars are written by their owner
        metrics/metrics_sNNNN.json

Two properties this module is responsible for, and nothing else:

* **Linkage.**  The manifest names, for every decision step, the snapshot the
  decision was based on, the decision itself and (when one ran) the execution
  result.  :meth:`ScanSession.link_report` re-checks those names against the
  files that actually exist, so a broken chain is reported instead of assumed.
* **Isolation.**  ``run_id`` and ``episode_id`` are validated path components
  and the session directory is derived from them; a session can never read or
  write another episode's files and never records an absolute path.

Write rules
-----------
* Every JSON file is UTF-8, ``ensure_ascii=False``, ``sort_keys=True``,
  two-space indent and goes through ``<name>.tmp`` + ``os.replace`` (atomic on
  one filesystem).  The helpers are re-used from :mod:`agent_harness.memory`
  rather than duplicated, so both layers share one serialisation rule.
* ``manifest.json`` is additionally backed up to ``manifest.json.bak`` before it
  is replaced.  A corrupt main file is recovered from the backup on the next
  open (or quarantined to ``manifest.corrupt*.json`` when both are broken); a
  leftover ``.tmp`` file never affects ``json.loads`` of the main file.
* Re-writing an existing id (same snapshot/decision/execution/world step)
  overwrites that file in place and reports ``overwritten=True`` on the returned
  :class:`SessionPath`; it never creates a second file and never leaks into
  another episode directory.
* No absolute path is ever inserted: stored references are POSIX paths relative
  to ``root``.  Payloads handed in (world state, snapshot, decision) are stored
  as their own ``as_dict()`` / mapping form, so the caller's payload contract is
  preserved byte-for-byte apart from the session envelope fields added to
  decisions/executions.

Read rules
----------
Loaders return ``None`` for a file that is absent, rather than raising: a
half-written run must stay inspectable.  Ids are validated before they become a
file name, so a loader cannot be steered outside the session directory.

Importing this module never loads Isaac Sim, ``omni``, Open3D or ``m2b``: the
only imports are the standard library and the pure-Python memory helpers.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from ..memory import _json_default, _safe_component, _write_json_atomic

SESSION_SCHEMA_VERSION = "m3-2.2.session.1"

#: Fixed session sub-directories.  ``evidence/`` is created but never written
#: here: the evidence sidecar owns its own files.
SUBDIR_WORLD_STATES = "world_states"
SUBDIR_SNAPSHOTS = "snapshots"
SUBDIR_DECISIONS = "decisions"
SUBDIR_EXECUTIONS = "execution_results"
SUBDIR_CANDIDATES = "candidates"
SUBDIR_ENVIRONMENT = "environment_map"
SUBDIR_EVIDENCE = "evidence"
SUBDIR_METRICS = "metrics"

#: File references the manifest promises for one decision step, in the order
#: :meth:`ScanSession.link_report` checks them.  ``execution`` is optional (a
#: stop decision never runs an execution result file).
LINK_FILE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("snapshot", "snapshot_id", SUBDIR_SNAPSHOTS, ".json"),
    ("decision", "decision_id", SUBDIR_DECISIONS, ".json"),
    ("execution", "execution_id", SUBDIR_EXECUTIONS, ".json"),
)

_LINK_KEYS: tuple[str, ...] = (
    "step",
    "snapshot_id",
    "decision_id",
    "execution_id",
    "observation_id",
    "map_version",
    "env_version",
    "status",
    "snapshot_path",
    "decision_path",
    "execution_path",
    "written_utc",
)


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _to_dict(value: Any, what: str) -> dict[str, Any]:
    """Normalise a record to a plain dict: mapping, ``as_dict()`` or dataclass.

    ``as_dict()`` is preferred because every world-model record exposes it; the
    ``__dict__`` fallback exists for frozen dataclass results that were defined
    before the convention (e.g. the batch-1 motion ``ExecutionResult``).
    """
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    as_dict = getattr(value, "as_dict", None)
    if callable(as_dict):
        data = as_dict()
        if not isinstance(data, Mapping):
            raise TypeError(f"{what}.as_dict() must return a mapping, got {type(data).__name__}")
        return copy.deepcopy(dict(data))
    fields = getattr(value, "__dict__", None)
    if isinstance(fields, Mapping) and fields:
        return copy.deepcopy(dict(fields))
    raise TypeError(f"{what} must be a mapping, expose as_dict(), or be a dataclass instance")


def _file_id(value: Any, what: str) -> str:
    """Validate an id that is about to become a file name."""
    if value is None:
        raise ValueError(f"{what} is required")
    return _safe_component(str(value), what)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _require_step(value: Any, what: str = "step") -> int:
    try:
        step = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be an integer, got {value!r}") from None
    if step < 0:
        raise ValueError(f"{what} must be >= 0, got {value!r}")
    return step


def _max_numbered(directory: Path, prefix: str, suffix: str) -> int:
    """Largest ``int`` embedded in ``<prefix><int><suffix>`` file names, or ``-1``."""
    best = -1
    for path in directory.glob(f"{prefix}*{suffix}"):
        stem = path.name[len(prefix):]
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
        try:
            best = max(best, int(stem))
        except ValueError:
            continue
    return best


class SessionPath(str):
    """A root-relative POSIX path returned by a session write.

    It *is* a ``str`` so every declared ``-> str`` signature holds and callers
    can ``open()``/``Path()`` it directly.  It additionally carries the
    ``overwritten`` flag and :meth:`as_dict` for readers that want the record of
    an in-place replacement (the required marker for duplicate ids).
    """

    overwritten: bool

    def __new__(cls, path: str, *, overwritten: bool = False) -> "SessionPath":
        obj = super().__new__(cls, path)
        obj.overwritten = bool(overwritten)
        return obj

    def as_dict(self) -> dict[str, Any]:
        return {"path": str(self), "overwritten": self.overwritten}

    def __repr__(self) -> str:
        return f"SessionPath({str(self)!r}, overwritten={self.overwritten})"


class ScanSession:
    """Persistence and linkage for one ``(run_id, episode_id)`` scan session.

    Args:
        root: session root; everything is written below ``<root>/scan_session``.
        episode_id: episode directory component (no separators, no drive colon).
        run_id: run directory component (same rules).

    The constructor creates the layout and a valid, atomically written
    ``manifest.json``; constructing a session is idempotent and never discards an
    existing manifest (a corrupt one is recovered from ``manifest.json.bak``).
    """

    def __init__(self, root: Path | str, *, episode_id: str, run_id: str) -> None:
        self._root = Path(root).expanduser().resolve()
        self._run_id = _file_id(run_id, "run_id")
        self._episode_id = _file_id(episode_id, "episode_id")

        self._session_dir = self._root / "scan_session" / self._run_id / self._episode_id
        self._world_states_dir = self._session_dir / SUBDIR_WORLD_STATES
        self._snapshots_dir = self._session_dir / SUBDIR_SNAPSHOTS
        self._decisions_dir = self._session_dir / SUBDIR_DECISIONS
        self._executions_dir = self._session_dir / SUBDIR_EXECUTIONS
        self._candidates_dir = self._session_dir / SUBDIR_CANDIDATES
        self._environment_dir = self._session_dir / SUBDIR_ENVIRONMENT
        self._evidence_dir = self._session_dir / SUBDIR_EVIDENCE
        self._metrics_dir = self._session_dir / SUBDIR_METRICS

        self._manifest_path = self._session_dir / "manifest.json"
        self._manifest_bak_path = self._session_dir / "manifest.json.bak"
        self._manifest_jsonl_path = self._session_dir / "manifest.jsonl"

        for directory in (
            self._world_states_dir,
            self._snapshots_dir,
            self._decisions_dir,
            self._executions_dir,
            self._candidates_dir,
            self._environment_dir,
            self._evidence_dir,
            self._metrics_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self._manifest = self._load_manifest()
        known_env_version = self._max_env_version()
        self._manifest["latest_env_version"] = None if known_env_version < 0 else known_env_version
        self._flush_manifest()

    # ------------------------------------------------------------- runtime
    def root(self) -> Path:
        """Absolute session root (runtime value only; never persisted)."""
        return self._root

    def session_dir(self) -> Path:
        """Absolute episode directory (runtime value only; never persisted)."""
        return self._session_dir

    # ------------------------------------------------------------- records
    def record_world_state(self, world_state: Any) -> SessionPath:
        """Write one world state to ``world_states/world_sNNNN.json``.

        The step comes from ``decision_step``; when a bare mapping omits it the
        next free step number is used and written into the payload.
        """
        payload = _to_dict(world_state, "world_state")
        if payload.get("decision_step") is None:
            step = _max_numbered(self._world_states_dir, "world_s", ".json") + 1
            payload["decision_step"] = step if step > 0 else 1
        step = _require_step(payload.get("decision_step"), "decision_step")
        payload["decision_step"] = step
        return self._write(self._world_states_dir / f"world_s{step:04d}.json", payload)

    def record_snapshot(self, snapshot: Any) -> SessionPath:
        """Write a snapshot (object with ``as_dict()`` or a mapping) to ``snapshots/``."""
        payload = _to_dict(snapshot, "snapshot")
        snapshot_id = getattr(snapshot, "snapshot_id", None)
        if not snapshot_id:
            snapshot_id = payload.get("snapshot_id")
        if not snapshot_id:
            metadata = payload.get("metadata")
            if isinstance(metadata, Mapping):
                snapshot_id = metadata.get("snapshot_id")
        return self._write(
            self._snapshots_dir / f"{_file_id(snapshot_id, 'snapshot_id')}.json", payload
        )

    def record_decision(
        self,
        decision: Any,
        *,
        snapshot_id: str,
        validation: Any = None,
        extra: Mapping[str, Any] | None = None,
    ) -> SessionPath:
        """Write a decision to ``decisions/<decision_id>.json``.

        The stored payload is the decision's own ``as_dict()`` plus
        ``based_on`` (forced to the ``snapshot_id`` this record is linked to),
        ``validation`` (``ValidationResult.as_dict()`` or ``None``) and the
        session envelope.  Extra keys are ignored by ``ScanDecisionV2.from_dict``,
        so the file stays loadable as a decision.
        """
        payload = _to_dict(decision, "decision")
        decision_id = getattr(decision, "decision_id", None) or payload.get("decision_id")
        decision_id = _file_id(decision_id, "decision_id")
        if not str(snapshot_id or "").strip():
            raise ValueError("snapshot_id is required to record a decision")

        based_raw = payload.get("based_on")
        based = dict(based_raw) if isinstance(based_raw, Mapping) else {}
        declared = based.get("snapshot_id")
        if declared and str(declared) != str(snapshot_id):
            # Keep the discrepancy visible instead of silently rewriting history.
            payload["declared_snapshot_id"] = str(declared)
        based["snapshot_id"] = str(snapshot_id)
        based["map_version"] = _optional_int(based.get("map_version"))
        based["evidence_version"] = _optional_int(based.get("evidence_version"))
        payload["based_on"] = based
        payload["decision_id"] = decision_id
        payload["validation"] = None if validation is None else _to_dict(validation, "validation")
        payload["episode_id"] = self._episode_id
        payload["run_id"] = self._run_id
        payload["written_utc"] = _utc_now()
        if extra:
            for key, value in extra.items():
                if key in payload:
                    continue
                payload[str(key)] = value
        return self._write(self._decisions_dir / f"{decision_id}.json", payload)

    def record_execution(
        self,
        execution: Any,
        *,
        decision_id: str,
        execution_id: str | None = None,
    ) -> SessionPath:
        """Write an execution result to ``execution_results/<execution_id>.json``.

        The id is taken from ``execution_id``, then the result's own
        ``execution_id``, then ``plan_id`` (the batch-1 motion result has no
        execution id), and finally from the next free ``exec_NNNN`` name.
        """
        if not str(decision_id or "").strip():
            raise ValueError("decision_id is required to record an execution")
        payload_exec = _to_dict(execution, "execution")
        resolved = (
            execution_id
            or getattr(execution, "execution_id", None)
            or payload_exec.get("execution_id")
            or payload_exec.get("plan_id")
        )
        if not resolved:
            resolved = f"exec_{_max_numbered(self._executions_dir, 'exec_', '.json') + 1:04d}"
        resolved = _file_id(resolved, "execution_id")

        payload = {
            "execution_id": resolved,
            "decision_id": str(decision_id),
            "episode_id": self._episode_id,
            "run_id": self._run_id,
            "written_utc": _utc_now(),
            "status": payload_exec.get("status"),
            "plan_id": payload_exec.get("plan_id"),
            "execution": payload_exec,
        }
        # D1: the basis observation must be readable from the record itself, not
        # only from the execution sub-payload (manifest links use the same id).
        if payload_exec.get("observation_id") is not None:
            payload["observation_id"] = str(payload_exec["observation_id"])
        if payload_exec.get("observation_fresh") is not None:
            payload["observation_fresh"] = bool(payload_exec["observation_fresh"])
        return self._write(self._executions_dir / f"{resolved}.json", payload)

    def record_candidates(
        self,
        pool_or_list: Any,
        *,
        step: int,
        map_version: int,
    ) -> SessionPath:
        """Write a candidate pool (or a plain candidate list) for one step."""
        step = _require_step(step)
        version = _require_step(map_version, "map_version")
        candidates, pool = self._candidate_payload(pool_or_list)
        payload = {
            "step": step,
            "map_version": version,
            "episode_id": self._episode_id,
            "run_id": self._run_id,
            "written_utc": _utc_now(),
            "source_kind": "pool" if pool is not None else "list",
            "count": len(candidates),
            "pool": pool,
            "candidates": candidates,
        }
        self._note_map_version(version)
        return self._write(self._candidates_dir / f"candidates_s{step:04d}.json", payload)

    def record_metrics(self, step: int, metrics: Mapping[str, Any]) -> SessionPath:
        """Write one step's metric bundle to ``metrics/metrics_sNNNN.json``."""
        step = _require_step(step)
        if not isinstance(metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        payload = {
            "step": step,
            "episode_id": self._episode_id,
            "run_id": self._run_id,
            "written_utc": _utc_now(),
            "metrics": copy.deepcopy(dict(metrics)),
        }
        return self._write(self._metrics_dir / f"metrics_s{step:04d}.json", payload)

    def record_environment_npz(self, adapter: Any) -> SessionPath | None:
        """Export the environment map through ``adapter.export_npz(path)``.

        The adapter receives a temporary path and the finished file is moved into
        ``environment_map/env_vNNNNNN.npz`` with an atomic replace.  ``adapter``
        being ``None`` is a supported state (the environment layer is optional):
        a note is recorded in the manifest and ``None`` is returned.
        """
        if adapter is None:
            self._note(
                "environment_npz_skipped",
                detail="no environment adapter supplied; environment layer not exported",
            )
            self._flush_manifest()
            return None

        export = getattr(adapter, "export_npz", None)
        if not callable(export):
            raise TypeError("adapter must expose a callable export_npz(path)")

        version = self._max_env_version() + 1
        target = self._environment_dir / f"env_v{version:06d}.npz"
        tmp = target.with_name(target.stem + ".tmp.npz")
        try:
            returned = export(str(tmp))
            if tmp.is_file():
                os.replace(tmp, target)
            elif not target.is_file():
                candidate = Path(str(returned)) if returned is not None else None
                if candidate is not None and candidate.is_file() and candidate.resolve() != target.resolve():
                    os.replace(candidate, target)
                else:
                    raise RuntimeError(
                        "adapter.export_npz() did not produce the requested npz file"
                    )
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

        self._manifest["latest_env_version"] = version
        self._note(
            "environment_npz_written",
            env_version=version,
            path=self._relative(target),
        )
        self._flush_manifest()
        return SessionPath(self._relative(target))

    def append_step_link(
        self,
        *,
        step: int,
        snapshot_id: str,
        decision_id: str,
        execution_id: str | None = None,
        observation_id: str | None = None,
        map_version: int | None,
        env_version: int | None,
        status: str | None,
    ) -> dict[str, Any]:
        """Add (or replace) one decision-step link and rewrite the manifest.

        The link is upserted by ``step``: re-appending the same step keeps a
        single row and the newest values.  ``manifest.json`` is atomically
        replaced after ``manifest.json.bak`` receives the previous bytes, and the
        same link is appended to ``manifest.jsonl``.
        """
        step = _require_step(step)
        snapshot_id = _file_id(snapshot_id, "snapshot_id")
        decision_id = _file_id(decision_id, "decision_id")
        execution_id = None if execution_id is None else _file_id(execution_id, "execution_id")

        link: dict[str, Any] = {
            "step": step,
            "snapshot_id": snapshot_id,
            "decision_id": decision_id,
            "execution_id": execution_id,
            "observation_id": None if observation_id is None else str(observation_id),
            "map_version": _optional_int(map_version),
            "env_version": _optional_int(env_version),
            "status": None if status is None else str(status),
            "snapshot_path": self._relative(self._snapshots_dir / f"{snapshot_id}.json"),
            "decision_path": self._relative(self._decisions_dir / f"{decision_id}.json"),
            "execution_path": (
                None
                if execution_id is None
                else self._relative(self._executions_dir / f"{execution_id}.json")
            ),
            "written_utc": _utc_now(),
        }

        steps = [item for item in self._manifest["steps"] if int(item.get("step", -1)) != step]
        steps.append(link)
        steps.sort(key=lambda item: int(item.get("step", -1)))
        self._manifest["steps"] = steps
        self._note_map_version(link["map_version"])
        if link["env_version"] is not None:
            self._manifest["latest_env_version"] = max(
                int(self._manifest.get("latest_env_version") or -1), int(link["env_version"])
            )
        self._flush_manifest()
        self._append_manifest_line(link)
        return copy.deepcopy(link)

    # ---------------------------------------------------------------- reads
    def manifest(self) -> dict[str, Any]:
        """Return the in-memory manifest (deep copy)."""
        return copy.deepcopy(self._manifest)

    def load_manifest(self) -> dict[str, Any]:
        """Re-read ``manifest.json`` from disk, falling back to ``.bak`` then empty."""
        data = self._read_json(self._manifest_path)
        if data is None:
            data = self._read_json(self._manifest_bak_path)
        if data is None:
            return self._fresh_manifest()
        return self._normalize_manifest(data, self._fresh_manifest())

    def load_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        """Return the stored snapshot payload, or ``None`` when it is absent."""
        return self._read_json(self._snapshots_dir / f"{_file_id(snapshot_id, 'snapshot_id')}.json")

    def load_decision(self, decision_id: str) -> dict[str, Any] | None:
        """Return the stored decision payload, or ``None`` when it is absent."""
        return self._read_json(self._decisions_dir / f"{_file_id(decision_id, 'decision_id')}.json")

    def load_execution(self, execution_id: str) -> dict[str, Any] | None:
        """Return the stored execution payload, or ``None`` when it is absent."""
        return self._read_json(
            self._executions_dir / f"{_file_id(execution_id, 'execution_id')}.json"
        )

    def latest_step(self) -> int | None:
        """Highest linked decision step, or ``None`` for an empty session."""
        steps = self._manifest.get("steps") or ()
        if not steps:
            return None
        return max(int(item.get("step", -1)) for item in steps)

    def iter_step_links(self) -> Iterator[dict[str, Any]]:
        """Yield the manifest's step links in ascending step order (copies)."""
        for link in sorted(
            self._manifest.get("steps") or (), key=lambda item: int(item.get("step", -1))
        ):
            yield copy.deepcopy(link)

    def link_report(self) -> dict[str, Any]:
        """Check every file the manifest names and report what is missing.

        Returns ``{"ok": bool, "missing": [...], "checked": n, "steps": n}``.
        ``checked`` counts the file references actually examined (a stop step
        without an execution has two, not three); a required reference that was
        never recorded is reported as missing with ``reason="not_recorded"``.
        """
        missing: list[dict[str, Any]] = []
        checked = 0
        steps = list(self.iter_step_links())
        directories = {
            "snapshot": self._snapshots_dir,
            "decision": self._decisions_dir,
            "execution": self._executions_dir,
        }
        for link in steps:
            step = int(link.get("step", -1))
            for kind, id_key, _folder, suffix in LINK_FILE_SPECS:
                reference = link.get(id_key)
                if not reference:
                    if kind == "execution":
                        continue  # a stop decision legitimately has no execution file
                    missing.append(
                        {
                            "step": step,
                            "kind": kind,
                            "id": None,
                            "path": None,
                            "reason": "not_recorded",
                        }
                    )
                    continue
                checked += 1
                relative = self._relative(directories[kind] / f"{reference}{suffix}")
                if not (self._root / relative).is_file():
                    missing.append(
                        {
                            "step": step,
                            "kind": kind,
                            "id": str(reference),
                            "path": relative,
                            "reason": "missing_file",
                        }
                    )
        return {"ok": not missing, "missing": missing, "checked": checked, "steps": len(steps)}

    # -------------------------------------------------------------- private
    def _write(self, path: Path, payload: Any) -> SessionPath:
        """Atomically write one record, then refresh the on-disk manifest index."""
        overwritten = path.is_file()
        _write_json_atomic(path, payload)
        self._flush_manifest()
        return SessionPath(self._relative(path), overwritten=overwritten)

    def _candidate_payload(self, pool_or_list: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Split a pool object / candidate list into a normalised candidate list."""
        pool: dict[str, Any] | None = None
        if isinstance(pool_or_list, Mapping) or callable(getattr(pool_or_list, "as_dict", None)):
            pool = _to_dict(pool_or_list, "candidate_pool")
            candidates = self._extract_candidates(pool)
            return candidates, pool
        if isinstance(pool_or_list, Sequence) and not isinstance(pool_or_list, (str, bytes)):
            return [_to_dict(item, "candidate") for item in pool_or_list], None
        list_attr = getattr(pool_or_list, "candidate_list", None)
        candidates = list_attr() if callable(list_attr) else list_attr
        if candidates is None:
            raise TypeError(
                "pool_or_list must be a candidate list, a mapping or an object with as_dict()"
            )
        return [_to_dict(item, "candidate") for item in candidates], None

    @staticmethod
    def _extract_candidates(pool: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Find the candidate list inside a serialised pool (defensive on shape)."""
        for key in ("candidates", "candidate_list", "candidate_views", "views"):
            raw = pool.get(key)
            if isinstance(raw, Mapping):
                raw = raw.get("candidate_list", raw.get("candidates"))
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                return [dict(item) for item in raw if isinstance(item, Mapping)]
        return []

    def _note_map_version(self, value: Any) -> None:
        version = _optional_int(value)
        if version is None:
            return
        current = _optional_int(self._manifest.get("latest_map_version"))
        self._manifest["latest_map_version"] = version if current is None else max(current, version)

    def _note(self, event: str, **fields: Any) -> None:
        """Append one provenance note to the manifest (never fatal)."""
        entry: dict[str, Any] = {"event": str(event), "written_utc": _utc_now()}
        for key, value in fields.items():
            if key in ("written_utc", "event"):
                continue
            entry[str(key)] = value
        notes = self._manifest.setdefault("notes", [])
        notes.append(entry)
        # Keep the index bounded; the oldest notes are diagnostics, not truth.
        if len(notes) > 256:
            del notes[: len(notes) - 256]

    def _flush_manifest(self) -> None:
        manifest = self._manifest
        manifest["schema_version"] = SESSION_SCHEMA_VERSION
        manifest["episode_id"] = self._episode_id
        manifest["run_id"] = self._run_id
        manifest["layout"] = self._relative(self._session_dir)
        manifest["updated_utc"] = _utc_now()
        manifest["counts"] = {
            "world_states": self._count_files(self._world_states_dir),
            "snapshots": self._count_files(self._snapshots_dir),
            "decisions": self._count_files(self._decisions_dir),
            "execution_results": self._count_files(self._executions_dir),
            "candidates": self._count_files(self._candidates_dir),
            "metrics": self._count_files(self._metrics_dir),
            "environment_npz": self._count_files(self._environment_dir, ".npz"),
        }
        steps = sorted(
            (item for item in manifest.get("steps") or () if isinstance(item, Mapping)),
            key=lambda item: int(item.get("step", -1)),
        )
        manifest["steps"] = steps
        manifest["latest_step"] = int(steps[-1]["step"]) if steps else None

        self._backup_manifest()
        _write_json_atomic(self._manifest_path, manifest)

    def _backup_manifest(self) -> None:
        """Copy the current good manifest to ``manifest.json.bak`` atomically."""
        if not self._manifest_path.is_file():
            return
        bak_tmp = self._manifest_bak_path.with_name(self._manifest_bak_path.name + ".tmp")
        try:
            shutil.copyfile(self._manifest_path, bak_tmp)
            os.replace(bak_tmp, self._manifest_bak_path)
        except OSError:
            bak_tmp.unlink(missing_ok=True)
            # The backup is a recovery aid, never a precondition for a write.

    def _append_manifest_line(self, link: Mapping[str, Any]) -> None:
        """Append one link to the append-only JSONL log."""
        line = json.dumps(
            dict(link),
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
        self._manifest_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self._manifest_jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def _load_manifest(self) -> dict[str, Any]:
        """Load the manifest, recovering from the backup when the main file is bad."""
        fresh = self._fresh_manifest()
        data = self._read_json(self._manifest_path)
        if data is not None:
            return self._normalize_manifest(data, fresh)

        if self._manifest_path.exists():
            # Corrupt main file: keep the bytes, then try the previous good copy.
            self._quarantine_manifest()
            recovered = self._read_json(self._manifest_bak_path)
            if recovered is not None:
                manifest = self._normalize_manifest(recovered, fresh)
                manifest["notes"].append(
                    {
                        "event": "manifest_recovered_from_backup",
                        "written_utc": _utc_now(),
                        "detail": "manifest.json was unreadable; restored from manifest.json.bak",
                    }
                )
                return manifest
            fresh["notes"].append(
                {
                    "event": "manifest_reset_after_corruption",
                    "written_utc": _utc_now(),
                    "detail": "manifest.json and manifest.json.bak were both unreadable",
                }
            )
            return fresh

        # No main file at all: a backup alone is still a usable index.
        recovered = self._read_json(self._manifest_bak_path)
        if recovered is not None:
            manifest = self._normalize_manifest(recovered, fresh)
            manifest["notes"].append(
                {
                    "event": "manifest_recovered_from_backup",
                    "written_utc": _utc_now(),
                    "detail": "manifest.json was absent; restored from manifest.json.bak",
                }
            )
            return manifest
        return fresh

    def _fresh_manifest(self) -> dict[str, Any]:
        now = _utc_now()
        return {
            "schema_version": SESSION_SCHEMA_VERSION,
            "episode_id": self._episode_id,
            "run_id": self._run_id,
            "layout": self._relative(self._session_dir),
            "created_utc": now,
            "updated_utc": now,
            "latest_step": None,
            "latest_map_version": None,
            "latest_env_version": None,
            "counts": {},
            "steps": [],
            "notes": [],
        }

    def _normalize_manifest(self, data: Mapping[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
        """Coerce a loaded manifest into this session's shape."""
        manifest = fresh
        if str(data.get("episode_id", self._episode_id)) != self._episode_id:
            manifest["notes"].append(
                {
                    "event": "manifest_episode_mismatch",
                    "written_utc": _utc_now(),
                    "detail": f"manifest episode_id={data.get('episode_id')!r}; index reset",
                }
            )
            return manifest
        if str(data.get("run_id", self._run_id)) != self._run_id:
            manifest["notes"].append(
                {
                    "event": "manifest_run_mismatch",
                    "written_utc": _utc_now(),
                    "detail": f"manifest run_id={data.get('run_id')!r}; index reset",
                }
            )
            return manifest

        manifest["created_utc"] = str(data.get("created_utc", fresh["created_utc"]))
        manifest["latest_map_version"] = _optional_int(data.get("latest_map_version"))
        manifest["latest_env_version"] = _optional_int(data.get("latest_env_version"))

        notes = [
            dict(item) for item in (data.get("notes") or ()) if isinstance(item, Mapping)
        ]
        manifest["notes"] = notes
        counts = data.get("counts")
        if isinstance(counts, Mapping):
            manifest["counts"] = {
                str(key): _optional_int(value) for key, value in counts.items()
            }

        steps: list[dict[str, Any]] = []
        for raw in data.get("steps") or ():
            if not isinstance(raw, Mapping):
                continue
            try:
                step = int(raw.get("step"))
            except (TypeError, ValueError):
                continue
            link = {key: raw.get(key) for key in _LINK_KEYS}
            link["step"] = step
            steps.append(link)
        steps.sort(key=lambda item: int(item["step"]))
        manifest["steps"] = steps
        manifest["latest_step"] = int(steps[-1]["step"]) if steps else None
        return manifest

    def _read_json(self, path: Path) -> dict[str, Any] | None:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            data = json.loads(text)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def _quarantine_manifest(self) -> None:
        """Move a corrupt manifest aside (numbered, never overwriting evidence)."""
        target = self._session_dir / "manifest.corrupt.json"
        suffix = 0
        while target.exists():
            suffix += 1
            target = self._session_dir / f"manifest.corrupt.{suffix}.json"
        try:
            os.replace(self._manifest_path, target)
        except OSError:
            return

    def _count_files(self, directory: Path, suffix: str = ".json") -> int:
        if not directory.is_dir():
            return 0
        return sum(1 for path in directory.glob(f"*{suffix}") if path.is_file())

    def _max_env_version(self) -> int:
        """Highest environment version known on disk or recorded in the manifest.

        Versions are 0-based (like ``map_version``); ``-1`` means "none yet".
        """
        known = _max_numbered(self._environment_dir, "env_v", ".npz")
        recorded = _optional_int(self._manifest.get("latest_env_version"))
        if recorded is None:
            return known
        return max(known, recorded)

    def _relative(self, path: Path | str) -> str:
        """Absolute path -> POSIX path relative to the session root (persisted form)."""
        resolved = Path(path).resolve()
        try:
            return resolved.relative_to(self._root).as_posix()
        except ValueError:
            raise ValueError(f"path is outside the session root: {path}") from None


__all__ = [
    "SESSION_SCHEMA_VERSION",
    "SUBDIR_CANDIDATES",
    "SUBDIR_DECISIONS",
    "SUBDIR_ENVIRONMENT",
    "SUBDIR_EVIDENCE",
    "SUBDIR_EXECUTIONS",
    "SUBDIR_METRICS",
    "SUBDIR_SNAPSHOTS",
    "SUBDIR_WORLD_STATES",
    "LINK_FILE_SPECS",
    "SessionPath",
    "ScanSession",
]
