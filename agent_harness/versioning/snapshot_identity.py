"""Per-episode snapshot ordinal allocation, authoritative in the session tree.

Path (Batch 2A M1.1 P0-5)::

    <session_root>/<run_id>/<episode_id>/snapshots/_ordinal.json

The ordinal is unique inside one episode, persistent, monotonic and atomic.  A
single writer holds ``_ordinal.lock`` (``O_CREAT|O_EXCL``); a second process is
refused unless an explicit takeover is requested.  A crash after ``reserve()``
leaves a gap; the gap is reported and never reused.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

ORDINAL_FILE = "_ordinal.json"
LOCK_FILE = "_ordinal.lock"
_SCHEMA = "m4-3.2.b2a.ordinal.1"
_ORDINAL_RE = re.compile(r"_r(\d+)\.json$")


class OrdinalError(RuntimeError):
    """Base class for ordinal-protocol violations."""


class OrdinalLockContended(OrdinalError):
    pass


class OrdinalRegression(OrdinalError):
    pass


class OrdinalEpisodeMismatch(OrdinalError):
    pass


@dataclass
class OrdinalState:
    episode_id: str
    run_id: str
    next_ordinal: int
    committed_upto: int
    schema_version: str = _SCHEMA

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "next_ordinal": int(self.next_ordinal),
            "committed_upto": int(self.committed_upto),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OrdinalState":
        return cls(
            episode_id=str(payload.get("episode_id", "")),
            run_id=str(payload.get("run_id", "")),
            next_ordinal=int(payload.get("next_ordinal", 1)),
            committed_upto=int(payload.get("committed_upto", 0)),
            schema_version=str(payload.get("schema_version", _SCHEMA)),
        )


class SnapshotOrdinalAllocator:
    def __init__(
        self,
        root: str | Path,
        *,
        episode_id: str,
        run_id: str,
        use_lock: bool = True,
        lock_timeout_s: float = 0.0,
    ) -> None:
        self.root = Path(root)
        self.snapshots_dir = self.root / "snapshots"
        self.episode_id = str(episode_id)
        self.run_id = str(run_id)
        self.use_lock = bool(use_lock)
        self.lock_timeout_s = float(lock_timeout_s)
        self._lock_path = self.snapshots_dir / LOCK_FILE
        self._locked = False
        self.state: OrdinalState | None = None
        self.warnings: list[str] = []

    # ------------------------------------------------------------------ paths
    @property
    def ordinal_path(self) -> Path:
        return self.snapshots_dir / ORDINAL_FILE

    # ------------------------------------------------------------------- load
    def load(self) -> OrdinalState:
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        if self.use_lock:
            self._acquire_lock()
        existing = self._scan_existing()
        max_existing = max(existing, default=0)
        if self.ordinal_path.exists():
            payload = json.loads(self.ordinal_path.read_text(encoding="utf-8"))
            state = OrdinalState.from_dict(payload)
            if state.episode_id and state.episode_id != self.episode_id:
                raise OrdinalEpisodeMismatch(
                    f"ordinal belongs to episode {state.episode_id!r}, expected {self.episode_id!r}"
                )
            if state.run_id and state.run_id != self.run_id:
                raise OrdinalEpisodeMismatch(
                    f"ordinal belongs to run {state.run_id!r}, expected {self.run_id!r}"
                )
            if max_existing >= state.next_ordinal:
                raise OrdinalRegression(
                    f"next_ordinal={state.next_ordinal} but snapshot r{max_existing:04d} already exists"
                )
            if state.next_ordinal > state.committed_upto + 1:
                self.warnings.append(
                    f"ordinal_gap: next={state.next_ordinal} committed_upto={state.committed_upto}"
                )
            if state.next_ordinal <= state.committed_upto:
                raise OrdinalRegression(
                    f"next_ordinal={state.next_ordinal} <= committed_upto={state.committed_upto}"
                )
            self.state = state
        else:
            next_ordinal = max_existing + 1
            self.state = OrdinalState(
                episode_id=self.episode_id,
                run_id=self.run_id,
                next_ordinal=next_ordinal,
                committed_upto=max(0, next_ordinal - 1),
            )
            if next_ordinal > 1:
                self.warnings.append(f"ordinal_recovered: adopted next={next_ordinal} from directory")
            self._persist()
        return self.state

    # ---------------------------------------------------------------- reserve
    def reserve(self) -> int:
        if self.state is None:
            self.load()
        assert self.state is not None
        ordinal = int(self.state.next_ordinal)
        self.state.next_ordinal = ordinal + 1
        self._persist()
        return ordinal

    def commit(self, ordinal: int) -> None:
        if self.state is None:
            raise OrdinalError("allocator not loaded")
        ordinal = int(ordinal)
        if ordinal != self.state.committed_upto + 1:
            # Out-of-order commits are a protocol violation; accept only a
            # strictly increasing commit after a gap and record it.
            if ordinal <= self.state.committed_upto:
                raise OrdinalRegression(f"commit {ordinal} <= committed_upto {self.state.committed_upto}")
        self.state.committed_upto = ordinal
        self._persist()

    # --------------------------------------------------------------- release
    def release(self) -> None:
        if self._locked:
            try:
                self._lock_path.unlink()
            except FileNotFoundError:
                pass
            self._locked = False

    def __enter__(self) -> "SnapshotOrdinalAllocator":
        self.load()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    # --------------------------------------------------------------- helpers
    def _persist(self) -> None:
        assert self.state is not None
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.ordinal_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.ordinal_path)

    def _scan_existing(self) -> list[int]:
        found: list[int] = []
        if not self.snapshots_dir.exists():
            return found
        for path in self.snapshots_dir.glob("*.json"):
            match = _ORDINAL_RE.search(path.name)
            if match:
                found.append(int(match.group(1)))
        return found

    def _acquire_lock(self) -> None:
        payload = json.dumps(
            {"pid": os.getpid(), "host": socket.gethostname(), "created_s": time.time()}, sort_keys=True
        )
        deadline = time.time() + max(0.0, self.lock_timeout_s)
        while True:
            try:
                fd = os.open(self._lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if time.time() >= deadline:
                    raise OrdinalLockContended(f"ordinal lock already held: {self._lock_path}")
                time.sleep(0.05)
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            self._locked = True
            return

    # ------------------------------------------------------------------ views
    def next_ordinal(self) -> int:
        return 0 if self.state is None else int(self.state.next_ordinal)

    def committed_upto(self) -> int:
        return 0 if self.state is None else int(self.state.committed_upto)

    def snapshot(self) -> dict[str, Any]:
        return {
            "path": str(self.ordinal_path),
            "locked": self._locked,
            "state": None if self.state is None else self.state.as_dict(),
            "warnings": list(self.warnings),
        }
