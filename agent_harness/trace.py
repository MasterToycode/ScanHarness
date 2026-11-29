"""Append-only JSONL execution trace for one M3-1 episode.

The trace is the audit line of an episode and shares the episode directory with
the agent state::

    <memory_root>/episodes/<episode_id>/trace.jsonl

One :class:`~agent_harness.contracts.TraceEvent` occupies exactly one line.
The file is opened in append mode, the line is flushed before the handle is
closed, and nothing is ever rewritten.  When a process restarts on an existing
episode, :meth:`ExecutionTrace.next_event_id` continues from the largest
``evt_XXXXXXXX`` id already on disk, so a crashed episode cannot overwrite its
own history.  Recovery reads only a bounded tail of the file (64 KiB) rather
than the whole trace; a full scan is the fallback when the tail holds no
parseable event.

Readers get plain dictionaries (:meth:`ExecutionTrace.read_events`); the JSON
form is the same one produced by ``TraceEvent.as_dict()`` so a reader does not
need this class at all.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .contracts import TraceEvent

_EVENT_ID_RE = re.compile(r"^evt_(\d{6,})$")
_TAIL_SCAN_BYTES = 64 * 1024


class ExecutionTrace:
    """One episode's append-only JSONL trace."""

    def __init__(self, root, *, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if episode_id in (".", "..") or "/" in episode_id or "\\" in episode_id:
            raise ValueError(f"episode_id must be a single path component: {episode_id!r}")

        self._episode_id = episode_id
        self._episode_dir = Path(root) / "episodes" / episode_id
        self._path = self._episode_dir / "trace.jsonl"
        self._episode_dir.mkdir(parents=True, exist_ok=True)
        self._closed = False

        last_number = self._scan_last_event_number()
        self._next_number = last_number
        self._last_appended_number = last_number
        self.last_read_skipped_lines: tuple[int, ...] = ()

    # ------------------------------------------------------------------ write
    def next_event_id(self) -> str:
        """Reserve the next monotonic event id (``evt_000001``, ...).

        The counter starts after the largest id already present in the file, so
        a restarted episode continues instead of restarting at one.
        """
        self._require_open()
        self._next_number += 1
        return f"evt_{self._next_number:06d}"

    def append(self, event: TraceEvent) -> None:
        """Append one event as a JSON line and flush it before returning."""
        self._require_open()
        if not isinstance(event, TraceEvent):
            raise TypeError("event must be a TraceEvent")
        if event.episode_id != self._episode_id:
            raise ValueError(
                f"event episode_id {event.episode_id!r} does not match trace episode {self._episode_id!r}"
            )
        number = self._event_number(event.event_id)
        if number is None:
            raise ValueError(f"event_id must look like evt_000001, got {event.event_id!r}")
        if number <= self._last_appended_number:
            raise ValueError(
                f"event_id {event.event_id!r} is not after the last appended id "
                f"evt_{self._last_appended_number:06d}; the trace is append-only"
            )

        needs_separator = self._ends_mid_line()
        line = json.dumps(event.as_dict(), ensure_ascii=True, sort_keys=True)
        with self._path.open("a", encoding="utf-8") as handle:
            if needs_separator:
                # Terminate a crash-truncated last line before starting a new one.
                handle.write("\n")
            handle.write(line + "\n")
            handle.flush()
        self._last_appended_number = number

    # ------------------------------------------------------------------- read
    def read_events(self) -> tuple[dict[str, Any], ...]:
        """Return every readable event in file order.

        A line that is not valid JSON is skipped rather than raised, because a
        crash can leave a truncated write behind; the skipped line numbers are
        exposed on :attr:`last_read_skipped_lines` so corruption stays visible
        to whoever cares.  The file itself is never modified by a read.
        """
        self.last_read_skipped_lines = ()
        if not self._path.exists():
            return ()
        data = self._path.read_bytes()
        if not data:
            return ()

        parts = data.split(b"\n")
        trailing = parts[-1]
        events: list[dict[str, Any]] = []
        skipped: list[int] = []
        for line_number, raw in enumerate(parts[:-1], start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                events.append(self._decode_line(text, line_number))
            except ValueError:
                skipped.append(line_number)
        if trailing.strip():
            try:
                events.append(self._decode_line(trailing.strip(), len(parts)))
            except ValueError:
                skipped.append(len(parts))
        self.last_read_skipped_lines = tuple(skipped)
        return tuple(events)

    # -------------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Mark the trace closed; no handle is held between appends."""
        self._closed = True

    def path(self) -> Path:
        """Absolute path of the JSONL file (it exists once the first event is written)."""
        return self._path

    # ---------------------------------------------------------------- private
    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("trace is closed")

    def _ends_mid_line(self) -> bool:
        if not self._path.exists() or self._path.stat().st_size == 0:
            return False
        with self._path.open("rb") as handle:
            handle.seek(-1, 2)
            return handle.read(1) != b"\n"

    def _scan_last_event_number(self) -> int:
        """Largest event number already on disk (0 for a new episode).

        Only the trailing 64 KiB is parsed; if that yields nothing (for example
        a single oversized line) a full scan is the fallback.
        """
        if not self._path.exists():
            return 0
        size = self._path.stat().st_size
        if size <= 0:
            return 0
        largest = self._scan_tail(size)
        if largest == 0:
            largest = self._scan_full()
        return largest

    def _scan_tail(self, size: int) -> int:
        start = max(0, size - _TAIL_SCAN_BYTES)
        with self._path.open("rb") as handle:
            handle.seek(start)
            chunk = handle.read()
        if start > 0:
            # The chunk may begin in the middle of a line: drop that fragment.
            with self._path.open("rb") as handle:
                handle.seek(start - 1)
                starts_on_boundary = handle.read(1) == b"\n"
            if not starts_on_boundary:
                first_newline = chunk.find(b"\n")
                chunk = b"" if first_newline < 0 else chunk[first_newline + 1 :]
        largest = 0
        for raw in chunk.split(b"\n"):
            number = self._line_number(raw)
            if number is not None and number > largest:
                largest = number
        return largest

    def _scan_full(self) -> int:
        largest = 0
        with self._path.open("rb") as handle:
            for raw in handle:
                number = self._line_number(raw)
                if number is not None and number > largest:
                    largest = number
        return largest

    @classmethod
    def _line_number(cls, raw_line: bytes) -> int | None:
        text = raw_line.strip()
        if not text:
            return None
        try:
            record = json.loads(text.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict):
            return None
        return cls._event_number(record.get("event_id"))

    def _decode_line(self, text: bytes, line_number: int) -> dict[str, Any]:
        try:
            record = json.loads(text.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"corrupt trace line {line_number} in {self._path}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"trace line {line_number} in {self._path} is not a JSON object")
        return record

    @staticmethod
    def _event_number(event_id: Any) -> int | None:
        if not isinstance(event_id, str):
            return None
        match = _EVENT_ID_RE.match(event_id)
        return None if match is None else int(match.group(1))
