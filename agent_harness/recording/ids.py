"""Server-side identifier space for one scan episode (M4-2.2A Phase 1).

Every identifier written to disk is minted here: agents (VLM, mock, local
greedy) never get to name files.  The format is filesystem-safe, sortable by
loop step, and globally unique because each id carries the episode tag.

Uniqueness key: ``episode_id + loop_step + attempt_id``.  A single loop step may
produce several attempts (primary policy, fallback policy, rejected
decisions); each attempt owns its own decision / response artefacts.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable

ID_SCHEMA_VERSION = "m4-2.2a.ids.1"

_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe(text: str) -> str:
    return _SAFE_RE.sub("_", str(text)).strip("._") or "x"


def episode_tag(episode_id: str, *, max_chars: int = 40) -> str:
    """Short, filesystem-safe tag that stays unique across episodes.

    ``ep_20261119_001122_deadbeef`` -> ``ep_20261119_001122_deadbeef`` when it
    fits; long ids are truncated and suffixed with a hash of the full id.
    """

    text = str(episode_id or "episode")
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    safe = _safe(text)
    if len(safe) <= max_chars:
        return f"{safe}_{digest}"
    return f"{safe[:max_chars]}_{digest}"


@dataclass
class EpisodeIdSpace:
    """Mints ids for one episode; also tracks uniqueness of what it minted."""

    episode_id: str
    run_id: str | None = None
    schema_version: str = ID_SCHEMA_VERSION
    tag: str = field(init=False)
    _seen: dict[str, set[str]] = field(default_factory=dict, init=False)
    _counters: dict[tuple[str, int], int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.tag = episode_tag(self.episode_id)

    # -- components ----------------------------------------------------
    def loop_step_id(self, step: int) -> str:
        return f"s{int(step):04d}"

    def attempt_id(self, step: int, attempt: int) -> str:
        return f"att_{self.tag}_s{int(step):04d}_a{int(attempt):02d}"

    # -- concrete artefacts -------------------------------------------
    def snapshot_id(self, step: int, map_version: int) -> str:
        return self._register("snapshot", f"snap_{self.tag}_s{int(step):04d}_m{int(map_version):04d}")

    def decision_id(self, step: int, attempt: int) -> str:
        return self._register(
            "decision", f"dec_{self.tag}_s{int(step):04d}_a{int(attempt):02d}"
        )

    def decision_id_auto(self, step: int) -> str:
        """Mint a decision id for a re-decision that has no attempt slot."""

        key = ("decision", int(step))
        index = self._counters.get(key, 10)
        self._counters[key] = index + 1
        return self._register(
            "decision", f"dec_{self.tag}_s{int(step):04d}_x{index:02d}"
        )

    def observation_id(self, step: int, simulation_frame_id: int) -> str:
        return self._register(
            "observation", f"obs_{self.tag}_s{int(step):04d}_f{int(simulation_frame_id):06d}"
        )

    def frame_id(self, simulation_frame_id: int) -> str:
        return f"frm_{int(simulation_frame_id):06d}"

    def execution_id(self, step: int, index: int | None = None) -> str:
        """Mint an execution id; index defaults to a per-step counter."""

        if index is None:
            counters = self._counters.setdefault(("execution", int(step)), 0)
            index = counters
            self._counters[("execution", int(step))] = counters + 1
        return self._register(
            "execution", f"exe_{self.tag}_s{int(step):04d}_{int(index):02d}"
        )

    def map_version_id(self, kind: str, version: int) -> str:
        return f"map_{_safe(kind)}_v{int(version):06d}"

    def step_dir_name(self, step: int) -> str:
        return f"step_{int(step):04d}"

    def record_relpath(self, step: int, name: str) -> str:
        return f"steps/{self.step_dir_name(step)}/{name}"

    # -- bookkeeping ---------------------------------------------------
    def _register(self, kind: str, value: str) -> str:
        bucket = self._seen.setdefault(kind, set())
        if value in bucket:
            raise ValueError(f"duplicate {kind} id: {value}")
        bucket.add(value)
        return value

    def seen(self, kind: str) -> tuple[str, ...]:
        return tuple(sorted(self._seen.get(kind, ())))

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "tag": self.tag,
        }


def assert_unique(values: Iterable[str], *, what: str = "id") -> list[str]:
    """Return duplicates in ``values`` (empty list means all unique)."""

    seen: set[str] = set()
    dupes: list[str] = []
    for value in values:
        if value in seen and value not in dupes:
            dupes.append(value)
        seen.add(value)
    return dupes
