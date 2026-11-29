"""Experiment persistence primitives introduced by M4-2.2A.

Public modules:

- :mod:`ids`     server-side identifier space (episode/step/attempt/decision...)
- :mod:`atomic`  atomic + hash-verified JSON/NPZ writes
- :mod:`schema`  on-disk layout of one recorded step
- :mod:`map_store` episode-scoped, versioned map checkpoints and deltas
- :mod:`step_recorder` unified A–F step recorder
- :mod:`integrity` content-level session verification
"""

from __future__ import annotations

from .ids import ID_SCHEMA_VERSION, EpisodeIdSpace, episode_tag
from .schema import STEP_RECORD_SCHEMA_VERSION

__all__ = [
    "ID_SCHEMA_VERSION",
    "STEP_RECORD_SCHEMA_VERSION",
    "EpisodeIdSpace",
    "episode_tag",
]
