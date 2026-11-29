"""M3-1 Agent Harness — an optional layer beside the M2-B4 scan stack.

Importing this package is cheap and side-effect free: it pulls in NumPy and the
project's own data types only.  Isaac Sim, Open3D and ``m2b.platform`` are
never imported here.

Public entry points
-------------------
``contracts``   frozen dataclasses/enums shared by every module
``config``      YAML configuration, disabled by default
``plugins``     optional-module factories (return ``None`` when disabled)
``harness``     :class:`AgentHarness`, the per-episode orchestrator
``adapters``    :class:`InstrumentedSimulator`, a no-op decorator for M2-B4

The feature modules (``belief``, ``regions``, ``memory``, ``state``, ``trace``,
``tools``, ``viewpoint``, ``completion``) are imported on demand so that a
disabled harness costs nothing at import time.
"""

from __future__ import annotations

from .config import HarnessConfig, PluginSection
from .contracts import (
    SCHEMA_VERSION,
    AgentStateSnapshot,
    CandidateView,
    CompletionBasis,
    CompletionReport,
    DecisionAction,
    DecisionSource,
    EpisodeStatus,
    MapSummary,
    MapUpdateResult,
    ObservationRecord,
    RegionStatus,
    RegionSummary,
    TraceEvent,
    TraceEventType,
    ValidationReport,
    ViewDecision,
    VoxelStatus,
)

__all__ = [
    "SCHEMA_VERSION",
    "AgentStateSnapshot",
    "CandidateView",
    "CompletionBasis",
    "CompletionReport",
    "DecisionAction",
    "DecisionSource",
    "EpisodeStatus",
    "HarnessConfig",
    "MapSummary",
    "MapUpdateResult",
    "ObservationRecord",
    "PluginSection",
    "RegionStatus",
    "RegionSummary",
    "TraceEvent",
    "TraceEventType",
    "ValidationReport",
    "ViewDecision",
    "VoxelStatus",
]
