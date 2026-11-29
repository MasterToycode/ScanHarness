"""Unified world model for M3-2.2 (three layers, three versions).

Import order matters: :mod:`agent_harness.world.types` is dependency-free and is
safe to import from anywhere.  The layer adapters import the harness/Simulator
objects they wrap, so they are imported lazily by the modules that need them.
"""

from .types import (
    LAYER_ENVIRONMENT,
    LAYER_ROBOT,
    LAYER_TARGET,
    STATUS_AVAILABLE,
    STATUS_DEGRADED,
    STATUS_UNAVAILABLE,
    WORLD_SCHEMA_VERSION,
    EnvironmentLayerSnapshot,
    FrontierSummary,
    LayerMeta,
    PatchSummary,
    RobotSensorState,
    TargetLayerSnapshot,
    WorldState,
)

__all__ = [
    "WORLD_SCHEMA_VERSION",
    "LAYER_TARGET",
    "LAYER_ENVIRONMENT",
    "LAYER_ROBOT",
    "STATUS_AVAILABLE",
    "STATUS_DEGRADED",
    "STATUS_UNAVAILABLE",
    "LayerMeta",
    "FrontierSummary",
    "PatchSummary",
    "TargetLayerSnapshot",
    "EnvironmentLayerSnapshot",
    "RobotSensorState",
    "WorldState",
]
