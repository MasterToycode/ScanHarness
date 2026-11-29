"""Configuration for the Batch 2A version system.

All switches default to ``False``.  When the master switch is off no tracker is
constructed and every call site takes the legacy path unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

EVIDENCE_CONFIG_DEFAULTS = (
    "patch_size_m",
    "max_patches",
    "boundary_fraction_threshold",
    "sample_count_target",
)


@dataclass(frozen=True)
class VersioningConfig:
    enabled: bool = False
    map_content: bool = False
    evidence_version: bool = False
    pool_version: bool = False
    snapshot_identity: bool = False
    stale_guard: bool = False
    env_store: bool = False
    step_versions: bool = False

    stale_rebuild_limit: int = 2
    env_checkpoint_every: int = 5
    ordinal_lock: bool = True
    #: Record changed voxel indices (needed for env deltas / audit trails).
    record_indices: bool = False
    #: Configuration values that actually feed the evidence computation.
    evidence_config: Mapping[str, Any] = field(default_factory=dict)
    #: Configuration keys whose values change the evidence computation.
    evidence_config_keys: tuple[str, ...] = field(default_factory=lambda: EVIDENCE_CONFIG_DEFAULTS)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "VersioningConfig":
        raw = dict(data or {})
        return cls(
            enabled=bool(raw.get("enabled", False)),
            map_content=bool(raw.get("map_content", False)),
            evidence_version=bool(raw.get("evidence_version", False)),
            pool_version=bool(raw.get("pool_version", False)),
            snapshot_identity=bool(raw.get("snapshot_identity", False)),
            stale_guard=bool(raw.get("stale_guard", False)),
            env_store=bool(raw.get("env_store", False)),
            step_versions=bool(raw.get("step_versions", False)),
            stale_rebuild_limit=int(raw.get("stale_rebuild_limit", 2)),
            env_checkpoint_every=max(1, int(raw.get("env_checkpoint_every", 5))),
            ordinal_lock=bool(raw.get("ordinal_lock", True)),
            record_indices=bool(raw.get("record_indices", False)),
            evidence_config=dict(raw.get("evidence_config") or {}),
            evidence_config_keys=tuple(raw.get("evidence_config_keys", EVIDENCE_CONFIG_DEFAULTS)),
        )

    def feature(self, name: str) -> bool:
        """A feature runs only when master and its own switch are both on."""
        if not self.enabled:
            return False
        return bool(getattr(self, name, False))

    def as_mapping(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "map_content": self.map_content,
            "evidence_version": self.evidence_version,
            "pool_version": self.pool_version,
            "snapshot_identity": self.snapshot_identity,
            "stale_guard": self.stale_guard,
            "env_store": self.env_store,
            "step_versions": self.step_versions,
            "stale_rebuild_limit": self.stale_rebuild_limit,
            "env_checkpoint_every": self.env_checkpoint_every,
            "ordinal_lock": self.ordinal_lock,
            "record_indices": self.record_indices,
            "evidence_config": dict(self.evidence_config),
            "evidence_config_keys": list(self.evidence_config_keys),
        }
