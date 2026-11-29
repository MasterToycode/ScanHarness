"""Configuration for the M3-1 Agent Harness.

Design constraints
------------------
* The harness is **off by default**.  ``HarnessConfig.disabled()`` is the
  default value everywhere, so importing this package never changes the
  behaviour of the legacy M2-B scan.
* Every optional module has its own ``enabled`` flag; a module can only run
  when both its own flag and the global ``enabled`` flag are true.
* The file layout mirrors the M3-1 spec (``belief_map``, ``persistent_memory``,
  ``agent_state``, ``observation_builder``, ``global_viewpoint``,
  ``completion_controller``, ``policy``, ``trace``) but is loaded from YAML
  with the standard library + PyYAML, which is already installed.
* Unknown keys are collected in :attr:`HarnessConfig.unknown_keys` instead of
  raising, so a future config can be read by an older harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

SECTION_NAMES = (
    "belief_map",
    "persistent_memory",
    "agent_state",
    "observation_builder",
    "global_viewpoint",
    "completion_controller",
    "reconstruction_evidence",
    "candidate_provider",
    "motion_backend",
    "stop_guard",
    "decision_loop",
    "decision_logging",
    "policy",
    "trace",
    "world_model",
    "scan_state",
    "decision",
    "session",
    "recording",
    "observation_quality",
    "multiresolution",
    "versioning",
)

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "memory_root": "agent_memory",
    "policy_type": "legacy_greedy",
    "region_profile": "generic",
    "snapshot_every_n_observations": 1,
    "anchor_episode_dir": None,
}


@dataclass(frozen=True)
class PluginSection:
    """One optional module: an enable flag plus free-form options."""

    enabled: bool = False
    options: Mapping[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.options.get(key, default)

    def as_dict(self) -> dict[str, Any]:
        return {"enabled": bool(self.enabled), "options": dict(self.options)}


@dataclass(frozen=True)
class HarnessConfig:
    """Resolved harness configuration."""

    enabled: bool = False
    memory_root: str = "agent_memory"
    policy_type: str = "legacy_greedy"
    region_profile: str = "generic"
    snapshot_every_n_observations: int = 1
    anchor_episode_dir: str | None = None
    sections: Mapping[str, PluginSection] = field(default_factory=dict)
    unknown_keys: tuple[str, ...] = ()
    source_path: str | None = None

    # -- construction --------------------------------------------------
    @classmethod
    def disabled(cls) -> "HarnessConfig":
        return cls(
            enabled=False,
            sections={
                name: PluginSection(False, {})
                for name in SECTION_NAMES
            },
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, source_path: str | None = None) -> "HarnessConfig":
        if not isinstance(data, Mapping):
            raise TypeError("config root must be a mapping")
        raw = dict(data.get("agent_harness", data))
        if not isinstance(raw, Mapping):
            raise TypeError("agent_harness must be a mapping")

        enabled = bool(raw.get("enabled", DEFAULTS["enabled"]))
        memory_root = _as_relative_path(raw.get("memory_root", DEFAULTS["memory_root"]), "memory_root")
        policy_type = str(raw.get("policy_type", DEFAULTS["policy_type"]))
        region_profile = str(raw.get("region_profile", DEFAULTS["region_profile"]))
        snapshot_every = int(
            raw.get("snapshot_every_n_observations", DEFAULTS["snapshot_every_n_observations"])
        )
        if snapshot_every < 1:
            raise ValueError("snapshot_every_n_observations must be >= 1")
        anchor = raw.get("anchor_episode_dir", DEFAULTS["anchor_episode_dir"])

        sections: dict[str, PluginSection] = {}
        unknown: list[str] = []
        for key, value in raw.items():
            if key in ("enabled", "memory_root", "policy_type", "region_profile",
                       "snapshot_every_n_observations", "anchor_episode_dir"):
                continue
            if key not in SECTION_NAMES:
                unknown.append(str(key))
                continue
            if isinstance(value, Mapping):
                sec = dict(value)
                sec_enabled = bool(sec.pop("enabled", False))
                sections[key] = PluginSection(sec_enabled, sec)
            else:
                # ``policy: legacy_greedy`` shorthand is accepted.
                sections[key] = PluginSection(bool(value), {} if not isinstance(value, str) else {"type": value})

        for name in SECTION_NAMES:
            sections.setdefault(name, PluginSection(False, {}))

        return cls(
            enabled=enabled,
            memory_root=memory_root,
            policy_type=str(sections["policy"].get("type", policy_type)),
            region_profile=str(sections["belief_map"].get("region_profile", region_profile)),
            snapshot_every_n_observations=snapshot_every,
            anchor_episode_dir=None if anchor is None else str(anchor),
            sections=sections,
            unknown_keys=tuple(sorted(unknown)),
            source_path=source_path,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "HarnessConfig":
        import yaml  # local import: the harness is optional

        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_mapping(data, source_path=str(p))

    @classmethod
    def load(cls, path: str | Path | None) -> "HarnessConfig":
        """Load from ``path`` when given, otherwise return the disabled default."""
        if path is None:
            return cls.disabled()
        return cls.from_yaml(path)

    # -- queries -------------------------------------------------------
    def section(self, name: str) -> PluginSection:
        if name not in SECTION_NAMES:
            raise KeyError(f"unknown harness section: {name}")
        return self.sections.get(name, PluginSection(False, {}))

    def module_enabled(self, name: str) -> bool:
        """A module runs only when the harness and the module are both on."""
        return bool(self.enabled) and bool(self.section(name).enabled)

    @property
    def belief_map_enabled(self) -> bool:
        return self.module_enabled("belief_map")

    @property
    def persistent_memory_enabled(self) -> bool:
        return self.module_enabled("persistent_memory")

    @property
    def agent_state_enabled(self) -> bool:
        return self.module_enabled("agent_state")

    @property
    def trace_enabled(self) -> bool:
        return self.module_enabled("trace")

    @property
    def completion_enabled(self) -> bool:
        return self.module_enabled("completion_controller")

    @property
    def global_viewpoint_enabled(self) -> bool:
        return self.module_enabled("global_viewpoint")

    @property
    def reconstruction_evidence_enabled(self) -> bool:
        """M3-2 quality/exploration evidence.  Off by default; additive only."""
        return self.module_enabled("reconstruction_evidence")

    @property
    def evidence_sidecar_enabled(self) -> bool:
        """Persist each evidence snapshot next to the M3-1 memory (sidecar)."""
        if not self.reconstruction_evidence_enabled:
            return False
        return bool(self.section("reconstruction_evidence").get("persist_sidecar", False))

    @property
    def versioning_enabled(self) -> bool:
        """Batch 2A version system (map/env content versions, stale guard)."""
        return self.module_enabled("versioning")

    @property
    def evidence_patch_size_m(self) -> float:
        size = float(self.section("reconstruction_evidence").get("patch_size_m", 0.15))
        if size <= 0.0:
            raise ValueError("reconstruction_evidence.patch_size_m must be positive")
        return size

    @property
    def evidence_max_patches(self) -> int:
        return max(1, int(self.section("reconstruction_evidence").get("max_patches", 256)))

    # -- M4-2.2B observation quality -----------------------------------
    @property
    def observation_quality_enabled(self) -> bool:
        """Per-frame sensor/geometric/cross-view quality.  Off by default."""

        return self.module_enabled("observation_quality")

    @property
    def observation_quality_patch_size_m(self) -> float:
        return float(self.section("observation_quality").options.get("patch_size_m", 0.15))

    @property
    def observation_quality_config(self) -> dict[str, Any]:
        """Only the estimator knobs (no plumbing keys)."""

        options = dict(self.section("observation_quality").options)
        for key in ("enabled", "patch_size_m", "cross_view", "store_reliability"):
            options.pop(key, None)
        return options

    @property
    def observation_quality_cross_view(self) -> bool:
        return bool(self.section("observation_quality").options.get("cross_view", True))

    @property
    def observation_quality_store_reliability(self) -> bool:
        return bool(self.section("observation_quality").options.get("store_reliability", True))

    # -- M4-2.2C multi-resolution reconstruction -----------------------
    @property
    def multiresolution_enabled(self) -> bool:
        return self.module_enabled("multiresolution")

    @property
    def multiresolution_options(self) -> dict[str, Any]:
        options = dict(self.section("multiresolution").options)
        options.pop("enabled", None)
        return options

    # -- M3-2.2 unified world model ------------------------------------
    @property
    def world_model_enabled(self) -> bool:
        return self.module_enabled("world_model")

    @property
    def scan_state_enabled(self) -> bool:
        return self.module_enabled("scan_state")

    @property
    def decision_enabled(self) -> bool:
        return self.module_enabled("decision")

    @property
    def session_enabled(self) -> bool:
        return self.module_enabled("session")

    @property
    def world_limits(self) -> dict[str, int]:
        sec = self.section("world_model")
        return {
            "max_regions": max(1, int(sec.get("max_regions", 12))),
            "max_frontiers": max(1, int(sec.get("max_frontiers", 24))),
            "max_patches": max(1, int(sec.get("max_patches", 24))),
        }

    @property
    def snapshot_limits(self) -> dict[str, int]:
        sec = self.section("scan_state")
        return {
            "max_patches": max(1, int(sec.get("max_patches", 24))),
            "max_frontiers": max(1, int(sec.get("max_frontiers", 24))),
            "max_candidates": max(1, int(sec.get("max_candidates", 48))),
            "max_history": max(0, int(sec.get("max_history", 8))),
        }

    @property
    def attachments_enabled(self) -> bool:
        if not self.scan_state_enabled:
            return False
        return bool(self.section("scan_state").get("attachments", False))

    @property
    def stop_guard_mode(self) -> str:
        mode = str(self.section("decision").get("stop_guard_mode", "enforce"))
        if mode not in ("shadow", "budget", "enforce"):
            raise ValueError(
                f"decision.stop_guard_mode must be shadow|budget|enforce: {mode!r}"
            )
        return mode

    @property
    def session_root(self) -> str:
        return _as_relative_path(
            self.section("session").get("root", "runs/m3_2_2"), "session.root"
        )

    # -- M4-2.2A experiment persistence --------------------------------
    @property
    def recording_enabled(self) -> bool:
        return self.module_enabled("recording")

    @property
    def recording_options(self) -> dict[str, Any]:
        sec = self.section("recording")
        return {
            "record_steps": bool(sec.get("record_steps", True)),
            "checkpoint_every": max(1, int(sec.get("checkpoint_every", 5))),
            "integrity_check": bool(sec.get("integrity_check", True)),
            "root": _as_relative_path(sec.get("root", "agent_memory"), "recording.root"),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "memory_root": self.memory_root,
            "policy_type": self.policy_type,
            "region_profile": self.region_profile,
            "snapshot_every_n_observations": self.snapshot_every_n_observations,
            "anchor_episode_dir": self.anchor_episode_dir,
            "sections": {name: self.sections[name].as_dict() for name in SECTION_NAMES},
            "unknown_keys": list(self.unknown_keys),
            "source_path": self.source_path,
        }


def _as_relative_path(value: Any, name: str) -> str:
    """Reject absolute / parent-escaping paths so memory stays inside the repo."""
    text = str(value).replace("\\", "/")
    p = Path(text)
    if p.is_absolute() or text.startswith("/") or ".." in p.parts:
        raise ValueError(f"{name} must be a relative path inside the project: {value!r}")
    return text
