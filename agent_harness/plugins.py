"""Optional-module factories.

Every factory returns ``None`` when its module is disabled.  Callers must treat
``None`` as "feature off" and keep the legacy path untouched — this is the
single mechanism behind the M3-1 "plugins off == old behaviour" guarantee.

Imports of the real modules happen *inside* the factories so that

* ``import agent_harness`` never drags in NumPy-heavy or simulator code, and
* a partially built harness still imports cleanly during development.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .config import HarnessConfig


def project_root() -> Path:
    """Repository root (the directory that contains ``agent_harness/``)."""
    return Path(__file__).resolve().parent.parent


def resolve_memory_root(config: HarnessConfig) -> Path:
    """Memory root: env override wins, otherwise ``<repo>/<memory_root>``.

    ``AGENT_HARNESS_MEMORY_ROOT`` exists so tests can point the memory layer at
    a temporary directory; production runs never set it.
    """
    override = os.environ.get("AGENT_HARNESS_MEMORY_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / config.memory_root


def build_belief_map(config: HarnessConfig, *, target_env, map_version: int = 0):
    if not config.belief_map_enabled:
        return None
    from .belief import BeliefMap
    from .regions import region_grid_for_profile

    grid = region_grid_for_profile(config.region_profile)
    return BeliefMap(target_env=target_env, region_grid=grid, map_version=int(map_version))


def build_memory(config: HarnessConfig, *, episode_id: str, run_id: str):
    if not config.persistent_memory_enabled:
        return None
    from .memory import PersistentMemory

    return PersistentMemory(resolve_memory_root(config), episode_id=episode_id, run_id=run_id)


def build_state(config: HarnessConfig, *, run_id: str, episode_id: str, memory=None):
    if not config.agent_state_enabled:
        return None
    from .state import AgentStateManager

    return AgentStateManager(run_id=run_id, episode_id=episode_id, memory=memory)


def build_trace(config: HarnessConfig, *, episode_id: str, memory_root: Path | None = None):
    if not config.trace_enabled:
        return None
    from .trace import ExecutionTrace

    root = memory_root if memory_root is not None else resolve_memory_root(config)
    return ExecutionTrace(root, episode_id=episode_id)


def build_tools(config: HarnessConfig, *, belief, state, memory=None, renderer=None):
    if not config.enabled:
        return None
    from .tools import AgentToolInterface

    return AgentToolInterface(belief=belief, state=state, memory=memory, renderer=renderer)


def build_completion_controller(config: HarnessConfig):
    if not config.completion_enabled:
        return None
    from .completion import ConservativeCompletionController

    return ConservativeCompletionController(
        allow_complete=bool(config.section("completion_controller").get("allow_stop_complete", False))
    )


def build_viewpoint_provider(config: HarnessConfig, *, target_env=None, planner=None):
    """Return the *contract* provider; no new global planner exists in M3-1."""
    if not config.global_viewpoint_enabled:
        return None
    from .viewpoint import LegacyPoolViewpointProvider

    return LegacyPoolViewpointProvider(target_env=target_env, planner=planner)


def build_evidence(config: HarnessConfig, *, episode_id: str, run_id: str):
    """M3-2 evidence builder (quality/exploration metrics), or ``None``.

    Disabled by default.  The builder only reads the belief map; enabling it
    cannot change fusion, motion or the legacy scan behaviour.
    """
    if not config.reconstruction_evidence_enabled:
        return None
    from .evidence.builder import EvidenceBuilder

    return EvidenceBuilder(
        episode_id=episode_id,
        run_id=run_id,
        patch_size_m=config.evidence_patch_size_m,
        max_patches=config.evidence_max_patches,
        enable_reliability=bool(
            config.section("reconstruction_evidence").get("reliability", True)
        ),
    )


def build_evidence_sidecar(config: HarnessConfig, *, episode_id: str, memory_root: Path | None = None):
    """Versioned evidence sidecar under the memory root, or ``None``."""
    if not config.evidence_sidecar_enabled:
        return None
    from .evidence.sidecar import EvidenceSidecar

    root = memory_root if memory_root is not None else resolve_memory_root(config)
    return EvidenceSidecar(root, episode_id=episode_id)


def build_world_model(config: HarnessConfig, *, episode_id: str, run_id: str, belief, target_env, chain=None):
    """M3-2.2 three-layer world model, or ``None`` when disabled."""
    if not config.world_model_enabled:
        return None
    from .world.env_map import EnvironmentMapAdapter
    from .world.world_state import WorldModel, WorldModelConfig

    limits = config.world_limits
    adapter = EnvironmentMapAdapter(target_env)
    return WorldModel(
        episode_id=episode_id,
        run_id=run_id,
        belief=belief,
        env_adapter=adapter,
        chain=chain,
        config=WorldModelConfig(
            max_regions=limits["max_regions"],
            max_frontiers=limits["max_frontiers"],
            max_patches=limits["max_patches"],
        ),
    )


def build_snapshot_builder(config: HarnessConfig, *, episode_id: str, run_id: str, renderer=None):
    """Frozen ScanStateSnapshot builder, or ``None`` when disabled."""
    if not config.scan_state_enabled:
        return None
    from .world.snapshot import SnapshotBuilder

    limits = config.snapshot_limits
    return SnapshotBuilder(
        episode_id,
        run_id,
        max_patches=limits["max_patches"],
        max_frontiers=limits["max_frontiers"],
        max_candidates=limits["max_candidates"],
        max_history=limits["max_history"],
        attachments_enabled=config.attachments_enabled,
        attachment_renderer=renderer,
    )


def build_session(config: HarnessConfig, *, episode_id: str, run_id: str):
    """Per-episode session directory with manifest links, or ``None``."""
    if not config.session_enabled:
        return None
    from .world.session import ScanSession

    return ScanSession(project_root() / config.session_root, episode_id=episode_id, run_id=run_id)


def build_viewpoint_manager(config: HarnessConfig, *, provider, limit: int | None = None):
    """Global viewpoint manager over the M3-2 candidate provider."""
    if not config.module_enabled("candidate_provider"):
        return None
    from .viewpoint_manager import GlobalViewpointManager

    return GlobalViewpointManager(provider, limit=limit or int(config.section("candidate_provider").get("max_candidates", 72)))


def build_snapshot_policy(config: HarnessConfig, *, kind: str, **kwargs):
    """Snapshot-space policy (mock_vlm / mock_agent / greedy)."""
    from .policies_v2 import make_snapshot_policy

    return make_snapshot_policy(kind, **kwargs)


# -- M4-2.2A experiment persistence -----------------------------------------
def build_id_space(config: HarnessConfig, *, episode_id: str, run_id: str = ""):
    """Server-side identifier space for one episode (never agent-named)."""
    if not config.recording_enabled:
        return None
    from .recording.ids import EpisodeIdSpace

    return EpisodeIdSpace(episode_id=episode_id, run_id=run_id or None)


def build_map_store(config: HarnessConfig, *, episode_id: str):
    """Episode-scoped versioned map store (checkpoints + deltas)."""
    if not config.recording_enabled:
        return None
    from .recording.map_store import EpisodeMapStore

    options = config.recording_options
    return EpisodeMapStore(
        project_root() / options["root"],
        episode_id,
        checkpoint_every=int(options["checkpoint_every"]),
    )


def build_step_recorder(config: HarnessConfig, *, episode_id: str, run_id: str, root, ids=None, map_store=None):
    """Unified A–F per-step recorder writing under ``root``."""
    if not config.recording_enabled:
        return None
    from .recording.step_recorder import StepRecorder

    return StepRecorder(
        root,
        episode_id=episode_id,
        run_id=run_id,
        ids=ids,
        map_store=map_store,
    )


def build_integrity_validator(config: HarnessConfig, *, episode_id: str, root, session=None, map_store=None):
    """Content-level session verifier producing session_integrity_report.json."""
    if not config.recording_enabled:
        return None
    from .recording.integrity import SessionIntegrityValidator

    return SessionIntegrityValidator(
        root,
        episode_id=episode_id,
        session=session,
        map_store=map_store,
    )


def build_quality_pipeline(config: HarnessConfig):
    """M4-2.2B per-frame observation-quality pipeline (sensor/geometric/cross-view)."""
    if not config.observation_quality_enabled:
        return None
    from .quality.contracts import QualityConfig
    from .quality.pipeline import QualityPipeline

    return QualityPipeline(QualityConfig(**config.observation_quality_config))


def build_reliability_memory(config: HarnessConfig, *, episode_id: str = ""):
    """Sparse per-patch reliability memory; None when quality is disabled."""
    if not config.observation_quality_enabled:
        return None
    if not config.observation_quality_store_reliability:
        return None
    from .quality.contracts import QualityConfig
    from .quality.reliability import ReliabilityMemory

    return ReliabilityMemory(
        episode_id=episode_id,
        config=QualityConfig(**config.observation_quality_config),
    )


def build_quality_predictor(config: HarnessConfig):
    """Candidate-quality predictor used for shadow scoring."""
    if not config.observation_quality_enabled:
        return None
    from .quality.predicted import predict_candidate_quality

    return predict_candidate_quality


def build_multiresolution_map(config: HarnessConfig, *, episode_id: str = ""):
    """M4-2.2C coarse+fine map; optional and disabled by default."""
    if not config.multiresolution_enabled:
        return None
    from .multires.map import MultiResolutionMap

    return MultiResolutionMap(episode_id=episode_id, **config.multiresolution_options)


def build_versioning_runtime(
    config: HarnessConfig,
    *,
    episode_id: str,
    run_id: str,
    target_env,
    session_dir,
):
    """Batch 2A version system; ``None`` unless ``versioning.enabled`` is true."""
    if not config.versioning_enabled:
        return None
    from .versioning import VersioningConfig, VersioningRuntime

    section = config.section("versioning")
    options = dict(section.options)
    options["enabled"] = True
    versioning_config = VersioningConfig.from_mapping(options)
    runtime = VersioningRuntime(
        config=versioning_config,
        episode_id=episode_id,
        run_id=run_id,
        session_dir=session_dir,
        target_env=target_env,
    )
    return runtime.start()


def describe(config: HarnessConfig) -> dict[str, Any]:
    """Human-readable plugin matrix, used by the demo guide and the entry script."""
    return {
        "harness_enabled": bool(config.enabled),
        "modules": {
            name: bool(config.module_enabled(name))
            for name in (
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
                "world_model",
                "scan_state",
                "decision",
                "session",
                "recording",
                "observation_quality",
                "multiresolution",
                "trace",
            )
        },
        "policy_type": config.policy_type,
        "region_profile": config.region_profile,
        "memory_root": config.memory_root,
        "stop_guard_mode": config.stop_guard_mode,
        "session_root": config.session_root,
        "recording": config.recording_options if config.recording_enabled else None,
    }
