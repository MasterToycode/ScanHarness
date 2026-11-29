"""Runtime facade that ties the version system to one live episode.

The harness owns exactly one :class:`VersioningRuntime` when
``versioning.enabled`` is true.  It is built from the same config layer as the
other optional modules and returns ``None`` when disabled, so the legacy path
never sees it.

Ordering (Batch 2A M2):

* ``commit_map_content`` runs *after* the simulator fused the frame — the
  tracker diffs the live ``TargetEnvMap`` arrays;
* ``observe_evidence`` runs *after* the belief update, i.e. after the fusion
  commit, and records the dependency versions it was computed against;
* ``next_snapshot`` allocates the episode-local ordinal before the snapshot is
  built, so identity is unique even when the map content is unchanged;
* ``check_stale`` is the only place that may turn a decision into a rejection.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import VersioningConfig
from .contracts import (
    AVAILABLE,
    CommittedVersions,
    StateFingerprint,
    StaleReport,
    VersionVector,
)
from .evidence_version import EvidenceDeps, EvidenceDerivation, EvidenceVersionTracker, fields_from_arrays
from .map_content import MapContentTracker
from .pool import PoolCommitResult, PoolRevisionManager
from .snapshot_identity import SnapshotOrdinalAllocator
from .stale import DecisionBasis, StaleDecisionGuard
from .state_fingerprint import StateFingerprinter
from .step_versions import build_step_versions, build_vector, compose_snapshot_id, write_step_versions


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class VersioningRuntime:
    config: VersioningConfig
    episode_id: str
    run_id: str
    session_dir: Path
    target_env: Any = None
    tracker: MapContentTracker | None = None
    evidence_tracker: EvidenceVersionTracker | None = None
    pool: PoolRevisionManager | None = None
    allocator: SnapshotOrdinalAllocator | None = None
    guard: StaleDecisionGuard | None = None
    env_store: Any = None
    fingerprinter: StateFingerprinter = field(default_factory=StateFingerprinter)
    committed: CommittedVersions | None = None
    state_version: int = 0
    current_snapshot_id: str | None = None
    current_ordinal: int | None = None
    last_derivation: EvidenceDerivation | None = None
    last_stale: StaleReport | None = None
    last_environment: Any = None
    step_records: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ build
    def start(self) -> "VersioningRuntime":
        self.tracker = MapContentTracker(self.config, record_indices=bool(self.config.record_indices))
        self.tracker.attach(self.target_env)
        self.evidence_tracker = EvidenceVersionTracker(
            self.config, evidence_config=dict(self.config.evidence_config)
        )
        self.pool = PoolRevisionManager(self.config, episode_id=self.episode_id)
        self.allocator = SnapshotOrdinalAllocator(
            self.session_dir,
            episode_id=self.episode_id,
            run_id=self.run_id,
            use_lock=bool(self.config.ordinal_lock),
        )
        self.allocator.load()
        self.guard = StaleDecisionGuard(self.config)
        if self.config.env_store:
            from .env_store import EnvironmentMapStore

            self.env_store = EnvironmentMapStore(
                self.session_dir / "environments",
                episode_id=self.episode_id,
                checkpoint_every=int(self.config.env_checkpoint_every),
            )
        return self

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Release the ordinal lock (idempotent; the episode is over or restarted)."""

        if self.allocator is not None:
            self.allocator.release()

    # --------------------------------------------------------------- M2-A
    def commit_map_content(self, target_env: Any = None) -> CommittedVersions:
        assert self.tracker is not None
        env = target_env if target_env is not None else self.target_env
        staged = self.tracker.probe(env)
        committed = self.tracker.commit(staged, target_env=env)
        self.committed = committed
        return committed

    # --------------------------------------------------------------- M2-E
    def persist_environment(self, target_env: Any = None) -> Any:
        """Persist the environment map for the current ``env_content_version``.

        Checkpoints at version 0 / every ``env_checkpoint_every``; other versions
        are deltas (incremental diff against the last persisted baseline).
        No-op when the env store feature is off.
        """

        if self.env_store is None or self.tracker is None:
            return None
        env = target_env if target_env is not None else self.target_env
        if env is None:
            return None
        occupancy = getattr(env, "env", None)
        if occupancy is None:
            return None
        version = int(self.tracker.env_content_version)
        self.env_store.load_index()
        existing = self.env_store.get_record(version)
        if existing is not None:
            # The environment did not change: no new version, no duplicate file.
            return existing
        every = max(1, int(self.config.env_checkpoint_every))
        force = version == 0 or (version % every == 0)
        saved = self.env_store.save(occupancy, version=version, force_checkpoint=force)
        self.last_environment = saved
        return saved

    # --------------------------------------------------------------- M2-B
    @staticmethod
    def evidence_fields(evidence: Any) -> dict[str, Any]:
        """Derive the five contract fields from a ``ReconstructionEvidenceSnapshot``."""

        patches = tuple(getattr(evidence, "patches", ()) or ())
        aggregates = getattr(evidence, "aggregates", {}) or {}

        def aggregate(name: str) -> float | None:
            metric = aggregates.get(name)
            if metric is None:
                return None
            value = getattr(metric, "value", None)
            return None if value is None else float(value)

        directions = aggregate("direction_coverage")
        return {
            "observation_count_by_patch": tuple(int(getattr(p, "voxel_count", 0) or 0) for p in patches),
            "observed_directions": None if directions is None else round(directions, 6),
            "completeness_score": aggregate("completeness_score"),
            "boundary_fraction": aggregate("boundary_fraction"),
            "sample_counts_by_patch": {
                str(getattr(p, "patch_id", "")): float(getattr(p, "voxel_count", 0) or 0) for p in patches
            },
        }

    def observe_evidence(self, evidence: Any, *, frame_id: str | None = None) -> EvidenceDerivation:
        assert self.evidence_tracker is not None and self.tracker is not None
        deps = EvidenceDeps(
            map_content_version=self.tracker.map_content_version,
            env_content_version=self.tracker.env_content_version,
        )
        derivation = self.evidence_tracker.derive(
            self.evidence_fields(evidence), deps=deps, frame_id=frame_id
        )
        self.last_derivation = derivation
        return derivation

    # --------------------------------------------------------------- M2-C
    def commit_pool(self, candidates: Sequence[Any], *, limit: int | None = None) -> PoolCommitResult:
        assert self.pool is not None
        return self.pool.commit(candidates, limit=limit)

    def next_snapshot(self, *, step: int, map_version: int) -> tuple[str, int]:
        assert self.allocator is not None and self.tracker is not None and self.pool is not None
        ordinal = self.allocator.reserve()
        snapshot_id = compose_snapshot_id(
            step=step,
            map_version=int(map_version),
            map_content_version=self.tracker.map_content_version,
            candidate_pool_version=self.pool.pool_version,
            ordinal=ordinal,
        )
        self.current_snapshot_id = snapshot_id
        self.current_ordinal = ordinal
        return snapshot_id, ordinal

    def commit_snapshot(self, ordinal: int | None = None) -> None:
        if self.allocator is None:
            return
        value = self.current_ordinal if ordinal is None else ordinal
        if value is not None:
            self.allocator.commit(int(value))

    # --------------------------------------------------------------- M2-D
    def fingerprint(self, observation: Any, *, decision_step: int | None = None) -> StateFingerprint:
        """Fingerprint an ``ObservationBundle`` (or a bare ``SensorFrame``).

        The loop passes the platform ``ObservationBundle``: base pose and joint
        positions live on ``observation.robot`` (``joint_positions_rad``), the
        camera pose on ``sensor.poses.actual``, validity on the sensor frame.
        A missing field makes the fingerprint UNKNOWN (fail-closed), never a
        fabricated default.
        """

        sensor = getattr(observation, "sensor", None)
        if sensor is None and hasattr(observation, "poses"):
            sensor = observation
        robot = getattr(observation, "robot", None)
        poses = getattr(sensor, "poses", None) if sensor is not None else None
        camera = getattr(poses, "actual", None) if poses is not None else None
        if camera is None:
            camera = getattr(observation, "camera_pose", None)
        joints = getattr(robot, "joint_positions_rad", None) if robot is not None else None
        if joints is None:
            joints = getattr(robot, "joint_positions", None)
        depth_ratio = getattr(sensor, "depth_valid_ratio", None) if sensor is not None else None
        if depth_ratio is None and sensor is not None:
            depth = getattr(sensor, "depth", None)
            valid = getattr(sensor, "depth_valid_pixels", None)
            if depth is not None and valid is not None:
                total = int(np.asarray(depth).size)
                if total > 0:
                    depth_ratio = float(valid) / float(total)
        return self.fingerprinter.fingerprint(
            base_pose=getattr(robot, "base_pose", None) if robot is not None else None,
            joint_positions=joints,
            camera_pose=camera,
            observation_valid=getattr(sensor, "observation_valid", None) if sensor is not None else None,
            depth_valid_ratio=depth_ratio,
            decision_step=decision_step if decision_step is not None else getattr(observation, "decision_step", None),
        )

    def check_stale(
        self,
        basis: DecisionBasis,
        *,
        live_versions: VersionVector,
        live_state_fingerprint: str | None,
        decision_step: int,
        rebuild_count: int = 0,
    ) -> StaleReport:
        assert self.guard is not None
        report = self.guard.check(
            basis=basis,
            current_snapshot_id=str(self.current_snapshot_id or ""),
            live_versions=live_versions,
            live_state_fingerprint=live_state_fingerprint,
            decision_step=decision_step,
            rebuild_count=rebuild_count,
        )
        self.last_stale = report
        return report

    # -------------------------------------------------------------- versions
    def live_versions(
        self,
        *,
        map_version: int | None,
        state_version: int | None = None,
        env_version: int | None = None,
    ) -> VersionVector:
        """Live seven-version vector.

        ``env_version`` is the legacy environment counter owned by the world
        model.  When the caller cannot supply it the entry is reported as
        ``UNAVAILABLE`` instead of a fabricated ``0`` (contract rule: zero is
        not a stand-in for unknown).
        """
        assert self.tracker is not None
        evidence = self.evidence_tracker
        assert evidence is not None
        return build_vector(
            map_version=map_version,
            map_content_version=self.tracker.map_content_version,
            env_version=env_version,
            env_content_version=self.tracker.env_content_version,
            state_version=self.state_version if state_version is None else state_version,
            evidence_version=evidence.version,
            candidate_pool_version=self.pool.pool_version if self.pool is not None else None,
            evidence_available=self.last_derivation is None or self.last_derivation.availability == AVAILABLE,
            pool_available=self.pool is not None,
        )

    # ------------------------------------------------------------- recording
    def write_step(
        self,
        *,
        step: int,
        snapshot_id: str,
        map_version: int,
        directory: str | Path | None = None,
        env_version: int | None = None,
        **kwargs: Any,
    ) -> Path:
        payload = build_step_versions(
            episode_id=self.episode_id,
            run_id=self.run_id,
            step=step,
            snapshot_id=snapshot_id,
            ordinal=self.current_ordinal,
            versions=self.live_versions(map_version=map_version, env_version=env_version),
            committed=self.committed,
            **kwargs,
        )
        target = Path(directory) if directory is not None else self.session_dir / "versions"
        path = write_step_versions(target, payload)
        self.step_records.append(str(path))
        return path

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "snapshot_id": self.current_snapshot_id,
            "ordinal": self.current_ordinal,
            "map": None if self.tracker is None else self.tracker.snapshot(),
            "evidence": None if self.evidence_tracker is None else self.evidence_tracker.snapshot(),
            "pool": None if self.pool is None else self.pool.snapshot(),
            "last_stale": None if self.last_stale is None else self.last_stale.as_dict(),
            "step_records": list(self.step_records),
            "written_utc": _utc_now(),
        }
