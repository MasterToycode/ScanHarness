"""Harness orchestration: turn simulator frames into persistent agent memory.

``AgentHarness`` is the *only* place that knows about all modules at once.  It
never imports Isaac Sim: the simulator is passed in as the already-built
``TargetEnvMap`` (or any object with the same public query surface).

Order of operations for one fused observation
---------------------------------------------
1. build an :class:`ObservationRecord` from the observation bundle,
2. write Level-1 raw artifacts + metadata through ``PersistentMemory``,
3. submit the frame to ``BeliefMap`` (only when the observation is valid),
4. bump ``map_version`` exactly once per accepted update,
5. update ``AgentStateManager`` counters and last-known poses,
6. append ``TraceEvent`` records,
7. optionally write a Level-2 global-map snapshot every N observations.

When the harness is disabled every entry point returns immediately, so the
legacy M2-B4 loop keeps its exact behaviour, timing and artifacts.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import HarnessConfig
from .contracts import (
    DecisionSource,
    MapUpdateResult,
    ObservationRecord,
    TraceEvent,
    TraceEventType,
)
from .plugins import (
    build_belief_map,
    build_completion_controller,
    build_evidence,
    build_evidence_sidecar,
    build_memory,
    build_quality_pipeline,
    build_reliability_memory,
    build_state,
    build_tools,
    build_trace,
    build_versioning_runtime,
    build_viewpoint_provider,
    resolve_memory_root,
)


def _intrinsics_mapping(intrinsics) -> dict[str, float]:
    """Normalise the adapter's intrinsics into the plain dict the estimator wants."""

    if intrinsics is None:
        raise ValueError("intrinsics are required for observation quality")
    if isinstance(intrinsics, Mapping):
        return {k: float(v) for k, v in intrinsics.items()}
    payload = {}
    for key in ("fx", "fy", "cx", "cy", "width", "height"):
        value = getattr(intrinsics, key, None)
        if value is None and hasattr(intrinsics, "as_dict"):
            value = intrinsics.as_dict().get(key)
        if value is None:
            raise ValueError(f"intrinsics missing {key}")
        payload[key] = float(value)
    return payload


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class AgentHarness:
    """Optional, side-effect-owning wrapper around one scan episode."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        target_env,
        episode_id: str,
        run_id: str,
        anchor_episode_dir: str | None = None,
    ) -> None:
        self.config = config
        self.episode_id = episode_id
        self.run_id = run_id
        self.enabled = bool(config.enabled)
        self.anchor_episode_dir = anchor_episode_dir or config.anchor_episode_dir

        self.belief = build_belief_map(config, target_env=target_env)
        self.memory = build_memory(config, episode_id=episode_id, run_id=run_id)
        self.state = build_state(config, run_id=run_id, episode_id=episode_id, memory=self.memory)
        self.trace = build_trace(config, episode_id=episode_id, memory_root=resolve_memory_root(config))
        self.tools = build_tools(config, belief=self.belief, state=self.state, memory=self.memory)
        self.completion = build_completion_controller(config)
        self.viewpoint = build_viewpoint_provider(config, target_env=target_env)
        self.evidence = build_evidence(config, episode_id=episode_id, run_id=run_id)
        self.evidence_sidecar = build_evidence_sidecar(
            config, episode_id=episode_id, memory_root=resolve_memory_root(config)
        )
        self.last_evidence = None
        self.evidence_sidecar_path: str | None = None
        self._evidence_history: deque = deque(
            maxlen=max(1, int(config.section("reconstruction_evidence").get("history_observations", 6)))
        )
        self._evidence_error: str | None = None
        # M4-2.2B: optional per-frame observation quality + sparse reliability.
        self.quality_pipeline = build_quality_pipeline(config)
        self.reliability_memory = (
            build_reliability_memory(config, episode_id=episode_id)
            if self.quality_pipeline is not None
            else None
        )
        self.last_quality = None
        self.quality_error: str | None = None
        self._quality_history = deque(maxlen=8)
        self._quality_camera_history: deque = deque(maxlen=8)

        self.map_version = int(getattr(self.belief, "map_version", 0)) if self.belief else 0
        self.decision_step = 0
        self.motion_step = 0
        self.observation_count = 0
        self.valid_observation_count = 0
        self.invalid_observation_count = 0
        self._prev_point_count = 0
        self._last_observation_id: str | None = None
        self._started = False

        # Batch 2A: optional version system.  ``None`` keeps the legacy path.
        self._target_env = target_env
        session_dir = (
            Path(self.anchor_episode_dir)
            if self.anchor_episode_dir
            else resolve_memory_root(config) / "episodes" / episode_id
        )
        self.versioning = build_versioning_runtime(
            config,
            episode_id=episode_id,
            run_id=run_id,
            target_env=target_env,
            session_dir=session_dir,
        )

    # ------------------------------------------------------------------ setup
    def start(self, task: Mapping[str, Any] | None = None) -> None:
        if not self.enabled or self._started:
            return
        self._started = True
        if self.trace is not None:
            self.trace.append(
                TraceEvent(
                    event_id=self.trace.next_event_id(),
                    episode_id=self.episode_id,
                    decision_step=0,
                    event_type=TraceEventType.EPISODE_START,
                    timestamp=_utc_now(),
                    map_version_before=0,
                    map_version_after=self.map_version,
                    detail={
                        "run_id": self.run_id,
                        "task": dict(task or {}),
                        "config": self.config.as_dict(),
                        "anchor_episode_dir": self.anchor_episode_dir,
                    },
                )
            )
        if self.state is not None:
            self.state.save_checkpoint()

    def live_versions(self, env_version: int | None = None):
        """Current seven-version vector, or ``None`` when versioning is off.

        ``env_version`` belongs to the world model (legacy environment
        counter); the harness does not own an environment adapter, so the
        caller forwards the value it read from ``WorldState``.  Omitting it
        reports the entry as UNAVAILABLE rather than a fabricated zero.
        """
        if self.versioning is None:
            return None
        return self.versioning.live_versions(map_version=self.map_version, env_version=env_version)
    def on_observation(
        self,
        *,
        observation,
        action_result=None,
        action=None,
        decision=None,
        decision_source: DecisionSource | None = None,
        map_deltas: Mapping[str, int] | None = None,
    ) -> MapUpdateResult | None:
        """Record one captured frame.  Returns ``None`` when the harness is off."""
        if not self.enabled:
            return None

        action_type = _action_type(action)
        if action_result is not None and str(getattr(action_result, "execution_status", "")) == "OK":
            if action_type in ("MOVE_TO_VIEW", "MOVE_ARM", "MOVE_BASE", "SCAN"):
                self.motion_step += 1

        sensor = observation.sensor
        valid = bool(getattr(action_result, "observation_valid", sensor.observation_valid))
        index = self.observation_count
        observation_id = f"obs_{index + 1:06d}"
        self.observation_count += 1
        self._last_observation_id = observation_id

        record = self._build_record(
            observation,
            observation_id=observation_id,
            index=index,
            valid=valid,
            action_result=action_result,
        )

        if self.memory is not None:
            record = self.memory.save_observation(observation, record)

        update: MapUpdateResult | None = None
        before = int(self.map_version)
        versioning = self.versioning
        if versioning is not None:
            # Batch 2A M2-A: the simulator already fused this frame before the
            # harness sees it, so the content delta is committed here, once.
            versioning.state_version += 1
            versioning.commit_map_content(self._target_env)
            # Batch 2A M2-E: keep the environment map persistent (checkpoint /
            # delta) under the episode's session tree.
            try:
                versioning.persist_environment(self._target_env)
            except Exception as exc:  # noqa: BLE001 - persistence never kills a frame
                self.last_environment_error = f"{type(exc).__name__}: {exc}"
        # Legacy path: evidence describes the map *as it was before this frame
        # was fused* — decision-time knowledge, and it guarantees the cross-view
        # residual can never compare the current frame against itself.
        # Batch 2A path: evidence must be computed *after* the fusion commit, so
        # it describes the map the decision will actually see.
        evidence_snapshot = (
            None if versioning is not None else self._compute_evidence(sensor, observation_id=observation_id)
        )
        quality_report = (
            None
            if versioning is not None
            else self._compute_quality(
                sensor,
                observation,
                observation_id=observation_id,
                evidence_snapshot=evidence_snapshot,
            )
        )
        if self.belief is not None:
            update = self.belief.update_from_observation(
                observation,
                decision_step=self.decision_step,
                observation_id=observation_id,
                map_version_before=before,
                map_deltas=map_deltas,
            )
            if update.accepted:
                self.map_version = int(update.map_version)
                self.valid_observation_count += 1
            else:
                self.invalid_observation_count += 1
                self.map_version = before
        else:
            if valid:
                self.valid_observation_count += 1
            else:
                self.invalid_observation_count += 1

        if versioning is not None:
            # Post-fusion evidence (Batch 2A M2-B P0-2): the fusion commit has
            # landed above, so this snapshot describes the map a decision sees.
            evidence_snapshot = self._compute_evidence(sensor, observation_id=observation_id)
            if evidence_snapshot is not None:
                versioning.observe_evidence(evidence_snapshot, frame_id=str(observation_id))
            quality_report = self._compute_quality(
                sensor,
                observation,
                observation_id=observation_id,
                evidence_snapshot=evidence_snapshot,
            )

        if self.state is not None:
            self.state.record_observation(record, valid=valid)
            self.state.update_map_reference(self.map_version)
            self.state.update_camera_state(sensor.poses.actual)
            self.state.update_robot_state(observation.robot.base_pose)
            if action_result is not None:
                result_dict = (
                    action_result.as_dict() if hasattr(action_result, "as_dict") else dict(action_result)
                )
                # ``ActionResult`` has no action_type; pass it through so the
                # state manager can distinguish motion from capture/wait and
                # keep ``motion_step`` identical to the harness counter.
                result_dict = {**result_dict, "action_type": action_type}
                self.state.record_execution_result(
                    result_dict,
                    ok=str(getattr(action_result, "execution_status", "")) == "OK",
                )
            if self.belief is not None:
                unresolved = tuple(r.region_id for r in self.belief.get_unresolved_regions())
                self.state.set_unresolved_regions(unresolved)

        if self.trace is not None:
            self._trace_observation(record, sensor, observation, update, decision, decision_source, map_deltas)
            if update is not None:
                self.trace.append(
                    TraceEvent(
                        event_id=self.trace.next_event_id(),
                        episode_id=self.episode_id,
                        decision_step=self.decision_step,
                        event_type=(
                            TraceEventType.MAP_UPDATED if update.accepted else TraceEventType.OBSERVATION_REJECTED
                        ),
                        timestamp=_utc_now(),
                        observation_id=observation_id,
                        map_version_before=before,
                        map_version_after=self.map_version,
                        camera_pose=sensor.poses.actual,
                        robot_pose=observation.robot.base_pose,
                        actual_new_points=max(0, int(_point_count(observation.accumulated_target_cloud)) - self._prev_point_count),
                        observation_status="VALID" if valid else "INVALID",
                        decision_source=decision_source,
                        action_result=None if action_result is None else str(getattr(action_result, "execution_status", "")),
                        detail={
                            "update": update.as_dict(),
                            "sim_map_revision": None if map_deltas is None else map_deltas.get("sim_map_revision"),
                            "quality": _quality_dict(sensor),
                        },
                    )
                )

        self._prev_point_count = int(_point_count(observation.accumulated_target_cloud))

        if quality_report is not None:
            self._update_reliability(quality_report, evidence_snapshot=evidence_snapshot)

        if evidence_snapshot is not None:
            self._record_evidence(evidence_snapshot)
        if update is not None and update.accepted:
            self._remember_evidence_frame(sensor, observation_id=observation_id)

        if self.memory is not None and self.belief is not None:
            every = int(self.config.snapshot_every_n_observations)
            if every >= 1 and (self.observation_count % every == 0):
                self.memory.write_global_map(self.belief, map_version=self.map_version)

        if self.state is not None:
            self.state.save_checkpoint()

        return update

    # --------------------------------------------------------------- end hook
    def on_episode_end(self, *, termination: Mapping[str, Any] | None = None, evaluation: Mapping[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        if self.versioning is not None:
            self.versioning.close()
        if self.belief is not None and self.memory is not None:
            self.memory.write_global_map(self.belief, map_version=self.map_version)
        if self.state is not None:
            self.state.set_episode_status_from_termination(dict(termination or {}))
            self.state.save_checkpoint()
        if self.trace is not None:
            self.trace.append(
                TraceEvent(
                    event_id=self.trace.next_event_id(),
                    episode_id=self.episode_id,
                    decision_step=self.decision_step,
                    event_type=TraceEventType.EPISODE_END,
                    timestamp=_utc_now(),
                    map_version_before=self.map_version,
                    map_version_after=self.map_version,
                    detail={
                        "termination": dict(termination or {}),
                        # The evaluation dict is deliberately NOT persisted:
                        # it carries ground-truth coverage (gt_visible_coverage
                        # / gt_bottom_coverage) and this layer is GT-free by
                        # contract.  The platform recorder already stores it in
                        # runs/<episode>/episode.json.
                        "evaluation_persisted_by_runner": bool(evaluation),
                        "map_summary": None if self.belief is None else self.belief.get_map_summary().as_dict(),
                    },
                )
            )

    # ----------------------------------------------------------------- helpers
    def agent_state(self):
        if self.state is None:
            return None
        return self.state.snapshot()

    def map_summary(self):
        return None if self.belief is None else self.belief.get_map_summary()

    def _build_record(self, observation, *, observation_id: str, index: int, valid: bool, action_result) -> ObservationRecord:
        sensor = observation.sensor
        depth = np.asarray(sensor.depth, dtype=np.float64)
        finite = depth[np.isfinite(depth) & (depth > 0.0)]
        depth_range = (
            (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
        )
        k = sensor.intrinsics
        return ObservationRecord(
            observation_id=observation_id,
            episode_id=self.episode_id,
            index=index,
            timestamp=float(sensor.timestamp),
            decision_step=int(self.decision_step),
            simulation_frame_id=int(sensor.simulation_frame_id),
            camera_pose=sensor.poses.actual,
            pose_source="sim_actual_fk",
            robot_pose=getattr(observation.robot, "base_pose", None),
            joint_positions_rad=tuple(float(x) for x in np.asarray(observation.robot.joint_positions_rad).ravel()),
            intrinsics={
                "width": int(k.width),
                "height": int(k.height),
                "fx": float(k.fx),
                "fy": float(k.fy),
                "cx": float(k.cx),
                "cy": float(k.cy),
            },
            depth_range_m=depth_range,
            observation_quality=_quality_dict(sensor),
            semantic_status="available" if sensor.target_mask is not None else "missing",
            target_mask_source=str(sensor.target_mask_source),
            valid=bool(valid),
            invalid_reason=None if valid else sensor.invalid_reason,
            map_version_before=int(self.map_version),
            map_version_after=int(self.map_version),
            depth_valid_pixels=int(sensor.depth_valid_pixels),
            target_valid_pixels=int(sensor.target_valid_pixels),
            artifacts={},
        )

    def _trace_observation(self, record, sensor, observation, update, decision, decision_source, map_deltas) -> None:
        self.trace.append(
            TraceEvent(
                event_id=self.trace.next_event_id(),
                episode_id=self.episode_id,
                decision_step=self.decision_step,
                event_type=TraceEventType.OBSERVATION_CAPTURED if record.valid else TraceEventType.OBSERVATION_REJECTED,
                timestamp=_utc_now(),
                observation_id=record.observation_id,
                map_version_before=record.map_version_before,
                map_version_after=record.map_version_after,
                camera_pose=sensor.poses.actual,
                robot_pose=observation.robot.base_pose,
                actual_new_points=None,
                observation_status="VALID" if record.valid else "INVALID",
                decision_source=decision_source,
                action_result=None,
                detail={
                    "invalid_reason": record.invalid_reason,
                    "target_mask_source": record.target_mask_source,
                    "depth_valid_pixels": record.depth_valid_pixels,
                    "target_valid_pixels": record.target_valid_pixels,
                    "depth_range_m": list(record.depth_range_m),
                    "policy_reason": None if decision is None else str(getattr(decision, "reason", "")),
                    "sim_map_revision": None if map_deltas is None else map_deltas.get("sim_map_revision"),
                },
            )
        )

    def advance_decision_step(self) -> int:
        """Called by the instrumented simulator before each policy decision."""
        self.decision_step += 1
        return self.decision_step

    # ------------------------------------------------------- M3-2 evidence
    def _compute_quality(self, sensor, observation, *, observation_id: str, evidence_snapshot=None):
        """Assess this frame against the pre-fusion map; never raises."""

        if self.quality_pipeline is None:
            return None
        try:
            belief = self.belief
            target_map = getattr(belief, "target_map", None)
            patch_index = getattr(self.evidence, "patch_index", None)
            intrinsics = getattr(sensor, "intrinsics", None)
            if intrinsics is None and evidence_snapshot is not None:
                intrinsics = None
            pose = getattr(getattr(sensor, "poses", None), "mapping", None)
            if pose is None:
                pose = getattr(getattr(sensor, "poses", None), "actual", None)
            report = self.quality_pipeline.assess(
                observation_id=observation_id,
                frame_id=str(getattr(sensor, "simulation_frame_id", "")),
                decision_step=int(self.decision_step),
                map_version=int(self.map_version),
                depth=getattr(sensor, "depth", None),
                target_mask=getattr(sensor, "target_mask", None),
                intrinsics=_intrinsics_mapping(intrinsics),
                world_from_camera=pose,
                target_map=target_map,
                patch_index=patch_index,
                gate=getattr(sensor, "quality", None),
                past_camera_poses=tuple(self._quality_camera_history),
                current_camera_pose=pose,
                enable_geometric=True,
                enable_cross_view=bool(getattr(self.config, "observation_quality_cross_view", True)),
            )
        except Exception as exc:  # pragma: no cover - defensive
            self.quality_error = f"{type(exc).__name__}: {exc}"
            return None
        self.last_quality = report
        self.quality_error = None
        self._quality_history.append(report)
        if pose is not None:
            try:
                matrix = pose.matrix() if hasattr(pose, "matrix") else np.asarray(pose, dtype=float)
                self._quality_camera_history.append(np.asarray(matrix, dtype=float))
            except Exception:  # pragma: no cover - defensive
                pass
        return report

    def _update_reliability(self, report, *, evidence_snapshot=None) -> None:
        if self.reliability_memory is None:
            return
        try:
            self.reliability_memory.update(
                report,
                step=int(self.decision_step),
                map_version=int(self.map_version),
                evidence_version=int(getattr(evidence_snapshot, "map_version", self.map_version) or self.map_version),
                current_camera_pose=(
                    self._quality_camera_history[-1] if self._quality_camera_history else None
                ),
            )
        except Exception as exc:  # pragma: no cover - defensive
            self.quality_error = f"reliability: {type(exc).__name__}: {exc}"

    def _compute_evidence(self, sensor, *, observation_id: str):
        """Quality/exploration evidence for the pre-fusion map, or ``None``.

        Failures are swallowed (after being recorded in ``self._evidence_error``
        and the trace) because the evidence layer is optional: a metric bug must
        never abort a physical scan.
        """
        if self.evidence is None or self.belief is None:
            return None
        depth = getattr(sensor, "depth", None)
        if depth is None:
            return None
        depth = _target_only_depth(sensor, depth)
        args = _evidence_frame_args(sensor)
        if args is None:
            return None
        intrinsics, world_from_optical = args
        try:
            snapshot = self.evidence.build(
                target_map=self.belief.target_map,
                voxel_history=self.belief.voxel_history,
                map_version=int(self.map_version),
                observation_id=observation_id,
                decision_step=int(self.decision_step),
                current_depth_m=np.asarray(depth, dtype=np.float32),
                current_intrinsics=intrinsics,
                current_world_from_optical=world_from_optical,
                historical=tuple(self._evidence_history),
            )
        except Exception as exc:  # pragma: no cover - defensive
            self._evidence_error = f"{type(exc).__name__}: {exc}"
            return None
        self._evidence_error = None
        self.last_evidence = snapshot
        return snapshot

    def build_decision_evidence(
        self,
        observation,
        *,
        observation_id: str | None = None,
        exclude_current_from_history: bool = True,
    ):
        """Evidence for the **current** (post-fusion) map, for a decision step.

        Batch-1 computed evidence before fusion so a frame's depth could never be
        compared against its own freshly fused surface.  A live decision needs the
        opposite: the evidence must describe the map the agent is looking at.

        Both properties are kept by comparing the current frame's depth against
        *historical* frames only (``exclude_current_from_history`` drops the newest
        history entry, which is the frame that was just fused).  No ground truth is
        involved.  Returns ``None`` when the evidence layer is disabled or fails;
        the loop must then fall back to the batch-1 snapshot rather than invent one.
        """

        if self.evidence is None or self.belief is None:
            return None
        sensor = getattr(observation, "sensor", observation)
        depth = getattr(sensor, "depth", None)
        if depth is None:
            return None
        depth = _target_only_depth(sensor, depth)
        args = _evidence_frame_args(sensor)
        if args is None:
            return None
        intrinsics, world_from_optical = args
        history = tuple(self._evidence_history)
        if exclude_current_from_history and history:
            history = history[:-1]
        try:
            snapshot = self.evidence.build(
                target_map=self.belief.target_map,
                voxel_history=self.belief.voxel_history,
                map_version=int(self.map_version),
                observation_id=observation_id,
                decision_step=int(self.decision_step),
                current_depth_m=np.asarray(depth, dtype=np.float32),
                current_intrinsics=intrinsics,
                current_world_from_optical=world_from_optical,
                historical=history,
            )
        except Exception as exc:  # pragma: no cover - defensive
            self._evidence_error = f"{type(exc).__name__}: {exc}"
            return None
        self._evidence_error = None
        self.last_evidence = snapshot
        return snapshot

    def _remember_evidence_frame(self, sensor, *, observation_id: str) -> None:
        """Keep the last N fused frames so reliability can compare across views."""
        if self.evidence is None:
            return
        args = _evidence_frame_args(sensor)
        if args is None:
            return
        intrinsics, world_from_optical = args
        from .evidence.reliability import HistoricalObservation

        self._evidence_history.append(
            HistoricalObservation(
                observation_id=observation_id,
                depth_m=np.array(_target_only_depth(sensor, sensor.depth), dtype=np.float32, copy=True),
                intrinsics=intrinsics,
                world_from_optical=world_from_optical,
                target_mask=(
                    None
                    if getattr(sensor, "target_mask", None) is None
                    else np.array(sensor.target_mask, dtype=bool, copy=True)
                ),
            )
        )

    def _record_evidence(self, snapshot) -> None:
        """Persist the sidecar (when enabled) and trace a compact event."""
        if self.evidence_sidecar is not None:
            try:
                self.evidence_sidecar_path = self.evidence_sidecar.write(snapshot)
            except FileExistsError:
                # Same map_version twice (a frame that did not change the map):
                # the first snapshot for that version is authoritative.
                self.evidence_sidecar_path = None
            except ValueError as exc:
                self._evidence_error = f"sidecar: {exc}"
        if self.trace is None:
            return
        detail = {
            "map_version": int(snapshot.map_version),
            "patch_count": int(snapshot.patch_count),
            "surface_frontiers": len(snapshot.surface_frontiers),
            "unknown_frontiers": len(snapshot.unknown_frontiers),
            "unexplored_directions": len(snapshot.unexplored_view_directions),
            "candidate_potentials": len(snapshot.candidate_potentials),
            "unavailable_metrics": list(snapshot.unavailable_metrics),
            "computation_time_s": float(snapshot.computation_time_s),
            "frame_fingerprint": snapshot.frame_fingerprint,
            "sidecar_path": self.evidence_sidecar_path,
            "error": self._evidence_error,
        }
        self.trace.append(
            TraceEvent(
                event_id=self.trace.next_event_id(),
                episode_id=self.episode_id,
                decision_step=self.decision_step,
                event_type=TraceEventType.EVIDENCE_COMPUTED,
                timestamp=_utc_now(),
                map_version_before=int(snapshot.map_version),
                map_version_after=int(snapshot.map_version),
                detail=detail,
            )
        )


def _action_type(action) -> str:
    """DecisionAction enum value / raw action dataclass / None -> plain string."""
    if action is None:
        return ""
    raw = getattr(action, "action_type", action)
    return str(getattr(raw, "value", raw))


def _point_count(cloud) -> int:
    if cloud is None:
        return 0
    try:
        return int(np.asarray(cloud).reshape(-1, 3).shape[0])
    except Exception:
        return 0


def _world_from_optical(pose) -> np.ndarray | None:
    """4x4 ``world_from_camera_optical`` from a pose object, or ``None``.

    Accepts the M2-B ``Transform`` (``matrix()`` is ``T_to_from``), a raw 4x4
    array, or the ``as_dict()`` form used in episode records.
    """
    if pose is None:
        return None
    if isinstance(pose, Mapping):
        matrix = pose.get("matrix_to_from")
        if matrix is None:
            return None
        candidate = np.asarray(matrix, dtype=np.float64)
    else:
        matrix_fn = getattr(pose, "matrix", None)
        if callable(matrix_fn):
            try:
                candidate = np.asarray(matrix_fn(), dtype=np.float64)
            except Exception:
                return None
        else:
            try:
                candidate = np.asarray(pose, dtype=np.float64)
            except Exception:
                return None
    if candidate.shape != (4, 4) or not np.all(np.isfinite(candidate)):
        return None
    return candidate


def _target_only_depth(sensor, depth):
    """Zero non-target returns.

    The belief map fuses only target-masked pixels (the platform keeps
    environment returns in a separate map), so every evidence metric must use
    the same definition of "valid depth".  Passing the raw depth image would let
    reliability sample environment depth at a projected target pixel.
    """

    mask = getattr(sensor, "target_mask", None)
    array = np.asarray(depth, dtype=np.float32)
    if mask is None:
        return array
    mask_array = np.asarray(mask, dtype=bool)
    if mask_array.shape != array.shape:
        return array
    return np.where(mask_array, array, 0.0).astype(np.float32)


def _evidence_frame_args(sensor):
    """``(Intrinsics, world_from_optical)`` for the evidence layer, or ``None``."""
    try:
        from .evidence.reliability import Intrinsics

        k = sensor.intrinsics
        intrinsics = Intrinsics(
            fx=float(k.fx),
            fy=float(k.fy),
            cx=float(k.cx),
            cy=float(k.cy),
            width=int(k.width),
            height=int(k.height),
        )
        world = _world_from_optical(getattr(getattr(sensor, "poses", None), "actual", None))
        if world is None:
            return None
        return intrinsics, world
    except Exception:
        return None


def _quality_dict(sensor) -> dict[str, Any]:
    quality = getattr(sensor, "quality", None)
    if quality is None:
        return {}
    if hasattr(quality, "as_dict"):
        return dict(quality.as_dict())
    if isinstance(quality, Mapping):
        return dict(quality)
    return {}
