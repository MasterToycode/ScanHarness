"""Container for the three layers: target map, environment map, robot state.

Versions are the contract
-------------------------
* ``map_version``  -- owned by ``BeliefMap``; advances when a frame is accepted
* ``env_version``  -- owned by ``EnvironmentMapAdapter``; advances when the
  environment map changed
* ``state_version``-- owned here; advances on every observation we ingest
* ``evidence_version`` -- the ``map_version`` the evidence snapshot was computed
  against (equal by construction when built right after fusion; recorded, not
  assumed)

The model is deliberately thin: it never fuses depth, never plans, never reads
ground truth.  It assembles summaries and keeps the versions honest.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from .types import (
    WORLD_SCHEMA_VERSION,
    EnvironmentLayerSnapshot,
    RobotSensorState,
    TargetLayerSnapshot,
    WorldState,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _points_in(observation: Any) -> int:
    cloud = getattr(observation, "accumulated_target_cloud", None)
    if cloud is None:
        return 0
    try:
        return int(cloud.reshape(-1, 3).shape[0])
    except Exception:  # pragma: no cover - defensive for odd containers
        return 0


@dataclass
class WorldModelConfig:
    max_regions: int = 12
    max_frontiers: int = 24
    max_patches: int = 24


class WorldModel:
    """Keeps one :class:`WorldState` per observation."""

    def __init__(
        self,
        *,
        episode_id: str,
        run_id: str,
        belief: Any,
        env_adapter: Any,
        chain: Any = None,
        config: WorldModelConfig | None = None,
    ) -> None:
        if belief is None:
            raise ValueError("WorldModel needs a BeliefMap")
        if env_adapter is None:
            raise ValueError("WorldModel needs an EnvironmentMapAdapter")
        self.episode_id = str(episode_id)
        self.run_id = str(run_id)
        self.belief = belief
        self.env = env_adapter
        self.chain = chain
        self.config = config or WorldModelConfig()
        self._state_version = 0
        self._last: WorldState | None = None
        self._last_observation_id: str | None = None

    # ------------------------------------------------------------- properties
    @property
    def map_version(self) -> int:
        return int(self.belief.map_version)

    @property
    def env_version(self) -> int:
        return int(getattr(self.env, "version", 0) or 0)

    @property
    def state_version(self) -> int:
        return int(self._state_version)

    @property
    def last_state(self) -> WorldState | None:
        return self._last

    # ----------------------------------------------------------------- update
    def update_from_observation(
        self,
        observation: Any,
        *,
        evidence: Any | None = None,
        decision_step: int = 0,
        pointcloud_ref: str | None = None,
        execution: Any | None = None,
        commanded_pose: Any | None = None,
        frame_age_steps: int | None = None,
        notes: tuple[str, ...] = (),
    ) -> WorldState:
        """Ingest one observation bundle and return the current world state."""

        from .robot_state import build_robot_sensor_state  # lazy: wraps m2b objects
        from .target_layer import build_target_layer

        refresh = getattr(self.env, "refresh", None)
        if callable(refresh):
            refresh()

        self._state_version += 1
        accumulated = _points_in(observation)
        target = build_target_layer(
            self.belief,
            evidence=evidence,
            pointcloud_ref=pointcloud_ref,
            accumulated_points=accumulated,
            max_regions=self.config.max_regions,
            max_frontiers=self.config.max_frontiers,
            max_patches=self.config.max_patches,
            notes=notes,
        )
        environment: EnvironmentLayerSnapshot = self.env.snapshot()
        if notes:
            environment = replace(environment, notes=tuple(environment.notes) + tuple(notes))
        robot_sensor: RobotSensorState = build_robot_sensor_state(
            observation,
            chain=self.chain,
            commanded_pose=commanded_pose,
            execution=execution,
            frame_age_steps=frame_age_steps,
            state_version=self._state_version,
        )

        evidence_version = int(
            getattr(evidence, "map_version", self.map_version)
            if evidence is not None
            else self.map_version
        )
        state_notes = list(notes)
        if evidence is None:
            state_notes.append("evidence snapshot missing: evidence_version falls back to map_version")
        if evidence_version != self.map_version:
            state_notes.append(
                f"evidence_version={evidence_version} differs from map_version={self.map_version}"
            )

        state = WorldState(
            schema_version=WORLD_SCHEMA_VERSION,
            episode_id=self.episode_id,
            run_id=self.run_id,
            decision_step=int(decision_step),
            map_version=self.map_version,
            env_version=self.env_version,
            state_version=self._state_version,
            evidence_version=evidence_version,
            updated_utc=_utc_now(),
            target=target,
            environment=environment,
            robot_sensor=robot_sensor,
            notes=tuple(state_notes),
        )
        self._last = state
        return state

    def summary(self) -> dict[str, Any]:
        """Cheap status for logs and the session manifest."""

        state = self._last
        if state is None:
            return {
                "map_version": self.map_version,
                "env_version": self.env_version,
                "state_version": self.state_version,
                "available": False,
            }
        return {
            "map_version": state.map_version,
            "env_version": state.env_version,
            "state_version": state.state_version,
            "evidence_version": state.evidence_version,
            "available": True,
            "target_surface": state.target.surface_voxels,
            "env_occupied": state.environment.occupied_voxels,
            "env_unknown_fraction": state.environment.unknown_fraction,
        }


__all__ = ["WorldModel", "WorldModelConfig"]
