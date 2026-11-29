"""Adapters that connect the harness to the *existing* scan stack.

Nothing in the M2-B4 path is modified: :class:`InstrumentedSimulator` is a
duck-typed decorator around the simulator used by ``run_scan_episode``.  The
legacy runner calls ``reset/observation/execute/update/terminated`` plus the
optional ``map_snapshot`` / ``execution_snapshot`` / ``evaluate`` hooks; every
one of those is forwarded verbatim, with the harness observing from the side.

The wrapper is only installed when the config enables the harness.  With
``agent_harness.enabled: false`` the entry script passes the raw simulator
straight to ``run_scan_episode`` and the object graph is byte-identical to
M2-B4.
"""

from __future__ import annotations

from typing import Any, Mapping

from .config import HarnessConfig
from .contracts import DecisionSource
from .harness import AgentHarness

_POLICY_SOURCE = {
    "legacy_greedy": DecisionSource.LEGACY_GREEDY,
    "local_greedy": DecisionSource.LEGACY_GREEDY,
    "fixed": DecisionSource.FIXED_VIEW,
    "fixed_view": DecisionSource.FIXED_VIEW,
    "mock_vlm": DecisionSource.MOCK_AGENT,
    "mock_agent": DecisionSource.MOCK_AGENT,
}


class InstrumentedSimulator:
    """Forward every simulator call; record fused frames into the harness."""

    def __init__(
        self,
        inner,
        config: HarnessConfig,
        *,
        episode_id: str,
        run_id: str,
        anchor_episode_dir: str | None = None,
    ) -> None:
        self._inner = inner
        self._config = config
        self._episode_id = episode_id
        self._run_id = run_id
        self._anchor = anchor_episode_dir
        self._source = _POLICY_SOURCE.get(str(config.policy_type), DecisionSource.EXTERNAL_AGENT)
        self._last_action = None
        self.harness: AgentHarness | None = None
        self._revision_before = 0
        self._last_frame_id: int | None = None

    # ------------------------------------------------------------- lifecycle
    def reset(self, task: Mapping[str, Any] | None = None):
        # Batch 2A: a repeated reset (loop restart) must release the previous
        # episode's ordinal lock before a new runtime claims it.
        if self.harness is not None and getattr(self.harness, "versioning", None) is not None:
            self.harness.versioning.close()
        sensor = self._inner.reset(task)
        target_env = getattr(self._inner, "target_env", None)
        if target_env is None:
            raise RuntimeError(
                "the instrumented simulator needs a public `target_env` (TargetEnvMap) "
                "on the wrapped simulator to attach a belief map"
            )
        self.harness = AgentHarness(
            self._config,
            target_env=target_env,
            episode_id=self._episode_id,
            run_id=self._run_id,
            anchor_episode_dir=self._anchor,
        )
        self.harness.start(dict(task or {}))
        # The bootstrap frame is fused inside reset(); record it as obs_000001.
        bundle = self._inner.observation()
        self._last_frame_id = _frame_id(bundle)
        self.harness.on_observation(observation=bundle)
        return sensor

    def observation(self):
        return self._inner.observation()

    def execute(self, action):
        if self.harness is not None:
            self.harness.advance_decision_step()
        self._last_action = action
        self._revision_before = self._map_revision()
        return self._inner.execute(action)

    def update(self, observation, result) -> None:
        self._inner.update(observation, result)
        if self.harness is None:
            return
        bundle = self._inner.observation()
        frame_id = _frame_id(bundle)
        if frame_id is not None and frame_id == self._last_frame_id:
            # Nothing new was captured (e.g. the STOP action).  ``observation()``
            # still returns the previous frame, and recording it again would
            # duplicate an observation and bump map_version once too often.
            return
        self._last_frame_id = frame_id
        deltas = {
            "sim_map_revision": self._map_revision(),
            "sim_map_revision_before": self._revision_before,
        }
        self.harness.on_observation(
            observation=bundle,
            action_result=result,
            action=self._last_action,
            decision_source=self._source,
            map_deltas=deltas,
        )

    def discard_pending_capture(self) -> bool:
        """R2: drop the frame just captured, before ``update`` could fuse it."""

        pending = getattr(self._inner, "_pending", None)
        if pending is None:
            return False
        self._inner._pending = None
        return True

    def terminated(self) -> bool:
        return bool(self._inner.terminated())

    # -------------------------------------------------------------- forwarded
    def map_snapshot(self) -> dict[str, Any]:
        return self._inner.map_snapshot()

    def execution_snapshot(self) -> dict[str, Any]:
        return self._inner.execution_snapshot()

    def evaluate(self) -> dict[str, Any]:
        if hasattr(self._inner, "evaluate"):
            return self._inner.evaluate()
        return {}

    def finish(self, *, termination: Mapping[str, Any] | None = None, evaluation: Mapping[str, Any] | None = None) -> None:
        """Call once after the episode loop ends."""
        if self.harness is not None:
            self.harness.on_episode_end(termination=termination, evaluation=evaluation)

    @property
    def target_env(self):
        return getattr(self._inner, "target_env", None)

    @property
    def name(self) -> str:
        return getattr(self._inner, "name", "instrumented")

    def __getattr__(self, item: str):
        # Explicit dunder guard: never forward pickling / copy protocol lookups.
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        return getattr(self._inner, item)

    # ---------------------------------------------------------------- private
    def _map_revision(self) -> int:
        try:
            return int(self._inner.map_snapshot().get("revision", 0))
        except Exception:
            return 0


def _frame_id(bundle) -> int | None:
    """``simulation_frame_id`` of an observation bundle, or ``None``."""
    sensor = getattr(bundle, "sensor", bundle)
    frame_id = getattr(sensor, "simulation_frame_id", None)
    return None if frame_id is None else int(frame_id)


def wrap_if_enabled(inner, config: HarnessConfig, *, episode_id: str, run_id: str, anchor_episode_dir: str | None = None):
    """Return the instrumented simulator when enabled, else the raw object."""
    if not config.enabled:
        return inner
    return InstrumentedSimulator(
        inner,
        config,
        episode_id=episode_id,
        run_id=run_id,
        anchor_episode_dir=anchor_episode_dir,
    )
