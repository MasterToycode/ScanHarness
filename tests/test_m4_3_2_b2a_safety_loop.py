"""R2-R4 loop wiring: discard drifting captures, gate before motion, filter pools."""

from __future__ import annotations

import dataclasses
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled
from agent_harness.executor import DecisionExecutor
from agent_harness.motion_backend import ExecutionResult
from agent_harness.policies_v2 import MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopGuard, StopGuardConfig
from agent_harness.world.env_map import EnvironmentMapAdapter
from agent_harness.world.session import ScanSession
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.world_state import WorldModel, WorldModelConfig
from m2b.platform.action import ActionResult
from rgbd_recon.transforms import Transform

from tests.test_m3_2_2_loop import FakeMotionBackend, FakeScanSimulator, StubViewpointManager, _config


def _base_pose(tilt_deg: float) -> Transform:
    tilt = np.radians(tilt_deg)
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(tilt), -np.sin(tilt)],
            [0.0, np.sin(tilt), np.cos(tilt)],
        ]
    )
    return Transform(
        rotation=rx,
        translation=np.array([1.3866, 0.0055, 0.24], dtype=np.float64),
        from_frame="mobile_base",
        to_frame="world",
    )


class _TiltedSim(FakeScanSimulator):
    def __init__(self, *, tilt_deg: float = 25.0) -> None:
        super().__init__()
        self._tilt_deg = float(tilt_deg)
        self.update_calls = 0

    def observation(self):
        bundle = super().observation()
        robot = dataclasses.replace(bundle.robot, base_pose=_base_pose(self._tilt_deg))
        return dataclasses.replace(bundle, robot=robot)

    def update(self, observation, result) -> None:
        self.update_calls += 1
        super().update(observation, result)


class _RestingSim(_TiltedSim):
    def __init__(self) -> None:
        super().__init__(tilt_deg=0.5)


class _ObservableSim(FakeScanSimulator):
    def __init__(self) -> None:
        super().__init__()
        self.update_calls = 0

    def update(self, observation, result) -> None:
        self.update_calls += 1
        super().update(observation, result)


_UNSAFE_DRIFT = {
    "available": True,
    "unsafe": True,
    "reason": "attitude_drift_after_arm",
    "tilt_before_deg": 0.2852,
    "tilt_after_deg": 25.016,
    "tilt_delta_deg": 24.731,
    "tilt_tolerance_deg": 3.0,
    "yaw_error_growth_deg": 6.17,
    "yaw_tolerance_deg": 5.0,
}


class _DriftBackend(FakeMotionBackend):
    """Executes, then reports a failed arm window with base attitude drift."""

    def execute(self, plan):
        super().execute(plan)  # captures the frame into ``_pending``
        self.last_result = ActionResult(
            action_id=f"{plan.plan_id}_a0_move_to_view",
            execution_status="FAILED",
            failure_reason="base_attitude_drift_during_arm",
            observation_valid=True,
            detail={"honest_failures": ["base_attitude_drift_during_arm"], "base_attitude_drift": _UNSAFE_DRIFT},
        )
        return ExecutionResult(
            plan.plan_id,
            "failed",
            position_error_m=0.2251,
            detail={"base_attitude_drift": _UNSAFE_DRIFT},
        )


class _SafetyCase(unittest.TestCase):
    sim_cls = FakeScanSimulator

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._memory_env = os.environ.get("AGENT_HARNESS_MEMORY_ROOT")
        os.environ["AGENT_HARNESS_MEMORY_ROOT"] = str(self.root / "memory")
        self.config = _config()
        self.sim = self.sim_cls()
        self.wrapped = wrap_if_enabled(self.sim, self.config, episode_id="ep_test", run_id="run_test")
        assert isinstance(self.wrapped, InstrumentedSimulator)
        self.wrapped.reset()
        self.harness = self.wrapped.harness

    def tearDown(self) -> None:
        if self._memory_env is None:
            os.environ.pop("AGENT_HARNESS_MEMORY_ROOT", None)
        else:
            os.environ["AGENT_HARNESS_MEMORY_ROOT"] = self._memory_env
        self._tmp.cleanup()

    def _loop(self, *, backend=None, manager=None, config=None):
        backend = backend or FakeMotionBackend(simulator=self.sim)
        guard = StopGuard(StopGuardConfig())
        executor = DecisionExecutor(backend, decision_log_dir=self.root / "decisions", stop_guard=guard)
        session = ScanSession(self.root / "session", episode_id="ep_test", run_id="run_test")
        loop_config = config or LoopConfigV2(max_steps=2)
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=MockVLMPolicy(),
            viewpoint_manager=manager or StubViewpointManager(),
            executor=executor,
            stop_guard=guard,
            world_model=lambda sim: WorldModel(
                episode_id="ep_test",
                run_id="run_test",
                belief=sim.harness.belief,
                env_adapter=EnvironmentMapAdapter(sim.target_env),
                chain=None,
                config=WorldModelConfig(max_regions=4, max_frontiers=4, max_patches=8),
            ),
            snapshot_builder=SnapshotBuilder(
                "ep_test", "run_test", max_patches=12, max_frontiers=8, max_candidates=8, max_history=4
            ),
            session=session,
            fallback_policy=None,
            config=loop_config,
            log=lambda *_: None,
        )
        self._last_backend = backend
        return loop.run("safety")


class TestSafetyGateBeforeMotion(_SafetyCase):
    sim_cls = _TiltedSim

    def test_tilted_base_never_reaches_the_motion_backend(self) -> None:
        result = self._loop()
        # The pool filter removes every executable candidate, so the loop stops
        # before it can even reach the gate; either way no motion is commanded.
        self.assertIn(result.termination["code"], {"STOP_NO_FEASIBLE_VIEW", "STOP_UNCERTAIN"})
        self.assertNotIn(result.termination["code"], {"STOP_COMPLETE", "STOP_BUDGET"})
        self.assertEqual(self._last_backend.calls, [])
        self.assertEqual(self.sim.executions, 0)


class TestGateStopsBeforeMotion(_SafetyCase):
    sim_cls = _TiltedSim

    def test_degraded_robot_state_blocks_motion(self) -> None:
        # Keep the pool executable so the *gate* (not the pool filter) has to
        # stop the episode; the measured tilt is the published robot layer's.
        result = self._loop(config=LoopConfigV2(max_steps=2, pool_safety_enabled=False))
        self.assertEqual(len(result.steps), 1)
        self.assertEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertIn("safety_gate:base_tilt_exceeded", result.termination["reason"])
        self.assertEqual(result.steps[0].execution_status, "safety_stopped")
        self.assertEqual(self._last_backend.calls, [])
        self.assertEqual(self.sim.executions, 0)


class TestR3StrongerEarlyStop(_SafetyCase):
    """R3 alone must stop the episode before motion.

    The pool filter (R4) is deliberately disabled in the first test so the
    stop can only come from the pre-execution gate; this is an isolation
    setup for R3 and not the default run configuration.
    """

    sim_cls = _TiltedSim

    def test_r3_gate_alone_stops_before_any_motion(self) -> None:
        result = self._loop(config=LoopConfigV2(max_steps=3, pool_safety_enabled=False))
        term = result.termination

        # 1. R3 detects the tilt and terminates as a safety stop.
        self.assertEqual(term["code"], "STOP_UNCERTAIN")
        self.assertIn("safety_gate:base_tilt_exceeded", term["reason"])
        self.assertEqual(result.steps[0].execution_status, "safety_stopped")
        self.assertEqual(len(result.steps), 1)

        # 2. The stop happens before a decision is executed and before any
        #    motion reaches the backend or the simulator.
        self.assertEqual(term["decision_steps"], 0)
        self.assertEqual(self._last_backend.calls, [])
        self.assertEqual(self.sim.executions, 0)
        self.assertEqual(self.sim.update_calls, 0)

        # 3. A safety stop is not an ordinary motion failure and is not a
        #    completion.
        self.assertEqual(term["consecutive_failures"], 0)
        self.assertNotEqual(term.get("stop_status"), "OPERATIONALLY_COMPLETE")
        self.assertIsNot((term.get("stop_report") or {}).get("allowed"), True)
        self.assertIsNot(result.steps[0].completion_allowed, True)
        self.assertNotEqual(term["code"], "STOP_COMPLETE")

    def test_safety_defaults_are_on_and_r4_blocks_tilted_pool(self) -> None:
        defaults = LoopConfigV2()
        self.assertTrue(defaults.safety_gate_enabled)
        self.assertTrue(defaults.pool_safety_enabled)
        self.assertEqual(defaults.max_base_tilt_deg, 12.0)

        result = self._loop()
        self.assertIn(result.termination["code"], {"STOP_NO_FEASIBLE_VIEW", "STOP_UNCERTAIN"})
        self.assertNotIn(result.termination["code"], {"STOP_COMPLETE", "STOP_BUDGET"})
        self.assertEqual(self._last_backend.calls, [])
        self.assertEqual(self.sim.executions, 0)
        self.assertEqual(self.sim.update_calls, 0)


class TestDriftDiscardsCapture(_SafetyCase):
    sim_cls = _ObservableSim

    def test_drifting_capture_is_not_fused_and_run_stops_safety(self) -> None:
        result = self._loop(backend=_DriftBackend(simulator=self.sim))
        self.assertEqual(self.sim.update_calls, 0)
        self.assertIsNone(self.sim._pending)
        self.assertEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertIn("base_attitude_drift", result.termination["reason"])


class TestPoolSafetyWithoutGate(_SafetyCase):
    sim_cls = _TiltedSim

    def test_unsafe_base_pool_has_no_executable_candidate(self) -> None:
        result = self._loop(config=LoopConfigV2(max_steps=2, safety_gate_enabled=False))
        self.assertEqual(self._last_backend.calls, [])
        self.assertNotIn(result.termination["code"], {"STOP_COMPLETE", "STOP_BUDGET"})


class TestLevelRegression(_SafetyCase):
    sim_cls = _RestingSim

    def test_level_base_still_executes(self) -> None:
        result = self._loop()
        self.assertGreaterEqual(len(result.steps), 1)
        self.assertGreaterEqual(self._last_backend.executions, 1)
        self.assertNotIn(result.termination["code"], {"STOP_UNCERTAIN"})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
