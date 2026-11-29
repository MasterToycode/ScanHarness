"""R2.1: per-physics-tick arm window attitude monitoring.

The monitor is deliberately independent of the simulator object: it consumes
one sample per physics tick and returns ``False`` when the existing R2/R3 limits
are crossed.  Tests A-H exercise that contract, while I/J drive the wired
``IsaacMotionBackend`` with a fake simulator.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from agent_harness.motion_backend import CameraPoseGoal, MotionPlan, PoseFeasibility
from agent_harness.motion_safety import (
    ARM_WINDOW_CSV_FIELDS,
    ArmWindowMonitor,
    pitch_roll_deg,
)
from agent_harness.motion_backend import ExecutionResult
from agent_harness.motion_wiring import HonestExecutionConfig, IsaacMotionBackend
from m2b.platform.action import ActionResult
from tests.test_m3_2_2_loop import FakeMotionBackend
from tests.test_m4_3_2_b2a_safety_loop import _ObservableSim, _SafetyCase
from m2b.platform.isaac_sim import IsaacScanSimulator
from rgbd_recon.transforms import Transform


def _pose(roll=0.0, pitch=0.0, yaw=0.0, xyz=(1.35, 0.0, 0.24)) -> np.ndarray:
    rx, ry, rz = (math.radians(v) for v in (roll, pitch, yaw))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rot_z @ rot_y @ rot_x
    matrix[:3, 3] = xyz
    return matrix


def _sample(
    *,
    tick: int,
    phase: str = "drive_arm",
    roll=0.0,
    pitch=0.0,
    yaw=0.0,
    start: np.ndarray | None = None,
    joints=(0.0,) * 6,
) -> dict[str, Any]:
    return {
        "phase": phase,
        "timestamp_s": tick * 0.016,
        "physics_tick": tick,
        "phase_tick": tick,
        "base_pose": _pose(roll=roll, pitch=pitch, yaw=yaw),
        "phase_start_pose": _pose() if start is None else start,
        "joint_positions": list(joints),
    }


def _run(monitor: ArmWindowMonitor, samples) -> list[bool]:
    return [monitor.on_tick(sample) for sample in samples]


class TestMonitorBasics(unittest.TestCase):
    """A/E/J: normal motion, retained peak, no false positive."""

    def test_a_level_motion_stays_ok(self) -> None:
        monitor = ArmWindowMonitor(episode_id="ep", step_id=0)
        allowed = _run(
            monitor,
            [
                _sample(tick=1, pitch=0.3),
                _sample(tick=2, pitch=0.6),
                _sample(tick=3, pitch=1.0),
                _sample(tick=4, pitch=0.4),
            ],
        )
        self.assertEqual(allowed, [True, True, True, True])
        summary = monitor.summary()
        self.assertEqual(summary["status"], "OK")
        self.assertEqual(summary["ticks"], 4)
        self.assertAlmostEqual(summary["max_tilt_deg"], 1.0, places=6)
        self.assertLess(summary["max_drift_deg"], 3.0)
        self.assertIsNone(monitor.first_violation)

    def test_e_peak_is_not_overwritten_by_later_recovery(self) -> None:
        monitor = ArmWindowMonitor()
        self.assertTrue(monitor.on_tick(_sample(tick=1, pitch=0.3)))
        self.assertFalse(monitor.on_tick(_sample(tick=2, pitch=5.0)))  # peak
        self.assertFalse(monitor.on_tick(_sample(tick=3, pitch=0.3)))  # recovery
        summary = monitor.summary()
        self.assertEqual(summary["status"], "SAFETY_STOP")
        self.assertAlmostEqual(summary["max_drift_deg"], 5.0, places=6)
        self.assertEqual(monitor.first_violation["physics_tick"], 2)
        self.assertAlmostEqual(monitor.first_violation["base_tilt_deg"], 5.0, places=6)

    def test_j_normal_window_writes_expected_columns(self) -> None:
        monitor = ArmWindowMonitor()
        monitor.on_tick(_sample(tick=1, pitch=0.2))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "arm_windows" / "a0.csv"
            monitor.write_csv(path)
            header = path.read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(header.split(","), list(ARM_WINDOW_CSV_FIELDS))


class TestTickDetection(unittest.TestCase):
    """B/C/D/F/G: per-tick detection, priority and fail-closed behaviour."""

    def test_b_mid_window_drift_detected_even_when_endpoints_are_fine(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose(pitch=0.28)
        allowed = _run(
            monitor,
            [
                _sample(tick=1, pitch=0.28, start=start),
                _sample(tick=2, pitch=1.00, start=start),
                _sample(tick=3, pitch=2.50, start=start),
                _sample(tick=4, pitch=11.71, start=start),
                _sample(tick=5, pitch=1.32, start=start),
            ],
        )
        self.assertEqual(allowed, [True, True, True, False, False])
        self.assertEqual(monitor.status, "SAFETY_STOP")
        self.assertEqual(monitor.reason, "tilt_drift_exceeded")
        self.assertEqual(monitor.stop_phase, "drive_arm")
        self.assertEqual(monitor.first_violation["physics_tick"], 4)
        self.assertAlmostEqual(monitor.first_violation["base_tilt_deg"], 11.71, places=5)

    def test_c_11_71_deg_peak_triggers_r2_not_r3(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose(pitch=0.28)
        _run(
            monitor,
            [
                _sample(tick=1, pitch=0.28, start=start),
                _sample(tick=2, pitch=11.71, start=start),
            ],
        )
        self.assertEqual(monitor.reason, "tilt_drift_exceeded")
        self.assertLess(monitor.max_tilt, 12.0)
        payload = monitor.drift_payload()
        self.assertTrue(payload["unsafe"])
        self.assertGreater(payload["tilt_delta_deg"], 3.0)

    def test_d_absolute_12_deg_uses_r3_hard_gate(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose()
        _run(
            monitor,
            [
                _sample(tick=1, pitch=0.2, start=start),
                _sample(tick=2, pitch=12.5, start=start),
            ],
        )
        self.assertEqual(monitor.status, "SAFETY_STOP")
        self.assertEqual(monitor.reason, "absolute_tilt_exceeded")
        self.assertGreater(monitor.summary()["max_tilt_deg"], 12.0)

    def test_f_yaw_drift_is_separate_from_tilt(self) -> None:
        monitor = ArmWindowMonitor()
        start = _pose(yaw=0.0)
        allowed = _run(
            monitor,
            [
                _sample(tick=1, yaw=0.0, start=start),
                _sample(tick=2, yaw=1.0, start=start),
                _sample(tick=3, yaw=6.0, start=start),
            ],
        )
        self.assertEqual(allowed, [True, True, False])
        self.assertEqual(monitor.reason, "yaw_drift_exceeded")
        self.assertAlmostEqual(monitor.max_drift, 0.0, places=6)
        self.assertAlmostEqual(monitor.max_yaw_drift, 6.0, places=5)
        self.assertAlmostEqual(monitor.first_violation["delta_pitch_deg"], 0.0, places=5)

    def test_g_unknown_attitude_is_fail_closed(self) -> None:
        monitor = ArmWindowMonitor()
        self.assertTrue(monitor.on_tick(_sample(tick=1, pitch=0.2)))
        bad = _sample(tick=2, pitch=0.2)
        bad["base_pose"] = None
        self.assertFalse(monitor.on_tick(bad))
        self.assertEqual(monitor.status, "UNKNOWN")
        self.assertEqual(monitor.reason, "attitude_unknown")
        self.assertEqual(monitor.rows[-1]["safety_status"], "UNKNOWN")
        self.assertTrue(monitor.drift_payload()["unsafe"])
        self.assertFalse(monitor.drift_payload()["available"])

    def test_pitch_roll_decomposition_matches_recorder(self) -> None:
        pitch, roll = pitch_roll_deg(_pose(pitch=10.0))
        self.assertAlmostEqual(pitch, 10.0, places=5)
        self.assertAlmostEqual(roll, 0.0, places=5)
        pitch, roll = pitch_roll_deg(_pose(roll=7.0))
        self.assertAlmostEqual(pitch, 0.0, places=5)
        self.assertAlmostEqual(roll, 7.0, places=5)


class _DriveRobot:
    """Minimal robot for ``_drive_arm``: the base tilts after two updates."""

    def __init__(self) -> None:
        self.updates = 0
        self.targets: list[list[float]] = []
        self.reads = 0
        self.config = SimpleNamespace(
            arm_stiffness=1.0e4,
            arm_damping=1.0e3,
            home_joints_rad=np.zeros(6),
        )
        self.drive = SimpleNamespace(articulation=SimpleNamespace(set_dof_gains=self._gains))
        self._arm_dof_indices = list(range(6))

    def _gains(self, **kwargs: Any) -> None:
        self.gains = kwargs

    def read_joint_positions(self):
        self.reads += 1
        # Move a little each read so the hold loop never converges.
        return np.full(6, 0.1 * self.reads)

    def set_joint_targets(self, target) -> None:
        self.targets.append([float(v) for v in np.asarray(target).reshape(-1)])

    def world_from_base(self) -> np.ndarray:
        tilt = 8.0 if self.updates >= 2 else 0.3
        return _pose(pitch=tilt)


class _App:
    def __init__(self, robot: _DriveRobot) -> None:
        self.robot = robot
        self.updates = 0

    def update(self) -> None:
        self.updates += 1
        self.robot.updates = self.updates


class TestSimulatorStopsTargets(unittest.TestCase):
    """H: after the safety event no further arm target is issued."""

    def test_h_simulator_returns_immediately_after_abort(self) -> None:
        robot = _DriveRobot()
        sim = object.__new__(IsaacScanSimulator)
        sim.config = SimpleNamespace(
            arm_transit_rad_per_update=0.01,
            arm_transit_min_travel_rad=0.5,
            arm_transit_stiffness=1.0e3,
            arm_transit_damping=1.0e2,
            arm_max_updates=20,
            arm_tolerance_rad=0.03,
        )
        sim.robot = robot
        sim.app = _App(robot)
        sim._last_arm_motion = {}
        sim._arm_tick_hook = None
        sim._arm_ticks_total = 0
        sim._arm_phase_ticks = 0
        sim._arm_phase_start_pose = None
        sim._arm_phase_start_joints = None

        monitor = ArmWindowMonitor()
        sim.set_arm_tick_hook(monitor.on_tick)
        ok, updates, _worst = sim._drive_arm(np.full(6, 1.0))

        self.assertFalse(ok)
        self.assertTrue(sim._last_arm_motion.get("safety_stop"))
        self.assertEqual(sim._last_arm_motion.get("error"), "arm_window_safety_stop")
        self.assertLess(updates, 20)
        # One target per executed ramp tick; the abort tick issues no new target
        # and the hold command is never sent.
        self.assertEqual(len(robot.targets), updates)
        self.assertEqual(monitor.status, "SAFETY_STOP")


class _TickSimulator:
    """Fake simulator: runs installed hook over a scripted attitude series."""

    def __init__(self, series, *, observation_valid=True) -> None:
        self.series = list(series)
        self.observation_valid = observation_valid
        self.episode_dir = Path(tempfile.mkdtemp())
        self.hook = None
        self.hook_calls = 0
        self.start = _pose()

    def set_arm_tick_hook(self, hook) -> None:
        self.hook = hook

    def execute(self, action) -> ActionResult:
        for index, pitch in enumerate(self.series, start=1):
            self.hook_calls += 1
            allowed = self.hook(
                {
                    "phase": "drive_arm",
                    "timestamp_s": index * 0.016,
                    "physics_tick": index,
                    "base_pose": _pose(pitch=pitch),
                    "phase_start_pose": self.start,
                    "joint_positions": [0.0] * 6,
                }
            )
            if not allowed:
                break
        pose = Transform.from_matrix(
            np.eye(4), from_frame="camera_optical", to_frame="world"
        )
        return ActionResult(
            action_id=action.action_id,
            execution_status="OK" if self.observation_valid else "FAILED",
            actual_camera_pose=pose,
            actual_base_pose=Transform.from_matrix(
                _pose(), from_frame="mobile_base", to_frame="world"
            ),
            observation_valid=self.observation_valid,
            detail={"arm_reached": True, "captured_frame": 1},
        )


def _plan() -> MotionPlan:
    goal = CameraPoseGoal(
        pose_world_optical=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
        candidate_id="cand_test",
        map_version=1,
        standoff_m=0.5,
    )
    return MotionPlan(
        plan_id="plan_r2_1",
        goal=goal,
        feasibility=PoseFeasibility(feasible=True, reason="ok"),
    )


class TestWiredBackend(unittest.TestCase):
    """I/J: wired backend surfaces the safety stop and does not invent one."""

    def test_i_backend_marks_frame_unsafe_without_fusing(self) -> None:
        sim = _TickSimulator([0.3, 0.4, 11.71, 0.5])
        backend = IsaacMotionBackend(
            simulator=sim,
            execution_config=HonestExecutionConfig(attitude_monitor=True),
        )
        backend.set_window_context(episode_id="ep_x", step_id=3)
        result = backend.execute(_plan())

        self.assertEqual(result.status, "failed")
        self.assertIn("arm_window_safety_stop", result.detail["honest_failures"])
        self.assertTrue(result.detail["base_attitude_drift"]["unsafe"])
        self.assertEqual(result.detail["arm_window"]["status"], "SAFETY_STOP")
        self.assertEqual(result.detail["arm_window"]["episode_id"], "ep_x")
        self.assertEqual(result.detail["arm_window"]["step_id"], 3)
        csv_path = sim.episode_dir / "arm_windows" / f"{result.detail['action_id']}.csv"
        self.assertTrue(csv_path.is_file())
        header = csv_path.read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(header.split(","), list(ARM_WINDOW_CSV_FIELDS))
        # The fake simulator never fused anything: the wiring only attaches the
        # evidence; scan_loop_v2 discards the pending capture on ``unsafe``.
        self.assertNotIn("sensor", result.detail)

    def test_j_level_execution_has_no_safety_stop(self) -> None:
        sim = _TickSimulator([0.3, 0.5, 1.0, 0.4])
        backend = IsaacMotionBackend(
            simulator=sim,
            execution_config=HonestExecutionConfig(attitude_monitor=True),
        )
        result = backend.execute(_plan())

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.detail["arm_window"]["status"], "OK")
        self.assertNotIn("base_attitude_drift", result.detail)
        self.assertNotIn("arm_window_safety_stop", result.detail["honest_failures"])

    def test_hook_is_always_removed(self) -> None:
        sim = _TickSimulator([0.3])
        backend = IsaacMotionBackend(simulator=sim)
        backend.execute(_plan())
        self.assertIsNone(sim.hook)


class _MonitorDriftBackend(FakeMotionBackend):
    """Backend whose R2.1 monitor observed an unsafe arm window."""

    def execute(self, plan):
        super().execute(plan)  # captures the frame into ``_pending``
        monitor = ArmWindowMonitor()
        start = _pose(pitch=0.3)
        monitor.on_tick(_sample(tick=1, pitch=0.3, start=start))
        monitor.on_tick(_sample(tick=2, pitch=25.0, start=start))
        payload = monitor.drift_payload()
        self.last_result = ActionResult(
            action_id=f"{plan.plan_id}_a0_move_to_view",
            execution_status="FAILED",
            failure_reason="arm_window_safety_stop",
            observation_valid=True,
            detail={
                "honest_failures": ["arm_window_safety_stop"],
                "base_attitude_drift": payload,
                "arm_window": monitor.summary(),
            },
        )
        return ExecutionResult(
            plan.plan_id,
            "failed",
            position_error_m=0.2251,
            detail={
                "base_attitude_drift": payload,
                "arm_window": monitor.summary(),
                "honest_failures": ["arm_window_safety_stop"],
            },
        )


class TestLoopDiscardOnMonitorStop(_SafetyCase):
    """I: the monitor's unsafe verdict discards the capture before fusion."""

    sim_cls = _ObservableSim

    def test_i_monitor_stop_never_fuses(self) -> None:
        backend = _MonitorDriftBackend(simulator=self.sim)
        result = self._loop(backend=backend)

        self.assertEqual(self.sim.update_calls, 0)
        self.assertEqual(result.termination["code"], "STOP_UNCERTAIN")
        self.assertIn("base_attitude_drift", result.termination["reason"])
        self.assertNotEqual(result.termination["code"], "STOP_COMPLETE")

if __name__ == "__main__":
    unittest.main()
