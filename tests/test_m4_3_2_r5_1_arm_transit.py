"""R5.1 unit tests: arm transit ramp in ``IsaacScanSimulator._drive_arm``.

These tests never boot Isaac: a fake robot/app stands in for the simulator and
the production ``_drive_arm`` method is exercised directly.
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from m2b.platform.isaac_sim import IsaacScanConfig, IsaacScanSimulator


class FakeArticulation:
    def __init__(self) -> None:
        self.gains: list[tuple[float, float, tuple[int, ...]]] = []

    def set_dof_gains(self, *, stiffnesses, dampings, dof_indices) -> None:
        self.gains.append((float(stiffnesses), float(dampings), tuple(int(i) for i in dof_indices)))


class FakeApp:
    def __init__(self, fail_at: int | None = None, articulation=None) -> None:
        self.calls = 0
        self.fail_at = fail_at
        self.articulation = articulation
        self.gain_seen: list = []

    def update(self) -> None:
        self.calls += 1
        if self.articulation is not None and self.articulation.gains:
            self.gain_seen.append(self.articulation.gains[-1][:2])
        if self.fail_at is not None and self.calls >= self.fail_at:
            raise RuntimeError("simulated physics failure")


class FakeRobot:
    """Records targets; optionally snaps or ignores them."""

    def __init__(self, q, *, mode: str = "snap", max_step: float = 0.05) -> None:
        self.q = np.asarray(q, dtype=np.float64).copy()
        self.mode = mode
        self.max_step = max_step
        self.targets: list[np.ndarray] = []
        self.drive = SimpleNamespace(articulation=FakeArticulation())
        self._arm_dof_indices = np.arange(6, dtype=np.int64)
        self.config = SimpleNamespace(
            arm_stiffness=1.0e4, arm_damping=1.0e3, home_joints_rad=tuple(self.q)
        )

    def read_joint_positions(self):
        return self.q.copy()

    def set_joint_targets(self, q) -> None:
        values = np.asarray(tuple(q), dtype=np.float64)
        if values.shape != (6,):
            raise ValueError("bad shape")
        self.targets.append(values.copy())
        if self.mode == "snap":
            self.q = values.copy()
        elif self.mode == "rate":
            step = np.clip(values - self.q, -self.max_step, self.max_step)
            self.q = self.q + step
        # "ignore" leaves q unchanged


def make_sim(robot, app, **overrides):
    sim = IsaacScanSimulator.__new__(IsaacScanSimulator)
    sim.app = app
    sim.robot = robot
    sim.config = IsaacScanConfig(**overrides)
    sim._last_arm_motion = {}
    return sim


class TestConfigValidation(unittest.TestCase):
    def test_rejects_non_positive_or_non_finite(self):
        for name in (
            "arm_transit_rad_per_update",
            "arm_transit_min_travel_rad",
            "arm_transit_stiffness",
            "arm_transit_damping",
        ):
            for bad in (0.0, -0.01, float("nan"), float("inf")):
                with self.subTest(name=name, bad=bad):
                    with self.assertRaises(ValueError):
                        IsaacScanConfig(**{name: bad})

    def test_defaults_match_r5_experiment(self):
        cfg = IsaacScanConfig()
        self.assertEqual(cfg.arm_transit_rad_per_update, 0.01)
        self.assertEqual(cfg.arm_transit_min_travel_rad, 0.5)
        self.assertEqual(cfg.arm_transit_stiffness, 1.0e3)
        self.assertEqual(cfg.arm_transit_damping, 1.0e2)


class TestArmTransitRamp(unittest.TestCase):
    def test_a_large_move_triggers_ramp(self):
        robot = FakeRobot([0.0] * 6, mode="ignore")
        sim = make_sim(robot, FakeApp())
        ok, updates, worst = sim._drive_arm(np.full(6, 1.0))
        self.assertFalse(ok)
        self.assertGreaterEqual(len(robot.drive.articulation.gains), 2)
        soft = robot.drive.articulation.gains[0]
        restore = robot.drive.articulation.gains[-1]
        self.assertEqual(soft[:2], (1.0e3, 1.0e2))
        self.assertEqual(restore[:2], (1.0e4, 1.0e3))
        self.assertEqual(sim._last_arm_motion["ramp_updates"], 100)
        self.assertTrue(sim._last_arm_motion["ramp_triggered"])

    def test_b_per_tick_target_delta_is_bounded(self):
        robot = FakeRobot([0.0] * 6, mode="ignore")
        sim = make_sim(robot, FakeApp())
        goal = np.array([0.0, 1.5, -2.0, 3.0, -3.9, 0.4])
        sim._drive_arm(goal)
        targets = np.vstack(robot.targets)
        deltas = np.max(np.abs(np.diff(targets, axis=0)), axis=1)
        self.assertTrue(np.all(deltas <= 0.0100001), deltas[:5])
        start = np.zeros(6)
        first = np.max(np.abs(targets[0] - start))
        self.assertLessEqual(first, 0.0100001)

    def test_c_gains_restored_after_ramp(self):
        robot = FakeRobot([0.0] * 6, mode="rate")
        sim = make_sim(robot, FakeApp())
        goal = np.full(6, 2.0)
        sim._drive_arm(goal)
        gains = robot.drive.articulation.gains
        self.assertEqual(gains[0][:2], (1.0e3, 1.0e2))
        self.assertEqual(gains[-1][:2], (1.0e4, 1.0e3))
        self.assertEqual(len(gains), 2)

    def test_c2_hold_loop_runs_at_operating_gains(self):
        robot = FakeRobot([0.0] * 6, mode="ignore")
        app = FakeApp(articulation=robot.drive.articulation)
        sim = make_sim(robot, app)
        sim._drive_arm(np.full(6, 1.0))
        self.assertEqual(len(app.gain_seen), 100 + sim.config.arm_max_updates)
        self.assertTrue(all(g == (1.0e3, 1.0e2) for g in app.gain_seen[:100]))
        self.assertTrue(all(g == (1.0e4, 1.0e3) for g in app.gain_seen[100:]))

    def test_d_exception_still_restores_gains(self):
        robot = FakeRobot([0.0] * 6, mode="ignore")
        sim = make_sim(robot, FakeApp(fail_at=5))
        ok, updates, worst = sim._drive_arm(np.full(6, 1.0))
        self.assertFalse(ok)
        self.assertEqual(robot.drive.articulation.gains[-1][:2], (1.0e4, 1.0e3))
        self.assertIn("error", sim._last_arm_motion)
        self.assertLessEqual(updates, 4)
        # no target may be sent after the failure
        self.assertLessEqual(len(robot.targets), 5)

    def test_e_small_move_skips_ramp(self):
        robot = FakeRobot([0.0] * 6, mode="snap")
        sim = make_sim(robot, FakeApp())
        ok, updates, worst = sim._drive_arm(np.full(6, 0.4))
        self.assertTrue(ok)
        self.assertEqual(robot.drive.articulation.gains, [])
        self.assertFalse(sim._last_arm_motion["ramp_triggered"])
        self.assertAlmostEqual(sim._last_arm_motion["travel_rad"], 0.4)
        self.assertLess(worst, 0.03)

    def test_f_final_error_within_tolerance(self):
        robot = FakeRobot([0.0] * 6, mode="snap")
        sim = make_sim(robot, FakeApp())
        ok, updates, worst = sim._drive_arm(np.full(6, 1.0))
        self.assertTrue(ok)
        self.assertLess(worst, sim.config.arm_tolerance_rad)
        self.assertEqual(sim._last_arm_motion["final_joint_error"], worst)

    def test_g_budget_and_timeout_semantics(self):
        robot = FakeRobot([0.0] * 6, mode="ignore")
        sim = make_sim(robot, FakeApp())
        ok, updates, worst = sim._drive_arm(np.full(6, 1.0))
        ramp = math.ceil(1.0 / 0.01)
        self.assertFalse(ok)
        self.assertEqual(sim._last_arm_motion["ramp_updates"], ramp)
        self.assertEqual(sim._last_arm_motion["hold_updates"], sim.config.arm_max_updates)
        self.assertEqual(updates, ramp + sim.config.arm_max_updates)

    def test_g_timeout_budget_is_not_silently_lost(self):
        robot = FakeRobot([0.0] * 6, mode="ignore")
        sim = make_sim(robot, FakeApp(), arm_max_updates=12)
        ok, updates, worst = sim._drive_arm(np.full(6, 0.6))
        self.assertFalse(ok)
        self.assertEqual(sim._last_arm_motion["ramp_updates"], 60)
        self.assertEqual(sim._last_arm_motion["hold_updates"], 12)
        self.assertEqual(updates, 72)

    def test_h_return_signature_is_unchanged(self):
        robot = FakeRobot([0.0] * 6, mode="snap")
        sim = make_sim(robot, FakeApp())
        result = sim._drive_arm(np.full(6, 0.2))
        self.assertEqual(len(result), 3)
        ok, updates, worst = result
        self.assertIsInstance(ok, bool)
        self.assertIsInstance(updates, int)
        self.assertIsInstance(worst, float)


if __name__ == "__main__":
    unittest.main()
