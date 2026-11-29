"""R5.2 unit tests: soft-gain transit ramp for ``_retract_arm``.

RED-first contract for applying the R5.1 ramp/soft-gain scheme to retract.
No Isaac boot: fake robot/app stand in for the simulator.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from m2b.platform.isaac_sim import IsaacScanConfig, IsaacScanSimulator


class FakeArticulation:
    def __init__(self) -> None:
        self.gains: list[tuple[float, float, tuple[int, ...]]] = []

    def set_dof_gains(self, *, stiffnesses, dampings, dof_indices) -> None:
        self.gains.append(
            (float(stiffnesses), float(dampings), tuple(int(i) for i in dof_indices))
        )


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
    def __init__(self, q, *, home, mode: str = "snap", max_step: float = 0.05) -> None:
        self.q = np.asarray(q, dtype=np.float64).copy()
        self.mode = mode
        self.max_step = max_step
        self.targets: list[np.ndarray] = []
        self.drive = SimpleNamespace(articulation=FakeArticulation())
        self._arm_dof_indices = np.arange(6, dtype=np.int64)
        self.config = SimpleNamespace(
            arm_stiffness=1.0e4,
            arm_damping=1.0e3,
            home_joints_rad=tuple(float(v) for v in home),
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

    def world_from_base(self):
        return np.eye(4, dtype=np.float64)


def make_sim(robot, app, **overrides):
    sim = IsaacScanSimulator.__new__(IsaacScanSimulator)
    sim.app = app
    sim.robot = robot
    sim.config = IsaacScanConfig(**overrides)
    sim._last_arm_motion = {}
    sim._last_retract_motion = {}
    sim._arm_tick_hook = None
    sim._arm_ticks_total = 0
    sim._arm_phase_ticks = 0
    sim._diag_writer = None
    sim._diag_window = 0
    sim._diag_action_id = None
    sim._diag_phase_window_id = None
    return sim


HOME = np.zeros(6)
EXTENDED = np.array([0.0, 1.5, -2.0, 2.8, -3.0, 0.5])


class TestRetractRamp(unittest.TestCase):
    def test_a_large_retract_uses_ramp_and_restores_gains(self):
        robot = FakeRobot(EXTENDED, home=HOME)
        sim = make_sim(robot, FakeApp())
        ok = sim._retract_arm()
        motion = sim._last_retract_motion
        self.assertTrue(ok)
        self.assertTrue(motion["ramp_triggered"])
        self.assertEqual(motion["ramp_updates"], 300)  # ceil(3.0 / 0.01)
        gains = robot.drive.articulation.gains
        self.assertEqual(gains[0][:2], (1.0e3, 1.0e2))
        self.assertEqual(gains[-1][:2], (1.0e4, 1.0e3))
        self.assertLess(motion["final_joint_error"], 0.03)
        np.testing.assert_allclose(robot.targets[-1], HOME, atol=1e-12)

    def test_b_small_retract_keeps_legacy_path(self):
        robot = FakeRobot([0.0, 0.0, 0.0, 0.2, 0.0, 0.0], home=HOME)
        sim = make_sim(robot, FakeApp())
        ok = sim._retract_arm()
        motion = sim._last_retract_motion
        self.assertTrue(ok)
        self.assertFalse(motion["ramp_triggered"])
        self.assertEqual(robot.drive.articulation.gains, [])
        self.assertEqual(len(robot.targets), 1)
        self.assertEqual(len(robot.targets[0]), 6)
        self.assertEqual(motion["hold_updates"], sim.config.retract_updates)
        self.assertEqual(motion["ramp_updates"], 0)

    def test_c_ramp_target_delta_is_bounded(self):
        robot = FakeRobot(EXTENDED, home=HOME, mode="ignore")
        sim = make_sim(robot, FakeApp())
        sim._retract_arm()
        ramp_targets = np.vstack(robot.targets[: sim._last_retract_motion["ramp_updates"]])
        deltas = np.max(np.abs(np.diff(ramp_targets, axis=0)), axis=1)
        self.assertTrue(np.all(deltas <= 0.0100001), deltas[:5])
        first = np.max(np.abs(ramp_targets[0] - EXTENDED))
        self.assertLessEqual(first, 0.0100001)

    def test_d_final_joint_reaches_home_tolerance(self):
        robot = FakeRobot(EXTENDED, home=HOME, mode="rate", max_step=0.08)
        sim = make_sim(robot, FakeApp())
        ok = sim._retract_arm()
        self.assertTrue(ok)
        self.assertLess(np.max(np.abs(robot.q - HOME)), 0.03)
        self.assertLess(sim._last_retract_motion["final_joint_error"], 0.03)

    def test_e_hold_runs_at_operating_gains(self):
        robot = FakeRobot(EXTENDED, home=HOME, mode="ignore")
        app = FakeApp(articulation=robot.drive.articulation)
        sim = make_sim(robot, app)
        sim._retract_arm()
        ramp = sim._last_retract_motion["ramp_updates"]
        hold = sim._last_retract_motion["hold_updates"]
        self.assertEqual(len(app.gain_seen), ramp + hold)
        self.assertTrue(all(g == (1.0e3, 1.0e2) for g in app.gain_seen[:ramp]))
        self.assertTrue(all(g == (1.0e4, 1.0e3) for g in app.gain_seen[ramp:]))

    def test_f_hold_budget_is_preserved_after_ramp(self):
        robot = FakeRobot(EXTENDED, home=HOME)  # snaps home immediately
        sim = make_sim(robot, FakeApp())
        sim._retract_arm()
        motion = sim._last_retract_motion
        self.assertEqual(motion["hold_updates"], sim.config.retract_updates)
        self.assertEqual(motion["total_updates"], motion["ramp_updates"] + sim.config.retract_updates)

    def test_g_safety_stop_in_ramp_stops_target_issue(self):
        robot = FakeRobot(EXTENDED, home=HOME, mode="ignore")
        sim = make_sim(robot, FakeApp())
        ticks = {"n": 0}

        def hook(_sample):
            ticks["n"] += 1
            return ticks["n"] < 5

        sim._arm_tick_hook = hook
        ok = sim._retract_arm()
        self.assertFalse(ok)
        self.assertTrue(sim._last_retract_motion["safety_stop"])
        self.assertEqual(len(robot.targets), 5)
        self.assertEqual(robot.drive.articulation.gains[-1][:2], (1.0e4, 1.0e3))

    def test_h_safety_stop_in_hold_stops_target_issue(self):
        robot = FakeRobot(EXTENDED, home=HOME, mode="ignore")
        sim = make_sim(robot, FakeApp())
        ramp = 300
        ticks = {"n": 0}

        def hook(_sample):
            ticks["n"] += 1
            return ticks["n"] < ramp + 3

        sim._arm_tick_hook = hook
        ok = sim._retract_arm()
        self.assertFalse(ok)
        self.assertTrue(sim._last_retract_motion["safety_stop"])
        self.assertEqual(len(robot.targets), ramp + 1)  # ramp + one hold target
        self.assertEqual(sim._last_retract_motion["hold_updates"], 3)

    def test_i_drive_arm_r5_1_behavior_unchanged(self):
        robot = FakeRobot(np.zeros(6), home=HOME, mode="ignore")
        sim = make_sim(robot, FakeApp())
        ok, updates, _ = sim._drive_arm(np.full(6, 1.0))
        self.assertFalse(ok)
        self.assertEqual(sim._last_arm_motion["ramp_updates"], 100)
        self.assertEqual(sim._last_arm_motion["hold_updates"], sim.config.arm_max_updates)
        self.assertEqual(updates, 100 + sim.config.arm_max_updates)

    def test_j_phase_and_window_identity(self):
        robot = FakeRobot(EXTENDED, home=HOME)
        sim = make_sim(robot, FakeApp())
        sim._arm_tick_hook = lambda _s: True
        sim._diag_writer = object()
        records = []

        def record(**kwargs):
            records.append(kwargs)

        sim._diag_record = record
        sim._retract_arm()
        sim._retract_arm()
        pre = [r for r in records if r.get("sample_role") == "pre"]
        ticks = [r for r in records if r.get("sample_role") == "tick"]
        self.assertEqual(len(pre), 2)
        self.assertEqual(pre[0]["phase"], "retract")
        self.assertEqual(pre[0]["phase"], "retract")
        self.assertEqual(pre[1]["phase"], "retract")
        self.assertTrue(all(r["phase"] == "retract" for r in ticks))
        self.assertTrue(all(r["safety_status"] == "ok" for r in ticks))


if __name__ == "__main__":
    unittest.main()
