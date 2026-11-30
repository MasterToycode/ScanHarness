"""Unit tests for the passive M5 physical-clearance monitor.

No Isaac Sim, no episode data and no API calls: every case is synthetic.
The monitor is record-only, so these tests pin the numbers and the
"unknown stays None" contract rather than any control-flow behavior.
"""

from __future__ import annotations

import ast
import pathlib
import unittest

import numpy as np

from m2b.platform import physics_audit as pa

try:  # trimesh is used by the offline audit; keep the test suite importable.
    import trimesh
except Exception:  # pragma: no cover - trimesh is installed on this machine
    trimesh = None


def _plane_points(*, z: float = 0.0, extent: float = 0.5, n: int = 101) -> np.ndarray:
    coords = np.linspace(-extent, extent, n)
    grid_x, grid_y = np.meshgrid(coords, coords)
    return np.column_stack(
        [grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, float(z))]
    )


def _origins(*, shoulder_z: float = 2.0) -> np.ndarray:
    """Seven audit-sphere centres; only row 0 (shoulder) is near the plane."""

    origins = np.tile([[3.0, 3.0, 2.0]], (len(pa.PART_ORDER), 1)).astype(np.float64)
    origins[0] = (0.0, 0.0, float(shoulder_z))
    return origins


def _base_matrix(xyz=(0.0, 0.0, 0.0)) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return matrix


def _audit(surface, *, camera=(2.0, 2.0, 2.0), origins=None, base=None, step=0):
    return pa.audit_step(
        step=step,
        surface_points=surface,
        camera_xyz=np.asarray(camera, dtype=np.float64),
        joint_origins_base=_origins() if origins is None else origins,
        base_pose_matrix=_base_matrix() if base is None else base,
    )


class TestBaseFrameTransform(unittest.TestCase):
    """Arm inputs are base-frame; the surface is world-frame.

    The first live run of the monitor (2026-11-30 15:07) compared them raw and
    logged a -5.8 cm upper-arm hit at spawn with the aircraft 1.35 m away.
    """

    def test_translating_the_base_by_three_metres_adds_three_metres(self) -> None:
        surface = _plane_points(z=0.0)
        near = pa.audit_step(
            step=0,
            surface_points=surface,
            camera_xyz=np.array([2.0, 2.0, 2.0]),
            joint_origins_base=np.full((7, 3), 0.5),
            base_pose_matrix=_base_matrix((0.0, 0.0, 0.0)),
        )
        far = pa.audit_step(
            step=0,
            surface_points=surface,
            camera_xyz=np.array([2.0, 2.0, 2.0]),
            joint_origins_base=np.full((7, 3), 0.5),
            base_pose_matrix=_base_matrix((0.0, 0.0, 3.0)),
        )
        self.assertAlmostEqual(far["link_clear_m"] - near["link_clear_m"], 3.0, places=9)

    def test_rotating_the_base_moves_the_arm_in_the_world(self) -> None:
        surface = _plane_points(z=0.0)
        upright = _base_matrix((0.0, 0.0, 0.0))
        turned = upright.copy()
        turned[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        near = pa.audit_step(
            step=0,
            surface_points=surface,
            camera_xyz=np.array([2.0, 2.0, 2.0]),
            joint_origins_base=np.array([[0.4, 0.0, 1.0]] * 7),
            base_pose_matrix=upright,
        )
        spin = pa.audit_step(
            step=0,
            surface_points=surface,
            camera_xyz=np.array([2.0, 2.0, 2.0]),
            joint_origins_base=np.array([[0.4, 0.0, 1.0]] * 7),
            base_pose_matrix=turned,
        )
        # z is unchanged by a yaw, so the clearance must be unchanged too.
        self.assertAlmostEqual(near["link_clear_m"], spin["link_clear_m"], places=9)


class TestLinkCapsules(unittest.TestCase):
    """The 2026-11-30 blind spot: sphere centres clear, the bone is through.

    A thin forearm passing through a wing keeps both end joints clear, so an
    origin-only audit reports "safe".  ``link_points`` samples the interior and
    must catch it.
    """

    def test_forearm_samples_inside_the_surface_are_a_violation(self) -> None:
        surface = _plane_points(z=0.0)
        # Both ends 5 cm clear, the middle of the bone at the surface.
        link = {"forearm": np.array([[0.0, 0.0, 0.05], [0.0, 0.0, 0.0], [0.0, 0.0, 0.05]])}
        out = pa.audit_step(
            step=3,
            surface_points=surface,
            camera_xyz=np.array([2.0, 2.0, 2.0]),
            joint_origins_base=_origins(),
            base_pose_matrix=_base_matrix(),
            link_points=link,
        )
        self.assertAlmostEqual(out["link_clear_m"], -pa.LINK_RADII_M["forearm"], places=9)
        parts = [v["part"] for v in out["violations"]]
        self.assertIn("forearm", parts)

    def test_forearm_samples_clear_of_the_surface_are_not_a_violation(self) -> None:
        surface = _plane_points(z=0.0)
        clear = pa.LINK_RADII_M["forearm"] + 0.02
        link = {"forearm": np.array([[0.0, 0.0, clear], [0.0, 0.0, clear], [0.0, 0.0, clear]])}
        out = pa.audit_step(
            step=3,
            surface_points=surface,
            camera_xyz=np.array([2.0, 2.0, 2.0]),
            joint_origins_base=_origins(),
            base_pose_matrix=_base_matrix(),
            link_points=link,
        )
        self.assertAlmostEqual(out["link_clear_m"], 0.02, places=9)
        self.assertEqual(out["violations"], [])

    def test_unknown_link_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pa.audit_step(
                step=0,
                surface_points=_plane_points(z=0.0),
                camera_xyz=np.array([2.0, 2.0, 2.0]),
                joint_origins_base=_origins(),
                base_pose_matrix=_base_matrix(),
                link_points={"spine": np.zeros((3, 3))},
            )


class TestAuditStepClearance(unittest.TestCase):
    def test_shoulder_penetration_on_plane(self) -> None:
        surface = _plane_points(z=0.0)
        out = _audit(
            surface,
            origins=_origins(shoulder_z=0.05),
            camera=(2.0, 2.0, 2.0),
            step=7,
        )
        expected_clear = 0.05 - pa.LINK_RADII_M["shoulder"]
        self.assertAlmostEqual(out["link_clear_m"], expected_clear, places=9)
        self.assertAlmostEqual(out["penetration_m"], 0.06, places=9)
        self.assertEqual(out["step"], 7)
        self.assertEqual(out["n_surface_points"], surface.shape[0])
        self.assertEqual([row["part"] for row in out["violations"]], ["shoulder"])
        self.assertAlmostEqual(out["violations"][0]["depth_m"], 0.06, places=9)
        self.assertGreater(out["camera_clear_m"], 0.0)
        self.assertIsNone(out["base_clear_m"])

    def test_far_joint_has_no_violation(self) -> None:
        out = _audit(_plane_points(), origins=_origins(shoulder_z=0.5))
        self.assertAlmostEqual(out["link_clear_m"], 0.5 - 0.11, places=9)
        self.assertGreater(out["min_clear_m"], 0.0)
        self.assertEqual(out["penetration_m"], 0.0)
        self.assertEqual(out["violations"], [])

    def test_empty_surface_keeps_clearances_unknown(self) -> None:
        for empty in (np.zeros((0, 3)), [], np.array([])):
            with self.subTest(empty=np.asarray(empty).shape):
                out = _audit(empty)
                self.assertEqual(out["n_surface_points"], 0)
                self.assertIsNone(out["camera_clear_m"])
                self.assertIsNone(out["link_clear_m"])
                self.assertIsNone(out["base_clear_m"])
                self.assertIsNone(out["min_clear_m"])
                self.assertIsNone(out["penetration_m"])
                self.assertEqual(out["violations"], [])

    def test_camera_radius_participates(self) -> None:
        out = _audit(_plane_points(), camera=(0.0, 0.0, 0.03))
        self.assertAlmostEqual(
            out["camera_clear_m"], 0.03 - pa.CAMERA_RADIUS_M, places=9
        )
        self.assertEqual([row["part"] for row in out["violations"]], ["camera"])
        self.assertAlmostEqual(out["violations"][0]["depth_m"], 0.02, places=9)
        self.assertAlmostEqual(out["penetration_m"], 0.02, places=9)

    def test_penetration_and_violations_are_consistent(self) -> None:
        origins = _origins(shoulder_z=0.04)
        origins[1] = (0.0, 0.0, 0.07)  # elbow: -0.01
        origins[2] = (0.0, 0.0, 0.061)  # upper_arm: -0.004, below the epsilon
        origins[3] = (0.0, 0.0, 0.054)  # forearm: -0.001, below the epsilon
        origins[4] = (0.0, 0.0, 0.04)  # wrist1: -0.01
        origins[5] = (0.0, 0.0, 0.03)  # wrist2: -0.02
        origins[6] = (0.0, 0.0, 0.02)  # wrist3: -0.025
        out = _audit(_plane_points(), camera=(0.0, 0.0, 0.02), origins=origins)

        self.assertAlmostEqual(out["min_clear_m"], -0.07, places=9)
        self.assertAlmostEqual(out["penetration_m"], 0.07, places=9)
        self.assertAlmostEqual(out["min_clear_m"], -out["penetration_m"], places=12)
        parts = [row["part"] for row in out["violations"]]
        self.assertEqual(
            parts,
            ["camera", "shoulder", "elbow", "wrist1", "wrist2", "wrist3"],
        )
        for row in out["violations"]:
            self.assertLess(row["clear_m"], -pa.VIOLATION_EPS_M)
            self.assertAlmostEqual(row["depth_m"], -row["clear_m"], places=12)
        self.assertNotIn("upper_arm", parts)
        self.assertNotIn("forearm", parts)
        self.assertEqual(len(parts), len(set(parts)))

    def test_joint_rows_follow_part_order(self) -> None:
        # Only the 7th row (wrist3, radius 0.045) is close: 0.03 -> -0.015.
        origins = _origins(shoulder_z=2.0)
        origins[6] = (0.0, 0.0, 0.03)
        out = _audit(_plane_points(), origins=origins)
        self.assertEqual([row["part"] for row in out["violations"]], ["wrist3"])
        self.assertAlmostEqual(out["violations"][0]["depth_m"], 0.015, places=9)

    def test_empty_joint_rows_leave_link_clear_unknown(self) -> None:
        out = _audit(
            _plane_points(),
            origins=np.zeros((0, 3)),
            camera=(2.0, 2.0, 2.0),
        )
        self.assertIsNone(out["link_clear_m"])
        self.assertIsNotNone(out["camera_clear_m"])
        self.assertEqual(out["violations"], [])

    def test_too_many_joint_rows_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _audit(_plane_points(), origins=np.zeros((8, 3)))

    def test_base_cylinder_is_diagnostic_only(self) -> None:
        # 0.20 m in front of the chassis centre (radius 0.30) -> -0.10 m.
        # The chassis number is reported, but never folded into the headline
        # camera/arm penetration: the env layer can contain the robot's own
        # observed body, and that would fake a chassis collision.
        surface = np.array([[0.20, 0.0, 0.30], [0.0, 0.0, 0.0]])
        out = _audit(
            surface,
            camera=(2.0, 2.0, 2.0),
            origins=_origins(),
            base=_base_matrix((0.0, 0.0, 0.24)),
        )
        self.assertAlmostEqual(out["base_clear_m"], -0.10, places=9)
        self.assertTrue(out["base_violation"])
        self.assertEqual(out["violations"], [])
        self.assertEqual(out["penetration_m"], 0.0)

    def test_base_accepts_a_separate_obstacle_point_set(self) -> None:
        # Aircraft points are far away; only the stand points are near the base.
        target = _plane_points(z=2.0)
        stand = np.array([[0.10, 0.0, 0.30]])
        out = _audit(target, origins=_origins(), base=_base_matrix((0.0, 0.0, 0.24)))
        self.assertIsNone(out["base_clear_m"])  # nothing in the chassis band
        out = pa.audit_step(
            step=0,
            surface_points=target,
            camera_xyz=np.array([2.0, 2.0, 2.0]),
            joint_origins_base=_origins(),
            base_pose_matrix=_base_matrix((0.0, 0.0, 0.24)),
            base_obstacle_points=stand,
        )
        self.assertAlmostEqual(out["base_clear_m"], -0.20, places=9)
        self.assertTrue(out["base_violation"])

    def test_base_ignores_observed_floor(self) -> None:
        # z=0.0 is below BASE_BAND_FLOOR_M: floor is not a chassis obstacle.
        surface = _plane_points(z=0.0)
        out = _audit(
            surface,
            origins=_origins(),
            base=_base_matrix((0.0, 0.0, 0.24)),
        )
        self.assertIsNone(out["base_clear_m"])
        self.assertFalse(out["base_violation"])
        self.assertEqual(out["violations"], [])


class TestAuditModuleContract(unittest.TestCase):
    def test_constants_match_interface(self) -> None:
        self.assertEqual(pa.CAMERA_RADIUS_M, 0.05)
        self.assertEqual(pa.VIOLATION_EPS_M, 0.005)
        self.assertEqual(
            pa.LINK_RADII_M,
            {
                "shoulder": 0.11,
                "elbow": 0.08,
                "upper_arm": 0.065,
                "forearm": 0.055,
                "wrist1": 0.05,
                "wrist2": 0.05,
                "wrist3": 0.045,
            },
        )
        self.assertEqual(pa.PART_ORDER, tuple(pa.LINK_RADII_M))

    def test_imports_stay_pure_numpy(self) -> None:
        source = pathlib.Path(pa.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
        banned = ("isaacsim", "omni", "open3d", "trimesh", "scipy")
        for module in modules:
            for prefix in banned:
                self.assertFalse(
                    module == prefix or module.startswith(prefix + "."),
                    msg=f"physics_audit must not import {module}",
                )


class TestSimulatorIntegrationContract(unittest.TestCase):
    """Import-only checks: no Isaac boot, no episode, no policy path."""

    def test_mount_offset_is_explicit(self) -> None:
        from m2b.platform.isaac_sim import ARM_MOUNT_OFFSET_BASE_M

        self.assertEqual(ARM_MOUNT_OFFSET_BASE_M, (0.05, 0.0, 0.42))

    def test_config_has_optional_physics_log_path(self) -> None:
        from m2b.platform.isaac_sim import IsaacScanConfig

        self.assertIsNone(IsaacScanConfig().physics_log_path)
        self.assertEqual(
            IsaacScanConfig(physics_log_path="x.jsonl").physics_log_path,
            "x.jsonl",
        )

    def test_simulator_exposes_finalize_hook(self) -> None:
        from m2b.platform.isaac_sim import IsaacScanSimulator

        self.assertTrue(callable(getattr(IsaacScanSimulator, "finalize_physics_audit", None)))

    def test_fk_origins_apply_mount_offset_once(self) -> None:
        from rgbd_recon.robot.urdf_chain import DEFAULT_UR10E_URDF, load_ur10e_chain

        from m2b.platform.isaac_sim import _physics_joint_origins_base

        if not pathlib.Path(DEFAULT_UR10E_URDF).is_file():
            self.skipTest(f"UR10e URDF not found: {DEFAULT_UR10E_URDF}")
        chain = load_ur10e_chain()
        origins = _physics_joint_origins_base(chain, np.zeros(6))
        self.assertEqual(origins.shape, (len(pa.PART_ORDER), 3))
        # q=0: URDF shoulder is (0, 0, 0.1807) in base_link, so the audit
        # centre must be (0.05, 0, 0.6007) after the mounting offset.
        np.testing.assert_allclose(origins[0], (0.05, 0.0, 0.6007), atol=1e-4)
        # The elbow is the second joint origin, not a link midpoint: at q=0 it
        # sits 0.6127 m along +X from the shoulder in base_link.
        np.testing.assert_allclose(origins[1], (0.6627, 0.0, 0.6007), atol=1e-4)
        self.assertGreater(origins[1][0], origins[0][0])


class TestOfflineAuditMagnitude(unittest.TestCase):
    """Same synthetic geometry as the 2026-11-30 offline audit finding."""

    def test_shoulder_magnitude_matches_trimesh_offline_method(self) -> None:
        if trimesh is None:  # pragma: no cover
            self.skipTest("trimesh is not installed")

        # Documented D/GPT-6 event: shoulder axis sits 1.91 cm above the wing.
        gap = 0.0191
        vertices = np.array(
            [
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ]
        )
        mesh = trimesh.Trimesh(
            vertices=vertices, faces=[[0, 1, 2], [0, 2, 3]], process=False
        )
        query = trimesh.proximity.ProximityQuery(mesh)
        probe = np.array([[0.0, 0.0, gap]])
        offline_distance = float(
            np.linalg.norm(query.on_surface(probe)[0] - probe, axis=1)[0]
        )
        self.assertAlmostEqual(offline_distance, gap, places=6)

        out = _audit(
            _plane_points(z=0.0, n=201),
            origins=_origins(shoulder_z=gap),
        )
        offline_penetration = pa.LINK_RADII_M["shoulder"] - offline_distance
        self.assertAlmostEqual(out["penetration_m"], offline_penetration, places=4)
        # The audit's headline number for that event was ~9 cm.
        self.assertAlmostEqual(out["penetration_m"], 0.0909, places=4)


class TestPassiveRecording(unittest.TestCase):
    """Record/summary plumbing with a fake map; still no Isaac and no episode."""

    def test_jsonl_and_summary_roundtrip(self) -> None:
        import json
        import tempfile
        from dataclasses import replace

        from m2b.platform.action import ActionResult, ActionType, RobotAction
        from m2b.platform.isaac_sim import IsaacScanConfig, IsaacScanSimulator
        from rgbd_recon.transforms import Transform

        class _Map:
            def __init__(self, points: np.ndarray) -> None:
                self._points = points

            def surface_points(self) -> np.ndarray:
                return self._points

        class _Split:
            def __init__(self, target, env) -> None:
                self.target = target
                self.env = env

        with tempfile.TemporaryDirectory() as tmp:
            log_path = pathlib.Path(tmp) / "physics.jsonl"
            simulator = IsaacScanSimulator(
                None,
                episode_dir=tmp,
                episode_id="unit",
                config=IsaacScanConfig(physics_log_path=str(log_path)),
                log=lambda *_: None,
            )
            camera_matrix = np.eye(4, dtype=np.float64)
            camera_matrix[2, 3] = 0.03
            camera = Transform.from_matrix(
                camera_matrix, from_frame="camera_optical", to_frame="world"
            )
            base = Transform.from_matrix(
                np.eye(4), from_frame="mobile_base", to_frame="world"
            )
            action = RobotAction(action_id="direct_s000", action_type=ActionType.MOVE_ARM)
            result = ActionResult(
                action_id="direct_s000",
                execution_status="OK",
                actual_camera_pose=camera,
                actual_base_pose=base,
                actual_arm_state_rad=(0.0,) * 6,
                observation_valid=True,
            )

            simulator.target_env = _Split(_Map(_plane_points()), _Map(np.zeros((0, 3))))
            simulator._record_physics_audit(action, result)
            # H-style id: no decision step encoded -> executed-action ordinal.
            h_action = RobotAction(
                action_id="plan_0002_a1_move_to_view", action_type=ActionType.MOVE_ARM
            )
            simulator.target_env = _Split(
                _Map(np.zeros((0, 3))), _Map(np.zeros((0, 3)))
            )
            simulator._record_physics_audit(
                h_action, replace(result, action_id=h_action.action_id)
            )
            # D-style id carrying the runner step 7, still no surface observed.
            d_action = RobotAction(action_id="direct_s007", action_type=ActionType.MOVE_ARM)
            simulator._record_physics_audit(
                d_action, replace(result, action_id=d_action.action_id)
            )

            rows = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["step"], 0)
            self.assertEqual(rows[0]["step_source"], "action_id_direct_s")
            self.assertEqual(rows[0]["action_id"], "direct_s000")
            self.assertEqual(rows[0]["action_type"], "MOVE_ARM")
            self.assertIn("camera", [row["part"] for row in rows[0]["violations"]])
            self.assertAlmostEqual(rows[0]["penetration_m"], 0.02, places=9)
            self.assertEqual(rows[1]["step"], 1)
            self.assertEqual(rows[1]["step_source"], "executed_action_ordinal")
            self.assertEqual(rows[1]["skipped"], "no_observed_surface")
            self.assertEqual(rows[2]["step"], 7)
            self.assertEqual(rows[2]["step_source"], "action_id_direct_s")
            self.assertEqual(rows[2]["skipped"], "no_observed_surface")

            summary = simulator.finalize_physics_audit()
            self.assertIsNotNone(summary)
            assert summary is not None
            self.assertEqual(summary["steps"], 3)
            self.assertEqual(summary["violations_total"], 1)
            self.assertAlmostEqual(summary["max_penetration_m"], 0.02, places=9)
            self.assertEqual(summary["by_part"], {"camera": 1})
            summary_path = pathlib.Path(tmp) / "physics_summary.json"
            self.assertEqual(
                json.loads(summary_path.read_text(encoding="utf-8")), summary
            )
            # Idempotent: a second finalize neither rewrites nor returns a summary.
            self.assertIsNone(simulator.finalize_physics_audit())

    def test_disabled_path_is_silent(self) -> None:
        from m2b.platform.isaac_sim import IsaacScanConfig, IsaacScanSimulator

        simulator = IsaacScanSimulator(
            None,
            episode_dir=".",
            episode_id="unit",
            config=IsaacScanConfig(),
            log=lambda *_: None,
        )
        self.assertIsNone(simulator.finalize_physics_audit())


if __name__ == "__main__":
    unittest.main()

