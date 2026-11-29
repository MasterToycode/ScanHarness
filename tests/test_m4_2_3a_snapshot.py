"""M4-2.3A: multires snapshot view + extended read-only tools."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from agent_harness.multires.online import OnlineMultiresMirror
from agent_harness.vlm_live import LiveWorldToolRegistry
from agent_harness.world.multires_adapter import build_multires_view
from rgbd_recon.transforms import Transform
from rgbd_recon.types import CameraIntrinsics

import numpy as np

W, H = 32, 24


def _sensor(depth_value: float = 0.6) -> SimpleNamespace:
    depth = np.full((H, W), depth_value, dtype=np.float32)
    mask = np.ones((H, W), dtype=bool)
    intrinsics = CameraIntrinsics(width=W, height=H, fx=25.0, fy=25.0, cx=(W - 1) / 2, cy=(H - 1) / 2)
    pose = Transform.from_translation((0.0, 0.0, 0.0), from_frame="camera_optical", to_frame="world")
    return SimpleNamespace(
        depth=depth,
        target_mask=mask,
        intrinsics=intrinsics,
        poses=SimpleNamespace(mapping=pose, actual=pose),
        simulation_frame_id=0,
    )


def _mirror() -> OnlineMultiresMirror:
    mirror = OnlineMultiresMirror(episode_id="ep", bounds=([-0.5, -0.5, -0.5], [0.5, 0.5, 1.5]))
    mirror.update_from_sensor(_sensor(), map_version=3, step=0)
    return mirror


def _snapshot() -> dict:
    return {
        "metadata": {
            "snapshot_id": "snap_001_map0003",
            "map_version": 3,
            "env_version": 1,
            "state_version": 2,
            "evidence_version": 3,
            "decision_step": 1,
            "snapshot_uid": "ep:snap_001_map0003",
        },
        "task_state": {"remaining_budget": 9, "completed_steps": 1},
        "robot_state": {"base_pose": {"x": 1.0}, "unavailable": ["base_velocity"]},
        "sensor_state": {},
        "target_map": {
            "surface_voxels": 100,
            "done_voxels": 20,
            "frontier_voxels": 80,
            "free_voxels": 500,
            "estimated_coverage": 0.2,
            "region_count": 48,
            "unresolved_region_count": 30,
        },
        "environment_map": {"occupancy_summary": {"occupied": 10, "free": 20, "unknown": 30}},
        "reconstruction_evidence": {"evidence_index": {"completeness.aggregate": {}}},
        "candidate_views": {"candidate_list": []},
        "agent_history": {
            "recent_decisions": [{"step": 0, "action": "SELECT_VIEW"}],
            "failed_candidates": [{"candidate_id": "c_bad"}],
        },
        "attachments": [],
        "notes": [],
    }


class MultiresViewTests(unittest.TestCase):
    def test_unavailable_without_mirror(self) -> None:
        view = build_multires_view(None, map_version=2, decision_step=1)
        self.assertFalse(view["available"])
        self.assertIn("reason", view)
        self.assertNotIn("ground_truth", repr(view).lower())

    def test_available_view_has_counts_and_versions(self) -> None:
        view = build_multires_view(_mirror(), map_version=3, decision_step=1)
        self.assertTrue(view["available"])
        self.assertGreater(view["coarse_surface_cells"], 0)
        self.assertGreater(view["fine_surface_cells"], 0)
        self.assertEqual(view["multires_map_version"], 3)
        self.assertFalse(view["stale"])
        self.assertIn("allocated_fraction", view)

    def test_stale_when_version_differs(self) -> None:
        view = build_multires_view(_mirror(), map_version=99, decision_step=4)
        self.assertTrue(view["stale"])
        self.assertFalse(view["consistency"]["coarse_fine_same_version"])


class ExtendedToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = _snapshot()
        world = SimpleNamespace(map_version=3, env_version=1, state_version=2)
        self.registry = LiveWorldToolRegistry(
            world=world, snapshot=self.snapshot, multires=_mirror()
        )

    def test_world_summary_aggregates_and_carries_versions(self) -> None:
        out = self.registry.call("get_world_summary", {})
        self.assertEqual(out["versions"]["map_version"], 3)
        data = out["data"]
        self.assertEqual(data["target"]["surface_voxels"], 100)
        self.assertTrue(data["multires"]["available"])
        self.assertEqual(data["budget"], 9)
        self.assertEqual(data["snapshot_uid"], "ep:snap_001_map0003")

    def test_multires_summary_tool(self) -> None:
        out = self.registry.call("get_multires_summary", {})
        self.assertTrue(out["data"]["available"])
        self.assertGreater(out["data"]["fine_surface_cells"], 0)

    def test_scan_history_tool_bounded(self) -> None:
        out = self.registry.call("get_scan_history", {"limit": 4})
        data = out["data"]
        self.assertEqual(data["failed_candidate_count"], 1)
        self.assertLessEqual(len(data["failed_candidates"]), 4)
        self.assertIn("region_observation_counts", data)
        self.assertIn("not attributed per candidate", data["note"])

    def test_local_surface_is_honest_without_map(self) -> None:
        out = self.registry.call("get_local_surface", {"region_id": "r1"})
        data = out["data"]
        self.assertFalse(data["available"])
        self.assertIn("reason", data)

    def test_unknown_tool_rejected(self) -> None:
        from agent_harness.vlm_live import ToolError

        with self.assertRaises(ToolError):
            self.registry.call("move_base", {})


if __name__ == "__main__":
    unittest.main()
