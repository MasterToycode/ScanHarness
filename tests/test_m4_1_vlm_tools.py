"""Unit tests for the read-only session tool registry (no API, no Isaac)."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.vlm_tools import SessionToolRegistry, ToolError  # noqa: E402

SESSION = (
    PROJECT_ROOT
    / "runs"
    / "m3_2_2"
    / "scan_session"
    / "run_m3_2_2_attach3b_20261117_233916"
    / "m3_2_2_attach3b_20261117_233916"
    / "snapshots"
    / "snap_002_map0003.json"
)


def load_snapshot() -> dict:
    return json.loads(SESSION.read_text(encoding="utf-8"))


class RegistryContractTests(unittest.TestCase):
    def test_specs_are_openai_shaped_and_read_only(self):
        registry = SessionToolRegistry(load_snapshot())
        tools = registry.as_openai_tools()
        names = [t["function"]["name"] for t in tools]
        self.assertEqual(
            names,
            [
                "get_map_summary",
                "get_patch_quality",
                "get_frontiers",
                "get_candidate_views",
                "get_robot_state",
            ],
        )
        for tool in tools:
            self.assertEqual(tool["type"], "function")
            self.assertIn("parameters", tool["function"])
        # No tool name may imply motion.
        for name in names:
            for banned in ("move", "execute", "drive", "goto", "command"):
                self.assertNotIn(banned, name.lower())

    def test_map_summary_reports_snapshot_numbers(self):
        snapshot = load_snapshot()
        result = SessionToolRegistry(snapshot).call("get_map_summary", {})
        self.assertEqual(
            result["target_map"]["accumulated_points"],
            snapshot["target_map"]["accumulated_points"],
        )
        self.assertEqual(result["map_version"], snapshot["metadata"]["map_version"])
        self.assertIn("estimated_coverage__not_gt", result["target_map"])

    def test_patch_quality_returns_worst_first_and_single_patch(self):
        snapshot = load_snapshot()
        registry = SessionToolRegistry(snapshot)
        rows = registry.call("get_patch_quality", {"limit": 3})["patches"]
        self.assertEqual(len(rows), 3)
        scores = [r.get("completeness_score") for r in rows]
        self.assertEqual(scores, sorted(scores))
        patch_id = rows[0]["patch_id"]
        single = registry.call("get_patch_quality", {"patch_id": patch_id})
        self.assertTrue(single["found"])
        self.assertEqual(single["patch"]["patch_id"], patch_id)
        missing = registry.call("get_patch_quality", {"patch_id": "p_999_999_999"})
        self.assertFalse(missing["found"])

    def test_candidate_views_only_feasible_and_clamped(self):
        snapshot = load_snapshot()
        registry = SessionToolRegistry(snapshot)
        result = registry.call("get_candidate_views", {"limit": 40, "feasible_only": True})
        self.assertLessEqual(result["returned"], 15)  # server-side clamp
        for cand in result["candidates"]:
            self.assertTrue(cand["feasible"])
        # Every returned id must exist in the snapshot, otherwise a SELECT_VIEW
        # built from this tool result would be rejected by the validator.
        known = {c["candidate_id"] for c in snapshot["candidate_views"]["candidate_list"]}
        for cand in result["candidates"]:
            self.assertIn(cand["candidate_id"], known)

    def test_frontiers_and_robot_state_are_honest(self):
        registry = SessionToolRegistry(load_snapshot())
        frontiers = registry.call("get_frontiers", {"kind": "surface", "limit": 2})
        self.assertIn("surface", frontiers)
        self.assertNotIn("unknown", frontiers)
        robot = registry.call("get_robot_state", {})
        self.assertIn("base_position_world_m", robot)
        self.assertTrue(robot["unavailable"])  # velocity / covariance are not modelled
        self.assertIsNone(robot.get("base_velocity"))

    def test_unknown_tool_and_bad_arguments_are_errors(self):
        registry = SessionToolRegistry(load_snapshot())
        with self.assertRaises(ToolError):
            registry.call("drive_base", {})
        with self.assertRaises(ToolError):
            registry.call("get_patch_quality", {"limit": 999})

    def test_audit_records_every_call(self):
        registry = SessionToolRegistry(load_snapshot())
        registry.call("get_map_summary", {})
        registry.call("get_robot_state", {})
        self.assertEqual([r.name for r in registry.audit], ["get_map_summary", "get_robot_state"])
        self.assertTrue(all(r.ok for r in registry.audit))


if __name__ == "__main__":
    unittest.main()
