"""M4-2 tests: live world tools, real DeepSeek policy plumbing, gain fix.

These tests never touch the network. ``RealVLMPolicy`` accepts an ``urlopen``
seam, so the HTTP layer is replaced with a deterministic fake that returns
queued bodies; everything else (prompt construction, tool dispatch, parsing,
audit writes, validator compatibility) is the production code path.
"""

from __future__ import annotations

import json
import pathlib
import sys
import types
import unittest
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_harness.candidates import (  # noqa: E402
    CandidateGenerationConfig,
    GeneratedCandidate,
    _interleave_by_source,
)
from agent_harness.decisions import DecisionValidator  # noqa: E402
from agent_harness.vlm_live import (  # noqa: E402
    LiveWorldToolRegistry,
    RealVLMConfig,
    RealVLMPolicy,
    StaleSnapshotError,
    ToolError,
)


def _metric(value: float, unit: str = "ratio", availability: str = "available") -> dict[str, Any]:
    return {
        "value": value,
        "unit": unit,
        "availability": availability,
        "evidence_id": "x",
        "unavailable_reason": None,
    }


def _snapshot(*, map_version: int = 7, env_version: int = 2, state_version: int = 3) -> dict[str, Any]:
    candidates = [
        {
            "candidate_id": "c_patch",
            "source": "under_sampled_fill",
            "predicted_surface_gain": 310,
            "predicted_free_unknown_gain": 95,
            "predicted_total_gain": 314.75,
            "motion_cost": 1.2,
            "feasible": True,
            "feasibility_reason": "ok",
            "target_patch_ids": ["p_1_1_1"],
            "target_frontier_ids": [],
            "target_region_ids": [],
            "standoff_m": 0.45,
            "camera_pose_world_optical": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        },
        {
            "candidate_id": "c_overview",
            "source": "reliability_review",
            "predicted_surface_gain": 270,
            "predicted_free_unknown_gain": 2483,
            "predicted_total_gain": 296.0,
            "motion_cost": 0.8,
            "feasible": True,
            "feasibility_reason": "ok",
            "target_patch_ids": ["p_1_1_1"],
            "target_frontier_ids": ["sf_0_0_1"],
            "target_region_ids": [],
            "standoff_m": 0.6,
            "camera_pose_world_optical": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        },
        {
            "candidate_id": "c_infeasible",
            "source": "frontier_expand",
            "predicted_surface_gain": 900,
            "predicted_free_unknown_gain": 10,
            "predicted_total_gain": 900.5,
            "motion_cost": 9.0,
            "feasible": False,
            "feasibility_reason": "path_unreachable",
            "target_patch_ids": [],
            "target_frontier_ids": [],
            "target_region_ids": [],
            "standoff_m": 0.6,
            "camera_pose_world_optical": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        },
    ]
    evidence_index = {
        "completeness.completeness_score.aggregate": {
            "available": True,
            "valid": True,
            "value": 0.34,
            "unit": "ratio",
        },
        "reliability.reliability_score.aggregate": {
            "available": True,
            "valid": True,
            "value": 0.47,
            "unit": "ratio",
        },
        "exploration.surface_frontier_voxels.aggregate": {
            "available": True,
            "valid": True,
            "value": 1801,
            "unit": "count",
        },
        "completeness.patch_p_1_1_1.completeness_score": {
            "available": True,
            "valid": True,
            "value": 0.21,
            "unit": "ratio",
        },
    }
    return {
        "schema_version": "m3-2.2.snapshot.1",
        "metadata": {
            "snapshot_id": "snap_003_map0007",
            "episode_id": "ep_test",
            "run_id": "run_ep_test",
            "map_version": map_version,
            "env_version": env_version,
            "state_version": state_version,
            "evidence_version": map_version,
        },
        "task_state": {"remaining_budget": 4, "task_id": "test"},
        "target_map": {
            "surface_voxels": 3914,
            "done_voxels": 2113,
            "free_voxels": 11690,
            "frontier_voxels": 1801,
            "est_coverage": 0.54,
            "res_m": 0.02,
            "accumulated_points": 12000,
            "region_count": 48,
            "patch_count": 32,
            "patches": [
                {"patch_id": "p_1_1_1", "completeness_score": 0.21, "reliability_score": 0.3, "status": "under_sampled"},
                {"patch_id": "p_2_2_2", "completeness_score": 0.91, "reliability_score": 0.8, "status": "well_observed"},
            ],
            "observed_regions": [{"region_id": "fus_x0_yp", "status": "UNRESOLVED"}],
            "unknown_regions": [{"region_id": "fus_x0_yn", "status": "UNKNOWN"}],
            "frontier_bins": [],
        },
        "environment_map": {
            "occupied_voxels": 100,
            "free_voxels": 5000,
            "unknown_voxels": 900,
            "unknown_fraction": 0.13,
            "obstacle_count": 12,
        },
        "sensor_state": {"observation_valid": True, "frame_age_steps": 0},
        "robot_state": {
            "base_position_m": [1.35, 0.0, 0.3],
            "base_yaw_rad": 3.14,
            "joint_positions_rad": [0.1] * 6,
            "camera_pose_world_optical": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "observation_valid": True,
            "frame_age_steps": 0,
            "execution_status": "OK",
            "unavailable": ["base_velocity"],
        },
        "reconstruction_evidence": {
            "completeness": {
                "completeness_score": _metric(0.34),
                "support_observations": _metric(2.1, "count"),
                "direction_coverage": _metric(0.09),
            },
            "reliability": {
                "reliability_score": _metric(0.47),
                "cross_view_depth_residual_m": _metric(0.019, "m", "degraded"),
            },
            "exploration": {
                "surface_frontier_voxels": _metric(1801, "count"),
                "undone_surface_fraction": _metric(0.72),
            },
            "frontier": {
                "total_surface_bins": 1,
                "total_unknown_bins": 1,
                "surface_frontiers": [
                    {"frontier_id": "sf_0_0_1", "kind": "surface", "count": 269, "centroid_world_m": [0.1, 0.0, 0.5]}
                ],
                "unknown_frontiers": [
                    {"frontier_id": "fu_1_1_1", "kind": "free_unknown", "count": 400, "centroid_world_m": [0.2, 0.0, 0.5]}
                ],
            },
            "visibility": {"available": False, "entries": []},
            "evidence_index": evidence_index,
        },
        "candidate_views": {
            "available": True,
            "candidate_count": len(candidates),
            "total_candidates": len(candidates),
            "truncated": False,
            "candidate_list": candidates,
        },
        "agent_history": {
            "recent_decisions": [{"step": 0, "action": "SELECT_VIEW", "candidate_id": "c_patch"}],
            "failed_candidates": [{"candidate_id": "c_old", "reason": "pose_error_exceeded", "step": 1}],
            "exploration_progress": [{"step": 1, "new_surface_voxels": 120}],
        },
        "attachments": [],
        "notes": [],
    }


def _world(*, map_version: int = 7, env_version: int = 2, state_version: int = 3, evidence_version: int = 7) -> Any:
    return types.SimpleNamespace(
        map_version=map_version,
        env_version=env_version,
        state_version=state_version,
        evidence_version=evidence_version,
        target=types.SimpleNamespace(
            surface_voxels=3914,
            done_voxels=2113,
            free_voxels=11690,
            frontier_voxels=1801,
            est_coverage=0.54,
            region_count=48,
            patch_count=32,
            accumulated_points=12000,
            res_m=0.02,
        ),
        environment=types.SimpleNamespace(
            occupied_voxels=100,
            free_voxels=5000,
            unknown_voxels=900,
            unknown_fraction=0.13,
            obstacle_count=12,
        ),
        robot_sensor=types.SimpleNamespace(
            base_position_m=(1.35, 0.0, 0.3),
            base_yaw_rad=3.14,
            joint_positions_rad=(0.1,) * 6,
            camera_pose_world_optical=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            observation_valid=True,
            frame_age_steps=0,
            execution_status="OK",
            last_execution={},
            unavailable=("base_velocity",),
        ),
    )


def _context(world: Any, snapshot: dict[str, Any], *, tmp: pathlib.Path) -> dict[str, Any]:
    return {
        "step": 3,
        "remaining": 4,
        "world": world,
        "snapshot": snapshot,
        "failed_candidates": ({"candidate_id": "c_old", "reason": "pose_error_exceeded"},),
        "decision_history": ({"step": 2, "action": "SELECT_VIEW"},),
        "stop_denials": ({"step": 1, "blocking_conditions": ["missing metric: completeness_score"]},),
        "audit_dir": str(tmp / "vlm"),
    }


def _decision_payload(*, candidate_id: str = "c_patch") -> dict[str, Any]:
    return {
        "schema_version": "m3-2.2.decision.1",
        "decision_id": "vlm_step003",
        "based_on": {"snapshot_id": "snap_003_map0007", "map_version": 7, "evidence_version": 7},
        "reconstruction_assessment": {
            "completeness": "insufficient",
            "geometry_reliability": "partially_reliable",
            "exploration_status": "active",
            "structural_understanding": "uncertain",
        },
        "action": {
            "type": "SELECT_VIEW",
            "candidate_id": candidate_id,
            "target_patch_ids": ["p_1_1_1"],
            "motion_cost": 1.2,
        },
        "evidence_refs": ["completeness.completeness_score.aggregate"],
        "stop_recommendation": False,
        "reason": "completeness 0.34 and patch p_1_1_1 is under_sampled; surface gain 310 vs 270",
        "agent_name": "deepseek_vlm",
        "confidence": 0.7,
    }


class FakeResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = json.dumps(body).encode()

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._body


class FakeHTTP:
    def __init__(self, bodies: list[dict[str, Any]]) -> None:
        self.bodies = list(bodies)
        self.requests: list[Any] = []

    def __call__(self, request: Any, timeout: float | None = None) -> FakeResponse:
        self.requests.append(request)
        if not self.bodies:
            raise RuntimeError("no queued response")
        return FakeResponse(self.bodies.pop(0))


def _reply(content: str, *, reasoning: int = 100, finish: str = "stop") -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": finish, "message": {"content": content, "reasoning_content": "think"}}],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": reasoning + 50,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


class TestLiveWorldTools(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = _snapshot()
        self.world = _world()
        self.registry = LiveWorldToolRegistry(world=self.world, snapshot=self.snapshot)

    def test_tool_specs_are_read_only(self) -> None:
        names = {spec.name for spec in self.registry.specs()}
        self.assertEqual(
            names,
            {
                "get_map_summary",
                "get_patch_quality",
                "get_frontiers",
                "get_candidate_views",
                "get_robot_state",
                "get_region_evidence",
                "get_world_summary",
                "get_multires_summary",
                "get_scan_history",
                "get_local_surface",
            },
        )
        for spec in self.registry.specs():
            for bad in ("move", "execute", "drive", "goto", "command"):
                self.assertNotIn(bad, spec.name)

    def test_every_response_carries_live_versions(self) -> None:
        result = self.registry.call("get_map_summary", {})
        self.assertEqual(result["versions"]["map_version"], 7)
        self.assertEqual(result["data"]["target"]["surface_voxels"], 3914)
        self.assertTrue(any(r.name == "get_map_summary" for r in self.registry.calls))

    def test_patch_quality_sorted_worst_first(self) -> None:
        result = self.registry.call("get_patch_quality", {"limit": 2})
        patches = result["data"]["patches"]
        self.assertEqual([p["patch_id"] for p in patches], ["p_1_1_1", "p_2_2_2"])

    def test_candidate_limit_is_clamped(self) -> None:
        result = self.registry.call("get_candidate_views", {"limit": 40})
        self.assertLessEqual(result["data"]["count"], 15)
        self.assertIn("clamps", result["data"]["note"])

    def test_frontier_filter_and_robot_state(self) -> None:
        result = self.registry.call("get_frontiers", {"kind": "surface"})
        self.assertEqual({f["frontier_id"] for f in result["data"]["frontiers"]}, {"sf_0_0_1"})
        robot = self.registry.call("get_robot_state", {})
        self.assertTrue(robot["data"]["available"])
        self.assertEqual(robot["data"]["unavailable"], ["base_velocity"])

    def test_unknown_tool_and_bad_args(self) -> None:
        with self.assertRaises(ToolError):
            self.registry.call("move_base", {"x": 1})
        with self.assertRaises(ToolError):
            self.registry.call("get_patch_quality", {"limit": "many"})


class TestRealVLMPolicy(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.snapshot = _snapshot()
        self.world = _world()
        self.context = _context(self.world, self.snapshot, tmp=self.tmp)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _policy(self, bodies: list[dict[str, Any]], **overrides: Any) -> tuple[RealVLMPolicy, FakeHTTP]:
        http = FakeHTTP(bodies)
        config = RealVLMConfig(
            thinking_level="high",
            enable_multimodal=False,
            enable_tools=False,
            output_dir=str(self.tmp / "vlm"),
            **overrides,
        )
        policy = RealVLMPolicy(config, api_key="test-key-not-real", api_key_source="unit-test", urlopen=http)
        policy.bind_live_context(self.context)
        return policy, http

    def test_decide_parses_and_validates(self) -> None:
        policy, http = self._policy([_reply(json.dumps(_decision_payload()))])
        decision = policy.decide(self.snapshot)
        self.assertEqual(decision.action.kind.value, "SELECT_VIEW")
        self.assertEqual(decision.action.candidate_id, "c_patch")
        result = DecisionValidator(self.snapshot).validate(decision)
        self.assertTrue(result.ok, [i.code for i in result.issues])
        body = json.loads(http.requests[0].data)
        self.assertEqual(body["thinking"], {"type": "enabled", "budget_tokens": 4096})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(policy.call_count, 1)
        # M4-2.2A: one audit directory per API attempt (step_003/attempt_00).
        audit = self.tmp / "vlm" / "step_003" / "attempt_00"
        for name in ("request_log.json", "response_raw.json", "decision.json", "run_meta.json"):
            self.assertTrue((audit / name).exists(), name)
        # the key must never be written to disk
        for path in audit.rglob("*"):
            if path.is_file():
                self.assertNotIn("test-key-not-real", path.read_text(encoding="utf-8", errors="ignore"))

    def test_stale_snapshot_is_refused(self) -> None:
        policy, _ = self._policy([_reply(json.dumps(_decision_payload()))])
        stale_world = _world(map_version=8)
        policy.bind_live_context(_context(stale_world, self.snapshot, tmp=self.tmp))
        with self.assertRaises(StaleSnapshotError):
            policy.decide(self.snapshot)

    def test_tool_loop_dispatches_and_records(self) -> None:
        first = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_patch_quality", "arguments": '{"limit": 2}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 900, "completion_tokens": 60},
        }
        second = _reply(json.dumps(_decision_payload()))
        http = FakeHTTP([first, second])
        config = RealVLMConfig(
            thinking_level="off",
            enable_multimodal=False,
            enable_tools=True,
            output_dir=str(self.tmp / "vlm"),
        )
        policy = RealVLMPolicy(config, api_key="k", urlopen=http)
        policy.bind_live_context(self.context)
        decision = policy.decide(self.snapshot)
        self.assertEqual(decision.action.candidate_id, "c_patch")
        self.assertEqual(http.bodies, [])
        self.assertGreaterEqual(policy.last_record["usage"]["tool_calls"], 1)
        self.assertEqual(policy.last_record["thinking_level"], "off")

    def test_empty_content_retries_with_bigger_budget(self) -> None:
        empty = _reply("", reasoning=4000, finish="length")
        good = _reply(json.dumps(_decision_payload()))
        policy, http = self._policy([empty, good])
        decision = policy.decide(self.snapshot)
        self.assertEqual(decision.action.kind.value, "SELECT_VIEW")
        first = json.loads(http.requests[0].data)
        second = json.loads(http.requests[1].data)
        self.assertGreater(second["max_tokens"], first["max_tokens"])

    def test_control_fields_cannot_sneak_through_validator(self) -> None:
        payload = _decision_payload()
        payload["action"]["joint_angles"] = [0.1] * 6
        policy, _ = self._policy([_reply(json.dumps(payload))])
        with self.assertRaises(ValueError):
            policy.decide(self.snapshot)
        rejected = (
            self.tmp / "vlm" / "step_003" / "attempt_00" / "control_field_rejected.json"
        )
        self.assertTrue(rejected.exists())
        self.assertIn("joint", rejected.read_text(encoding="utf-8"))


class TestCandidateGainFix(unittest.TestCase):
    def test_free_unknown_is_discounted_and_capped(self) -> None:
        config = CandidateGenerationConfig()
        self.assertEqual(config.free_unknown_weight, 0.05)
        surface, free = 270, 2483
        free_used = min(float(free), config.free_gain_cap_ratio * surface + config.free_gain_cap_floor)
        total = surface + config.free_unknown_weight * free_used
        self.assertLess(total, surface + 0.15 * free)
        self.assertLess(total, 400.0)

    def test_interleave_puts_multiple_sources_in_the_visible_slice(self) -> None:
        def make(cid: str, source: str, gain: float) -> GeneratedCandidate:
            return GeneratedCandidate(
                candidate_id=cid,
                source=source,
                target_patch_ids=(),
                target_frontier_ids=(),
                target_point_world=(0.0, 0.0, 0.0),
                camera_pose_world_optical=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
                base_pose_world=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
                predicted_surface_gain=int(gain),
                predicted_free_unknown_gain=0,
                predicted_total_gain=gain,
                feasible=True,
                feasibility_reason="ok",
                motion_cost=1.0,
                path_length_m=1.0,
                arm_cost_rad=0.0,
                clearance_m=0.5,
                standoff_m=0.45,
                quality_priority=1.0,
            )

        candidates = [
            make("a1", "legacy_pool", 10),
            make("a2", "legacy_pool", 9),
            make("a3", "legacy_pool", 8),
            make("b1", "evidence_geometry", 7),
            make("c1", "direction_gap", 6),
        ]
        ordered = _interleave_by_source(candidates)
        self.assertEqual([c.candidate_id for c in ordered[:3]], ["a1", "b1", "c1"])


if __name__ == "__main__":
    unittest.main()
