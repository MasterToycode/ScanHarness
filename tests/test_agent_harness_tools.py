"""Unit tests for the M3-1 harness primitives: trace, tools, viewpoint, completion.

Pure ``unittest`` + NumPy; no Isaac Sim, no real belief/state implementation.
The fake belief/state objects record which methods were called so the
read-only guarantee of the tool layer is asserted, not assumed.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from agent_harness.completion import ConservativeCompletionController
from agent_harness.contracts import (
    AgentStateSnapshot,
    CandidateView,
    CompletionBasis,
    DecisionAction,
    DecisionSource,
    EpisodeStatus,
    MapSummary,
    RegionStatus,
    RegionSummary,
    TraceEvent,
    TraceEventType,
)
from agent_harness.tools import NO_GLOBAL_PROVIDER_REASON, AgentToolInterface
from agent_harness.trace import ExecutionTrace
from agent_harness.viewpoint import (
    LEGACY_POOL_SOURCE,
    LegacyPoolViewpointProvider,
    validate_view_decision,
    view_decision_from_wire,
)
from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform

_READ_TOOLS = {
    "get_map_summary",
    "list_regions",
    "get_region",
    "get_observation_history",
    "get_agent_state",
    "get_last_execution",
    "list_candidate_views",
}
_WRITE_TOOLS = {"propose_view", "submit_decision", "export_snapshot"}


# --------------------------------------------------------------------- fakes


def _pose(x: float = 0.5, y: float = 0.0, z: float = 0.4, yaw: float = 0.0) -> Transform:
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Transform(rotation, np.array([x, y, z], dtype=np.float64), CAMERA_OPTICAL_FRAME, WORLD_FRAME)


def _region(region_id: str, status: RegionStatus = RegionStatus.OBSERVED) -> RegionSummary:
    return RegionSummary(
        region_id=region_id,
        status=status,
        observed_surface_count=120,
        observation_count=3,
        first_observed_step=1,
        last_observed_step=3,
        angular_diversity=0.5,
        confidence=None,
        confidence_basis=None,
        frontier_voxel_count=4,
        done_surface_count=80,
        bounds_lo=(0.0, 0.0, 0.0),
        bounds_hi=(1.0, 1.0, 0.5),
    )


def _summary(*, map_version: int = 3, n_surface: int = 400) -> MapSummary:
    return MapSummary(
        map_version=map_version,
        res_m=0.02,
        bounds_lo=(-2.0, -1.0, 0.0),
        bounds_hi=(2.0, 1.0, 1.0),
        dims=(200, 100, 50),
        n_voxels=200 * 100 * 50,
        n_surface=n_surface,
        n_done=200,
        n_frontier=17,
        n_free=500,
        n_unknown=900,
        est_coverage=0.8,
        n_frames=6,
        region_count=4,
        unresolved_region_count=0,
        unknown_region_count=0,
    )


class FakeBelief:
    """Read-only belief stand-in that records every call and refuses to mutate."""

    def __init__(self, *, map_version=3, regions=(), unknown=(), unresolved=(), summary=None,
                 history=(), fail_summary=False):
        self.map_version = int(map_version)
        self._regions = tuple(regions)
        self._unknown = tuple(unknown)
        self._unresolved = tuple(unresolved)
        self._summary = summary if summary is not None else _summary(map_version=map_version)
        self._history = tuple(history)
        self._fail_summary = fail_summary
        self.calls: list[str] = []
        self.mutating_calls: list[str] = []

    # -- read surface ---------------------------------------------------
    def get_map_summary(self):
        self.calls.append("get_map_summary")
        if self._fail_summary:
            raise RuntimeError("summary exploded")
        return self._summary

    def get_region_summaries(self):
        self.calls.append("get_region_summaries")
        return self._regions

    def get_region_summary(self, region_id: str):
        self.calls.append("get_region_summary")
        for region in self._regions:
            if region.region_id == region_id:
                return region
        raise KeyError(region_id)

    def get_unknown_regions(self):
        self.calls.append("get_unknown_regions")
        return self._unknown

    def get_unresolved_regions(self):
        self.calls.append("get_unresolved_regions")
        return self._unresolved

    def get_observation_history(self, region_id=None):
        self.calls.append("get_observation_history")
        if region_id is None:
            return self._history
        return tuple(row for row in self._history if row.get("region_id") == region_id)

    def export_snapshot(self, output_dir):
        self.mutating_calls.append("export_snapshot")
        path = Path(output_dir) / "belief_snapshot.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"map_version": self.map_version}), encoding="utf-8")
        return str(path)

    # -- methods the tool layer must never touch -------------------------
    def update_from_observation(self, *args, **kwargs):
        self.mutating_calls.append("update_from_observation")
        raise AssertionError("tool layer mutated the belief map")

    def restore_snapshot(self, *args, **kwargs):
        self.mutating_calls.append("restore_snapshot")
        raise AssertionError("tool layer restored a snapshot")


class FakeState:
    """Agent-state stand-in exposing only snapshot() plus mutators that must not run."""

    def __init__(self, *, episode_status=EpisodeStatus.RUNNING, last_execution_result=None,
                 valid_observation_count=3):
        self.calls: list[str] = []
        self._snapshot = AgentStateSnapshot(
            run_id="run_test",
            episode_id="ep_test",
            episode_status=episode_status,
            map_version=3,
            decision_step=2,
            motion_step=1,
            observation_count=4,
            valid_observation_count=valid_observation_count,
            invalid_observation_count=1,
            current_camera_pose=None,
            current_robot_pose=None,
            last_action=None if last_execution_result is None else {"action_type": "CAPTURE_RGBD"},
            last_execution_result=last_execution_result,
            unresolved_regions=(),
            completion_status="RUNNING",
            updated_utc="2026-11-16T00:00:00Z",
        )

    def snapshot(self):
        self.calls.append("snapshot")
        return self._snapshot

    def record_observation(self, *args, **kwargs):
        self.calls.append("record_observation")
        raise AssertionError("tool layer recorded an observation")

    def save_checkpoint(self):
        self.calls.append("save_checkpoint")
        raise AssertionError("tool layer saved a checkpoint")


# ----------------------------------------------------------------- Test A


class ExecutionTraceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.episode_id = "ep_test"

    def _event(self, event_id: str, *, step: int = 0, event_type=TraceEventType.EPISODE_START) -> TraceEvent:
        return TraceEvent(
            event_id=event_id,
            episode_id=self.episode_id,
            decision_step=step,
            event_type=event_type,
            timestamp="2026-11-16T00:00:00Z",
            detail={"note": f"step_{step}"},
        )

    def test_append_read_and_crash_recovery(self) -> None:
        trace = ExecutionTrace(self.root, episode_id=self.episode_id)
        self.assertEqual(trace.path(), self.root / "episodes" / self.episode_id / "trace.jsonl")

        expected = []
        for step in range(3):
            event = self._event(trace.next_event_id(), step=step)
            trace.append(event)
            expected.append(event.as_dict())
        trace.close()

        self.assertEqual(trace.read_events(), tuple(expected))
        lines = trace.path().read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3, "one JSON object per line")
        self.assertEqual([json.loads(line)["event_id"] for line in lines],
                         ["evt_000001", "evt_000002", "evt_000003"])

        # "Crash" and resume: the id counter continues after the on-disk maximum.
        resumed = ExecutionTrace(self.root, episode_id=self.episode_id)
        first_after_restart = resumed.next_event_id()
        self.assertEqual(first_after_restart, "evt_000004")
        fourth = self._event(first_after_restart, step=3)
        resumed.append(fourth)

        events = resumed.read_events()
        self.assertEqual(len(events), 4)
        self.assertEqual(events[:3], tuple(expected))
        self.assertEqual(events[3], fourth.as_dict())

    def test_append_only_rejects_replayed_and_malformed_ids(self) -> None:
        trace = ExecutionTrace(self.root, episode_id=self.episode_id)
        trace.append(self._event(trace.next_event_id()))
        with self.assertRaises(ValueError):
            trace.append(self._event("evt_000001"))
        with self.assertRaises(ValueError):
            trace.append(self._event("not-an-event-id"))
        with self.assertRaises(ValueError):
            trace.append(
                TraceEvent(
                    event_id="evt_000009",
                    episode_id="other_episode",
                    decision_step=0,
                    event_type=TraceEventType.EPISODE_START,
                    timestamp="2026-11-16T00:00:00Z",
                )
            )
        self.assertEqual(len(trace.read_events()), 1, "rejected events must not reach the file")

    def test_partial_crash_tail_is_skipped_and_append_keeps_lines_separate(self) -> None:
        trace = ExecutionTrace(self.root, episode_id=self.episode_id)
        trace.append(self._event(trace.next_event_id()))
        with trace.path().open("a", encoding="utf-8") as handle:
            handle.write('{"event_id": "evt_000002", "episode_id": "ep_test"')  # crashed mid-write

        resumed = ExecutionTrace(self.root, episode_id=self.episode_id)
        self.assertEqual(resumed.next_event_id(), "evt_000002", "only complete lines advance the counter")
        resumed.append(self._event("evt_000002", step=1))

        events = resumed.read_events()
        self.assertEqual([event["event_id"] for event in events], ["evt_000001", "evt_000002"])
        self.assertEqual(resumed.last_read_skipped_lines, (2,), "the truncated write is reported, not hidden")
        lines = resumed.path().read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3, "the crash fragment keeps its own line; nothing is rewritten")
        self.assertEqual(json.loads(lines[2])["event_id"], "evt_000002")

    def test_closed_trace_refuses_writes_and_episodes_are_isolated(self) -> None:
        trace = ExecutionTrace(self.root, episode_id=self.episode_id)
        trace.close()
        with self.assertRaises(RuntimeError):
            trace.next_event_id()

        other = ExecutionTrace(self.root, episode_id="ep_other")
        other.append(
            TraceEvent(
                event_id=other.next_event_id(),
                episode_id="ep_other",
                decision_step=0,
                event_type=TraceEventType.EPISODE_START,
                timestamp="2026-11-16T00:00:00Z",
            )
        )
        self.assertNotEqual(other.path(), trace.path())
        self.assertEqual(trace.read_events(), (), "episode traces must not share a file")


# ----------------------------------------------------------------- Test B


class ToolErrorPathTests(unittest.TestCase):
    def test_envelope_and_errors_without_backends(self) -> None:
        tools = AgentToolInterface()
        calls = {
            "get_map_summary": tools.get_map_summary(),
            "list_regions": tools.list_regions(),
            "get_region": tools.get_region("r1"),
            "get_observation_history": tools.get_observation_history(),
            "get_agent_state": tools.get_agent_state(),
            "get_last_execution": tools.get_last_execution(),
        }
        for name, result in calls.items():
            with self.subTest(tool=name):
                self.assertEqual(set(result), {"ok", "data", "error"})
                self.assertFalse(result["ok"])
                self.assertIsNone(result["data"])
                self.assertTrue(result["error"])

    def test_belief_exception_is_captured_not_raised(self) -> None:
        tools = AgentToolInterface(belief=FakeBelief(fail_summary=True))
        result = tools.get_map_summary()
        self.assertFalse(result["ok"])
        self.assertIn("RuntimeError", result["error"])
        self.assertIn("summary exploded", result["error"])

    def test_unknown_region_and_bad_status(self) -> None:
        belief = FakeBelief(regions=[_region("r1")])
        tools = AgentToolInterface(belief=belief)
        result = tools.get_region("does_not_exist")
        self.assertFalse(result["ok"])
        self.assertIn("unknown region_id", result["error"])

        bad_status = tools.list_regions(status="bogus")
        self.assertFalse(bad_status["ok"])
        self.assertIn("unknown region status", bad_status["error"])

        empty_region = tools.get_region("")
        self.assertFalse(empty_region["ok"])

    def test_bad_history_limit_is_rejected(self) -> None:
        tools = AgentToolInterface(belief=FakeBelief(history=({"observation_id": "obs_1"},)))
        self.assertFalse(tools.get_observation_history(limit=0)["ok"])
        self.assertFalse(tools.get_observation_history(limit=True)["ok"])  # type: ignore[arg-type]


# ----------------------------------------------------------------- Test C


class ToolReadOnlyTests(unittest.TestCase):
    def _tools(self) -> tuple[AgentToolInterface, FakeBelief, FakeState]:
        belief = FakeBelief(
            regions=[_region("r1"), _region("r2", RegionStatus.UNRESOLVED)],
            unknown=[_region("r3", RegionStatus.UNKNOWN)],
            unresolved=[_region("r2", RegionStatus.UNRESOLVED)],
            history=(
                {"observation_id": "obs_000001", "region_id": "r1"},
                {"observation_id": "obs_000002", "region_id": "r1"},
                {"observation_id": "obs_000003", "region_id": "r2"},
            ),
        )
        state = FakeState(last_execution_result={"status": "OK", "observation_valid": True})
        return AgentToolInterface(belief=belief, state=state), belief, state

    def test_read_tools_only_use_get_methods(self) -> None:
        tools, belief, state = self._tools()
        results = {
            "get_map_summary": tools.get_map_summary(),
            "list_regions": tools.list_regions(),
            "list_regions_filtered": tools.list_regions(status="unresolved"),
            "get_region": tools.get_region("r1"),
            "get_observation_history": tools.get_observation_history(limit=2),
            "get_agent_state": tools.get_agent_state(),
            "get_last_execution": tools.get_last_execution(),
            "list_candidate_views": tools.list_candidate_views(),
        }
        for name, result in results.items():
            with self.subTest(tool=name):
                self.assertTrue(result["ok"], msg=result["error"])

        self.assertEqual(belief.mutating_calls, [], "read tools must not mutate the belief map")
        self.assertEqual(state.calls, ["snapshot", "snapshot"], "read tools only snapshot the state")
        self.assertTrue(set(belief.calls) <= {
            "get_map_summary",
            "get_region_summaries",
            "get_region_summary",
            "get_observation_history",
            "get_unknown_regions",
            "get_unresolved_regions",
        })
        self.assertIn("get_map_summary", belief.calls)

        self.assertEqual(result_of(results["get_observation_history"])["count"], 2)
        self.assertEqual(len(result_of(results["get_observation_history"])["observations"]), 2)
        self.assertEqual(result_of(results["list_regions_filtered"])["count"], 1)

        before = list(belief.calls)
        candidate_views = tools.list_candidate_views()
        self.assertEqual(result_of(candidate_views)["reason"], NO_GLOBAL_PROVIDER_REASON)
        self.assertEqual(belief.calls, before, "list_candidate_views must not query the belief map")

    def test_write_tools_do_not_execute_or_mutate(self) -> None:
        tools, belief, state = self._tools()
        proposal = tools.propose_view("r1", camera_pose=_pose())
        self.assertTrue(proposal["ok"], msg=proposal["error"])
        self.assertFalse(proposal["data"]["executed"])
        self.assertEqual(tools.describe()["pending_view_proposals"], 1)

        decision = tools.submit_decision(
            "CONTINUE",
            target_region="r1",
            target_camera_pose={"position_m": [0.5, 0.0, 0.4], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]},
            rationale="cover the nose",
        )
        self.assertTrue(decision["ok"], msg=decision["error"])
        self.assertEqual(decision["data"]["action"], "CONTINUE")
        self.assertFalse(decision["data"]["applied"])
        self.assertEqual(decision["data"]["map_version_used"], 3)
        self.assertEqual(tools.describe()["pending_decisions"], 1)

        wrong_frames = Transform(np.eye(3), np.array([0.1, 0.0, 0.0]), "world", CAMERA_OPTICAL_FRAME)
        self.assertFalse(tools.propose_view("r1", camera_pose=wrong_frames)["ok"])
        self.assertFalse(tools.submit_decision("FLY")["ok"])
        self.assertFalse(tools.submit_decision("CONTINUE", bogus_field=1)["ok"])

        self.assertEqual(belief.mutating_calls, [], "propose/submit must not touch belief writes")
        self.assertEqual(state.calls, ["snapshot"], "only decision validation reads the agent state")

    def test_export_snapshot_writes_through_belief_only(self) -> None:
        tools, belief, _state = self._tools()
        with tempfile.TemporaryDirectory() as tmp:
            result = tools.export_snapshot(output_dir=tmp)
        self.assertTrue(result["ok"], msg=result["error"])
        self.assertTrue(result["data"]["snapshot_path"])
        self.assertEqual(belief.mutating_calls, ["export_snapshot"])
        self.assertFalse(AgentToolInterface().export_snapshot()["ok"])


def result_of(envelope: dict) -> dict:
    assert envelope["ok"], envelope["error"]
    return envelope["data"]


# ----------------------------------------------------------------- Test D


def _complete_belief(**kwargs) -> FakeBelief:
    return FakeBelief(regions=[_region("r1")], **kwargs)


def _incomplete_belief() -> FakeBelief:
    return FakeBelief(
        regions=[_region("r1"), _region("r2", RegionStatus.UNRESOLVED)],
        unknown=[_region("r3", RegionStatus.UNKNOWN)],
        unresolved=[_region("r2", RegionStatus.UNRESOLVED)],
        summary=_summary(n_surface=400),
    )


class CompletionControllerTests(unittest.TestCase):
    def test_default_reports_complete_but_never_allows_stop(self) -> None:
        report = ConservativeCompletionController().evaluate(
            belief_map=_complete_belief(), agent_state=FakeState().snapshot()
        )
        self.assertEqual(report.status, EpisodeStatus.STOP_COMPLETE)
        self.assertFalse(report.stop_allowed)
        self.assertEqual(report.basis, CompletionBasis.COMPLETION_CONTROLLER)
        self.assertIn("completion_not_allowed", report.reasons)
        self.assertEqual(report.evidence["map_summary"]["map_version"], 3)
        self.assertEqual(report.evidence["unknown_region_count"], 0)
        self.assertIn("done_over_discovered_surface", report.evidence["est_coverage_basis"])
        self.assertNotIn("ground_truth", json.dumps(report.as_dict()).lower())

    def test_permission_plus_complete_map_allows_stop(self) -> None:
        report = ConservativeCompletionController(allow_complete=True).evaluate(
            belief_map=_complete_belief(), agent_state=FakeState().snapshot()
        )
        self.assertEqual(report.status, EpisodeStatus.STOP_COMPLETE)
        self.assertTrue(report.stop_allowed)
        self.assertEqual(report.basis, CompletionBasis.COMPLETION_CONTROLLER)

    def test_unresolved_or_unknown_regions_keep_running(self) -> None:
        controller = ConservativeCompletionController(allow_complete=True)
        report = controller.evaluate(
            belief_map=_incomplete_belief(), agent_state=FakeState().snapshot(), budget_exhausted=False
        )
        self.assertEqual(report.status, EpisodeStatus.RUNNING)
        self.assertFalse(report.stop_allowed)
        self.assertEqual(report.basis, CompletionBasis.NONE)
        self.assertIn("unresolved_regions=1", report.reasons)
        self.assertIn("unknown_regions=1", report.reasons)

    def test_budget_and_sensor_report_but_never_authorise_a_stop(self) -> None:
        belief = _incomplete_belief()
        state = FakeState().snapshot()

        default_budget = ConservativeCompletionController().evaluate(
            belief_map=belief, agent_state=state, budget_exhausted=True
        )
        self.assertEqual(default_budget.status, EpisodeStatus.RUNNING)
        self.assertFalse(default_budget.stop_allowed)
        self.assertEqual(default_budget.basis, CompletionBasis.BUDGET)

        allowed_budget = ConservativeCompletionController(allow_complete=True).evaluate(
            belief_map=belief, agent_state=state, budget_exhausted=True
        )
        self.assertEqual(allowed_budget.status, EpisodeStatus.STOP_BUDGET)
        self.assertFalse(allowed_budget.stop_allowed, "a budget stop is the runner's decision, not completion")
        self.assertEqual(allowed_budget.basis, CompletionBasis.BUDGET)

        default_sensor = ConservativeCompletionController().evaluate(
            belief_map=_complete_belief(), agent_state=state, sensor_healthy=False
        )
        self.assertEqual(default_sensor.status, EpisodeStatus.RUNNING)
        self.assertFalse(default_sensor.stop_allowed)
        self.assertEqual(default_sensor.basis, CompletionBasis.SENSOR)

        allowed_sensor = ConservativeCompletionController(allow_complete=True).evaluate(
            belief_map=_complete_belief(), agent_state=state, sensor_healthy=False
        )
        self.assertEqual(allowed_sensor.status, EpisodeStatus.STOP_SENSOR_FAILURE)
        self.assertFalse(allowed_sensor.stop_allowed, "a sensor stop is not a completion")
        self.assertEqual(allowed_sensor.basis, CompletionBasis.SENSOR)

        complete_with_budget = ConservativeCompletionController(allow_complete=True).evaluate(
            belief_map=_complete_belief(), agent_state=state, budget_exhausted=True
        )
        self.assertEqual(complete_with_budget.status, EpisodeStatus.STOP_COMPLETE)
        self.assertTrue(complete_with_budget.stop_allowed)
        self.assertEqual(complete_with_budget.basis, CompletionBasis.COMPLETION_CONTROLLER)

    def test_blocked_and_empty_map_are_not_complete(self) -> None:
        controller = ConservativeCompletionController(allow_complete=True)
        blocked = controller.evaluate(
            belief_map=_incomplete_belief(), agent_state=FakeState().snapshot(), feasible_candidates=0
        )
        self.assertEqual(blocked.status, EpisodeStatus.STOP_BLOCKED)
        self.assertFalse(blocked.stop_allowed)
        self.assertEqual(blocked.basis, CompletionBasis.BLOCKED)

        empty = controller.evaluate(
            belief_map=FakeBelief(summary=_summary(n_surface=0)), agent_state=FakeState().snapshot()
        )
        self.assertEqual(empty.status, EpisodeStatus.RUNNING)
        self.assertFalse(empty.stop_allowed)
        self.assertIn("map_has_no_surface", empty.reasons)

    def test_missing_belief_or_zero_observations_never_complete(self) -> None:
        controller = ConservativeCompletionController(allow_complete=True)
        no_belief = controller.evaluate(belief_map=None, agent_state=FakeState().snapshot())
        self.assertEqual(no_belief.status, EpisodeStatus.RUNNING)
        self.assertEqual(no_belief.basis, CompletionBasis.NONE)
        self.assertIn("belief_map_unavailable", no_belief.reasons)

        no_observations = controller.evaluate(
            belief_map=_complete_belief(), agent_state=FakeState(valid_observation_count=0).snapshot()
        )
        self.assertEqual(no_observations.status, EpisodeStatus.RUNNING)
        self.assertIn("no_valid_observations", no_observations.reasons)

    def test_raising_belief_is_reported_not_raised(self) -> None:
        report = ConservativeCompletionController(allow_complete=True).evaluate(
            belief_map=FakeBelief(fail_summary=True), agent_state=FakeState().snapshot()
        )
        self.assertEqual(report.status, EpisodeStatus.RUNNING)
        self.assertEqual(report.basis, CompletionBasis.NONE)
        self.assertTrue(any(reason.startswith("belief_query_failed") for reason in report.reasons))


# ----------------------------------------------------------------- Test E


class _FakePose:
    """Duck-typed pose that may hold NaN, which Transform itself rejects."""

    def __init__(self, rotation, translation):
        self.rotation = np.asarray(rotation, dtype=np.float64)
        self.translation = np.asarray(translation, dtype=np.float64)
        self.from_frame = CAMERA_OPTICAL_FRAME
        self.to_frame = WORLD_FRAME


class _FakeVoxelMap:
    def surface_points(self):
        return np.zeros((0, 3), dtype=np.float64)


class _FakePoolCandidate:
    def __init__(self, candidate_id="t0_frontier_r1.25_a00_h0.10", pose=None, target=(0.0, 0.0, 0.3)):
        self.candidate_id = candidate_id
        self.camera_pose = pose if pose is not None else _pose(0.5, 0.0, 0.4)
        self.target_world = np.asarray(target, dtype=np.float64)
        self.kind = "frontier"
        self.metadata = {"target_index": 0, "radius_m": 1.25}


class _FakeFeasibility:
    def __init__(self, ok: bool, reason=None):
        self.ok = ok
        self.reason = reason


class _FakeScoredCandidate:
    def __init__(self, candidate, score, feasibility):
        self.candidate = candidate
        self.score = score
        self.feasibility = feasibility


class ViewpointTests(unittest.TestCase):
    def test_xyzw_wire_roundtrip_stays_wxyz_internally(self) -> None:
        half = math.pi / 4.0
        payload = {
            "decision_id": "dec_000001",
            "action": "continue",
            "target_region": "r1",
            "target_camera_pose": {
                "position_m": [0.5, -0.25, 0.4],
                "orientation_xyzw": [0.0, 0.0, math.sin(half), math.cos(half)],
            },
            "map_version_used": 3,
            "rationale": "look at the nose",
        }
        decision = view_decision_from_wire(payload)
        self.assertEqual(decision.action, DecisionAction.CONTINUE)
        self.assertEqual(decision.source, DecisionSource.EXTERNAL_AGENT)
        pose = decision.target_camera_pose
        self.assertIsNotNone(pose)
        self.assertEqual(pose.from_frame, CAMERA_OPTICAL_FRAME)
        self.assertEqual(pose.to_frame, WORLD_FRAME)
        np.testing.assert_allclose(pose.translation, [0.5, -0.25, 0.4])

        as_dict = decision.as_dict()["target_camera_pose"]
        quat_wxyz = np.asarray(as_dict["quaternion_wxyz_to_from"], dtype=np.float64)
        np.testing.assert_allclose(quat_wxyz, [math.cos(half), 0.0, 0.0, math.sin(half)], atol=1e-12)
        # Wire order -> internal order -> wire order is lossless.
        np.testing.assert_allclose(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
            payload["target_camera_pose"]["orientation_xyzw"],
            atol=1e-12,
        )

    def test_wire_rejects_malformed_payloads(self) -> None:
        base = {"decision_id": "d1", "action": "CONTINUE", "map_version_used": 0}
        with self.assertRaises(ValueError):
            view_decision_from_wire({**base, "action": "FLY"})
        with self.assertRaises(ValueError):
            view_decision_from_wire({key: value for key, value in base.items() if key != "action"})
        with self.assertRaises(ValueError):
            view_decision_from_wire(
                {**base, "target_camera_pose": {"position_m": [0.0, 0.0, 0.0], "orientation_xyzw": [0.0, 0.0, 1.0]}}
            )
        with self.assertRaises(ValueError):
            view_decision_from_wire(
                {
                    **base,
                    "target_camera_pose": {
                        "position_m": [0.0, 0.0, 0.0],
                        "orientation_xyzw": [0.0, 0.0, 0.0, 0.0],
                    },
                }
            )

    def test_no_planner_returns_empty_with_reason(self) -> None:
        provider = LegacyPoolViewpointProvider()
        candidates = provider.generate_candidates(FakeBelief(), {})
        self.assertEqual(candidates, ())
        summary = provider.get_candidate_summary(candidates)
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["reason"], "no_planner_configured")

    def test_planner_output_is_wrapped_not_rescored(self) -> None:
        raw = _FakePoolCandidate()
        provider = LegacyPoolViewpointProvider(planner=lambda target_map: [raw])
        candidates = provider.generate_candidates(_FakeVoxelMap(), {})
        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertEqual(candidate.candidate_id, raw.candidate_id)
        self.assertEqual(candidate.source, LEGACY_POOL_SOURCE)
        self.assertAlmostEqual(float(candidate.standoff_m), float(np.linalg.norm([0.5, 0.0, 0.1])), places=9)
        self.assertIsNone(candidate.score, "the provider must not invent scores")
        summary = provider.get_candidate_summary(candidates)
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["source"], LEGACY_POOL_SOURCE)
        self.assertIsNotNone(summary["standoff_m"])

    def test_scored_candidate_keeps_feasibility_and_reason(self) -> None:
        scored = _FakeScoredCandidate(
            _FakePoolCandidate(), score=2.5, feasibility=_FakeFeasibility(False, "path_unreachable")
        )
        provider = LegacyPoolViewpointProvider(planner=lambda target_map: [scored])
        candidates = provider.generate_candidates(_FakeVoxelMap(), {})
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].score, 2.5)
        self.assertFalse(candidates[0].feasible)
        self.assertEqual(candidates[0].rejection_reason, "path_unreachable")

    def test_planner_failure_is_reported_not_raised(self) -> None:
        def boom(target_map):
            raise RuntimeError("no map")

        provider = LegacyPoolViewpointProvider(planner=boom)
        self.assertEqual(provider.generate_candidates(_FakeVoxelMap(), {}), ())
        summary = provider.get_candidate_summary(())
        self.assertTrue(summary["reason"].startswith("planner_failed"))

    def test_validate_candidate_rejects_nan_and_bad_poses(self) -> None:
        provider = LegacyPoolViewpointProvider()
        nan_pose = _FakePose(np.eye(3), [float("nan"), 0.0, 0.0])
        report = provider.validate_candidate(SimpleNamespace(candidate_id="c1", camera_pose=nan_pose), None)
        self.assertFalse(report.ok)
        self.assertFalse(report.checks["pose_finite"])
        self.assertTrue(any("non-finite" in issue for issue in report.issues))

        missing = provider.validate_candidate(SimpleNamespace(candidate_id="c2"), None)
        self.assertFalse(missing.ok)
        self.assertFalse(missing.checks["pose_present"])

        good = CandidateView(candidate_id="c3", region_id="r1", camera_pose=_pose(), standoff_m=0.5,
                             source=LEGACY_POOL_SOURCE)
        self.assertTrue(provider.validate_candidate(good, None).ok)

    def test_validate_candidate_uses_optional_reach_radius(self) -> None:
        provider = LegacyPoolViewpointProvider()
        candidate = CandidateView(candidate_id="c4", region_id=None, camera_pose=_pose(1.0, 0.0, 0.4),
                                  standoff_m=0.3, source=LEGACY_POOL_SOURCE)
        close_robot = SimpleNamespace(reach_radius_m=2.0, base_pose=_pose(0.0, 0.0, 0.0))
        far_robot = SimpleNamespace(reach_radius_m=0.1, base_pose=_pose(0.0, 0.0, 0.0))
        self.assertTrue(provider.validate_candidate(candidate, close_robot).ok)
        report = provider.validate_candidate(candidate, far_robot)
        self.assertFalse(report.ok)
        self.assertFalse(report.checks["within_reach_radius"])

    def test_validate_view_decision_checks_map_version_and_region(self) -> None:
        belief = FakeBelief(map_version=3, regions=[_region("r1")])
        payload = {
            "decision_id": "d1",
            "action": "CONTINUE",
            "target_region": "r1",
            "target_camera_pose": {"position_m": [0.5, 0.0, 0.4], "orientation_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "map_version_used": 3,
        }
        decision = view_decision_from_wire(payload)
        self.assertTrue(validate_view_decision(decision, belief_map=belief).ok)

        stale = view_decision_from_wire({**payload, "map_version_used": 2})
        stale_report = validate_view_decision(stale, belief_map=belief)
        self.assertFalse(stale_report.ok)
        self.assertTrue(any("stale map_version_used" in issue for issue in stale_report.issues))

        unknown_region = view_decision_from_wire({**payload, "target_region": "r9"})
        region_report = validate_view_decision(unknown_region, belief_map=belief)
        self.assertFalse(region_report.ok)
        self.assertTrue(any("unknown target_region" in issue for issue in region_report.issues))

        no_pose = view_decision_from_wire({key: value for key, value in payload.items() if key != "target_camera_pose"})
        no_pose_report = validate_view_decision(no_pose, belief_map=belief)
        self.assertFalse(no_pose_report.ok)
        self.assertTrue(any("CONTINUE requires" in issue for issue in no_pose_report.issues))

        stopped_state = FakeState(episode_status=EpisodeStatus.STOP_COMPLETE).snapshot()
        stopped_report = validate_view_decision(decision, belief_map=belief, agent_state=stopped_state)
        self.assertFalse(stopped_report.ok)
        self.assertFalse(stopped_report.checks["episode_running"])


if __name__ == "__main__":
    unittest.main()
