"""M4-3.2 Batch 0.1 integration tests (Test B, C, D).

These tests drive the *real* harness end to end on the fake simulator from
``tests/test_m3_2_2_loop.py`` (no Isaac, no network, no ground truth):

* Test B -- one snapshot flows through ``RealVLMPolicy`` into the prompt JSON,
  back through ``_parse`` and through the real ``DecisionValidator``; the robot
  layer and the per-step gain must carry real numbers, not nulls or key names.
* Test C -- a policy that asks for ``EXPAND_CANDIDATES`` really widens the pool,
  the new candidates appear in the next snapshot, and the next decision still
  validates.
* Test D -- a missing-evidence guard blocks after three consecutive
  ``STOP_UNCERTAIN`` steps and a recovered step resets the streak.

The fixtures are reused rather than copied so there is one fake world in the
suite; ``StubViewpointManager`` is intentionally *not* reused, because its
``expand`` predates the Batch 0.1 signature repair and would hide the mismatch.
"""

from __future__ import annotations

import json
import unittest
from typing import Any

from agent_harness.decisions import DecisionValidator, make_decision
from agent_harness.executor import DecisionExecutor
from agent_harness.policies_v2 import GreedySnapshotPolicy, MockVLMPolicy
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2
from agent_harness.stop_guard import StopReport, StopStatus
from agent_harness.viewpoint_manager import ViewCandidate, ViewCandidateSet
from agent_harness.vlm_live import RealVLMPolicy, RealVLMConfig
from agent_harness.world.env_map import EnvironmentMapAdapter
from agent_harness.world.session import ScanSession
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.world_state import WorldModel, WorldModelConfig
from tests.test_m3_2_2_loop import FakeMotionBackend, _WorldCase


# --------------------------------------------------------------------- Test B
class TestSnapshotToPromptToDecision(_WorldCase):
    """Test B: the fixed snapshot round-trips through prompt, parser, validator."""

    def _policy(self) -> RealVLMPolicy:
        # ``_context_text``/``_parse`` never touch the network; a dummy key only
        # satisfies the constructor so the test cannot reach a real endpoint.
        return RealVLMPolicy(
            RealVLMConfig(enable_tools=False, output_dir=str(self.root / "vlm")),
            api_key="test-key",
        )

    def _snapshot(self, *, pool=None, robot_version: int | None = None) -> dict[str, Any]:
        _, _, _, snapshot = super()._snapshot(pool=pool)
        data = snapshot.as_dict()
        if robot_version is not None:
            data["robot_state"]["meta"]["version"] = int(robot_version)
        return data

    def test_robot_state_reaches_prompt_with_real_values(self) -> None:
        snapshot = self._snapshot(pool=None)
        text = self._policy()._context_text(snapshot, {"step": 1, "remaining": 3})
        prompt = json.loads(text)
        robot = prompt["robot"]
        source = snapshot["robot_state"]

        self.assertTrue(robot["available"], robot.get("reason"))
        self.assertEqual(robot["source"], "robot_state")
        self.assertEqual(robot["freshness"], "FRESH")
        self.assertEqual(robot["state_version"], snapshot["metadata"]["state_version"])

        fields = robot["fields"]
        self.assertIn("base_pose", fields)
        self.assertEqual(
            [float(v) for v in fields["base_pose"]["position_m"]],
            [float(v) for v in source["base_pose"]["position_m"]],
        )
        self.assertAlmostEqual(
            float(fields["base_pose"]["yaw_rad"]), float(source["base_pose"]["yaw_rad"])
        )
        joints = fields["arm"]["joint_positions_rad"]
        self.assertEqual(len(joints), 6)
        self.assertEqual(
            [float(v) for v in joints],
            [float(v) for v in source["arm"]["joint_positions_rad"]],
        )
        self.assertIn("pose_world_optical", fields["camera"])
        # The old bug read ``sensor_state``: the prompt must not be all-null now.
        self.assertTrue(any(value is not None for value in fields["base_pose"].values()))

    def test_missing_robot_state_is_named_not_zero_filled(self) -> None:
        snapshot = self._snapshot()
        snapshot.pop("robot_state")
        prompt = json.loads(self._policy()._context_text(snapshot, {"step": 2, "remaining": 2}))
        robot = prompt["robot"]
        self.assertFalse(robot["available"])
        self.assertIn("robot_state", str(robot["reason"]))
        self.assertEqual(robot["fields"], {})

    def test_stale_robot_state_is_flagged(self) -> None:
        snapshot = self._snapshot()
        snapshot["metadata"]["state_version"] = int(snapshot["metadata"]["state_version"]) + 3
        robot = json.loads(self._policy()._context_text(snapshot, {"step": 3, "remaining": 1}))["robot"]
        self.assertEqual(robot["freshness"], "STALE")
        self.assertIn("<", robot["freshness_reason"])

    def test_history_gains_are_numbers(self) -> None:
        snapshot = self._snapshot()
        snapshot["agent_history"] = {
            "exploration_progress": {
                "map_version": 7,
                "surface_voxels": 3120,
                "done_voxels": 880,
                "frontier_voxels": 1240,
                "est_coverage": 0.281,
                "accumulated_points": 51200,
            },
            "recent_decisions": [
                {
                    "step": 3,
                    "action": "SELECT_VIEW",
                    "candidate_id": "cand_0007",
                    "gain_available": True,
                    "actual_new_surface_voxels": 140,
                    "actual_new_free_voxels": 33,
                    "predicted_surface_gain": 150.0,
                    # Discovery prediction, distinct from the completion count
                    # above; the persisted error uses this one.
                    "predicted_new_surface_voxels": 152.0,
                    "predicted_total_gain": 165.5,
                }
            ],
            "failed_candidates": ["cand_0003"],
        }
        history = json.loads(
            self._policy()._context_text(snapshot, {"step": 4, "remaining": 2})
        )["history"]
        gains = history["recent_gains"]
        self.assertIsInstance(gains, dict)
        self.assertEqual(gains["surface_voxels"], 3120)
        self.assertEqual(gains["est_coverage"], 0.281)
        # A list of key names was the bug: numbers must survive verbatim.
        self.assertFalse(any(isinstance(item, str) for item in gains.values()))
        last = history["last_step_gain"]
        self.assertEqual(last["candidate_id"], "cand_0007")
        self.assertEqual(last["actual_new_surface_voxels"], 140)
        # contract: discovery_error = predicted_new_surface - actual_new_surface
        # (see scan_loop_v2 _PREDICTION_ERROR_DEFINITION)
        self.assertEqual(last["discovery_error"], 12.0)

    def test_missing_history_is_unknown_not_zero(self) -> None:
        snapshot = self._snapshot()
        snapshot["agent_history"] = {}
        history = json.loads(
            self._policy()._context_text(snapshot, {"step": 1, "remaining": 5})
        )["history"]
        self.assertEqual(history["recent_gains"], "UNKNOWN")
        self.assertEqual(history["last_step_gain"], "UNKNOWN")

    def test_prompt_roundtrip_decision_passes_validator(self) -> None:
        pool = self.viewpoint_manager().generate(evidence=self.evidence)
        snapshot = self._snapshot(pool=pool)
        policy = self._policy()

        # 1) Prompt is valid JSON and exposes the candidate set.
        prompt = json.loads(policy._context_text(snapshot, {"step": 1, "remaining": 4}))
        self.assertGreaterEqual(len(prompt["candidates"]), 1)
        self.assertGreaterEqual(prompt["candidate_counts"]["visible"], 1)

        # 2) A real decision, fed back through the VLM parser, still validates.
        original = MockVLMPolicy().decide(snapshot)
        # `_parse` writes its raw audit trail; `decide` sets this normally.
        policy.audit_dir = self.root / "vlm"
        policy.audit_dir.mkdir(parents=True, exist_ok=True)
        parsed = policy._parse(
            original.as_dict(), snapshot, step=1, meta=dict(snapshot["metadata"])
        )
        result = DecisionValidator(snapshot).validate(parsed)
        self.assertTrue(result.ok, result.issues)
        self.assertEqual(parsed.action.kind, original.action.kind)

    def viewpoint_manager(self):
        from tests.test_m3_2_2_loop import StubViewpointManager

        return StubViewpointManager()


# --------------------------------------------------------------------- Test C
class _SignatureStub:
    """Candidate provider whose ``expand`` honours the real manager signature.

    ``StubViewpointManager`` in the M3-2.2 suite still takes ``current=``, which
    is exactly how the Batch 0.1 kwargs mismatch stayed invisible; this stub
    binds ``base`` and records every keyword so the loop's call is inspected.
    """

    def __init__(self, *, extra: int = 2) -> None:
        self.extra = int(extra)
        self.generate_calls = 0
        self.expand_calls = 0
        self.expand_kwargs: dict[str, Any] = {}
        self.expanded_ids: tuple[str, ...] = ()

    @staticmethod
    def _candidate(index: int, source: str) -> ViewCandidate:
        pose = [[1.0, 0.0, 0.0, 0.05 * index], [0.0, 1.0, 0.0, 0.02 * index],
                [0.0, 0.0, 1.0, 0.6], [0.0, 0.0, 0.0, 1.0]]
        import numpy as np

        camera = np.asarray(pose, dtype=float)
        base = np.eye(4)
        base[0, 3] = camera[0, 3]
        base[1, 3] = camera[1, 3]
        return ViewCandidate(
            candidate_id=f"sig_{index:03d}",
            source=source,
            target_patch_ids=(),
            target_frontier_ids=(),
            target_region_ids=(),
            camera_pose_world_optical=camera,
            base_pose_world=base,
            standoff_m=0.6,
            predicted_surface_gain=float(40 - index),
            predicted_free_unknown_gain=5.0,
            predicted_total_gain=float(40 - index),
            motion_cost=0.5,
            feasible=True,
            feasibility_reason="ok",
            collision_status="path_and_ik_feasible",
            map_version=0,
        )

    def generate(self, *, evidence, target_map=None, **kwargs) -> ViewCandidateSet:
        self.generate_calls += 1
        return ViewCandidateSet(
            candidates=(self._candidate(0, "stub"),), observation_id=None, map_version=0
        )

    def expand(
        self,
        *,
        base=None,
        evidence=None,
        target_map=None,
        env_map=None,
        chain=None,
        current_q=None,
        current_base=None,
        grid=None,
        base_from_arm=None,
        patch_index=None,
        observation_id=None,
        map_version=0,
        target_patch_ids=(),
        target_frontier_ids=(),
        target_region_ids=(),
        view_directions=(),
        region_ids=None,
    ) -> ViewCandidateSet:
        self.expand_calls += 1
        self.expand_kwargs = {
            "base": base,
            "target_patch_ids": tuple(target_patch_ids),
            "target_frontier_ids": tuple(target_frontier_ids),
            "target_region_ids": tuple(target_region_ids),
            "view_directions": tuple(view_directions),
        }
        existing = tuple(getattr(base, "candidates", ()) or ())
        extra = tuple(
            self._candidate(len(existing) + i, "frontier_expand") for i in range(self.extra)
        )
        candidates = existing + extra
        self.expanded_ids = tuple(c.candidate_id for c in candidates)
        return ViewCandidateSet(
            candidates=candidates, observation_id=None, map_version=int(map_version)
        )


class _ExpandThenSelectPolicy:
    """One EXPAND, then a SELECT_VIEW of a candidate that only exists afterwards."""

    name = "b01_expand_then_select"

    def __init__(self) -> None:
        self.calls = 0
        self.decisions: list[Any] = []

    def reset(self, task: dict | None = None) -> None:
        self.calls = 0
        self.decisions = []

    def decide(self, snapshot) -> Any:
        self.calls += 1
        candidates = list((snapshot.get("candidate_views") or {}).get("candidate_list") or ())
        newest = [
            c for c in candidates
            if str(c.get("candidate_id", "")).startswith("sig_")
        ]
        if self.calls == 1:
            # Patch ids live in the snapshot's target-map segment; the evidence
            # segment is truncated to aggregates, so it has no patch list.
            patches = [
                str(item.get("patch_id"))
                for item in ((snapshot.get("target_map") or {}).get("patches") or ())
                if isinstance(item, dict) and item.get("patch_id")
            ]
            action = {
                "kind": "EXPAND_CANDIDATES",
                "target_patch_ids": tuple(patches[:1]),
                # The validator requires a region, frontier or direction target;
                # a downward view asks the provider for an under-side candidate.
                "requested_view_directions": ((0.0, 0.0, -1.0),),
            }
            decision = make_decision(
                decision_id="dec_b01_c_expand",
                snapshot=snapshot,
                action=action,
                reason="need candidates for the unseen patch",
                agent_name=self.name,
            )
        else:
            decision = make_decision(
                decision_id="dec_b01_c_select",
                snapshot=snapshot,
                action={"kind": "SELECT_VIEW", "candidate_id": str(newest[-1]["candidate_id"])},
                reason="expanded candidate",
                agent_name=self.name,
            )
        self.decisions.append(decision)
        return decision

    def update(self, action_result) -> None:
        return None


class _PoolRecordingBuilder(SnapshotBuilder):
    """Snapshot builder that records every candidate pool it is handed."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pools: list[list[str]] = []

    def build(self, *args, **kwargs):
        pool = kwargs.get("pool")
        self.pools.append([str(c.candidate_id) for c in getattr(pool, "candidates", ())])
        return super().build(*args, **kwargs)


class TestExpandClosedLoop(_WorldCase):
    """Test C: EXPAND really widens the pool and the next round validates."""

    def _run(self):
        manager = _SignatureStub(extra=2)
        policy = _ExpandThenSelectPolicy()
        backend = FakeMotionBackend(simulator=self.sim)
        guard = _ScriptedGuard([StopStatus.CONTINUE] * 8)
        executor = DecisionExecutor(
            backend, decision_log_dir=self.root / "decisions", stop_guard=guard
        )
        builder = _PoolRecordingBuilder(
            "ep_test", "run_test", max_patches=12, max_frontiers=8,
            max_candidates=8, max_history=4,
        )
        session = ScanSession(self.root / "session", episode_id="ep_test", run_id="run_test")
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=policy,
            viewpoint_manager=manager,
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
            snapshot_builder=builder,
            session=session,
            fallback_policy=GreedySnapshotPolicy(),
            config=LoopConfigV2(max_steps=3, stop_guard_mode="enforce"),
            log=lambda *_: None,
        )
        return loop.run("expand"), manager, policy, builder

    def test_expand_widens_pool_and_next_round_validates(self) -> None:
        result, manager, policy, builder = self._run()

        self.assertEqual(manager.expand_calls, 1)
        self.assertIsNotNone(manager.expand_kwargs.get("base"))
        self.assertNotIn("requested_patch_ids", manager.expand_kwargs)
        self.assertNotIn("current", manager.expand_kwargs)
        self.assertGreater(len(manager.expanded_ids), 1)

        # The pool handed to the *second* snapshot contains the new candidates.
        after = [ids for ids in builder.pools if any(i.startswith("sig_") and int(i[4:]) >= 1 for i in ids)]
        self.assertTrue(after, builder.pools)
        entered = set().union(*[set(ids) for ids in builder.pools])
        self.assertTrue(set(manager.expanded_ids) <= entered)

        notes = [note for step in result.steps for note in step.notes]
        self.assertNotIn("expand_failed", notes)
        self.assertFalse(any(str(note).startswith("expand_error:") for note in notes))
        self.assertIn("expanded_candidates", notes)

        # The post-expansion decision exists and was not rejected as malformed.
        self.assertGreaterEqual(len(result.steps), 2)
        self.assertIsNotNone(result.steps[1].decision_id)
        self.assertEqual(policy.decisions[1].action.kind.value, "SELECT_VIEW")
        self.assertNotEqual(result.termination["code"], "STOP_NO_FEASIBLE_VIEW")


# --------------------------------------------------------------------- Test D
class _ScriptedGuard:
    """Guard whose verdicts follow a fixed script (budget stays honest)."""

    def __init__(self, statuses) -> None:
        self.statuses = list(statuses)
        self.calls = 0

    def evaluate(self, context, **kwargs):
        self.calls += 1
        if kwargs.get("budget_exhausted"):
            return StopReport(status=StopStatus.STOP_BUDGET, allowed=False, summary="budget")
        if kwargs.get("no_feasible_candidates"):
            return StopReport(
                status=StopStatus.STOP_NO_FEASIBLE_VIEW, allowed=False, summary="no view"
            )
        status = self.statuses.pop(0) if self.statuses else StopStatus.CONTINUE
        if status is StopStatus.STOP_UNCERTAIN:
            return StopReport(
                status=status,
                allowed=False,
                summary="evidence missing",
                blocking_conditions=("completeness:unavailable",),
            )
        return StopReport(status=status, allowed=False, summary="continue")


class TestMissingEvidenceRecovery(_WorldCase):
    """Test D: three consecutive missing-evidence verdicts block, a recovery resets."""

    def _run(self, statuses):
        guard = _ScriptedGuard(statuses)
        executor = DecisionExecutor(
            FakeMotionBackend(simulator=self.sim),
            decision_log_dir=self.root / "decisions",
            stop_guard=guard,
        )
        loop = AgentScanLoopV2(
            self.wrapped,
            policy=MockVLMPolicy(),
            viewpoint_manager=StubViewpointManagerCompat(),
            executor=executor,
            stop_guard=guard,
            world_model=lambda sim: WorldModel(
                episode_id="ep_test",
                run_id="run_test",
                belief=sim.harness.belief,
                env_adapter=EnvironmentMapAdapter(sim.target_env),
                chain=None,
                config=WorldModelConfig(max_patches=8),
            ),
            snapshot_builder=SnapshotBuilder("ep_test", "run_test", max_candidates=8),
            session=None,
            fallback_policy=GreedySnapshotPolicy(),
            config=LoopConfigV2(max_steps=6, stop_guard_mode="enforce"),
            log=lambda *_: None,
        )
        return loop.run("missing-evidence"), guard

    def test_three_consecutive_gaps_block_with_reason(self) -> None:
        result, guard = self._run([StopStatus.STOP_UNCERTAIN] * 4)
        self.assertEqual(result.termination["code"], "STOP_BLOCKED")
        self.assertIn("missing for 3 steps", result.termination["reason"])
        self.assertEqual(result.termination["stop_status"], "STOP_UNCERTAIN")
        self.assertEqual(len(result.steps), 2)  # the blocking verdict ends the step before it records
        self.assertEqual(guard.calls, 3)

    def test_recovered_step_resets_the_streak(self) -> None:
        result, guard = self._run(
            [
                StopStatus.STOP_UNCERTAIN,
                StopStatus.STOP_UNCERTAIN,
                StopStatus.CONTINUE,
                StopStatus.STOP_UNCERTAIN,
                StopStatus.STOP_UNCERTAIN,
                StopStatus.CONTINUE,
            ]
        )
        self.assertNotEqual(result.termination["code"], "STOP_BLOCKED")
        self.assertGreaterEqual(len(result.steps), 5)
        self.assertGreaterEqual(guard.calls, 5)


class StubViewpointManagerCompat(_SignatureStub):
    """Same stub, named for readability in Test D."""


if __name__ == "__main__":
    unittest.main()
