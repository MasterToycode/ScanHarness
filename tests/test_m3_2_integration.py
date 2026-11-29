"""M3-2 integration tests: evidence layer, sidecar, VLM contracts, motion backend.

The unit suites of each evidence module live in ``test_m3_2_*.py``; this file
only covers the seams:

* plugin/config gating and zero-intrusion when the layer is off,
* the harness writing evidence + sidecar without touching fusion,
* cache correctness of the incremental builder,
* ``ScanContext`` / ``ScanDecision`` validation,
* the legacy motion-backend adapter refusing to pretend it can move.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.config import HarnessConfig
from agent_harness.evidence import contracts as cx
from agent_harness.evidence.builder import EvidenceBuilder
from agent_harness.evidence.sidecar import EvidenceSidecar
from agent_harness.motion_backend import CameraPoseGoal, LegacyMotionBackend
from agent_harness.plugins import (
    build_evidence,
    build_evidence_sidecar,
    describe,
)
from agent_harness.vlm_contracts import (
    EvidenceFamily,
    EvidenceSummary,
    ObservationRef,
    ScanAction,
    ScanContext,
    ScanDecision,
    StopEvidence,
    VLM_CONTRACT_VERSION,
    validate_context,
    validate_decision,
)
from m2b.platform.runner import run_scan_episode
from tests.test_agent_harness_integration import (
    FakeScanSimulator,
    WalkingPolicy,
    _MemoryRootCase,
    _enabled_config,
)


def _evidence_config(memory_root: str = "agent_memory", *, persist_sidecar: bool = True) -> HarnessConfig:
    return HarnessConfig.from_mapping(
        {
            "agent_harness": {
                "enabled": True,
                "memory_root": memory_root,
                "policy_type": "legacy_greedy",
                "region_profile": "generic",
                "snapshot_every_n_observations": 5,
                "belief_map": {"enabled": True},
                "persistent_memory": {"enabled": True},
                "agent_state": {"enabled": True},
                "observation_builder": {"enabled": True},
                "global_viewpoint": {"enabled": True},
                "completion_controller": {"enabled": True, "allow_stop_complete": False},
                "reconstruction_evidence": {
                    "enabled": True,
                    "patch_size_m": 0.15,
                    "max_patches": 64,
                    "reliability": True,
                    "history_observations": 4,
                    "persist_sidecar": persist_sidecar,
                },
                "trace": {"enabled": True},
            }
        }
    )


def _run_with_config(config: HarnessConfig, *, moves: int = 3, max_steps: int = 8):
    from agent_harness.adapters import wrap_if_enabled

    sim = FakeScanSimulator()
    wrapped = wrap_if_enabled(sim, config, episode_id="ep_m32", run_id="run_m32")
    summary = run_scan_episode(
        simulator=wrapped,
        policy=WalkingPolicy(moves),
        task={"k": 1},
        episode_id="ep_m32",
        max_steps=max_steps,
    )
    wrapped.finish(termination=summary["termination"], evaluation=summary["evaluation"])
    return sim, wrapped, summary


class TestEvidenceOff(_MemoryRootCase):
    def test_disabled_by_default(self) -> None:
        config = _enabled_config()
        self.assertFalse(config.reconstruction_evidence_enabled)
        self.assertIsNone(build_evidence(config, episode_id="ep", run_id="run"))
        self.assertFalse(describe(config)["modules"]["reconstruction_evidence"])

    def test_default_run_creates_no_evidence(self) -> None:
        _, wrapped, _ = _run_with_config(_enabled_config(), moves=2)
        self.assertIsNone(wrapped.harness.evidence)
        self.assertFalse((self.memory_root / "episodes" / "ep_m32" / "evidence").exists())
        trace = (self.memory_root / "episodes" / "ep_m32" / "trace.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("EVIDENCE_COMPUTED", trace)


class TestEvidenceOn(_MemoryRootCase):
    def test_harness_builds_evidence_per_observation(self) -> None:
        _, wrapped, _ = _run_with_config(_evidence_config(), moves=3)
        harness = wrapped.harness
        self.assertIsNotNone(harness.evidence)
        self.assertIsNotNone(harness.last_evidence)
        snapshot = harness.last_evidence
        self.assertEqual(snapshot.schema_version, cx.EVIDENCE_SCHEMA_VERSION)
        self.assertEqual(snapshot.map_version, harness.map_version - 1)  # built pre-fusion
        self.assertIsNone(harness._evidence_error)
        self.assertGreaterEqual(snapshot.patch_count, 0)

        events = [
            json.loads(line)
            for line in (self.memory_root / "episodes" / "ep_m32" / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        evidence_events = [e for e in events if e["event_type"] == "EVIDENCE_COMPUTED"]
        self.assertEqual(len(evidence_events), harness.observation_count)
        for event in evidence_events:
            detail = event["detail"]
            self.assertIn("map_version", detail)
            self.assertIn("computation_time_s", detail)
            self.assertIn("unavailable_metrics", detail)
            self.assertNotIn("gt_visible_coverage", json.dumps(event))

    def test_sidecar_versions_are_written_and_readable(self) -> None:
        _, wrapped, _ = _run_with_config(_evidence_config(), moves=2)
        episode_dir = self.memory_root / "episodes" / "ep_m32" / "evidence"
        versions = sorted(p.name for p in episode_dir.iterdir() if p.is_dir())
        self.assertTrue(versions, "sidecar wrote no evidence versions")
        sidecar = EvidenceSidecar(self.memory_root, episode_id="ep_m32")
        latest = sidecar.latest()
        self.assertIsNotNone(latest)
        self.assertEqual(max(sidecar.list_versions()), latest.map_version)
        self.assertEqual(len(sidecar.list_versions()), len(versions))
        restored = sidecar.read(latest.map_version)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.map_version, latest.map_version)
        self.assertEqual(restored.patch_count, latest.patch_count)
        self.assertEqual(restored.schema_version, cx.EVIDENCE_SCHEMA_VERSION)
        self.assertEqual(len(sidecar.list_versions()), len(versions))
        self.assertTrue(sidecar.index())

    def test_evidence_does_not_change_scan_result(self) -> None:
        off_summary = run_scan_episode(
            simulator=FakeScanSimulator(),
            policy=WalkingPolicy(3),
            task={"k": 1},
            episode_id="ep_same",
            max_steps=8,
        )
        _, _, on_summary = _run_with_config(_evidence_config(), moves=3)
        self.assertEqual(off_summary["evaluation"], on_summary["evaluation"])
        self.assertEqual(off_summary["termination"], on_summary["termination"])

    def test_aggregates_expose_every_family(self) -> None:
        _, wrapped, _ = _run_with_config(_evidence_config(), moves=3)
        snapshot = wrapped.harness.last_evidence
        families = {snapshot.aggregate(name).provenance.split(".")[0] for name in snapshot.aggregates if snapshot.aggregate(name) is not None}
        self.assertTrue({"completeness", "exploration"} <= families)
        # Reliability only exists once two views overlap; with a flat 3 m plane
        # and three moves it must be present after the second move.
        self.assertTrue(
            any(name in snapshot.aggregates for name in ("reliability_score", "cross_view_depth_residual_m"))
            or snapshot.map_version <= 1
        )


class TestBuilderIncremental(_MemoryRootCase):
    def test_second_build_reuses_cache_and_matches(self) -> None:
        _, wrapped, _ = _run_with_config(_evidence_config(persist_sidecar=False), moves=3)
        harness = wrapped.harness
        builder = harness.evidence
        final_map = harness.belief.target_map
        history = harness.belief.voxel_history
        version = int(harness.map_version)

        first = builder.build(target_map=final_map, voxel_history=history, map_version=version)
        self.assertGreater(first.patch_count, 0)
        second = builder.build(target_map=final_map, voxel_history=history, map_version=version)

        self.assertGreater(builder.cache_stats.hits, 0)
        cost = second.computation_cost
        self.assertGreater(cost["cache_hits"], 0)
        self.assertGreater(cost["cache_hit_rate"], 0.0)
        self.assertEqual(first.patch_count, second.patch_count)
        for name, metric in first.aggregates.items():
            other = second.aggregates.get(name)
            self.assertIsNotNone(other, name)
            if metric.value is None:
                self.assertIsNone(other.value, name)
            else:
                self.assertAlmostEqual(float(metric.value), float(other.value), places=12)

    def test_fresh_builder_agrees_with_cached_builder(self) -> None:
        _, wrapped, _ = _run_with_config(_evidence_config(persist_sidecar=False), moves=3)
        harness = wrapped.harness
        cached = harness.evidence.build(
            target_map=harness.belief.target_map,
            voxel_history=harness.belief.voxel_history,
            map_version=int(harness.map_version),
        )
        fresh = EvidenceBuilder(episode_id="ep_m32", run_id="run_m32", patch_size_m=harness.evidence.patch_size_m)
        rebuilt = fresh.build(
            target_map=harness.belief.target_map,
            voxel_history=harness.belief.voxel_history,
            map_version=int(harness.map_version),
        )
        self.assertEqual(cached.patch_count, rebuilt.patch_count)
        for patch in cached.patches:
            other = rebuilt.patch(patch.patch_id)
            self.assertIsNotNone(other)
            self.assertEqual(patch.status, other.status)
            for family in ("completeness", "exploration"):
                for name, metric in getattr(patch, family).items():
                    peer = getattr(other, family)[name]
                    if metric.value is None:
                        self.assertIsNone(peer.value, f"{patch.patch_id}/{family}/{name}")
                    else:
                        self.assertAlmostEqual(float(metric.value), float(peer.value), places=12, msg=f"{patch.patch_id}/{family}/{name}")


class TestScanContracts(_MemoryRootCase):
    def _context_and_snapshot(self):
        _, wrapped, _ = _run_with_config(_evidence_config(persist_sidecar=False), moves=3)
        harness = wrapped.harness
        snapshot = harness.last_evidence
        evidence = {
            family.value: EvidenceSummary(
                family=family,
                aggregates={
                    name: {"value": metric.value, "unit": metric.unit, "availability": metric.availability.value}
                    for name, metric in snapshot.aggregates.items()
                },
                unavailable_metrics=tuple(snapshot.unavailable_metrics[:4]),
            )
            for family in (EvidenceFamily.COMPLETENESS, EvidenceFamily.RELIABILITY, EvidenceFamily.EXPLORATION)
        }
        observation = ObservationRef(
            observation_id=str(snapshot.observation_id or "obs_000001"),
            simulation_frame_id=1,
            depth_artifact="episodes/ep_m32/observations/obs_000001/arrays.npz",
            intrinsics={"fx": 80.0, "fy": 80.0, "cx": 15.5, "cy": 11.5, "width": 32, "height": 24},
        )
        from agent_harness.vlm_contracts import CandidateProposal

        candidates = ()
        if snapshot.candidate_potentials:
            candidates = tuple(
                CandidateProposal(
                    candidate_id=item.candidate_id,
                    camera_pose_world_optical=item.camera_pose_world_optical,
                    predicted_surface_gain=int(item.predicted_surface_gain),
                    predicted_free_unknown_gain=int(item.predicted_free_unknown_gain),
                    predicted_total_gain=float(item.predicted_total_gain),
                )
                for item in snapshot.candidate_potentials[:3]
            )
        context = ScanContext(
            contract_version=VLM_CONTRACT_VERSION,
            episode_id="ep_m32",
            run_id="run_m32",
            decision_step=int(snapshot.decision_step),
            map_version=int(snapshot.map_version),
            observation=observation,
            camera_pose_world_optical={"matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
            robot_state={"joint_positions_rad": [0.0] * 6},
            accumulated_cloud_ref=None,
            accumulated_point_count=0,
            render_refs=(),
            evidence=evidence,
            candidate_proposals=candidates,
            observation_history=(),
        )
        return context, snapshot

    def test_context_validates(self) -> None:
        context, _ = self._context_and_snapshot()
        self.assertEqual(validate_context(context), [])

    def test_context_rejects_ground_truth(self) -> None:
        context, _ = self._context_and_snapshot()
        context.gt_present = True
        self.assertTrue(validate_context(context))

    def test_continue_decision_is_valid(self) -> None:
        context, snapshot = self._context_and_snapshot()
        decision = ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.CONTINUE,
            based_on_map_version=context.map_version,
            rationale="more surface to cover",
        )
        self.assertEqual(validate_decision(decision, context), [])

    def test_select_view_with_unknown_candidate_is_rejected(self) -> None:
        context, _ = self._context_and_snapshot()
        decision = ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.SELECT_VIEW,
            based_on_map_version=context.map_version,
            candidate_id="cand_does_not_exist",
        )
        self.assertTrue(validate_decision(decision, context))

    def test_verify_region_needs_a_patch(self) -> None:
        context, _ = self._context_and_snapshot()
        decision = ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.VERIFY_REGION,
            based_on_map_version=context.map_version,
        )
        self.assertTrue(validate_decision(decision, context))

    def test_stop_needs_evidence_and_no_blockers(self) -> None:
        context, _ = self._context_and_snapshot()
        bare = ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.STOP_PROPOSED,
            based_on_map_version=context.map_version,
        )
        self.assertTrue(validate_decision(bare, context))
        blocked = ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.STOP_PROPOSED,
            based_on_map_version=context.map_version,
            stop_evidence=StopEvidence(summary="ok", blocking_conditions=("budget",)),
        )
        self.assertTrue(validate_decision(blocked, context))
        complete = ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.STOP_PROPOSED,
            based_on_map_version=context.map_version,
            stop_evidence=StopEvidence(summary="no unknown surface left"),
        )
        self.assertEqual(validate_decision(complete, context), [])

    def test_uncertain_needs_a_reason(self) -> None:
        context, _ = self._context_and_snapshot()
        decision = ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.UNCERTAIN,
            based_on_map_version=context.map_version,
        )
        self.assertTrue(validate_decision(decision, context))


class TestMotionBackend(unittest.TestCase):
    def _goal(self) -> CameraPoseGoal:
        return CameraPoseGoal(
            pose_world_optical=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 3), (0, 0, 0, 1)),
            map_version=2,
        )

    def test_unwired_backend_refuses_to_claim_feasibility(self) -> None:
        backend = LegacyMotionBackend()
        plan = backend.plan(self._goal())
        self.assertFalse(plan.feasibility.feasible)
        self.assertEqual(plan.feasibility.reason, "legacy_planner_not_wired")
        self.assertIsNone(plan.q_goal_rad)
        result = backend.execute(plan)
        self.assertEqual(result.status, "not_executed")

    def test_capabilities_are_honest(self) -> None:
        caps = LegacyMotionBackend().capabilities()
        self.assertEqual(caps["backend"], "legacy_m2b4")
        self.assertFalse(caps["supports_trajectories"])
        self.assertFalse(caps["planner_wired"])
        self.assertFalse(caps["executor_wired"])


if __name__ == "__main__":
    unittest.main()
