"""Unit tests for the calibrated Completion Gate (M5).

No Isaac, no network, no GT: the gate is fed synthetic ScanContext objects.
"""

from __future__ import annotations

import unittest

from agent_harness.completion_gate import (
    STATUS_BLOCKED,
    STATUS_BUDGET,
    STATUS_COMPLETE,
    STATUS_CONTINUE,
    STATUS_FAILURE,
    STATUS_UNCERTAIN,
    CompletionGate,
    CompletionGateConfig,
)
from agent_harness.vlm_contracts import (
    EvidenceFamily,
    EvidenceSummary,
    ObservationRef,
    ScanContext,
    VLM_CONTRACT_VERSION,
)


def _metric(value: float | None, availability: str = "available") -> dict[str, object]:
    return {"value": value, "unit": "ratio", "availability": availability}


def _context(
    *,
    step: int,
    map_version: int,
    completeness: float | None = 0.70,
    undone: float | None = 0.30,
    boundary: float | None = 0.15,
    well: float | None = 0.50,
    surface: float | None = 4000.0,
    feasible: int = 3,
    surface_gain: int = 50,
    unavailable: tuple[str, ...] = (),
) -> ScanContext:
    completeness_aggregates = {
        "completeness_score": _metric(completeness),
        "boundary_fraction": _metric(boundary),
        "well_observed_patch_fraction": _metric(well),
        "surface_voxel_count": _metric(surface),
        "direction_coverage": _metric(0.4),
        "patch_count": _metric(40.0),
    }
    exploration_aggregates = {
        "undone_surface_fraction": _metric(undone),
        "unexplored_direction_fraction": _metric(0.85),
        "surface_frontier_voxels": _metric(500.0),
        "free_unknown_frontier_voxels": _metric(8000.0),
    }
    reliability_aggregates = {
        "reliability_score": _metric(0.3),
        "unreliable_patch_fraction": _metric(0.8),
    }
    evidence = {
        "completeness": EvidenceSummary(
            family=EvidenceFamily.COMPLETENESS,
            aggregates=completeness_aggregates,
            unavailable_metrics=tuple(
                item.split(".", 1)[1] for item in unavailable if item.startswith("completeness.")
            ),
        ),
        "exploration": EvidenceSummary(
            family=EvidenceFamily.EXPLORATION,
            aggregates=exploration_aggregates,
            unavailable_metrics=tuple(
                item.split(".", 1)[1] for item in unavailable if item.startswith("exploration.")
            ),
        ),
        "reliability": EvidenceSummary(
            family=EvidenceFamily.RELIABILITY,
            aggregates=reliability_aggregates,
        ),
    }
    observation = ObservationRef(
        observation_id=f"obs_{step}",
        simulation_frame_id=step,
        depth_artifact="depth.npy",
    )
    proposals = []
    for index in range(feasible):
        from agent_harness.vlm_contracts import CandidateProposal

        proposals.append(
            CandidateProposal(
                candidate_id=f"c{index}",
                camera_pose_world_optical=(
                    (1.0, 0.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                    (0.0, 0.0, 0.0, 1.0),
                ),
                predicted_surface_gain=surface_gain,
                predicted_free_unknown_gain=100,
                predicted_total_gain=float(surface_gain + 100),
                feasible=True,
            )
        )
    return ScanContext(
        contract_version=VLM_CONTRACT_VERSION,
        episode_id="ep",
        run_id="run",
        decision_step=step,
        map_version=map_version,
        observation=observation,
        camera_pose_world_optical={},
        robot_state={},
        accumulated_cloud_ref=None,
        accumulated_point_count=0,
        render_refs=(),
        evidence=evidence,
        candidate_proposals=tuple(proposals),
        observation_history=(),
    )


def _gate(**overrides: object) -> CompletionGate:
    payload = dict(
        completeness_min=0.65,
        undone_surface_max=0.33,
        boundary_max=0.20,
        well_observed_min=0.30,
        growth_window=3,
        growth_max_voxels=20.0,
        min_decision_steps=5,
        max_surface_gain_fraction=0.10,
        calibration_source="unit-test",
        calibration_rows=10,
        calibration_false_positives=0,
    )
    payload.update(overrides)
    return CompletionGate(CompletionGateConfig.from_dict(payload))


class CompletionGateTests(unittest.TestCase):
    def test_config_requires_calibration_keys(self) -> None:
        with self.assertRaises(ValueError):
            CompletionGateConfig.from_dict({"completeness_min": 0.6})
        with self.assertRaises(ValueError):
            CompletionGateConfig.from_dict({"unknown_key": 1})

    def test_complete_after_stable_growth(self) -> None:
        gate = _gate()
        counts = [4000.0, 4005.0, 4008.0, 4010.0]
        report = None
        for index, count in enumerate(counts):
            report = gate.evaluate(
                _context(step=5 + index, map_version=20 + index, surface=count),
                remaining_steps=30,
                feasible_candidate_count=3,
            )
        self.assertIsNotNone(report)
        self.assertEqual(report.status, STATUS_COMPLETE)
        self.assertTrue(report.allowed)

    def test_history_is_required(self) -> None:
        gate = _gate()
        report = gate.evaluate(
            _context(step=8, map_version=20, surface=4000.0),
            remaining_steps=30,
            feasible_candidate_count=3,
        )
        self.assertEqual(report.status, STATUS_CONTINUE)
        self.assertFalse(report.allowed)
        self.assertIn("growth", " ".join(report.blocking_conditions))

    def test_high_growth_blocks_complete(self) -> None:
        gate = _gate()
        counts = [4000.0, 4050.0, 4100.0, 4150.0]
        report = None
        for index, count in enumerate(counts):
            report = gate.evaluate(
                _context(step=5 + index, map_version=20 + index, surface=count),
                remaining_steps=30,
                feasible_candidate_count=3,
            )
        self.assertEqual(report.status, STATUS_CONTINUE)

    def test_early_step_blocks_complete(self) -> None:
        gate = _gate(min_decision_steps=10)
        counts = [4000.0, 4001.0, 4002.0, 4003.0]
        report = None
        for index, count in enumerate(counts):
            report = gate.evaluate(
                _context(step=index, map_version=20 + index, surface=count),
                remaining_steps=30,
                feasible_candidate_count=3,
            )
        self.assertEqual(report.status, STATUS_CONTINUE)
        self.assertTrue(any("min_decision_steps" in item for item in report.blocking_conditions))

    def test_high_predicted_surface_gain_blocks_complete(self) -> None:
        gate = _gate()
        counts = [4000.0, 4005.0, 4008.0, 4010.0]
        report = None
        for index, count in enumerate(counts):
            report = gate.evaluate(
                _context(
                    step=5 + index,
                    map_version=20 + index,
                    surface=count,
                    surface_gain=400,  # 400 / (4010*0.30) ~= 0.33 >> 0.10
                ),
                remaining_steps=30,
                feasible_candidate_count=3,
            )
        self.assertEqual(report.status, STATUS_CONTINUE)
        self.assertTrue(
            any("predicted surface gain" in item for item in report.blocking_conditions)
        )

    def test_no_feasible_incomplete_is_blocked(self) -> None:
        gate = _gate()
        counts = [4000.0, 4001.0, 4002.0, 4003.0]
        report = None
        for index, count in enumerate(counts[:3]):
            gate.evaluate(
                _context(step=5 + index, map_version=20 + index, surface=count),
                remaining_steps=30,
                feasible_candidate_count=3,
            )
        report = gate.evaluate(
            _context(
                step=8,
                map_version=23,
                surface=4003.0,
                completeness=0.45,
                undone=0.55,
                feasible=0,
            ),
            remaining_steps=30,
            feasible_candidate_count=0,
        )
        self.assertEqual(report.status, STATUS_BLOCKED)
        self.assertFalse(report.allowed)
        self.assertTrue(report.blocked_justified)

    def test_no_feasible_complete_is_complete(self) -> None:
        gate = _gate()
        counts = [4000.0, 4005.0, 4008.0, 4010.0]
        report = None
        for index, count in enumerate(counts):
            report = gate.evaluate(
                _context(
                    step=5 + index,
                    map_version=20 + index,
                    surface=count,
                ),
                remaining_steps=30,
                feasible_candidate_count=0,
            )
        self.assertEqual(report.status, STATUS_COMPLETE)
        self.assertTrue(report.allowed)

    def test_missing_metric_is_uncertain(self) -> None:
        gate = _gate()
        report = gate.evaluate(
            _context(step=8, map_version=20, surface=None),
            remaining_steps=30,
            feasible_candidate_count=3,
        )
        self.assertEqual(report.status, STATUS_UNCERTAIN)
        self.assertFalse(report.allowed)
        self.assertTrue(any("surface_voxel_count" in m for m in report.unavailable_metrics))

    def test_budget_is_not_completion(self) -> None:
        gate = _gate()
        report = gate.evaluate(
            _context(step=8, map_version=20, surface=4000.0),
            remaining_steps=0,
            feasible_candidate_count=0,
            budget_exhausted=True,
        )
        self.assertEqual(report.status, STATUS_BUDGET)
        self.assertFalse(report.allowed)

    def test_execution_failure_is_not_completion(self) -> None:
        gate = _gate()
        report = gate.evaluate(
            _context(step=8, map_version=20, surface=4000.0),
            remaining_steps=30,
            recent_execution_failures=2,
        )
        self.assertEqual(report.status, STATUS_FAILURE)
        self.assertFalse(report.allowed)

    def test_same_map_version_does_not_double_count_history(self) -> None:
        gate = _gate()
        for index in range(4):
            gate.evaluate(
                _context(step=5 + index, map_version=20 + index, surface=4000.0 + index),
                remaining_steps=30,
                feasible_candidate_count=3,
            )
        # Re-evaluating the same version at the policy stop proposal must not
        # append a second zero-growth sample.
        report = gate.evaluate(
            _context(step=8, map_version=23, surface=4003.0),
            remaining_steps=30,
            feasible_candidate_count=3,
        )
        self.assertEqual(len(gate._history), 4)  # noqa: SLF001 - deliberate invariant
        self.assertEqual(report.status, STATUS_COMPLETE)


if __name__ == "__main__":
    unittest.main()
