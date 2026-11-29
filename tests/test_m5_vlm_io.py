"""M5 VLM prompt I/O: calibrated order, one region table, bounded request size.

The M5 audit measured one ``RealVLMPolicy._context_text`` request at 43-91k
prompt tokens and found that the same planning state was serialised several
times (``region_index`` + ``regions_observed`` + ``regions_unknown``;
``coarse_model`` repeating ``object_frame`` / ``coarse_readiness`` /
``band_coverage``; ``object_model.unobserved_cells`` repeating region rows).
These tests pin down the three fixes:

1. candidate order is the upstream (SourceCalibration-calibrated) order, not a
   re-sort by the raw ``predicted_total_gain``;
2. one canonical region table, one copy of the frame/readiness/band blocks,
   trimmed history records;
3. the final prompt is materially smaller while every decision dependency
   (candidate id/gain/feasible, failures, region status, band, robot pose,
   budget) is still present.

Nothing here calls a model API, needs an API key, writes a run artifact or
starts Isaac: snapshots are built in memory and only ``_context_text`` runs.

Baselines (pre-change ``_context_text``, recorded 2026-11-29 before editing):

* ``BEFORE_USER_PROMPT_CHARS`` -- characters of the user message for
  ``_snapshot()`` below, measured with the *old* implementation.
* real run ``runs/m5_agent/experiments/sessions/scan_session/
  run_agent_real4_20261124_172911/agent_real4_20261124_172911/snapshots/
  snap_024_map0025.json`` -> 104,637 user-message characters (26,159 tokens at
  chars/4) and 107,998 characters including the 3,361-character system prompt.
  The pre-change implementation dumped that body with ``indent=2``.
"""

from __future__ import annotations

import copy
import json
import pathlib
import sys
import unittest
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_harness.vlm_live import (  # noqa: E402
    SYSTEM_PROMPT,
    RealVLMConfig,
    RealVLMPolicy,
)

REAL4_SNAPSHOT = (
    ROOT
    / "runs"
    / "m5_agent"
    / "experiments"
    / "sessions"
    / "scan_session"
    / "run_agent_real4_20261124_172911"
    / "agent_real4_20261124_172911"
    / "snapshots"
    / "snap_024_map0025.json"
)

#: Measured on the pre-change implementation with ``_snapshot()`` (see module
#: docstring); the test below hard-fails if the new prompt is not < 60% of it.
BEFORE_USER_PROMPT_CHARS = 22_435

#: Pre-change real-run baselines (snap_024_map0025.json, step 24, remaining 16).
REAL4_BEFORE_USER_CHARS = 104_637
REAL4_BEFORE_TOTAL_CHARS = 104_637 + 3_361

#: Decision dependencies that must survive every dedup pass, named exactly.
REQUIRED_CANDIDATE_KEYS: tuple[str, ...] = (
    "candidate_id",
    "predicted_surface_gain",
    "predicted_new_surface_voxels",
    "predicted_free_unknown_gain",
    "predicted_total_gain",
    "expected_information_gain",
    "motion_cost",
    "feasible",
    "target_patch_ids",
    "target_region_ids",
)


def _policy() -> RealVLMPolicy:
    return RealVLMPolicy(
        RealVLMConfig(enable_tools=False, enable_multimodal=False),
        api_key="test-key-not-used",
        log=lambda *_args, **_kwargs: None,
    )


def _context(snapshot: dict[str, Any] | None = None, **ctx: Any) -> str:
    payload = {"step": 2, "remaining": 7}
    payload.update(ctx)
    return _policy()._context_text(snapshot if snapshot is not None else _snapshot(), payload)


def _body(snapshot: dict[str, Any] | None = None, **ctx: Any) -> dict[str, Any]:
    return json.loads(_context(snapshot, **ctx))


def estimate_tokens(text: str) -> int:
    """Cheap chars/4 estimate (the project has no tokenizer offline)."""

    return len(text) // 4


# ----------------------------------------------------------------- fixtures
def _frame() -> dict[str, Any]:
    return {
        "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "confidence": 0.97,
        "extent": [1.5, 0.4, 0.3],
        "frame_id": "frame_test",
        "frame_version": "m5.generic.frame.1",
        "origin": [0.1, 0.2, 0.3],
        "source": "pca",
        "version": 7,
        "world_aligned": False,
    }


def _readiness() -> dict[str, Any]:
    return {
        "metrics": {
            "captures": 6,
            "captures_remaining": 2,
            "conditions": {"captures": True, "direction_coverage": False},
            "covered_direction_count": 5,
            "direction_coverage": 0.4166666666666667,
            "eligible_region_count": 4,
            "extent_stability": 0.99,
            "min_captures": 3,
            "min_direction_coverage": 0.75,
            "min_extent_stability": 0.98,
            "observed_region_count": 3,
            "reachable_direction_count": 12,
            "region_count": 4,
            "region_coverage": 0.5,
        },
        "ready": False,
        "reasons": ["coarse_budget_exhausted:6/3"],
    }


def _region_row(
    region_id: str,
    status: str,
    *,
    cell: list[int],
    observed_fraction: float | None,
    observed_surface_count: int,
    feasible_candidate_count: int,
    **overrides: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "region_id": region_id,
        "status": status,
        "cell": list(cell),
        "center": [0.1 + 0.05 * cell[0], 0.2 + 0.05 * cell[1], 0.3 + 0.05 * cell[2]],
        "bounds_lo": [0.0 + 0.05 * cell[0], 0.1 + 0.05 * cell[1], 0.2 + 0.05 * cell[2]],
        "bounds_hi": [0.05 + 0.05 * cell[0], 0.15 + 0.05 * cell[1], 0.25 + 0.05 * cell[2]],
        "observed_fraction": observed_fraction,
        "observed_surface_count": observed_surface_count,
        "expected_presence": 0.4,
        "expected_confidence": 0.35,
        "evidence_source": "structural_hypothesis",
        "hypothesis_confidence": 0.4,
        "structural_hypothesis": "box_like",
        "feasible_candidate_count": feasible_candidate_count,
        "rejected_candidate_count": 2,
        "revisit_count": 1,
        "fine_support_ratio": 0.0,
        "level": 0,
        "parent_region_id": None,
        "blocked_reason": None,
    }
    row.update(overrides)
    return {key: value for key, value in row.items() if value is not None}


def _candidate(
    candidate_id: str,
    *,
    surface_gain: float,
    new_surface: float,
    free_unknown: float,
    total_gain: float,
    motion_cost: float,
    feasible: bool = True,
    target_region_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "source": "ring",
        "predicted_surface_gain": surface_gain,
        "predicted_new_surface_voxels": new_surface,
        "predicted_free_unknown_gain": free_unknown,
        "predicted_total_gain": total_gain,
        "motion_cost": motion_cost,
        "feasible": feasible,
        "feasibility_reason": None if feasible else "ik_unreachable",
        "target_patch_ids": ["p1"],
        "target_frontier_ids": ["f1"],
        "standoff_m": 0.6,
        "camera_position_m": [1.2, 0.4, 0.8],
        "base_position_m": [0.5, 0.1, 0.0],
        "target_point_world": [0.1, 0.2, 0.3],
        "geometric_quality_prior": 0.56,
        "target_region_ids": list(target_region_ids or ["r1"]),
    }


def _history_decision(step: int, candidate_id: str, predicted_new: float, actual: float) -> dict[str, Any]:
    return {
        "step": step,
        "action": "SELECT_VIEW",
        "candidate_id": candidate_id,
        "executed_candidate_id": candidate_id,
        "decision_id": f"dec_{step:03d}",
        "snapshot_id": f"snap_{step:03d}_map{step:04d}",
        "geometry_hash": "deadbeef",
        "pool_version": 2,
        "map_version": step,
        "observation_id": None,
        "execution_id": None,
        "gain_available": True,
        "predicted_surface_gain": predicted_new * 4.0,
        "predicted_new_surface_voxels": predicted_new,
        "predicted_total_gain": predicted_new * 4.5,
        "actual_new_surface_voxels": actual,
        "actual_new_free_voxels": 20,
        "prediction_error": predicted_new - actual,
        "prediction_error_definition": "PREDICTED_SURFACE_MINUS_ACTUAL_SURFACE_VOXELS",
        "position_error_m": 0.01,
        "reason": f"Chose {candidate_id} for the unresolved x0 band (step {step}).",
        "target_patch_ids": ["p1"],
        "target_region_ids": ["r1"],
        "validation_ok": True,
    }


def _snapshot() -> dict[str, Any]:
    frame = _frame()
    readiness = _readiness()
    band = {"x0": 0.5, "x1": 1.0, "x2": 1.0}
    region_rows = [
        # r1: no hypothesis_confidence -> the unobserved_cells merge fills it.
        _region_row(
            "r1",
            "UNOBSERVED",
            cell=[0, 0, 0],
            observed_fraction=0.0,
            observed_surface_count=0,
            feasible_candidate_count=0,
            hypothesis_confidence=None,
        ),
        _region_row(
            "r2",
            "COARSE_OBSERVED",
            cell=[1, 0, 0],
            observed_fraction=0.55,
            observed_surface_count=42,
            feasible_candidate_count=3,
        ),
        _region_row(
            "r3",
            "WELL_RECONSTRUCTED",
            cell=[2, 0, 0],
            observed_fraction=0.98,
            observed_surface_count=180,
            feasible_candidate_count=1,
        ),
        _region_row(
            "r4",
            "NEEDS_FINE_SCAN",
            cell=[0, 1, 0],
            observed_fraction=0.62,
            observed_surface_count=75,
            feasible_candidate_count=0,
            blocked_reason="needs_finer_resolution",
        ),
    ]
    observed_region = {
        "region_id": "r_shared",
        "status": "UNRESOLVED",
        "bounds_lo_m": [-0.85, 0.0, 0.45],
        "bounds_hi_m": [-0.62, 0.13, 0.62],
        "priority": 1,
        "priority_basis": "frontier_unresolved>unknown>resolved (planning heuristic)",
        "coverage": 0.31,
        "observed_surface_count": 20,
        "frontier_voxel_count": 12,
        "done_surface_count": 5,
        "observation_count": 3,
        "first_observed_step": 0,
        "last_observed_step": 2,
        "angular_diversity": 0.25,
    }
    unknown_region = {
        "region_id": "r_unknown",
        "status": "UNKNOWN",
        "bounds_lo_m": [-0.85, -0.05, 0.45],
        "bounds_hi_m": [-0.62, 0.05, 0.57],
        "priority": 1,
        "priority_basis": "frontier_unresolved>unknown>resolved (planning heuristic)",
        "coverage": None,
        "observed_surface_count": 0,
        "frontier_voxel_count": 0,
        "done_surface_count": 0,
        "observation_count": 0,
        "first_observed_step": None,
        "last_observed_step": None,
        "angular_diversity": None,
    }
    well_legacy = dict(observed_region, region_id="r_well_legacy", status="WELL_RECONSTRUCTED", coverage=0.99, priority=3)
    return {
        "metadata": {
            "snapshot_id": "snap_002_map0003",
            "map_version": 3,
            "env_version": 2,
            "state_version": 1,
            "evidence_version": 4,
            "scan_stage": "fine",
            "band_coverage": band,
            "region_index": region_rows,
            # coarse_model deliberately repeats frame / readiness / band: the
            # old prompt serialised each of them twice or three times.
            "coarse_model": {
                "availability": "AVAILABLE",
                "coarse_map": {
                    "coarse_res_m": 0.08,
                    "coarse_surface_ratio": 0.1,
                    "dims": [4, 3, 2],
                    "fine_done_ratio": 0.24,
                },
                "counts_by_status": {
                    "BLOCKED": 0,
                    "COARSE_OBSERVED": 1,
                    "NEEDS_FINE_SCAN": 1,
                    "UNOBSERVED": 1,
                    "WELL_RECONSTRUCTED": 1,
                },
                "region_table_version": "m5.generic.regions.1",
                "frame": copy.deepcopy(frame),
                "object_frame": copy.deepcopy(frame),
                "axes": copy.deepcopy(frame["axes"]),
                "band_coverage": dict(band),
                "coarse_readiness": copy.deepcopy(readiness),
                "ready_metrics": copy.deepcopy(readiness["metrics"]),
                "ready": False,
                "ready_reasons": ["coarse_budget_exhausted:6/3"],
                "captures": 6,
                "covered_direction_count": 5,
                "direction_coverage": 0.4166666666666667,
                "region_count": 4,
                "observed_region_count": 3,
                "unobserved_region_ids": ["r1"],
                "blocked_region_ids": [],
            },
            "object_frame": copy.deepcopy(frame),
            "object_model": {
                "coverage": {
                    "direction_fraction": 0.4166666666666667,
                    "direction_observed": 5,
                    "direction_total": 12,
                    "region_fraction": 0.75,
                },
                "geometry": {
                    **copy.deepcopy(frame),
                    "cell_size_m": [0.05, 0.05, 0.05],
                    "grid_bins": [4, 3, 2],
                    "frame_revision": 7,
                },
                "notes": [
                    "object_model is derived from measured SURFACE points and executed captures only",
                    "unobserved cells are not evidence that a part is missing",
                ],
                "structural_hypotheses": [],
                "surface": {
                    "observed_cell_count": 3,
                    "observed_surface_points": 120,
                    "total_cell_count": 4,
                },
                # Duplicate of metadata.region_index rows; merged into the table.
                "unobserved_cells": [
                    {
                        "region_id": "r1",
                        "cell": [0, 0, 0],
                        "hypothesis_confidence": 0.42,
                        "evidence_source": "structural_hypothesis",
                    }
                ],
                "version": 1,
            },
            "last_action_feedback": {
                "action": "SELECT_VIEW",
                "candidate_id": "c3",
                "step": 1,
                "outcome": "MEASURED",
                "gain_available": True,
                "predicted_surface_gain": 40.0,
                "actual_new_surface_voxels": 4,
                "position_error_m": 0.01,
                "target_patch_ids": ["p1"],
                "target_region_ids": ["r1"],
            },
            "coarse_readiness": copy.deepcopy(readiness),
        },
        "task_state": {"remaining_budget": 9},
        "target_map": {
            "surface_voxels": 500,
            "done_voxels": 120,
            "free_voxels": 900,
            "frontier_voxels": 30,
            "est_coverage": 0.24,
            "res_m": 0.02,
            "accumulated_points": 3674,
            "region_count": 4,
            "patch_count": 2,
            "patches": [
                {
                    "patch_id": "p1",
                    "region_id": "r1",
                    "completeness_score": 0.3,
                    "reliability_state": "PROVISIONAL",
                    "observed_surface_voxels": 40,
                },
                {
                    "patch_id": "p2",
                    "region_id": "r2",
                    "completeness_score": 0.8,
                    "reliability_state": "SUPPORTED",
                    "observed_surface_voxels": 90,
                },
            ],
            # r_shared is deliberately listed in both lists: the old prompt
            # serialised the same region twice.
            "observed_regions": [observed_region, well_legacy],
            "unknown_regions": [dict(unknown_region), dict(unknown_region, region_id="r_shared")],
        },
        "environment_map": {
            "bounds_lo_m": [-2.0, -1.5, -0.4],
            "bounds_hi_m": [2.0, 1.5, 1.4],
            "dims": [200, 150, 90],
            "res_m": 0.02,
            "meta": {"layer": "global_environment", "version": 2, "status": "available"},
            "occupancy_summary": {
                "occupied_voxels": 45815,
                "free_voxels": 137548,
                "unknown_voxels": 2516637,
                "unknown_fraction": 0.93,
            },
            "obstacles": {"count": 12},
            "workspace_bounds_lo_m": None,
            "workspace_bounds_hi_m": None,
        },
        "robot_state": {
            "meta": {"layer": "robot", "version": 1, "status": "FRESH", "source": "fk"},
            "base_pose": {
                "position_m": [0.4, -0.2, 0.0],
                "yaw_rad": 0.35,
                "matrix_world_base": [1.0, 0.0, 0.0, 0.4, 0.0, 1.0, 0.0, -0.2, 0.0, 0.0, 1.0, 0.0],
            },
            "arm": {
                "joint_positions_rad": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "joint_limit_margin_rad": 0.25,
                "end_effector_pose_world": [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.6],
            },
            "camera": {
                "pose_world_optical": [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.7],
                "observation_valid": True,
                "depth_valid_ratio": 0.93,
            },
            "execution_status": "OK",
        },
        "reconstruction_evidence": {
            "completeness": {
                "coverage": {"value": 0.24, "unit": "fraction", "availability": "AVAILABLE"},
                "mean_reliability": {"value": 0.41, "unit": "score", "availability": "AVAILABLE"},
            },
            "reliability": {
                "mean_point_to_plane_m": {"value": 0.004, "unit": "m", "availability": "AVAILABLE"},
            },
            "exploration": {
                "frontier_count": {"value": 30, "unit": "voxels", "availability": "AVAILABLE"},
            },
            "evidence_index": {
                "completeness.coverage.aggregate": {"value": 0.24},
                "completeness.patch_p1.aggregate": {"value": 0.7},
                "reliability.patch_p1": {"value": 0.8},
                "reliability.patch_p2": {"value": 0.6},
            },
        },
        # Upstream order is already calibrated by SourceCalibration in
        # scan_loop_v2: raw predicted_total_gain is 10 / 100 / 50, so the old
        # re-sort turned [c3, c1, c2] into [c1, c2, c3].
        "candidate_views": {
            "candidate_list": [
                _candidate("c3", surface_gain=8.0, new_surface=7.0, free_unknown=20.0, total_gain=10.0, motion_cost=1.2),
                _candidate("c1", surface_gain=80.0, new_surface=70.0, free_unknown=20.0, total_gain=100.0, motion_cost=2.0),
                _candidate("c2", surface_gain=40.0, new_surface=30.0, free_unknown=20.0, total_gain=50.0, motion_cost=0.8),
                _candidate(
                    "c0",
                    surface_gain=900.0,
                    new_surface=900.0,
                    free_unknown=0.0,
                    total_gain=999.0,
                    motion_cost=0.1,
                    feasible=False,
                ),
            ],
            "total_candidates": 4,
        },
        "agent_history": {
            "exploration_progress": {
                "candidates_evaluated": 12,
                "views_executed": 2,
                "unique_candidates_tried": 2,
                "surface_voxels": 500,
                "done_voxels": 120,
            },
            "failed_candidates": [
                {"candidate_id": "c9", "reason": "ik_unreachable", "step": 1},
            ],
            "recent_decisions": [
                _history_decision(0, "c2", predicted_new=6.0, actual=4.0),
                _history_decision(1, "c3", predicted_new=10.0, actual=4.0),
            ],
            "history_limit": 20,
            "map_changes": [],
        },
    }


# ------------------------------------------------------------- acceptance 1
class CalibratedCandidateOrderTests(unittest.TestCase):
    def test_upstream_order_is_not_resorted_by_raw_gain(self) -> None:
        body = _body()
        ids = [row["candidate_id"] for row in body["candidates"]]
        # Upstream order [c3, c1, c2]; raw gains 10 / 100 / 50.  A re-sort by
        # predicted_total_gain produces [c1, c2, c3] and silently discards the
        # SourceCalibration order computed in scan_loop_v2.
        self.assertEqual(ids, ["c3", "c1", "c2"])
        gains = [row["predicted_total_gain"] for row in body["candidates"]]
        self.assertEqual(gains, [10.0, 100.0, 50.0])
        self.assertNotEqual(gains, sorted(gains, reverse=True))
        self.assertEqual([row["rank"] for row in body["candidates"]], [1, 2, 3])

    def test_infeasible_candidate_is_filtered_but_counts_stay_honest(self) -> None:
        body = _body()
        self.assertNotIn("c0", [row["candidate_id"] for row in body["candidates"]])
        self.assertEqual(body["candidate_counts"], {"visible": 4, "feasible": 3, "total": 4})


# ------------------------------------------------------------- acceptance 2
class RequiredDecisionInputTests(unittest.TestCase):
    def test_candidate_rows_carry_every_gain_and_binding(self) -> None:
        body = _body()
        self.assertEqual(len(body["candidates"]), 3)
        for row in body["candidates"]:
            for key in REQUIRED_CANDIDATE_KEYS:
                self.assertIn(key, row)
            self.assertEqual(row["expected_information_gain"]["surface_voxels"], row["predicted_surface_gain"])
            self.assertEqual(
                row["expected_information_gain"]["new_surface_voxels"],
                row["predicted_new_surface_voxels"],
            )
            self.assertEqual(
                row["expected_information_gain"]["free_unknown_voxels"],
                row["predicted_free_unknown_gain"],
            )
            self.assertEqual(
                row["expected_information_gain"]["total"],
                row["predicted_total_gain"],
            )

    def test_failures_band_robot_pose_budget_and_history_are_present(self) -> None:
        body = _body()
        self.assertEqual(body["history"]["failed_candidates"][0]["candidate_id"], "c9")
        self.assertEqual(body["band_coverage"], {"x0": 0.5, "x1": 1.0, "x2": 1.0})
        self.assertEqual(body["snapshot"]["decision_step"], 2)
        self.assertEqual(body["snapshot"]["remaining_budget"], 7)
        robot = body["robot"]
        self.assertTrue(robot["available"])
        self.assertEqual(robot["freshness"], "FRESH")
        self.assertEqual(robot["fields"]["base_pose"]["position_m"], [0.4, -0.2, 0.0])
        self.assertEqual(robot["fields"]["base_pose"]["yaw_rad"], 0.35)
        self.assertEqual(robot["fields"]["arm"]["joint_positions_rad"], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertIn("end_effector_pose_world", robot["fields"]["arm"])
        self.assertIn("pose_world_optical", robot["fields"]["camera"])
        self.assertEqual(body["history"]["recent_gains"], _snapshot()["agent_history"]["exploration_progress"])
        # discovery_error = predicted_new_surface_voxels - actual_new_surface
        self.assertEqual(body["history"]["last_step_gain"]["discovery_error"], 6.0)
        self.assertEqual(body["history"]["recent_decisions"][-1]["predicted_new_surface_voxels"], 10.0)

    def test_region_summary_is_one_canonical_table(self) -> None:
        body = _body()
        self.assertNotIn("regions_observed", body)
        self.assertNotIn("regions_unknown", body)
        rows = body["region_index"]
        by_id = {row["region_id"]: row for row in rows}
        self.assertEqual(len(by_id), len(rows), "region rows must be unique by id")
        # unresolved rows survive; completed regions are only counted
        for region_id in ("r1", "r2", "r4", "r_shared", "r_unknown"):
            self.assertIn(region_id, by_id)
        self.assertNotIn("r3", by_id)
        self.assertNotIn("r_well_legacy", by_id)
        self.assertEqual(body["coarse_model"]["counts_by_status"]["WELL_RECONSTRUCTED"], 1)
        # the duplicate observed/unknown listing is merged, with legacy fields kept
        shared = by_id["r_shared"]
        self.assertEqual(shared["status"], "UNRESOLVED")
        self.assertEqual(shared["priority"], 1)
        self.assertEqual(shared["coverage"], 0.31)
        self.assertEqual(shared["frontier_voxel_count"], 12)
        self.assertEqual(shared["bounds_lo"], [-0.85, 0.0, 0.45])
        # unobserved_cells merged into r1 instead of being serialised a second time
        self.assertEqual(by_id["r1"]["hypothesis_confidence"], 0.42)
        for row in rows:
            for key in ("region_id", "status", "bounds_lo", "bounds_hi"):
                self.assertIn(key, row)
        # legacy target_map rows use the fuselage grid, so they carry coverage
        # instead of the generic grid's cell/observed_fraction
        for region_id in ("r1", "r2", "r4"):
            for key in ("cell", "observed_fraction"):
                self.assertIn(key, by_id[region_id])
        self.assertLessEqual(len(rows), 48)


# ------------------------------------------------------------- acceptance 3
def _subtree_blocks(value: Any, minimum: int = 200) -> list[str]:
    blocks: list[str] = []
    stack = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
        else:
            continue
        text = json.dumps(current, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(text) >= minimum:
            blocks.append(text)
    return blocks


class PromptDedupTests(unittest.TestCase):
    def test_no_long_canonical_block_is_serialised_twice(self) -> None:
        text = _context()
        body = json.loads(text)
        blocks = _subtree_blocks(body)
        self.assertTrue(blocks)
        duplicates = {block for block in blocks if blocks.count(block) > 1}
        self.assertEqual(duplicates, set(), "duplicate >=200-char blocks: {}".format(len(duplicates)))
        # long scalar strings (notes/reasons) must also be unique in the payload
        long_strings: list[str] = []

        def _walk(value: Any) -> None:
            if isinstance(value, dict):
                for item in value.values():
                    _walk(item)
            elif isinstance(value, list):
                for item in value:
                    _walk(item)
            elif isinstance(value, str) and len(value) >= 200:
                long_strings.append(value)

        _walk(body)
        for value in long_strings:
            self.assertEqual(text.count(value), 1, value[:60])

    def test_repeated_history_reason_is_kept_once(self) -> None:
        snapshot = _snapshot()
        decisions = snapshot["agent_history"]["recent_decisions"]
        repeated = "Same rationale " + "x" * 220
        decisions[0]["reason"] = repeated
        decisions[1]["reason"] = repeated
        rows = _body(snapshot)["history"]["recent_decisions"]
        reasons = [row.get("reason") for row in rows]
        self.assertEqual(reasons.count(repeated), 1)
        self.assertEqual(reasons[-1], repeated)

    def test_duplicate_frame_readiness_band_and_history_fields_are_gone(self) -> None:
        body = _body()
        self.assertEqual(
            set(body["coarse_model"]),
            {"availability", "coarse_map", "counts_by_status", "region_table_version"},
        )
        self.assertNotIn("frame", body["coarse_model"])
        self.assertNotIn("object_frame", body["coarse_model"])
        self.assertNotIn("frame", body["coarse_model"].get("coarse_map", {}))
        self.assertNotIn("coarse_readiness", body["coarse_model"])
        self.assertNotIn("band_coverage", body["coarse_model"])
        self.assertNotIn("ready_metrics", body["coarse_model"])
        self.assertNotIn("unobserved_cells", body["object_model"])
        self.assertEqual(set(body["object_model"]["geometry"]), {"cell_size_m", "grid_bins"})
        self.assertEqual(set(body["object_frame"]), set(_frame()))
        for record in body["history"]["recent_decisions"]:
            self.assertNotIn("prediction_error_definition", record)
            self.assertNotIn("executed_candidate_id", record)
            self.assertNotIn("decision_id", record)
            self.assertNotIn("geometry_hash", record)
        # the dropped constants are explained once, not repeated per record
        notes = " ".join(body["notes"])
        self.assertIn("prediction_error = predicted_surface_gain - actual_new_surface_voxels", notes)
        self.assertIn("region_index is the single authoritative region table", notes)
        self.assertIn("priority 1=frontier_unresolved", notes)
        self.assertIn("accumulated_points growth is raw measurement, NOT coverage growth", notes)


# ------------------------------------------------------------- acceptance 4
class PromptBudgetTests(unittest.TestCase):
    def test_synthetic_prompt_is_under_sixty_percent_of_before(self) -> None:
        text = _context()
        before_total = BEFORE_USER_PROMPT_CHARS + len(SYSTEM_PROMPT)
        after_total = len(text) + len(SYSTEM_PROMPT)
        self.assertLess(
            after_total,
            int(before_total * 0.6),
            f"before={before_total} after={after_total}",
        )
        self.assertLess(
            estimate_tokens(text) + estimate_tokens(SYSTEM_PROMPT),
            (before_total // 4) * 0.6,
        )

    @unittest.skipUnless(REAL4_SNAPSHOT.is_file(), "real4 snapshot is not present")
    def test_real4_snapshot_prompt_is_under_sixty_percent_of_before(self) -> None:
        snapshot = json.loads(REAL4_SNAPSHOT.read_text(encoding="utf-8"))
        text = _policy()._context_text(snapshot, {"step": 24, "remaining": 16})
        after_total = len(text) + len(SYSTEM_PROMPT)
        self.assertLess(after_total, int(REAL4_BEFORE_TOTAL_CHARS * 0.6))
        self.assertLess(len(text), int(REAL4_BEFORE_USER_CHARS * 0.6))


if __name__ == "__main__":
    unittest.main()
