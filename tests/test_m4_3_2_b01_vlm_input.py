"""M4-3.2 Batch 0.1: VLM prompt input regressions (P0-3 robot_state, P0-4 gains).

Every test hand-builds a snapshot dict and calls ``RealVLMPolicy._context_text``
or the read-only registry helpers directly, so nothing here touches the network,
needs an API key, or starts Isaac.  The fixtures mirror the real segment shapes:
``robot_state`` is ``RobotSensorState.as_dict()`` (nested ``meta/base_pose/arm/
camera``), ``agent_history.exploration_progress`` is a dict, and
``recent_decisions[-1]`` carries the five gain keys the online loop backfills
after fusion (``scan_loop_v2._record_actual_gain``).
"""

from __future__ import annotations

import json
import pathlib
import sys
import unittest
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_harness.vlm_live import (  # noqa: E402
    LiveWorldToolRegistry,
    RealVLMConfig,
    RealVLMPolicy,
    _flat_centres,
)


def _policy() -> RealVLMPolicy:
    return RealVLMPolicy(
        RealVLMConfig(enable_tools=False, enable_multimodal=False),
        api_key="test-key-not-used",
        log=lambda *_args, **_kwargs: None,
    )


def _body(snapshot: dict[str, Any], *, step: int = 3, remaining: int = 9) -> dict[str, Any]:
    text = _policy()._context_text(snapshot, {"step": step, "remaining": remaining})
    return json.loads(text)


def _robot_state(*, version: int = 2) -> dict[str, Any]:
    """Nested ``RobotSensorState.as_dict()`` fixture (real segment shape)."""

    return {
        "meta": {
            "layer": "robot",
            "version": version,
            "status": "FRESH",
            "source": "fk",
            "updated_utc": "2026-11-20T00:00:00Z",
            "unavailable": (),
            "notes": (),
        },
        "base_pose": {
            "position_m": [1.0, 2.0, 0.0],
            "yaw_rad": 0.7,
            "matrix_world_base": [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0],
            "linear_velocity_mps": None,
            "angular_velocity_radps": None,
        },
        "arm": {
            "joint_positions_rad": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "joint_velocities_radps": None,
            "joint_limit_margin_rad": 0.25,
            "end_effector_pose_world": [1.0, 0.0, 0.0, 0.4, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.6],
        },
        "camera": {
            "pose_world_optical": [1.0, 0.0, 0.0, 0.4, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.6],
            "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0},
            "extrinsics_translation_m": [0.0, 0.0, 0.08],
            "timestamp_s": 12.5,
            "observation_valid": True,
            "frame_age_steps": 0,
            "depth_valid_ratio": 0.93,
        },
        "transforms": {},
        "commanded_camera_pose_world_optical": [1.0, 0.0, 0.0, 0.4, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.6],
        "pose_uncertainty_m": None,
        "execution_status": "OK",
        "last_execution": {"candidate_id": "cand_0007", "status": "OK"},
        "consistency": {"ok": True, "reasons": []},
        "unavailable": ["base_velocity", "arm_velocity"],
    }


def _snapshot(
    *,
    robot: dict[str, Any] | None = None,
    robot_present: bool = True,
    state_version: int = 2,
    history: dict[str, Any] | None = None,
    target_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "metadata": {
            "snapshot_id": "snap_test",
            "map_version": 2,
            "env_version": 1,
            "state_version": state_version,
            "evidence_version": 1,
        }
    }
    if robot_present:
        snapshot["robot_state"] = robot if robot is not None else _robot_state()
    if history is not None:
        snapshot["agent_history"] = history
    if target_map is not None:
        snapshot["target_map"] = target_map
    return snapshot


# ------------------------------------------------------------------- P0-3
class RobotStatePromptTests(unittest.TestCase):
    def test_robot_block_reads_robot_state_segment(self) -> None:
        robot = _body(_snapshot())["robot"]
        self.assertTrue(robot["available"])
        self.assertEqual(robot["source"], "robot_state")
        self.assertEqual(robot["freshness"], "FRESH")
        self.assertEqual(robot["state_version"], 2)
        fields = robot["fields"]
        self.assertEqual(fields["camera"]["pose_world_optical"], _robot_state()["camera"]["pose_world_optical"])
        self.assertEqual(fields["arm"]["joint_positions_rad"], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertEqual(fields["arm"]["end_effector_pose_world"][-1], 0.6)
        self.assertEqual(fields["base_pose"]["position_m"], [1.0, 2.0, 0.0])
        self.assertEqual(fields["base_pose"]["yaw_rad"], 0.7)
        self.assertTrue(fields["camera"]["observation_valid"])
        self.assertEqual(fields["execution_status"], "OK")
        self.assertEqual(fields["last_execution"]["candidate_id"], "cand_0007")
        self.assertIn("base_velocity", robot["unavailable"])

    def test_old_flat_sensor_state_is_not_used(self) -> None:
        snapshot = _snapshot(robot_present=False)
        snapshot["sensor_state"] = {
            "base_position_m": [9.0, 9.0, 9.0],
            "joint_positions_rad": [1.0] * 6,
            "camera_pose_world_optical": [1.0] * 12,
            "observation_valid": True,
        }
        robot = _body(snapshot)["robot"]
        self.assertFalse(robot["available"])
        self.assertEqual(robot["fields"], {})
        self.assertIn("no robot_state segment", robot["reason"])

    def test_absent_robot_state_is_unavailable_not_zero_filled(self) -> None:
        robot = _body(_snapshot(robot_present=False))["robot"]
        self.assertFalse(robot["available"])
        self.assertEqual(robot["source"], "robot_state")
        self.assertEqual(robot["freshness"], "UNKNOWN")
        self.assertIsNone(robot["state_version"])
        self.assertEqual(robot["fields"], {})
        self.assertIn("reason", robot)

    def test_robot_state_behind_metadata_is_stale(self) -> None:
        robot = _body(_snapshot(robot=_robot_state(version=2), state_version=3))["robot"]
        self.assertTrue(robot["available"])
        self.assertEqual(robot["freshness"], "STALE")
        self.assertEqual(robot["state_version"], 2)
        self.assertIn("2", robot["freshness_reason"])
        self.assertIn("3", robot["freshness_reason"])

    def test_partial_robot_state_names_missing_required_fields(self) -> None:
        partial = {
            "meta": {"layer": "robot", "version": 2},
            "base_pose": {"position_m": [0.0, 1.0, 0.0], "yaw_rad": 0.0},
            "unavailable": ["camera_extrinsics"],
        }
        robot = _body(_snapshot(robot=partial))["robot"]
        self.assertTrue(robot["available"])
        self.assertEqual(robot["fields"]["base_pose"], {"position_m": [0.0, 1.0, 0.0], "yaw_rad": 0.0})
        self.assertEqual(set(robot["fields"]), {"meta", "base_pose"})
        for name in (
            "arm.joint_positions_rad",
            "arm.end_effector_pose_world",
            "camera.pose_world_optical",
            "camera.observation_valid",
            "execution_status",
        ):
            self.assertIn(name, robot["unavailable"])
        self.assertNotIn("null", json.dumps(robot["fields"]))

    def test_none_valued_fields_are_omitted_not_nulled(self) -> None:
        robot_state = _robot_state()
        robot_state["camera"]["frame_age_steps"] = None
        robot = _body(_snapshot(robot=robot_state))["robot"]
        camera = robot["fields"]["camera"]
        self.assertNotIn("frame_age_steps", camera)
        self.assertTrue(camera["observation_valid"])
        self.assertNotIn("linear_velocity_mps", robot["fields"]["base_pose"])
        self.assertNotIn("joint_velocities_radps", robot["fields"]["arm"])
        self.assertIn("base_velocity", robot["unavailable"])


# ------------------------------------------------------------------- P0-4
def _history(**overrides: Any) -> dict[str, Any]:
    history: dict[str, Any] = {
        "exploration_progress": {
            "map_version": 2,
            "env_version": 1,
            "state_version": 2,
            "surface_voxels": 120,
            "done_voxels": 40,
            "frontier_voxels": 7,
            "accumulated_points": 5200,
            "est_coverage": 0.31,
            "undone_surface_fraction": 0.69,
            "unexplored_direction_fraction": 0.4,
            "fully_explored_patch_fraction": 0.1,
            "est_coverage_semantics": "online proxy over discovered surface",
        },
        "recent_decisions": [
            {
                "step": 7,
                "action": "MOVE_TO_VIEW",
                "candidate_id": "cand_0007",
                "target_patch_ids": ["p0001"],
                "reason": "fill gap",
                "validation_ok": True,
                "map_version": 2,
                "gain_available": True,
                "actual_new_surface_voxels": 60,
                "actual_new_free_voxels": 40,
                "predicted_surface_gain": 100.0,
                # Frontier completion (predicted_surface_gain) and surface
                # discovery are different quantities; the error term is computed
                # from the discovery prediction only.
                "predicted_new_surface_voxels": 80.0,
                "predicted_total_gain": 140.0,
            }
        ],
        "failed_candidates": [],
        "map_changes": [],
    }
    history.update(overrides)
    return history


class HistoryGainPromptTests(unittest.TestCase):
    def test_recent_gains_is_exploration_progress_dict(self) -> None:
        history = _history()
        gains = _body(_snapshot(history=history))["history"]["recent_gains"]
        self.assertEqual(gains, history["exploration_progress"])
        self.assertIsInstance(gains, dict)
        self.assertEqual(gains["accumulated_points"], 5200)

    def test_missing_history_is_unknown_not_zero(self) -> None:
        history = _body(_snapshot())["history"]
        self.assertEqual(history["recent_gains"], "UNKNOWN")
        self.assertEqual(history["last_step_gain"], "UNKNOWN")
        self.assertEqual(history["recent_decisions"], [])

    def test_empty_progress_dict_is_unknown(self) -> None:
        history = _body(_snapshot(history={"exploration_progress": {}}))["history"]
        self.assertEqual(history["recent_gains"], "UNKNOWN")

    def test_last_step_gain_reads_loop_contract_keys(self) -> None:
        last = _body(_snapshot(history=_history()))["history"]["last_step_gain"]
        self.assertEqual(last["step"], 7)
        self.assertEqual(last["candidate_id"], "cand_0007")
        self.assertTrue(last["gain_available"])
        self.assertEqual(last["actual_new_surface_voxels"], 60)
        self.assertEqual(last["actual_new_free_voxels"], 40)
        self.assertEqual(last["predicted_surface_gain"], 100.0)
        self.assertEqual(last["predicted_new_surface_voxels"], 80.0)
        self.assertEqual(last["predicted_total_gain"], 140.0)
        # contract: discovery_error = predicted_new_surface - actual_new_surface
        # (completion and discovery are separate objectives; see scan_loop_v2
        # _PREDICTION_ERROR_DEFINITION and tests/test_m5_discovery_gain.py)
        self.assertEqual(last["discovery_error"], 20.0)

    def test_zero_discovery_error_stays_numeric(self) -> None:
        decision = dict(_history()["recent_decisions"][0])
        decision["actual_new_surface_voxels"] = 100
        decision["predicted_new_surface_voxels"] = 100.0
        last = _body(_snapshot(history=_history(recent_decisions=[decision])))["history"]["last_step_gain"]
        self.assertEqual(last["discovery_error"], 0.0)
        self.assertIsInstance(last["discovery_error"], float)

    def test_discovery_error_unknown_when_not_measured(self) -> None:
        # The error needs the discovery prediction and the realised surface count.
        # ``predicted_total_gain`` is deliberately absent from this list: it is a
        # weighted sum, not an input to the error.
        cases = {
            "gain_unavailable": {"gain_available": False},
            "no_candidate": {"candidate_id": ""},
            "missing_predicted_discovery": {"predicted_new_surface_voxels": None},
            "missing_actual_surface": {"actual_new_surface_voxels": None},
        }
        for label, patch in cases.items():
            decision = dict(_history()["recent_decisions"][0])
            decision.update(patch)
            last = _body(_snapshot(history=_history(recent_decisions=[decision])))["history"]["last_step_gain"]
            self.assertEqual(last["discovery_error"], "UNKNOWN", label)

    def test_missing_free_count_does_not_block_discovery_error(self) -> None:
        """The free-space count is not an input to the surface discovery error."""

        decision = dict(_history()["recent_decisions"][0])
        decision["actual_new_free_voxels"] = None
        last = _body(_snapshot(history=_history(recent_decisions=[decision])))["history"]["last_step_gain"]
        self.assertEqual(last["discovery_error"], 20.0)

    def test_legacy_decision_without_gain_keys_is_unknown(self) -> None:
        legacy = {
            "step": 4,
            "action": "MOVE_TO_VIEW",
            "candidate_id": "cand_0004",
            "target_patch_ids": [],
            "reason": "legacy",
            "validation_ok": True,
            "map_version": 2,
        }
        last = _body(_snapshot(history=_history(recent_decisions=[legacy])))["history"]["last_step_gain"]
        self.assertEqual(last, "UNKNOWN")

    def test_notes_state_accumulated_points_are_not_coverage(self) -> None:
        notes = _body(_snapshot())["notes"]
        self.assertIn("accumulated_points growth is raw measurement, NOT coverage growth", notes)


# ------------------------------------------------- tool-side field fixes
class HistoryRegionCountToolTests(unittest.TestCase):
    def _registry(self, target_map: dict[str, Any]) -> LiveWorldToolRegistry:
        return LiveWorldToolRegistry(world=None, snapshot=_snapshot(target_map=target_map))

    def test_region_observation_counts_use_observed_unknown_keys(self) -> None:
        target_map = {
            "observed_regions": [
                {"region_id": "r0", "status": "OBSERVED", "surface_voxels": 10, "observation_count": 2}
            ],
            "unknown_regions": [{"region_id": "r9", "status": "UNKNOWN", "surface_voxels": 3}],
        }
        counts = self._registry(target_map)._history({"limit": 5})["region_observation_counts"]
        self.assertEqual(set(counts), {"r0", "r9"})
        self.assertEqual(counts["r0"]["observation_count"], 2)
        self.assertIsNone(counts["r9"]["observation_count"])

    def test_region_filter_keeps_only_requested_region(self) -> None:
        target_map = {
            "observed_regions": [{"region_id": "r0", "surface_voxels": 1}, {"region_id": "r1", "surface_voxels": 2}],
            "unknown_regions": [],
        }
        counts = self._registry(target_map)._history({"limit": 5, "region_id": "r1"})["region_observation_counts"]
        self.assertEqual(set(counts), {"r1"})

    def test_history_without_regions_does_not_crash(self) -> None:
        counts = self._registry({})._history({"limit": 5})["region_observation_counts"]
        self.assertEqual(counts, {})


class _FakeGrid:
    """Minimal ``VoxelMap``-shaped grid: flat = ix*dny + iy*dz + iz."""

    def __init__(self) -> None:
        self.lo = [-1.0, -2.0, 0.0]
        self.dims = [10, 8, 4]
        self.res = 0.1
        self.global_points = [[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]]

    def surface_points(self):  # noqa: ANN201 - mirrors VoxelMap API
        return list(self.global_points)


class _FakeTargetEnvMap:
    """``TargetEnvMap``-shaped wrapper: grid origin lives on ``.target``."""

    def __init__(self, grid: _FakeGrid) -> None:
        self.target = grid

    @property
    def dims(self):  # noqa: ANN201 - mirrors TargetEnvMap API
        return self.target.dims

    @property
    def res(self) -> float:
        return self.target.res


class _FakePatchIndex:
    def __init__(self, mapping: dict[str, list[int]]) -> None:
        self._mapping = mapping

    def flat_indices(self, patch_id: str):  # noqa: ANN201 - mirrors patch index API
        return list(self._mapping[patch_id])


class _FakeEvidence:
    def __init__(self, mapping: dict[str, list[int]]) -> None:
        self.patch_index = _FakePatchIndex(mapping)


class LocalSurfacePatchToolTests(unittest.TestCase):
    #: dny = dims[1]*dims[2] = 8*4 = 32.
    PATCH_FLAT = [2 * 32 + 3 * 4 + 1, 0]  # (ix, iy, iz) = (2,3,1) and (0,0,0)

    def _registry(self, *, target_map: Any, patches: dict[str, list[int]]) -> LiveWorldToolRegistry:
        return LiveWorldToolRegistry(
            world=None,
            snapshot=_snapshot(),
            target_map=target_map,
            evidence=_FakeEvidence(patches),
        )

    def test_flat_centres_use_voxel_map_convention(self) -> None:
        centres = _flat_centres(_FakeGrid(), self.PATCH_FLAT, 10)
        self.assertEqual(len(centres), 2)
        for got, expected in zip(centres, [[-0.75, -1.65, 0.15], [-0.95, -1.95, 0.05]]):
            for axis in range(3):
                self.assertAlmostEqual(got[axis], expected[axis], places=9)

    def test_patch_query_returns_only_that_patch_voxels(self) -> None:
        registry = self._registry(target_map=_FakeGrid(), patches={"p0042": self.PATCH_FLAT})
        result = registry._local_surface({"patch_id": "p0042", "limit": 10})
        self.assertTrue(result["available"])
        self.assertEqual(result["source"], "target_map_patch")
        self.assertTrue(result["patch_filter_applied"])
        self.assertEqual(result["points_total_sampled"], 2)
        self.assertAlmostEqual(result["points"][0][0], -0.75, places=9)
        self.assertAlmostEqual(result["points"][0][1], -1.65, places=9)
        self.assertNotIn([5.0, 5.0, 5.0], result["points"])

    def test_patch_query_on_target_env_wrapper_uses_inner_grid(self) -> None:
        registry = self._registry(target_map=_FakeTargetEnvMap(_FakeGrid()), patches={"p0042": self.PATCH_FLAT})
        result = registry._local_surface({"patch_id": "p0042"})
        self.assertTrue(result["available"])
        self.assertAlmostEqual(result["points"][1][2], 0.05, places=9)

    def test_unknown_patch_is_unavailable_not_global_points(self) -> None:
        registry = self._registry(target_map=_FakeGrid(), patches={"p0042": self.PATCH_FLAT})
        result = registry._local_surface({"patch_id": "p9999"})
        self.assertFalse(result["available"])
        self.assertIn("not in the evidence patch index", result["reason"])
        self.assertFalse(result["patch_filter_applied"])
        self.assertNotIn("points", result)

    def test_empty_patch_index_is_unavailable(self) -> None:
        registry = self._registry(target_map=_FakeGrid(), patches={"p0000": []})
        result = registry._local_surface({"patch_id": "p0000"})
        self.assertFalse(result["available"])
        self.assertIn("no indexed surface voxels", result["reason"])

    def test_global_surface_query_still_samples_target_map(self) -> None:
        registry = self._registry(target_map=_FakeGrid(), patches={})
        result = registry._local_surface({"limit": 5})
        self.assertTrue(result["available"])
        self.assertEqual(result["source"], "target_map_surface_sampled")
        self.assertIsNone(result["patch_filter_applied"])
        self.assertIn([5.0, 5.0, 5.0], result["points"])

    def test_no_target_map_is_unavailable(self) -> None:
        result = LiveWorldToolRegistry(world=None, snapshot=_snapshot())._local_surface({"limit": 5})
        self.assertFalse(result["available"])
        self.assertIn("no target map", result["reason"])


if __name__ == "__main__":
    unittest.main()

