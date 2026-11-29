"""Tests for the unified A–F step recorder (M4-2.2A Phase 4).

Run with::

    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest tests.test_m4_2_2a_step_recorder -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from agent_harness.decisions import (
    DECISION_SCHEMA_VERSION,
    DecisionAction,
    DecisionActionSpec,
    DecisionBasis,
    ReconstructionAssessment,
    ScanDecisionV2,
)
from agent_harness.recording import schema
from agent_harness.recording.atomic import read_npz_checked, sha256_file
from agent_harness.recording.ids import EpisodeIdSpace
from agent_harness.recording.step_recorder import (
    STEP_RECORDER_VERSION,
    StepRecorder,
    assert_no_ground_truth,
)
from agent_harness.world.types import (
    LAYER_ENVIRONMENT,
    LAYER_ROBOT,
    EnvironmentLayerSnapshot,
    LayerMeta,
    RobotSensorState,
)

EPISODE_ID = "ep_20261119_000001_deadbeef"
RUN_ID = "run_m4_2_2a"


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
class _Intrinsics:
    fx = 120.0
    fy = 121.0
    cx = 4.5
    cy = 3.5
    width = 10
    height = 8


class _Poses:
    """Sensor pose triplet; ``ground_truth`` exists on purpose (must be dropped)."""

    def __init__(self, mapping: np.ndarray | None = None) -> None:
        self.planned = np.eye(4)
        self.actual = np.eye(4)
        self.mapping = np.eye(4) if mapping is None else mapping

    @property
    def ground_truth(self) -> np.ndarray:
        return np.diag([2.0, 2.0, 2.0, 1.0])


class SensorStub:
    """Duck-typed ``m2b.platform.observation.SensorFrame``."""

    def __init__(self, *, target_mask: bool = True, quality=None) -> None:
        self.simulation_frame_id = 12
        self.timestamp = 1.25
        self.rgb = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        self.depth = np.full((8, 10), 1.5, dtype=np.float32)
        self.intrinsics = _Intrinsics()
        self.poses = _Poses()
        self.target_mask = np.zeros((8, 10), dtype=bool) if target_mask else None
        self.target_mask_source = "oracle_semantic" if target_mask else "none"
        self.depth_valid_pixels = 70
        self.target_valid_pixels = 5
        self.observation_valid = True
        self.invalid_reason = None
        self.quality = {"ok": True} if quality is None else quality


class _Transform:
    def __init__(self, matrix: np.ndarray) -> None:
        self._matrix = np.asarray(matrix, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        return self._matrix


class _RobotState:
    def __init__(self) -> None:
        self.base_pose = _Transform(np.eye(4))
        self.camera_pose = _Transform(np.eye(4))
        self.joint_positions_rad = np.array([0.1, 0.2, 0.3])


class BundleStub:
    """Duck-typed ``m2b.platform.observation.ObservationBundle``."""

    def __init__(self, *, sensor: SensorStub | None = None) -> None:
        self.episode_id = EPISODE_ID
        self.sensor = SensorStub() if sensor is None else sensor
        self.robot = _RobotState()
        self.camera_pose = _Transform(np.eye(4))
        self.accumulated_target_cloud = np.zeros((7, 3), dtype=np.float64)


def make_map(*, dims=(5, 6, 2), res: float = 0.1, surface=(), done=()):
    n = int(np.prod(dims))
    state = np.zeros(n, dtype=np.uint8)
    dirs = np.zeros(n, dtype=np.uint32)
    done_flags = np.zeros(n, dtype=np.uint8)
    for index in surface:
        state[index] = 2
    for index in done:
        done_flags[index] = 1
        dirs[index] = 3
    return {
        "state": state,
        "dirs": dirs,
        "done": done_flags,
        "lo": np.array([-0.5, -0.5, 0.0], dtype=np.float64),
        "dims": np.array(dims, dtype=np.int64),
        "res": res,
    }


def robot_sensor_state(*, version: int = 0, unavailable=()) -> RobotSensorState:
    return RobotSensorState(
        meta=LayerMeta(layer=LAYER_ROBOT, version=version, status="available"),
        base_position_m=(0.1, 0.2, 0.0),
        base_yaw_rad=0.3,
        base_pose_world=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
        base_velocity_mps=None,
        base_angular_velocity_radps=None,
        joint_positions_rad=(0.0, 0.1, 0.2),
        joint_velocities_radps=None,
        joint_limit_margin_rad=None,
        ee_pose_world=None,
        camera_pose_world_optical=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
        camera_intrinsics={"fx": 120.0, "fy": 121.0, "cx": 4.5, "cy": 3.5},
        camera_extrinsics_translation_m=(0.0, 0.0, 0.08),
        camera_timestamp_s=1.25,
        observation_valid=True,
        frame_age_steps=0,
        depth_valid_ratio=0.9,
        commanded_camera_pose_world_optical=None,
        execution_status="OK",
        consistency={"ok": True},
        unavailable=unavailable,
    )


def environment_snapshot(*, version: int = 1) -> EnvironmentLayerSnapshot:
    return EnvironmentLayerSnapshot(
        meta=LayerMeta(layer=LAYER_ENVIRONMENT, version=version),
        res_m=0.1,
        bounds_lo_m=(0.0, 0.0, 0.0),
        bounds_hi_m=(1.0, 1.0, 1.0),
        dims=(10, 10, 10),
        occupied_voxels=1,
        free_voxels=2,
        unknown_voxels=997,
        unknown_fraction=0.997,
        obstacle_count=0,
        obstacle_z_lo_m=0.0,
        obstacle_z_hi_m=0.0,
    )


def decision_v2(snapshot_id: str = "snap_ep_s0000_m0001", *, decision_id: str = "dec_real_0"):
    return ScanDecisionV2(
        schema_version=DECISION_SCHEMA_VERSION,
        decision_id=decision_id,
        based_on=DecisionBasis(snapshot_id=snapshot_id, map_version=1, evidence_version=1),
        reconstruction_assessment=ReconstructionAssessment(),
        action=DecisionActionSpec(kind=DecisionAction.SELECT_VIEW, candidate_id="cand_1"),
        reason="test decision",
        agent_name="test",
    )


class RecorderTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="step_rec_")
        self.root = Path(self._tmp.name)
        self.recorder = StepRecorder(
            self.root, episode_id=EPISODE_ID, run_id=RUN_ID, ids=EpisodeIdSpace(EPISODE_ID, RUN_ID)
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers -------------------------------------------------------
    def read_json(self, relpath: str):
        return json.loads((self.root / relpath).read_text(encoding="utf-8"))

    def step_index(self, step: int = 0) -> dict:
        return self.read_json(f"steps/step_{step:04d}/{schema.STEP_INDEX_FILE}")

    def read_step_npz(self, index: dict, section: str, suffix: str) -> dict[str, np.ndarray]:
        files = index["sections"][section]
        self.assertIsNotNone(files)
        matches = [rel for rel in files if rel.endswith(suffix)]
        self.assertEqual(len(matches), 1, matches)
        rel = matches[0]
        return read_npz_checked(self.root / rel, expect_sha256=files[rel]["sha256"])


# --------------------------------------------------------------------------- #
# full section coverage
# --------------------------------------------------------------------------- #
class FullRecordingTests(RecorderTestBase):
    def test_all_sections_written_and_indexed(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(
            BundleStub(), observation_id="obs_0", frame_id="frm_000012"
        )
        handle.record_robot(robot_sensor_state())
        handle.record_reconstruction(
            map_before=make_map(surface=(1, 2)),
            map_after=make_map(surface=(1, 2, 3), done=(1,)),
            camera_points=np.zeros((3, 3)),
            world_points=np.ones((3, 3)),
            evidence={"map_version": 1},
            observation_quality={"valid": True, "reason": None},
            map_version_before=0,
            map_version_after=1,
        )
        handle.record_environment(environment_snapshot(), env_version=1, occupancy=make_map())
        handle.record_quality({"sensor": {"available": True}}, evidence_version=1)
        handle.record_multires({"available": True, "coarse_surface_cells": 3})
        handle.record_decision_attempt(decision_v2(), snapshot_id="snap_ep_s0000_m0001")
        handle.record_motion(plan={"pose": 1}, execution={"execution_status": "OK"})
        index = handle.finalize(status="ok", termination={"code": "STOP_BUDGET"}, notes=["smoke"])

        self.assertEqual(index["schema_version"], schema.STEP_RECORD_SCHEMA_VERSION)
        self.assertEqual(index["recorder_version"], STEP_RECORDER_VERSION)
        self.assertEqual(index["episode_id"], EPISODE_ID)
        self.assertEqual(index["run_id"], RUN_ID)
        self.assertEqual(index["step"], 0)
        self.assertEqual(set(index["sections"]), set(schema.SECTION_KEYS))
        for section in schema.SECTION_KEYS:
            self.assertIsNotNone(index["sections"][section], section)
        self.assertFalse([e for e in index["unavailable"] if e["item"] == "section"])

        expected = [
            schema.OBSERVATION_NPZ,
            schema.OBSERVATION_JSON,
            schema.ROBOT_JSON,
            schema.MAP_BEFORE_NPZ,
            schema.MAP_AFTER_NPZ,
            schema.MAP_DELTA_NPZ,
            schema.CLOUDS_NPZ,
            schema.RECON_JSON,
            schema.ENV_NPZ,
            schema.ENV_JSON,
            schema.PLAN_JSON,
            schema.EXECUTION_JSON,
        ]
        for name in expected:
            self.assertTrue((self.root / "steps" / "step_0000" / name).is_file(), name)

        # step.json on disk equals what finalize returned
        self.assertEqual(self.read_json("steps/step_0000/step.json"), index)

    def test_index_ids_and_versions_are_populated(self) -> None:
        handle = self.recorder.begin(3)
        handle.record_observation(BundleStub(), observation_id="obs_3", frame_id="frm_000042")
        handle.record_robot(robot_sensor_state(version=7))
        handle.record_reconstruction(
            map_before=make_map(), map_after=make_map(surface=(0,)),
            evidence={"map_version": 4}, map_version_before=3, map_version_after=4,
        )
        handle.record_environment(environment_snapshot(version=9), env_version=9)
        handle.record_decision_attempt(
            decision=decision_v2("snap_ep_s0003_m0004", decision_id="dec_step3"),
            snapshot_id="snap_ep_s0003_m0004",
        )
        handle.record_motion(execution={"execution_status": "OK"})
        index = handle.finalize()

        self.assertEqual(index["ids"]["snapshot"], "snap_ep_s0003_m0004")
        self.assertEqual(index["ids"]["observations"], ["obs_3"])
        self.assertEqual(index["ids"]["decision_ids"], ["dec_step3"])
        self.assertEqual(len(index["ids"]["executions"]), 1)
        self.assertTrue(index["ids"]["executions"][0].startswith("exe_ep_"))
        self.assertEqual(index["ids"]["frame"], "frm_000042")
        self.assertEqual(
            index["versions"], {"map": 4, "env": 9, "state": 7, "evidence": 4}
        )


class SectionIntegrityTests(RecorderTestBase):
    def test_every_section_entry_matches_file_hash_and_size(self) -> None:
        handle = self.recorder.begin(1)
        handle.record_observation(BundleStub(), observation_id="obs", frame_id="frm_000001")
        handle.record_decision_attempt(decision_v2(), snapshot_id="snap_x")
        handle.record_motion(plan={"a": 1}, execution={"b": 2})
        index = handle.finalize()

        checked = 0
        for files in index["sections"].values():
            if not files:
                continue
            for relpath, meta in files.items():
                self.assertFalse(Path(relpath).is_absolute())
                self.assertIn(meta["kind"], ("json", "npz"))
                self.assertEqual(meta["sha256"], sha256_file(self.root / relpath), relpath)
                self.assertEqual(meta["bytes"], (self.root / relpath).stat().st_size, relpath)
                checked += 1
        self.assertGreaterEqual(checked, 6)
        self.assertEqual(index["file_count"], checked)

    def test_hash_tampering_is_detectable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_robot(observation=BundleStub())
        index = handle.finalize()
        rel = schema.ROBOT_JSON
        path = self.root / "steps" / "step_0000" / rel
        recorded = index["sections"]["robot"][f"steps/step_0000/{rel}"]["sha256"]
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        self.assertNotEqual(sha256_file(path), recorded)

    def test_missing_sections_are_null_and_listed_unavailable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(BundleStub(), observation_id="obs", frame_id="frm_000001")
        index = handle.finalize()

        self.assertIsNotNone(index["sections"]["observation"])
        for section in ("robot", "reconstruction", "environment", "decisions", "motion"):
            self.assertIsNone(index["sections"][section], section)
            self.assertTrue(
                any(
                    entry["section"] == section and entry["item"] == "section"
                    for entry in index["unavailable"]
                ),
                section,
            )
        self.assertEqual(index["file_count"], 2)

    def test_unavailable_entries_have_exact_shape(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(BundleStub(sensor=SensorStub(target_mask=False)),
                                  observation_id="obs", frame_id="frm_000001")
        index = handle.finalize()
        self.assertTrue(index["unavailable"])
        for entry in index["unavailable"]:
            self.assertEqual(set(entry), {"section", "item", "reason"})
            self.assertTrue(entry["section"])
            self.assertTrue(entry["item"])
            self.assertTrue(entry["reason"])


# --------------------------------------------------------------------------- #
# observation
# --------------------------------------------------------------------------- #
class ObservationTests(RecorderTestBase):
    def test_npz_payload_roundtrip_is_compressed(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(BundleStub(), observation_id="obs_0", frame_id="frm_000012")
        index = handle.finalize()
        data = self.read_step_npz(index, "observation", "observation.npz")

        self.assertEqual(sorted(data), sorted(
            ["depth", "intrinsics", "pose_actual", "pose_mapping", "pose_planned", "rgb", "target_mask"]
        ))
        np.testing.assert_array_equal(data["rgb"], BundleStub().sensor.rgb)
        np.testing.assert_array_equal(data["depth"], BundleStub().sensor.depth)
        np.testing.assert_array_equal(data["intrinsics"], np.array([120.0, 121.0, 4.5, 3.5, 10.0, 8.0]))
        np.testing.assert_allclose(data["pose_mapping"], np.eye(4))

        rel = [k for k in index["sections"]["observation"] if k.endswith("observation.npz")][0]
        with zipfile.ZipFile(self.root / rel) as archive:
            self.assertTrue(all(i.compress_type == zipfile.ZIP_DEFLATED for i in archive.infolist()))

    def test_observation_json_carries_validity_quality_and_ids(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(
            BundleStub(), observation_id="obs_0", frame_id="frm_000012",
            raw={"frame_age_steps": 2},
        )
        index = handle.finalize()
        doc = self.read_json("steps/step_0000/sensor/observation.json")

        self.assertEqual(doc["observation_id"], "obs_0")
        self.assertEqual(doc["frame_id"], "frm_000012")
        self.assertEqual(doc["step"], 0)
        self.assertEqual(doc["episode_id"], EPISODE_ID)
        self.assertTrue(doc["valid"])
        self.assertEqual(doc["quality"], {"ok": True})
        self.assertEqual(doc["frame_age_steps"], 2)
        self.assertEqual(doc["simulation_frame_id"], 12)
        self.assertEqual(doc["target_mask_source"], "oracle_semantic")
        self.assertEqual(doc["intrinsics"], {"fx": 120.0, "fy": 121.0, "cx": 4.5, "cy": 3.5,
                                             "width": 10.0, "height": 8.0})
        self.assertEqual(doc["poses_recorded"], ["actual", "mapping", "planned"])
        self.assertEqual(doc["accumulated_target_points"], 7)
        self.assertEqual(doc["raw"], {"frame_age_steps": 2})
        # the oracle pose is dropped, not recorded
        np.testing.assert_allclose(
            self.read_step_npz(index, "observation", "observation.npz")["pose_mapping"], np.eye(4)
        )

    def test_missing_target_mask_and_frame_age_go_to_unavailable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(
            BundleStub(sensor=SensorStub(target_mask=False)),
            observation_id="obs", frame_id="frm_000001",
        )
        index = handle.finalize()
        data = self.read_step_npz(index, "observation", "observation.npz")
        self.assertNotIn("target_mask", data)
        items = {(e["section"], e["item"]) for e in index["unavailable"]}
        self.assertIn(("observation", "target_mask"), items)
        self.assertIn(("observation", "frame_age_steps"), items)
        doc = self.read_json("steps/step_0000/sensor/observation.json")
        self.assertIsNone(doc["frame_age_steps"])

    def test_observation_without_sensor_only_records_unavailable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(None, observation_id="obs", frame_id="frm_000001")
        index = handle.finalize()
        self.assertIsNone(index["sections"]["observation"])
        self.assertIn("obs", index["ids"]["observations"])
        items = {(e["section"], e["item"]) for e in index["unavailable"]}
        self.assertIn(("observation", "sensor_frame"), items)

    def test_duplicate_observation_id_is_rejected(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(BundleStub(), observation_id="obs", frame_id="frm_000001")
        with self.assertRaises(ValueError):
            handle.record_observation(BundleStub(), observation_id="obs", frame_id="frm_000002")


# --------------------------------------------------------------------------- #
# robot
# --------------------------------------------------------------------------- #
class RobotTests(RecorderTestBase):
    def test_robot_json_from_sensor_state_marks_velocity_unavailable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_robot(robot_sensor_state(version=5))
        index = handle.finalize()
        doc = self.read_json("steps/step_0000/robot/robot.json")

        for key in ("base", "arm", "camera", "transforms", "commanded", "velocity",
                    "execution", "consistency", "unavailable"):
            self.assertIn(key, doc)
        self.assertEqual(doc["source"], "robot_sensor_state")
        self.assertIsNone(doc["velocity"]["base_linear_mps"])
        self.assertIsNone(doc["velocity"]["base_angular_radps"])
        self.assertIsNone(doc["velocity"]["joint_radps"])
        self.assertIsNone(doc["pose_uncertainty_m"])
        self.assertEqual(doc["execution"]["status"], "OK")
        for item in ("base_velocity_mps", "base_angular_velocity_radps", "joint_velocities_radps",
                     "ee_pose_world", "commanded_camera_pose", "pose_uncertainty_m"):
            self.assertIn(item, doc["unavailable"])
        self.assertEqual(index["versions"]["state"], 5)
        # numbers are JSON-native, never numpy reprs
        self.assertAlmostEqual(doc["base"]["position_m"][0], 0.1)

    def test_robot_json_from_observation_bundle_checks_consistency(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_robot(observation=BundleStub())
        handle.finalize()
        doc = self.read_json("steps/step_0000/robot/robot.json")

        self.assertEqual(doc["source"], "observation_bundle")
        self.assertTrue(doc["consistency"]["ok"])
        self.assertLess(doc["consistency"]["camera_pose_vs_sensor_actual_max_abs_delta_m"], 1e-12)
        self.assertEqual(doc["arm"]["joint_positions_rad"], [0.1, 0.2, 0.3])
        self.assertAlmostEqual(doc["camera"]["depth_valid_ratio"], 70.0 / 80.0)
        self.assertIn("base_velocity_mps", doc["unavailable"])

    def test_robot_without_source_is_recorded_as_unavailable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_robot()
        index = handle.finalize()
        self.assertIsNone(index["sections"]["robot"])
        items = {(e["section"], e["item"]) for e in index["unavailable"]}
        self.assertIn(("robot", "state"), items)


# --------------------------------------------------------------------------- #
# reconstruction / environment
# --------------------------------------------------------------------------- #
class ReconstructionTests(RecorderTestBase):
    def test_maps_and_delta_roundtrip(self) -> None:
        before = make_map(surface=(1, 2), done=(1,))
        after = make_map(surface=(1, 2, 3), done=(1, 3))
        handle = self.recorder.begin(0)
        handle.record_reconstruction(
            map_before=before, map_after=after,
            camera_points=np.arange(9.0).reshape(3, 3),
            world_points=np.arange(6.0).reshape(2, 3),
            map_version_before=2, map_version_after=3,
        )
        index = handle.finalize()

        map_before = self.read_step_npz(index, "reconstruction", "map_before.npz")
        map_after = self.read_step_npz(index, "reconstruction", "map_after.npz")
        np.testing.assert_array_equal(map_before["state"], before["state"])
        np.testing.assert_array_equal(map_before["dirs"], before["dirs"].astype(np.uint32))
        np.testing.assert_array_equal(map_before["done"], before["done"])
        np.testing.assert_allclose(map_before["lo_m"], before["lo"])
        np.testing.assert_array_equal(map_before["dims"], before["dims"].astype(np.int32))
        self.assertAlmostEqual(float(map_before["res_m"][0]), 0.1)
        np.testing.assert_array_equal(map_after["state"], after["state"])

        delta = self.read_step_npz(index, "reconstruction", "delta.npz")
        np.testing.assert_array_equal(delta["changed_index"], np.array([3]))
        np.testing.assert_array_equal(delta["state_after"], np.array([2], dtype=np.uint8))
        np.testing.assert_array_equal(delta["done_after"], np.array([1], dtype=np.uint8))
        self.assertEqual(int(delta["map_version_after"][0]), 3)

        clouds = self.read_step_npz(index, "reconstruction", "clouds.npz")
        np.testing.assert_array_equal(clouds["camera_points"], np.arange(9.0).reshape(3, 3))

        doc = self.read_json("steps/step_0000/reconstruction/reconstruction.json")
        self.assertEqual(doc["map_version_before"], 2)
        self.assertEqual(doc["map_version_after"], 3)
        self.assertEqual(doc["delta"]["n_changed"], 1)
        self.assertEqual(doc["delta"]["source"], "computed_from_maps")
        self.assertEqual(doc["clouds"]["n_camera_points"], 3)
        self.assertEqual(doc["clouds"]["n_world_points"], 2)
        # content hashes are the map-chain authority (file bytes are deterministic)
        self.assertNotEqual(doc["map_before"]["content_sha256"], doc["map_after"]["content_sha256"])
        self.assertEqual(index["versions"]["map"], 3)

    def test_delta_from_map_store_is_optional_and_degrades_gracefully(self) -> None:
        class BrokenStore:
            def load_target(self, version):
                raise KeyError(version)

        recorder = StepRecorder(
            self.root / "with_store", episode_id=EPISODE_ID, run_id=RUN_ID, map_store=BrokenStore()
        )
        handle = recorder.begin(0)
        result = handle.record_reconstruction(map_version_before=0, map_version_after=1)
        self.assertIsNone(result["delta"])
        index = handle.finalize()
        items = {(e["section"], e["item"]) for e in index["unavailable"]}
        self.assertIn(("reconstruction", "delta"), items)
        self.assertEqual(index["versions"]["map"], 1)

    def test_versions_only_records_no_map_files(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_reconstruction(map_version_before=4, map_version_after=5)
        index = handle.finalize()
        files = index["sections"]["reconstruction"]
        self.assertEqual(list(files), ["steps/step_0000/reconstruction/reconstruction.json"])
        items = {(e["section"], e["item"]) for e in index["unavailable"]}
        self.assertIn(("reconstruction", "map_before"), items)
        self.assertIn(("reconstruction", "map_after"), items)
        self.assertEqual(index["versions"]["map"], 5)

    def test_map_npz_bytes_are_deterministic(self) -> None:
        payload = make_map(surface=(0, 4), done=(0,))
        first = StepRecorder(self.root / "a", episode_id=EPISODE_ID, run_id=RUN_ID).begin(0)
        first.record_reconstruction(map_before=payload, map_version_before=0)
        first_index = first.finalize()
        second = StepRecorder(self.root / "b", episode_id=EPISODE_ID, run_id=RUN_ID).begin(0)
        second.record_reconstruction(map_before=make_map(surface=(0, 4), done=(0,)), map_version_before=0)
        second_index = second.finalize()

        rel = "steps/step_0000/reconstruction/map_before.npz"
        self.assertEqual(
            first_index["sections"]["reconstruction"][rel]["sha256"],
            second_index["sections"]["reconstruction"][rel]["sha256"],
        )

    def test_environment_snapshot_and_occupancy(self) -> None:
        occupancy = make_map(dims=(4, 4, 2))
        handle = self.recorder.begin(0)
        handle.record_environment(environment_snapshot(version=6), env_version=6, occupancy=occupancy)
        index = handle.finalize()
        doc = self.read_json("steps/step_0000/environment/environment.json")
        self.assertEqual(doc["env_version"], 6)
        self.assertEqual(doc["snapshot_version"], 6)
        self.assertTrue(doc["version_match"])
        self.assertEqual(doc["snapshot"]["meta"]["layer"], LAYER_ENVIRONMENT)
        data = self.read_step_npz(index, "environment", "environment.npz")
        np.testing.assert_array_equal(data["state"], occupancy["state"])
        self.assertEqual(int(data["env_version"][0]), 6)
        self.assertEqual(index["versions"]["env"], 6)

    def test_environment_without_data_is_unavailable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_environment(None, env_version=2, occupancy=None)
        index = handle.finalize()
        self.assertIsNone(index["sections"]["environment"])
        self.assertEqual(index["versions"]["env"], 2)
        items = {(e["section"], e["item"]) for e in index["unavailable"]}
        self.assertIn(("environment", "section"), items)


# --------------------------------------------------------------------------- #
# decisions / motion
# --------------------------------------------------------------------------- #
class DecisionTests(RecorderTestBase):
    def test_decision_attempt_files_and_snapshot_anchor(self) -> None:
        handle = self.recorder.begin(0)
        result = handle.record_decision_attempt(
            decision=decision_v2(snapshot_id="snap_0", decision_id="dec_0"),
            snapshot_id="snap_0",
            request={"prompt": "choose"},
            response={"text": "cand_1"},
            reasoning_config={"budget": 512},
            tool_calls=[{"name": "get_map_summary"}],
            validation={"ok": True, "issues": []},
            candidates=[{"candidate_id": "cand_1"}],
        )
        index = handle.finalize()

        base = "steps/step_0000/decisions/attempt_00"
        for name in ("decision", "request", "response", "candidates", "tools", "validation"):
            self.assertTrue((self.root / base / f"{name}.json").is_file(), name)
        self.assertEqual(result["attempt_index"], 0)
        self.assertFalse(result["rejected"])
        self.assertEqual(index["ids"]["snapshot"], "snap_0")
        self.assertEqual(index["ids"]["decision_ids"], ["dec_0"])

        decision = self.read_json(f"{base}/decision.json")
        self.assertEqual(decision["based_on"]["snapshot_id"], "snap_0")
        self.assertEqual(decision["based_on"]["map_version"], 1)
        self.assertEqual(decision["decision_id"], "dec_0")
        self.assertEqual(decision["attempt_index"], 0)
        self.assertFalse(decision["fallback"])
        tools = self.read_json(f"{base}/tools.json")
        self.assertEqual(tools["count"], 1)
        self.assertEqual(tools["reasoning_config"], {"budget": 512})
        response = self.read_json(f"{base}/response.json")
        self.assertEqual(response["reasoning_config"], {"budget": 512})

    def test_decision_without_based_on_is_anchored_to_snapshot(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_decision_attempt(
            decision={"action": {"type": "STOP_COMPLETE"}}, snapshot_id="snap_anchor"
        )
        handle.finalize()
        decision = self.read_json("steps/step_0000/decisions/attempt_00/decision.json")
        self.assertEqual(decision["based_on"]["snapshot_id"], "snap_anchor")
        self.assertTrue(decision["decision_id"].startswith("dec_ep_"))

    def test_rejected_attempt_requires_validation_and_reason(self) -> None:
        handle = self.recorder.begin(0)
        with self.assertRaises(ValueError):
            handle.record_decision_attempt(
                decision={"a": 1}, snapshot_id="snap", validation={"ok": False}
            )
        with self.assertRaises(ValueError):
            handle.record_decision_attempt(
                decision={"a": 1}, snapshot_id="snap", rejected_reason="stale snapshot"
            )
        with self.assertRaises(ValueError):
            handle.record_decision_attempt(
                decision={"a": 1}, snapshot_id="snap",
                validation={"ok": True}, rejected_reason="contradiction",
            )
        with self.assertRaises(ValueError):
            handle.record_decision_attempt(
                decision={"a": 1}, snapshot_id="snap", validation={"issues": []}
            )
        # nothing was written by the failed calls
        self.assertFalse((self.root / "steps/step_0000/decisions/attempt_00").exists())

        result = handle.record_decision_attempt(
            decision={"a": 1}, snapshot_id="snap",
            validation={"ok": False, "issues": [{"code": "stale_map"}]},
            rejected_reason="stale snapshot", attempt_index=2,
        )
        index = handle.finalize()
        self.assertTrue(result["rejected"])
        validation = self.read_json("steps/step_0000/decisions/attempt_02/validation.json")
        self.assertFalse(validation["ok"])
        decision = self.read_json("steps/step_0000/decisions/attempt_02/decision.json")
        self.assertEqual(decision["rejected_reason"], "stale snapshot")
        self.assertFalse(
            [e for e in index["unavailable"] if e["section"] == "decisions"]
        )

    def test_two_attempts_in_one_step_do_not_overwrite(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_decision_attempt(
            decision=decision_v2("snap_0", decision_id="dec_first"), snapshot_id="snap_0",
            response={"text": "first"}, validation={"ok": True},
        )
        handle.record_decision_attempt(
            decision=decision_v2("snap_0", decision_id="dec_second"), snapshot_id="snap_0",
            response={"text": "second"}, validation={"ok": False}, rejected_reason="bad view",
        )
        index = handle.finalize()

        first = self.read_json("steps/step_0000/decisions/attempt_00/response.json")
        second = self.read_json("steps/step_0000/decisions/attempt_01/response.json")
        self.assertEqual(first["text"], "first")
        self.assertEqual(second["text"], "second")
        self.assertEqual(index["ids"]["decision_ids"], ["dec_first", "dec_second"])
        self.assertEqual(len(index["sections"]["decisions"]), 8)  # 4 files per attempt

    def test_reusing_an_attempt_index_is_rejected(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_decision_attempt(decision={"a": 1}, snapshot_id="snap", attempt_index=0)
        with self.assertRaises(ValueError):
            handle.record_decision_attempt(decision={"a": 2}, snapshot_id="snap", attempt_index=0)

    def test_motion_execution_links_the_single_decision(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_decision_attempt(
            decision={"decision_id": "dec_only"}, snapshot_id="snap"
        )
        result = handle.record_motion(
            plan={"target": [0, 0, 1]}, execution={"execution_status": "OK"}, ik={"ok": True}
        )
        index = handle.finalize()
        execution = self.read_json("steps/step_0000/motion/execution.json")
        self.assertEqual(execution["decision_id"], "dec_only")
        self.assertEqual(execution["decision_id_origin"], "single_decision_in_step")
        self.assertEqual(execution["execution_id"], result["execution_id"])
        self.assertEqual(index["ids"]["executions"], [result["execution_id"]])
        plan = self.read_json("steps/step_0000/motion/plan.json")
        self.assertIn("recovery", plan["unavailable"])
        self.assertEqual(plan["ik"], {"ok": True})

    def test_motion_without_data_is_unavailable(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_motion()
        index = handle.finalize()
        self.assertIsNone(index["sections"]["motion"])
        items = {(e["section"], e["item"]) for e in index["unavailable"]}
        self.assertIn(("motion", "plan"), items)
        self.assertIn(("motion", "execution"), items)


# --------------------------------------------------------------------------- #
# GT isolation
# --------------------------------------------------------------------------- #
class GroundTruthIsolationTests(RecorderTestBase):
    def test_ground_truth_keys_are_rejected_everywhere(self) -> None:
        cases = [
            {"ground_truth_pose": np.eye(4)},
            {"nested": {"gt_camera_pose": [0, 0, 0]}},
            {"gt": 1},
            {"a": [{"ground_truth": {"x": 1}}]},
        ]
        for number, payload in enumerate(cases):
            handle = self.recorder.begin(number)
            with self.assertRaises(ValueError):
                handle.record_decision_attempt(decision=payload, snapshot_id="snap")
            self.assertFalse(
                (self.root / f"steps/step_{number:04d}/decisions/attempt_00").exists()
            )

    def test_gt_keys_rejected_in_request_response_and_raw(self) -> None:
        handle = self.recorder.begin(0)
        with self.assertRaises(ValueError):
            handle.record_decision_attempt(
                decision={"a": 1}, snapshot_id="snap", request={"gt_intrinsics": {}}
            )
        with self.assertRaises(ValueError):
            handle.record_decision_attempt(
                decision={"a": 1}, snapshot_id="snap", response={"text": "x", "gt_box": []}
            )
        with self.assertRaises(ValueError):
            handle.record_observation(
                BundleStub(), observation_id="o", frame_id="f",
                raw={"frame": {"ground_truth_pose": np.eye(4)}},
            )
        with self.assertRaises(ValueError):
            handle.record_motion(plan={"gt_target": [0, 0, 0]})
        with self.assertRaises(ValueError):
            assert_no_ground_truth({"outer": {"GT_pose": 1}}, where="probe")

    def test_no_ground_truth_token_reaches_disk(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_observation(BundleStub(), observation_id="obs", frame_id="frm_000012")
        handle.record_robot(robot_sensor_state())
        handle.record_decision_attempt(decision_v2(), snapshot_id="snap_0")
        handle.record_motion(plan={"a": 1}, execution={"b": 2})
        handle.finalize()
        for path in self.root.rglob("*.json"):
            text = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("ground_truth", text, path)
            self.assertNotIn("gt_", text, path)

    def test_sensor_oracle_pose_is_never_read(self) -> None:
        class ExplodingPoses(_Poses):
            @property
            def ground_truth(self):  # pragma: no cover - must not be touched
                raise AssertionError("the recorder read the oracle pose")

        sensor = SensorStub()
        sensor.poses = ExplodingPoses()
        handle = self.recorder.begin(0)
        handle.record_observation(BundleStub(sensor=sensor), observation_id="obs", frame_id="frm_000012")
        handle.finalize()


# --------------------------------------------------------------------------- #
# paths / lifecycle / reporting
# --------------------------------------------------------------------------- #
class PathAndLifecycleTests(RecorderTestBase):
    def test_all_recorded_paths_are_relative_posix(self) -> None:
        handle = self.recorder.begin(2)
        handle.record_observation(BundleStub(), observation_id="obs", frame_id="frm_000012")
        handle.record_decision_attempt(decision_v2(), snapshot_id="snap")
        handle.record_motion(execution={"execution_status": "OK"})
        index = handle.finalize()

        raw = (self.root / "steps/step_0002/step.json").read_text(encoding="utf-8")
        absolute = str(self.root.resolve()).replace("\\", "/")
        self.assertNotIn(absolute, raw)
        self.assertNotIn("\\", raw)
        for files in index["sections"].values():
            for relpath in files or {}:
                self.assertTrue(relpath.startswith("steps/step_0002/"), relpath)
                self.assertNotIn("\\", relpath)
                self.assertNotIn(":", relpath)

    def test_custom_ids_are_honoured(self) -> None:
        ids = EpisodeIdSpace("ep_custom", "run_custom")
        recorder = StepRecorder(self.root / "custom", episode_id="ep_custom", run_id="run_custom", ids=ids)
        handle = recorder.begin(7)
        handle.record_decision_attempt(decision={"a": 1}, snapshot_id="snap")
        index = handle.finalize()
        self.assertEqual(index["step"], 7)
        self.assertTrue(index["sections"]["decisions"])
        minted = index["ids"]["decision_ids"]
        self.assertEqual(len(minted), 1)
        self.assertTrue(minted[0].startswith("dec_"), minted)
        self.assertTrue(minted[0].endswith("s0007_a00"), minted)
        # the same id canvas refuses a second decision at that slot
        with self.assertRaises(ValueError):
            ids.decision_id(7, 0)

    def test_mismatched_episode_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StepRecorder(
                self.root, episode_id="ep_a", run_id=RUN_ID,
                ids=EpisodeIdSpace("ep_b", RUN_ID),
            )

    def test_finalize_twice_and_writes_after_finalize_are_rejected(self) -> None:
        handle = self.recorder.begin(0)
        handle.record_robot(robot_sensor_state())
        handle.finalize()
        with self.assertRaises(RuntimeError):
            handle.finalize()
        with self.assertRaises(RuntimeError):
            handle.record_robot(robot_sensor_state())
        with self.assertRaises(RuntimeError):
            self.recorder.begin(0)

    def test_uncompressed_npz_is_still_readable(self) -> None:
        recorder = StepRecorder(
            self.root / "stored", episode_id=EPISODE_ID, run_id=RUN_ID, compress=False
        )
        handle = recorder.begin(0)
        handle.record_observation(BundleStub(), observation_id="obs", frame_id="frm_000012")
        index = handle.finalize()
        rel = [k for k in index["sections"]["observation"] if k.endswith(".npz")][0]
        with zipfile.ZipFile(self.root / "stored" / rel) as archive:
            self.assertTrue(all(i.compress_type == zipfile.ZIP_STORED for i in archive.infolist()))
        data = read_npz_checked(
            self.root / "stored" / rel,
            expect_sha256=index["sections"]["observation"][rel]["sha256"],
        )
        np.testing.assert_array_equal(data["depth"], BundleStub().sensor.depth)

    def test_handles_are_released_after_finalize(self) -> None:
        handle = self.recorder.begin(0)
        self.assertEqual(self.recorder.handles(), (0,))
        handle.finalize()
        self.assertEqual(self.recorder.handles(), ())
        self.recorder.begin(1)  # the next step is still recordable
        with self.assertRaises(RuntimeError):  # finalized evidence is not overwritten
            self.recorder.begin(0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
