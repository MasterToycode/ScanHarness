"""Tests for :mod:`agent_harness.world.session` (M3-2.2 session persistence).

No Isaac, no simulator, no ground truth: every record is a plain dataclass from
:mod:`agent_harness.world.types` / :mod:`agent_harness.decisions` or a dict
built in-process.  Coverage map (label -> test class):

(a) full write chain + manifest linkage ............ TestFullChain
(b) decision payload: based_on + validation ........ TestDecisionPayload
(c) execution linkage / id fallback ................ TestExecutionLinkage
(d) link_report detects a broken chain ............. TestLinkReport
(e) relative paths only (no drive / absolute) ...... TestRelativePaths
(f) duplicate ids -> overwritten marker ............ TestOverwrite
(g) episode directory isolation .................... TestEpisodeIsolation
(h) naming of world_states / metrics / candidates ... TestNaming
(i) env npz export (fake adapter) / None adapter ... TestEnvironmentExport
(j) manifest atomicity, backup recovery, tmp junk .. TestManifestDurability
(k) empty session .................................. TestEmptySession
(l) step-link upsert ............................... TestStepLinkUpsert
(m) bad path components are rejected ............... TestPathSafety

Run::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest discover -s tests -p "test_m3_2_2_session.py" -t .
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.decisions import (
    DECISION_SCHEMA_VERSION,
    DecisionAction,
    DecisionActionSpec,
    DecisionBasis,
    ReconstructionAssessment,
    ScanDecisionV2,
    ValidationIssue,
    ValidationResult,
)
from agent_harness.motion_backend import ExecutionResult
from agent_harness.world.session import (
    SESSION_SCHEMA_VERSION,
    ScanSession,
    SessionPath,
)
from agent_harness.world.types import (
    WORLD_SCHEMA_VERSION,
    EnvironmentLayerSnapshot,
    LayerMeta,
    RobotSensorState,
    TargetLayerSnapshot,
    WorldState,
)

IDENTITY_4X4 = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[\\/]")


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def make_world_state(step: int = 1, *, episode_id: str = "ep_001", run_id: str = "run_001") -> WorldState:
    target = TargetLayerSnapshot(
        meta=LayerMeta(layer="target_reconstruction", version=step),
        res_m=0.02,
        bounds_lo_m=(0.0, 0.0, 0.0),
        bounds_hi_m=(1.0, 0.5, 0.4),
        dims=(50, 25, 20),
        surface_voxels=100,
        done_voxels=40,
        free_voxels=10,
        frontier_voxels=5,
        est_coverage=0.4,
        pointcloud_ref=f"maps/map_v{step:06d}/points.npz",
        accumulated_points=1234,
        region_count=48,
    )
    environment = EnvironmentLayerSnapshot(
        meta=LayerMeta(layer="global_environment", version=step),
        res_m=0.05,
        bounds_lo_m=(-1.0, -1.0, 0.0),
        bounds_hi_m=(2.0, 2.0, 2.0),
        dims=(60, 60, 40),
        occupied_voxels=10,
        free_voxels=20,
        unknown_voxels=30,
        unknown_fraction=0.5,
        obstacle_count=2,
        obstacle_z_lo_m=0.1,
        obstacle_z_hi_m=1.0,
    )
    robot = RobotSensorState(
        meta=LayerMeta(layer="robot_sensor", version=step),
        base_position_m=(0.0, 0.0, 0.0),
        base_yaw_rad=0.0,
        base_pose_world=IDENTITY_4X4,
        base_velocity_mps=None,
        base_angular_velocity_radps=None,
        joint_positions_rad=(0.0,) * 6,
        joint_velocities_radps=None,
        joint_limit_margin_rad=0.2,
        ee_pose_world=None,
        camera_pose_world_optical=IDENTITY_4X4,
        camera_intrinsics={"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0},
        camera_extrinsics_translation_m=(0.0, 0.0, 0.08),
        camera_timestamp_s=1.5,
        observation_valid=True,
        frame_age_steps=0,
        depth_valid_ratio=0.9,
    )
    return WorldState(
        schema_version=WORLD_SCHEMA_VERSION,
        episode_id=episode_id,
        run_id=run_id,
        decision_step=step,
        map_version=step,
        env_version=step,
        state_version=step,
        evidence_version=step,
        updated_utc="2026-11-17T12:00:00Z",
        target=target,
        environment=environment,
        robot_sensor=robot,
    )


def make_snapshot(snapshot_id: str = "snap_000001", *, map_version: int = 1) -> dict:
    return {
        "metadata": {
            "snapshot_id": snapshot_id,
            "map_version": map_version,
            "evidence_version": 2,
            "episode_id": "ep_001",
        },
        "target_map": {"patches": []},
        "candidate_views": {"candidate_list": []},
        "reconstruction_evidence": {"evidence_index": {}},
    }


def make_decision(
    decision_id: str = "dec_000001",
    *,
    snapshot_id: str = "snap_000001",
    action: DecisionAction = DecisionAction.SELECT_VIEW,
) -> ScanDecisionV2:
    if action is DecisionAction.SELECT_VIEW:
        spec = DecisionActionSpec(kind=action, candidate_id="cand_0001")
    elif action is DecisionAction.STOP_BLOCKED:
        spec = DecisionActionSpec(
            kind=action,
            blocked_reason="every checked candidate was rejected",
            failed_candidate_ids=("cand_0001",),
        )
    else:  # pragma: no cover - fixtures only use the two actions above
        spec = DecisionActionSpec(kind=action)
    return ScanDecisionV2(
        schema_version=DECISION_SCHEMA_VERSION,
        decision_id=decision_id,
        based_on=DecisionBasis(snapshot_id=snapshot_id, map_version=1, evidence_version=2),
        reconstruction_assessment=ReconstructionAssessment(),
        action=spec,
        evidence_refs=("completeness.overall",),
        reason="pick the best checked view",
        agent_name="mock_global_agent",
    )


class FakeEnvironmentAdapter:
    """Duck-typed stand-in for the environment-map adapter (``export_npz(path)``)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def export_npz(self, path: str) -> str:
        self.calls.append(str(path))
        np.savez(path, occupied=np.ones((2, 2, 2), dtype=np.uint8))
        return str(path)


class SessionTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.run_id = "run_001"
        self.episode_id = "ep_001"
        self.session = self._new_session()

    def _new_session(self, *, episode_id: str | None = None, run_id: str | None = None) -> ScanSession:
        return ScanSession(
            self.root,
            episode_id=self.episode_id if episode_id is None else episode_id,
            run_id=self.run_id if run_id is None else run_id,
        )

    def _json_files(self) -> list[Path]:
        return sorted(self.root.rglob("*.json"))


# --------------------------------------------------------------------------- #
# (a) full chain
# --------------------------------------------------------------------------- #
class TestFullChain(SessionTestBase):
    def _write_step_one(self) -> None:
        adapter = FakeEnvironmentAdapter()
        world_state_path = self.session.record_world_state(make_world_state(1))
        snapshot_path = self.session.record_snapshot(make_snapshot("snap_000001", map_version=1))
        decision_path = self.session.record_decision(
            make_decision("dec_000001", snapshot_id="snap_000001"),
            snapshot_id="snap_000001",
            validation=ValidationResult(ok=True, checked=("format", "snapshot_id")),
        )
        execution_path = self.session.record_execution(
            ExecutionResult(plan_id="plan_0001", status="ok", position_error_m=0.004),
            decision_id="dec_000001",
            execution_id="exec_000001",
        )
        candidates_path = self.session.record_candidates(
            [{"candidate_id": "cand_0001", "feasible": True}], step=1, map_version=1
        )
        metrics_path = self.session.record_metrics(1, {"gt_free_coverage": 0.25, "n_valid": np.int64(7)})
        env_path = self.session.record_environment_npz(adapter)
        self.session.append_step_link(
            step=1,
            snapshot_id="snap_000001",
            decision_id="dec_000001",
            execution_id="exec_000001",
            observation_id="obs_000001",
            map_version=1,
            env_version=0,
            status="executed",
        )
        for path in (
            world_state_path,
            snapshot_path,
            decision_path,
            execution_path,
            candidates_path,
            metrics_path,
            env_path,
        ):
            self.assertIsInstance(path, str)
            self.assertTrue((self.root / path).is_file(), f"missing {path}")
        self.assertEqual(len(adapter.calls), 1)

    def _write_step_two(self) -> None:
        self.session.record_world_state(make_world_state(2))
        self.session.record_snapshot(make_snapshot("snap_000002", map_version=2))
        self.session.record_decision(
            make_decision("dec_000002", snapshot_id="snap_000002", action=DecisionAction.STOP_BLOCKED),
            snapshot_id="snap_000002",
        )
        self.session.append_step_link(
            step=2,
            snapshot_id="snap_000002",
            decision_id="dec_000002",
            execution_id=None,
            observation_id=None,
            map_version=2,
            env_version=0,
            status="stop_blocked",
        )

    def test_full_chain_round_trip_and_link_report(self) -> None:
        self._write_step_one()
        self._write_step_two()

        report = self.session.link_report()
        self.assertEqual(
            report,
            {"ok": True, "missing": [], "checked": 5, "steps": 2},
        )
        self.assertEqual(self.session.latest_step(), 2)
        self.assertEqual([link["step"] for link in self.session.iter_step_links()], [1, 2])

        snapshot = self.session.load_snapshot("snap_000001")
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["metadata"]["snapshot_id"], "snap_000001")

        decision = self.session.load_decision("dec_000002")
        self.assertIsNotNone(decision)
        self.assertEqual(decision["action"]["type"], "STOP_BLOCKED")
        self.assertIsNone(decision["validation"])

        execution = self.session.load_execution("exec_000001")
        self.assertIsNotNone(execution)
        self.assertEqual(execution["status"], "ok")
        self.assertEqual(execution["decision_id"], "dec_000001")
        self.assertEqual(execution["execution"]["plan_id"], "plan_0001")

        manifest = self.session.load_manifest()
        self.assertEqual(manifest["schema_version"], SESSION_SCHEMA_VERSION)
        self.assertEqual(manifest["episode_id"], "ep_001")
        self.assertEqual(manifest["run_id"], "run_001")
        self.assertEqual(manifest["latest_step"], 2)
        self.assertEqual(manifest["latest_map_version"], 2)
        self.assertEqual(manifest["latest_env_version"], 0)
        self.assertEqual(
            manifest["counts"],
            {
                "world_states": 2,
                "snapshots": 2,
                "decisions": 2,
                "execution_results": 1,
                "candidates": 1,
                "metrics": 1,
                "environment_npz": 1,
            },
        )
        self.assertEqual(manifest["steps"][0]["snapshot_path"], "scan_session/run_001/ep_001/snapshots/snap_000001.json")
        self.assertEqual(
            manifest["steps"][1]["execution_path"],
            None,
        )
        self.assertEqual(len(self._json_lines()), 2)

    def _json_lines(self) -> list[str]:
        path = self.session.session_dir() / "manifest.jsonl"
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_manifest_links_are_loadable_as_decision_contract(self) -> None:
        self._write_step_one()
        stored = self.session.load_decision("dec_000001")
        # Extra session keys (validation/episode_id/run_id/written_utc) are
        # ignored by the frozen contract parser, so the file stays a decision.
        parsed = ScanDecisionV2.from_dict(stored)
        self.assertEqual(parsed.decision_id, "dec_000001")
        self.assertEqual(parsed.based_on.snapshot_id, "snap_000001")
        self.assertEqual(parsed.action.kind, DecisionAction.SELECT_VIEW)


class TestSnapshotDuckTyping(SessionTestBase):
    """The real (concurrently written) snapshot object is accepted without importing it."""

    def _real_snapshot(self, snapshot_id: str = "snap_001_map0001"):
        from agent_harness.world.snapshot import ScanStateSnapshot

        return ScanStateSnapshot(
            metadata={
                "snapshot_id": snapshot_id,
                "map_version": 1,
                "evidence_version": 2,
            },
            task_state={"mode": "scan"},
            robot_state={},
            sensor_state={},
            target_map={"patches": []},
            environment_map={},
            reconstruction_evidence={
                "evidence_index": {
                    "completeness.overall": {"valid": True, "available": True}
                }
            },
            candidate_views={"candidate_list": [{"candidate_id": "cand_0001", "feasible": True}]},
            agent_history={},
        )

    def test_snapshot_object_round_trips_and_feeds_the_validator(self) -> None:
        snapshot = self._real_snapshot()
        path = self.session.record_snapshot(snapshot)
        self.assertEqual(
            str(path),
            "scan_session/run_001/ep_001/snapshots/snap_001_map0001.json",
        )
        loaded = self.session.load_snapshot("snap_001_map0001")
        self.assertEqual(loaded, snapshot.as_dict())

        # The persisted file must be directly usable as a validation basis.
        from agent_harness.decisions import DecisionValidator

        decision = make_decision("dec_000001", snapshot_id="snap_001_map0001")
        result = DecisionValidator(loaded).validate(decision)
        self.assertTrue(result.ok, [issue.message for issue in result.errors])
        self.assertIn("snapshot_id", result.checked)


# --------------------------------------------------------------------------- #
# (b) decision payload
# --------------------------------------------------------------------------- #
class TestDecisionPayload(SessionTestBase):
    def test_validation_and_based_on_are_persisted(self) -> None:
        validation = ValidationResult(
            ok=False,
            issues=(ValidationIssue("stale_decision", "map version moved on"),),
            fallbacks=("request_regeneration", "fallback_mock"),
            checked=("format", "versions"),
        )
        path = self.session.record_decision(
            make_decision("dec_000009", snapshot_id="snap_000009"),
            snapshot_id="snap_000009",
            validation=validation,
        )
        payload = json.loads((self.root / path).read_text(encoding="utf-8"))
        self.assertEqual(payload["based_on"]["snapshot_id"], "snap_000009")
        self.assertEqual(payload["based_on"]["map_version"], 1)
        self.assertEqual(payload["validation"]["ok"], False)
        self.assertEqual(payload["validation"]["issues"][0]["code"], "stale_decision")
        self.assertEqual(payload["validation"]["fallbacks"], ["request_regeneration", "fallback_mock"])
        self.assertEqual(payload["episode_id"], "ep_001")
        self.assertEqual(payload["run_id"], "run_001")
        self.assertIsInstance(payload["written_utc"], str)

    def test_snapshot_mismatch_is_visible_not_silent(self) -> None:
        path = self.session.record_decision(
            make_decision("dec_000010", snapshot_id="snap_original"),
            snapshot_id="snap_linked",
        )
        payload = json.loads((self.root / path).read_text(encoding="utf-8"))
        self.assertEqual(payload["based_on"]["snapshot_id"], "snap_linked")
        self.assertEqual(payload["declared_snapshot_id"], "snap_original")
        self.assertIsNone(payload["validation"])

    def test_snapshot_id_is_required(self) -> None:
        with self.assertRaises(ValueError):
            self.session.record_decision(make_decision(), snapshot_id="")
        # A partial mapping is accepted; the session fills in the linkage it owns.
        path = self.session.record_decision({"decision_id": "dec_x"}, snapshot_id="snap_x")
        payload = json.loads((self.root / path).read_text(encoding="utf-8"))
        self.assertEqual(payload["based_on"]["snapshot_id"], "snap_x")
        self.assertIsNone(payload["based_on"]["map_version"])


# --------------------------------------------------------------------------- #
# (c) execution linkage
# --------------------------------------------------------------------------- #
class TestExecutionLinkage(SessionTestBase):
    def test_motion_result_falls_back_to_plan_id(self) -> None:
        path = self.session.record_execution(
            ExecutionResult(plan_id="plan_0007", status="failed", detail={"reason": "ik_failed"}),
            decision_id="dec_000001",
        )
        self.assertEqual(str(path), "scan_session/run_001/ep_001/execution_results/plan_0007.json")
        payload = self.session.load_execution("plan_0007")
        self.assertEqual(payload["execution_id"], "plan_0007")
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["decision_id"], "dec_000001")
        self.assertEqual(payload["execution"]["detail"], {"reason": "ik_failed"})

    def test_explicit_execution_id_wins(self) -> None:
        path = self.session.record_execution(
            ExecutionResult(plan_id="plan_0007", status="ok"),
            decision_id="dec_000001",
            execution_id="exec_000042",
        )
        self.assertEqual(str(path), "scan_session/run_001/ep_001/execution_results/exec_000042.json")
        self.assertIsNone(self.session.load_execution("plan_0007"))

    def test_decision_id_is_required(self) -> None:
        with self.assertRaises(ValueError):
            self.session.record_execution(ExecutionResult(plan_id="p", status="ok"), decision_id="")

    def test_unknown_execution_loads_none(self) -> None:
        self.assertIsNone(self.session.load_execution("exec_9999"))
        self.assertIsNone(self.session.load_snapshot("snap_9999"))
        self.assertIsNone(self.session.load_decision("dec_9999"))


# --------------------------------------------------------------------------- #
# (d) link report
# --------------------------------------------------------------------------- #
class TestLinkReport(SessionTestBase):
    def _two_linked_steps(self) -> None:
        for step in (1, 2):
            snapshot_id = f"snap_{step:06d}"
            decision_id = f"dec_{step:06d}"
            execution_id = f"exec_{step:06d}"
            self.session.record_snapshot(make_snapshot(snapshot_id, map_version=step))
            self.session.record_decision(make_decision(decision_id, snapshot_id=snapshot_id), snapshot_id=snapshot_id)
            self.session.record_execution(
                ExecutionResult(plan_id=f"plan_{step:04d}", status="ok"),
                decision_id=decision_id,
                execution_id=execution_id,
            )
            self.session.append_step_link(
                step=step,
                snapshot_id=snapshot_id,
                decision_id=decision_id,
                execution_id=execution_id,
                observation_id=None,
                map_version=step,
                env_version=None,
                status="executed",
            )

    def test_missing_decision_file_is_reported_with_step_and_path(self) -> None:
        self._two_linked_steps()
        (self.session.session_dir() / "decisions" / "dec_000002.json").unlink()

        report = self.session.link_report()
        self.assertFalse(report["ok"])
        self.assertEqual(report["steps"], 2)
        self.assertEqual(report["checked"], 6)
        self.assertEqual(len(report["missing"]), 1)
        entry = report["missing"][0]
        self.assertEqual(entry["kind"], "decision")
        self.assertEqual(entry["step"], 2)
        self.assertEqual(entry["id"], "dec_000002")
        self.assertEqual(entry["reason"], "missing_file")
        self.assertEqual(entry["path"], "scan_session/run_001/ep_001/decisions/dec_000002.json")

    def test_missing_snapshot_and_execution_are_both_reported(self) -> None:
        self._two_linked_steps()
        (self.session.session_dir() / "snapshots" / "snap_000001.json").unlink()
        (self.session.session_dir() / "execution_results" / "exec_000002.json").unlink()

        report = self.session.link_report()
        self.assertFalse(report["ok"])
        kinds = {(entry["step"], entry["kind"]) for entry in report["missing"]}
        self.assertEqual(kinds, {(1, "snapshot"), (2, "execution")})

    def test_stop_step_without_execution_is_not_a_defect(self) -> None:
        self.session.record_snapshot(make_snapshot("snap_000001"))
        self.session.record_decision(make_decision("dec_000001"), snapshot_id="snap_000001")
        self.session.append_step_link(
            step=1,
            snapshot_id="snap_000001",
            decision_id="dec_000001",
            execution_id=None,
            observation_id=None,
            map_version=1,
            env_version=None,
            status="stop_complete",
        )
        report = self.session.link_report()
        self.assertTrue(report["ok"])
        self.assertEqual(report["checked"], 2)


# --------------------------------------------------------------------------- #
# (e) relative paths only
# --------------------------------------------------------------------------- #
class TestRelativePaths(SessionTestBase):
    def _populate(self) -> None:
        self.session.record_world_state(make_world_state(1))
        self.session.record_snapshot(make_snapshot("snap_000001"))
        self.session.record_decision(
            make_decision("dec_000001"),
            snapshot_id="snap_000001",
            validation=ValidationResult(ok=True, checked=("format",)),
        )
        self.session.record_execution(
            ExecutionResult(plan_id="plan_0001", status="ok"),
            decision_id="dec_000001",
            execution_id="exec_000001",
        )
        self.session.record_candidates([{"candidate_id": "c1"}], step=1, map_version=1)
        self.session.record_metrics(1, {"free_voxels": 3})
        self.session.record_environment_npz(FakeEnvironmentAdapter())
        self.session.append_step_link(
            step=1,
            snapshot_id="snap_000001",
            decision_id="dec_000001",
            execution_id="exec_000001",
            observation_id="obs_000001",
            map_version=1,
            env_version=0,
            status="executed",
        )

    def test_no_absolute_path_text_in_any_json(self) -> None:
        self._populate()
        texts = {path: path.read_text(encoding="utf-8") for path in self._json_files()}
        jsonl = (self.session.session_dir() / "manifest.jsonl").read_text(encoding="utf-8")
        texts[self.session.session_dir() / "manifest.jsonl"] = jsonl
        self.assertGreaterEqual(len(texts), 8)

        anchor = Path(self.root.anchor).as_posix()  # e.g. "C:/"
        for path, text in texts.items():
            with self.subTest(path=str(path)):
                self.assertNotIn(anchor, text.replace("\\", "/"))
                self.assertNotIn(":/", text)
                self.assertNotIn(str(self.root), text)
                for value in _iter_strings(json.loads(text) if path.suffix == ".json" else [json.loads(text)]):
                    self.assertFalse(ABSOLUTE_PATH.match(value), f"absolute path leaked: {value!r}")
                    self.assertFalse(value.startswith("/"), f"absolute path leaked: {value!r}")

    def test_returned_paths_are_root_relative(self) -> None:
        path = self.session.record_snapshot(make_snapshot("snap_000001"))
        self.assertEqual(str(path), "scan_session/run_001/ep_001/snapshots/snap_000001.json")
        self.assertFalse(Path(str(path)).is_absolute())
        self.assertFalse(ABSOLUTE_PATH.match(str(path)))
        self.assertEqual(path.as_dict(), {"path": str(path), "overwritten": False})

    def test_manifest_layout_is_relative(self) -> None:
        manifest = self.session.manifest()
        self.assertEqual(manifest["layout"], "scan_session/run_001/ep_001")


def _iter_strings(payload) -> list[str]:
    found: list[str] = []
    stack = [payload]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            found.append(node)
        elif isinstance(node, dict):
            for key, value in node.items():
                found.append(str(key))
                stack.append(value)
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
    return found


# --------------------------------------------------------------------------- #
# (f) overwrite marker
# --------------------------------------------------------------------------- #
class TestOverwrite(SessionTestBase):
    def test_snapshot_rewrite_marks_overwritten_and_keeps_one_file(self) -> None:
        first = self.session.record_snapshot(make_snapshot("snap_000001", map_version=1))
        self.assertIsInstance(first, SessionPath)
        self.assertFalse(first.overwritten)
        second = self.session.record_snapshot(make_snapshot("snap_000001", map_version=2))
        self.assertTrue(second.overwritten)
        self.assertEqual(first, second)
        self.assertEqual(len(list((self.session.session_dir() / "snapshots").glob("*.json"))), 1)
        self.assertEqual(self.session.load_snapshot("snap_000001")["metadata"]["map_version"], 2)

    def test_world_state_rewrite_marks_overwritten(self) -> None:
        first = self.session.record_world_state(make_world_state(3))
        self.assertFalse(first.overwritten)
        second = self.session.record_world_state(make_world_state(3))
        self.assertTrue(second.overwritten)
        self.assertEqual(str(first), str(second))
        self.assertEqual(len(list((self.session.session_dir() / "world_states").glob("*.json"))), 1)

    def test_decision_and_execution_rewrite_flags(self) -> None:
        self.assertFalse(
            self.session.record_decision(make_decision("dec_000001"), snapshot_id="snap_000001").overwritten
        )
        self.assertTrue(
            self.session.record_decision(make_decision("dec_000001"), snapshot_id="snap_000001").overwritten
        )
        self.assertFalse(
            self.session.record_execution(
                ExecutionResult(plan_id="plan_0001", status="ok"),
                decision_id="dec_000001",
                execution_id="exec_000001",
            ).overwritten
        )
        self.assertTrue(
            self.session.record_execution(
                ExecutionResult(plan_id="plan_0001", status="failed"),
                decision_id="dec_000001",
                execution_id="exec_000001",
            ).overwritten
        )
        self.assertEqual(self.session.load_execution("exec_000001")["status"], "failed")


# --------------------------------------------------------------------------- #
# (g) episode isolation
# --------------------------------------------------------------------------- #
class TestEpisodeIsolation(SessionTestBase):
    def test_two_episodes_do_not_share_files(self) -> None:
        other = self._new_session(episode_id="ep_002")

        self.session.record_snapshot(make_snapshot("snap_000001"))
        self.session.append_step_link(
            step=1,
            snapshot_id="snap_000001",
            decision_id="dec_000001",
            execution_id=None,
            observation_id=None,
            map_version=1,
            env_version=None,
            status="planned",
        )
        self.assertIsNone(other.load_snapshot("snap_000001"))
        self.assertIsNone(other.latest_step())
        self.assertEqual(other.load_manifest()["steps"], [])

        other.record_snapshot(make_snapshot("snap_000001", map_version=9))
        self.assertEqual(self.session.load_snapshot("snap_000001")["metadata"]["map_version"], 1)
        self.assertEqual(other.load_snapshot("snap_000001")["metadata"]["map_version"], 9)
        self.assertNotEqual(self.session.session_dir(), other.session_dir())
        self.assertEqual(
            self.session.session_dir().parent,
            other.session_dir().parent,
        )

    def test_same_step_number_is_independent_per_episode(self) -> None:
        other = self._new_session(episode_id="ep_002")
        self.session.record_world_state(make_world_state(1, episode_id="ep_001"))
        other.record_world_state(make_world_state(1, episode_id="ep_002"))
        body_a = json.loads(
            (self.session.session_dir() / "world_states" / "world_s0001.json").read_text(encoding="utf-8")
        )
        body_b = json.loads(
            (other.session_dir() / "world_states" / "world_s0001.json").read_text(encoding="utf-8")
        )
        self.assertEqual(body_a["episode_id"], "ep_001")
        self.assertEqual(body_b["episode_id"], "ep_002")


# --------------------------------------------------------------------------- #
# (h) naming
# --------------------------------------------------------------------------- #
class TestNaming(SessionTestBase):
    def test_world_state_metrics_candidates_file_names(self) -> None:
        world_path = self.session.record_world_state(make_world_state(3))
        metrics_path = self.session.record_metrics(3, {"completeness_score": 0.61})
        candidates_path = self.session.record_candidates(
            [{"candidate_id": "c1", "feasible": True}], step=7, map_version=4
        )

        self.assertEqual(str(world_path), "scan_session/run_001/ep_001/world_states/world_s0003.json")
        self.assertEqual(str(metrics_path), "scan_session/run_001/ep_001/metrics/metrics_s0003.json")
        self.assertEqual(
            str(candidates_path), "scan_session/run_001/ep_001/candidates/candidates_s0007.json"
        )

        world = json.loads((self.root / world_path).read_text(encoding="utf-8"))
        self.assertEqual(world["decision_step"], 3)
        self.assertEqual(world["versions"]["map_version"], 3)

        metrics = json.loads((self.root / metrics_path).read_text(encoding="utf-8"))
        self.assertEqual(metrics["metrics"]["completeness_score"], 0.61)

        candidates = json.loads((self.root / candidates_path).read_text(encoding="utf-8"))
        self.assertEqual(candidates["count"], 1)
        self.assertEqual(candidates["map_version"], 4)
        self.assertEqual(candidates["candidates"][0]["candidate_id"], "c1")

        manifest = self.session.manifest()
        self.assertEqual(manifest["latest_map_version"], 4)
        self.assertEqual(manifest["counts"]["world_states"], 1)
        self.assertEqual(manifest["counts"]["metrics"], 1)
        self.assertEqual(manifest["counts"]["candidates"], 1)

    def test_mapping_world_state_without_step_gets_next_step(self) -> None:
        first = self.session.record_world_state({"episode_id": "ep_001", "note": "no step"})
        second = self.session.record_world_state({"episode_id": "ep_001", "note": "still no step"})
        self.assertEqual(str(first), "scan_session/run_001/ep_001/world_states/world_s0001.json")
        self.assertEqual(str(second), "scan_session/run_001/ep_001/world_states/world_s0002.json")
        payload = json.loads((self.root / second).read_text(encoding="utf-8"))
        self.assertEqual(payload["decision_step"], 2)

    def test_candidate_pool_object_is_stored_with_pool_shape(self) -> None:
        class FakePool:
            def as_dict(self):
                return {
                    "pool_version": 2,
                    "candidates": [{"candidate_id": "c1"}, {"candidate_id": "c2"}],
                }

        path = self.session.record_candidates(FakePool(), step=1, map_version=2)
        payload = json.loads((self.root / path).read_text(encoding="utf-8"))
        self.assertEqual(payload["source_kind"], "pool")
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["pool"]["pool_version"], 2)
        self.assertEqual([c["candidate_id"] for c in payload["candidates"]], ["c1", "c2"])

    def test_invalid_step_and_map_version_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.session.record_metrics(-1, {"x": 1})
        with self.assertRaises(TypeError):
            self.session.record_metrics(1, ["not", "a", "mapping"])
        with self.assertRaises(ValueError):
            self.session.record_candidates([], step=1, map_version=-2)
        with self.assertRaises(ValueError):
            self.session.record_candidates([], step="one", map_version=1)


# --------------------------------------------------------------------------- #
# (i) environment npz
# --------------------------------------------------------------------------- #
class TestEnvironmentExport(SessionTestBase):
    def test_npz_is_written_and_versions_increase(self) -> None:
        adapter = FakeEnvironmentAdapter()
        first = self.session.record_environment_npz(adapter)
        second = self.session.record_environment_npz(adapter)

        self.assertEqual(str(first), "scan_session/run_001/ep_001/environment_map/env_v000000.npz")
        self.assertEqual(str(second), "scan_session/run_001/ep_001/environment_map/env_v000001.npz")
        self.assertEqual(len(adapter.calls), 2)
        self.assertTrue(adapter.calls[0].endswith(".tmp.npz"))
        self.assertFalse(Path(adapter.calls[0]).exists())

        with np.load(self.root / second) as data:
            self.assertEqual(data["occupied"].shape, (2, 2, 2))

        manifest = self.session.manifest()
        self.assertEqual(manifest["latest_env_version"], 1)
        events = [note["event"] for note in manifest["notes"]]
        self.assertEqual(events.count("environment_npz_written"), 2)
        self.assertNotIn("environment_npz_skipped", events)

    def test_none_adapter_records_note_and_returns_none(self) -> None:
        self.assertIsNone(self.session.record_environment_npz(None))
        manifest = self.session.manifest()
        self.assertIsNone(manifest["latest_env_version"])
        skipped = [note for note in manifest["notes"] if note["event"] == "environment_npz_skipped"]
        self.assertEqual(len(skipped), 1)
        self.assertNotIn("D:", json.dumps(skipped, ensure_ascii=False))
        self.assertEqual(list((self.session.session_dir() / "environment_map").glob("*.npz")), [])

    def test_export_that_produces_nothing_fails_loudly(self) -> None:
        class BrokenAdapter:
            def export_npz(self, path: str) -> None:
                return None

        with self.assertRaises(RuntimeError):
            self.session.record_environment_npz(BrokenAdapter())
        self.assertEqual(list((self.session.session_dir() / "environment_map").glob("*")), [])


# --------------------------------------------------------------------------- #
# (j) manifest durability
# --------------------------------------------------------------------------- #
class TestManifestDurability(SessionTestBase):
    def _append(self, step: int) -> None:
        snapshot_id = f"snap_{step:06d}"
        decision_id = f"dec_{step:06d}"
        self.session.record_snapshot(make_snapshot(snapshot_id, map_version=step))
        self.session.record_decision(make_decision(decision_id, snapshot_id=snapshot_id), snapshot_id=snapshot_id)
        self.session.append_step_link(
            step=step,
            snapshot_id=snapshot_id,
            decision_id=decision_id,
            execution_id=None,
            observation_id=None,
            map_version=step,
            env_version=None,
            status="planned",
        )

    def test_manifest_is_always_valid_json(self) -> None:
        for step in (1, 2, 3):
            self._append(step)
        manifest_path = self.session.session_dir() / "manifest.json"
        parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(len(parsed["steps"]), 3)
        self.assertEqual(parsed["latest_step"], 3)
        self.assertEqual(sorted(path.name for path in manifest_path.parent.glob("*.tmp")), [])
        self.assertTrue((manifest_path.parent / "manifest.json.bak").is_file())

    def test_leftover_tmp_does_not_break_loading(self) -> None:
        self._append(1)
        self._append(2)
        tmp = self.session.session_dir() / "manifest.json.tmp"
        tmp.write_text("{ definitely not json", encoding="utf-8")

        reopened = self._new_session()
        self.assertEqual(reopened.latest_step(), 2)
        self.assertEqual(reopened.link_report(), {"ok": True, "missing": [], "checked": 4, "steps": 2})
        self.assertTrue(reopened.load_manifest()["steps"])

    def test_corrupt_manifest_recovers_from_backup(self) -> None:
        for step in (1, 2, 3):
            self._append(step)
        manifest_dir = self.session.session_dir()
        (manifest_dir / "manifest.json").write_text("{ corrupt", encoding="utf-8")

        reopened = self._new_session()
        recovered = reopened.manifest()
        self.assertEqual(recovered["episode_id"], "ep_001")
        self.assertEqual(recovered["latest_step"], 2)  # .bak holds the previous flush
        self.assertEqual(len(recovered["steps"]), 2)
        self.assertEqual(
            [note["event"] for note in recovered["notes"]].count("manifest_recovered_from_backup"), 1
        )
        self.assertTrue(list(manifest_dir.glob("manifest.corrupt*.json")))
        self.assertIsNotNone(json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8")))

    def test_manifest_with_both_files_corrupt_is_quarantined(self) -> None:
        self._append(1)
        manifest_dir = self.session.session_dir()
        (manifest_dir / "manifest.json").write_text("nope", encoding="utf-8")
        (manifest_dir / "manifest.json.bak").write_text("also nope", encoding="utf-8")

        reopened = self._new_session()
        manifest = reopened.manifest()
        self.assertEqual(manifest["steps"], [])
        self.assertIsNone(manifest["latest_step"])
        events = [note["event"] for note in manifest["notes"]]
        self.assertEqual(events.count("manifest_reset_after_corruption"), 1)

    def test_manifest_episode_mismatch_is_not_mixed(self) -> None:
        manifest_path = self.session.session_dir() / "manifest.json"
        self.session.append_step_link(
            step=1,
            snapshot_id="snap_000001",
            decision_id="dec_000001",
            execution_id=None,
            observation_id=None,
            map_version=1,
            env_version=None,
            status="planned",
        )
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["episode_id"] = "ep_intruder"
        manifest_path.write_text(json.dumps(data), encoding="utf-8")

        reopened = self._new_session()
        manifest = reopened.manifest()
        self.assertEqual(manifest["episode_id"], "ep_001")
        self.assertEqual(manifest["steps"], [])
        self.assertEqual(
            [note["event"] for note in manifest["notes"]].count("manifest_episode_mismatch"), 1
        )


# --------------------------------------------------------------------------- #
# (k) empty session
# --------------------------------------------------------------------------- #
class TestEmptySession(SessionTestBase):
    def test_empty_session_reports_nothing(self) -> None:
        self.assertIsNone(self.session.latest_step())
        self.assertEqual(list(self.session.iter_step_links()), [])
        self.assertEqual(
            self.session.link_report(), {"ok": True, "missing": [], "checked": 0, "steps": 0}
        )
        manifest = self.session.load_manifest()
        self.assertEqual(manifest["steps"], [])
        self.assertIsNone(manifest["latest_step"])
        self.assertIsNone(manifest["latest_map_version"])
        self.assertIsNone(manifest["latest_env_version"])
        self.assertEqual(manifest["counts"]["snapshots"], 0)
        self.assertTrue(
            all(
                (self.session.session_dir() / name).is_dir()
                for name in ("world_states", "snapshots", "decisions", "execution_results", "candidates", "environment_map", "evidence", "metrics")
            )
        )


# --------------------------------------------------------------------------- #
# (l) step-link upsert
# --------------------------------------------------------------------------- #
class TestStepLinkUpsert(SessionTestBase):
    def test_same_step_keeps_one_link_and_logs_both(self) -> None:
        self.session.record_snapshot(make_snapshot("snap_000001"))
        self.session.record_decision(make_decision("dec_000001"), snapshot_id="snap_000001")
        self.session.append_step_link(
            step=1,
            snapshot_id="snap_000001",
            decision_id="dec_000001",
            execution_id=None,
            observation_id=None,
            map_version=1,
            env_version=None,
            status="planned",
        )
        self.session.append_step_link(
            step=1,
            snapshot_id="snap_000001",
            decision_id="dec_000001",
            execution_id=None,
            observation_id="obs_000001",
            map_version=1,
            env_version=0,
            status="executed",
        )
        links = list(self.session.iter_step_links())
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["status"], "executed")
        self.assertEqual(links[0]["observation_id"], "obs_000001")
        self.assertEqual(self.session.latest_step(), 1)

        lines = (self.session.session_dir() / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len([line for line in lines if line.strip()]), 2)

    def test_append_returns_link_copy(self) -> None:
        link = self.session.append_step_link(
            step=4,
            snapshot_id="snap_000004",
            decision_id="dec_000004",
            execution_id="exec_000004",
            observation_id="obs_000004",
            map_version=5,
            env_version=6,
            status="executed",
        )
        self.assertEqual(link["step"], 4)
        self.assertEqual(link["map_version"], 5)
        self.assertEqual(link["env_version"], 6)
        self.assertEqual(link["execution_path"], "scan_session/run_001/ep_001/execution_results/exec_000004.json")
        link["status"] = "mutated"
        self.assertEqual(list(self.session.iter_step_links())[0]["status"], "executed")


# --------------------------------------------------------------------------- #
# (m) path safety
# --------------------------------------------------------------------------- #
class TestPathSafety(SessionTestBase):
    def test_bad_episode_or_run_id_is_rejected(self) -> None:
        for kwargs in (
            {"episode_id": "../escape"},
            {"episode_id": "C:evil"},
            {"episode_id": "a/b"},
            {"episode_id": ""},
            {"run_id": "a\\b"},
            {"run_id": "../run"},
        ):
            with self.subTest(kwargs=kwargs):
                params = {"episode_id": "ep_001", "run_id": "run_001"}
                params.update(kwargs)
                with self.assertRaises(ValueError):
                    ScanSession(self.root, **params)

    def test_bad_record_ids_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.session.record_snapshot({"metadata": {}})
        with self.assertRaises(ValueError):
            self.session.record_snapshot({"metadata": {"snapshot_id": "../snap"}})
        with self.assertRaises(ValueError):
            self.session.load_snapshot("..\\snap")
        with self.assertRaises(ValueError):
            self.session.record_decision({"decision_id": "a/b"}, snapshot_id="snap_000001")
        with self.assertRaises(ValueError):
            self.session.record_execution({"plan_id": "p"}, decision_id="", execution_id="x")

    def test_loader_cannot_escape_the_session_dir(self) -> None:
        outside = self.root / "outside.json"
        outside.write_text('{"metadata": {"snapshot_id": "outside"}}', encoding="utf-8")
        self.assertIsNone(self.session.load_snapshot("outside"))
        self.assertEqual(len(list((self.session.session_dir() / "snapshots").glob("*.json"))), 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
