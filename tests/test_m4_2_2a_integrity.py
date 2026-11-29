"""Tests for :mod:`agent_harness.recording.integrity` (M4-2.2A).

Every fixture is a hand-written session directory that follows
``agent_harness.recording.schema`` exactly (``steps/step_NNNN/step.json`` plus
JSON/NPZ artefacts with their SHA256 recorded in the index), so this suite is
independent of the concurrently developed ``StepRecorder``.

Coverage (label -> test class):

(a) healthy session / report JSON ................. TestCompleteSession
(b) report options, session override, map store ... TestValidatorWiring
(c) unparseable JSON/NPZ, hash tampering .......... TestCorruptedSession
(d) missing files, duplicate ids, ref errors ...... TestReferenceFailures
(e) rejected attempts ............................. TestRejectedAttempts
(f) map chain / version monotonicity .............. TestVersionAndChain
(g) orphans, partial writes, schema, episode ...... TestSessionHygiene
(h) empty session / missing index ................. TestEmptySessions

Run::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest tests.test_m4_2_2a_integrity -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.recording.atomic import sha256_file, write_json_atomic, write_npz_atomic
from agent_harness.recording.integrity import (
    DECISION_REF,
    DUPLICATE_ID,
    EMPTY_SESSION,
    EPISODE_MISMATCH,
    EXECUTION_REF,
    FILE_UNPARSEABLE,
    INTEGRITY_SCHEMA_VERSION,
    MAP_CHAIN,
    MAP_STORE,
    MISSING_FILE,
    MISSING_HASH,
    OBSERVATION_REF,
    ORPHAN_FILE,
    PARTIAL_WRITE,
    PATH_NOT_RELATIVE,
    REJECTED_ATTEMPT,
    REPORT_FILE,
    SHA256_MISMATCH,
    STATUS_COMPLETE,
    STATUS_CORRUPTED,
    STATUS_INCOMPLETE,
    STEP_SCHEMA,
    VERSION_MONOTONIC,
    SessionIntegrityValidator,
)
from agent_harness.recording.schema import (
    CLOUDS_NPZ,
    DECISION_DIR,
    ENV_JSON,
    ENV_NPZ,
    EXECUTION_JSON,
    MAP_AFTER_NPZ,
    MAP_BEFORE_NPZ,
    MAP_DELTA_NPZ,
    OBSERVATION_JSON,
    OBSERVATION_NPZ,
    PLAN_JSON,
    RECON_JSON,
    ROBOT_JSON,
    STEP_INDEX_FILE,
    STEP_RECORD_SCHEMA_VERSION,
)

EPISODE_ID = "ep_integrity_test"
RUN_ID = "run_integrity"

ATTEMPT_NAMES = (
    "decision.json",
    "request.json",
    "response.json",
    "candidates.json",
    "tools.json",
    "validation.json",
)


# ---------------------------------------------------------------------------
# fixture builders
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, payload)


def _write_npz(path: Path, arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_npz_atomic(path, arrays)


def _record(step_dir: Path, relative: str) -> dict:
    path = step_dir / relative
    return {
        "path": relative,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _attempt_payload(name: str, step: int) -> dict:
    if name == "decision.json":
        return {
            "decision_id": f"dec_s{step}",
            "based_on": {"snapshot_id": f"snap_s{step}"},
            "action": "select_view",
        }
    if name == "validation.json":
        return {"ok": True, "issues": []}
    if name == "response.json":
        return {"text": "ok"}
    if name == "candidates.json":
        return {"candidates": []}
    if name == "tools.json":
        return {"calls": []}
    return {"model": "mock"}


def build_session(
    root: Path,
    *,
    episode_id: str = EPISODE_ID,
    steps: int = 2,
    section_style: str = "records",
) -> Path:
    """Write a complete, chained session; returns ``root``."""

    root = Path(root)
    previous_map_bytes: bytes | None = None
    for step in range(steps):
        step_dir = root / "steps" / f"step_{step:04d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        _write_json(
            step_dir / OBSERVATION_JSON,
            {
                "observation_id": f"obs_s{step}",
                "frame_id": f"frm_s{step}",
                "valid": True,
                "quality": {"valid_ratio": 1.0},
            },
        )
        _write_npz(
            step_dir / OBSERVATION_NPZ,
            {
                "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                "depth": np.ones((2, 2), dtype=np.float32),
            },
        )
        _write_json(
            step_dir / ROBOT_JSON,
            {"base": {"x": float(step)}, "unavailable": ["base_velocity"]},
        )

        reconstruction = []
        if previous_map_bytes is not None:
            before = step_dir / MAP_BEFORE_NPZ
            before.parent.mkdir(parents=True, exist_ok=True)
            before.write_bytes(previous_map_bytes)
            reconstruction.append(MAP_BEFORE_NPZ)
        _write_npz(
            step_dir / MAP_AFTER_NPZ,
            {"state": np.full((2, 2, 2), step, dtype=np.uint8)},
        )
        _write_npz(step_dir / MAP_DELTA_NPZ, {"indices": np.array([step], dtype=np.int64)})
        _write_npz(step_dir / CLOUDS_NPZ, {"world_points": np.zeros((1, 3), dtype=np.float64)})
        _write_json(
            step_dir / RECON_JSON,
            {
                "map_version_before": step - 1 if step else None,
                "map_version_after": step,
                "valid": True,
            },
        )
        reconstruction += [MAP_AFTER_NPZ, MAP_DELTA_NPZ, CLOUDS_NPZ, RECON_JSON]

        _write_npz(
            step_dir / ENV_NPZ,
            {"occupancy": np.zeros((2, 2, 2), dtype=np.uint8)},
        )
        _write_json(step_dir / ENV_JSON, {"env_version": step})
        _write_json(step_dir / PLAN_JSON, {"decision_id": f"dec_s{step}", "status": "planned"})
        _write_json(
            step_dir / EXECUTION_JSON,
            {
                "execution_id": f"exe_s{step}",
                "decision_id": f"dec_s{step}",
                "status": "OK",
            },
        )

        attempt_dir = step_dir / DECISION_DIR / "attempt_00"
        attempt_rels = [f"{DECISION_DIR}/attempt_00/{name}" for name in ATTEMPT_NAMES]
        for relative in attempt_rels:
            _write_json(step_dir / relative, _attempt_payload(Path(relative).name, step))

        sections = {
            "observation": [_record(step_dir, OBSERVATION_NPZ), _record(step_dir, OBSERVATION_JSON)],
            "robot": [_record(step_dir, ROBOT_JSON)],
            "reconstruction": [_record(step_dir, relative) for relative in reconstruction],
            "environment": [_record(step_dir, ENV_NPZ), _record(step_dir, ENV_JSON)],
            "decisions": [_record(step_dir, relative) for relative in attempt_rels],
            "motion": [_record(step_dir, PLAN_JSON), _record(step_dir, EXECUTION_JSON)],
        }
        if section_style == "paths":
            sections = {
                section: [entry["path"] for entry in entries]
                for section, entries in sections.items()
            }

        index = {
            "schema_version": STEP_RECORD_SCHEMA_VERSION,
            "episode_id": episode_id,
            "run_id": RUN_ID,
            "step": step,
            "status": "ok",
            "ids": {
                "snapshot": f"snap_s{step}",
                "observations": [f"obs_s{step}"],
                "decision_ids": [f"dec_s{step}"],
                "executions": [f"exe_s{step}"],
                "frame": f"frm_s{step}",
            },
            "versions": {
                "map": {"before": step - 1 if step else None, "after": step},
                "env": step,
                "state": step + 1,
                "evidence": step,
            },
            "sections": sections,
            "unavailable": [],
            "started_utc": "2026-11-19T00:00:00Z",
            "finished_utc": "2026-11-19T00:00:05Z",
        }
        _write_json(step_dir / STEP_INDEX_FILE, index)
        previous_map_bytes = (step_dir / MAP_AFTER_NPZ).read_bytes()
    return root


def _load_index(step_dir: Path) -> dict:
    return json.loads((step_dir / STEP_INDEX_FILE).read_text(encoding="utf-8"))


def _save_index(step_dir: Path, data: dict) -> None:
    write_json_atomic(step_dir / STEP_INDEX_FILE, data)


def _refresh_hashes(step_dir: Path, data: dict) -> None:
    sections = data.get("sections")
    if not isinstance(sections, dict):
        return
    for entries in sections.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            relative = entry.get("path")
            if not isinstance(relative, str):
                continue
            path = step_dir / relative
            if path.is_file():
                entry["sha256"] = sha256_file(path)
                entry["bytes"] = path.stat().st_size


class _SessionStub:
    """Only attribute ScanSession shares with the validator contract."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = Path(session_dir)


class _FakeMapStore:
    def __init__(self, problems=(), error: Exception | None = None) -> None:
        self.problems = list(problems)
        self.error = error

    def verify(self):
        if self.error is not None:
            raise self.error
        return list(self.problems)


class IntegrityTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        build_session(self.root)
        self.steps = [self.root / "steps" / f"step_{index:04d}" for index in range(2)]

    # -- helpers -------------------------------------------------------
    def step_dir(self, index: int) -> Path:
        return self.steps[index]

    def validate(self, **kwargs):
        kwargs.setdefault("episode_id", EPISODE_ID)
        write_report = kwargs.pop("write_report", True)
        return SessionIntegrityValidator(self.root, **kwargs).validate(
            write_report=write_report
        )

    def mutate_index(self, index: int, mutate, *, refresh: bool = True) -> dict:
        step_dir = self.step_dir(index)
        data = _load_index(step_dir)
        mutate(data)
        if refresh:
            _refresh_hashes(step_dir, data)
        _save_index(step_dir, data)
        return data

    def add_attempt(self, index: int, name: str, payloads: dict[str, dict]) -> None:
        step_dir = self.step_dir(index)
        attempt_dir = step_dir / DECISION_DIR / name
        relatives = []
        for filename, payload in payloads.items():
            relative = f"{DECISION_DIR}/{name}/{filename}"
            _write_json(step_dir / relative, payload)
            relatives.append(relative)

        def mutate(data: dict) -> None:
            data["sections"].setdefault("decisions", []).extend(
                {"path": relative} for relative in relatives
            )

        self.mutate_index(index, mutate)

    @staticmethod
    def codes(report) -> set[str]:
        return {issue.code for issue in report.issues}


# ---------------------------------------------------------------------------
# (a) healthy session
# ---------------------------------------------------------------------------


class TestCompleteSession(IntegrityTestCase):
    def test_valid_session_is_complete(self) -> None:
        report = self.validate()
        self.assertEqual(report.status, STATUS_COMPLETE)
        self.assertTrue(report.ok)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.counts["steps"], 2)
        self.assertGreater(report.checked_files, 10)
        self.assertTrue(report.generated_utc.endswith("Z"))

    def test_counts_match_issue_lists(self) -> None:
        report = self.validate()
        by_code = report.issues_by_code
        self.assertEqual(sum(report.counts["by_code"].values()), len(report.issues))
        self.assertEqual(report.counts["errors"], 0)
        self.assertEqual(by_code, {})

    def test_report_json_written_and_relative(self) -> None:
        report = self.validate()
        report_path = self.root / REPORT_FILE
        self.assertTrue(report_path.is_file())
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], INTEGRITY_SCHEMA_VERSION)
        self.assertEqual(payload["episode_id"], EPISODE_ID)
        self.assertEqual(payload["status"], STATUS_COMPLETE)
        self.assertEqual(payload["checked_files"], report.checked_files)
        self.assertEqual(payload["report_path"], REPORT_FILE)
        self.assertIsInstance(payload["issues"], list)
        text = report_path.read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), text)

    def test_write_report_false_skips_file(self) -> None:
        report = self.validate(write_report=False)
        self.assertFalse((self.root / REPORT_FILE).exists())
        self.assertIsNone(report.report_path)
        self.assertEqual(report.status, STATUS_COMPLETE)


# ---------------------------------------------------------------------------
# (b) validator wiring
# ---------------------------------------------------------------------------


class TestValidatorWiring(IntegrityTestCase):
    def test_session_dir_overrides_root_argument(self) -> None:
        validator = SessionIntegrityValidator(
            self.root / "ignored-root",
            episode_id=EPISODE_ID,
            session=_SessionStub(self.root),
        )
        self.assertEqual(validator.root, self.root)
        report = validator.validate()
        self.assertEqual(report.status, STATUS_COMPLETE)
        self.assertTrue((self.root / REPORT_FILE).is_file())

    def test_injected_map_store_clean(self) -> None:
        report = self.validate(map_store=_FakeMapStore())
        self.assertEqual(report.status, STATUS_COMPLETE)

    def test_require_hashes_false_accepts_plain_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = build_session(Path(tmp), section_style="paths")
            strict = SessionIntegrityValidator(root, episode_id=EPISODE_ID).validate()
            self.assertEqual(strict.status, STATUS_COMPLETE)
            self.assertIn(MISSING_HASH, self.codes(strict))

            lenient = SessionIntegrityValidator(
                root, episode_id=EPISODE_ID, require_hashes=False
            ).validate()
            self.assertEqual(lenient.status, STATUS_COMPLETE)
            self.assertNotIn(MISSING_HASH, self.codes(lenient))

    def test_absolute_reference_is_a_warning_only(self) -> None:
        step_dir = self.step_dir(0)
        absolute = str((step_dir / ROBOT_JSON).resolve())

        def mutate(data: dict) -> None:
            for entry in data["sections"]["robot"]:
                if entry.get("path") == ROBOT_JSON:
                    entry["path"] = absolute

        self.mutate_index(0, mutate)
        report = self.validate()
        self.assertEqual(report.status, STATUS_COMPLETE)
        self.assertIn(PATH_NOT_RELATIVE, self.codes(report))

    def test_default_map_store_autodiscovery_is_optional(self) -> None:
        # No maps/ directory -> the check is skipped entirely, never a failure.
        report = self.validate()
        self.assertNotIn(MAP_STORE, self.codes(report))
        self.assertEqual(report.status, STATUS_COMPLETE)


# ---------------------------------------------------------------------------
# (c) corrupted content
# ---------------------------------------------------------------------------


class TestCorruptedSession(IntegrityTestCase):
    def test_corrupt_step_index_is_corrupted(self) -> None:
        (self.step_dir(0) / STEP_INDEX_FILE).write_bytes(b"{not json")
        report = self.validate()
        self.assertEqual(report.status, STATUS_CORRUPTED)
        self.assertIn(FILE_UNPARSEABLE, self.codes(report))

    def test_corrupt_npz_with_matching_hash_is_corrupted(self) -> None:
        step_dir = self.step_dir(0)
        (step_dir / MAP_DELTA_NPZ).write_bytes(b"definitely not an npz")
        self.mutate_index(0, lambda data: None)
        report = self.validate()
        self.assertEqual(report.status, STATUS_CORRUPTED)
        self.assertIn(FILE_UNPARSEABLE, self.codes(report))
        self.assertNotIn(SHA256_MISMATCH, self.codes(report))
        self.assertNotIn(MISSING_FILE, self.codes(report))

    def test_tampered_file_is_sha256_mismatch(self) -> None:
        step_dir = self.step_dir(0)
        _write_json(step_dir / ROBOT_JSON, {"base": {"x": 999.0}})
        report = self.validate()
        self.assertEqual(report.status, STATUS_CORRUPTED)
        self.assertIn(SHA256_MISMATCH, self.codes(report))
        mismatch = report.issues_by_code[SHA256_MISMATCH][0]
        self.assertEqual(mismatch.severity, "error")
        self.assertIsNotNone(mismatch.path)

    def test_map_store_problems_are_corrupted(self) -> None:
        report = self.validate(map_store=_FakeMapStore(["hash mismatch at v3", "gap v5"]))
        self.assertEqual(report.status, STATUS_CORRUPTED)
        self.assertIn(MAP_STORE, self.codes(report))

    def test_map_store_raises_is_corrupted(self) -> None:
        report = self.validate(map_store=_FakeMapStore(error=RuntimeError("index unreadable")))
        self.assertEqual(report.status, STATUS_CORRUPTED)
        self.assertIn(MAP_STORE, self.codes(report))


# ---------------------------------------------------------------------------
# (d) missing files / duplicate ids / reference errors
# ---------------------------------------------------------------------------


class TestReferenceFailures(IntegrityTestCase):
    def test_deleted_referenced_file_is_incomplete(self) -> None:
        (self.step_dir(1) / OBSERVATION_NPZ).unlink()
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(MISSING_FILE, self.codes(report))

    def test_duplicate_decision_id_is_incomplete(self) -> None:
        step_dir = self.step_dir(1)
        _write_json(
            step_dir / DECISION_DIR / "attempt_00" / "decision.json",
            {"decision_id": "dec_s0", "based_on": {"snapshot_id": "snap_s1"}},
        )
        _write_json(
            step_dir / EXECUTION_JSON,
            {"execution_id": "exe_s1", "decision_id": "dec_s0", "status": "OK"},
        )
        self.mutate_index(1, lambda data: data["ids"].__setitem__("decision_ids", ["dec_s0"]))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(DUPLICATE_ID, self.codes(report))

    def test_duplicate_snapshot_id_is_incomplete(self) -> None:
        def mutate(data: dict) -> None:
            data["ids"]["snapshot"] = "snap_s0"

        self.mutate_index(1, mutate)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(DUPLICATE_ID, self.codes(report))

    def test_wrong_snapshot_reference_is_incomplete(self) -> None:
        step_dir = self.step_dir(1)
        _write_json(
            step_dir / DECISION_DIR / "attempt_00" / "decision.json",
            {"decision_id": "dec_s1", "based_on": {"snapshot_id": "snap_wrong"}},
        )
        self.mutate_index(1, lambda data: None)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(DECISION_REF, self.codes(report))

    def test_missing_snapshot_file_is_incomplete(self) -> None:
        (self.root / "snapshots").mkdir()
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(DECISION_REF, self.codes(report))

    def test_observation_id_mismatch_is_incomplete(self) -> None:
        step_dir = self.step_dir(1)
        _write_json(
            step_dir / OBSERVATION_JSON,
            {"observation_id": "obs_other", "frame_id": "frm_s1", "valid": True},
        )
        self.mutate_index(1, lambda data: None)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(OBSERVATION_REF, self.codes(report))

    def test_observation_frame_mismatch_is_incomplete(self) -> None:
        step_dir = self.step_dir(1)
        _write_json(
            step_dir / OBSERVATION_JSON,
            {"observation_id": "obs_s1", "frame_id": "frm_other", "valid": True},
        )
        self.mutate_index(1, lambda data: None)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(OBSERVATION_REF, self.codes(report))

    def test_execution_reference_mismatch_is_incomplete(self) -> None:
        step_dir = self.step_dir(1)
        _write_json(
            step_dir / EXECUTION_JSON,
            {"execution_id": "exe_s1", "decision_id": "dec_missing", "status": "OK"},
        )
        self.mutate_index(1, lambda data: None)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(EXECUTION_REF, self.codes(report))


# ---------------------------------------------------------------------------
# (e) rejected attempts
# ---------------------------------------------------------------------------


class TestRejectedAttempts(IntegrityTestCase):
    def test_rejected_attempt_without_validation_is_incomplete(self) -> None:
        self.add_attempt(
            1,
            "attempt_01_rejected",
            {"decision.json": {"decision_id": "dec_rej", "based_on": {"snapshot_id": "snap_s1"}}},
        )
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(REJECTED_ATTEMPT, self.codes(report))

    def test_rejected_validation_without_reason_is_incomplete(self) -> None:
        self.add_attempt(
            1,
            "attempt_01",
            {
                "decision.json": {"decision_id": "dec_rej", "based_on": {"snapshot_id": "snap_s1"}},
                "validation.json": {"ok": False, "issues": [{"code": "bad_pose"}]},
            },
        )
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(REJECTED_ATTEMPT, self.codes(report))

    def test_rejected_attempt_with_reason_is_complete(self) -> None:
        self.add_attempt(
            1,
            "attempt_01_rejected",
            {
                "decision.json": {"decision_id": "dec_rej", "based_on": {"snapshot_id": "snap_s1"}},
                "validation.json": {"ok": False, "rejected_reason": "target outside workspace"},
            },
        )
        report = self.validate()
        self.assertEqual(report.status, STATUS_COMPLETE)
        self.assertNotIn(REJECTED_ATTEMPT, self.codes(report))


# ---------------------------------------------------------------------------
# (f) map chain and versions
# ---------------------------------------------------------------------------


class TestVersionAndChain(IntegrityTestCase):
    def test_map_chain_break_is_incomplete(self) -> None:
        step_dir = self.step_dir(1)
        _write_npz(step_dir / MAP_BEFORE_NPZ, {"state": np.full((2, 2, 2), 7, dtype=np.uint8)})
        self.mutate_index(1, lambda data: None)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(MAP_CHAIN, self.codes(report))

    def test_map_version_must_advance_by_one(self) -> None:
        def mutate(data: dict) -> None:
            data["versions"]["map"] = {"before": 0, "after": 3}

        self.mutate_index(1, mutate)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(VERSION_MONOTONIC, self.codes(report))

    def test_map_version_regression_is_incomplete(self) -> None:
        def first(data: dict) -> None:
            data["versions"]["map"] = {"after": 1}

        def second(data: dict) -> None:
            data["versions"]["map"] = {"after": 0}

        self.mutate_index(0, first)
        self.mutate_index(1, second)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(VERSION_MONOTONIC, self.codes(report))
        messages = " ".join(issue.message for issue in report.issues_by_code[VERSION_MONOTONIC])
        self.assertIn("regressed", messages)

    def test_environment_version_regression_is_incomplete(self) -> None:
        def mutate(data: dict) -> None:
            data["versions"]["env"] = -1

        self.mutate_index(1, mutate)
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(VERSION_MONOTONIC, self.codes(report))

    def test_scalar_map_version_uses_reconstruction_versions(self) -> None:
        """A real recorder stores only the after version; the pair comes from recon."""

        self.mutate_index(0, lambda data: data["versions"].__setitem__("map", 0))
        self.mutate_index(1, lambda data: data["versions"].__setitem__("map", 1))
        report = self.validate()
        self.assertEqual(report.status, STATUS_COMPLETE)

    def test_scalar_map_version_disagreeing_with_reconstruction_is_incomplete(self) -> None:
        self.mutate_index(1, lambda data: data["versions"].__setitem__("map", 7))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(VERSION_MONOTONIC, self.codes(report))
        messages = " ".join(issue.message for issue in report.issues_by_code[VERSION_MONOTONIC])
        self.assertIn("disagrees with reconstruction.json", messages)

    def test_reconstruction_version_gap_is_incomplete(self) -> None:
        step_dir = self.step_dir(1)
        _write_json(
            step_dir / RECON_JSON,
            {"map_version_before": 5, "map_version_after": 9, "valid": True},
        )
        self.mutate_index(1, lambda data: data["versions"].__setitem__("map", 9))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(VERSION_MONOTONIC, self.codes(report))

    def test_missing_map_version_block_still_checked_via_reconstruction(self) -> None:
        step_dir = self.step_dir(1)
        _write_json(
            step_dir / RECON_JSON,
            {"map_version_before": 0, "map_version_after": 5, "valid": True},
        )
        self.mutate_index(1, lambda data: data["versions"].pop("map", None))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(VERSION_MONOTONIC, self.codes(report))


# ---------------------------------------------------------------------------
# (g) hygiene checks
# ---------------------------------------------------------------------------


class TestSessionHygiene(IntegrityTestCase):
    def test_orphan_file_is_incomplete(self) -> None:
        (self.step_dir(0) / "leftover.json").write_text("{}", encoding="utf-8")
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(ORPHAN_FILE, self.codes(report))
        orphan = report.issues_by_code[ORPHAN_FILE][0]
        self.assertEqual(orphan.severity, "warning")

    def test_partial_write_is_incomplete(self) -> None:
        leftover = self.step_dir(0) / OBSERVATION_JSON
        leftover.with_name(leftover.name + ".tmp-partial").write_bytes(b"{half")
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(PARTIAL_WRITE, self.codes(report))

    def test_missing_versions_block_is_step_schema_error(self) -> None:
        self.mutate_index(0, lambda data: data.pop("versions"))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(STEP_SCHEMA, self.codes(report))

    def test_missing_sections_block_is_step_schema_error(self) -> None:
        self.mutate_index(0, lambda data: data.pop("sections"))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(STEP_SCHEMA, self.codes(report))

    def test_episode_mismatch_is_incomplete(self) -> None:
        self.mutate_index(0, lambda data: data.__setitem__("episode_id", "ep_other"))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(EPISODE_MISMATCH, self.codes(report))

    def test_step_directory_number_mismatch_is_step_schema(self) -> None:
        self.mutate_index(1, lambda data: data.__setitem__("step", 9))
        report = self.validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(STEP_SCHEMA, self.codes(report))


# ---------------------------------------------------------------------------
# (h) real recorder integration (skipped when the sibling module is absent)
# ---------------------------------------------------------------------------

try:  # pragma: no cover - the guard is exercised only on a broken checkout
    from agent_harness.recording.step_recorder import StepRecorder as _StepRecorder
except Exception:  # noqa: BLE001 - any import failure means "not available"
    _StepRecorder = None


class _RobotPayload:
    def __init__(self, step: int) -> None:
        self.step = step

    def as_dict(self) -> dict:
        return {"base_pose": {"x": float(self.step)}, "unavailable": ["base_velocity"]}


def _sensor_payload(step: int) -> dict:
    return {
        "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
        "depth": np.full((2, 2), 1.0 + step, dtype=np.float32),
        "target_mask": np.zeros((2, 2), dtype=bool),
        "intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 1.0, "cy": 1.0, "width": 2, "height": 2},
        "poses": {"planned": np.eye(4), "actual": np.eye(4), "mapping": np.eye(4)},
        "quality": {"valid_ratio": 1.0},
        "frame_age_steps": 0,
    }


def _voxel_map(step: int) -> dict:
    size = 8
    return {
        "state": np.full(size, step, dtype=np.uint8),
        "dirs": np.zeros(size, dtype=np.uint32),
        "done": np.zeros(size, dtype=np.uint8),
        "lo": np.zeros(3, dtype=np.float64),
        "dims": np.array([2, 2, 2], dtype=np.int32),
        "res": 0.01,
    }


@unittest.skipUnless(_StepRecorder is not None, "step_recorder module is not available")
class TestRealRecorderSession(unittest.TestCase):
    """The validator must accept what the real recorder actually writes."""

    EPISODE = "ep_integrity_recorder"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        recorder = _StepRecorder(self.root, episode_id=self.EPISODE, run_id="run_integrity")
        previous_map = None
        for step in range(2):
            handle = recorder.begin(step)
            handle.record_observation(
                observation_id=f"obs_s{step}",
                frame_id=f"frm_s{step}",
                sensor_frame=_sensor_payload(step),
            )
            handle.record_robot(_RobotPayload(step))
            current_map = _voxel_map(step)
            handle.record_reconstruction(
                map_before=previous_map,
                map_after=current_map,
                camera_points=np.zeros((1, 3), dtype=np.float64),
                world_points=np.zeros((1, 3), dtype=np.float64),
                map_version_before=step - 1 if step else None,
                map_version_after=step,
            )
            previous_map = current_map
            handle.record_environment(
                env_version=step, occupancy=np.zeros((2, 2, 2), dtype=np.uint8)
            )
            handle.record_decision_attempt(
                decision={"decision_id": f"dec_s{step}", "action_type": "CAPTURE_RGBD"},
                snapshot_id=f"snap_s{step}",
                validation={"ok": True, "checks": []},
            )
            handle.record_motion(
                plan={"target": step},
                execution={
                    "execution_id": f"exe_s{step}",
                    "decision_id": f"dec_s{step}",
                    "status": "OK",
                },
            )
            handle.finalize()

    def test_real_recorder_session_is_complete(self) -> None:
        report = SessionIntegrityValidator(self.root, episode_id=self.EPISODE).validate()
        self.assertEqual(
            report.status,
            STATUS_COMPLETE,
            [(issue.code, issue.message) for issue in report.issues],
        )

    def test_real_recorder_missing_file_is_incomplete(self) -> None:
        (self.root / "steps" / "step_0001" / OBSERVATION_NPZ).unlink()
        report = SessionIntegrityValidator(self.root, episode_id=self.EPISODE).validate()
        self.assertEqual(report.status, STATUS_INCOMPLETE)
        self.assertIn(MISSING_FILE, {issue.code for issue in report.issues})


# ---------------------------------------------------------------------------
# (i) empty sessions
# ---------------------------------------------------------------------------


class TestEmptySessions(unittest.TestCase):
    def test_empty_session_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = SessionIntegrityValidator(tmp, episode_id=EPISODE_ID).validate()
            self.assertEqual(report.status, STATUS_INCOMPLETE)
            self.assertIn(EMPTY_SESSION, {issue.code for issue in report.issues})
            self.assertEqual(report.counts["steps"], 0)
            self.assertTrue((Path(tmp) / REPORT_FILE).is_file())

    def test_step_directory_without_index_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "steps" / "step_0000").mkdir(parents=True)
            report = SessionIntegrityValidator(tmp, episode_id=EPISODE_ID).validate()
            self.assertEqual(report.status, STATUS_INCOMPLETE)
            self.assertIn(MISSING_FILE, {issue.code for issue in report.issues})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
