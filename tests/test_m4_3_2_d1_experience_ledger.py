"""M4-3.2 Stage D1 / P1-1 — ExperienceLedger minimal skeleton (schema m4-3.2.el.3).

The ledger is a side channel: default-off, and nothing in candidate ranking,
NBV or policy selection may read it in this stage.  These tests pin the on-disk
projection (one entry per JSONL line; meta only from ``finalize()``), the
frozen-schema constraints the writer must never violate (region ids forced
empty, ``prediction_error`` null, ``DEFERRED`` comparison, ...), and the
read-side aggregation used by the audit.

No ``jsonschema`` dependency here on purpose: the frozen schema lives in
``docs/schemas/m4_3_2/experience_ledger.schema.json`` and is validated
separately by the D1 evidence script (``_scratch/d1/validate_ledger_schema.py``).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from agent_harness.experience_ledger import (
    LEDGER_FILENAME,
    META_FILENAME,
    SCHEMA_VERSION,
    ExperienceLedger,
    build_entry,
    ledger_execution_status,
    load_summary,
)
from agent_harness.recording.atomic import append_jsonl

ENTRY_REQUIRED = {
    "execution_id",
    "episode_step",
    "attempt",
    "identity",
    "versions",
    "target",
    "prediction",
    "actual",
    "execution",
    "comparison",
    "provenance",
}
IDENTITY_REQUIRED = {
    "episode_id",
    "execution_id",
    "snapshot_id",
    "candidate_id",
    "candidate_pool_version",
}
VERSIONS_REQUIRED = {
    "map_version",
    "map_content_version",
    "env_version",
    "candidate_pool_version",
}
TARGET_REQUIRED = {
    "target_patch_ids",
    "target_frontier_ids",
    "target_region_binding",
    "attribution_status",
}
PREDICTION_REQUIRED = {"surface_gain", "total_gain", "metric", "availability"}
ACTUAL_REQUIRED = {"new_surface_voxels", "new_free_voxels", "gain_scope", "availability"}
EXECUTION_REQUIRED = {"status", "observation_valid", "fusion_status"}
COMPARISON_REQUIRED = {"status", "prediction_error", "calibrated"}
PROVENANCE_REQUIRED = {"subject", "synthetic", "isolation_verified", "recorder"}

EPISODE_ID = "ep_test"


def _identity(execution_id: str = "exe_ep1_s000_a00", candidate: str = "cand_abc123") -> dict:
    return {
        "episode_id": EPISODE_ID,
        "execution_id": execution_id,
        "snapshot_id": "snap_ep1_s000_m000000",
        "decision_id": "dec_ep1_s000_a00",
        "plan_id": "plan_ep1_s000_a00",
        "candidate_id": candidate,
        "candidate_pool_version": 7,
    }


def base_kwargs(**overrides) -> dict:
    """One fully-populated entry; overrides replace whole sub-objects/fields."""

    execution_id = overrides.get("execution_id", "exe_ep1_s000_a00")
    kwargs = dict(
        execution_id=execution_id,
        episode_step=0,
        attempt=0,
        identity=_identity(execution_id),
        versions={
            "map_version": 3,
            "map_content_version": None,
            "env_version": 2,
            "evidence_version": 4,
            "candidate_pool_version": 7,
        },
        target={
            "target_patch_ids": ["patch_0001"],
            "target_frontier_ids": [],
            "target_region_ids": ["region_0003"],  # must be dropped
            "target_region_binding": "UNMAPPED",
            "attribution_status": "PARTIAL",
        },
        prediction={
            "surface_gain": 120,
            "free_unknown_gain": 30,
            "total_gain": 150.0,
            "metric": "VOXEL_EQUIVALENT",
            "unit": "voxel_equivalent",
            "availability": "AVAILABLE",
        },
        actual={
            "new_surface_voxels": 90,
            "new_free_voxels": 20,
            "gain_scope": "GLOBAL_STEP_DELTA",
            "availability": "AVAILABLE",
        },
        execution={
            "status": "OK",
            "observation_valid": True,
            "fusion_status": "FUSED",
            "moved": True,
            "position_error_m": 0.004,
            "executed_candidate_id": "cand_abc123",
        },
        provenance={
            "subject": "EXPERIENCE_LEDGER_ENTRY",
            "synthetic": False,
            "isolation_verified": True,
            "recorder": "SESSION_JSON",
        },
    )
    kwargs.update(overrides)
    return kwargs


def step_kwargs(step: int, **overrides) -> dict:
    execution_id = f"exe_ep1_s{step:03d}_a00"
    kwargs = base_kwargs(execution_id=execution_id, episode_step=step)
    kwargs["identity"] = _identity(execution_id)
    kwargs.update(overrides)
    return kwargs


class LedgerCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "episode"

    def ledger(self, **kwargs) -> ExperienceLedger:
        return ExperienceLedger(self.root, EPISODE_ID, **kwargs)

    def lines(self) -> list[str]:
        return self.ledger().path.read_text(encoding="utf-8").splitlines()


class TestDefaultOff(LedgerCase):
    def test_construct_creates_nothing_until_first_append(self) -> None:
        ledger = self.ledger()
        self.assertFalse(self.root.exists())
        self.assertEqual(ledger.read_all(), [])
        self.assertEqual(ledger.read_recent(5), [])
        summary = ledger.summary()
        self.assertEqual(summary["entries"], 0)
        self.assertEqual(summary["malformed_lines"], 0)
        self.assertIsNone(summary["mean_ratio"])
        self.assertFalse(self.root.exists())
        self.assertFalse(ledger.meta_path.exists())

    def test_append_creates_jsonl_but_not_meta(self) -> None:
        ledger = self.ledger()
        entry = ledger.append(**base_kwargs())
        self.assertTrue(ledger.path.is_file())
        self.assertEqual(ledger.path.name, LEDGER_FILENAME)
        self.assertFalse(ledger.meta_path.exists())

        lines = self.lines()
        self.assertEqual(len(lines), 1)
        on_disk = json.loads(lines[0])
        self.assertEqual(on_disk["execution_id"], entry["execution_id"])
        self.assertFalse((self.root / META_FILENAME).exists())


class TestEntryShape(LedgerCase):
    def test_line_is_json_with_every_required_sub_object(self) -> None:
        self.ledger().append(**base_kwargs())
        entry = json.loads(self.lines()[0])

        self.assertEqual(set(entry), ENTRY_REQUIRED)
        for group, required in (
            ("identity", IDENTITY_REQUIRED),
            ("versions", VERSIONS_REQUIRED),
            ("target", TARGET_REQUIRED),
            ("prediction", PREDICTION_REQUIRED),
            ("actual", ACTUAL_REQUIRED),
            ("execution", EXECUTION_REQUIRED),
            ("comparison", COMPARISON_REQUIRED),
            ("provenance", PROVENANCE_REQUIRED),
        ):
            with self.subTest(group=group):
                self.assertLessEqual(required, set(entry[group]))

        self.assertIsInstance(entry["episode_step"], int)
        self.assertIsInstance(entry["attempt"], int)
        self.assertIsInstance(entry["prediction"]["surface_gain"], int)
        self.assertNotIsInstance(entry["prediction"]["surface_gain"], bool)
        self.assertEqual(entry["prediction"]["metric"], "VOXEL_EQUIVALENT")
        self.assertEqual(entry["actual"]["gain_scope"], "GLOBAL_STEP_DELTA")
        self.assertEqual(entry["provenance"]["subject"], "EXPERIENCE_LEDGER_ENTRY")
        self.assertIs(entry["provenance"]["synthetic"], False)
        self.assertIs(entry["provenance"]["isolation_verified"], True)
        self.assertEqual(entry["identity"]["episode_id"], EPISODE_ID)
        self.assertEqual(entry["identity"]["execution_id"], entry["execution_id"])

    def test_float_gains_are_rounded_to_int_and_noted(self) -> None:
        kwargs = base_kwargs()
        kwargs["prediction"] = {**kwargs["prediction"], "surface_gain": 116.6}
        kwargs["actual"] = {**kwargs["actual"], "new_surface_voxels": 88.4}
        entry = build_entry(**kwargs)

        self.assertEqual(entry["prediction"]["surface_gain"], 117)
        self.assertIsInstance(entry["prediction"]["surface_gain"], int)
        self.assertEqual(entry["actual"]["new_surface_voxels"], 88)
        self.assertIn("116.6", entry["target"]["attribution_note"])
        self.assertIn("88.4", entry["actual"]["note"])

    def test_unknown_nested_keys_are_rejected(self) -> None:
        kwargs = base_kwargs()
        kwargs["identity"] = {**kwargs["identity"], "region_id": "region_9"}
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

        kwargs = base_kwargs()
        kwargs["target"] = {**kwargs["target"], "region_ids": ["region_9"]}
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

        kwargs = base_kwargs()
        kwargs["provenance"] = {**kwargs["provenance"], "recorder": "MADE_UP"}
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

    def test_provenance_defaults_are_filled(self) -> None:
        kwargs = base_kwargs()
        kwargs["provenance"] = {}
        self.assertEqual(
            build_entry(**kwargs)["provenance"],
            {
                "subject": "EXPERIENCE_LEDGER_ENTRY",
                "synthetic": False,
                "isolation_verified": True,
                "recorder": "SESSION_JSON",
            },
        )

        ledger = self.ledger(recorder="StepRecorderV2")
        kwargs = base_kwargs()
        kwargs.pop("provenance")
        entry = ledger.append(**kwargs)
        self.assertEqual(entry["provenance"]["recorder"], "StepRecorderV2")


class TestFrozenConstraints(LedgerCase):
    def test_invalid_execution_id_raises_and_writes_nothing(self) -> None:
        for bad in ("ep1_s000", "exe_", "exe_bad id", "exe_bad/slash", "exe_abc\n"):
            with self.subTest(execution_id=bad):
                ledger = self.ledger()
                kwargs = base_kwargs(execution_id=bad)
                kwargs["identity"] = _identity(bad)
                with self.assertRaises(ValueError):
                    ledger.append(**kwargs)
                self.assertFalse(ledger.path.exists())
                self.assertFalse(self.root.exists())

    def test_region_ids_are_forced_empty_and_reported_unavailable(self) -> None:
        ledger = self.ledger()
        kwargs = base_kwargs()
        kwargs["target"] = {
            **kwargs["target"],
            "target_region_ids": ["region_0003", "region_0004"],
            "target_region_binding": "MAPPED",
        }
        entry = ledger.append(**kwargs)

        self.assertEqual(entry["target"]["target_region_ids"], [])
        self.assertEqual(entry["target"]["target_region_binding"], "UNMAPPED")
        note = entry["target"]["attribution_note"]
        self.assertIn("region_aggregation: UNAVAILABLE", note)
        self.assertIn("forced to UNMAPPED", note)

        raw = json.loads(self.lines()[0])
        self.assertEqual(raw["target"]["target_region_ids"], [])
        self.assertEqual(raw["target"]["target_region_binding"], "UNMAPPED")
        self.assertEqual(ledger.summary()["region_aggregation"], "UNAVAILABLE")

    def test_comparison_is_deferred_with_null_error(self) -> None:
        entry = build_entry(**base_kwargs())
        self.assertEqual(
            entry["comparison"],
            {"status": "DEFERRED", "prediction_error": None, "calibrated": False},
        )

        kwargs = base_kwargs()
        kwargs["comparison"] = {"status": "DEFERRED", "prediction_error": 0.5, "calibrated": False}
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

        kwargs = base_kwargs()
        kwargs["comparison"] = {
            "status": "COMPARABLE",
            "prediction_error": 0.5,
            "error_definition": "ACTUAL_MINUS_PREDICTED_TOTAL",
            "calibrated": False,
        }
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

        kwargs = base_kwargs()
        kwargs["comparison"] = {"status": "DEFERRED", "prediction_error": None, "calibrated": True}
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

    def test_fused_requires_available_actual(self) -> None:
        kwargs = base_kwargs()
        kwargs["actual"] = {**kwargs["actual"], "availability": "UNAVAILABLE"}
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

    def test_failed_execution_requires_reason(self) -> None:
        kwargs = base_kwargs()
        kwargs["execution"] = {
            "status": "FAILED",
            "observation_valid": False,
            "fusion_status": "NOT_ATTEMPTED",
        }
        with self.assertRaises(ValueError):
            build_entry(**kwargs)

        kwargs = base_kwargs()
        kwargs["execution"] = {
            "status": "FAILED",
            "failure_reason": "backend_timeout",
            "observation_valid": False,
            "fusion_status": "NOT_ATTEMPTED",
        }
        entry = build_entry(**kwargs)
        self.assertEqual(entry["execution"]["failure_reason"], "backend_timeout")

    def test_sim_status_is_not_silently_accepted(self) -> None:
        kwargs = base_kwargs()
        kwargs["execution"] = {**kwargs["execution"], "status": "executed_ok", "fusion_status": "FUSED"}
        with self.assertRaises(ValueError):
            build_entry(**kwargs)


class TestReadSide(LedgerCase):
    def test_read_recent_is_newest_first_and_skips_bad_lines(self) -> None:
        ledger = self.ledger()
        for step in range(3):
            ledger.append(**step_kwargs(step))

        self.assertEqual([e["episode_step"] for e in ledger.read_recent(2)], [2, 1])
        self.assertEqual([e["episode_step"] for e in ledger.read_recent(10)], [2, 1, 0])
        self.assertEqual(ledger.read_recent(0), [])

        with ledger.path.open("a", encoding="utf-8") as handle:
            handle.write("{not json\n")
            handle.write("\n")  # blank line: skipped, not counted as malformed
            handle.write("not-json-at-all\n")

        recent = ledger.read_recent(2)
        self.assertEqual([e["episode_step"] for e in recent], [2, 1])
        self.assertEqual(ledger.summary()["malformed_lines"], 2)
        self.assertEqual(len(ledger.read_all()), 3)

    def test_read_recent_handles_line_longer_than_the_read_chunk(self) -> None:
        ledger = self.ledger()
        big_note = "n" * 70_000  # one entry line > 64 KiB reverse-read chunk
        kwargs = base_kwargs()
        kwargs["target"] = {
            **kwargs["target"],
            "target_region_ids": [],
            "attribution_note": big_note,
        }
        ledger.append(**kwargs)
        ledger.append(**step_kwargs(1))

        self.assertEqual([e["episode_step"] for e in ledger.read_recent(1)], [1])
        oldest = ledger.read_recent(10)[1]
        self.assertEqual(len(oldest["target"]["attribution_note"]), 70_000)

        # A journal truncated without its final newline still reads cleanly.
        ledger.path.write_bytes(ledger.path.read_bytes().rstrip(b"\n"))
        self.assertEqual([e["episode_step"] for e in ledger.read_recent(2)], [1, 0])

    def test_summary_aggregates_candidates_statuses_and_gains(self) -> None:
        ledger = self.ledger()
        ledger.append(**step_kwargs(0))
        ledger.append(**step_kwargs(1))
        failed = step_kwargs(2)
        failed["identity"] = _identity(failed["execution_id"], candidate="cand_bbb222")
        failed["prediction"] = {"surface_gain": None, "total_gain": None, "availability": "UNAVAILABLE"}
        failed["actual"] = {
            "new_surface_voxels": None,
            "new_free_voxels": None,
            "availability": "UNAVAILABLE",
        }
        failed["execution"] = {
            "status": "FAILED",
            "failure_reason": "backend_timeout",
            "observation_valid": False,
            "fusion_status": "NOT_ATTEMPTED",
        }
        ledger.append(**failed)

        summary = ledger.summary()
        self.assertEqual(summary["entries"], 3)
        self.assertEqual(summary["by_candidate"], {"cand_abc123": 2, "cand_bbb222": 1})
        self.assertEqual(summary["status_counts"], {"OK": 2, "FAILED": 1})
        self.assertEqual(summary["predicted_surface_sum"], 240)
        self.assertEqual(summary["actual_surface_sum"], 180)
        self.assertAlmostEqual(summary["mean_ratio"], 0.75)
        self.assertEqual(summary["malformed_lines"], 0)
        self.assertEqual(summary["region_aggregation"], "UNAVAILABLE")
        self.assertEqual(summary["ledger_ref_closure"], "CLOSED")

    def test_broken_pool_version_marks_ref_closure_broken(self) -> None:
        ledger = self.ledger()
        kwargs = base_kwargs()
        kwargs["identity"] = {**kwargs["identity"], "candidate_pool_version": None}
        kwargs["versions"] = {**kwargs["versions"], "candidate_pool_version": None}
        ledger.append(**kwargs)

        summary = ledger.summary()
        self.assertEqual(summary["ledger_ref_closure"], "BROKEN")
        # A missing pool version breaks traceability, not the gain aggregation.
        self.assertAlmostEqual(summary["mean_ratio"], 0.75)

    def test_mean_ratio_is_none_without_comparable_gains(self) -> None:
        ledger = self.ledger()
        kwargs = base_kwargs()
        kwargs["prediction"] = {"surface_gain": None, "total_gain": None, "availability": "UNAVAILABLE"}
        kwargs["actual"] = {
            "new_surface_voxels": None,
            "new_free_voxels": None,
            "availability": "UNAVAILABLE",
        }
        kwargs["execution"] = {
            "status": "TIMEOUT",
            "observation_valid": False,
            "fusion_status": "NOT_ATTEMPTED",
        }
        ledger.append(**kwargs)

        summary = ledger.summary()
        self.assertIsNone(summary["mean_ratio"])
        self.assertEqual(summary["predicted_surface_sum"], 0)
        self.assertEqual(summary["actual_surface_sum"], 0)
        self.assertEqual(summary["status_counts"], {"TIMEOUT": 1})


class TestFinalize(LedgerCase):
    def test_finalize_writes_meta_atomically(self) -> None:
        ledger = self.ledger()
        ledger.append(**base_kwargs())
        meta = ledger.finalize()

        self.assertTrue(ledger.meta_path.is_file())
        on_disk = json.loads(ledger.meta_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["schema_version"], SCHEMA_VERSION)
        self.assertEqual(on_disk["episode_id"], EPISODE_ID)
        self.assertEqual(on_disk["entry_count"], 1)
        self.assertEqual(on_disk["ledger_status"], "CLOSED")
        self.assertEqual(on_disk["ledger_ref_closure"], "CLOSED")
        self.assertEqual(meta["entry_count"], 1)

        names = sorted(path.name for path in self.root.iterdir())
        self.assertEqual(names, [LEDGER_FILENAME, META_FILENAME])
        self.assertEqual(list(self.root.glob("*.tmp*")), [])

        # Re-finalize replaces the meta instead of appending a second copy.
        ledger.append(**step_kwargs(1))
        ledger.finalize(status="PARTIAL_WRITE")
        replaced = json.loads(ledger.meta_path.read_text(encoding="utf-8"))
        self.assertEqual(replaced["entry_count"], 2)
        self.assertEqual(replaced["ledger_status"], "PARTIAL_WRITE")
        self.assertEqual(list(self.root.glob("*.tmp*")), [])

    def test_finalize_rejects_unknown_status(self) -> None:
        with self.assertRaises(ValueError):
            self.ledger().finalize(status="DONE")

    def test_load_summary_is_read_only_and_surfaces_meta(self) -> None:
        ledger = self.ledger()
        ledger.append(**base_kwargs())
        before = load_summary(self.root, EPISODE_ID)
        self.assertIsNone(before["meta"])
        self.assertEqual(before["entries"], 1)

        ledger.finalize()
        after = load_summary(self.root, EPISODE_ID)
        self.assertEqual(after["meta"]["entry_count"], 1)
        self.assertEqual(after["ledger_ref_closure"], "CLOSED")


class TestStatusMapping(unittest.TestCase):
    def test_sim_status_mapping_table(self) -> None:
        cases = {
            "executed_ok": "OK",
            "execution_failed": "FAILED",
            "infeasible": "NOT_ATTEMPTED",
            "rejected": "NOT_ATTEMPTED",
            "safety_stopped": "NOT_ATTEMPTED",
            "invalid_observation": "INVALID_OBSERVATION",
            "timeout": "TIMEOUT",
            "anything_else": "NOT_ATTEMPTED",
            "OK": "OK",
            "TIMEOUT": "TIMEOUT",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(ledger_execution_status(raw), expected)


class TestAppendJsonl(LedgerCase):
    def test_appends_two_lines_with_matching_sha256(self) -> None:
        path = Path(self._tmp.name) / "nested" / "lines.jsonl"
        path.parent.mkdir()

        first = append_jsonl(path, {"b": 2, "a": 1})
        second = append_jsonl(path, {"line": 2})

        raw_lines = path.read_bytes().splitlines(keepends=True)
        self.assertEqual(len(raw_lines), 2)
        self.assertEqual(hashlib.sha256(raw_lines[0]).hexdigest(), first)
        self.assertEqual(hashlib.sha256(raw_lines[1]).hexdigest(), second)
        self.assertEqual(json.loads(raw_lines[0]), {"a": 1, "b": 2})
        self.assertTrue(raw_lines[0].endswith(b"\n"))

        missing = Path(self._tmp.name) / "missing" / "x.jsonl"
        with self.assertRaises(FileNotFoundError):
            append_jsonl(missing, {"a": 1})
        self.assertFalse(missing.parent.exists())


if __name__ == "__main__":
    unittest.main()
