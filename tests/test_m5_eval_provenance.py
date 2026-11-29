"""M5 evaluator provenance / completion-v2 gate tests (P0-3, P0-4, P0-5).

The fixtures are synthetic episode directories: the evaluator must join the VLM
audit artifacts it really gets (``global_intent.json`` + ``compile_report.json``
+ ``run_meta.json``) with the loop report, and must never turn a missing
decision into a silent empty trace.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluate_m5 = _load("evaluate_m5_scan_experiment", "scripts/evaluate_m5_scan_experiment.py")
live_run = _load("run_m4_2_live_scan", "scripts/run_m4_2_live_scan.py")


def _write(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _make_episode(
    root: pathlib.Path,
    *,
    name: str = "m5_a_test_episode",
    intents: int = 2,
    write_intent: bool = True,
    decision: bool = False,
    provenance: dict | None = None,
) -> pathlib.Path:
    """Minimal real4-shaped episode: per-attempt VLM audit + loop report."""

    episode = root / name
    episode.mkdir(parents=True, exist_ok=True)
    steps = [
        {
            "step": index,
            "action": "SELECT_VIEW",
            "candidate_id": f"cand_{index}",
            "executed_candidate_id": f"cand_{index}",
            "execution_status": "executed_ok",
            "moved": True,
            "position_error_m": 0.01,
        }
        for index in range(intents)
    ]
    termination = {
        "code": "STOP_COMPLETE",
        "reason": "CompletionGateV2: coverage + quality + consistency passed",
        "decision_steps": intents,
        "map_version_final": intents + 1,
    }
    report = {
        "policy": "coarse_to_fine[global_vlm[off]]",
        "thinking_level": "off",
        "protocol_status": "main",
        "termination": termination,
        "loop": {"steps": steps, "termination": termination},
        "step_log": [],
        "completion_gate": {
            "mode": "shadow",
            "reports": [
                {"status": "OPERATIONALLY_COMPLETE", "allowed": True, "decision_step": intents}
            ],
        },
        "completion_v2_gate": {
            "mode": "enforce",
            "stable_rounds": 2,
            "reports": [
                {
                    "status": "COMPLETE" if index == intents else "INCOMPLETE",
                    "allowed": index == intents,
                    "decision_step": index,
                    "stable_count": 2,
                }
                for index in range(intents + 1)
            ],
        },
    }
    if provenance:
        report.update(provenance)
    _write(episode / "m4_2_loop.json", report)
    for index in range(intents):
        attempt = episode / "vlm" / f"step_{index:03d}" / "attempt_00"
        _write(
            attempt / "run_meta.json",
            {
                "step": index,
                "model": "deepseek-flash",
                "thinking_level": "off",
                "decision_id": f"dec_{index}",
                "snapshot_id": f"snap_{index}",
                "action": "SELECT_VIEW",
                "candidate_id": f"cand_{index}",
            },
        )
        if decision:
            _write(
                attempt / "decision.json",
                {"action": {"type": "SELECT_VIEW", "candidate_id": f"cand_{index}"}},
            )
        if write_intent:
            _write(
                attempt / "global_intent.json",
                {
                    "planning": {"next_action": "SELECT_VIEW", "candidate_id": f"cand_{index}"},
                    "global_goal": {"target_regions": ["r0"], "target_patches": []},
                    "completion_assessment": {"recommendation": "CONTINUE"},
                    "assessment": {"reconstruction_state": "partial"},
                },
            )
    return episode


class VlmDecisionTraceTests(unittest.TestCase):
    def test_global_intent_fallback_is_not_an_empty_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            episode = _make_episode(root, intents=3)
            rows = evaluate_m5.build_vlm_decision_trace(episode, "A")
            self.assertEqual(len(rows), 3)
            first = rows[0]
            self.assertEqual(first["step"], 0)
            self.assertEqual(first["attempt"], 0)
            self.assertEqual(first["raw_intent"]["action"], "SELECT_VIEW")
            self.assertEqual(first["raw_intent"]["source"], "global_intent.json")
            # No compile_report.json in the fixture: reported, never guessed.
            self.assertEqual(first["compiled_action"], "unavailable")
            self.assertEqual(first["execution_status"], "executed_ok")
            self.assertEqual(first["v2_mode"], "enforce")
            self.assertEqual(first["v2_verdict"], "INCOMPLETE")
            self.assertEqual(first["termination_role"], "continued")
            # The v2 stop happens at decision_step 3, after the last API call.
            self.assertEqual(rows[-1]["termination_role"], "last_decision_before_v2_stop")

    def test_decision_json_still_preferred_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            episode = _make_episode(root, intents=1, write_intent=False, decision=True)
            rows = evaluate_m5.build_vlm_decision_trace(episode, "A")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["raw_intent"]["source"], "decision.json")
            self.assertEqual(rows[0]["raw_intent"]["action"], "SELECT_VIEW")

    def test_missing_both_intent_and_decision_is_recorded_not_fatal(self) -> None:
        # A 5xx/timeout still leaves request_log.json + run_meta.json behind.
        # That failed attempt must become a visible row, not abort the export:
        # one dead call would otherwise hide every other decision.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            episode = _make_episode(root, intents=1, write_intent=False)
            rows = evaluate_m5.build_vlm_decision_trace(episode, "A")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["vlm_attempt_status"], "no_artifacts")
            self.assertEqual(rows[0]["raw_intent"], "unavailable")
            self.assertEqual(rows[0]["executed_action"]["action"], "SELECT_VIEW")

    def test_successful_attempt_is_tagged_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            episode = _make_episode(root, intents=1)
            rows = evaluate_m5.build_vlm_decision_trace(episode, "A")
            self.assertEqual(rows[0]["vlm_attempt_status"], "ok")


class CompletionV2CsvTests(unittest.TestCase):
    def test_csv_reports_v2_as_primary_and_v1_as_shadow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_episode(root, intents=2)
            out = root / "eval"
            argv = [
                "evaluate_m5_scan_experiment.py",
                "--episode-root",
                str(root),
                "--out",
                str(out),
                "--samples",
                "64",
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(evaluate_m5.main(), 0)

            with (out / "GREEDY_VS_VLM_RESULTS.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["gate_mode"], "enforce")
            self.assertEqual(row["gate_final_status"], "COMPLETE")
            self.assertEqual(row["gate_final_allowed"], "True")
            self.assertEqual(row["legacy_gate_shadow_status"], "OPERATIONALLY_COMPLETE")

            lines = (out / "VLM_DECISION_TRACE.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

            gates = [
                json.loads(line)["gate"]
                for line in (out / "COMPLETION_DECISION_TRACE.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertIn("completion_v2", gates)
            self.assertIn("legacy_gate_shadow", gates)


def _run_evaluation(root: pathlib.Path, out: pathlib.Path, extra: list[str] | None = None) -> int:
    argv = [
        "evaluate_m5_scan_experiment.py",
        "--episode-root",
        str(root),
        "--out",
        str(out),
        "--samples",
        "64",
        *(extra or ()),
    ]
    with mock.patch.object(sys, "argv", argv):
        return evaluate_m5.main()


def _summary_rows(out: pathlib.Path) -> list[dict]:
    with (out / "GREEDY_VS_VLM_RESULTS.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class ObjectAwarePairingTests(unittest.TestCase):
    def test_unknown_object_id_is_fatal_and_does_not_fall_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_episode(
                root,
                name="m5_a_unknown_object",
                intents=1,
                provenance={"object_id": "no_such_object"},
            )
            out = root / "eval"
            with self.assertRaises(SystemExit) as caught:
                _run_evaluation(root, out)
            message = str(caught.exception)
            self.assertIn("no_such_object", message)
            self.assertIn("refusing to fall back to the aircraft GT", message)
            self.assertFalse(out.exists())

    def test_gt_hash_mismatch_within_pair_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            base = {
                "object_id": "aircraft_s3",
                "init_pose_id": "pose_00",
                "condition": "default",
            }
            _make_episode(
                root,
                name="m5_a_gt_mismatch",
                intents=1,
                provenance={**base, "gt_sha256": "a" * 64},
            )
            _make_episode(
                root,
                name="m5_b_gt_mismatch",
                intents=1,
                provenance={**base, "gt_sha256": "b" * 64},
            )
            out = root / "eval"
            with self.assertRaises(SystemExit) as caught:
                _run_evaluation(root, out)
            message = str(caught.exception)
            self.assertIn("GT mismatch", message)
            self.assertIn("aircraft_s3:pose_00:default", message)
            self.assertIn("a" * 64, message)
            self.assertIn("b" * 64, message)
            self.assertFalse(out.exists())

    def test_pair_with_two_b_arms_is_incomplete_and_keeps_all_members(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            provenance = {
                "object_id": "aircraft_s3",
                "init_pose_id": "pose_00",
                "condition": "default",
            }
            for name in ("m5_a_pair12", "m5_b_pair12", "m5_b2_pair12"):
                _make_episode(root, name=name, intents=1, provenance=dict(provenance))
            _make_episode(
                root,
                name="m5_a_missing_arm",
                intents=1,
                provenance={**provenance, "init_pose_id": "pose_01"},
            )
            out = root / "eval"
            self.assertEqual(_run_evaluation(root, out), 0)

            paired = json.loads((out / "PAIR_SUMMARY.json").read_text(encoding="utf-8"))
            by_pair = {entry["pair_id"]: entry for entry in paired["pairs"]}
            self.assertEqual(len(paired["pairs"]), 2)
            pair = by_pair["aircraft_s3:pose_00:default"]
            self.assertEqual(pair["pair_status"], "incomplete")
            self.assertEqual(pair["arm_counts"], {"A": 1, "B": 2})
            self.assertEqual(pair["missing_arms"], [])
            self.assertEqual(pair["duplicate_arms"], ["B"])
            self.assertIsNone(pair["delta_recall_2cm"])
            self.assertIn("duplicated B", pair["detail"])
            self.assertEqual(sorted(pair["arms"]["B"]), ["m5_b2_pair12", "m5_b_pair12"])
            missing = by_pair["aircraft_s3:pose_01:default"]
            self.assertEqual(missing["pair_status"], "incomplete")
            self.assertEqual(missing["missing_arms"], ["B"])
            self.assertIn("missing B", missing["detail"])
            self.assertEqual(paired["unpaired"], [])

            rows = _summary_rows(out)
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                {row["pair_status"] for row in rows if row["pair_id"] == "aircraft_s3:pose_00:default"},
                {"incomplete"},
            )
            self.assertEqual(
                {row["pair_status"] for row in rows if row["pair_id"] == "aircraft_s3:pose_01:default"},
                {"incomplete"},
            )

    def test_legacy_run_without_provenance_is_evaluable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_episode(root, intents=1)
            out = root / "eval"
            self.assertEqual(_run_evaluation(root, out), 0)

            row = _summary_rows(out)[0]
            self.assertEqual(row["object_id"], "")
            self.assertEqual(row["init_pose_id"], "")
            self.assertEqual(row["condition"], "")
            self.assertEqual(row["pair_id"], "")
            self.assertEqual(row["pair_status"], "unavailable")
            self.assertEqual(len(row["gt_sha256"]), 64)

            paired = json.loads((out / "PAIR_SUMMARY.json").read_text(encoding="utf-8"))
            self.assertEqual(paired["pairs"], [])
            self.assertEqual(paired["unpaired"], ["m5_a_test_episode"])

            trace = json.loads(
                (out / "VLM_DECISION_TRACE.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertIsNone(trace["object_id"])
            self.assertIsNone(trace["pair_id"])
            self.assertEqual(trace["pair_status"], "unavailable")

    def test_metadata_wins_over_cli_and_registry_pins_the_gt_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_episode(
                root,
                name="m5_a_mug_meta",
                intents=1,
                provenance={
                    "object_id": "mug",
                    "init_pose_id": "pose_00",
                    "condition": "default",
                },
            )
            out = root / "eval"
            extra = [
                "--object-id",
                "chair",
                "--init-pose-id",
                "cli_pose",
                "--condition",
                "cli_condition",
            ]
            self.assertEqual(_run_evaluation(root, out, extra), 0)

            row = _summary_rows(out)[0]
            self.assertEqual(row["object_id"], "mug")
            self.assertEqual(row["init_pose_id"], "pose_00")
            self.assertEqual(row["condition"], "default")
            self.assertEqual(row["pair_id"], "mug:pose_00:default")
            # One A arm is an incomplete pair, not a silent "unpaired".
            self.assertEqual(row["pair_status"], "incomplete")
            expected = hashlib.sha256(
                evaluate_m5.GT_REGISTRY["mug"]["gt"].read_bytes()
            ).hexdigest()
            self.assertEqual(row["gt_sha256"], expected)

    def test_gt_metrics_are_scored_against_the_registered_object(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            episode = _make_episode(
                root,
                name="m5_b_mug_episode",
                intents=1,
                provenance={
                    "object_id": "mug",
                    "init_pose_id": "pose_00",
                    "condition": "default",
                },
            )
            clouds = episode / "clouds"
            clouds.mkdir()
            np.savez(
                clouds / "step_000.npz",
                points=np.array(
                    [[0.13, 0.0, 0.40], [0.10, 0.02, 0.39]], dtype=np.float64
                ),
            )
            out = root / "eval"
            self.assertEqual(_run_evaluation(root, out), 0)

            with (out / "GT_RECONSTRUCTION_METRICS.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["object_id"], "mug")
            expected = hashlib.sha256(
                evaluate_m5.GT_REGISTRY["mug"]["gt"].read_bytes()
            ).hexdigest()
            self.assertEqual(rows[0]["gt_sha256"], expected)
            self.assertEqual(int(rows[0]["point_count"]), 2)

    def test_recorded_pair_id_without_components_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_episode(
                root,
                name="m5_a_bad_pair",
                intents=1,
                provenance={"pair_id": "mug:pose_00:default"},
            )
            out = root / "eval"
            with self.assertRaises(SystemExit) as caught:
                _run_evaluation(root, out)
            self.assertIn("without object_id", str(caught.exception))
            self.assertFalse(out.exists())

    def test_nested_metadata_block_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            episode = _make_episode(root, name="m5_a_nested_meta", intents=1)
            report = json.loads((episode / "m4_2_loop.json").read_text(encoding="utf-8"))
            report["metadata"] = {
                "object_id": "mug",
                "init_pose_id": "pose_03",
                "condition": "nested",
            }
            _write(episode / "m4_2_loop.json", report)
            out = root / "eval"
            self.assertEqual(_run_evaluation(root, out), 0)

            row = _summary_rows(out)[0]
            self.assertEqual(row["object_id"], "mug")
            self.assertEqual(row["init_pose_id"], "pose_03")
            self.assertEqual(row["condition"], "nested")
            self.assertEqual(row["pair_id"], "mug:pose_03:nested")

    def test_cli_provenance_fills_missing_metadata_and_pairs_the_arms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _make_episode(root, name="m5_a_cli_pair", intents=1)
            _make_episode(root, name="m5_b_cli_pair", intents=1)
            out = root / "eval"
            extra = [
                "--object-id",
                "chair",
                "--init-pose-id",
                "pose_07",
                "--condition",
                "controlled",
            ]
            self.assertEqual(_run_evaluation(root, out, extra), 0)

            rows = _summary_rows(out)
            self.assertEqual({row["object_id"] for row in rows}, {"chair"})
            self.assertEqual({row["pair_id"] for row in rows}, {"chair:pose_07:controlled"})
            self.assertEqual({row["pair_status"] for row in rows}, {"complete"})
            paired = json.loads((out / "PAIR_SUMMARY.json").read_text(encoding="utf-8"))
            self.assertEqual(paired["pairs"][0]["pair_status"], "complete")
            self.assertEqual(paired["pairs"][0]["arm_counts"], {"A": 1, "B": 1})


class ProvenanceTests(unittest.TestCase):
    def test_existing_config_returns_sha_and_expanded_values(self) -> None:
        config = PROJECT_ROOT / "configs" / "completion_gate_v2_saturated.json"
        provenance = live_run.completion_v2_provenance(
            str(config), stable_rounds=2, mode="enforce"
        )
        expected = hashlib.sha256(config.read_bytes()).hexdigest()
        self.assertEqual(provenance["completion_v2_config_sha256"], expected)
        self.assertEqual(provenance["completion_v2_config_path"], str(config.resolve()))
        self.assertEqual(provenance["completion_v2_config_values_source"], "file")
        values = provenance["completion_v2_config_values"]
        self.assertEqual(values["min_surface_voxels"], 1200.0)
        self.assertEqual(values["version"], "m5.completion.v2")
        self.assertEqual(values["stable_rounds"], 2)
        # A "saturated" filename is explicitly not a main-protocol config.
        self.assertEqual(provenance["protocol_status"], "exploratory")
        self.assertIn("saturated", provenance["protocol_status_reason"])

    def test_missing_config_is_unavailable_and_does_not_raise(self) -> None:
        missing = PROJECT_ROOT / "configs" / "definitely_missing_gate.json"
        provenance = live_run.completion_v2_provenance(
            str(missing), stable_rounds=2, mode="enforce"
        )
        self.assertEqual(provenance["completion_v2_config_sha256"], "unavailable")
        self.assertEqual(provenance["completion_v2_config_values"], "unavailable")
        self.assertEqual(provenance["protocol_status"], "exploratory")
        self.assertIsNotNone(provenance["completion_v2_config_error"])

    def test_code_manifest_covers_the_six_modules(self) -> None:
        manifest = live_run.code_manifest()
        self.assertEqual(len(manifest), 6)
        self.assertIn("agent_harness/scan_loop_v2.py", manifest)
        self.assertIn("scripts/run_m4_2_live_scan.py", manifest)
        for digest in manifest.values():
            self.assertTrue(digest == "unavailable" or len(digest) == 64)

    def test_runtime_harness_config_replaces_stale_yaml_labels(self) -> None:
        config = live_run.HarnessConfig.load(str(PROJECT_ROOT / "configs" / "m3_agent.yaml"))
        policy = type(
            "CoarseToFinePolicy", (), {"name": "coarse_to_fine[global_vlm[off]]"}
        )()
        fallback = type("GreedySnapshotPolicy", (), {})()
        block = live_run._runtime_harness_config(config, policy, fallback)
        self.assertEqual(block["policy_type"], "CoarseToFinePolicy")
        self.assertEqual(block["policy_name"], "coarse_to_fine[global_vlm[off]]")
        self.assertEqual(
            block["sections"]["decision_loop"]["options"]["fallback_policy"],
            "GreedySnapshotPolicy",
        )
        self.assertIn("policy_type", block["runtime_overrides"])
        # The YAML template is not mutated by the serializer.
        self.assertEqual(config.policy_type, "legacy_greedy")


if __name__ == "__main__":
    unittest.main()
