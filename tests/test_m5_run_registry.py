"""M5 run registry / artifact paths -- temp dirs only, no Isaac, no API.

Pins the three recording-only additions to ``scripts/run_m4_2_live_scan.py``:

1. a run without ``--session-root`` keeps its session inside the episode dir;
2. the loop report's ``artifacts`` block is absolute and honest about
   directories that were never written (``null``, not a fabricated path);
3. ``runs/registry.jsonl`` is append-only and records ``null`` for missing
   values instead of ``0`` or a guessed default.

Nothing here imports Isaac or touches the checked-in ``runs/`` tree.
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_m4_2_live_scan import (  # noqa: E402
    REGISTRY_FIELDS,
    RUN_REGISTRY_PATH,
    append_run_registry,
    artifacts_manifest,
    registry_row,
    resolve_session_root,
)

ARTIFACT_FIELDS = (
    "episode_dir",
    "session_dir",
    "vlm_dir",
    "clouds_dir",
    "gui_shots_dir",
    "live_attachments_dir",
)


class SessionRootTest(unittest.TestCase):
    def test_default_session_root_lives_inside_episode_dir(self):
        with tempfile.TemporaryDirectory() as raw:
            episode = pathlib.Path(raw) / "runs" / "m4_2" / "m5_label_20261127_000000"
            episode.mkdir(parents=True)

            root = resolve_session_root(episode, None, "runs/m3_2_2")

            self.assertEqual(root, episode / "session")
            self.assertEqual(root.parent, episode)
            self.assertNotEqual(root, PROJECT_ROOT / "runs" / "m3_2_2")

    def test_explicit_session_root_keeps_historical_location(self):
        root = resolve_session_root(
            pathlib.Path("ignored-episode"), "runs/custom_session", "runs/custom_session"
        )
        self.assertEqual(root, PROJECT_ROOT / "runs" / "custom_session")

    def test_registry_path_is_runs_registry_jsonl(self):
        self.assertEqual(RUN_REGISTRY_PATH, PROJECT_ROOT / "runs" / "registry.jsonl")


class ArtifactsManifestTest(unittest.TestCase):
    def test_fields_are_complete_and_absolute(self):
        with tempfile.TemporaryDirectory() as raw:
            episode = pathlib.Path(raw) / "episode"
            (episode / "vlm" / "step_000").mkdir(parents=True)
            (episode / "clouds").mkdir()
            (episode / "gui_shots").mkdir()
            (episode / "live_attachments").mkdir()
            session = episode / "session" / "scan_session" / "run_ep" / "ep"
            session.mkdir(parents=True)

            artifacts = artifacts_manifest(episode, session)

            self.assertEqual(set(artifacts), set(ARTIFACT_FIELDS))
            self.assertEqual(list(artifacts), list(ARTIFACT_FIELDS))
            for name, value in artifacts.items():
                self.assertIsNotNone(value, name)
                self.assertTrue(pathlib.Path(value).is_absolute(), name)
                self.assertTrue(pathlib.Path(value).is_dir(), name)
            self.assertEqual(artifacts["episode_dir"], str(episode.resolve()))
            self.assertEqual(artifacts["session_dir"], str(session.resolve()))
            self.assertEqual(artifacts["vlm_dir"], str((episode / "vlm").resolve()))

    def test_unwritten_directories_are_null(self):
        with tempfile.TemporaryDirectory() as raw:
            episode = pathlib.Path(raw) / "episode"
            episode.mkdir()

            artifacts = artifacts_manifest(episode, None)

            self.assertEqual(artifacts["episode_dir"], str(episode.resolve()))
            for name in ARTIFACT_FIELDS[1:]:
                self.assertIsNone(artifacts[name], name)


class RunRegistryTest(unittest.TestCase):
    def test_append_keeps_existing_lines_untouched(self):
        with tempfile.TemporaryDirectory() as raw:
            path = pathlib.Path(raw) / "runs" / "registry.jsonl"
            path.parent.mkdir(parents=True)
            historical = json.dumps({"utc": "2026-11-26T00:00:00Z", "label": "old"})
            path.write_text(historical + "\n", encoding="utf-8")

            first = registry_row(
                utc="2026-11-27T10:00:00Z",
                label="m5_a",
                episode_id="m5_a_20261127_100000",
                episode_dir=str(pathlib.Path(raw) / "runs" / "m4_2" / "m5_a_20261127_100000"),
                policy="deepseek_vlm[off]",
                model="deepseek-flash",
                thinking_level="off",
                max_steps=3,
                steps_run=2,
                termination="STOP_BUDGET",
                protocol_status="exploratory",
                code_manifest_hash="abc123",
                api_calls=2,
                wall_s=12.5,
                harness_config_path="D:/isaac/embodied_ai/configs/m3_agent.yaml",
            )
            second = registry_row(
                utc="2026-11-27T10:05:00Z", label="m5_b", episode_id="m5_b_20261127_100500"
            )

            self.assertTrue(append_run_registry(path, first))
            self.assertTrue(append_run_registry(path, second))

            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0], historical)
            self.assertEqual(json.loads(lines[1])["label"], "m5_a")
            self.assertEqual(json.loads(lines[2])["label"], "m5_b")
            self.assertIsNone(json.loads(lines[1])["session_dir"])

    def test_missing_values_are_null_not_zero(self):
        row = registry_row(label="only_label")

        self.assertEqual(list(row), list(REGISTRY_FIELDS))
        self.assertEqual(row["label"], "only_label")
        for name in REGISTRY_FIELDS:
            if name == "label":
                continue
            self.assertIsNone(row[name], name)
        # Explicitly check the numeric trap: absent is null, not a placeholder.
        self.assertIsNone(row["max_steps"])
        self.assertIsNone(row["steps_run"])
        self.assertIsNone(row["api_calls"])
        self.assertIsNone(row["wall_s"])

    def test_write_failure_returns_false_and_keeps_running(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = pathlib.Path(raw) / "registry.jsonl"
            directory.mkdir()
            output = io.StringIO()

            with contextlib.redirect_stdout(output):
                ok = append_run_registry(directory, registry_row(label="broken"))

            self.assertFalse(ok)
            self.assertIn("run registry append failed", output.getvalue())


if __name__ == "__main__":
    unittest.main()
