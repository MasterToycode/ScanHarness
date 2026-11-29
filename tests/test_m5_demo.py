"""Real-only launcher tests: no SimulationApp, API, recorded clouds or visible windows."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import demo_m5
from run_m4_2_live_scan import _build_parser, _harness_config, _publish_cloud
from live_cloud_viewer import load_live_cloud


class M5DemoTests(unittest.TestCase):
    def test_only_real_pipeline_no_step_cap(self):
        command = demo_m5.scan_command(demo_m5.DEMO_ROOT / "test_real")
        args = _build_parser().parse_args(command[3:])
        self.assertEqual(args.policy, "generic_c2f")
        self.assertTrue(args.gui)
        self.assertEqual(args.max_steps, 0)
        self.assertEqual(args.completion_v2_mode, "enforce")
        self.assertFalse(args.tools)
        self.assertEqual(args.wall_clock_budget_s, 2400)
        self.assertFalse(Path(args.session_root).is_absolute())
        self.assertFalse(Path(args.memory_root).is_absolute())
        config = _harness_config(args)
        self.assertTrue(config.session_enabled)
        self.assertTrue(str(config.memory_root).startswith("runs"))
        for file in (args.completion_gate_config, args.completion_v2_config):
            self.assertTrue(Path(file).is_file())

    def test_new_run_has_empty_live_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(demo_m5, "DEMO_ROOT", root), patch.object(demo_m5, "CURRENT", root / "current.json"):
                first, second = demo_m5.new_run(), demo_m5.new_run()
                self.assertNotEqual(first, second)
                self.assertEqual(list((second / "live_cloud").iterdir()), [])
                pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
                self.assertEqual(pointer["mode"], "LIVE_REAL_API")
                self.assertEqual(pointer["run_dir"], str(second))

    def test_first_capture_published_as_frame_one(self):
        import numpy as np
        points = np.array([[0., 0., .5], [.1, 0., .6]], dtype=np.float64)
        with tempfile.TemporaryDirectory() as temp:
            _publish_cloud(points, payload={"step":-1, "capture_index":1, "action":"INITIAL_CAPTURE", "map_version":1}, out_dir=Path(temp))
            frame = load_live_cloud(Path(temp) / "latest_cloud.npz")
            self.assertEqual(frame.frame_id, 1)
            self.assertIn("LIVE capture1", frame.view_id)
            self.assertIn("INITIAL_CAPTURE", frame.view_id)
            np.testing.assert_allclose(frame.points, points)

    def test_no_replay_or_mock_interface(self):
        self.assertFalse(hasattr(demo_m5, "REPLAY"))
        self.assertFalse(hasattr(demo_m5, "replay_clouds"))
        with self.assertRaises(SystemExit):
            demo_m5.main(["replay"])
        with self.assertRaises(SystemExit):
            demo_m5.main(["scan", "--mock"])

    def test_cancellation_starts_nothing(self):
        with patch("builtins.input", return_value="CANCEL"), patch.object(demo_m5, "existing_isaac_pids", return_value=[]), patch.object(demo_m5, "new_run") as new, patch.object(demo_m5, "start_viewer") as viewer, patch.object(demo_m5.subprocess, "call") as call:
            self.assertEqual(demo_m5.main(["scan"]), 0)
            new.assert_not_called()
            viewer.assert_not_called()
            call.assert_not_called()

    def test_viewer_refuses_non_live_pointer(self):
        with tempfile.TemporaryDirectory() as temp:
            pointer = Path(temp) / "current.json"
            pointer.write_text(json.dumps({"mode":"REPLAY"}), encoding="utf-8")
            with patch.object(demo_m5, "CURRENT", pointer), patch.object(demo_m5.subprocess, "call") as call:
                self.assertEqual(demo_m5.main(["viewer"]), 2)
                call.assert_not_called()

    def test_viewer_refuses_old_real_run_without_its_process(self):
        with tempfile.TemporaryDirectory() as temp:
            pointer = Path(temp) / "current.json"
            pointer.write_text(json.dumps({"mode":demo_m5.MODE,"run_dir":temp,"live_cloud_dir":temp}), encoding="utf-8")
            with patch.object(demo_m5, "CURRENT", pointer), patch.object(demo_m5, "existing_isaac_pids", return_value=[]), patch.object(demo_m5.subprocess, "call") as call:
                self.assertEqual(demo_m5.main(["viewer"]), 2)
                call.assert_not_called()

    def test_complete_needs_v2_and_first_render_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            episode = run / "episodes" / "current_episode"
            (episode / "clouds").mkdir(parents=True)
            (episode / "clouds" / "initial.npz").touch()
            report = {"termination":{"code":"STOP_COMPLETE"},"vlm":{"calls":20}}
            path = episode / "m4_2_loop.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(demo_m5.verify_finished_run(run), 2)
            report["completion_v2_gate"] = {"reports":[{"status":"COMPLETE","allowed":True}]}
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(demo_m5.verify_finished_run(run), 2)
            (run / "open3d_test.log").write_text("[viewer-rendered] frame=1 view=LIVE capture1 [INITIAL_CAPTURE] points=10\n", encoding="utf-8")
            self.assertEqual(demo_m5.verify_finished_run(run), 0)
            summary = json.loads((run / "demo_acceptance.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["viewer_rendered_initial"])
            self.assertTrue(summary["v2_gate_complete"])

    def test_check_never_launches_or_writes(self):
        with patch.object(demo_m5, "new_run") as new, patch.object(demo_m5, "start_viewer") as viewer, patch.object(demo_m5.subprocess, "call") as call:
            self.assertEqual(demo_m5.main(["scan", "--check"]), 0)
            new.assert_not_called()
            viewer.assert_not_called()
            call.assert_not_called()

    def test_budget_is_not_accepted_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            episode = run / "episodes" / "current_episode"
            episode.mkdir(parents=True)
            (episode / "m4_2_loop.json").write_text(json.dumps({"termination":{"code":"STOP_BUDGET"},"vlm":{"calls":20}}), encoding="utf-8")
            self.assertEqual(demo_m5.verify_finished_run(run), 2)
            self.assertFalse(json.loads((run / "demo_acceptance.json").read_text(encoding="utf-8"))["accepted_complete"])


if __name__ == "__main__":
    unittest.main()
