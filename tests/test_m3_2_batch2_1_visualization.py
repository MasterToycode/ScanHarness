"""Tests for scripts/plot_candidates_3views.py (M3-2.1 candidate visualization).

Covered:
* CLI smoke run on the real Batch2 episode (rounds 1,2,3 + surface npz):
  exit code 0, PNG files exist with the documented names, > 10 KB, dpi >= 150.
* Missing ``decisions/`` directory and missing round file: exit code 2,
  warning on stderr, no traceback, no PNG written.
* Missing surface npz: exit code 2, warning, no traceback.
* Round with an empty candidate pool still renders (warning, exit code 0).
* Multiple ``--episode`` arguments land in per-episode subdirectories.
* Pure helpers: round parsing, deterministic surface subsampling, and round
  payload extraction against the real ``round_001.json``.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "plot_candidates_3views.py"
EPISODE = REPO_ROOT / "runs" / "m3_2_batch2" / "batch2_mock12b_20261116_211140"
SURFACE_NPZ = REPO_ROOT / "runs" / "m3_2_batch2" / "mock12b_surface.npz"
MIN_PNG_BYTES = 10 * 1024


def load_script_module():
    spec = importlib.util.spec_from_file_location("plot_candidates_3views", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_script(args: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def png_dpi(path: Path) -> float:
    with Image.open(path) as image:
        dpi = image.info.get("dpi") or (0.0, 0.0)
    return float(dpi[0])


class HelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_script_module()

    def test_parse_rounds(self) -> None:
        self.assertEqual(self.module.parse_rounds("1"), [1])
        self.assertEqual(self.module.parse_rounds(" 1, 2 ,3 "), [1, 2, 3])
        self.assertEqual(self.module.parse_rounds("3,3,1"), [3, 1])
        for bad in ("", "0", "-1", "1,x", "one"):
            with self.assertRaises(ValueError, msg=f"--rounds {bad!r} should fail"):
                self.module.parse_rounds(bad)

    def test_surface_subsample_is_deterministic_and_capped(self) -> None:
        points = np.arange(3000, dtype=float).reshape(1000, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "surface.npz"
            np.savez(path, points=points)
            first = self.module.load_surface_points(path, max_points=200)
            second = self.module.load_surface_points(path, max_points=200)
        self.assertEqual(first.shape, (200, 3))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[1], points[5])

    def test_surface_npz_without_known_key_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            np.savez(path, verts=np.zeros((4, 3)))
            with self.assertRaises(ValueError):
                self.module.load_surface_points(path, max_points=10)

    def test_extract_real_round_001(self) -> None:
        payload = json.loads((EPISODE / "decisions" / "round_001.json").read_text(encoding="utf-8"))
        info = self.module.extract_round(payload)
        records = info["records"]
        self.assertEqual(len(records), 72)
        self.assertEqual(info["skipped"], 0)
        self.assertEqual(info["step_number"], 1)
        self.assertEqual(info["selected"], "gc_pool_m2b1_section_x+0.00_s-1")
        self.assertEqual(sum(1 for r in records if r["feasible"] is True), 41)
        self.assertEqual(sum(1 for r in records if r["feasible"] is False), 7)
        self.assertEqual(sum(1 for r in records if r["feasible"] is None), 24)
        self.assertEqual(
            sorted({r["source"] for r in records}),
            ["direction_gap", "frontier_expand", "reliability_review", "under_sampled_fill"],
        )
        first = records[0]
        self.assertEqual(first["candidate_id"], "gc_pool_m2b1_section_x+0.00_s-1")
        np.testing.assert_allclose(first["position"], [0.09, -0.68, 0.70], atol=1e-9)
        np.testing.assert_allclose(info["robot"], [1.3865921, 0.0054915, 0.2400003], atol=1e-6)


class CliSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not EPISODE.is_dir() or not (EPISODE / "decisions" / "round_001.json").is_file():
            raise unittest.SkipTest(f"real Batch2 episode missing: {EPISODE}")
        if not SURFACE_NPZ.is_file():
            raise unittest.SkipTest(f"surface npz missing: {SURFACE_NPZ}")

    def test_three_rounds_with_surface(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "viz"
            started = time.perf_counter()
            result = run_script([
                "--episode", str(EPISODE),
                "--out", str(out_dir),
                "--rounds", "1,2,3",
                "--surface-npz", str(SURFACE_NPZ),
            ])
            elapsed = time.perf_counter() - started
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            produced = sorted(path.name for path in out_dir.iterdir())
            expected = sorted(
                name
                for number in (1, 2, 3)
                for name in (f"candidates_round_{number:03d}.png", f"candidates_3d_round_{number:03d}.png")
            )
            self.assertEqual(produced, expected)
            for name in expected:
                path = out_dir / name
                self.assertGreater(path.stat().st_size, MIN_PNG_BYTES, msg=name)
                self.assertGreaterEqual(png_dpi(path), 150.0, msg=name)
            self.assertLess(elapsed, 30.0, msg=f"smoke run took {elapsed:.2f}s (> 30 s)")

    def test_missing_decisions_directory_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "episode_without_decisions"
            episode.mkdir()
            (episode / "batch2_loop.json").write_text("{}", encoding="utf-8")
            out_dir = Path(tmp) / "out"
            result = run_script(["--episode", str(episode), "--out", str(out_dir)])
            self.assertEqual(result.returncode, 2)
            self.assertIn("[warn]", result.stderr)
            self.assertIn("decisions", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(out_dir.exists() and any(out_dir.iterdir()))

    def test_missing_round_file_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            result = run_script(["--episode", str(EPISODE), "--out", str(out_dir), "--rounds", "1,99"])
            self.assertEqual(result.returncode, 2)
            self.assertIn("round_099.json", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(out_dir.exists() and any(out_dir.iterdir()))

    def test_missing_surface_npz_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            result = run_script([
                "--episode", str(EPISODE),
                "--out", str(out_dir),
                "--surface-npz", str(Path(tmp) / "absent.npz"),
            ])
            self.assertEqual(result.returncode, 2)
            self.assertIn("surface npz not found", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(out_dir.exists() and any(out_dir.iterdir()))

    def test_empty_candidate_pool_still_renders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "synthetic_episode"
            (episode / "decisions").mkdir(parents=True)
            payload = {
                "loop_version": "m3-2.batch2.loop.1",
                "step": {"step": 1, "map_version_before": 1, "map_version_after": 2,
                         "candidate_id": None},
                "context": {},
                "candidate_pool": {"candidates": []},
            }
            (episode / "decisions" / "round_001.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            out_dir = Path(tmp) / "out"
            result = run_script(["--episode", str(episode), "--out", str(out_dir)])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("no candidates", result.stderr)
            self.assertEqual(
                sorted(path.name for path in out_dir.iterdir()),
                ["candidates_3d_round_001.png", "candidates_round_001.png"],
            )
            for path in out_dir.iterdir():
                self.assertGreater(path.stat().st_size, MIN_PNG_BYTES, msg=path.name)

    def test_multiple_episodes_use_subdirectories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            result = run_script([
                "--episode", str(EPISODE),
                "--episode", str(EPISODE),
                "--out", str(out_dir),
                "--rounds", "1",
            ])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            subdirs = sorted(path.name for path in out_dir.iterdir() if path.is_dir())
            self.assertEqual(subdirs, [EPISODE.name, f"{EPISODE.name}_2"])
            for subdir in subdirs:
                png = out_dir / subdir / "candidates_round_001.png"
                self.assertGreater(png.stat().st_size, MIN_PNG_BYTES)


if __name__ == "__main__":
    unittest.main()
