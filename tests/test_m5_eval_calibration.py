"""Tests for the M5 evaluation calibration: cost axis, one ruler, explicit poses.

Five properties, each guarding a way the round-2 numbers could be wrong while
still looking plausible:

1. the ruler scores a known synthetic sphere sanely and two runs of the same
   inputs are byte-identical;
2. the action/call mapping never charges the 0-action frame a model call;
3. every queued cell passes an explicit, distinct spawn triple (p0 stays the
   historical default);
4. voxelisation is order-independent but grid-dependent -- same grid twice gives
   the same number, a different origin or resolution does not;
5. R@1%L follows the object's scale: the same absolute error is judged
   differently for a small and a large GT.

No Isaac, no API, no writes under ``runs/``: every episode here is a temporary
directory built by the test itself.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_budget_curve import (  # noqa: E402
    api_calls_before,
    api_calls_by_step,
    cloud_convention,
    episode_clouds,
)
from scripts.evaluate_clouds import (  # noqa: E402
    RECALL_TOLERANCE_M,
    git_commit,
    gt_diagonal_m,
    scale_tolerance_m,
    tolerance_label,
    voxel_recall_precision,
)
from scripts.run_round2_queue import (  # noqa: E402
    HISTORICAL_SPAWN,
    POSES,
    SPAWN_FLAGS,
    Cell,
    spawn_args,
    spawn_triple,
)

CLOUDS_SCRIPT = ROOT / "scripts" / "evaluate_clouds.py"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _unit_sphere_points(count: int) -> np.ndarray:
    """Fibonacci-sphere directions; the same array scaled gives aligned points."""

    index = np.arange(count, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * index / float(count))
    theta = np.pi * (1.0 + 5.0**0.5) * index
    return np.stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1
    )


def _icosphere(radius: float):
    import trimesh

    return trimesh.creation.icosphere(subdivisions=3, radius=float(radius))


def _run_clouds(args: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [sys.executable, str(CLOUDS_SCRIPT), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"evaluate_clouds.py failed with {result.returncode}\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
    return result


def _fake_episode(root: pathlib.Path, name: str, clouds: list[str], vlm_steps: list[int]) -> pathlib.Path:
    """Minimal episode tree: clouds/<stem>.npz plus vlm/step_NNN/attempt_NN."""

    episode = root / name
    (episode / "clouds").mkdir(parents=True)
    for stem in clouds:
        points = np.zeros((3, 3), dtype=np.float64) + float(len(stem))
        np.savez(episode / "clouds" / f"{stem}.npz", points=points)
    for step in vlm_steps:
        (episode / "vlm" / f"step_{step:03d}" / "attempt_00").mkdir(parents=True)
    return episode


# --------------------------------------------------------------------------- #
# 1. the ruler
# --------------------------------------------------------------------------- #
class RulerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sphere_scores_sanely_and_reproduces_byte_for_byte(self) -> None:
        radius = 0.1
        offset = 0.005  # every cloud point sits 5 mm outside the GT surface
        mesh = _icosphere(radius)
        gt_path = self.root / "sphere.obj"
        mesh.export(gt_path)

        directions = _unit_sphere_points(4000)
        cloud = directions * (radius + offset)
        other = directions * (radius + 0.020)
        cloud_path = self.root / "cloud.npz"
        other_path = self.root / "cloud2.npz"
        empty_path = self.root / "cloud_empty.npz"
        np.savez(cloud_path, points=cloud)
        np.savez(other_path, points=other)
        np.savez(empty_path, points=np.zeros((0, 3), dtype=np.float64))

        first = self.root / "first.json"
        second = self.root / "second.json"
        for out in (first, second):
            _run_clouds(
                [
                    "--cloud",
                    str(cloud_path),
                    str(other_path),
                    str(empty_path),
                    "--gt-mesh",
                    str(gt_path),
                    "--gt-samples",
                    "2000",
                    "--out",
                    str(out),
                ]
            )

        self.assertEqual(
            first.read_bytes(),
            second.read_bytes(),
            "the same inputs must produce byte-identical JSON",
        )
        self.assertEqual(
            first.with_suffix(".csv").read_bytes(),
            second.with_suffix(".csv").read_bytes(),
            "the CSV must be reproducible too",
        )

        payload = json.loads(first.read_text(encoding="utf-8"))
        row = payload["rows"][0]
        self.assertEqual(row["points"], cloud.shape[0])
        self.assertGreaterEqual(row["recall_2cm"], 0.999)
        self.assertGreaterEqual(row["precision_2cm"], 0.99)
        self.assertGreaterEqual(row["f1_2cm"], 0.99)
        self.assertGreater(row["chamfer_l1_m"], 0.003)
        self.assertLess(row["chamfer_l1_m"], 0.007)
        # the median GT->cloud gap is the 5 mm radial offset plus the angular
        # sampling gap of a 4000-point sphere, so it sits just above 5 mm
        self.assertGreaterEqual(row["gt_to_recon_p50_m"], offset - 1e-9)
        self.assertLess(row["gt_to_recon_p50_m"], 0.008)
        self.assertAlmostEqual(row["recon_to_gt_p50_m"], offset, delta=1e-3)

        # provenance: every number carries its ruler
        self.assertEqual(row["gt_samples"], 2000)
        self.assertEqual(row["seed"], 0)
        self.assertEqual(row["voxel_size_m"], 0.005)
        self.assertEqual(row["gt_sha256"], hashlib.sha256(gt_path.read_bytes()).hexdigest())
        self.assertEqual(
            row["cloud_sha256"],
            hashlib.sha256(np.ascontiguousarray(cloud, dtype=np.float64).tobytes()).hexdigest(),
        )
        self.assertIn(row["git_commit"], (git_commit(), "unavailable"))
        self.assertTrue(row["git_commit"])

        # one ruler for every cloud in one call: the 20 mm cloud must not get a
        # different sample set, grid origin or threshold than the 5 mm one
        second_row = payload["rows"][1]
        for field in ("gt_sha256", "gt_samples", "seed", "voxel_size_m", "tau_1pctL_m", "gt_path"):
            self.assertEqual(row[field], second_row[field], field)
        for axis in ("voxel_origin_x", "voxel_origin_y", "voxel_origin_z"):
            self.assertEqual(row[axis], second_row[axis], axis)
        # ... and it is scored worse, as its larger error should be
        self.assertLess(second_row["recall_2cm"], row["recall_2cm"])

        # an empty cloud is "no answer", not a score of zero
        empty_row = payload["rows"][2]
        self.assertEqual(empty_row["points"], 0)
        self.assertEqual(empty_row["availability"], "empty_cloud")
        self.assertIsNone(empty_row["recall_2cm"])
        self.assertIsNone(empty_row["chamfer_l1_m"])
        self.assertIsNone(empty_row["voxel_precision"])

    def test_2cm_tolerance_is_the_registered_constant(self) -> None:
        self.assertEqual(RECALL_TOLERANCE_M, 0.02)
        self.assertEqual(tolerance_label(0.02), "0.02m")


# --------------------------------------------------------------------------- #
# 2. action / api-call mapping
# --------------------------------------------------------------------------- #
class ActionMappingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_h_arm_post_action_clouds(self) -> None:
        episode = _fake_episode(
            self.root,
            "fake_H",
            clouds=["initial", "step_000", "step_001"],
            vlm_steps=[0],
        )
        self.assertEqual(cloud_convention(episode), "post_action")
        clouds = episode_clouds(episode)
        self.assertTrue(clouds.has_zero_action_frame)
        self.assertEqual([row.cloud for row in clouds.rows], ["initial", "step_000", "step_001"])
        self.assertEqual([row.actions for row in clouds.rows], [0, 1, 2])
        self.assertEqual([row.step for row in clouds.rows], [-1, 0, 1])

        calls = api_calls_by_step(episode, {})
        self.assertEqual(calls, {0: 1})
        actions = [row.actions for row in clouds.rows]
        self.assertEqual([api_calls_before(calls, a) for a in actions], [0, 1, 1])

    def test_h_arm_gaps_use_cloud_ordinal(self) -> None:
        # a decision step that never executed writes no cloud: 0, 1, 3 exist
        episode = _fake_episode(
            self.root,
            "fake_H_gap",
            clouds=["initial", "step_000", "step_001", "step_003"],
            vlm_steps=[1, 2, 3],
        )
        clouds = episode_clouds(episode)
        self.assertEqual([row.step for row in clouds.rows], [-1, 0, 1, 3])
        self.assertEqual([row.actions for row in clouds.rows], [0, 1, 2, 3])
        calls = api_calls_by_step(episode, {})
        self.assertEqual(calls, {1: 1, 2: 1, 3: 1})
        # the call that chose action 1 happened after the 2-action cloud's action
        self.assertEqual(api_calls_before(calls, 0), 0)
        self.assertEqual(api_calls_before(calls, 2), 1)

    def test_d_arm_pre_action_clouds(self) -> None:
        episode = _fake_episode(
            self.root,
            "fake_D",
            clouds=["step_000", "step_001", "step_002"],
            vlm_steps=[0, 1, 2],
        )
        (episode / "direct_loop.json").write_text("{}", encoding="utf-8")
        self.assertEqual(cloud_convention(episode), "pre_action")
        clouds = episode_clouds(episode)
        self.assertTrue(clouds.has_zero_action_frame)
        self.assertEqual([row.actions for row in clouds.rows], [0, 1, 2])
        calls = api_calls_by_step(episode, {})
        self.assertEqual(calls, {0: 1, 1: 1, 2: 1})
        self.assertEqual([api_calls_before(calls, a) for a in (0, 1, 2)], [0, 1, 2])

    def test_zero_action_frame_never_claims_a_call(self) -> None:
        for arm, clouds, vlm in (
            ("H", ["initial", "step_000"], [0, 1]),
            ("D", ["step_000", "step_001"], [0, 1]),
        ):
            episode = _fake_episode(
                self.root, f"fake_{arm}_calls", clouds=clouds, vlm_steps=vlm
            )
            if arm == "D":
                (episode / "direct_loop.json").write_text("{}", encoding="utf-8")
            calls = api_calls_by_step(episode, {})
            for row in episode_clouds(episode).rows:
                spent = api_calls_before(calls, row.actions)
                if row.actions == 0:
                    self.assertEqual(spent, 0, f"{arm}: 0 actions cannot have spent a call")

    def test_missing_zero_action_frame_is_reported_not_invented(self) -> None:
        episode = _fake_episode(
            self.root, "fake_D_late", clouds=["step_001", "step_002"], vlm_steps=[1, 2]
        )
        (episode / "direct_loop.json").write_text("{}", encoding="utf-8")
        clouds = episode_clouds(episode)
        self.assertFalse(clouds.has_zero_action_frame)
        self.assertEqual([row.actions for row in clouds.rows], [1, 2])

    def test_unknown_arm_is_refused(self) -> None:
        episode = _fake_episode(self.root, "fake_unknown", clouds=["step_000"], vlm_steps=[])
        with self.assertRaises(SystemExit):
            cloud_convention(episode)


# --------------------------------------------------------------------------- #
# 3. explicit spawn poses in the queue
# --------------------------------------------------------------------------- #
class QueueSpawnTest(unittest.TestCase):
    def _command(self, arm: str, pose: str, object_id: str = "mug") -> list[str]:
        return Cell(arm=arm, object_id=object_id, pose=pose, model_key="gpt6").command()

    def test_three_poses_are_distinct_and_match_the_table(self) -> None:
        seen: dict[str, tuple[float, float, float]] = {}
        for pose in sorted(POSES):
            triple = spawn_triple(self._command("H", pose))
            self.assertIsNotNone(triple, f"{pose}: spawn flags missing")
            parsed = tuple(float(value) for value in triple)
            self.assertEqual(parsed, POSES[pose])
            seen[pose] = parsed
        self.assertEqual(len({value for value in seen.values()}), 3)

    def test_p0_is_the_historical_default(self) -> None:
        self.assertEqual(POSES["p0"], HISTORICAL_SPAWN)
        self.assertEqual(POSES["p0"], (1.35, 0.0, 180.0))
        command = self._command("H", "p0")
        self.assertEqual(
            tuple(float(value) for value in spawn_triple(command)), (1.35, 0.0, 180.0)
        )
        self.assertEqual(spawn_args("p0"), ["--spawn-x", "1.35", "--spawn-y", "0.0", "--spawn-yaw-deg", "180.0"])

    def test_both_arms_pass_all_three_flags_once(self) -> None:
        for arm in ("H", "D"):
            for pose in sorted(POSES):
                command = self._command(arm, pose, object_id="chair")
                for flag in SPAWN_FLAGS:
                    self.assertEqual(command.count(flag), 1, f"{arm}/{pose}: {flag}")
                    self.assertNotIn(flag, command[:2], "flags belong to the entry script args")
                pose_index = command.index("--init-pose-id")
                self.assertEqual(command[pose_index + 1], pose)

    def test_unknown_pose_is_rejected_at_construction(self) -> None:
        with self.assertRaises(ValueError):
            Cell(arm="H", object_id="mug", pose="p9", model_key="gpt6")
        with self.assertRaises(ValueError):
            spawn_args("p9")


# --------------------------------------------------------------------------- #
# 4. voxelisation is stable per grid and sensitive to the grid
# --------------------------------------------------------------------------- #
class VoxelGridTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.gt = rng.uniform(0.0, 1.0, size=(2000, 3))
        self.cloud = rng.uniform(0.0, 1.0, size=(2000, 3))
        self.grid = {"origin": [0.0, 0.0, 0.0], "voxel_size": 0.05}

    def test_same_grid_twice_is_identical(self) -> None:
        first = voxel_recall_precision(self.cloud, self.gt, **self.grid)
        second = voxel_recall_precision(self.cloud, self.gt, **self.grid)
        self.assertEqual(first, second)
        self.assertGreater(first["voxel_gt_count"], 0)
        self.assertGreater(first["voxel_cloud_count"], 0)
        self.assertLessEqual(first["voxel_hit"], first["voxel_gt_count"])

    def test_different_origin_changes_the_result(self) -> None:
        base = voxel_recall_precision(self.cloud, self.gt, **self.grid)
        shifted = voxel_recall_precision(
            self.cloud, self.gt, origin=[0.025, 0.025, 0.025], voxel_size=0.05
        )
        self.assertNotEqual(base, shifted)

    def test_different_resolution_changes_the_result(self) -> None:
        base = voxel_recall_precision(self.cloud, self.gt, **self.grid)
        coarse = voxel_recall_precision(self.cloud, self.gt, origin=[0.0, 0.0, 0.0], voxel_size=0.1)
        self.assertNotEqual(base["voxel_gt_count"], coarse["voxel_gt_count"])
        self.assertNotEqual(base, coarse)

    def test_empty_cloud_is_zero_recall_and_unknown_precision(self) -> None:
        empty = np.zeros((0, 3), dtype=np.float64)
        result = voxel_recall_precision(empty, self.gt, **self.grid)
        self.assertEqual(result["voxel_recall"], 0.0)
        self.assertIsNone(result["voxel_precision"])


# --------------------------------------------------------------------------- #
# 5. R@1%L follows the object's scale
# --------------------------------------------------------------------------- #
class ScaleToleranceTest(unittest.TestCase):
    def test_one_percent_diagonal_halves_with_the_object(self) -> None:
        small = _icosphere(0.05)
        large = _icosphere(0.10)
        tau_small = scale_tolerance_m(small)
        tau_large = scale_tolerance_m(large)
        self.assertAlmostEqual(gt_diagonal_m(large), 2.0 * gt_diagonal_m(small), places=12)
        self.assertAlmostEqual(tau_large, 2.0 * tau_small, places=12)
        self.assertNotEqual(tolerance_label(tau_small), tolerance_label(tau_large))

    def test_same_absolute_error_is_judged_differently(self) -> None:
        from offline_eval.metrics import evaluate_cloud

        directions = _unit_sphere_points(3000)
        error = 0.0025  # 2.5 mm outside the surface, identical for both objects
        verdicts: dict[float, float] = {}
        for radius in (0.05, 0.10):
            mesh = _icosphere(radius)
            samples = directions * radius
            cloud = directions * (radius + error)
            tau = scale_tolerance_m(mesh)
            metrics = evaluate_cloud(cloud, mesh=mesh, samples=samples, tolerances=(tau,))
            verdicts[radius] = metrics["recall"][tolerance_label(tau)]
        # 2.5 mm is 1.4x the small object's 1%L but only 0.7x the large one's
        self.assertEqual(verdicts[0.05], 0.0)
        self.assertEqual(verdicts[0.10], 1.0)


if __name__ == "__main__":
    unittest.main()
