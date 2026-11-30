"""The physics columns of ``scripts/evaluate_clouds.py`` (the M5 offline ruler).

The online passive monitor writes one ``physics.jsonl`` line per executed step;
this test pins how the offline evaluator turns those lines into three row
columns, because a wrong window would silently mis-attribute a collision to the
neighbouring cloud.

No Isaac and no API: every episode here is a temporary directory and the GT is a
hand-written box mesh, so the numbers asserted below are the only inputs.
"""

from __future__ import annotations

import csv
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_clouds.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_clouds import (  # noqa: E402
    PHYSICS_EPS_M,
    PHYSICS_RADII_SOURCE,
    PHYSICS_STEP_AXIS,
    PHYSICS_WALL_M,
    physics_columns,
    physics_window,
)

_BOX_OBJ = """\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 3 2
f 1 4 3
f 5 6 7
f 5 7 8
f 1 2 6
f 1 6 5
f 2 3 7
f 2 7 6
f 3 4 8
f 3 8 7
f 4 1 5
f 4 5 8
"""

#: Four hand-written steps: clean, a 3 mm wrist graze, a 20 mm wrist penetration
#: on a step that wrote no cloud, then clean again.
_PHYSICS = [
    {
        "step": 0,
        "camera_clear_m": 0.31,
        "link_clear_m": 0.20,
        "min_clear_m": 0.20,
        "penetration_m": 0.0,
        "violations": [],
        "n_surface_points": 1000,
    },
    {
        "step": 1,
        "camera_clear_m": 0.30,
        "link_clear_m": -0.003,
        "min_clear_m": -0.003,
        "penetration_m": 0.003,
        "violations": [{"part": "wrist_3_link", "clear_m": -0.003, "depth_m": 0.003}],
        "n_surface_points": 1000,
    },
    {
        "step": 2,
        "camera_clear_m": 0.30,
        "link_clear_m": -0.020,
        "min_clear_m": -0.020,
        "penetration_m": 0.020,
        "violations": [{"part": "wrist_2_link", "clear_m": -0.020, "depth_m": 0.020}],
        "n_surface_points": 1000,
    },
    {
        "step": 3,
        "camera_clear_m": 0.30,
        "link_clear_m": 0.10,
        "min_clear_m": 0.10,
        "penetration_m": 0.0,
        "violations": [],
        "n_surface_points": 1000,
    },
]

_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.5, 0.5, 1.0],
    ],
    dtype=np.float64,
)


def _write_episode(
    root: pathlib.Path,
    name: str,
    cloud_steps: list[int],
    *,
    physics: list[dict] | None,
    empty_physics: bool = False,
    initial: bool = False,
) -> pathlib.Path:
    """Minimal episode tree: ``clouds/step_NNN.npz`` plus an optional log."""

    episode = root / name
    (episode / "clouds").mkdir(parents=True)
    for step in cloud_steps:
        np.savez(episode / "clouds" / f"step_{step:03d}.npz", points=_POINTS)
    if initial:
        # the H runner's marker: one pre-loop capture, so its step clouds are
        # post-action and step_000 already holds one action
        np.savez(episode / "clouds" / "initial.npz", points=_POINTS)
    if physics is not None:
        lines = "".join(json.dumps(record) + "\n" for record in physics)
        (episode / "physics.jsonl").write_text(lines, encoding="utf-8")
    if empty_physics:
        (episode / "physics.jsonl").write_text("", encoding="utf-8")
    return episode


class PhysicsReportingTest(unittest.TestCase):
    """End-to-end: the CLI turns one physics.jsonl into per-cloud columns."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.gt = self.root / "box.obj"
        self.gt.write_text(_BOX_OBJ, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, episode: pathlib.Path | None, out: str, *extra: str):
        args = [sys.executable, str(SCRIPT)]
        if episode is not None:
            args += ["--episode", str(episode)]
        args += ["--gt-mesh", str(self.gt), "--gt-samples", "400", "--out", str(self.root / out)]
        return subprocess.run(
            [*args, *extra],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    def _rows(self, out: str) -> list[dict]:
        payload = json.loads((self.root / out).read_text(encoding="utf-8"))
        return payload["rows"]

    def test_columns_follow_the_cloud_windows(self) -> None:
        # No loop report and no initial.npz here, so the label convention falls
        # back to pre_action: actions == step, and clouds 000 / 001 / 003 own
        # ordinals [] / [0] / [1, 2]. The step-2 violation must land on cloud
        # 003, because a step that wrote no cloud still belongs to the next one.
        episode = _write_episode(
            self.root, "ep_gap", [0, 1, 3], physics=_PHYSICS
        )
        result = self._run(episode, "gap.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = {row["step"]: row for row in self._rows("gap.json")}

        self.assertEqual(sorted(rows), [0, 1, 3])
        # step_000 is the 0-action frame: no action owns it, so nothing to say
        self.assertEqual(rows[0]["physics_violation_steps"], 0)
        self.assertIsNone(rows[0]["physics_max_penetration_m"])
        self.assertEqual(rows[1]["physics_violation_steps"], 0)
        self.assertEqual(rows[1]["physics_max_penetration_m"], 0.0)
        self.assertEqual(rows[3]["physics_violation_steps"], 2)
        self.assertAlmostEqual(rows[3]["physics_max_penetration_m"], 0.020)
        for row in rows.values():
            self.assertTrue(row["physics_available"])

        # every step is counted exactly once across the windows
        self.assertEqual(
            sum(row["physics_violation_steps"] for row in rows.values()), 2
        )

    def test_post_action_labels_count_from_the_initial_frame(self) -> None:
        # clouds/initial.npz marks the H runner: its step clouds are post-action,
        # so step_000 already holds the action of ordinal 0 and owns [0, 0].
        episode = _write_episode(
            self.root, "ep_h", [0, 1, 2], physics=_PHYSICS, initial=True
        )
        result = self._run(episode, "h.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = {row["step"]: row for row in self._rows("h.json")}

        self.assertEqual(sorted(rows), [0, 1, 2])
        self.assertEqual(rows[0]["physics_violation_steps"], 0)
        self.assertEqual(rows[0]["physics_max_penetration_m"], 0.0)
        self.assertEqual(rows[1]["physics_violation_steps"], 1)
        self.assertAlmostEqual(rows[1]["physics_max_penetration_m"], 0.003)
        self.assertEqual(rows[2]["physics_violation_steps"], 1)
        self.assertAlmostEqual(rows[2]["physics_max_penetration_m"], 0.020)
        payload = json.loads((self.root / "h.json").read_text(encoding="utf-8"))
        detector = payload["ruler"]["physics_detector"]
        self.assertEqual(detector["cloud_convention"], "post_action")
        self.assertEqual(detector["cloud_convention_source"], "auto")

    def test_columns_are_in_the_csv_too(self) -> None:
        episode = _write_episode(self.root, "ep_csv", [0, 1, 2], physics=_PHYSICS)
        result = self._run(episode, "csv.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.root / "csv.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        for name in (
            "physics_violation_steps",
            "physics_max_penetration_m",
            "physics_available",
        ):
            self.assertIn(name, rows[0])
        self.assertEqual(rows[2]["physics_violation_steps"], "1")
        self.assertAlmostEqual(float(rows[2]["physics_max_penetration_m"]), 0.003)

    def test_missing_physics_is_null_not_zero(self) -> None:
        episode = _write_episode(self.root, "ep_none", [0, 1], physics=None)
        result = self._run(episode, "none.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        for row in self._rows("none.json"):
            self.assertIsNone(row["physics_violation_steps"])
            self.assertIsNone(row["physics_max_penetration_m"])
            self.assertIs(row["physics_available"], False)

    def test_require_physics_fails_without_the_log(self) -> None:
        missing = _write_episode(self.root, "ep_missing", [0], physics=None)
        result = self._run(missing, "missing.json", "--require-physics")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--require-physics", result.stderr)
        # refusing early means no half-written table
        self.assertFalse((self.root / "missing.json").exists())

        empty = _write_episode(self.root, "ep_empty", [0], physics=None, empty_physics=True)
        result = self._run(empty, "empty.json", "--require-physics")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--require-physics", result.stderr)

    def test_require_physics_passes_with_the_log(self) -> None:
        episode = _write_episode(self.root, "ep_ok", [0, 1], physics=_PHYSICS)
        result = self._run(episode, "ok.json", "--require-physics")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(all(row["physics_available"] for row in self._rows("ok.json")))

    def test_ruler_records_the_detector(self) -> None:
        episode = _write_episode(self.root, "ep_ruler", [0], physics=_PHYSICS)
        result = self._run(episode, "ruler.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads((self.root / "ruler.json").read_text(encoding="utf-8"))
        detector = payload["ruler"]["physics_detector"]
        self.assertEqual(detector["wall_m"], PHYSICS_WALL_M)
        self.assertEqual(detector["eps_m"], PHYSICS_EPS_M)
        self.assertEqual(detector["radii_source"], PHYSICS_RADII_SOURCE)
        self.assertEqual(detector["step_axis"], PHYSICS_STEP_AXIS)
        # a hand-built episode has neither arm marker, so the axis is pinned as a
        # declared fallback rather than passed off as detected
        self.assertEqual(detector["cloud_convention"], "pre_action")
        self.assertEqual(detector["cloud_convention_source"], "fallback")
        self.assertEqual(PHYSICS_WALL_M, 0.0)
        self.assertEqual(PHYSICS_EPS_M, 0.005)
        self.assertEqual(PHYSICS_STEP_AXIS, "executed_action_ordinal")


class PhysicsWindowTest(unittest.TestCase):
    """The ordinal interval a cloud owns, and the two degenerate windows."""

    def test_window_is_the_actions_interval(self) -> None:
        # ordinals [after_actions, actions - 1]: K actions -> ordinals 0..K-1
        self.assertEqual(
            [
                record["step"]
                for record in physics_window(_PHYSICS, after_actions=1, actions=3)
            ],
            [1, 2],
        )
        self.assertEqual(
            [
                record["step"]
                for record in physics_window(_PHYSICS, after_actions=0, actions=1)
            ],
            [0],
        )
        self.assertEqual(
            [
                record["step"]
                for record in physics_window(_PHYSICS, after_actions=3, actions=4)
            ],
            [3],
        )
        # the 0-action frame owns nothing at all
        self.assertEqual(physics_window(_PHYSICS, after_actions=0, actions=0), [])
        self.assertEqual(physics_window(_PHYSICS, after_actions=3, actions=3), [])

    def test_empty_window_is_zero_steps_and_null_depth(self) -> None:
        columns = physics_columns(window=[], available=True)
        self.assertEqual(columns["physics_violation_steps"], 0)
        self.assertIsNone(columns["physics_max_penetration_m"])
        self.assertIs(columns["physics_available"], True)

    def test_unmapped_cloud_keeps_nulls_but_reports_availability(self) -> None:
        columns = physics_columns(window=None, available=True)
        self.assertIsNone(columns["physics_violation_steps"])
        self.assertIsNone(columns["physics_max_penetration_m"])
        self.assertIs(columns["physics_available"], True)


if __name__ == "__main__":
    unittest.main()
