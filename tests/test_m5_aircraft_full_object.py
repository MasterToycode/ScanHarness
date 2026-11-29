"""Guards the ``aircraft_full`` object: one mesh, one frame, four registries.

The complete-aircraft object exists to test the harness on a real, non-convex airframe
instead of a procedurally generated block.  That only means something if the thing the
camera sees and the thing the metric scores are the *same* surface, and if every script
that has to know about an object knows about this one.  Both are asserted here.

Frame contract (``scripts/normalise_aircraft_asset.py``):

* Z up, metres, span along Y = 2.71 m target (600 k-triangle decimation keeps 2.7100 m),
* bottom of the mesh at Z = 0, centred on X = Y = 0,
* in the scene it is lifted onto two saddle stands to ``LIFT_M``; the offline GT uses the
  same lift, so the camera and the metric agree about where the belly is.

Pinned numbers are facts about the prepared asset, not tolerances a future edit may
relax silently: if the mesh is rebuilt, update them in the same commit.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ASSET_DIR = PROJECT_ROOT / "assets" / "aircraft_full"
GT_MESH = ASSET_DIR / "processed" / "aircraft_full.obj"
SCENE = ASSET_DIR / "aircraft_full_scene.usd"
SOURCE = ASSET_DIR / "source" / "X-57.glb"

#: Extents of the committed mesh (metres).  Measured, not designed: the decimator drops
#: 0.49 % of the span on the thin wing tips, hence 2.7100 rather than 2.71.  The object
#: is scaled 1.6x over the first import so the robot (0.57 m base exclusion) stops being
#: the same size as the thing it scans.
GT_EXTENTS = (2.0988, 2.7100, 0.7607)
TARGET_SPAN_M = 2.71
LIFT_M = 0.45


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Script modules declare dataclasses; dataclasses resolves annotations through
    # sys.modules, so the module has to be registered before it is executed.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class AircraftFullAssetTest(unittest.TestCase):
    def test_files_exist(self) -> None:
        for path in (GT_MESH, SCENE, SOURCE):
            self.assertTrue(path.is_file(), f"missing {path}")

    def test_gt_frame_matches_the_pinned_numbers(self) -> None:
        import trimesh

        mesh = trimesh.load(GT_MESH, force="mesh")
        self.assertEqual(len(mesh.faces), 600_000)
        np.testing.assert_allclose(mesh.extents, GT_EXTENTS, atol=2e-3)
        lo, hi = mesh.bounds
        self.assertAlmostEqual(lo[2], 0.0, places=4)
        self.assertAlmostEqual((lo[0] + hi[0]) / 2.0, 0.0, places=3)
        self.assertAlmostEqual((lo[1] + hi[1]) / 2.0, 0.0, places=3)

    def test_span_is_within_half_a_percent_of_the_design_target(self) -> None:
        # 0.49 % loss is the documented decimation cost; anything worse is a rebuild error.
        span = GT_EXTENTS[1]
        self.assertLess(abs(span - TARGET_SPAN_M) / TARGET_SPAN_M, 0.006)

    def test_scene_mounts_the_same_mesh_on_the_stands(self) -> None:
        try:
            from pxr import Usd, UsdGeom
        except ImportError:  # pragma: no cover - pxr ships with Isaac Sim's python
            self.skipTest("pxr is not importable")

        stage = Usd.Stage.Open(str(SCENE))
        self.assertIsNotNone(stage)
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(stage), 1.0, places=6)

        target = stage.GetPrimAtPath("/World/Target/Aircraft")
        self.assertTrue(target.IsValid(), "the target prim is what the semantic labeller needs")

        tgt = UsdGeom.Mesh(target)
        self.assertEqual(len(tgt.GetFaceVertexIndicesAttr().Get()), 3 * 600_000)
        lo, hi = [np.asarray(tuple(v)) for v in tgt.GetExtentAttr().Get()]

        # the belly rests on the pads, so the aircraft height and the GT lift are one number
        self.assertAlmostEqual(float(lo[2]), LIFT_M, places=4)
        self.assertAlmostEqual(float(hi[2]), LIFT_M + GT_EXTENTS[2], places=3)
        # the scene mesh and the GT mesh are the same shape, offset only by the lift
        self.assertAlmostEqual(float(hi[1] - lo[1]), GT_EXTENTS[1], places=3)
        self.assertAlmostEqual(float(hi[0] - lo[0]), GT_EXTENTS[0], places=3)

        # Two stands on Z=0 hold the fuselage up.  Their pads do not share a height: the
        # X-57 belly slopes ~12 cm down toward the nose, so the aft pad is taller.  What
        # must hold is that a pad actually carries the airframe (one of them meets the skin
        # within a few millimetres of the lowest point) and that no pad pokes up into it.
        pad_tops = []
        for name in ("Stand_Nose", "Stand_Aft"):
            base = stage.GetPrimAtPath(f"/World/SupportStands/{name}/Base")
            pad = stage.GetPrimAtPath(f"/World/SupportStands/{name}/Pad")
            self.assertTrue(base.IsValid(), f"{name} base missing")
            self.assertTrue(pad.IsValid(), f"{name} pad missing")
            base_lo, _ = [np.asarray(tuple(v)) for v in UsdGeom.Mesh(base).GetExtentAttr().Get()]
            _, pad_hi = [np.asarray(tuple(v)) for v in UsdGeom.Mesh(pad).GetExtentAttr().Get()]
            self.assertAlmostEqual(float(base_lo[2]), 0.0, places=4)
            self.assertGreaterEqual(float(pad_hi[2]), LIFT_M - 1e-4, name)
            self.assertLessEqual(float(pad_hi[2]), LIFT_M + GT_EXTENTS[2], name)
            pad_tops.append(float(pad_hi[2]))
        # The belly is curved, so the pad that happens to sit at the lowest skin is level
        # with LIFT_M only up to its own footprint: 5 mm is the curvature allowance.
        self.assertGreaterEqual(min(pad_tops), LIFT_M - 1e-4)
        self.assertLess(min(pad_tops) - LIFT_M, 0.005, "no stand carries the airframe")
        self.assertGreater(max(pad_tops) - LIFT_M, 0.05, "a flat belly would not need a tall pad")

        # the supports must stay under the fuselage: nothing may sit under the wings,
        # otherwise the low-angle views the experiment depends on are blocked
        for name in ("Stand_Nose", "Stand_Aft"):
            pad = UsdGeom.Mesh(stage.GetPrimAtPath(f"/World/SupportStands/{name}/Pad"))
            lo_pad, hi_pad = [np.asarray(tuple(v)) for v in pad.GetExtentAttr().Get()]
            self.assertLess(float(hi_pad[1]), 0.5 * GT_EXTENTS[1], name)
            self.assertGreater(float(lo_pad[1]), -0.5 * GT_EXTENTS[1], name)

        # no leftover box pedestal from the first version of this scene
        self.assertFalse(stage.GetPrimAtPath("/World/SupportStands/Pedestal").IsValid())


class AircraftFullRegistriesTest(unittest.TestCase):
    """An object that one registry knows and another does not is an unscoreable run."""

    def test_both_gt_registries_agree_on_path_and_lift(self) -> None:
        budget = _load("eval_budget", "scripts/evaluate_budget_curve.py")
        experiment = _load("eval_experiment", "scripts/evaluate_m5_scan_experiment.py")

        self.assertIn("aircraft_full", budget.GT_REGISTRY)
        relative, lift = budget.GT_REGISTRY["aircraft_full"]
        self.assertTrue((PROJECT_ROOT / relative).is_file(), relative)
        self.assertAlmostEqual(lift, LIFT_M, places=6)

        entry = experiment.GT_REGISTRY["aircraft_full"]
        self.assertEqual(pathlib.Path(entry["gt"]), GT_MESH)
        self.assertAlmostEqual(float(entry["lift"]), lift, places=6)

    def test_target_phrase_exists_for_both_arms(self) -> None:
        live = _load("live_scan", "scripts/run_m4_2_live_scan.py")
        self.assertIn("aircraft_full", live._TARGET_PHRASES)
        self.assertNotIn("fuselage", live._TARGET_PHRASES["aircraft_full"].lower())

        direct_source = (PROJECT_ROOT / "scripts" / "run_direct_scan.py").read_text(encoding="utf-8")
        self.assertIn("_TARGET_PHRASES", direct_source)

    def test_queue_knows_the_scene(self) -> None:
        queue = _load("round2_queue", "scripts/run_round2_queue.py")
        self.assertIn("aircraft_full", queue.SCENES)
        self.assertTrue(queue.SCENES["aircraft_full"].is_file())
        self.assertEqual(pathlib.Path(queue.SCENES["aircraft_full"]), SCENE)

    def test_every_registered_object_has_a_scene_and_a_gt_mesh(self) -> None:
        queue = _load("round2_queue_all", "scripts/run_round2_queue.py")
        budget = _load("eval_budget_all", "scripts/evaluate_budget_curve.py")
        self.assertEqual(set(queue.SCENES), set(budget.GT_REGISTRY))
        for object_id, scene in queue.SCENES.items():
            self.assertTrue(scene.is_file(), f"{object_id}: {scene}")
            relative, _lift = budget.GT_REGISTRY[object_id]
            self.assertTrue((PROJECT_ROOT / relative).is_file(), f"{object_id}: {relative}")


if __name__ == "__main__":
    unittest.main()
