"""Object-agnostic contracts: semantic *role* vocabulary and relative standoffs.

Two couplings made the harness aircraft-specific and are pinned here.

1. ``class_image_from_semantics`` used to treat a label as the target only when
   its name contained "aircraft", so every non-aircraft scene had to be filed
   under ``/World/Aircraft/...`` to be measured at all.  The target is now a
   *role* a scene declares, not a category the code recognises.
2. Candidate standoffs were a fixed metric list ``(0.45, 0.60)``.  Measured
   2026-11-28 on the three test objects, 0.45 m is 0.26x the 1.72 m fuselage but
   1.22x the 0.37 m mug, i.e. one list cannot serve both.  The schedule is now
   ``clamp(k * L_max_observed, min, max)`` with a single shape parameter ``k``.
"""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.candidates import (
    CandidateGenerationConfig,
    _observed_extent_m,
    _standoff_schedule,
)
from m2b.mapping.voxel_map import SURFACE, MapSpec, VoxelMap
from m2b.platform.isaac_sim import class_image_from_semantics


def _box_map(extent_m, res: float = 0.02) -> VoxelMap:
    """A map whose SURFACE voxels span ``extent_m`` along each axis."""

    target_map = VoxelMap(MapSpec(res=res, pad=0.5))
    steps = [max(1, int(round(float(value) / res))) for value in extent_m]
    nx, ny, nz = steps
    index = np.stack(
        np.meshgrid(
            np.arange(nx),
            np.arange(ny),
            np.arange(nz),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    # Purely synthetic: we only need the recorded state, not a physics-consistent
    # occupancy grid, so mark the block directly.
    flat = np.ravel_multi_index(index.T, target_map._dims)
    target_map.state[flat] = SURFACE
    target_map._recount()
    return target_map


class SemanticRoleTests(unittest.TestCase):
    def test_aircraft_and_target_are_both_the_target(self) -> None:
        ids = np.array([[3, 4, 5], [0, 4, 0]])
        info = {
            "idToLabels": {
                "3": {"class": "Aircraft"},
                "4": {"class": "Target"},
                "5": {"class": "Ground"},
            }
        }
        classes = class_image_from_semantics(ids, info)
        self.assertEqual(classes.tolist(), [[1, 1, 2], [0, 1, 0]])

    def test_an_unrelated_category_is_not_a_target(self) -> None:
        # A scene that only ever says "Mug" must produce no target pixels: the
        # harness reads roles, not object classes.
        ids = np.array([[7, 7]])
        info = {"idToLabels": {"7": {"class": "Mug"}}}
        classes = class_image_from_semantics(ids, info)
        self.assertEqual(classes.tolist(), [[0, 0]])

    def test_vocabulary_is_overridable_without_touching_the_core(self) -> None:
        ids = np.array([[7, 8]])
        info = {"idToLabels": {"7": {"class": "Widget"}, "8": {"class": "Floor"}}}
        classes = class_image_from_semantics(
            ids,
            info,
            target_labels=("widget",),
            environment_labels=("floor",),
        )
        self.assertEqual(classes.tolist(), [[1, 2]])


class StandoffScheduleTests(unittest.TestCase):
    def test_relative_schedule_scales_with_the_object(self) -> None:
        cfg = CandidateGenerationConfig()
        aircraft = _standoff_schedule(cfg, (1.718, 0.270, 0.265))
        chair = _standoff_schedule(cfg, (0.829, 0.648, 0.458))
        mug = _standoff_schedule(cfg, (0.370, 0.260, 0.300))
        self.assertAlmostEqual(aircraft[0], 0.30 * 1.718, places=6)
        # Both compact objects land on the work-distance floor, not on 0.45 m.
        self.assertAlmostEqual(chair[0], 0.30, places=6)
        self.assertAlmostEqual(mug[0], 0.30, places=6)
        self.assertNotEqual(aircraft[0], chair[0])

    def test_relative_schedule_clamps_at_both_ends(self) -> None:
        cfg = CandidateGenerationConfig()
        self.assertAlmostEqual(_standoff_schedule(cfg, (0.05, 0.05, 0.05))[0], 0.30)
        self.assertAlmostEqual(_standoff_schedule(cfg, (9.0, 0.2, 0.2))[0], 0.90)

    def test_zero_k_reproduces_the_legacy_list(self) -> None:
        cfg = CandidateGenerationConfig(standoff_relative_k=0.0)
        self.assertEqual(
            _standoff_schedule(cfg, (1.718, 0.270, 0.265)),
            tuple(cfg.standoff_candidates_m),
        )

    def test_missing_extent_falls_back_to_the_legacy_list(self) -> None:
        cfg = CandidateGenerationConfig()
        self.assertEqual(
            _standoff_schedule(cfg, None), tuple(cfg.standoff_candidates_m)
        )


class ObservedExtentTests(unittest.TestCase):
    def test_extent_is_measured_from_the_map(self) -> None:
        extent = _observed_extent_m(_box_map((0.60, 0.20, 0.10)))
        self.assertIsNotNone(extent)
        assert extent is not None
        np.testing.assert_allclose(extent, (0.60, 0.20, 0.10), atol=0.03)

    def test_too_little_surface_returns_none(self) -> None:
        empty = VoxelMap(MapSpec(res=0.02, pad=0.5))
        self.assertIsNone(_observed_extent_m(empty))

    def test_same_code_serves_two_very_different_scales(self) -> None:
        small = _observed_extent_m(_box_map((0.30, 0.20, 0.20)))
        large = _observed_extent_m(_box_map((1.80, 0.27, 0.27)))
        assert small is not None and large is not None
        cfg = CandidateGenerationConfig()
        ratio = _standoff_schedule(cfg, large)[0] / _standoff_schedule(cfg, small)[0]
        self.assertGreater(ratio, 1.5)


if __name__ == "__main__":
    unittest.main()
