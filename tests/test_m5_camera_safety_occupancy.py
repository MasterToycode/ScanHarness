"""Object-agnostic camera safety checks against the online occupancy grid.

The point of these tests is the *absence* of per-object constants: every case is
repeated across three object scales with the same code path and the same metric
thresholds, so a fix tuned to the chair (or to the fuselage) fails here.
"""

from __future__ import annotations

import argparse
import unittest

import numpy as np

from m2b.mapping.voxel_map import SURFACE, UNKNOWN, MapSpec, VoxelMap
from m2b.platform.isaac_sim import IsaacScanConfig
from m2b.platform.safety import (
    ViewSafetyConfig,
    ViewSafetyValidator,
    add_safety_filter_args,
)
from rgbd_recon.transforms import Transform


def _hollow_box(extent_m, *, res: float = 0.02) -> VoxelMap:
    """Observed *shell* of a solid box; the interior stays UNKNOWN.

    This is what the sensor really produces: the outside of a pedestal is seen,
    its inside never is.
    """

    half = np.asarray(extent_m, dtype=np.float64) / 2.0
    grid = VoxelMap(MapSpec(res=res, pad=0.0), bounds=(-half - 0.2, half + 0.2))
    idx = np.argwhere(np.ones(tuple(int(v) for v in grid.dims), dtype=bool))
    centres = grid.lo + (idx + 0.5) * res
    inside = np.all(np.abs(centres) <= half + res * 0.5, axis=1)
    on_wall = np.any(np.abs(np.abs(centres) - half) <= res * 0.5, axis=1)
    flat = np.ravel_multi_index(idx.T, tuple(int(v) for v in grid.dims))
    grid.state[flat[inside & on_wall]] = SURFACE
    grid._recount()
    return grid


def _camera(eye) -> Transform:
    return Transform.from_translation(eye, "camera_optical", "world")


def _surface_points(grid: VoxelMap) -> np.ndarray:
    return grid.surface_points()


class ViewSafetyOccupancyTest(unittest.TestCase):
    #: 0.3 m mug-ish, 1.8 m fuselage-ish, 0.56 m chair-ish.  One code path.
    SCALES = ((0.30, 0.30, 0.30), (1.80, 0.27, 0.27), (0.46, 0.51, 0.56))

    def _validator(self, **overrides) -> ViewSafetyValidator:
        return ViewSafetyValidator(ViewSafetyConfig(enabled=True, **overrides))

    def test_camera_inside_a_known_shell_is_flagged_not_vetoed(self) -> None:
        # 2026-11-29: the shell interior is UNKNOWN, never SURFACE, so only the
        # enclosure hint sees it.  That hint is recorded, never a rejection: a
        # camera in a cluttered cell can still produce a usable frame.
        for extent in self.SCALES:
            with self.subTest(extent=extent):
                grid = _hollow_box(extent)
                result = self._validator().validate_camera(
                    _camera(np.zeros(3)),
                    obstacle_points=_surface_points(grid),
                    occupancy=grid,
                )
                # The clearance to the nearest observed point is *large* here,
                # which is why the clearance rule alone cannot see the shell.
                self.assertGreater(result.clearance_m or 0.0, 0.12)
                self.assertGreaterEqual(int(result.detail["enclosure_hits"]), 1)
                self.assertTrue(result.ok, msg=f"rejected: {result.reason}")
                self.assertIsNone(result.reason)
                self.assertNotEqual(result.reason, "camera_inside_surface")

    def test_camera_outside_the_shell_is_accepted_at_every_scale(self) -> None:
        for extent in self.SCALES:
            with self.subTest(extent=extent):
                grid = _hollow_box(extent)
                half_y = float(extent[1]) / 2.0
                eye = np.array([0.0, -(half_y + 0.55), 0.0])
                top = np.array([0.0, -half_y, 0.0])
                result = self._validator().validate_camera(
                    _camera(eye),
                    obstacle_points=_surface_points(grid),
                    target_world=top,
                    occupancy=grid,
                )
                self.assertTrue(result.ok, msg=f"rejected: {result.reason}")

    def test_view_through_a_solid_is_not_a_collision_veto(self) -> None:
        # 2026-11-29: looking through the target is an occlusion-prediction
        # question (gain/quality), not a collision risk.  This used to reject
        # every 0.55 m standoff view, so it must stay accepted.
        for extent in self.SCALES:
            with self.subTest(extent=extent):
                grid = _hollow_box(extent)
                half_x = float(extent[0]) / 2.0
                eye = np.array([-(half_x + 0.15), 0.0, 0.0])
                far_wall = np.array([half_x, 0.0, 0.0])
                result = self._validator().validate_camera(
                    _camera(eye),
                    obstacle_points=_surface_points(grid),
                    target_world=far_wall,
                    occupancy=grid,
                )
                self.assertTrue(result.ok, msg=f"rejected: {result.reason}")
                self.assertIsNone(result.reason)
                self.assertNotIn("view_blocked", str(result.detail))

    def test_enclosure_does_not_fire_for_an_open_viewpoint(self) -> None:
        extent = (0.30, 0.30, 0.30)
        grid = _hollow_box(extent)
        half_z = float(extent[2]) / 2.0
        result = self._validator().validate_camera(
            _camera(np.array([0.0, 0.0, half_z + 0.55])),
            obstacle_points=_surface_points(grid),
            target_world=np.array([0.0, 0.0, half_z]),
            occupancy=grid,
        )
        self.assertTrue(result.ok, msg=f"rejected: {result.reason}")
        self.assertLessEqual(int(result.detail["enclosure_hits"]), 2)

    def test_unknown_voxel_state_is_reported_not_assumed_free(self) -> None:
        grid = _hollow_box((0.30, 0.30, 0.30))
        result = self._validator().validate_camera(
            _camera(np.zeros(3)),
            obstacle_points=_surface_points(grid),
            occupancy=grid,
        )
        self.assertEqual(int(result.detail["eye_voxel_state"]), int(UNKNOWN))


class SafetyFlagTest(unittest.TestCase):
    def test_entry_point_flag_defaults_to_on(self) -> None:
        parser = argparse.ArgumentParser()
        add_safety_filter_args(parser)
        self.assertTrue(parser.parse_args([]).safety_filter)
        self.assertFalse(parser.parse_args(["--no-safety-filter"]).safety_filter)
        self.assertTrue(parser.parse_args(["--safety-filter"]).safety_filter)

    def test_simulator_config_enables_the_gate_by_default(self) -> None:
        # The 2026-11-16..28 regression was "the new entry point forgot to set
        # it"; a default of True makes forgetting harmless.
        self.assertTrue(IsaacScanConfig(save_views=False).safety_filter_enabled)


if __name__ == "__main__":
    unittest.main()
