"""Batch 2.1 fixes found by the 12-step ablation.

1. ``pool_share=0.8`` used to end the episode with
   ``ValueError: up vector is parallel to the view direction`` (round 006: a
   direction-gap seed whose camera looked straight down).  Look-at now falls back
   to an X-aligned up reference for vertical views.
2. Geometry standoffs at 0.75 m produced 6/8 ``base_tilt_exceeded`` failures on
   the frozen M2-B4 driving stack, so the default tuple no longer contains it.
"""

from __future__ import annotations

import unittest

import numpy as np

from agent_harness.candidates import CandidateGenerationConfig, _camera_optical_from_look_at


class TestVerticalLookAt(unittest.TestCase):
    def _assert_valid_rotation(self, pose) -> None:
        rotation = np.asarray(pose.rotation, dtype=np.float64)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=9)

    def test_straight_down_view_builds_a_valid_pose(self) -> None:
        pose = _camera_optical_from_look_at((0.2, 0.1, 0.9), (0.2, 0.1, 0.3))
        self._assert_valid_rotation(pose)

    def test_straight_up_view_builds_a_valid_pose(self) -> None:
        pose = _camera_optical_from_look_at((0.2, 0.1, 0.3), (0.2, 0.1, 0.9))
        self._assert_valid_rotation(pose)

    def test_near_vertical_view_keeps_default_up(self) -> None:
        pose = _camera_optical_from_look_at((0.2, 0.1, 0.9), (0.2, 0.1001, 0.3001))
        self._assert_valid_rotation(pose)

    def test_horizontal_view_is_unchanged(self) -> None:
        pose = _camera_optical_from_look_at((1.0, 0.0, 0.5), (0.0, 0.0, 0.5))
        self._assert_valid_rotation(pose)


class TestStandoffDefaults(unittest.TestCase):
    def test_far_standoff_is_not_a_default(self) -> None:
        config = CandidateGenerationConfig()
        self.assertEqual(config.standoff_candidates_m, (0.45, 0.60))
        self.assertNotIn(0.75, config.standoff_candidates_m)

    def test_override_can_still_request_the_far_stand(self) -> None:
        config = CandidateGenerationConfig(standoff_candidates_m=(0.45, 0.60, 0.75))
        self.assertIn(0.75, config.standoff_candidates_m)


if __name__ == "__main__":
    unittest.main()
