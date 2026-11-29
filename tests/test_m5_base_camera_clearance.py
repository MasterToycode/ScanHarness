"""The chassis must stay behind the camera, whatever the object's size.

A fixed stand ring is an observer constant only while the object is smaller than
the ring.  On the 2.1 m aircraft the 1.45 m clamp pulled every stand in front of
its own camera: the planner said ``feasible``, the safety filter said
``camera_inside_base``, and three 0.5 m arm motions that never happened used up
the failure budget before the model was called once.  These tests pin both halves
of the fix -- the ring that keeps the stand behind the camera, and the planner
check that makes ``feasible`` mean what the executor will accept.
"""

from __future__ import annotations

import types
import unittest

import numpy as np

from agent_harness.candidates import (
    CandidateGenerationConfig,
    GlobalCandidateProvider,
)
from agent_harness.evidence.contracts import ReconstructionEvidenceSnapshot
from agent_harness.motion_wiring import IsaacPosePlanner
from m2b.mapping.voxel_map import SURFACE, VoxelMap
from m2b.platform.safety import (
    ViewSafetyConfig,
    ViewSafetyValidator,
    camera_inside_base,
)
from rgbd_recon.transforms import Transform


def _empty_snapshot() -> ReconstructionEvidenceSnapshot:
    return ReconstructionEvidenceSnapshot(
        schema_version="m3-2.1",
        map_version=1,
        observation_id="obs_base_clearance",
        decision_step=1,
        episode_id="ep",
        run_id="run",
        created_utc="2026-01-01T00:00:00Z",
        patch_count=0,
        patch_size_m=0.15,
        patches=(),
        aggregates={},
        surface_frontiers=(),
        unknown_frontiers=(),
        unexplored_view_directions=(),
        candidate_potentials=(),
        unavailable_metrics=(),
        metric_provenance={},
        computation_time_s=0.0,
        computation_cost={},
        frame_fingerprint="synthetic",
    )


def _map_with_box(half: tuple[float, float, float]) -> VoxelMap:
    center = (0.8, 0.3, 0.25)
    pad = 0.6
    lo = np.asarray(center) - np.asarray(half) - pad
    hi = np.asarray(center) + np.asarray(half) + pad
    world = VoxelMap(bounds=[list(lo), list(hi)])
    index_lo = [int((center[i] - half[i] - world.lo[i]) / world.res) for i in range(3)]
    index_hi = [int((center[i] + half[i] - world.lo[i]) / world.res) for i in range(3)]
    for ix in range(index_lo[0], index_hi[0] + 1):
        for iy in range(index_lo[1], index_hi[1] + 1):
            for iz in range(index_lo[2], index_hi[2] + 1):
                flat = np.ravel_multi_index((ix, iy, iz), world.dims)
                world.state[flat] = SURFACE
                world.dirs[flat] = 0b1
    world._recount()
    return world


def _pool(half: tuple[float, float, float]):
    cfg = CandidateGenerationConfig(max_candidates=96, max_seeds_per_target=64)
    provider = GlobalCandidateProvider(cfg)
    world = _map_with_box(half)
    return cfg, provider.generate(evidence=_empty_snapshot(), target_map=world)


class RingKeepsTheStandBehindTheCameraTest(unittest.TestCase):
    def test_camera_is_never_inside_the_chassis_footprint(self) -> None:
        # Half-diagonal ~1.5 m: bigger than any fixed ring, so the derived bound
        # is the only thing that keeps the stand out of the camera.
        cfg, pool = _pool((1.05, 1.35, 0.30))
        self.assertGreater(len(pool.candidates), 8)
        worst = None
        for candidate in pool.candidates:
            camera = np.asarray(candidate.camera_pose_world_optical, dtype=np.float64)[:2, 3]
            base = np.asarray(candidate.base_pose_world, dtype=np.float64)[:2, 3]
            gap = float(np.linalg.norm(camera - base))
            worst = gap if worst is None else min(worst, gap)
        self.assertIsNotNone(worst)
        self.assertGreaterEqual(float(worst), float(cfg.base_camera_clearance_m) - 1e-6)

    def test_small_object_keeps_the_proven_ring(self) -> None:
        cfg, pool = _pool((0.06, 0.06, 0.06))
        self.assertGreater(len(pool.candidates), 8)
        center = np.array([0.8, 0.3], dtype=np.float64)
        radii = np.array(
            [
                float(np.linalg.norm(np.asarray(c.base_pose_world, dtype=np.float64)[:2, 3] - center))
                for c in pool.candidates
            ]
        )
        # A small object keeps the proven ring exactly: nothing grows, nothing shrinks
        # below the radius the frozen M2-B4 driver was tuned for.
        self.assertGreaterEqual(float(radii.min()), float(cfg.base_ring_min_m) - 1e-6)
        self.assertLessEqual(float(radii.max()), float(cfg.base_ring_max_m) + 1e-6)


class PlannerAgreesWithTheFilterTest(unittest.TestCase):
    def _sim(self, *, enabled: bool = True):
        config = ViewSafetyConfig(enabled=enabled)
        return types.SimpleNamespace(_safety=types.SimpleNamespace(config=config))

    def _base(self, x: float, y: float = 0.0) -> Transform:
        matrix = np.eye(4)
        matrix[:3, 3] = [x, y, 0.30]
        return Transform.from_matrix(matrix, from_frame="mobile_base", to_frame="world")

    def test_predicate_matches_the_execution_filter(self) -> None:
        base = self._base(1.49)
        validator = ViewSafetyValidator(ViewSafetyConfig(enabled=True))
        for eye in ((1.20, 0.0, 0.60), (1.09, 0.15, 0.60), (2.60, 0.0, 0.60)):
            eye_array = np.asarray(eye, dtype=np.float64)
            predicate = camera_inside_base(eye_array, base)
            verdict = validator.validate_camera(
                Transform.from_matrix(
                    np.block(
                        [
                            [np.eye(3), eye_array.reshape(3, 1)],
                            [np.zeros((1, 3)), np.ones((1, 1))],
                        ]
                    ),
                    from_frame="camera_optical",
                    to_frame="world",
                ),
                base_pose=base,
            )
            self.assertEqual(
                predicate,
                verdict.reason == "camera_inside_base",
                f"disagreement at eye={eye}",
            )

    def test_planner_rejects_a_camera_inside_the_chassis(self) -> None:
        sim = self._sim()
        base = self._base(1.49)
        self.assertTrue(
            IsaacPosePlanner._camera_inside_base(sim, base, np.array([1.20, 0.0, 0.60]))
        )
        self.assertFalse(
            IsaacPosePlanner._camera_inside_base(sim, base, np.array([2.60, 0.0, 0.60]))
        )

    def test_a_disabled_filter_refuses_nothing(self) -> None:
        sim = self._sim(enabled=False)
        base = self._base(1.49)
        self.assertFalse(
            IsaacPosePlanner._camera_inside_base(sim, base, np.array([1.20, 0.0, 0.60]))
        )


if __name__ == "__main__":
    unittest.main()
