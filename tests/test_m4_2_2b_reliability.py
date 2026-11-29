"""Unit tests for the M4-2.2B reliability memory (``agent_harness/quality``).

Pure NumPy/stdlib: no Isaac, no ``m2b`` simulator, no ground truth.  The tests
build :class:`ObservationQualityReport` roll-ups by hand so every expected
EWMA value, state transition and score is analytically known.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agent_harness.quality.contracts import (
    AVAILABLE,
    RELIABILITY_INCONSISTENT,
    RELIABILITY_PROVISIONAL,
    RELIABILITY_STALE,
    RELIABILITY_STATES,
    RELIABILITY_SUPPORTED,
    RELIABILITY_UNKNOWN,
    STATUS_DEGRADED,
    STATUS_OK,
    STATUS_UNUSABLE,
    CrossViewReport,
    ObservationQualityReport,
    PatchQualityStats,
    QualityConfig,
    SensorQualityReport,
)
from agent_harness.quality.reliability import (
    EWMA_ALPHA,
    INDEPENDENT_VIEW_MIN_ROTATION_DEG,
    INDEPENDENT_VIEW_MIN_TRANSLATION_M,
    ReliabilityMemory,
)


def make_sensor(status: str = STATUS_OK) -> SensorQualityReport:
    return SensorQualityReport(
        target_pixel_count=1000,
        valid_target_pixel_count=900,
        counts={"target_pixels": 1000, "valid_target_pixels": 900},
        ratios={"valid_depth_ratio": 0.9},
        depth_stats_m={"median_m": 1.0},
        mask_status="oracle_semantic",
        status=status,
    )


def make_stats(
    patch_id: str = "p0",
    *,
    valid_ratio: float | None = 0.9,
    incidence: float | None = 20.0,
    density: float | None = 2000.0,
    residual: float | None = 0.004,
    normal: float | None = 0.99,
    samples: int = 400,
) -> PatchQualityStats:
    return PatchQualityStats(
        patch_id=patch_id,
        sample_count=samples,
        valid_depth_ratio=valid_ratio,
        incidence_deg_median=incidence,
        density_per_m2=density,
        residual_median_m=residual,
        normal_consistency=normal,
        centroid_world_m=(0.0, 0.0, 0.0),
    )


def make_cross_view(
    p90: float | None = 0.004,
    *,
    plane_p90: float | None = None,
    status: str = AVAILABLE,
) -> CrossViewReport:
    plane = p90 if plane_p90 is None else plane_p90
    return CrossViewReport(
        correspondence_count=500,
        p2p_median_m=None if p90 is None else p90 * 0.8,
        p2p_p90_m=p90,
        p2p_max_m=None if p90 is None else p90 * 2.0,
        plane_median_m=None if plane is None else plane * 0.5,
        plane_p90_m=plane,
        normal_angle_median_deg=3.0,
        normal_angle_p90_deg=8.0,
        independent_views=1,
        status=status,
    )


def make_report(
    *patch_stats: PatchQualityStats,
    step: int = 0,
    map_version: int = 1,
    sensor_status: str = STATUS_OK,
    cross_view: CrossViewReport | None = None,
) -> ObservationQualityReport:
    return ObservationQualityReport(
        observation_id=f"obs_s{step:04d}",
        frame_id=f"frame_s{step:04d}",
        decision_step=step,
        map_version=map_version,
        sensor=make_sensor(sensor_status),
        geometric=None,
        cross_view=cross_view,
        patch_stats=tuple(patch_stats),
    )


def make_pose(
    *, x: float = 0.0, y: float = 0.0, z: float = 0.0, yaw_deg: float = 0.0
) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [math.cos(yaw), -math.sin(yaw), 0.0],
        [math.sin(yaw), math.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ]
    matrix[:3, 3] = [x, y, z]
    return matrix


class ReliabilityMemoryTestCase(unittest.TestCase):
    """Shared plumbing: a scratch directory inside the repo (same drive)."""

    def make_root(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="tmp_m4_2_2b_rel_", dir=Path.cwd()))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        return root

    def update(self, memory: ReliabilityMemory, report, **kwargs):
        return memory.update(report, **kwargs)


class TestStateMachine(ReliabilityMemoryTestCase):
    def test_empty_memory_is_all_unknown(self) -> None:
        memory = ReliabilityMemory(episode_id="ep")
        snapshot = memory.snapshot()

        self.assertEqual(snapshot.patches, ())
        self.assertEqual(snapshot.episode_id, "ep")
        self.assertEqual(snapshot.summary, {state: 0 for state in RELIABILITY_STATES})
        self.assertEqual(memory.summary(), snapshot.summary)
        self.assertEqual(memory.states(), {})
        self.assertIsNone(memory.query("missing"))
        self.assertEqual(memory.unavailable, ())

    def test_single_observation_is_provisional(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(make_report(make_stats()), current_camera_pose=make_pose())

        patch = snapshot.patches[0]
        self.assertEqual(patch.state, RELIABILITY_PROVISIONAL)
        self.assertEqual(patch.observation_count, 1)
        self.assertEqual(patch.valid_observation_count, 1)
        self.assertEqual(patch.independent_view_count, 1)
        self.assertEqual(patch.last_step, 0)

    def test_two_distant_poses_support_patch(self) -> None:
        memory = ReliabilityMemory()
        memory.update(make_report(make_stats(), step=0), current_camera_pose=make_pose())
        snapshot = memory.update(
            make_report(make_stats(), step=1), current_camera_pose=make_pose(x=0.5)
        )

        patch = snapshot.patches[0]
        self.assertEqual(patch.observation_count, 2)
        self.assertEqual(patch.independent_view_count, 2)
        self.assertEqual(patch.state, RELIABILITY_SUPPORTED)

    def test_same_pose_twice_is_not_independent(self) -> None:
        memory = ReliabilityMemory()
        pose = make_pose(x=0.1, yaw_deg=10.0)
        memory.update(make_report(make_stats(), step=0), current_camera_pose=pose)
        snapshot = memory.update(
            make_report(make_stats(), step=1), current_camera_pose=pose.copy()
        )

        patch = snapshot.patches[0]
        self.assertEqual(patch.observation_count, 2)
        self.assertEqual(patch.independent_view_count, 1)
        self.assertEqual(patch.state, RELIABILITY_PROVISIONAL)

    def test_rotation_only_counts_as_independent_view(self) -> None:
        memory = ReliabilityMemory()
        memory.update(make_report(make_stats(), step=0), current_camera_pose=make_pose())
        snapshot = memory.update(
            make_report(make_stats(), step=1),
            current_camera_pose=make_pose(yaw_deg=INDEPENDENT_VIEW_MIN_ROTATION_DEG),
        )

        self.assertEqual(snapshot.patches[0].independent_view_count, 2)
        self.assertEqual(snapshot.patches[0].state, RELIABILITY_SUPPORTED)

    def test_small_motion_is_not_independent(self) -> None:
        memory = ReliabilityMemory()
        memory.update(make_report(make_stats(), step=0), current_camera_pose=make_pose())
        snapshot = memory.update(
            make_report(make_stats(), step=1),
            current_camera_pose=make_pose(
                x=INDEPENDENT_VIEW_MIN_TRANSLATION_M * 0.5,
                yaw_deg=INDEPENDENT_VIEW_MIN_ROTATION_DEG * 0.5,
            ),
        )

        self.assertEqual(snapshot.patches[0].independent_view_count, 1)
        self.assertEqual(snapshot.patches[0].state, RELIABILITY_PROVISIONAL)

    def test_missing_pose_does_not_increment_and_is_noted(self) -> None:
        memory = ReliabilityMemory()
        memory.update(make_report(make_stats(), step=0))
        snapshot = memory.update(make_report(make_stats(), step=1))

        self.assertEqual(snapshot.patches[0].independent_view_count, 0)
        self.assertEqual(snapshot.patches[0].observation_count, 2)
        self.assertEqual(snapshot.patches[0].state, RELIABILITY_PROVISIONAL)
        self.assertIn("camera_pose", memory.unavailable)

    def test_invalid_pose_is_rejected_without_crashing(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(make_stats()), current_camera_pose="not-a-matrix"
        )

        self.assertEqual(snapshot.patches[0].independent_view_count, 0)
        self.assertIn("camera_pose_invalid", memory.unavailable)

    def test_pose_accepts_flat_vector_and_duck_typed_matrix(self) -> None:
        class DuckPose:
            def __init__(self, matrix: np.ndarray) -> None:
                self._matrix = matrix

            def matrix(self) -> np.ndarray:
                return self._matrix

        memory = ReliabilityMemory()
        memory.update(
            make_report(make_stats(), step=0),
            current_camera_pose=tuple(make_pose().reshape(-1)),
        )
        snapshot = memory.update(
            make_report(make_stats(), step=1),
            current_camera_pose=DuckPose(make_pose(x=0.4)),
        )
        self.assertEqual(snapshot.patches[0].independent_view_count, 2)

    def test_degraded_frame_still_counts_as_valid(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(make_stats(), sensor_status=STATUS_DEGRADED),
            current_camera_pose=make_pose(),
        )
        patch = snapshot.patches[0]
        self.assertEqual(patch.valid_observation_count, 1)
        self.assertEqual(patch.invalid_observation_count, 0)

    def test_unusable_frame_counts_as_invalid(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(make_stats(), sensor_status=STATUS_UNUSABLE),
            current_camera_pose=make_pose(),
        )
        patch = snapshot.patches[0]
        self.assertEqual(patch.valid_observation_count, 0)
        self.assertEqual(patch.invalid_observation_count, 1)
        self.assertEqual(patch.observation_count, 1)


class TestConsistencyAndStaleness(ReliabilityMemoryTestCase):
    def test_conflicting_cross_view_residual_is_inconsistent(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(
                make_stats(),
                cross_view=make_cross_view(p90=0.10),
            ),
            current_camera_pose=make_pose(),
        )

        self.assertEqual(snapshot.patches[0].state, RELIABILITY_INCONSISTENT)
        self.assertAlmostEqual(snapshot.patches[0].cross_view_p90_m, 0.10)

    def test_conflicting_normal_is_inconsistent(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(make_stats(normal=0.5), cross_view=make_cross_view(p90=0.004)),
            current_camera_pose=make_pose(),
        )
        self.assertEqual(snapshot.patches[0].state, RELIABILITY_INCONSISTENT)

    def test_threshold_equality_is_not_inconsistent(self) -> None:
        config = QualityConfig()
        limit = math.cos(math.radians(config.inconsistent_normal_deg))

        memory = ReliabilityMemory()
        memory.update(
            make_report(make_stats(normal=limit), cross_view=make_cross_view(p90=0.004)),
            current_camera_pose=make_pose(),
        )
        snapshot = memory.update(
            make_report(make_stats(normal=limit), cross_view=make_cross_view(p90=0.004)),
            current_camera_pose=make_pose(x=0.5),
        )
        self.assertEqual(snapshot.patches[0].state, RELIABILITY_SUPPORTED)

        residual_memory = ReliabilityMemory()
        residual_snapshot = residual_memory.update(
            make_report(
                make_stats(),
                cross_view=make_cross_view(
                    p90=config.inconsistent_residual_p90_m,
                    plane_p90=config.inconsistent_residual_p90_m,
                ),
            ),
            current_camera_pose=make_pose(),
        )
        self.assertNotEqual(
            residual_snapshot.patches[0].state, RELIABILITY_INCONSISTENT
        )

    def test_single_bad_median_residual_does_not_flip_state(self) -> None:
        memory = ReliabilityMemory()
        memory.update(
            make_report(make_stats(residual=0.4), cross_view=None),
            current_camera_pose=make_pose(),
        )
        snapshot = memory.update(
            make_report(make_stats(residual=0.4), cross_view=None),
            current_camera_pose=make_pose(x=0.5),
        )

        self.assertEqual(snapshot.patches[0].state, RELIABILITY_SUPPORTED)
        self.assertGreater(snapshot.patches[0].cross_view_median_m, 0.0)

    def test_stale_after_step_gap(self) -> None:
        config = QualityConfig()
        memory = ReliabilityMemory()
        memory.update(make_report(make_stats(), step=0), current_camera_pose=make_pose())

        at_limit = memory.update(
            make_report(step=config.stale_after_steps), current_camera_pose=make_pose()
        )
        self.assertNotEqual(at_limit.patches[0].state, RELIABILITY_STALE)

        stale = memory.update(
            make_report(step=config.stale_after_steps + 1),
            current_camera_pose=make_pose(),
        )
        self.assertEqual(stale.patches[0].state, RELIABILITY_STALE)

    def test_inconsistent_wins_over_stale(self) -> None:
        memory = ReliabilityMemory()
        memory.update(
            make_report(make_stats(), step=0, cross_view=make_cross_view(p90=0.10)),
            current_camera_pose=make_pose(),
        )
        snapshot = memory.update(make_report(step=40), current_camera_pose=make_pose())
        self.assertEqual(snapshot.patches[0].state, RELIABILITY_INCONSISTENT)

    def test_bad_frame_does_not_poison_patch_permanently(self) -> None:
        memory = ReliabilityMemory()
        memory.update(
            make_report(make_stats(), step=0, cross_view=make_cross_view(p90=0.12)),
            current_camera_pose=make_pose(),
        )
        self.assertEqual(memory.query("p0").state, RELIABILITY_INCONSISTENT)

        for step in range(1, 4):
            snapshot = memory.update(
                make_report(
                    make_stats(), step=step, cross_view=make_cross_view(p90=0.002)
                ),
                current_camera_pose=make_pose(x=0.2 * step),
            )

        self.assertLess(snapshot.patches[0].cross_view_p90_m, 0.03)
        self.assertEqual(snapshot.patches[0].state, RELIABILITY_SUPPORTED)


class TestScoresAndEwma(ReliabilityMemoryTestCase):
    def test_ewma_folds_values_with_alpha(self) -> None:
        memory = ReliabilityMemory()
        memory.update(
            make_report(make_stats(valid_ratio=0.2, incidence=60.0)),
            current_camera_pose=make_pose(),
        )
        first = memory.query("p0")
        self.assertAlmostEqual(first.valid_depth_ratio, 0.2)
        self.assertAlmostEqual(first.incidence_deg, 60.0)

        memory.update(
            make_report(make_stats(valid_ratio=0.8, incidence=20.0)),
            current_camera_pose=make_pose(x=0.5),
        )
        second = memory.query("p0")
        self.assertAlmostEqual(second.valid_depth_ratio, EWMA_ALPHA * 0.8 + (1 - EWMA_ALPHA) * 0.2)
        self.assertAlmostEqual(second.incidence_deg, EWMA_ALPHA * 20.0 + (1 - EWMA_ALPHA) * 60.0)

    def test_missing_metric_does_not_reset_accumulated_value(self) -> None:
        memory = ReliabilityMemory()
        memory.update(
            make_report(make_stats(valid_ratio=0.8, density=4000.0)),
            current_camera_pose=make_pose(),
        )
        memory.update(
            make_report(make_stats(valid_ratio=None, density=None)),
            current_camera_pose=make_pose(x=0.5),
        )
        patch = memory.query("p0")
        self.assertAlmostEqual(patch.valid_depth_ratio, 0.8)
        self.assertAlmostEqual(patch.density_per_m2, 4000.0)

    def test_score_renormalises_over_available_components(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(
                make_stats(
                    valid_ratio=1.0,
                    incidence=None,
                    density=None,
                    residual=None,
                    normal=None,
                )
            ),
            current_camera_pose=make_pose(),
        )
        self.assertAlmostEqual(snapshot.patches[0].score, 1.0)

    def test_weighted_score_uses_all_available_terms(self) -> None:
        from agent_harness.quality.contracts import QualityConfig

        threshold = QualityConfig().inconsistent_residual_p90_m
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(
                make_stats(
                    valid_ratio=1.0,
                    incidence=0.0,
                    # Twice the inconsistency threshold -> consistency term 0.
                    residual=threshold * 2.0,
                    normal=0.5,
                    density=None,
                ),
                cross_view=None,
            ),
            current_camera_pose=make_pose(),
        )
        # 0.4*1.0 (valid) + 0.3*1.0 (incidence=0deg) + 0.3*0.0 (consistency).
        self.assertAlmostEqual(snapshot.patches[0].score, 0.7)

    def test_all_metrics_missing_gives_none_score_and_unavailable_note(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(
                make_stats(
                    valid_ratio=None,
                    incidence=None,
                    density=None,
                    residual=None,
                    normal=None,
                )
            ),
            current_camera_pose=make_pose(),
        )
        self.assertIsNone(snapshot.patches[0].score)
        self.assertIn("score", memory.unavailable)

    def test_duplicate_patch_ids_are_one_observation(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(make_stats("p0"), make_stats("p0")),
            current_camera_pose=make_pose(),
        )
        self.assertEqual(snapshot.patches[0].observation_count, 1)
        self.assertIn("duplicate_patch_id", memory.unavailable)

    def test_empty_report_advances_step_without_touching_counts(self) -> None:
        memory = ReliabilityMemory()
        memory.update(make_report(make_stats(), step=0), current_camera_pose=make_pose())
        snapshot = memory.update(make_report(step=5), current_camera_pose=make_pose())

        self.assertEqual(snapshot.updated_step, 5)
        self.assertEqual(snapshot.patches[0].observation_count, 1)
        self.assertEqual(snapshot.patches[0].last_step, 0)
        self.assertIn("patch_stats", memory.unavailable)

    def test_versions_propagate_to_snapshot_and_patch(self) -> None:
        memory = ReliabilityMemory()
        snapshot = memory.update(
            make_report(make_stats(), step=7, map_version=3),
            evidence_version=5,
            current_camera_pose=make_pose(),
        )
        self.assertEqual(snapshot.updated_step, 7)
        self.assertEqual(snapshot.map_version, 3)
        self.assertEqual(snapshot.evidence_version, 5)
        self.assertEqual(snapshot.patches[0].evidence_version, 5)

    def test_snapshot_is_repeatable_and_non_mutating(self) -> None:
        memory = ReliabilityMemory()
        memory.update(make_report(make_stats()), current_camera_pose=make_pose())
        before = memory.to_dict()
        memory.snapshot()
        memory.summary()
        memory.states()
        self.assertEqual(memory.to_dict(), before)


class TestPersistence(ReliabilityMemoryTestCase):
    def test_round_trip_preserves_state_and_scores(self) -> None:
        memory = ReliabilityMemory(episode_id="ep-round-trip")
        memory.update(
            make_report(make_stats("p0"), step=0, cross_view=make_cross_view(p90=0.004)),
            current_camera_pose=make_pose(),
        )
        memory.update(
            make_report(make_stats("p0"), make_stats("p1"), step=1),
            current_camera_pose=make_pose(x=0.5),
        )
        payload = memory.to_dict()
        restored = ReliabilityMemory.from_dict(json.loads(json.dumps(payload)))

        self.assertEqual(restored.to_dict(), payload)
        self.assertEqual(restored.states(), memory.states())
        self.assertEqual(restored.summary(), memory.summary())

    def test_independent_view_counting_continues_after_reload(self) -> None:
        memory = ReliabilityMemory(episode_id="ep")
        memory.update(make_report(make_stats(), step=0), current_camera_pose=make_pose())
        memory.update(
            make_report(make_stats(), step=1), current_camera_pose=make_pose(x=0.5)
        )
        restored = ReliabilityMemory.from_dict(memory.to_dict())
        snapshot = restored.update(
            make_report(make_stats(), step=2), current_camera_pose=make_pose(x=1.0)
        )
        self.assertEqual(snapshot.patches[0].independent_view_count, 3)

    def test_corrupt_json_raises_instead_of_silently_resetting(self) -> None:
        root = self.make_root()
        path = root / "broken.json"
        path.write_text('{"episode_id": "ep", "patches": [', encoding="utf-8")
        with self.assertRaises(ValueError):
            ReliabilityMemory.load_json(path)

        path.write_text("[1, 2, 3]", encoding="utf-8")
        with self.assertRaises(ValueError):
            ReliabilityMemory.load_json(path)

        with self.assertRaises(FileNotFoundError):
            ReliabilityMemory.load_json(root / "missing.json")

    def test_episode_isolation_on_disk(self) -> None:
        root = self.make_root()
        first = ReliabilityMemory(episode_id="ep-a")
        first.update(make_report(make_stats("a0")), current_camera_pose=make_pose())
        second = ReliabilityMemory(episode_id="ep-b")
        second.update(make_report(make_stats("b0")), current_camera_pose=make_pose())

        first.save_json(root / "a.json")
        second.save_json(root / "b.json")
        loaded_a = ReliabilityMemory.load_json(root / "a.json")
        loaded_b = ReliabilityMemory.load_json(root / "b.json")

        self.assertEqual(loaded_a.episode_id, "ep-a")
        self.assertEqual(list(loaded_a.states()), ["a0"])
        self.assertEqual(loaded_b.episode_id, "ep-b")
        self.assertEqual(list(loaded_b.states()), ["b0"])

    def test_save_json_is_atomic_and_path_free(self) -> None:
        root = self.make_root()
        target = root / "nested" / "reliability_memory.json"
        memory = ReliabilityMemory(episode_id="ep")
        memory.update(make_report(make_stats()), current_camera_pose=make_pose())

        returned = memory.save_json(target)
        self.assertEqual(
            sorted(item.name for item in target.parent.iterdir()),
            ["reliability_memory.json"],
        )
        self.assertFalse(Path(returned).is_absolute())
        self.assertEqual(returned, Path(returned).as_posix())

        text = target.read_text(encoding="utf-8")
        self.assertIsInstance(json.loads(text), dict)
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", text))

        # A second save replaces the file in place, still without temp residue.
        memory.save_json(target)
        self.assertEqual(
            sorted(item.name for item in target.parent.iterdir()),
            ["reliability_memory.json"],
        )

    def test_unknown_patch_round_trips_as_unknown(self) -> None:
        payload = {
            "episode_id": "ep",
            "updated_step": 3,
            "map_version": 2,
            "evidence_version": 1,
            "patches": [{"patch_id": "never_seen", "observation_count": 0}],
            "last_camera_poses": {},
            "unavailable": ["camera_pose"],
        }
        memory = ReliabilityMemory.from_dict(payload)
        patch = memory.query("never_seen")

        self.assertEqual(patch.state, RELIABILITY_UNKNOWN)
        self.assertIsNone(patch.score)
        self.assertEqual(memory.summary()[RELIABILITY_UNKNOWN], 1)
        self.assertIn("camera_pose", memory.unavailable)

    def test_from_dict_recomputes_summary_and_states(self) -> None:
        memory = ReliabilityMemory(episode_id="ep")
        memory.update(make_report(make_stats("p0")), current_camera_pose=make_pose())
        memory.update(
            make_report(make_stats("p1"), cross_view=make_cross_view(p90=0.10)),
            current_camera_pose=make_pose(x=0.5),
        )
        self.assertEqual(memory.summary()[RELIABILITY_PROVISIONAL], 1)
        self.assertEqual(memory.summary()[RELIABILITY_INCONSISTENT], 1)

        restored = ReliabilityMemory.from_dict(memory.to_dict())
        self.assertEqual(restored.summary(), memory.summary())
        self.assertEqual(restored.states(), {"p0": RELIABILITY_PROVISIONAL, "p1": RELIABILITY_INCONSISTENT})


class TestValidation(ReliabilityMemoryTestCase):
    def test_config_weight_validation(self) -> None:
        with self.assertRaises(ValueError):
            ReliabilityMemory(config=QualityConfig(score_weights=(0.0, 0.0, 0.0)))
        with self.assertRaises(ValueError):
            ReliabilityMemory(config=QualityConfig(score_weights=(1.0, 0.0)))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ReliabilityMemory(config=QualityConfig(score_weights=(0.4, -0.3, 0.3)))

    def test_report_and_sensor_are_required(self) -> None:
        memory = ReliabilityMemory()
        with self.assertRaises(TypeError):
            memory.update(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            memory.update(object())  # type: ignore[arg-type]

    def test_patch_stats_entry_without_id_is_rejected(self) -> None:
        memory = ReliabilityMemory()
        report = make_report(make_stats(""))
        with self.assertRaises(ValueError):
            memory.update(report, current_camera_pose=make_pose())


if __name__ == "__main__":
    unittest.main()
