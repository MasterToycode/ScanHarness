"""Tests for :mod:`agent_harness.quality.predicted` (M4-2.2B).

Runs entirely without Isaac: a real :class:`m2b.mapping.VoxelMap` is painted by
direct ``state`` writes (the same pattern as ``test_m3_2_completeness.py``), and
a real :class:`~agent_harness.evidence.patches.SurfacePatchIndex` supplies patch
normals wherever a test needs them.

Coverage map (label -> test class):

(a) empty map -> everything unavailable, confidence < 0.2 .. TestNoEvidence
(b) known plane: area / distance / confidence / no-GT keys .. TestKnownSurface
(c) far view lowers sampling density ....................... TestKnownSurface
(d) normal sign does not change incidence .................. TestKnownSurface
(e) no patch index -> incidence unavailable ................ TestKnownSurface
(f) nothing in view -> area 0, distance falls back ......... TestKnownSurface
(g) free-unknown visible fraction high / zero .............. TestUnknownFraction
(h) map without ``_centres`` still predicts ................ TestUnknownFraction
(i) intrinsics None -> fov 60 fallback, flagged ............ TestPredictionInputs
(j) Transform object == ndarray pose ...................... TestPredictionInputs
(k) malformed pose / missing candidate id raise ........... TestPredictionInputs
(l) reliability state raises confidence .................... TestReliability
(m) deterministic + JSON serialisable ..................... TestReliability
(n) deterministic capped subsample ........................ TestSubsample

Run::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest discover -s tests -p "test_m4_2_2b_predicted.py" -t . -v
"""

from __future__ import annotations

import json
import math
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np

from m2b.mapping import FREE, SURFACE, MapSpec, VoxelMap

from agent_harness.evidence.patches import SurfacePatchIndex
from agent_harness.quality import predicted as predicted_mod
from agent_harness.quality.contracts import (
    RELIABILITY_SUPPORTED,
    RELIABILITY_UNKNOWN,
    PatchReliability,
    ReliabilitySnapshot,
)
from agent_harness.quality.predicted import predict_candidate_quality
from rgbd_recon.types import CameraIntrinsics

RES = 0.05
BOUNDS = ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
#: VoxelMap adds the M2-B 0.5 m pad, so ``lo = (-1, -1, -1)`` and dims are 40^3.
PLANE_K = 20  # z = -1 + 20.5 * 0.05 = 0.025 m
CAMERA_Z = 1.025  # exactly 1.0 m above the plane


# --------------------------------------------------------------------- fixtures
def new_map() -> VoxelMap:
    return VoxelMap(MapSpec(res=RES), BOUNDS)


def flat_of(target_map: Any, ijk: np.ndarray) -> np.ndarray:
    dims = np.asarray(target_map.dims, dtype=np.int64)
    ijk = np.asarray(ijk, dtype=np.int64).reshape(-1, 3)
    return (
        ijk[:, 0] * (dims[1] * dims[2])
        + ijk[:, 1] * dims[2]
        + ijk[:, 2]
    )


def paint_plane(target_map: VoxelMap, *, i0: int = 12, i1: int = 28) -> np.ndarray:
    """Paint a 16x16 one-voxel-thick SURFACE plane; return its flat indices."""
    ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(i0, i1), indexing="ij")
    ijk = np.stack((ii.ravel(), jj.ravel(), np.full(ii.size, PLANE_K)), axis=-1)
    flat = flat_of(target_map, ijk)
    target_map.state[flat] = SURFACE
    target_map._recount()
    return flat


def paint_free_block(
    target_map: VoxelMap, *, i0: int = 18, i1: int = 22, k: int = 10
) -> np.ndarray:
    """Paint a 4x4x1 FREE block whose +-Z neighbours are still UNKNOWN."""
    ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(i0, i1), indexing="ij")
    ijk = np.stack((ii.ravel(), jj.ravel(), np.full(ii.size, k)), axis=-1)
    flat = flat_of(target_map, ijk)
    target_map.state[flat] = FREE
    target_map._recount()
    return flat


def looking_down_pose(x: float = 0.0, y: float = 0.0, z: float = CAMERA_Z) -> np.ndarray:
    """Optical +Z points to world -Z (camera above the plane, looking down)."""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = (float(x), float(y), float(z))
    return pose


class _Transform:
    """Minimal duck-typed ``Transform`` exposing ``matrix()``."""

    def __init__(self, matrix: np.ndarray) -> None:
        self._matrix = np.asarray(matrix, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        return self._matrix


class _FakePatchIndex:
    """One-patch index with a caller-chosen normal (for sign-invariance tests)."""

    def __init__(self, normal: tuple[float, float, float]) -> None:
        self._normal = tuple(float(value) for value in normal)

    def patch_id_of_flat(self, flat: int) -> str:  # noqa: ARG002 - duck typing
        return "p_fake"

    def record(self, patch_id: str) -> Any:
        if str(patch_id) != "p_fake":
            return None
        return SimpleNamespace(
            normal_world=self._normal,
            centroid_world_m=(0.0, 0.0, 0.025),
        )


class _BareMap:
    """Map with only ``state`` / ``lo`` / ``dims`` / ``res`` (no ``_centres``)."""

    def __init__(self, source: VoxelMap) -> None:
        self.state = source.state.copy()
        self.lo = np.array(source.lo, dtype=np.float64)
        self.dims = np.array(source.dims, dtype=np.int64)
        self.res = float(source.res)
        self.n = int(self.dims[0] * self.dims[1] * self.dims[2])


def make_candidate(
    *,
    candidate_id: str = "cand_0",
    pose: Any | None = None,
    patch_ids: tuple[str, ...] = (),
    standoff_m: float | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        candidate_id=candidate_id,
        camera_pose_world_optical=looking_down_pose() if pose is None else pose,
        target_patch_ids=patch_ids,
        standoff_m=standoff_m,
    )


def intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0
    )


def evidence_counts(quality: Any) -> dict[str, str]:
    counts: dict[str, str] = {}
    for item in quality.supporting_evidence:
        if "=" in item:
            key, value = item.split("=", 1)
            counts[key] = value
    return counts


def all_mapping_keys(payload: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.append(str(key))
            keys.extend(all_mapping_keys(value))
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            keys.extend(all_mapping_keys(item))
    return keys


def plane_with_index(*, patch_size_m: float = 0.5):
    target_map = new_map()
    paint_plane(target_map)
    index = SurfacePatchIndex.from_map(target_map, patch_size_m=patch_size_m)
    return target_map, index


# ------------------------------------------------------------------- no evidence
class TestNoEvidence(unittest.TestCase):
    def test_empty_map_yields_none_and_unavailable(self) -> None:
        quality = predict_candidate_quality(make_candidate(), target_map=new_map())

        self.assertIsNone(quality.predicted_valid_depth_ratio)
        self.assertIsNone(quality.predicted_working_distance_m)
        self.assertIsNone(quality.predicted_incidence_quality)
        self.assertIsNone(quality.predicted_visible_known_surface_m2)
        self.assertIsNone(quality.predicted_sampling_density)
        self.assertIsNone(quality.unknown_visible_fraction)
        for key, value in quality.quality_vector.items():
            self.assertIsNone(value, key)

        for expected in (
            "valid_depth_ratio_model",
            "intrinsics",
            "predicted_working_distance_m",
            "predicted_incidence_quality",
            "predicted_visible_known_surface_m2",
            "predicted_sampling_density",
            "unknown_visible_fraction",
        ):
            self.assertIn(expected, quality.unavailable)
        self.assertLess(quality.prediction_confidence, 0.2)

    def test_empty_map_has_no_occlusion_note_and_no_gt(self) -> None:
        quality = predict_candidate_quality(make_candidate(), target_map=new_map())
        self.assertIn("no_occlusion_model", quality.supporting_evidence)
        self.assertIn("map_has_no_surface_voxels", quality.supporting_evidence)

        payload = quality.as_dict()
        text = json.dumps(payload, sort_keys=True).lower()
        self.assertNotIn("gt", text)
        for key in all_mapping_keys(payload):
            lowered = key.lower()
            self.assertFalse(lowered.startswith("gt"), key)
            self.assertNotIn("ground_truth", lowered, key)

    def test_candidate_id_passthrough(self) -> None:
        quality = predict_candidate_quality(
            make_candidate(candidate_id="cand_42"), target_map=new_map()
        )
        self.assertEqual(quality.candidate_id, "cand_42")
        self.assertEqual(quality.as_dict()["candidate_id"], "cand_42")


# ---------------------------------------------------------------- known surface
class TestKnownSurface(unittest.TestCase):
    def test_plane_in_view_area_distance_confidence(self) -> None:
        target_map, index = plane_with_index()
        state_before = target_map.state.copy()

        quality = predict_candidate_quality(
            make_candidate(),
            target_map=target_map,
            patch_index=index,
            intrinsics=intrinsics(),
        )

        self.assertEqual(int(evidence_counts(quality)["visible_known_surface_points"]), 256)
        self.assertAlmostEqual(
            quality.predicted_visible_known_surface_m2, 256 * RES * RES, places=9
        )
        self.assertGreaterEqual(quality.predicted_working_distance_m, 0.95)
        self.assertLessEqual(quality.predicted_working_distance_m, 1.20)
        self.assertGreater(quality.predicted_incidence_quality, 0.90)
        self.assertGreater(quality.predicted_sampling_density, 0.0)
        self.assertEqual(quality.unknown_visible_fraction, 0.0)
        self.assertGreater(quality.prediction_confidence, 0.5)
        self.assertIn("no_occlusion_model", quality.supporting_evidence)
        self.assertIn("incidence_from_patch_normals", quality.supporting_evidence)
        self.assertNotIn("predicted_incidence_quality", quality.unavailable)

        # The predictor is read-only on the map.
        self.assertTrue(np.array_equal(target_map.state, state_before))

    def test_far_view_lowers_sampling_density(self) -> None:
        target_map, index = plane_with_index()
        near = predict_candidate_quality(
            make_candidate(pose=looking_down_pose(z=1.025)),
            target_map=target_map,
            patch_index=index,
            intrinsics=intrinsics(),
        )
        far = predict_candidate_quality(
            make_candidate(pose=looking_down_pose(z=2.525)),
            target_map=target_map,
            patch_index=index,
            intrinsics=intrinsics(),
        )
        self.assertGreater(far.predicted_working_distance_m, near.predicted_working_distance_m)
        self.assertLess(
            far.predicted_sampling_density, 0.5 * near.predicted_sampling_density
        )
        self.assertLess(
            far.quality_vector["sampling_score"], near.quality_vector["sampling_score"]
        )

    def test_normal_sign_does_not_change_incidence(self) -> None:
        target_map = new_map()
        paint_plane(target_map)
        candidate = make_candidate()
        positive = predict_candidate_quality(
            candidate,
            target_map=target_map,
            patch_index=_FakePatchIndex((0.0, 0.0, 1.0)),
            intrinsics=intrinsics(),
        )
        negative = predict_candidate_quality(
            candidate,
            target_map=target_map,
            patch_index=_FakePatchIndex((0.0, 0.0, -1.0)),
            intrinsics=intrinsics(),
        )
        self.assertAlmostEqual(
            positive.predicted_incidence_quality,
            negative.predicted_incidence_quality,
            places=12,
        )

    def test_without_patch_index_incidence_unavailable(self) -> None:
        target_map = new_map()
        paint_plane(target_map)
        quality = predict_candidate_quality(
            make_candidate(), target_map=target_map, intrinsics=intrinsics()
        )
        self.assertIsNone(quality.predicted_incidence_quality)
        self.assertIn("predicted_incidence_quality", quality.unavailable)
        self.assertIn("no_patch_index_for_normals", quality.supporting_evidence)
        self.assertEqual(quality.quality_vector["incidence_score"], None)
        # Visible-area evidence is unaffected by the missing normals.
        self.assertAlmostEqual(
            quality.predicted_visible_known_surface_m2, 256 * RES * RES, places=9
        )

    def test_surface_exists_but_nothing_in_view(self) -> None:
        target_map = new_map()
        paint_plane(target_map)
        looking_up = np.eye(4, dtype=np.float64)
        looking_up[:3, 3] = (0.0, 0.0, CAMERA_Z)
        quality = predict_candidate_quality(
            make_candidate(pose=looking_up, standoff_m=0.6),
            target_map=target_map,
            intrinsics=intrinsics(),
        )
        self.assertEqual(quality.predicted_visible_known_surface_m2, 0.0)
        self.assertAlmostEqual(quality.predicted_working_distance_m, 0.6, places=9)
        self.assertEqual(quality.quality_vector["known_surface_score"], None)
        self.assertIn("no_known_surface_in_view", quality.supporting_evidence)
        self.assertIn("working_distance_from_candidate_standoff", quality.supporting_evidence)

    def test_target_patch_missing_from_index_does_not_crash(self) -> None:
        target_map, index = plane_with_index()
        looking_up = np.eye(4, dtype=np.float64)
        looking_up[:3, 3] = (0.0, 0.0, CAMERA_Z)
        quality = predict_candidate_quality(
            make_candidate(
                pose=looking_up,
                patch_ids=("p_99_99_99",),
                standoff_m=None,
            ),
            target_map=target_map,
            patch_index=index,
            intrinsics=intrinsics(),
        )
        self.assertIsNone(quality.predicted_working_distance_m)
        self.assertIn("predicted_working_distance_m", quality.unavailable)


# --------------------------------------------------------------- unknown fraction
class TestUnknownFraction(unittest.TestCase):
    def test_free_unknown_block_dominates_view(self) -> None:
        target_map = new_map()
        paint_free_block(target_map)
        quality = predict_candidate_quality(
            make_candidate(), target_map=target_map, intrinsics=intrinsics()
        )
        self.assertGreater(quality.unknown_visible_fraction, 0.99)
        self.assertEqual(
            quality.quality_vector["known_surface_score"],
            0.0,
        )
        self.assertIn("unknown_fraction_upper_bound", quality.supporting_evidence)
        self.assertIn("visible_free_unknown_points=16", quality.supporting_evidence)

    def test_no_free_voxels_means_zero_unknown_fraction(self) -> None:
        target_map = new_map()
        paint_plane(target_map)
        quality = predict_candidate_quality(
            make_candidate(), target_map=target_map, intrinsics=intrinsics()
        )
        self.assertEqual(quality.unknown_visible_fraction, 0.0)
        self.assertEqual(quality.quality_vector["known_surface_score"], 1.0)

    def test_map_without_centres_helper_still_predicts(self) -> None:
        reference = new_map()
        paint_plane(reference)
        bare = _BareMap(reference)
        quality = predict_candidate_quality(
            make_candidate(), target_map=bare, intrinsics=intrinsics()
        )
        self.assertEqual(int(evidence_counts(quality)["visible_known_surface_points"]), 256)
        self.assertAlmostEqual(
            quality.predicted_visible_known_surface_m2, 256 * RES * RES, places=9
        )
        self.assertEqual(quality.unknown_visible_fraction, 0.0)


# ------------------------------------------------------------------ prediction inputs
class TestPredictionInputs(unittest.TestCase):
    def test_missing_intrinsics_uses_fov60_and_flags_it(self) -> None:
        target_map = new_map()
        paint_plane(target_map)
        with_fallback = predict_candidate_quality(
            make_candidate(), target_map=target_map
        )
        self.assertIn("intrinsics_fov60_fallback", with_fallback.supporting_evidence)
        self.assertIn("intrinsics", with_fallback.unavailable)
        self.assertGreater(
            int(evidence_counts(with_fallback)["visible_known_surface_points"]), 0
        )
        self.assertGreaterEqual(with_fallback.predicted_working_distance_m, 0.9)

        explicit = predict_candidate_quality(
            make_candidate(), target_map=target_map, intrinsics=intrinsics()
        )
        self.assertIn("intrinsics_from_input", explicit.supporting_evidence)
        self.assertNotIn("intrinsics", explicit.unavailable)

    def test_transform_object_matches_ndarray_pose(self) -> None:
        target_map = new_map()
        paint_plane(target_map)
        as_array = predict_candidate_quality(
            make_candidate(pose=looking_down_pose()),
            target_map=target_map,
            intrinsics=intrinsics(),
        )
        as_transform = predict_candidate_quality(
            make_candidate(pose=_Transform(looking_down_pose())),
            target_map=target_map,
            intrinsics=intrinsics(),
        )
        self.assertEqual(as_array.as_dict(), as_transform.as_dict())

    def test_malformed_pose_raises(self) -> None:
        target_map = new_map()
        with self.assertRaises(ValueError):
            predict_candidate_quality(
                make_candidate(pose=np.eye(3)),
                target_map=target_map,
                intrinsics=intrinsics(),
            )
        bad_bottom = looking_down_pose()
        bad_bottom[3, :] = (1.0, 2.0, 3.0, 4.0)
        with self.assertRaises(ValueError):
            predict_candidate_quality(
                make_candidate(pose=bad_bottom),
                target_map=target_map,
                intrinsics=intrinsics(),
            )

    def test_candidate_without_id_raises(self) -> None:
        target_map = new_map()
        with self.assertRaises(TypeError):
            predict_candidate_quality(
                SimpleNamespace(camera_pose_world_optical=looking_down_pose()),
                target_map=target_map,
            )


# --------------------------------------------------- reliability, determinism, json
class TestReliability(unittest.TestCase):
    def _quality(self, reliability: Any | None):
        target_map, index = plane_with_index()
        return predict_candidate_quality(
            make_candidate(patch_ids=("p_fake",)),
            target_map=target_map,
            patch_index=index,
            reliability=reliability,
            intrinsics=intrinsics(),
        )

    def test_supported_patch_raises_confidence(self) -> None:
        unknown = ReliabilitySnapshot(
            episode_id="ep",
            updated_step=1,
            map_version=1,
            evidence_version=0,
            patches=(
                PatchReliability(patch_id="p_fake", state=RELIABILITY_UNKNOWN),
            ),
        )
        supported = ReliabilitySnapshot(
            episode_id="ep",
            updated_step=1,
            map_version=1,
            evidence_version=0,
            patches=(
                PatchReliability(patch_id="p_fake", state=RELIABILITY_SUPPORTED),
            ),
        )
        bare = self._quality(None)
        with_unknown = self._quality(unknown)
        with_supported = self._quality(supported)
        # UNKNOWN means "no evidence yet" and must not inflate the confidence.
        self.assertAlmostEqual(
            with_unknown.prediction_confidence, bare.prediction_confidence, places=12
        )
        self.assertIn(
            "reliability_patch_coverage=0/1", with_unknown.supporting_evidence
        )
        self.assertGreater(
            with_supported.prediction_confidence, with_unknown.prediction_confidence
        )
        self.assertIn(
            "reliability_patch_coverage=1/1", with_supported.supporting_evidence
        )

    def test_duck_typed_reliability_snapshot(self) -> None:
        duck = SimpleNamespace(
            patches=(SimpleNamespace(patch_id="p_fake", state=RELIABILITY_SUPPORTED),)
        )
        snapshot = ReliabilitySnapshot(
            episode_id="ep",
            updated_step=1,
            map_version=1,
            evidence_version=0,
            patches=(
                PatchReliability(patch_id="p_fake", state=RELIABILITY_SUPPORTED),
            ),
        )
        self.assertAlmostEqual(
            self._quality(duck).prediction_confidence,
            self._quality(snapshot).prediction_confidence,
            places=12,
        )

    def test_confidence_grows_with_evidence(self) -> None:
        empty = predict_candidate_quality(make_candidate(), target_map=new_map())
        target_map = new_map()
        paint_plane(target_map)
        plane_only = predict_candidate_quality(
            make_candidate(), target_map=target_map, intrinsics=intrinsics()
        )
        target_map, index = plane_with_index()
        plane_normals = predict_candidate_quality(
            make_candidate(),
            target_map=target_map,
            patch_index=index,
            intrinsics=intrinsics(),
        )
        self.assertLess(empty.prediction_confidence, plane_only.prediction_confidence)
        self.assertLess(
            plane_only.prediction_confidence, plane_normals.prediction_confidence
        )
        self.assertIn(
            "prediction_confidence_is_heuristic_not_calibrated",
            plane_normals.supporting_evidence,
        )

    def test_deterministic_and_json_serialisable(self) -> None:
        target_map, index = plane_with_index()
        first = predict_candidate_quality(
            make_candidate(candidate_id="cand_json"),
            target_map=target_map,
            patch_index=index,
            intrinsics=intrinsics(),
        )
        second = predict_candidate_quality(
            make_candidate(candidate_id="cand_json"),
            target_map=target_map,
            patch_index=index,
            intrinsics=intrinsics(),
        )
        self.assertEqual(first.as_dict(), second.as_dict())
        payload = first.as_dict()
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        self.assertEqual(json.loads(text)["candidate_id"], "cand_json")
        self.assertTrue(math.isfinite(payload["prediction_confidence"]))
        self.assertIn("quality_vector", payload)


class TestSubsample(unittest.TestCase):
    def test_capped_subsample_is_deterministic(self) -> None:
        indices = np.arange(25000, dtype=np.int64)
        kept, trimmed = predicted_mod._subsample(indices, 20000)
        self.assertTrue(trimmed)
        # A strided plan is an upper bound on the cap (stride=2 keeps 12500).
        self.assertLessEqual(kept.size, 20000)
        self.assertEqual(kept.size, 12500)
        again, _ = predicted_mod._subsample(indices, 20000)
        self.assertTrue(np.array_equal(kept, again))
        self.assertEqual(int(kept[0]), 0)
        self.assertEqual(int(kept[-1]), 24998)

        small, trimmed_small = predicted_mod._subsample(np.arange(10), 20000)
        self.assertFalse(trimmed_small)
        self.assertEqual(small.size, 10)


if __name__ == "__main__":
    unittest.main()
