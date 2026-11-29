"""M4-3.2 Batch 0.1 -- version / cache consistency audit (read-only + two key fixes).

The audit checks the four version stamps an agent reads (``map_version``,
``env_version``, ``state_version``, ``evidence_version``) against the content
they claim to describe, and the two caches that can serve a stale object behind
a fresh stamp:

1. ``TargetEnvMap`` fusion vs ``BeliefMap.map_version``: content vs version.
2. quality gate OFF: the simulator can fuse a frame the belief then rejects, so
   map content moves while ``map_version`` stays put (the gate is the only
   coupling today; ``m2b/platform/isaac_sim.py`` ``_fuse_pending``).
3. ``EpisodeMapStore`` duplicate version: the store raises ``FileExistsError``
   and keeps the older content; ``scan_loop_v2._save_map_version`` swallows it.
4. snapshot two-segment cache: the key must include ``env_version`` (fixed).
5. evidence per-patch cache: the key must include ``boundary_fraction`` and
   ``sample_counts_by_patch``; ``map_version`` is deliberately absent (fixed).
6. the four stamps never decrease across accepted, empty and rejected frames.

Every fixture is the real production class (``TargetEnvMap`` / ``VoxelMap`` /
``BeliefMap`` / ``EnvironmentMapAdapter`` / ``WorldModel`` / ``SnapshotBuilder``
/ ``EvidenceBuilder`` / ``EpisodeMapStore``); no Isaac, no ground truth, no
pytest.  Run with the project interpreter::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest tests.test_m4_3_2_b01_versions -v
"""

from __future__ import annotations

import hashlib
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from agent_harness.belief import BeliefMap
from agent_harness.evidence.builder import EvidenceBuilder
from agent_harness.recording.map_store import EpisodeMapStore
from agent_harness.regions import GenericRegionGrid
from agent_harness.world.env_map import EnvironmentMapAdapter
from agent_harness.world.snapshot import SnapshotBuilder
from agent_harness.world.types import (
    LAYER_ENVIRONMENT,
    LAYER_ROBOT,
    LAYER_TARGET,
    STATUS_AVAILABLE,
    WORLD_SCHEMA_VERSION,
    EnvironmentLayerSnapshot,
    LayerMeta,
    PatchSummary,
    RobotSensorState,
    TargetLayerSnapshot,
    WorldState,
)
from agent_harness.world.world_state import WorldModel
from m2b.mapping.target_env import TargetEnvMap
from m2b.mapping.voxel_map import SURFACE, MapSpec, VoxelMap

try:  # another agent is editing this module; a transient break must not kill the audit
    from agent_harness.scan_loop_v2 import AgentScanLoopV2
except Exception as _scan_loop_error:  # pragma: no cover - only on a broken edit
    AgentScanLoopV2 = None  # type: ignore[assignment]
    _SCAN_LOOP_ERROR = f"{type(_scan_loop_error).__name__}: {_scan_loop_error}"
else:
    _SCAN_LOOP_ERROR = ""

# ------------------------------------------------------------------ fixture numbers
WIDTH, HEIGHT = 80, 60
FX = FY = 40.0
CX = (WIDTH - 1) / 2.0
CY = (HEIGHT - 1) / 2.0
RES_M = 0.05
WORLD_BOUNDS = ((-0.8, -0.8, 0.0), (0.8, 0.8, 1.6))
TERRAIN_BOUNDS = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
IDENTITY = np.eye(4, dtype=np.float64)


def _intrinsics():
    k = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]], dtype=np.float64)
    return types.SimpleNamespace(
        fx=FX, fy=FY, cx=CX, cy=CY, width=WIDTH, height=HEIGHT, K=k
    )


class _Pose:
    """Minimal ``Transform`` stand-in exposing ``matrix()`` (belief needs it)."""

    def __init__(self, translation=(0.0, 0.0, 0.0)) -> None:
        self._matrix = np.eye(4, dtype=np.float64)
        self._matrix[:3, 3] = np.asarray(translation, dtype=np.float64)

    def matrix(self) -> np.ndarray:
        return self._matrix.copy()


def _depth_frame(z_m: float = 1.0, *, target_label: int = 1):
    """A camera-optical frame looking down +Z: a flat patch at ``z_m``."""
    depth = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float64)
    labels = np.zeros((HEIGHT, WIDTH), dtype=np.int32)
    depth[15:45, 20:60] = float(z_m)
    labels[15:45, 20:60] = int(target_label)
    return depth, labels


def _sensor(depth, pose, *, valid: bool = True, reason=None, target_mask=None):
    return types.SimpleNamespace(
        depth=depth,
        intrinsics=_intrinsics(),
        poses=types.SimpleNamespace(mapping=pose, actual=pose),
        timestamp=0.5,
        simulation_frame_id=1,
        observation_valid=bool(valid),
        invalid_reason=reason,
        depth_valid_pixels=int(np.count_nonzero(np.isfinite(depth))),
        target_mask=target_mask,
    )


def _observation(sensor, camera_pose):
    return types.SimpleNamespace(
        sensor=sensor,
        robot=types.SimpleNamespace(
            base_pose=IDENTITY.copy(),
            camera_pose=camera_pose,
            joint_positions_rad=(0.0,) * 6,
        ),
        camera_pose=camera_pose,
        accumulated_target_cloud=None,
    )


def _target_env() -> TargetEnvMap:
    return TargetEnvMap(MapSpec(res=RES_M, pad=0.0), bounds=WORLD_BOUNDS)


def _fuse(target_env: TargetEnvMap, depth, labels, pose=None) -> dict:
    """Exactly what ``isaac_sim._fuse_pending`` does when the gate is off."""
    pose = _Pose() if pose is None else pose
    return target_env.update(depth, labels, pose.matrix(), _intrinsics().K)


def _content_hash(voxel_map) -> str:
    """SHA-256 over the three arrays that describe the voxel content."""
    digest = hashlib.sha256()
    for name in ("state", "dirs", "done"):
        array = np.ascontiguousarray(np.asarray(getattr(voxel_map, name)))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _accept(belief: BeliefMap, sensor, *, step: int = 0, obs_id: str = "obs"):
    return belief.update_from_observation(
        _observation(sensor, sensor.poses.actual),
        decision_step=step,
        observation_id=obs_id,
        map_version_before=belief.map_version,
    )


def _surface_grid() -> VoxelMap:
    return VoxelMap(MapSpec(res=RES_M, pad=0.0), bounds=TERRAIN_BOUNDS)


def _flat_index(voxel_map, ijk) -> int:
    dims = [int(v) for v in np.asarray(voxel_map.dims).reshape(-1)]
    i, j, k = (int(v) for v in ijk)
    return i * dims[1] * dims[2] + j * dims[2] + k


def _write_surface(voxel_map, ijk_list, *, done: int = 0, dirs: int = 1) -> None:
    for ijk in ijk_list:
        flat = _flat_index(voxel_map, ijk)
        voxel_map.state[flat] = SURFACE
        voxel_map.dirs[flat] = np.uint32(dirs)
        voxel_map.done[flat] = np.uint8(done)
    voxel_map._recount()


def _patch_metrics(evidence) -> dict[str, object]:
    return {patch.patch_id: patch for patch in evidence.patches}


def _all_obs_count(voxel_map) -> dict[str, np.ndarray]:
    return {"obs_count": np.ones(int(voxel_map.n), dtype=np.int32)}


# --------------------------------------------------------------------------- #
# 1. TargetEnvMap content vs BeliefMap.map_version
# --------------------------------------------------------------------------- #
class TestTargetMapVersionSemantics(unittest.TestCase):
    """What ``map_version`` actually counts, and where that diverges from content.

    ``agent_harness/belief.py`` counts *accepted observations*
    (``_map_version = before + 1`` on the accept path, ``belief.py:426-427``),
    not content changes.  Two frames therefore matter here: an identical
    re-observation (content unchanged) and a frame that adds surface voxels.
    """

    def test_identical_second_frame_keeps_content_but_bumps_map_version(self):
        target_env = _target_env()
        belief = BeliefMap(target_env, GenericRegionGrid())
        depth, labels = _depth_frame()
        pose = _Pose()

        first = _fuse(target_env, depth, labels, pose)
        hash_after_first = _content_hash(target_env.target)
        accepted_first = _accept(belief, _sensor(depth, pose), step=0, obs_id="obs_1")
        self.assertTrue(accepted_first.accepted)
        self.assertEqual(accepted_first.map_version, 1)
        self.assertGreater(first["target"]["n_surface_new"], 0)

        second = _fuse(target_env, depth, labels, pose)
        hash_after_second = _content_hash(target_env.target)
        accepted_second = _accept(belief, _sensor(depth, pose), step=1, obs_id="obs_2")

        # content: the identical frame wrote nothing new
        self.assertEqual(second["target"]["n_surface_new"], 0)
        self.assertEqual(second["target"]["n_free_new"], 0)
        self.assertEqual(hash_after_first, hash_after_second)
        # version: still advances because an *accepted observation* was counted
        self.assertTrue(accepted_second.accepted)
        self.assertEqual(accepted_second.new_surface_voxels, 0)
        self.assertEqual(accepted_second.map_version, 2)
        self.assertEqual(belief.map_version, 2)

    def test_new_surface_voxels_change_content_and_advance_the_version(self):
        target_env = _target_env()
        belief = BeliefMap(target_env, GenericRegionGrid())
        depth, labels = _depth_frame(z_m=1.0)
        _fuse(target_env, depth, labels, _Pose())
        _accept(belief, _sensor(depth, _Pose()), step=0, obs_id="obs_1")
        hash_before = _content_hash(target_env.target)

        moved = _Pose((0.0, 0.0, 0.2))  # same image, camera 20 cm further back
        delta = _fuse(target_env, depth, labels, moved)
        hash_after = _content_hash(target_env.target)
        accepted = _accept(belief, _sensor(depth, moved), step=1, obs_id="obs_2")

        self.assertGreater(delta["target"]["n_surface_new"], 0)
        self.assertNotEqual(hash_before, hash_after)
        self.assertTrue(accepted.accepted)
        self.assertGreater(accepted.new_surface_voxels, 0)
        self.assertEqual(accepted.map_version, 2)

    def test_all_non_target_frame_is_accepted_with_zero_hits_and_bumps_the_version(self):
        """An env-only frame the belief sees through an all-False target mask.

        ``belief.update_from_observation`` validates depth *before* applying
        ``sensor.target_mask`` (belief.py:350-365); an all-False mask therefore
        yields ``hit_voxels == 0`` but still takes the accept path, so
        ``map_version`` advances although the target map did not change.
        """

        target_env = _target_env()
        belief = BeliefMap(target_env, GenericRegionGrid())
        depth, labels = _depth_frame()
        pose = _Pose()
        _fuse(target_env, depth, labels, pose)
        _accept(belief, _sensor(depth, pose), step=0, obs_id="obs_1")
        hash_before = _content_hash(target_env.target)

        empty_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        env_depth, env_labels = _depth_frame(target_label=0)
        delta = _fuse(target_env, env_depth, env_labels, pose)
        self.assertEqual(delta["target"]["n_surface_new"], 0)
        accepted = _accept(
            belief,
            _sensor(env_depth, pose, target_mask=empty_mask),
            step=1,
            obs_id="obs_2",
        )

        self.assertEqual(_content_hash(target_env.target), hash_before)
        self.assertTrue(accepted.accepted)
        self.assertEqual(accepted.hit_voxels, 0)
        self.assertEqual(accepted.new_surface_voxels, 0)
        self.assertEqual(accepted.map_version, 2)


# --------------------------------------------------------------------------- #
# 2. quality gate OFF: fused but rejected -> content moves, version does not
# --------------------------------------------------------------------------- #
class TestQualityGateDecoupling(unittest.TestCase):
    """``m2b/platform/isaac_sim.py`` ``_fuse_pending`` only skips the fusion when
    ``self._quality_config.enabled`` is true (the ``if`` at ``isaac_sim.py:656``
    wraps the invalid-frame branch; the ``elif sensor.depth_valid_pixels > 0``
    at ``:679`` fuses and bumps ``_map_revision`` at ``:686`` otherwise).

    With the gate **off**, a frame the belief then rejects still lands in
    ``target_env``, so the map content moves while ``map_version`` stays put.
    These tests pin that divergence with real objects: the fusion writes, then
    the belief rejects.
    """

    def test_rejected_frame_still_mutates_the_target_map(self):
        target_env = _target_env()
        belief = BeliefMap(target_env, GenericRegionGrid())
        depth, labels = _depth_frame(z_m=1.0)
        pose = _Pose()
        _fuse(target_env, depth, labels, pose)
        _accept(belief, _sensor(depth, pose), step=0, obs_id="obs_1")
        hash_before = _content_hash(target_env.target)
        version_before = belief.map_version

        moved = _Pose((0.0, 0.0, 0.2))
        invalid_sensor = _sensor(
            depth, moved, valid=False, reason="depth_frame_invalid"
        )
        delta = _fuse(target_env, depth, labels, moved)  # gate off: fused anyway
        result = _accept(belief, invalid_sensor, step=1, obs_id="obs_2")

        self.assertGreater(delta["target"]["n_surface_new"], 0)
        self.assertNotEqual(_content_hash(target_env.target), hash_before)
        self.assertFalse(result.accepted)
        self.assertEqual(result.map_version, version_before)
        self.assertEqual(belief.map_version, version_before)
        self.assertIn("observation_invalid", result.reason or "")
        self.assertIn("depth_frame_invalid", result.reason or "")

    def test_reason_names_the_sensor_cause_so_the_loop_can_tell_them_apart(self):
        target_env = _target_env()
        belief = BeliefMap(target_env, GenericRegionGrid())
        depth, labels = _depth_frame()
        pose = _Pose()
        _fuse(target_env, depth, labels, pose)

        result = _accept(
            belief,
            _sensor(depth, pose, valid=False, reason="near_clip_ratio_exceeded"),
            step=0,
            obs_id="obs_1",
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "observation_invalid: near_clip_ratio_exceeded")
        self.assertEqual(belief.map_version, 0)


# --------------------------------------------------------------------------- #
# 3. EpisodeMapStore duplicate version + the loop's silent swallow
# --------------------------------------------------------------------------- #
class TestMapStoreDuplicateVersion(unittest.TestCase):
    """A version is write-once: a second write raises and the old bytes win.

    ``EpisodeMapStore._save`` raises ``FileExistsError`` when the version is
    already recorded (``map_store.py:625-629``) and records are never rewritten,
    so a caller that ignored the error would keep serving the *older* map under
    the *newer* version stamp.  ``scan_loop_v2._save_map_version`` swallows that
    error (``scan_loop_v2.py:548-554``), which is exactly the silent path.
    """

    def _store(self, tmp: str) -> EpisodeMapStore:
        return EpisodeMapStore(Path(tmp), episode_id="ep_b01", checkpoint_every=100)

    def _map_with_voxel(self, ijk=(1, 1, 1)) -> VoxelMap:
        voxel_map = _surface_grid()
        _write_surface(voxel_map, [ijk])
        return voxel_map

    def test_duplicate_version_raises_and_load_returns_the_original_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            first = self._map_with_voxel((1, 1, 1))
            record = store.save_target(first, version=0)
            original_state = np.asarray(first.state).copy()
            original_hash = record.content_hash

            second = self._map_with_voxel((7, 7, 7))
            with self.assertRaises(FileExistsError):
                store.save_target(second, version=0)

            loaded = store.load_target(0)
            self.assertEqual(store.versions("target"), (0,))
            self.assertTrue(np.array_equal(loaded["state"], original_state))
            self.assertNotEqual(
                np.asarray(second.state).tobytes(), original_state.tobytes()
            )
            self.assertEqual(loaded["record"].content_hash, original_hash)
            self.assertEqual(store.get_record("target", 0).content_hash, original_hash)

    def test_loop_swallows_file_exists_error_silently(self):
        if AgentScanLoopV2 is None:  # pragma: no cover
            self.skipTest(f"scan_loop_v2 unavailable: {_SCAN_LOOP_ERROR}")

        class _Store:
            def __init__(self, error):
                self.error = error

            def save_target(self, target_map, *, version):
                raise self.error

        class _Sink:
            def __init__(self, error):
                self.map_store = _Store(error)
                self.logs = []

            def _log(self, message):
                self.logs.append(str(message))

        quiet = _Sink(FileExistsError("target map version 0 already recorded"))
        AgentScanLoopV2._save_map_version(quiet, object(), 0)  # must not raise
        self.assertEqual(quiet.logs, [], "duplicate version is swallowed without a log")

        loud = _Sink(RuntimeError("disk full"))
        AgentScanLoopV2._save_map_version(loud, object(), 0)
        self.assertEqual(len(loud.logs), 1)
        self.assertIn("map store save failed (v0)", loud.logs[0])
        self.assertIn("disk full", loud.logs[0])


# --------------------------------------------------------------------------- #
# 4. snapshot two-segment cache key
# --------------------------------------------------------------------------- #
def _meta(layer: str, version: int) -> LayerMeta:
    return LayerMeta(
        layer=layer,
        version=int(version),
        status=STATUS_AVAILABLE,
        source="test_fixture",
        updated_utc="2026-11-20T00:00:00Z",
    )


def _patch_summary(patch_id: str) -> PatchSummary:
    return PatchSummary(
        patch_id=patch_id,
        centroid_world_m=(0.1, 0.2, 0.3),
        voxel_count=12,
        status="under_sampled",
        completeness_score=0.4,
        reliability_score=0.7,
        undone_fraction=0.6,
        support_observations=2.0,
    )


def _target_layer(map_version: int) -> TargetLayerSnapshot:
    patches = (_patch_summary("p0"),)
    return TargetLayerSnapshot(
        meta=_meta(LAYER_TARGET, map_version),
        res_m=RES_M,
        bounds_lo_m=(-0.5, -0.5, 0.0),
        bounds_hi_m=(0.5, 0.5, 1.0),
        dims=(20, 20, 20),
        surface_voxels=100,
        done_voxels=40,
        free_voxels=5,
        frontier_voxels=7,
        est_coverage=0.4,
        pointcloud_ref="clouds/map_v0001.npz",
        accumulated_points=1234,
        region_count=1,
        observed_regions=({"region_id": "r0", "status": "observed"},),
        unknown_regions=({"region_id": "u0", "voxels": 9},),
        frontier_bins=(),
        patches=patches,
        patch_count=len(patches),
        patches_truncated=False,
        uncertainty={"est_coverage_sigma": 0.03},
        notes=("fixture",),
    )


def _environment_layer(env_version: int, occupied: int) -> EnvironmentLayerSnapshot:
    return EnvironmentLayerSnapshot(
        meta=_meta(LAYER_ENVIRONMENT, env_version),
        res_m=RES_M,
        bounds_lo_m=(-2.0, -2.0, 0.0),
        bounds_hi_m=(2.0, 2.0, 1.5),
        dims=(80, 80, 30),
        occupied_voxels=int(occupied),
        free_voxels=500,
        unknown_voxels=450,
        unknown_fraction=0.45,
        obstacle_count=3,
        obstacle_z_lo_m=0.0,
        obstacle_z_hi_m=0.9,
        obstacle_bbox_lo_m=(-1.0, -1.0, 0.0),
        obstacle_bbox_hi_m=(1.0, 1.0, 0.9),
        floor_voxels=300,
        elevated_voxels=50,
        support_objects_identified=False,
        robot_footprint_radius_m=0.35,
        target_clearance_m=0.62,
        occupancy_ref=f"maps/env_v{int(env_version):04d}.npz",
    )


def _robot_layer(state_version: int) -> RobotSensorState:
    camera_pose = IDENTITY.copy()
    camera_pose[:3, 3] = (1.2, -0.1, 0.45)
    return RobotSensorState(
        meta=_meta(LAYER_ROBOT, state_version),
        base_position_m=(1.2, 0.0, 0.0),
        base_yaw_rad=0.1,
        base_pose_world=IDENTITY.copy(),
        base_velocity_mps=None,
        base_angular_velocity_radps=None,
        joint_positions_rad=(0.1, -0.2, 0.3, 0.4, 0.5, 0.6),
        joint_velocities_radps=None,
        joint_limit_margin_rad=None,
        ee_pose_world=None,
        camera_pose_world_optical=camera_pose,
        camera_intrinsics={"fx": FX, "fy": FY, "cx": CX, "cy": CY},
        camera_extrinsics_translation_m=(0.0, 0.0, 0.08),
        camera_timestamp_s=12.5,
        observation_valid=True,
        frame_age_steps=0,
        depth_valid_ratio=0.82,
        transforms={"camera_optical_from_usd": IDENTITY.copy()},
        commanded_camera_pose_world_optical=None,
        execution_status="ok",
        unavailable=("base_velocity_mps", "joint_velocities_radps"),
    )


def _world(*, map_version: int, env_version: int, env_occupied: int) -> WorldState:
    return WorldState(
        schema_version=WORLD_SCHEMA_VERSION,
        episode_id="ep_b01",
        run_id="run_b01",
        decision_step=4,
        map_version=int(map_version),
        env_version=int(env_version),
        state_version=3,
        evidence_version=int(map_version),
        updated_utc="2026-11-20T00:00:00Z",
        target=_target_layer(int(map_version)),
        environment=_environment_layer(int(env_version), int(env_occupied)),
        robot_sensor=_robot_layer(3),
        notes=(),
    )


class TestSnapshotSegmentCacheKey(unittest.TestCase):
    """The two map segments are cached; ``env_version`` was missing from the key.

    ``SnapshotBuilder._map_segments`` keyed the cache on ``(map_version,
    candidate_signature)``, so an environment update that left ``map_version``
    and the candidate set untouched returned the previous ``environment_map``
    while ``metadata.env_version`` already advertised the new version.
    """

    def _builder(self) -> SnapshotBuilder:
        return SnapshotBuilder("ep_b01", "run_b01")

    def test_identical_world_hits_the_cache(self):
        builder = self._builder()
        world = _world(map_version=7, env_version=2, env_occupied=50)
        first = builder.build(world)
        second = builder.build(world)
        self.assertEqual((builder.cache_hits, builder.cache_misses), (1, 1))
        self.assertEqual(first.environment_map, second.environment_map)
        self.assertEqual(first.metadata["snapshot_id"], second.metadata["snapshot_id"])

    def test_env_version_change_recomputes_the_environment_segment(self):
        builder = self._builder()
        before = _world(map_version=7, env_version=2, env_occupied=50)
        after = _world(map_version=7, env_version=4, env_occupied=90)

        first = builder.build(before)
        self.assertEqual((builder.cache_hits, builder.cache_misses), (0, 1))
        second = builder.build(after)

        # a changed env_version must miss: same map_version, no candidates
        self.assertEqual(builder.cache_hits, 0)
        self.assertEqual(builder.cache_misses, 2)
        self.assertFalse(
            any(note.startswith("cache_hit=True") for note in second.notes),
            f"expected a miss, notes={second.notes}",
        )
        self.assertEqual(second.metadata["env_version"], 4)
        self.assertEqual(second.environment_map["meta"]["version"], 4)
        self.assertEqual(second.environment_map["occupancy_summary"]["occupied_voxels"], 90)
        self.assertNotEqual(first.environment_map, second.environment_map)
        # the target segment is unchanged and must stay identical in content
        self.assertEqual(first.target_map, second.target_map)

    def test_env_version_change_with_a_candidate_pool_still_misses(self):
        builder = self._builder()
        first = builder.build(_world(map_version=3, env_version=1, env_occupied=10))
        second = builder.build(_world(map_version=3, env_version=2, env_occupied=70))
        self.assertEqual(builder.cache_misses, 2)
        self.assertEqual(second.environment_map["meta"]["version"], 2)
        self.assertNotEqual(first.environment_map, second.environment_map)


# --------------------------------------------------------------------------- #
# 5. evidence per-patch cache key
# --------------------------------------------------------------------------- #
class TestEvidenceCacheKey(unittest.TestCase):
    """``EvidenceBuilder`` caches completeness/exploration per patch.

    The signature is content based on purpose -- ``map_version`` alone cannot
    witness content (checks 1 and 2 show versions and content disagree in both
    directions), so the key is the *inputs* of the cached metrics:
    ``voxel_count / sum(obs_count) / OR(dirs) / sum(done)`` plus
    ``boundary_fraction`` (a neighbour added in the adjacent patch changes it)
    and ``sample_counts_by_patch`` (absent means "fall back to mean obs_count",
    a different metric from a provided count).
    """

    PATCH_SIZE_M = 0.25

    def _builder(self, run_id: str = "run_b01") -> EvidenceBuilder:
        return EvidenceBuilder(
            episode_id="ep_b01", run_id=run_id, patch_size_m=self.PATCH_SIZE_M
        )

    def _patch(self, evidence, patch_id: str):
        return _patch_metrics(evidence)[patch_id]

    def test_map_version_only_change_reuses_cached_patch_metrics(self):
        """``map_version`` is not needed in the key: equal content, equal metrics."""

        voxel_map = _surface_grid()
        _write_surface(
            voxel_map, [(i, j, 2) for i in range(2, 5) for j in range(2, 5)]
        )
        history = _all_obs_count(voxel_map)
        builder = self._builder()
        first = builder.build(target_map=voxel_map, voxel_history=history, map_version=1)
        second = builder.build(target_map=voxel_map, voxel_history=history, map_version=2)

        self.assertGreater(builder.cache_stats.hits, 0)
        self.assertEqual(builder.cache_stats.misses, 1)
        fresh = self._builder(run_id="run_b01_fresh").build(
            target_map=voxel_map, voxel_history=history, map_version=2
        )
        patch_id = builder.patch_index.patch_ids[0]
        self.assertEqual(
            self._patch(first, patch_id).completeness,
            self._patch(second, patch_id).completeness,
        )
        self.assertEqual(
            self._patch(second, patch_id).completeness,
            self._patch(fresh, patch_id).completeness,
        )
        self.assertEqual(
            self._patch(second, patch_id).exploration,
            self._patch(fresh, patch_id).exploration,
        )

    def test_sample_counts_by_patch_change_invalidates_the_patch_cache(self):
        voxel_map = _surface_grid()
        _write_surface(
            voxel_map, [(i, j, 2) for i in range(2, 5) for j in range(2, 5)]
        )
        history = _all_obs_count(voxel_map)
        builder = self._builder()
        first = builder.build(target_map=voxel_map, voxel_history=history, map_version=1)
        patch_id = builder.patch_index.patch_ids[0]
        area_m2 = 9 * RES_M * RES_M  # nine surface voxels, res 0.05

        low = builder.build(
            target_map=voxel_map,
            voxel_history=history,
            map_version=1,
            sample_counts_by_patch={patch_id: 5.0},
        )
        low_patch = self._patch(low, patch_id)
        self.assertAlmostEqual(
            low_patch.completeness["sampling_adequacy"].value,
            5.0 / (2000.0 * area_m2),
        )
        self.assertAlmostEqual(
            low_patch.completeness["sample_density"].value, 5.0 / area_m2
        )
        self.assertEqual(builder.cache_stats.hits, 0, "sample counts changed -> miss")

        high = builder.build(
            target_map=voxel_map,
            voxel_history=history,
            map_version=1,
            sample_counts_by_patch={patch_id: 45.0},
        )
        high_patch = self._patch(high, patch_id)
        self.assertNotEqual(
            low_patch.completeness["sampling_adequacy"].value,
            high_patch.completeness["sampling_adequacy"].value,
        )
        self.assertAlmostEqual(
            high_patch.completeness["sampling_adequacy"].value,
            min(45.0 / (2000.0 * area_m2), 1.0),
        )
        self.assertAlmostEqual(
            high_patch.completeness["sample_density"].value, 45.0 / area_m2
        )

    def test_absent_sample_counts_are_a_different_key_than_zero(self):
        voxel_map = _surface_grid()
        _write_surface(
            voxel_map, [(i, j, 2) for i in range(2, 5) for j in range(2, 5)]
        )
        history = _all_obs_count(voxel_map)
        builder = self._builder()
        builder.build(target_map=voxel_map, voxel_history=history, map_version=1)
        patch_id = builder.patch_index.patch_ids[0]

        zero = builder.build(
            target_map=voxel_map,
            voxel_history=history,
            map_version=1,
            sample_counts_by_patch={patch_id: 0.0},
        )
        zero_patch = self._patch(zero, patch_id)
        self.assertEqual(zero_patch.completeness["sampling_adequacy"].value, 0.0)
        self.assertEqual(zero_patch.completeness["sample_density"].value, 0.0)

        absent = builder.build(target_map=voxel_map, voxel_history=history, map_version=2)
        absent_patch = self._patch(absent, patch_id)
        self.assertGreater(absent_patch.completeness["sampling_adequacy"].value, 0.0)
        self.assertIsNone(absent_patch.completeness["sample_density"].value)

    def test_neighbour_surface_in_an_adjacent_patch_invalidates_boundary_fraction(self):
        voxel_map = _surface_grid()
        # A single patch cell on x indices 0..4 (patch_size 0.25 / res 0.05);
        # the target voxel gets its fourth face neighbour from the *next* cell.
        _write_surface(voxel_map, [(4, 2, 2), (3, 2, 2), (4, 1, 2), (4, 2, 1)])
        history = _all_obs_count(voxel_map)
        builder = self._builder()
        before = builder.build(target_map=voxel_map, voxel_history=history, map_version=1)
        patch_id = "p_0_0_0"
        before_patch = self._patch(before, patch_id)
        self.assertEqual(before_patch.voxel_count, 4)
        self.assertEqual(before_patch.completeness["boundary_fraction"].value, 1.0)

        _write_surface(voxel_map, [(5, 2, 2)])  # same face row, adjacent patch
        after = builder.build(target_map=voxel_map, voxel_history=history, map_version=2)
        after_patch = self._patch(after, patch_id)
        self.assertEqual(after_patch.voxel_count, 4)  # this patch did not grow
        self.assertEqual(after_patch.completeness["boundary_fraction"].value, 0.75)
        self.assertEqual(builder.cache_stats.hits, 0)
        self.assertGreaterEqual(builder.cache_stats.misses, 2)
        # The scene aggregate is recomputed from the fresh family output every
        # build (only the per-patch detail is cached), so a stale per-patch
        # value would contradict it.  Weighted by voxel count over the two
        # patches: (0.75*4 + 1.0*1) / 5 = 0.8.
        aggregate = after.aggregates["boundary_fraction"]
        self.assertAlmostEqual(float(aggregate.value), 0.8)

    def test_new_surface_voxel_invalidates_the_patch_cache(self):
        voxel_map = _surface_grid()
        _write_surface(
            voxel_map, [(i, j, 2) for i in range(2, 5) for j in range(2, 5)]
        )
        history = _all_obs_count(voxel_map)
        builder = self._builder()
        first = builder.build(target_map=voxel_map, voxel_history=history, map_version=1)
        patch_id = builder.patch_index.patch_ids[0]
        first_patch = self._patch(first, patch_id)

        _write_surface(voxel_map, [(10, 10, 5)])  # new voxel, new patch
        second = builder.build(target_map=voxel_map, voxel_history=history, map_version=2)
        self.assertGreaterEqual(len(second.patches), 2)
        self.assertEqual(self._patch(second, patch_id).voxel_count, first_patch.voxel_count)
        self.assertEqual(builder.cache_stats.misses, 2)


# --------------------------------------------------------------------------- #
# 6. the four stamps never decrease
# --------------------------------------------------------------------------- #
class TestFourVersionsMonotone(unittest.TestCase):
    """map / env / state / evidence versions must never decrease.

    Uses the real ``WorldModel`` stack over four frames: accepted, identical,
    env-only-but-rejected, and a fused-but-rejected frame.
    """

    def _stack(self):
        target_env = _target_env()
        belief = BeliefMap(target_env, GenericRegionGrid())
        adapter = EnvironmentMapAdapter(target_env)
        model = WorldModel(
            episode_id="ep_b01", run_id="run_b01", belief=belief, env_adapter=adapter
        )
        return target_env, belief, adapter, model

    def test_versions_are_non_decreasing_across_all_four_updates(self):
        target_env, belief, _adapter, model = self._stack()
        depth, labels = _depth_frame()
        pose = _Pose()

        _fuse(target_env, depth, labels, pose)
        accepted = _accept(belief, _sensor(depth, pose), step=0, obs_id="obs_1")
        first = model.update_from_observation(
            _observation(_sensor(depth, pose), pose), decision_step=0
        )

        _fuse(target_env, depth, labels, pose)
        identical = _accept(belief, _sensor(depth, pose), step=1, obs_id="obs_2")
        second = model.update_from_observation(
            _observation(_sensor(depth, pose), pose), decision_step=1
        )

        env_depth, env_labels = _depth_frame(target_label=0)
        _fuse(target_env, env_depth, env_labels, pose)
        rejected_env = _accept(
            belief,
            _sensor(env_depth, pose, valid=False, reason="depth_frame_invalid"),
            step=2,
            obs_id="obs_3",
        )
        third = model.update_from_observation(
            _observation(
                _sensor(env_depth, pose, valid=False, reason="depth_frame_invalid"), pose
            ),
            decision_step=2,
        )

        moved = _Pose((0.0, 0.0, 0.2))
        _fuse(target_env, depth, labels, moved)
        rejected_fused = _accept(
            belief,
            _sensor(depth, moved, valid=False, reason="depth_frame_invalid"),
            step=3,
            obs_id="obs_4",
        )
        fourth = model.update_from_observation(
            _observation(_sensor(depth, moved, valid=False, reason="depth_frame_invalid"), moved),
            decision_step=3,
        )

        self.assertTrue(accepted.accepted)
        self.assertTrue(identical.accepted)
        self.assertFalse(rejected_env.accepted)
        self.assertFalse(rejected_fused.accepted)

        states = (first, second, third, fourth)
        for previous, current in zip(states, states[1:]):
            self.assertGreaterEqual(current.map_version, previous.map_version)
            self.assertGreaterEqual(current.env_version, previous.env_version)
            self.assertGreaterEqual(current.state_version, previous.state_version)
            self.assertGreaterEqual(current.evidence_version, previous.evidence_version)

        self.assertEqual([state.state_version for state in states], [1, 2, 3, 4])
        self.assertEqual([state.map_version for state in states], [1, 2, 2, 2])
        self.assertGreater(third.env_version, second.env_version)
        self.assertGreater(fourth.env_version, third.env_version)
        for state in states:
            self.assertEqual(state.evidence_version, state.map_version)

        snapshot = SnapshotBuilder("ep_b01", "run_b01").build(fourth)
        for name in ("map_version", "env_version", "state_version", "evidence_version"):
            self.assertEqual(
                snapshot.metadata[name], getattr(fourth, name), f"metadata.{name}"
            )

    def test_env_version_advances_on_an_env_only_frame(self):
        target_env, belief, adapter, _model = self._stack()
        depth, labels = _depth_frame()
        pose = _Pose()
        _fuse(target_env, depth, labels, pose)
        _accept(belief, _sensor(depth, pose), step=0, obs_id="obs_1")
        env_before = adapter.version

        env_depth, env_labels = _depth_frame(target_label=0)
        _fuse(target_env, env_depth, env_labels, pose)
        env_after = adapter.version

        self.assertGreater(env_after, env_before)
        self.assertEqual(belief.map_version, 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
