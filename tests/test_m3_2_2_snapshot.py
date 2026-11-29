"""M3-2.2 snapshot: ScanStateSnapshot + SnapshotBuilder (evidence index/serialization).

The snapshot is the only object an agent (or a VLM) reads for a decision, so the
tests below check the parts that would silently lie if they broke:

* the nine required segments exist and the versions are the world's;
* ``snapshot_id`` is deterministic, so a decision can be joined to its step;
* the evidence index resolves the three families and per-patch values, and an
  UNAVAILABLE metric never gains a value;
* rejected candidates stay in the list with their real rejection reason;
* target and environment maps stay separate;
* nothing in the payload mentions ground truth;
* the JSON round-trips, and the two map segments are reused on a cache hit.

Run with the project interpreter (no Isaac, no pytest)::

    D:\\isaac\\sim62\\Scripts\\python.exe -m unittest discover -s tests -p "test_m3_2_2_snapshot.py" -t .
"""

from __future__ import annotations

import json
import unittest

from agent_harness.candidates import CandidatePool, GeneratedCandidate
from agent_harness.evidence import contracts as ec
from agent_harness.world.snapshot import (
    AttachmentRef,
    ScanStateSnapshot,
    SnapshotBuilder,
    find_forbidden_keys,
    segment_metrics,
)
from agent_harness.world.types import (
    LAYER_ENVIRONMENT,
    LAYER_ROBOT,
    LAYER_TARGET,
    STATUS_AVAILABLE,
    WORLD_SCHEMA_VERSION,
    EnvironmentLayerSnapshot,
    FrontierSummary,
    LayerMeta,
    PatchSummary,
    RobotSensorState,
    TargetLayerSnapshot,
    WorldState,
)

IDENTITY = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
CAMERA_POSE = ((1.0, 0.0, 0.0, 1.2), (0.0, 1.0, 0.0, -0.1), (0.0, 0.0, 1.0, 0.45), (0.0, 0.0, 0.0, 1.0))

REQUIRED_TOP_LEVEL_KEYS = {
    "metadata",
    "task_state",
    "robot_state",
    "sensor_state",
    "target_map",
    "environment_map",
    "reconstruction_evidence",
    "candidate_views",
    "agent_history",
}
ALL_TOP_LEVEL_KEYS = REQUIRED_TOP_LEVEL_KEYS | {"attachments", "notes"}

CANDIDATE_KEYS = {
    "candidate_id",
    "source",
    "target_patch_ids",
    "target_frontier_ids",
    "camera_pose_world_optical",
    "base_pose_world",
    "predicted_surface_gain",
    # 2026-11-28: frontier completion and surface discovery are separate
    # quantities (see agent_harness/candidates.py::CandidateGenerationConfig);
    # the snapshot carries both so the model is never shown the wrong one.
    "predicted_new_surface_voxels",
    "predicted_free_unknown_gain",
    "predicted_total_gain",
    "expected_information_gain",
    "motion_cost",
    "motion_feasibility",
    "feasible",
    "feasibility_reason",
    "standoff_m",
    "camera_position_m",
    "base_position_m",
    "target_point_world",
    "target_region_ids",
    "geometric_quality_prior",
    "quality_adjusted_gain",
    "map_version",
    # 2026-11-29: the loop stamps the source's measured calibration factor onto
    # each candidate; the gate judges saturation on the calibrated gain instead
    # of the raw promise (see agent_harness/completion_gate_v2.py::_candidate_stats).
    "calibration_factor",
}


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #


def _meta(layer: str, version: int = 1) -> LayerMeta:
    return LayerMeta(
        layer=layer,
        version=version,
        status=STATUS_AVAILABLE,
        source="test_fixture",
        updated_utc="2026-11-17T00:00:00Z",
    )


def _patch_summary(patch_id: str, status: str = "under_sampled") -> PatchSummary:
    return PatchSummary(
        patch_id=patch_id,
        centroid_world_m=(0.1, 0.2, 0.3),
        voxel_count=12,
        status=status,
        completeness_score=0.4,
        reliability_score=0.7,
        undone_fraction=0.6,
        support_observations=2.0,
    )


def _target_layer(*, patch_count: int = 1, **overrides: object) -> TargetLayerSnapshot:
    patches = tuple(_patch_summary(f"p{i}") for i in range(patch_count))
    values: dict[str, object] = {
        "meta": _meta(LAYER_TARGET),
        "res_m": 0.01,
        "bounds_lo_m": (-0.5, -0.5, 0.0),
        "bounds_hi_m": (0.5, 0.5, 1.0),
        "dims": (100, 100, 100),
        "surface_voxels": 100,
        "done_voxels": 40,
        "free_voxels": 5,
        "frontier_voxels": 7,
        "est_coverage": 0.4,
        "pointcloud_ref": "clouds/map_v0001.npz",
        "accumulated_points": 1234,
        "region_count": 1,
        "observed_regions": ({"region_id": "r0", "status": "observed"},),
        "unknown_regions": ({"region_id": "u0", "voxels": 9},),
        "frontier_bins": (
            FrontierSummary(
                frontier_id="sf_a",
                kind="surface",
                count=7,
                centroid_world_m=(0.0, 0.0, 0.3),
                mean_undone_fraction=0.5,
            ),
        ),
        "patches": patches,
        "patch_count": len(patches),
        "patches_truncated": False,
        "uncertainty": {"est_coverage_sigma": 0.03},
        "notes": ("fixture",),
    }
    values.update(overrides)
    return TargetLayerSnapshot(**values)  # type: ignore[arg-type]


def _environment_layer() -> EnvironmentLayerSnapshot:
    return EnvironmentLayerSnapshot(
        meta=_meta(LAYER_ENVIRONMENT, version=2),
        res_m=0.05,
        bounds_lo_m=(-2.0, -2.0, 0.0),
        bounds_hi_m=(2.0, 2.0, 1.5),
        dims=(80, 80, 30),
        occupied_voxels=50,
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
        occupancy_ref="maps/env_v0002.npz",
    )


def _robot_state() -> RobotSensorState:
    return RobotSensorState(
        meta=_meta(LAYER_ROBOT, version=3),
        base_position_m=(1.2, 0.0, 0.0),
        base_yaw_rad=0.1,
        base_pose_world=IDENTITY,
        base_velocity_mps=None,
        base_angular_velocity_radps=None,
        joint_positions_rad=(0.1, -0.2, 0.3, 0.4, 0.5, 0.6),
        joint_velocities_radps=None,
        joint_limit_margin_rad=None,
        ee_pose_world=None,
        camera_pose_world_optical=CAMERA_POSE,
        camera_intrinsics={"fx": 213.33, "fy": 213.33, "cx": 160.0, "cy": 120.0},
        camera_extrinsics_translation_m=(0.0, 0.0, 0.08),
        camera_timestamp_s=12.5,
        observation_valid=True,
        frame_age_steps=0,
        depth_valid_ratio=0.82,
        transforms={"camera_optical_from_usd": IDENTITY},
        commanded_camera_pose_world_optical=CAMERA_POSE,
        execution_status="ok",
        unavailable=("base_velocity_mps", "joint_velocities_radps"),
    )


def _world(*, decision_step: int = 4, map_version: int = 7, **overrides: object) -> WorldState:
    values: dict[str, object] = {
        "schema_version": WORLD_SCHEMA_VERSION,
        "episode_id": "ep_test",
        "run_id": "run_test",
        "decision_step": decision_step,
        "map_version": map_version,
        "env_version": 2,
        "state_version": 3,
        "evidence_version": map_version,
        "updated_utc": "2026-11-17T00:00:00Z",
        "target": _target_layer(),
        "environment": _environment_layer(),
        "robot_sensor": _robot_state(),
        "notes": (),
    }
    values.update(overrides)
    return WorldState(**values)  # type: ignore[arg-type]


def _evidence(*, map_version: int = 7, episode_id: str = "ep_test") -> ec.ReconstructionEvidenceSnapshot:
    aggregates = {
        "completeness_score": ec.ratio_metric(
            "completeness_score", 0.42, ec.PROVENANCE["completeness_score"], sample_count=10
        ),
        "direction_coverage": ec.ratio_metric(
            "direction_coverage", 0.5, ec.PROVENANCE["direction_coverage"]
        ),
        # deliberately uncomputable: no fabricated value is allowed anywhere
        "sample_density": ec.ratio_metric(
            "sample_density", None, ec.PROVENANCE["sample_density"], reason="sample_counts_unavailable"
        ),
        "patch_count": ec.count_metric(
            "patch_count", 3.0, "completeness.patch_count.v1"
        ),
        "reliability_score": ec.ratio_metric(
            "reliability_score", 0.61, ec.PROVENANCE["reliability_score"]
        ),
        "cross_view_depth_residual_m": ec.metre_metric(
            "cross_view_depth_residual_m", 0.004, ec.PROVENANCE["cross_view_residual"]
        ),
        # provenance is generic, so the family comes from the key prefix
        "reliability.patch_count": ec.count_metric(
            "patch_count", 3.0, ec.PROVENANCE["aggregate"]
        ),
        # provenance is generic and the bare name needs the name table
        "unreliable_patch_fraction": ec.ratio_metric(
            "unreliable_patch_fraction", 0.2, ec.PROVENANCE["aggregate"]
        ),
        "undone_surface_fraction": ec.ratio_metric(
            "undone_surface_fraction", 0.55, ec.PROVENANCE["undone_fraction"]
        ),
        "unexplored_direction_fraction": ec.ratio_metric(
            "unexplored_direction_fraction", 0.3, ec.PROVENANCE["unexplored_directions"]
        ),
        "free_unknown_frontier_voxels": ec.count_metric(
            "free_unknown_frontier_voxels", 12.0, ec.PROVENANCE["free_unknown_frontier"]
        ),
    }
    patch = ec.PatchEvidence(
        patch_id="p0",
        completeness={
            "completeness_score": ec.ratio_metric(
                "completeness_score", 0.4, ec.PROVENANCE["completeness_score"]
            )
        },
        reliability={
            "reliability_score": ec.ratio_metric(
                "reliability_score", 0.7, ec.PROVENANCE["reliability_score"]
            )
        },
        exploration={
            "undone_fraction": ec.ratio_metric(
                "undone_fraction", 0.6, ec.PROVENANCE["undone_fraction"]
            ),
            "unexplored_directions": ec.count_metric(
                "unexplored_directions", 9.0, ec.PROVENANCE["unexplored_directions"]
            ),
        },
        status=ec.PatchStatus.UNDER_SAMPLED,
    )
    return ec.ReconstructionEvidenceSnapshot(
        schema_version=ec.EVIDENCE_SCHEMA_VERSION,
        map_version=int(map_version),
        observation_id="obs_000001",
        decision_step=3,
        episode_id=episode_id,
        run_id="run_test",
        created_utc="2026-11-17T00:00:00Z",
        patch_count=1,
        patch_size_m=ec.DEFAULT_PATCH_SIZE_M,
        patches=(patch,),
        aggregates=aggregates,
        surface_frontiers=(
            ec.FrontierBin(
                frontier_id="sf_0",
                kind="surface",
                centroid_world_m=(0.0, 0.0, 0.3),
                count=7,
                patch_ids=("p0",),
                mean_undone_fraction=0.4,
            ),
        ),
        unknown_frontiers=(
            ec.FrontierBin(
                frontier_id="uf_0",
                kind="free_unknown",
                centroid_world_m=(0.5, 0.0, 0.2),
                count=5,
            ),
        ),
        unexplored_view_directions=(
            ec.DirectionBin(direction_index=2, direction=(0.0, 1.0, 0.0), surface_voxels_uncovered=3),
        ),
        candidate_potentials=(),
        unavailable_metrics=("completeness.sample_density",),
        metric_provenance=dict(ec.PROVENANCE),
        computation_time_s=0.5,
        computation_cost={"total_s": 0.5},
        frame_fingerprint="deadbeef",
    )


def _candidate(
    candidate_id: str,
    *,
    feasible: bool | None = True,
    reason: str = "ok",
    metadata: dict | None = None,
) -> GeneratedCandidate:
    return GeneratedCandidate(
        candidate_id=candidate_id,
        source="reliability_review",
        target_patch_ids=("p0",),
        target_frontier_ids=("sf_0",),
        target_point_world=(0.0, 0.0, 0.3),
        camera_pose_world_optical=CAMERA_POSE,
        base_pose_world=IDENTITY,
        predicted_surface_gain=12,
        predicted_free_unknown_gain=4,
        predicted_total_gain=14.0,
        feasible=feasible,
        feasibility_reason=reason,
        motion_cost=1.4,
        path_length_m=1.3,
        arm_cost_rad=0.2,
        clearance_m=0.31,
        standoff_m=0.55,
        quality_priority=1.0,
        metadata=dict(metadata or {}),
    )


def _pool(*candidates: GeneratedCandidate, map_version: int = 7) -> CandidatePool:
    return CandidatePool(
        observation_id="obs_000001",
        map_version=map_version,
        patch_ids=("p0",),
        frontier_ids=("sf_0",),
        candidates=tuple(candidates),
        diagnostics={"by_provenance": {"reliability_review": len(candidates)}},
    )


def _builder(**overrides: object) -> SnapshotBuilder:
    values: dict[str, object] = {"episode_id": "ep_test", "run_id": "run_test"}
    values.update(overrides)
    return SnapshotBuilder(**values)  # type: ignore[arg-type]


def _snapshot(**build_overrides: object) -> ScanStateSnapshot:
    values: dict[str, object] = {"evidence": _evidence(), "pool": _pool(_candidate("c_ok"))}
    values.update(build_overrides)
    return _builder().build(_world(), **values)  # type: ignore[arg-type]


def _walk_keys(payload: object) -> list[str]:
    keys: list[str] = []

    def visit(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                keys.append(str(key))
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(payload)
    return keys


# --------------------------------------------------------------------------- #
# shape and identity
# --------------------------------------------------------------------------- #


class TestSnapshotShape(unittest.TestCase):
    def test_has_the_nine_required_segments(self) -> None:
        snapshot = _snapshot(remaining_budget=7)
        payload = snapshot.as_dict()
        self.assertTrue(REQUIRED_TOP_LEVEL_KEYS.issubset(set(payload)))
        self.assertEqual(set(payload), ALL_TOP_LEVEL_KEYS)
        for name in REQUIRED_TOP_LEVEL_KEYS:
            self.assertIsInstance(payload[name], (dict, list))

    def test_metadata_versions_come_from_the_world(self) -> None:
        snapshot = _snapshot()
        meta = snapshot.metadata
        self.assertEqual(meta["snapshot_id"], "snap_004_map0007")
        self.assertEqual(meta["schema_version"], "m3-2.2.snapshot.1")
        self.assertEqual(meta["map_version"], 7)
        self.assertEqual(meta["env_version"], 2)
        self.assertEqual(meta["state_version"], 3)
        self.assertEqual(meta["evidence_version"], 7)
        self.assertEqual(meta["decision_step"], 4)
        self.assertEqual(meta["episode_id"], "ep_test")
        self.assertEqual(meta["run_id"], "run_test")
        self.assertTrue(meta["timestamp_utc"].endswith("Z"))

    def test_snapshot_id_is_deterministic(self) -> None:
        first = _snapshot()
        second = _snapshot()
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        self.assertEqual(first.snapshot_id, "snap_004_map0007")
        other_step = _builder().build(
            _world(decision_step=12, map_version=41),
            evidence=_evidence(map_version=41),
            pool=_pool(_candidate("c_ok"), map_version=41),
        )
        self.assertEqual(other_step.snapshot_id, "snap_012_map0041")

    def test_robot_state_is_the_layer_dict_verbatim(self) -> None:
        world = _world()
        snapshot = _builder().build(world, evidence=_evidence(), pool=None)
        self.assertEqual(snapshot.robot_state, world.robot_sensor.as_dict())

    def test_task_state_passes_the_budget_through(self) -> None:
        snapshot = _snapshot(
            remaining_budget=7,
            task_id="scan_fuselage",
            task_requirements={"min_coverage": 0.5},
            recent_decisions=("d1",),
        )
        self.assertEqual(snapshot.task_state["task_id"], "scan_fuselage")
        self.assertEqual(snapshot.task_state["remaining_budget"], 7)
        self.assertTrue(snapshot.task_state["budget_available"])
        self.assertEqual(snapshot.task_state["completed_steps"], 4)
        self.assertEqual(snapshot.task_state["task_requirements"], {"min_coverage": 0.5})

    def test_missing_budget_is_explicitly_none(self) -> None:
        snapshot = _snapshot()
        self.assertIsNone(snapshot.task_state["remaining_budget"])
        self.assertFalse(snapshot.task_state["budget_available"])

    def test_negative_budget_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _snapshot(remaining_budget=-1)


# --------------------------------------------------------------------------- #
# evidence
# --------------------------------------------------------------------------- #


class TestEvidenceIndex(unittest.TestCase):
    def test_index_covers_the_three_families(self) -> None:
        index = _snapshot().evidence_index()
        self.assertIn("completeness.completeness_score.aggregate", index)
        self.assertIn("reliability.reliability_score.aggregate", index)
        self.assertIn("exploration.undone_surface_fraction.aggregate", index)
        families = {
            record["family"]
            for evidence_id, record in index.items()
            if evidence_id.endswith(".aggregate")
        }
        self.assertTrue({"completeness", "reliability", "exploration"}.issubset(families))

    def test_index_overrides_family_from_key_prefix_and_name_table(self) -> None:
        index = _snapshot().evidence_index()
        prefixed = index["reliability.patch_count.aggregate"]
        self.assertEqual(prefixed["family"], "reliability")
        self.assertEqual(prefixed["evidence_type"], "patch_count")
        fallback = index["reliability.unreliable_patch_fraction.aggregate"]
        self.assertEqual(fallback["family"], "reliability")
        bare = index["completeness.patch_count.aggregate"]
        self.assertEqual(bare["family"], "completeness")

    def test_index_has_patch_level_entries(self) -> None:
        index = _snapshot().evidence_index()
        patch_ids = {
            evidence_id
            for evidence_id in index
            if ".patch_p0." in evidence_id
        }
        self.assertEqual(
            patch_ids,
            {
                "completeness.patch_p0.completeness_score",
                "reliability.patch_p0.reliability_score",
                "exploration.patch_p0.undone_fraction",
                "exploration.patch_p0.unexplored_directions",
            },
        )
        record = index["reliability.patch_p0.reliability_score"]
        self.assertEqual(record["target_patch_id"], "p0")
        self.assertEqual(record["value"], 0.7)
        self.assertTrue(record["available"])
        self.assertTrue(record["valid"])
        self.assertEqual(record["map_version"], 7)
        self.assertEqual(record["evidence_version"], 7)

    def test_every_record_carries_the_twelve_contract_fields(self) -> None:
        index = _snapshot().evidence_index()
        required = {
            "evidence_id",
            "evidence_type",
            "family",
            "target_patch_id",
            "value",
            "unit",
            "valid",
            "available",
            "map_version",
            "evidence_version",
            "source_module",
            "confidence_status",
        }
        for evidence_id, record in index.items():
            self.assertEqual(record["evidence_id"], evidence_id)
            self.assertTrue(required.issubset(set(record)), evidence_id)

    def test_unavailable_metric_has_no_fabricated_value(self) -> None:
        snapshot = _snapshot()
        segment = snapshot.reconstruction_evidence["completeness"]
        summary = segment["sample_density"]
        self.assertIsNone(summary["value"])
        self.assertEqual(summary["availability"], "unavailable")
        self.assertEqual(summary["unavailable_reason"], "sample_counts_unavailable")
        record = snapshot.evidence_index()["completeness.sample_density.aggregate"]
        self.assertIsNone(record["value"])
        self.assertFalse(record["available"])
        self.assertFalse(record["valid"])
        self.assertEqual(record["confidence_status"], "unknown")
        self.assertIn("completeness.sample_density", snapshot.reconstruction_evidence["unavailable_metrics"])

    def test_segment_metrics_skips_the_flags(self) -> None:
        segment = _snapshot().reconstruction_evidence["exploration"]
        self.assertIn("available", segment)
        metrics = segment_metrics(segment)
        self.assertNotIn("available", metrics)
        self.assertIn("undone_surface_fraction", metrics)

    def test_family_segments_are_flagged_available(self) -> None:
        evidence = _snapshot().reconstruction_evidence
        for family in ("completeness", "reliability", "exploration"):
            self.assertTrue(evidence[family]["available"], family)
            self.assertIsNone(evidence[family]["reason"], family)

    def test_frontier_group_keeps_real_frontier_ids(self) -> None:
        snapshot = _snapshot()
        frontier = snapshot.reconstruction_evidence["frontier"]
        self.assertTrue(frontier["available"])
        surface_ids = [item["frontier_id"] for item in frontier["surface_frontiers"]]
        unknown_ids = [item["frontier_id"] for item in frontier["unknown_frontiers"]]
        self.assertEqual(surface_ids, ["sf_0"])
        self.assertEqual(unknown_ids, ["uf_0"])
        self.assertEqual(frontier["unknown_frontiers"][0]["kind"], "free_unknown")
        index = snapshot.evidence_index()
        self.assertEqual(index["frontier.sf_0"]["family"], "frontier")
        self.assertEqual(index["frontier.sf_0"]["evidence_type"], "surface_frontier")
        self.assertEqual(index["frontier.uf_0"]["evidence_type"], "free_unknown_frontier")

    def test_visibility_is_unavailable_without_a_producer(self) -> None:
        snapshot = _snapshot()
        visibility = snapshot.reconstruction_evidence["visibility"]
        self.assertFalse(visibility["available"])
        self.assertEqual(visibility["entries"], [])
        self.assertIn("predicted_visibility", visibility["reason"])

    def test_visibility_reads_the_metadata_extension_when_present(self) -> None:
        pool = _pool(_candidate("c_vis", metadata={"predicted_visibility": 0.25}))
        snapshot = _builder().build(_world(), evidence=_evidence(), pool=pool)
        visibility = snapshot.reconstruction_evidence["visibility"]
        self.assertTrue(visibility["available"])
        self.assertEqual(visibility["entries"][0]["predicted_visibility"], 0.25)
        record = snapshot.evidence_index()["visibility.c_vis.predicted_visibility"]
        self.assertEqual(record["family"], "visibility")
        self.assertEqual(record["value"], 0.25)

    def test_uncertainty_group_counts_unavailable_metrics(self) -> None:
        snapshot = _snapshot()
        uncertainty = snapshot.reconstruction_evidence["uncertainty"]
        self.assertTrue(uncertainty["available"])
        self.assertEqual(uncertainty["target_layer_uncertainty"], {"est_coverage_sigma": 0.03})
        self.assertEqual(uncertainty["unavailable_counts"]["completeness"], 1)
        self.assertEqual(uncertainty["unavailable_metrics_total"], 1)
        self.assertEqual(
            snapshot.evidence_index()["uncertainty.unavailable_metrics_total"]["value"], 1.0
        )

    def test_stale_evidence_version_is_reported(self) -> None:
        snapshot = _builder().build(
            _world(map_version=7), evidence=_evidence(map_version=6), pool=None
        )
        self.assertEqual(snapshot.metadata["evidence_version"], 6)
        self.assertTrue(any("stale_evidence" in note for note in snapshot.notes))

    def test_no_evidence_and_no_pool_do_not_raise(self) -> None:
        snapshot = _builder().build(
            _world(map_version=5), evidence=None, pool=None, remaining_budget=3
        )
        evidence = snapshot.reconstruction_evidence
        for family in ("completeness", "reliability", "exploration", "frontier", "uncertainty"):
            self.assertFalse(evidence[family]["available"], family)
            self.assertTrue(evidence[family]["reason"], family)
        self.assertEqual(evidence["evidence_index"], {})
        self.assertEqual(evidence["unavailable_metrics"], [])
        views = snapshot.candidate_views
        self.assertFalse(views["available"])
        self.assertEqual(views["reason"], "no_candidate_pool")
        self.assertEqual(views["candidate_list"], [])
        self.assertEqual(snapshot.metadata["evidence_version"], 5)
        self.assertTrue(any("no_evidence_snapshot" in note for note in snapshot.notes))
        self.assertIsNone(_snapshot_metric(snapshot, "undone_surface_fraction"))


def _snapshot_metric(snapshot: ScanStateSnapshot, key: str) -> object:
    return snapshot.agent_history["exploration_progress"].get(key)


# --------------------------------------------------------------------------- #
# candidates
# --------------------------------------------------------------------------- #


class TestCandidateViews(unittest.TestCase):
    def test_candidate_fields_are_complete_and_rejected_ones_are_kept(self) -> None:
        pool = _pool(
            _candidate("c_ok"),
            _candidate("c_bad", feasible=False, reason="base_tilt_exceeded"),
        )
        snapshot = _builder().build(_world(), evidence=_evidence(), pool=pool)
        views = snapshot.candidate_views
        self.assertTrue(views["available"])
        self.assertEqual(views["candidate_count"], 2)
        self.assertEqual(views["total_candidates"], 2)
        self.assertFalse(views["truncated"])
        first, second = views["candidate_list"]
        self.assertEqual(first["candidate_id"], "c_ok")
        self.assertEqual(set(first), CANDIDATE_KEYS)
        self.assertIs(first["feasible"], True)
        self.assertEqual(first["map_version"], 7)
        self.assertEqual(first["predicted_total_gain"], 14.0)
        self.assertEqual(len(first["camera_pose_world_optical"]), 4)
        self.assertIs(second["feasible"], False)
        self.assertEqual(second["feasibility_reason"], "base_tilt_exceeded")

    def test_unchecked_candidate_keeps_feasible_none(self) -> None:
        pool = _pool(_candidate("c_unknown", feasible=None, reason=""))
        snapshot = _builder().build(_world(), evidence=_evidence(), pool=pool)
        view = snapshot.candidate_views["candidate_list"][0]
        self.assertIsNone(view["feasible"])

    def test_candidate_list_is_truncated_with_a_note(self) -> None:
        pool = _pool(*(_candidate(f"c{i}") for i in range(5)))
        snapshot = _builder(max_candidates=2).build(_world(), evidence=_evidence(), pool=pool)
        views = snapshot.candidate_views
        self.assertEqual(len(views["candidate_list"]), 2)
        self.assertEqual(views["total_candidates"], 5)
        self.assertTrue(views["truncated"])
        self.assertTrue(any("candidate_list truncated" in note for note in snapshot.notes))


# --------------------------------------------------------------------------- #
# map separation, GT isolation, serialization
# --------------------------------------------------------------------------- #


class TestMapSeparation(unittest.TestCase):
    def test_target_and_environment_do_not_mix(self) -> None:
        payload = _snapshot().as_dict()
        target = payload["target_map"]
        environment = payload["environment_map"]
        self.assertIn("surface_voxels", target)
        self.assertNotIn("surface_voxels", environment)
        self.assertNotIn("done_voxels", environment)
        self.assertIn("obstacles", environment)
        self.assertNotIn("obstacles", target)
        self.assertIn("occupancy_summary", environment)
        self.assertNotIn("occupancy_summary", target)
        self.assertEqual(environment["meta"]["layer"], LAYER_ENVIRONMENT)
        self.assertEqual(target["meta"]["layer"], LAYER_TARGET)

    def test_unknown_voxels_never_enter_free(self) -> None:
        layer = _target_layer(
            free_voxels=5,
            frontier_voxels=7,
            unknown_regions=({"region_id": "u1", "voxels": 9},),
        )
        snapshot = _builder().build(_world(target=layer), evidence=None, pool=None)
        target = snapshot.target_map
        self.assertEqual(target["free_voxels"], 5)
        self.assertEqual(target["frontier_voxels"], 7)
        self.assertEqual(target["unknown_regions"], [{"region_id": "u1", "voxels": 9}])
        self.assertEqual(target["est_coverage"], 0.4)

    def test_patch_truncation_is_marked(self) -> None:
        layer = _target_layer(patch_count=4)
        snapshot = _builder(max_patches=2).build(_world(target=layer), evidence=None, pool=None)
        target = snapshot.target_map
        self.assertEqual(len(target["patches"]), 2)
        self.assertEqual([item["patch_id"] for item in target["patches"]], ["p0", "p1"])
        self.assertEqual(target["patch_count"], 4)
        self.assertTrue(target["patches_truncated"])
        self.assertTrue(any("patches truncated" in note for note in snapshot.notes))


class TestSerialization(unittest.TestCase):
    def test_no_ground_truth_key_anywhere(self) -> None:
        snapshot = _snapshot()
        payload = snapshot.as_dict()
        text = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("ground_truth", text)
        self.assertNotIn("gt_", text)
        self.assertEqual(find_forbidden_keys(payload), [])
        for key in _walk_keys(payload):
            self.assertNotIn("ground_truth", key.lower())
            self.assertNotIn("gt_", key.lower())

    def test_to_json_is_loadable_and_utf8_sized(self) -> None:
        snapshot = _snapshot(task_requirements={"note": "中文要求"})
        text = snapshot.to_json()
        parsed = json.loads(text)
        self.assertEqual(parsed, snapshot.as_dict())
        self.assertIn("中文要求", text)  # ensure_ascii=False
        self.assertGreater(snapshot.serialized_size_bytes(), 0)
        self.assertEqual(snapshot.serialized_size_bytes(), len(text.encode("utf-8")))
        self.assertGreater(snapshot.serialized_size_bytes(), len(text))

    def test_from_dict_round_trips(self) -> None:
        snapshot = _snapshot(remaining_budget=4, recent_decisions=("d1", "d2"))
        restored = ScanStateSnapshot.from_dict(snapshot.as_dict())
        self.assertEqual(restored.as_dict(), snapshot.as_dict())
        self.assertEqual(restored.snapshot_id, snapshot.snapshot_id)

    def test_to_json_is_sorted_for_stable_diffs(self) -> None:
        text = _snapshot().to_json()
        self.assertLess(text.index('"agent_history"'), text.index('"candidate_views"'))
        self.assertLess(text.index('"candidate_views"'), text.index('"metadata"'))


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #


class TestSegmentCache(unittest.TestCase):
    def test_second_build_with_same_inputs_hits_the_cache(self) -> None:
        builder = _builder()
        pool = _pool(_candidate("c_ok"))
        first = builder.build(_world(), evidence=_evidence(), pool=pool)
        second = builder.build(_world(), evidence=_evidence(), pool=pool)
        self.assertTrue(any("cache_hit=False" in note for note in first.notes))
        self.assertTrue(any("cache_hit=True" in note for note in second.notes))
        self.assertEqual(first.target_map, second.target_map)
        self.assertEqual(first.environment_map, second.environment_map)
        self.assertEqual(builder.cache_hits, 1)
        self.assertEqual(builder.cache_misses, 1)

    def test_new_candidate_set_misses_the_cache(self) -> None:
        builder = _builder()
        builder.build(_world(), evidence=_evidence(), pool=_pool(_candidate("c_a")))
        other = builder.build(_world(), evidence=_evidence(), pool=_pool(_candidate("c_b")))
        self.assertTrue(any("cache_hit=False" in note for note in other.notes))
        self.assertEqual(builder.cache_hits, 0)

    def test_new_map_version_misses_the_cache(self) -> None:
        builder = _builder()
        pool = _pool(_candidate("c_ok"), map_version=7)
        builder.build(_world(map_version=7), evidence=_evidence(map_version=7), pool=pool)
        other = _builder().build(
            _world(map_version=8), evidence=_evidence(map_version=8), pool=pool
        )
        self.assertTrue(any("cache_hit=False" in note for note in other.notes))
        self.assertEqual(other.metadata["map_version"], 8)

    def test_cached_segment_is_isolated_from_renderer_mutation(self) -> None:
        class MutatingRenderer:
            def render(self, snapshot_dict, world, sensor, *, snapshot_id, map_version):
                snapshot_dict["target_map"]["notes"].append("renderer_mutation")
                return ()

        builder = _builder(attachments_enabled=True, attachment_renderer=MutatingRenderer())
        pool = _pool(_candidate("c_ok"))
        first = builder.build(_world(), evidence=_evidence(), pool=pool)
        second = builder.build(_world(), evidence=_evidence(), pool=pool)
        self.assertNotIn("renderer_mutation", first.target_map["notes"])
        self.assertNotIn("renderer_mutation", second.target_map["notes"])
        self.assertEqual(first.target_map, second.target_map)


# --------------------------------------------------------------------------- #
# attachments
# --------------------------------------------------------------------------- #


class _RecordingRenderer:
    def __init__(self, result=None):
        self.calls: list[dict] = []
        self._result = result

    def render(self, snapshot_dict, world, sensor, *, snapshot_id, map_version):
        self.calls.append(
            {
                "snapshot_dict": snapshot_dict,
                "world": world,
                "sensor": sensor,
                "snapshot_id": snapshot_id,
                "map_version": map_version,
            }
        )
        if self._result is None:
            return (
                AttachmentRef(
                    kind="overview",
                    path=f"renders/{snapshot_id}.png",
                    map_version=map_version,
                    evidence_version=map_version,
                    width=320,
                    height=240,
                    camera_pose_world_optical=CAMERA_POSE,
                    timestamp_utc="2026-11-17T00:00:00Z",
                ),
            )
        return self._result


class TestAttachments(unittest.TestCase):
    def test_attachments_are_empty_when_disabled(self) -> None:
        renderer = _RecordingRenderer()
        snapshot = _builder(
            attachments_enabled=False, attachment_renderer=renderer
        ).build(_world(), evidence=_evidence(), pool=None)
        self.assertEqual(snapshot.attachments, ())
        self.assertEqual(snapshot.as_dict()["attachments"], [])
        self.assertEqual(renderer.calls, [])

    def test_enabled_without_renderer_is_an_empty_list_with_a_note(self) -> None:
        snapshot = _builder(attachments_enabled=True).build(_world(), evidence=_evidence(), pool=None)
        self.assertEqual(snapshot.attachments, ())
        self.assertTrue(any("no attachment_renderer" in note for note in snapshot.notes))

    def test_renderer_returns_a_relative_attachment_ref(self) -> None:
        renderer = _RecordingRenderer()
        snapshot = _builder(
            attachments_enabled=True, attachment_renderer=renderer
        ).build(_world(), evidence=_evidence(), pool=None)
        self.assertEqual(len(snapshot.attachments), 1)
        ref = snapshot.attachments[0]
        self.assertEqual(ref.path, "renders/snap_004_map0007.png")
        self.assertFalse(ref.path.startswith("/") or ref.path.startswith("\\"))
        payload = snapshot.as_dict()["attachments"][0]
        self.assertEqual(
            set(payload),
            {
                "kind",
                "path",
                "map_version",
                "evidence_version",
                "width",
                "height",
                "camera_pose_world_optical",
                "timestamp_utc",
            },
        )
        self.assertEqual(payload["map_version"], 7)
        self.assertEqual(len(renderer.calls), 1)
        call = renderer.calls[0]
        self.assertEqual(call["snapshot_id"], "snap_004_map0007")
        self.assertEqual(call["map_version"], 7)
        self.assertNotIn("attachments", call["snapshot_dict"])
        self.assertEqual(call["sensor"], snapshot.sensor_state)
        self.assertTrue(any("attachments=1" in note for note in snapshot.notes))

    def test_renderer_mapping_results_are_coerced(self) -> None:
        renderer = _RecordingRenderer(
            result=(
                {
                    "kind": "depth_overlay",
                    "path": "renders/overlay.png",
                    "map_version": 7,
                    "evidence_version": 7,
                    "width": 160,
                    "height": 120,
                },
            )
        )
        snapshot = _builder(
            attachments_enabled=True, attachment_renderer=renderer
        ).build(_world(), evidence=_evidence(), pool=None)
        self.assertEqual(len(snapshot.attachments), 1)
        self.assertEqual(snapshot.attachments[0].kind, "depth_overlay")

    def test_renderer_failure_does_not_break_the_build(self) -> None:
        class BrokenRenderer:
            def render(self, *args, **kwargs):
                raise RuntimeError("no GPU here")

        snapshot = _builder(
            attachments_enabled=True, attachment_renderer=BrokenRenderer()
        ).build(_world(), evidence=_evidence(), pool=None)
        self.assertEqual(snapshot.attachments, ())
        self.assertTrue(
            any("attachment_render_failed:RuntimeError" in note for note in snapshot.notes)
        )

    def test_absolute_attachment_paths_are_rejected(self) -> None:
        for path in ("/abs/overview.png", "C:\\renders\\overview.png", "..\\escape.png"):
            with self.assertRaises(ValueError):
                AttachmentRef(kind="overview", path=path, map_version=1, evidence_version=1)


# --------------------------------------------------------------------------- #
# history
# --------------------------------------------------------------------------- #


class TestAgentHistory(unittest.TestCase):
    def test_history_is_bounded_and_jsonable(self) -> None:
        snapshot = _builder(max_history=2).build(
            _world(),
            evidence=_evidence(),
            pool=None,
            recent_decisions=("d1", "d2", "d3"),
            failed_candidates=("c_x",),
            map_changes=({"map_version": 7, "delta_surface_voxels": 12},),
        )
        history = snapshot.agent_history
        self.assertEqual(history["recent_decisions"], ["d2", "d3"])
        self.assertEqual(history["failed_candidates"], ["c_x"])
        self.assertEqual(history["map_changes"][0]["delta_surface_voxels"], 12)
        self.assertEqual(history["recent_observations"], [])
        self.assertEqual(history["history_limit"], 2)

    def test_exploration_progress_matches_its_sources(self) -> None:
        snapshot = _snapshot()
        progress = snapshot.agent_history["exploration_progress"]
        self.assertEqual(progress["map_version"], 7)
        self.assertEqual(progress["surface_voxels"], 100)
        self.assertEqual(progress["done_voxels"], 40)
        self.assertEqual(progress["est_coverage"], 0.4)
        self.assertEqual(progress["undone_surface_fraction"], 0.55)
        self.assertEqual(progress["unexplored_direction_fraction"], 0.3)
        self.assertIsNone(progress["fully_explored_patch_fraction"])
        self.assertIn("not a GT coverage", progress["est_coverage_semantics"])

    def test_sensor_state_defaults_come_from_the_robot_layer(self) -> None:
        snapshot = _snapshot()
        sensor = snapshot.sensor_state
        self.assertIsNone(sensor["current_rgb_ref"])
        self.assertEqual(sensor["camera_intrinsics"]["fx"], 213.33)
        self.assertEqual(sensor["camera_intrinsics_source"], "world.robot_sensor.camera_intrinsics")
        self.assertEqual(sensor["camera_extrinsics"]["translation_m"], [0.0, 0.0, 0.08])
        self.assertEqual(sensor["frame_age_steps"], 0)
        self.assertIn("current_rgb_ref", sensor["unavailable"])
        self.assertIn("observation_quality", sensor["unavailable"])

    def test_sensor_refs_are_passed_through(self) -> None:
        snapshot = _snapshot(
            sensor_refs={
                "current_rgb_ref": "frames/0004/RGB.png",
                "current_depth_visualization_ref": "frames/0004/Depth.png",
                "frame_age_steps": 1,
                "recent_observations": ({"observation_id": "obs_000001"},),
            },
            observation_quality={"depth_valid_ratio": 0.8, "accepted": True},
        )
        sensor = snapshot.sensor_state
        self.assertEqual(sensor["current_rgb_ref"], "frames/0004/RGB.png")
        self.assertEqual(sensor["frame_age_steps"], 1)
        self.assertEqual(sensor["observation_quality"]["accepted"], True)
        self.assertEqual(snapshot.agent_history["recent_observations"], [{"observation_id": "obs_000001"}])

    def test_absolute_sensor_refs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _snapshot(sensor_refs={"current_rgb_ref": "D:\\frames\\RGB.png"})


if __name__ == "__main__":
    unittest.main()
