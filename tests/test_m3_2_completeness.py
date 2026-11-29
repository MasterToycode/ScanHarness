"""Tests for the M3-2 completeness side: patch index, completeness family, sidecar.

Everything here runs without Isaac: a real :class:`m2b.mapping.VoxelMap` is built
and its ``state`` / ``dirs`` arrays are painted by direct writes followed by
``_recount()``, exactly like the M3-1 belief tests do after a fuse.

Coverage map (label -> test class):

(a) patch ids stable across map growth ......... TestPatchIndexStability
(b) voxel <-> patch bijection + round-trip .... TestPatchIndexStability
(c) record centroid / area / normal ........... TestPatchGeometry
(d) index serialisation round-trip ............ TestPatchSerialization
(e) direction coverage 0 / partial / 1 ........ TestDirectionCoverage
(f) sampling adequacy degraded/available ...... TestSamplingAdequacy
(g) boundary fraction slab vs isolated plane .. TestBoundaryFraction
(h) empty map / missing history -> unavail .... TestUnavailability
(i) MetricValue invariants + units ............ TestMetricInvariants
(j) sidecar write/read/latest/list ........... TestSidecarRoundTrip
(k) duplicate refusal + corrupt index ........ TestSidecarGuards
(l) patch_history over appearing patches ..... TestPatchHistory
(m) save_state / load_state .................. TestBuilderState
(n) two episodes under one root .............. TestEpisodeIsolation
( ) query_patches for tool/VLM consumption ... TestQueryPatches

Run::

    cd /d D:\\isaac\\embodied_ai
    & D:\\isaac\\sim62\\Scripts\\python.exe -m unittest discover -s tests -p "test_m3_2_completeness.py" -t . -v
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from m2b.mapping import SURFACE, MapSpec, VoxelMap

from agent_harness.evidence.completeness import (
    METRIC_NAMES,
    METRIC_UNITS,
    PROVENANCE_PATCH_COUNT,
    PROVENANCE_SURFACE_VOXELS,
    PROVENANCE_WELL_OBSERVED,
    PROVENANCE_WELL_OBSERVED_COUNT,
    CompletenessConfig,
    compute,
)
from agent_harness.evidence.contracts import (
    DEFAULT_PATCH_SIZE_M,
    EVIDENCE_SCHEMA_VERSION,
    PROVENANCE,
    UNIT_DENSITY,
    UNIT_RATIO,
    Availability,
    MetricValue,
    PatchEvidence,
    PatchStatus,
    ReconstructionEvidenceSnapshot,
    ratio_metric,
)
from agent_harness.evidence.patches import SurfacePatchIndex
from agent_harness.evidence.sidecar import EvidenceSidecar

RES = 0.05
SPEC = MapSpec(res=RES, min_dirs=2, min_angle_deg=35.0)
BOUNDS = [(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)]


# --------------------------------------------------------------------- fixtures
def new_map() -> VoxelMap:
    """Empty 1 m cube target map (dims 40^3 because of the 0.5 m pad)."""
    return VoxelMap(SPEC, BOUNDS)


def flats_of(target_map: VoxelMap, ijk: np.ndarray) -> np.ndarray:
    """Flat indices for integer voxel coordinates (the documented flat order)."""
    ijk = np.asarray(ijk, dtype=np.int64).reshape(-1, 3)
    return (
        ijk[:, 0] * (int(target_map.dims[1]) * int(target_map.dims[2]))
        + ijk[:, 1] * int(target_map.dims[2])
        + ijk[:, 2]
    )


def box_cells(i0: int, i1: int, j0: int, j1: int, k0: int, k1: int) -> np.ndarray:
    """``(N, 3)`` integer coordinates of the half-open box ``[i0,i1) x [j0,j1) x [k0,k1)``."""
    ii, jj, kk = np.meshgrid(
        np.arange(i0, i1), np.arange(j0, j1), np.arange(k0, k1), indexing="ij"
    )
    return np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1)


def paint(
    target_map: VoxelMap,
    ijk: np.ndarray,
    *,
    dirs: int | None = None,
    state: int = SURFACE,
) -> np.ndarray:
    """Write ``state`` (and optionally a direction mask) for cells, then recount."""
    flat = flats_of(target_map, ijk)
    target_map.state[flat] = state
    if dirs is not None:
        target_map.dirs[flat] = np.uint32(dirs)
    target_map._recount()
    return flat


def history(target_map: VoxelMap, *, obs_count: int = 3) -> dict[str, np.ndarray]:
    """Minimal ``voxel_history`` mapping with a uniform ``obs_count``."""
    return {"obs_count": np.full(int(target_map.n), int(obs_count), dtype=np.int32)}


def cube_18_20(target_map: VoxelMap, *, dirs: int = (1 << 26) - 1) -> np.ndarray:
    """3x3x3 cube of voxels that all fall inside one patch cell (cell (6,6,6))."""
    return paint(target_map, box_cells(18, 21, 18, 21, 18, 21), dirs=dirs)


def patch_evidence(
    patch_id: str,
    *,
    score: float | None,
    status: PatchStatus = PatchStatus.MIXED,
    reason: str = "no_surface_voxels",
) -> PatchEvidence:
    """Small hand-made patch evidence block for sidecar tests."""
    metric = ratio_metric(
        "completeness_score",
        score,
        PROVENANCE["completeness_score"],
        sample_count=9,
        reason=reason,
    )
    return PatchEvidence(
        patch_id=str(patch_id),
        completeness={"completeness_score": metric},
        reliability={},
        exploration={},
        status=status,
    )


def snapshot(
    *,
    map_version: int,
    episode_id: str = "scan_0001",
    patches: tuple[PatchEvidence, ...] = (),
    observation_id: str = "obs_0001",
) -> ReconstructionEvidenceSnapshot:
    """A valid, minimal evidence snapshot for the sidecar tests."""
    return ReconstructionEvidenceSnapshot(
        schema_version=EVIDENCE_SCHEMA_VERSION,
        map_version=int(map_version),
        observation_id=observation_id,
        decision_step=int(map_version),
        episode_id=episode_id,
        run_id="run_test",
        created_utc="2026-11-16T00:00:00Z",
        patch_count=len(patches),
        patch_size_m=DEFAULT_PATCH_SIZE_M,
        patches=tuple(patches),
        aggregates={},
        surface_frontiers=(),
        unknown_frontiers=(),
        unexplored_view_directions=(),
        candidate_potentials=(),
        unavailable_metrics=(),
        metric_provenance={},
        computation_time_s=0.0,
        computation_cost={},
    )


# ---------------------------------------------------------------------- tests
class TestPatchIndexStability(unittest.TestCase):
    """Test (a)/(b): stable ids across map growth, and a voxel<->patch bijection."""

    def test_patch_ids_survive_growth_and_update_is_incremental(self) -> None:
        target_map = new_map()
        first = cube_18_20(target_map)
        index = SurfacePatchIndex.from_map(target_map)
        ids_before = index.patch_ids
        self.assertEqual(len(ids_before), 1)
        self.assertEqual(index.update(target_map), ())  # unchanged map: nothing touched

        # Grow the map 8 voxels in a *different* cell (10..11 -> patch (3,3,3)).
        paint(target_map, box_cells(10, 12, 10, 12, 10, 12), dirs=1)
        touched = index.update(target_map)
        self.assertEqual(len(touched), 1)
        self.assertEqual(touched, tuple(sorted(touched)))
        self.assertTrue(set(ids_before).issubset(set(index.patch_ids)))
        self.assertEqual(len(index.patch_ids), 2)
        new_id = [pid for pid in index.patch_ids if pid not in ids_before][0]
        self.assertEqual(touched[0], new_id)
        # The old patch kept every voxel it had; the new one has exactly the 8 new ones.
        self.assertEqual(index.voxel_count(ids_before[0]), int(first.size))
        self.assertEqual(index.voxel_count(new_id), 8)
        # Ids are deterministic: rebuilding from scratch gives the same strings.
        rebuilt = SurfacePatchIndex.from_map(target_map)
        self.assertEqual(rebuilt.patch_ids, index.patch_ids)
        self.assertEqual(list(index.as_dict()["patch_ids"]).__len__(), len(index.patch_ids))
        self.assertEqual(sorted(rebuilt.as_dict()["cells"]), sorted(index.as_dict()["cells"]))

    def test_every_surface_voxel_has_exactly_one_patch(self) -> None:
        target_map = new_map()
        cube = cube_18_20(target_map, dirs=3)
        plane = paint(target_map, box_cells(18, 23, 18, 23, 25, 26), dirs=1)
        lone = paint(target_map, box_cells(5, 6, 5, 6, 5, 6), dirs=1)
        index = SurfacePatchIndex.from_map(target_map)
        n_surface = int(target_map.n_surface)
        self.assertEqual(cube.size + plane.size + lone.size, n_surface)

        ordinals = index.voxel_patch_ordinals()
        self.assertEqual(ordinals.shape, (int(target_map.n),))
        self.assertEqual(ordinals.dtype, np.int32)
        self.assertFalse(ordinals.flags.writeable)

        surface_flat = np.flatnonzero(target_map.state == SURFACE)
        self.assertTrue(bool(np.all(ordinals[surface_flat] >= 0)))
        non_surface = np.flatnonzero(target_map.state != SURFACE)
        self.assertTrue(bool(np.all(ordinals[non_surface] == -1)))

        seen: list[int] = []
        for patch_id in index.patch_ids:
            flats = index.flat_indices(patch_id)
            self.assertEqual(flats.dtype, np.int64)
            self.assertEqual(int(flats.size), index.voxel_count(patch_id))
            self.assertTrue(bool(np.all(target_map.state[flats] == SURFACE)))
            # patch_id_of_flat and ordinal agree with the membership arrays.
            for flat in flats:
                self.assertEqual(index.patch_id_of_flat(int(flat)), patch_id)
            self.assertTrue(bool(np.all(ordinals[flats] == index.ordinal(patch_id))))
            # flat_indices is a copy: mutating it must not corrupt the index.
            flats[0] = -1
            self.assertNotEqual(int(index.flat_indices(patch_id)[0]), -1)
            seen.extend(int(flat) for flat in index.flat_indices(patch_id))
        self.assertEqual(len(seen), n_surface)
        self.assertEqual(len(set(seen)), n_surface)  # no voxel in two patches
        self.assertEqual(len(index), len(index.patch_ids))
        self.assertIsNone(index.patch_id_of_flat(-1))
        self.assertIsNone(index.patch_id_of_flat(int(target_map.n)))
        self.assertIsNone(index.patch_id_of_flat(int(non_surface[0])))

    def test_patch_id_format_and_ordinals_are_positional(self) -> None:
        target_map = new_map()
        cube_18_20(target_map)
        index = SurfacePatchIndex.from_map(target_map)
        pattern = re.compile(r"^p_-?\d+_-?\d+_-?\d+$")
        for patch_id in index.patch_ids:
            self.assertRegex(patch_id, pattern)
            self.assertNotIn("/", patch_id)
            self.assertNotIn("\\", patch_id)
            ordinal = index.ordinal(patch_id)
            self.assertEqual(index.patch_ids[ordinal], patch_id)
            self.assertEqual(index.ordinal(patch_id), ordinal)
        self.assertEqual(index.patch_size_m, DEFAULT_PATCH_SIZE_M)
        self.assertEqual(index.origin_world_m, tuple(float(v) for v in target_map.lo))
        self.assertEqual(index.res_m, target_map.res)
        self.assertEqual(index.n_voxels, int(target_map.n))
        with self.assertRaises(KeyError):
            index.ordinal("p_does_not_exist")
        with self.assertRaises(KeyError):
            index.flat_indices("p_does_not_exist")


class TestPatchGeometry(unittest.TestCase):
    """Test (c): centroid / area / normal plausibility on a synthetic plane."""

    def test_plane_and_single_voxel_records(self) -> None:
        target_map = new_map()
        plane = paint(target_map, box_cells(18, 21, 18, 21, 20, 21), dirs=1)
        lone = paint(target_map, box_cells(5, 6, 5, 6, 5, 6), dirs=1)
        index = SurfacePatchIndex.from_map(target_map)
        records = {record.patch_id: record for record in index.records()}
        self.assertEqual(len(records), 2)

        # --- the 3x3 plane: centroid = mean of the voxel centres, normal = +z.
        plane_flat = int(index.voxel_patch_ordinals()[plane[0]])
        plane_id = index.patch_ids[plane_flat]
        plane_record = records[plane_id]
        expected_centroid = target_map._centres(plane).mean(axis=0)
        self.assertEqual(plane_record.voxel_count, 9)
        self.assertEqual(plane_record.cell, (6, 6, 6))
        for axis in range(3):
            self.assertAlmostEqual(plane_record.centroid_world_m[axis], float(expected_centroid[axis]), places=12)
        self.assertAlmostEqual(plane_record.area_estimate_m2, 9 * RES * RES, places=12)
        self.assertIsNotNone(plane_record.normal_world)
        normal = np.asarray(plane_record.normal_world, dtype=np.float64)
        self.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, places=9)
        # Plane is at z=+0.025 while the map centroid is dragged down by the lone
        # voxel, so "away from the map centroid" means +z.
        self.assertGreater(normal[2], 0.99)
        self.assertLess(max(abs(float(normal[0])), abs(float(normal[1]))), 1e-9)

        # --- the lone voxel: no plane normal below three voxels.
        lone_id = index.patch_ids[int(index.voxel_patch_ordinals()[lone[0]])]
        lone_record = records[lone_id]
        self.assertEqual(lone_record.voxel_count, 1)
        self.assertIsNone(lone_record.normal_world)
        self.assertAlmostEqual(lone_record.area_estimate_m2, RES * RES, places=12)
        self.assertAlmostEqual(
            lone_record.centroid_world_m[2], float(target_map._centres(lone)[0][2]), places=12
        )

        # Every centroid must sit inside its own cell, and records() is sorted.
        self.assertEqual([record.patch_id for record in index.records()], list(index.patch_ids))
        for record in index.records():
            cell = np.floor(
                (np.asarray(record.centroid_world_m) - target_map.lo) / index.patch_size_m
            ).astype(int)
            self.assertEqual(tuple(int(v) for v in cell), record.cell)
            self.assertEqual(record.voxel_count, index.voxel_count(record.patch_id))
        self.assertIsNone(index.record("p_missing"))
        self.assertEqual(index.record(plane_id).patch_id, plane_id)

    def test_records_are_cached_and_refreshed_by_update(self) -> None:
        target_map = new_map()
        cube_18_20(target_map)
        index = SurfacePatchIndex.from_map(target_map)
        self.assertIs(index.records(), index.records())  # cached tuple
        patch_id = index.patch_ids[0]
        self.assertEqual(index.record(patch_id).voxel_count, 27)
        # Grow into the cell above (k=21 lands in patch (6,6,7)), then refresh.
        paint(target_map, box_cells(18, 21, 18, 21, 21, 22), dirs=1)
        touched = index.update(target_map)
        self.assertEqual(len(index.patch_ids), 2)
        self.assertEqual(touched, ("p_6_6_7",))
        self.assertEqual(len(index.records()), 2)
        self.assertEqual(index.record(patch_id).voxel_count, 27)
        self.assertEqual(index.record("p_6_6_7").voxel_count, 9)


class TestPatchSerialization(unittest.TestCase):
    """Test (d): ``as_dict``/``from_dict`` round-trip and validation."""

    def test_roundtrip_preserves_membership_and_incremental_state(self) -> None:
        target_map = new_map()
        cube_18_20(target_map, dirs=3)
        paint(target_map, box_cells(10, 12, 10, 12, 10, 12), dirs=1)
        original = SurfacePatchIndex.from_map(target_map)

        payload = json.loads(json.dumps(original.as_dict()))  # must be JSON-safe
        self.assertEqual(payload["schema"], "patch-1")
        restored = SurfacePatchIndex.from_dict(payload)

        self.assertEqual(restored.patch_ids, original.patch_ids)
        self.assertEqual(restored.patch_size_m, original.patch_size_m)
        self.assertEqual(restored.n_voxels, original.n_voxels)
        self.assertEqual(
            [record.as_dict() for record in restored.records()],
            [record.as_dict() for record in original.records()],
        )
        self.assertTrue(
            np.array_equal(restored.voxel_patch_ordinals(), original.voxel_patch_ordinals())
        )
        for patch_id in original.patch_ids:
            self.assertTrue(np.array_equal(restored.flat_indices(patch_id), original.flat_indices(patch_id)))

        # Incremental state survived: both indexes must agree about what is new.
        paint(target_map, box_cells(30, 32, 30, 32, 30, 32), dirs=1)
        self.assertEqual(restored.update(target_map), original.update(target_map))
        self.assertEqual(restored.update(target_map), ())
        self.assertEqual(restored.patch_ids, original.patch_ids)
        self.assertTrue(
            np.array_equal(restored.voxel_patch_ordinals(), original.voxel_patch_ordinals())
        )

    def test_roundtrip_rejects_tampered_payloads(self) -> None:
        target_map = new_map()
        cube_18_20(target_map)
        payload = SurfacePatchIndex.from_map(target_map).as_dict()

        bad_schema = dict(payload)
        bad_schema["schema"] = "patch-999"
        with self.assertRaises(ValueError):
            SurfacePatchIndex.from_dict(bad_schema)

        bad_voxel = json.loads(json.dumps(payload))
        bad_voxel["voxels"][0][0] = int(target_map.n) + 5
        with self.assertRaises(ValueError):
            SurfacePatchIndex.from_dict(bad_voxel)

        bad_lengths = json.loads(json.dumps(payload))
        bad_lengths["patch_ids"].append("p_extra_0_0")
        with self.assertRaises(ValueError):
            SurfacePatchIndex.from_dict(bad_lengths)

        # An unbound (no grid) payload is legal only when it has no patches.
        empty = SurfacePatchIndex(DEFAULT_PATCH_SIZE_M).as_dict()
        self.assertIsNone(empty["grid"])
        self.assertEqual(len(SurfacePatchIndex.from_dict(empty)), 0)
        with self.assertRaises(ValueError):
            SurfacePatchIndex.from_dict({**payload, "grid": None})


class TestDirectionCoverage(unittest.TestCase):
    """Test (e): direction coverage 0 / partial / 1 with crafted direction masks."""

    def _coverage(self, dirs_value: int, *, half: bool = False) -> float:
        target_map = new_map()
        flat = cube_18_20(target_map, dirs=dirs_value)
        if half:
            target_map.dirs[flat[: flat.size // 2]] = np.uint32(1)
            target_map.dirs[flat[flat.size // 2:]] = np.uint32(1 << 25)
            target_map._recount()
        index = SurfacePatchIndex.from_map(target_map)
        result = compute(target_map=target_map, patch_index=index, voxel_history=history(target_map))
        return result.patches[index.patch_ids[0]]["direction_coverage"].value

    def test_zero_partial_and_full_coverage(self) -> None:
        self.assertEqual(self._coverage(0), 0.0)
        self.assertAlmostEqual(self._coverage(0b11), 2.0 / 26.0, places=12)
        self.assertAlmostEqual(self._coverage(1 << 25), 1.0 / 26.0, places=12)
        self.assertAlmostEqual(self._coverage((1 << 26) - 1), 1.0, places=12)

    def test_masks_are_ored_across_the_patch(self) -> None:
        # Two disjoint bits spread over two halves of the patch must OR to 2/26 --
        # coverage is a union over voxels, not a mean of per-voxel counts.
        self.assertAlmostEqual(self._coverage(1, half=True), 2.0 / 26.0, places=12)


class TestSamplingAdequacy(unittest.TestCase):
    """Test (f): adequacy without counts (DEGRADED), with counts (AVAILABLE)."""

    def test_without_counts_falls_back_to_degraded_observations(self) -> None:
        target_map = new_map()
        cube_18_20(target_map)
        index = SurfacePatchIndex.from_map(target_map)
        result = compute(target_map=target_map, patch_index=index, voxel_history=history(target_map, obs_count=3))
        patch = result.patches[index.patch_ids[0]]
        adequacy = patch["sampling_adequacy"]
        self.assertIs(adequacy.availability, Availability.DEGRADED)
        self.assertEqual(adequacy.inputs, ("voxel_history.obs_count",))
        self.assertAlmostEqual(adequacy.value, 1.0, places=12)
        density = patch["sample_density"]
        self.assertIs(density.availability, Availability.UNAVAILABLE)
        self.assertEqual(density.unavailable_reason, "sample_counts_unavailable")
        self.assertEqual(density.unit, UNIT_DENSITY)
        self.assertIn("sample_density", result.unavailable)
        self.assertEqual([f"completeness.{item}" for item in result.unavailable], ["completeness.sample_density"])
        self.assertNotIn("sample_density", result.aggregates)

        # Half the target observations -> adequacy 0.5, and it clips at 1.
        low = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=1),
            config=CompletenessConfig(target_observations=2),
        ).patches[index.patch_ids[0]]["sampling_adequacy"]
        self.assertAlmostEqual(low.value, 0.5, places=12)

    def test_with_counts_is_available_and_reports_density(self) -> None:
        target_map = new_map()
        cube_18_20(target_map)
        index = SurfacePatchIndex.from_map(target_map)
        patch_id = index.patch_ids[0]
        area = 27 * RES * RES
        counts = {patch_id: int(CompletenessConfig().target_density_samples_per_m2 * area)}
        result = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=3),
            sample_counts_by_patch=counts,
        )
        patch = result.patches[patch_id]
        adequacy = patch["sampling_adequacy"]
        self.assertIs(adequacy.availability, Availability.AVAILABLE)
        self.assertEqual(adequacy.inputs, ("sample_counts_by_patch",))
        self.assertAlmostEqual(adequacy.value, 1.0, places=12)
        density = patch["sample_density"]
        self.assertIs(density.availability, Availability.AVAILABLE)
        self.assertEqual(density.unit, UNIT_DENSITY)
        self.assertAlmostEqual(density.value, counts[patch_id] / area, places=6)
        self.assertEqual(result.unavailable, ())

        # Unknown patch id -> that patch keeps the degraded fallback; clipping works.
        clipped = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=3),
            sample_counts_by_patch={patch_id: counts[patch_id] * 10},
        ).patches[patch_id]["sampling_adequacy"]
        self.assertAlmostEqual(clipped.value, 1.0, places=12)
        other = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=3),
            sample_counts_by_patch={"p_not_this_one": 1},
        ).patches[patch_id]["sampling_adequacy"]
        self.assertIs(other.availability, Availability.DEGRADED)

    def test_counts_available_while_history_missing(self) -> None:
        target_map = new_map()
        cube_18_20(target_map)
        index = SurfacePatchIndex.from_map(target_map)
        patch_id = index.patch_ids[0]
        result = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history={},
            sample_counts_by_patch={patch_id: 100},
        )
        patch = result.patches[patch_id]
        self.assertIs(patch["support_observations"].availability, Availability.UNAVAILABLE)
        self.assertEqual(patch["support_observations"].unavailable_reason, "voxel_history_unavailable")
        self.assertIs(patch["sampling_adequacy"].availability, Availability.AVAILABLE)
        self.assertIs(patch["direction_coverage"].availability, Availability.AVAILABLE)
        self.assertIs(patch["completeness_score"].availability, Availability.AVAILABLE)


class TestBoundaryFraction(unittest.TestCase):
    """Test (g): a filled slab has interior voxels; an isolated plane does not."""

    def _boundary(self, ijk: np.ndarray, *, threshold: int, patch_size_m: float = 0.5) -> float:
        target_map = new_map()
        paint(target_map, ijk, dirs=(1 << 26) - 1)
        index = SurfacePatchIndex.from_map(target_map, patch_size_m=patch_size_m)
        result = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map),
            config=CompletenessConfig(boundary_neighbour_threshold=threshold),
        )
        self.assertEqual(len(index.patch_ids), 1)  # one patch keeps the fraction exact
        return result.patches[index.patch_ids[0]]["boundary_fraction"].value

    def test_filled_slab_interior_is_not_boundary(self) -> None:
        # Cells 20..24 all fall inside patch cell (2,2,2) at patch_size 0.5 m.
        slab = box_cells(20, 25, 20, 25, 20, 21)  # 5x5x1 -> interior 3x3 has 4 neighbours
        self.assertEqual(slab.shape[0], 25)
        self.assertAlmostEqual(self._boundary(slab, threshold=4), 16.0 / 25.0, places=12)
        # Threshold 5 makes the four-neighbour interior count as boundary too.
        self.assertAlmostEqual(self._boundary(slab, threshold=5), 1.0, places=12)

    def test_isolated_plane_is_all_boundary_at_strict_threshold(self) -> None:
        plane = box_cells(20, 23, 20, 23, 20, 21)  # 3x3x1, isolated in z
        self.assertEqual(plane.shape[0], 9)
        # With the default threshold 4 the centre keeps exactly 4 neighbours, so
        # 8 of 9 are boundary; a strict threshold makes the whole plane boundary.
        self.assertAlmostEqual(self._boundary(plane, threshold=4), 8.0 / 9.0, places=12)
        self.assertAlmostEqual(self._boundary(plane, threshold=5), 1.0, places=12)
        self.assertAlmostEqual(self._boundary(plane, threshold=0), 0.0, places=12)


class TestUnavailability(unittest.TestCase):
    """Test (h): empty map and missing history yield UNAVAILABLE, never invented values."""

    def test_empty_map_reports_every_metric_unavailable(self) -> None:
        target_map = new_map()
        index = SurfacePatchIndex.from_map(target_map)
        result = compute(target_map=target_map, patch_index=index, voxel_history=history(target_map))
        self.assertEqual(result.patches, {})
        self.assertEqual(
            result.unavailable,
            tuple(sorted(METRIC_NAMES)),
        )
        # Only the aggregate-backed metrics exist at scene level; sample_density
        # has no aggregate by design (see the completeness module docstring).
        for name in ("completeness_score", "direction_coverage", "boundary_fraction"):
            aggregate = result.aggregates[name]
            self.assertIs(aggregate.availability, Availability.UNAVAILABLE)
            self.assertIsNone(aggregate.value)
            self.assertEqual(aggregate.unavailable_reason, "no_surface_voxels")
        self.assertNotIn("sample_density", result.aggregates)
        self.assertEqual(result.aggregates["patch_count"].value, 0.0)
        self.assertEqual(result.aggregates["surface_voxel_count"].value, 0.0)
        self.assertIs(result.aggregates["patch_count"].availability, Availability.AVAILABLE)
        self.assertIs(
            result.aggregates["well_observed_patch_fraction"].availability,
            Availability.UNAVAILABLE,
        )

    def test_missing_or_short_history(self) -> None:
        target_map = new_map()
        cube_18_20(target_map)
        index = SurfacePatchIndex.from_map(target_map)
        patch_id = index.patch_ids[0]
        for bad_history in ({}, {"obs_count": np.zeros(0, dtype=np.int32)}, {"obs_count": np.zeros(7, dtype=np.int32)}):
            result = compute(target_map=target_map, patch_index=index, voxel_history=bad_history)
            patch = result.patches[patch_id]
            self.assertIs(patch["support_observations"].availability, Availability.UNAVAILABLE)
            self.assertEqual(
                patch["support_observations"].unavailable_reason, "voxel_history_unavailable"
            )
            self.assertIsNone(patch["support_observations"].value)
            self.assertIs(patch["sampling_adequacy"].availability, Availability.UNAVAILABLE)
            self.assertIs(patch["completeness_score"].availability, Availability.UNAVAILABLE)
            self.assertIn("sampling_adequacy", patch["completeness_score"].unavailable_reason)
            self.assertIs(patch["direction_coverage"].availability, Availability.AVAILABLE)
            self.assertIs(patch["boundary_fraction"].availability, Availability.AVAILABLE)
            self.assertIn("support_observations", result.unavailable)
            self.assertNotIn("direction_coverage", result.unavailable)
            self.assertNotIn("boundary_fraction", result.unavailable)

    def test_stale_index_is_refused(self) -> None:
        target_map = new_map()
        index = SurfacePatchIndex.from_map(target_map)  # empty index
        cube_18_20(target_map)  # map grows behind the index's back
        with self.assertRaises(ValueError):
            compute(target_map=target_map, patch_index=index, voxel_history=history(target_map))
        other = new_map()
        with self.assertRaises(ValueError):
            compute(target_map=target_map, patch_index=SurfacePatchIndex.from_map(other), voxel_history=history(target_map))


class TestMetricInvariants(unittest.TestCase):
    """Test (i): every MetricValue satisfies the frozen contract and its unit."""

    _ALLOWED_PROVENANCE = set(PROVENANCE.values()) | {
        PROVENANCE_PATCH_COUNT,
        PROVENANCE_SURFACE_VOXELS,
        PROVENANCE_WELL_OBSERVED,
        PROVENANCE_WELL_OBSERVED_COUNT,
    }

    def test_per_patch_and_aggregate_metrics_are_well_formed(self) -> None:
        target_map = new_map()
        cube_18_20(target_map, dirs=(1 << 26) - 1)
        paint(target_map, box_cells(18, 23, 18, 23, 25, 26), dirs=0b101)  # disjoint 5x5 plane
        index = SurfacePatchIndex.from_map(target_map)
        counts = {index.patch_ids[0]: 5000}
        result = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=4),
            sample_counts_by_patch=counts,
        )
        self.assertEqual(set(result.patches), set(index.patch_ids))
        self.assertGreater(len(result.patches), 1)
        for patch_id, metrics in result.patches.items():
            self.assertEqual(set(metrics), set(METRIC_NAMES))
            for name, metric in metrics.items():
                self.assertEqual(metric.name, name)
                self.assertEqual(metric.unit, METRIC_UNITS[name])
                self.assertIn(metric.provenance, self._ALLOWED_PROVENANCE)
                self.assertGreaterEqual(metric.sample_count, 0)
                lo, hi = metric.valid_range
                if metric.availability is Availability.UNAVAILABLE:
                    self.assertIsNone(metric.value)
                    self.assertTrue(metric.unavailable_reason)
                    continue
                self.assertIsNotNone(metric.value)
                self.assertIsNone(metric.unavailable_reason)
                self.assertGreaterEqual(metric.value, lo - 1e-12)
                if hi is not None:
                    self.assertLessEqual(metric.value, hi + 1e-12)
                if metric.unit == UNIT_RATIO:
                    self.assertGreaterEqual(metric.value, 0.0)
                    self.assertLessEqual(metric.value, 1.0)
        for name, aggregate in result.aggregates.items():
            self.assertEqual(aggregate.name, name)
            self.assertIn(aggregate.provenance, self._ALLOWED_PROVENANCE)
            self.assertIsNotNone(aggregate.unit)
        self.assertEqual(result.aggregates["surface_voxel_count"].value, float(target_map.n_surface))
        self.assertEqual(result.aggregates["patch_count"].value, float(len(index.patch_ids)))
        # Scene aggregates are surface-voxel-weighted means of the patch values.
        total = sum(index.voxel_count(patch_id) for patch_id in index.patch_ids)
        for name in ("direction_coverage", "boundary_fraction"):
            expected = sum(
                index.voxel_count(patch_id) * result.patches[patch_id][name].value
                for patch_id in index.patch_ids
            ) / float(total)
            self.assertAlmostEqual(result.aggregates[name].value, expected, places=12)
            self.assertEqual(result.aggregates[name].sample_count, total)
        # Scene metrics that have no scene-level analogue stay per-patch only.
        self.assertNotIn("support_observations", result.aggregates)
        self.assertEqual(result.aggregates["completeness_score"].unit, UNIT_RATIO)

    def test_contract_rejects_out_of_range_or_inconsistent_values(self) -> None:
        # The frozen contract is the guard; proving it raises keeps our usage honest.
        with self.assertRaises(ValueError):
            MetricValue(
                name="completeness_score",
                value=1.5,
                unit=UNIT_RATIO,
                valid_range=(0.0, 1.0),
                availability=Availability.AVAILABLE,
                provenance=PROVENANCE["completeness_score"],
            )
        with self.assertRaises(ValueError):
            MetricValue(
                name="completeness_score",
                value=None,
                unit=UNIT_RATIO,
                valid_range=(0.0, 1.0),
                availability=Availability.UNAVAILABLE,
                provenance=PROVENANCE["completeness_score"],
            )  # unavailable without a reason
        with self.assertRaises(ValueError):
            MetricValue(
                name="completeness_score",
                value=0.5,
                unit=UNIT_RATIO,
                valid_range=(0.0, 1.0),
                availability=Availability.UNAVAILABLE,
                provenance=PROVENANCE["completeness_score"],
                unavailable_reason="why",
            )  # unavailable but carrying a value

    def test_well_observed_rule_and_weighted_aggregates(self) -> None:
        target_map = new_map()
        flat = cube_18_20(target_map, dirs=(1 << 26) - 1)
        self.assertEqual(int(flat.size), 27)
        index = SurfacePatchIndex.from_map(target_map)
        result = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=3),
        )
        patch_id = index.patch_ids[0]
        # coverage 1, adequacy 1 (3 obs / target 3), boundary 8/27 -> score 0.9407.
        self.assertAlmostEqual(result.patches[patch_id]["completeness_score"].value, 0.940740740, places=6)
        self.assertAlmostEqual(result.aggregates["completeness_score"].value, 0.940740740, places=6)
        self.assertAlmostEqual(result.aggregates["boundary_fraction"].value, 8.0 / 27.0, places=9)
        self.assertEqual(result.aggregates["well_observed_patch_count"].value, 1.0)
        self.assertEqual(result.aggregates["well_observed_patch_fraction"].value, 1.0)
        self.assertEqual(result.unavailable, ("sample_density",))

        # Fail the support rule: two observations < target 3 -> not well observed.
        weak = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=2),
        )
        self.assertEqual(weak.aggregates["well_observed_patch_count"].value, 0.0)
        self.assertEqual(weak.aggregates["well_observed_patch_fraction"].value, 0.0)

        # Weights are used verbatim: a zero-weight boundary term removes it.
        custom = compute(
            target_map=target_map,
            patch_index=index,
            voxel_history=history(target_map, obs_count=3),
            config=CompletenessConfig(weights=(0.5, 0.5, 0.0)),
        )
        self.assertAlmostEqual(custom.patches[patch_id]["completeness_score"].value, 1.0, places=12)


class TestSidecarRoundTrip(unittest.TestCase):
    """Test (j): write / read / latest / list_versions in a temporary root."""

    def test_write_read_latest_and_list_versions(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            self.assertEqual(sidecar.list_versions(), ())
            self.assertIsNone(sidecar.latest())
            self.assertIsNone(sidecar.read(1))

            patches = (patch_evidence("p_1_2_3", score=0.75), patch_evidence("p_4_5_6", score=None))
            paths = []
            for version in (1, 3, 7):
                paths.append(
                    sidecar.write(
                        snapshot(map_version=version, patches=patches, observation_id=f"obs_{version}")
                    )
                )
            # Relative, POSIX, and inside the evidence tree.
            self.assertEqual(
                paths[0], "episodes/scan_0001/evidence/map_v000001/evidence.json"
            )
            for path in paths:
                self.assertFalse(Path(path).is_absolute())
                self.assertTrue((Path(root) / path).is_file())
                self.assertNotIn("\\", path)
            self.assertEqual(sidecar.list_versions(), (1, 3, 7))
            self.assertEqual(sidecar.latest().map_version, 7)
            self.assertEqual(sidecar.latest().observation_id, "obs_7")
            self.assertEqual(sidecar.read(3).observation_id, "obs_3")
            self.assertIsNone(sidecar.read(2))

            loaded = sidecar.read(1)
            self.assertEqual(loaded.schema_version, EVIDENCE_SCHEMA_VERSION)
            self.assertEqual(len(loaded.patches), 2)
            self.assertEqual(loaded.patches[0].patch_id, "p_1_2_3")
            self.assertAlmostEqual(
                loaded.patches[0].completeness["completeness_score"].value, 0.75, places=6
            )
            self.assertIsNone(loaded.patches[1].completeness["completeness_score"].value)

            index = sidecar.index()
            self.assertEqual([entry["map_version"] for entry in index["versions"]], [1, 3, 7])
            self.assertEqual(index["latest_map_version"], 7)
            self.assertEqual(index["episode_id"], "scan_0001")
            raw = (Path(root) / "episodes/scan_0001/evidence/index.json").read_text(encoding="utf-8")
            self.assertNotIn(str(Path(root)), raw)
            self.assertEqual(json.loads(raw)["versions"][2]["path"], paths[2])
            self.assertEqual(sidecar.episode_id, "scan_0001")
            self.assertEqual(sidecar.evidence_dir, Path(root) / "episodes/scan_0001/evidence")


class TestSidecarGuards(unittest.TestCase):
    """Test (k): duplicate refusal, corrupt index quarantine, schema/episode guards."""

    def test_duplicate_version_requires_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            sidecar.write(snapshot(map_version=2, observation_id="first"))
            with self.assertRaises(FileExistsError):
                sidecar.write(snapshot(map_version=2, observation_id="second"))
            self.assertEqual(sidecar.read(2).observation_id, "first")
            sidecar.write(snapshot(map_version=2, observation_id="second"), overwrite=True)
            self.assertEqual(sidecar.read(2).observation_id, "second")
            self.assertEqual(len(sidecar.index()["versions"]), 1)  # replaced, not duplicated

    def test_corrupt_index_is_quarantined_and_rebuilt(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            sidecar.write(snapshot(map_version=1))
            index_path = Path(root) / "episodes/scan_0001/evidence/index.json"
            index_path.write_text("{ this is not json", encoding="utf-8")
            rebuilt = sidecar.index()
            self.assertEqual(rebuilt["versions"], [])
            self.assertIsNone(rebuilt["latest_map_version"])
            quarantined = sorted(index_path.parent.glob("index.json.corrupt-*"))
            self.assertEqual(len(quarantined), 1)
            self.assertIn("this is not json", quarantined[0].read_text(encoding="utf-8"))
            self.assertFalse(index_path.exists())  # index() does not synthesise a file
            # A fresh write rebuilds a valid manifest next to the evidence files.
            sidecar.write(snapshot(map_version=2))
            self.assertEqual([entry["map_version"] for entry in sidecar.index()["versions"]], [2])
            self.assertEqual(sidecar.list_versions(), (1, 2))
            # Quarantining again numbers the file instead of overwriting.
            index_path.write_text("null", encoding="utf-8")
            self.assertEqual(sidecar.index()["versions"], [])
            self.assertEqual(len(list(index_path.parent.glob("index.json.corrupt-*"))), 2)

    def test_schema_episode_and_type_guards(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            wrong_schema = snapshot(map_version=1)
            wrong_schema.schema_version = "m3-2.999"
            with self.assertRaises(ValueError):
                sidecar.write(wrong_schema)
            with self.assertRaises(ValueError):
                sidecar.write(snapshot(map_version=1, episode_id="scan_other"))
            with self.assertRaises(TypeError):
                sidecar.write({"schema_version": EVIDENCE_SCHEMA_VERSION})
            with self.assertRaises(ValueError):
                sidecar.write(snapshot(map_version=-1))
            with self.assertRaises(ValueError):
                EvidenceSidecar(root, episode_id="bad/../id")
            self.assertEqual(sidecar.list_versions(), ())

            # A corrupt evidence file is an error, not silently skipped.
            sidecar.write(snapshot(map_version=1))
            (Path(root) / "episodes/scan_0001/evidence/map_v000001/evidence.json").write_text(
                "{oops", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                sidecar.read(1)
            self.assertEqual(sidecar.list_versions(), (1,))

    def test_writes_are_atomic_and_leave_no_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            sidecar.write(snapshot(map_version=1))
            leftovers = list(Path(root).rglob("*.tmp"))
            self.assertEqual(leftovers, [])
            self.assertEqual(
                [path.name for path in sorted(Path(root).rglob("evidence.json"))],
                ["evidence.json"],
            )


class TestPatchHistory(unittest.TestCase):
    """Test (l): ascending versions, ``None`` for absent patches and metrics."""

    def test_history_includes_none_for_absent_patch(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            a = patch_evidence("p_a", score=0.2)
            b = patch_evidence("p_b", score=0.9)
            sidecar.write(snapshot(map_version=1, patches=(a,)))
            sidecar.write(snapshot(map_version=2, patches=(a, b)))
            sidecar.write(snapshot(map_version=3, patches=(patch_evidence("p_a", score=None),)))
            sidecar.write(snapshot(map_version=5, patches=(a,)))

            history_a = sidecar.patch_history("p_a", "completeness", "completeness_score")
            self.assertEqual([version for version, _ in history_a], [1, 2, 3, 5])
            self.assertAlmostEqual(history_a[0][1], 0.2, places=6)
            self.assertIsNone(history_a[2][1])  # patch present but metric unavailable
            self.assertAlmostEqual(history_a[3][1], 0.2, places=6)

            history_b = sidecar.patch_history("p_b", "completeness", "completeness_score")
            self.assertEqual([version for version, _ in history_b], [1, 2, 3, 5])
            self.assertEqual([value is None for _, value in history_b], [True, False, True, True])

            unknown = sidecar.patch_history("p_missing", "completeness", "completeness_score")
            self.assertEqual([version for version, _ in unknown], [1, 2, 3, 5])
            self.assertTrue(all(value is None for _, value in unknown))
            empty = sidecar.patch_history("p_a", "reliability", "reliability_score")
            self.assertTrue(all(value is None for _, value in empty))


class TestBuilderState(unittest.TestCase):
    """Test (m): ``save_state`` / ``load_state`` checkpoint round-trip."""

    def test_state_roundtrip_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            self.assertIsNone(sidecar.load_state())
            payload = {
                "map_version": 4,
                "seen": [1, 2, 3],
                "patch_ids": ["p_0_0_0", "p_1_0_0"],
                "nested": {"weights": [0.4, 0.4, 0.2], "flag": True},
            }
            sidecar.save_state(payload)
            self.assertEqual(sidecar.load_state(), payload)
            sidecar.save_state({"map_version": 5})
            self.assertEqual(sidecar.load_state(), {"map_version": 5})
            self.assertEqual(sidecar.list_versions(), ())  # state is not an evidence version

            state_path = sidecar.evidence_dir / "builder_state.json"
            state_path.write_text("[1, 2]", encoding="utf-8")
            self.assertIsNone(sidecar.load_state())
            self.assertTrue(list(sidecar.evidence_dir.glob("builder_state.json.corrupt-*")))
            with self.assertRaises(TypeError):
                sidecar.save_state(["not", "a", "mapping"])


class TestEpisodeIsolation(unittest.TestCase):
    """Test (n): two episodes under one memory root never collide."""

    def test_two_episodes_share_root_but_not_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            one = EvidenceSidecar(root, episode_id="scan_0001")
            two = EvidenceSidecar(root, episode_id="scan_0002")
            self.assertNotEqual(one.evidence_dir, two.evidence_dir)
            one.write(snapshot(map_version=1, episode_id="scan_0001", observation_id="one"))
            two.write(snapshot(map_version=1, episode_id="scan_0002", observation_id="two"))
            self.assertEqual(one.list_versions(), (1,))
            self.assertEqual(two.list_versions(), (1,))
            self.assertEqual(one.read(1).observation_id, "one")
            self.assertEqual(two.read(1).observation_id, "two")
            self.assertEqual(one.index()["episode_id"], "scan_0001")
            self.assertEqual(two.index()["episode_id"], "scan_0002")
            self.assertNotEqual(one.index()["versions"][0]["path"], two.index()["versions"][0]["path"])
            # Version 2 in one episode does not appear in the other.
            one.write(snapshot(map_version=2, episode_id="scan_0001"))
            self.assertEqual(one.list_versions(), (1, 2))
            self.assertEqual(two.list_versions(), (1,))


class TestQueryPatches(unittest.TestCase):
    """Test: ``query_patches`` is the compact, sorted tool/VLM view of the latest version."""

    def test_query_returns_sorted_compact_rows(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            sidecar = EvidenceSidecar(root, episode_id="scan_0001")
            self.assertEqual(sidecar.query_patches(), ())
            patches = (
                patch_evidence("p_9_0_0", score=0.1, status=PatchStatus.UNDER_SAMPLED),
                patch_evidence("p_1_0_0", score=0.9, status=PatchStatus.WELL_OBSERVED),
                patch_evidence("p_5_0_0", score=None, status=PatchStatus.UNEXPLORED),
            )
            sidecar.write(snapshot(map_version=1, patches=patches))
            rows = sidecar.query_patches()
            self.assertEqual([row["patch_id"] for row in rows], ["p_1_0_0", "p_5_0_0", "p_9_0_0"])
            self.assertEqual(rows[0]["status"], "well_observed")
            self.assertEqual(rows[0]["completeness"]["completeness_score"], 0.9)
            self.assertIsNone(rows[1]["completeness"]["completeness_score"])
            self.assertEqual(rows[0]["reliability"], {})
            self.assertEqual(set(rows[0]), {"patch_id", "status", "completeness", "reliability", "exploration"})
            self.assertEqual(len(sidecar.query_patches(limit=2)), 2)
            self.assertEqual(sidecar.query_patches(limit=0), ())
            only_under = sidecar.query_patches(status="under_sampled")
            self.assertEqual([row["patch_id"] for row in only_under], ["p_9_0_0"])
            self.assertEqual(sidecar.query_patches(status="does_not_exist"), ())


if __name__ == "__main__":
    unittest.main()
