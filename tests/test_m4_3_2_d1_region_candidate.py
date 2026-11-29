"""M4-3.2 Stage D1: candidate-side region binding + candidate identity fields.

Written RED first, against the D1 contract only:

* ``GlobalViewpointManager.expand`` must forward ``region_ids`` to ``generate``;
* ``ViewCandidate`` must carry ``geometry_hash`` / ``logical_target_key``
  (filled by ``_convert``) and the loop-owned ``pool_version`` /
  ``geometry_changed`` slots (never filled here);
* every candidate-derived ``DecisionActionSpec`` in ``policies_v2`` must copy
  the selected candidate's ``target_region_ids`` verbatim.

No Isaac, no network.  The real candidate provider path is exercised through the
existing ``_WorldCase`` fixture; hash semantics are exercised on explicit
``GeneratedCandidate`` objects.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from agent_harness.candidates import GeneratedCandidate
from agent_harness.decisions import DecisionAction, DecisionValidator
from agent_harness.policies_v2 import GreedySnapshotPolicy, MockVLMPolicy
from agent_harness.versioning.pool import geometry_hash, logical_target_key
from agent_harness.viewpoint_manager import (
    GlobalViewpointManager,
    ViewCandidate,
    ViewCandidateSet,
    _convert,
)
from tests.test_m3_2_2_loop import StubViewpointManager, _WorldCase

NEW_KEYS = ("geometry_hash", "logical_target_key", "pool_version", "geometry_changed")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _pose(x: float = 0.0, y: float = 0.0, z: float = 0.6) -> np.ndarray:
    pose = np.eye(4)
    pose[0, 3] = x
    pose[1, 3] = y
    pose[2, 3] = z
    return pose


def _generated(
    *,
    candidate_id: str = "gen_0001",
    pose: np.ndarray | None = None,
    target: tuple[float, float, float] = (0.1, 0.2, 0.3),
    patches: tuple[str, ...] = ("p_1",),
    frontiers: tuple[str, ...] = (),
) -> GeneratedCandidate:
    matrix = _pose() if pose is None else pose
    return GeneratedCandidate(
        candidate_id=candidate_id,
        source="evidence_geometry",
        target_patch_ids=tuple(patches),
        target_frontier_ids=tuple(frontiers),
        target_point_world=tuple(float(v) for v in target),
        camera_pose_world_optical=tuple(tuple(float(v) for v in row) for row in matrix),
        base_pose_world=tuple(tuple(float(v) for v in row) for row in np.eye(4)),
        predicted_surface_gain=10,
        predicted_free_unknown_gain=1,
        predicted_total_gain=11.0,
        feasible=True,
        feasibility_reason="ok",
        motion_cost=0.5,
        path_length_m=0.8,
        arm_cost_rad=0.2,
        clearance_m=0.3,
        standoff_m=0.6,
        quality_priority=0.5,
    )


class _RegionStubManager(StubViewpointManager):
    """Same deterministic stub pool, but every candidate names one region."""

    def _candidate(self, index: int, *, patch_ids=(), source: str = "under_sampled_fill") -> ViewCandidate:
        candidate = super()._candidate(index, patch_ids=patch_ids, source=source)
        return replace(candidate, target_region_ids=(f"rg_{index:02d}",))


def _set_metric(block: dict, metric: str, value: float) -> None:
    entry = block.setdefault(metric, {})
    entry.update({"value": float(value), "availability": "available", "unit": "ratio"})


def _force_evidence(
    snapshot: dict,
    *,
    completeness: float | None = 0.4,
    reliability: float | None = 0.9,
    undone: float | None = 0.0,
    frontier: float | None = 0.0,
    unreliable: float = 0.0,
) -> None:
    block = snapshot.setdefault("reconstruction_evidence", {})
    comp = block.setdefault("completeness", {})
    if completeness is None:
        comp.pop("completeness_score", None)
    else:
        _set_metric(comp, "completeness_score", completeness)
    rel = block.setdefault("reliability", {})
    if reliability is None:
        rel.pop("reliability_score", None)
    else:
        _set_metric(rel, "reliability_score", reliability)
    _set_metric(rel, "unreliable_patch_fraction", unreliable)
    expl = block.setdefault("exploration", {})
    if undone is None:
        expl.pop("undone_surface_fraction", None)
    else:
        _set_metric(expl, "undone_surface_fraction", undone)
    if frontier is None:
        expl.pop("surface_frontier_voxels", None)
    else:
        _set_metric(expl, "surface_frontier_voxels", frontier)


def _candidate_rows(snapshot: dict) -> list[dict]:
    views = snapshot.get("candidate_views") or {}
    return [dict(row) for row in (views.get("candidate_list") or ())]


def _patch_rows(snapshot: dict) -> list[dict]:
    return list((snapshot.get("target_map") or {}).get("patches") or ())


# --------------------------------------------------------------------------- #
# P0-1 manager side: region binding
# --------------------------------------------------------------------------- #


class TestGenerateRegionBinding(_WorldCase):
    def _generate(self, *, region_ids=None):
        manager = GlobalViewpointManager(limit=16, expand_limit=32)
        return manager.generate(
            evidence=self.evidence,
            target_map=self.harness.belief.target_map,
            region_ids=region_ids,
            map_version=int(self.harness.map_version),
        )

    def test_generate_maps_target_patch_to_region(self) -> None:
        baseline = self._generate()
        if not baseline.candidates:
            self.skipTest("candidate provider produced no candidate on this frame")
        patch_id = next(
            (pid for candidate in baseline.candidates for pid in candidate.target_patch_ids),
            None,
        )
        if patch_id is None:
            self.skipTest("no candidate targets a patch on this synthetic frame")
        tagged_pool = self._generate(region_ids={"region_alpha": (patch_id,)})
        tagged = [c for c in tagged_pool.candidates if patch_id in c.target_patch_ids]
        self.assertTrue(tagged, "region lookup did not tag any candidate")
        for candidate in tagged:
            self.assertEqual(candidate.target_region_ids, ("region_alpha",))
        for candidate in tagged_pool.candidates:
            if patch_id in candidate.target_patch_ids:
                continue
            self.assertEqual(candidate.target_region_ids, ())

    def test_generate_without_region_ids_keeps_regions_empty(self) -> None:
        pool = self._generate(region_ids=None)
        for candidate in pool.candidates:
            self.assertEqual(candidate.target_region_ids, ())


class TestExpandRegionForwarding(unittest.TestCase):
    def test_expand_forwards_region_ids(self) -> None:
        manager = GlobalViewpointManager(limit=4, expand_limit=8)
        captured: dict = {}

        def fake_generate(**kwargs):
            captured.update(kwargs)
            return ViewCandidateSet(map_version=int(kwargs.get("map_version", 0)), observation_id=None, candidates=())

        manager.generate = fake_generate  # type: ignore[method-assign]
        base = ViewCandidateSet(map_version=0, observation_id=None, candidates=())
        manager.expand(
            base=base,
            evidence=None,
            target_map=None,
            region_ids={"region_demo": ("p_1",)},
        )
        self.assertIn("region_ids", captured, "expand() did not forward region_ids to generate()")
        self.assertEqual(captured["region_ids"], {"region_demo": ("p_1",)})

    def test_expand_forwards_none_region_ids(self) -> None:
        manager = GlobalViewpointManager(limit=4, expand_limit=8)
        captured: dict = {}

        def fake_generate(**kwargs):
            captured.update(kwargs)
            return ViewCandidateSet(map_version=0, observation_id=None, candidates=())

        manager.generate = fake_generate  # type: ignore[method-assign]
        manager.expand(
            base=ViewCandidateSet(map_version=0, observation_id=None, candidates=()),
            evidence=None,
            target_map=None,
        )
        self.assertIsNone(captured.get("region_ids"))


# --------------------------------------------------------------------------- #
# P0-2 candidate side: geometry identity
# --------------------------------------------------------------------------- #


class TestCandidateIdentityFields(unittest.TestCase):
    def test_convert_fills_identity_but_not_pool_fields(self) -> None:
        raw = _generated()
        converted = _convert(raw, map_version=7, region_lookup={})
        self.assertIsNotNone(converted.geometry_hash)
        self.assertIsNotNone(converted.logical_target_key)
        self.assertEqual(converted.geometry_hash, geometry_hash(raw))
        self.assertEqual(converted.logical_target_key, logical_target_key(raw))
        # the loop owns these two: the converter must not invent them
        self.assertIsNone(converted.pool_version)
        self.assertFalse(converted.geometry_changed)
        payload = converted.as_dict()
        self.assertEqual(payload["geometry_hash"], converted.geometry_hash)
        self.assertEqual(payload["logical_target_key"], converted.logical_target_key)
        # geometry_changed rides with geometry_hash (contract: emitted iff hash set)
        self.assertFalse(payload["geometry_changed"])
        # pool_version is loop-owned and stays absent until the loop commits a pool
        self.assertNotIn("pool_version", payload)

    def test_geometry_hash_is_stable_and_pose_sensitive(self) -> None:
        first = _convert(_generated(), map_version=1, region_lookup={})
        second = _convert(_generated(), map_version=1, region_lookup={})
        self.assertIsNotNone(first.geometry_hash)
        self.assertEqual(first.geometry_hash, second.geometry_hash)

        moved = _convert(_generated(pose=_pose(x=0.02)), map_version=1, region_lookup={})
        self.assertNotEqual(first.geometry_hash, moved.geometry_hash)

        retargeted = _convert(
            _generated(target=(0.1, 0.2, 0.45)), map_version=1, region_lookup={}
        )
        self.assertNotEqual(first.geometry_hash, retargeted.geometry_hash)

    def test_geometry_hash_is_identical_across_pools(self) -> None:
        left = _convert(
            _generated(candidate_id="pool_a_0001"),
            map_version=3,
            region_lookup={"region_left": ("p_1",)},
        )
        right = _convert(
            _generated(candidate_id="pool_b_9999"),
            map_version=9,
            region_lookup={},
        )
        self.assertEqual(left.geometry_hash, right.geometry_hash)
        # a stored hash must equal the primitive on the converted candidate too
        self.assertEqual(left.geometry_hash, geometry_hash(left))

    def test_convert_without_pose_does_not_fabricate_a_hash(self) -> None:
        raw = replace(
            _generated(),
            camera_pose_world_optical=(),
        )
        converted = _convert(raw, map_version=1, region_lookup={})
        self.assertIsNone(converted.geometry_hash)
        self.assertNotIn("geometry_hash", converted.as_dict())

    def test_logical_target_key_ignores_pose(self) -> None:
        first = _convert(_generated(), map_version=1, region_lookup={})
        moved = _convert(_generated(pose=_pose(x=0.05, y=-0.03)), map_version=1, region_lookup={})
        self.assertIsNotNone(first.logical_target_key)
        self.assertEqual(first.logical_target_key, moved.logical_target_key)

    def test_logical_target_key_follows_patch_frontier_region_and_target(self) -> None:
        base = _convert(_generated(), map_version=1, region_lookup={})
        other_patch = _convert(_generated(patches=("p_2",)), map_version=1, region_lookup={})
        other_frontier = _convert(_generated(frontiers=("f_9",)), map_version=1, region_lookup={})
        other_target = _convert(
            _generated(target=(0.105, 0.2, 0.3)), map_version=1, region_lookup={}
        )
        self.assertNotEqual(base.logical_target_key, other_patch.logical_target_key)
        self.assertNotEqual(base.logical_target_key, other_frontier.logical_target_key)
        self.assertNotEqual(base.logical_target_key, other_target.logical_target_key)

        # The primitive is region-aware; today's GeneratedCandidate has no
        # target_region_ids yet (the provider side of P0-2 is still open), so
        # the region term is exercised on a minimal carrier.
        without_region = SimpleNamespace(
            target_patch_ids=("p_1",),
            target_frontier_ids=(),
            target_region_ids=(),
            target_point_world=(0.1, 0.2, 0.3),
        )
        with_region = SimpleNamespace(
            target_patch_ids=("p_1",),
            target_frontier_ids=(),
            target_region_ids=("region_alpha",),
            target_point_world=(0.1, 0.2, 0.3),
        )
        self.assertNotEqual(
            logical_target_key(without_region), logical_target_key(with_region)
        )


class TestViewCandidateAsDict(unittest.TestCase):
    def test_new_keys_appear_only_when_filled(self) -> None:
        candidate = StubViewpointManager()._candidate(0)
        payload = candidate.as_dict()
        for key in NEW_KEYS:
            self.assertNotIn(key, payload, f"{key} leaked into the default payload")

        filled = replace(
            candidate,
            geometry_hash="geom_abc",
            logical_target_key="logical_def",
            pool_version=2,
            geometry_changed=True,
        )
        payload = filled.as_dict()
        self.assertEqual(payload["geometry_hash"], "geom_abc")
        self.assertEqual(payload["logical_target_key"], "logical_def")
        self.assertEqual(payload["pool_version"], 2)
        self.assertTrue(payload["geometry_changed"])

        hash_only = replace(candidate, geometry_hash="geom_abc", geometry_changed=False)
        self.assertIn("geometry_changed", hash_only.as_dict())
        self.assertFalse(hash_only.as_dict()["geometry_changed"])

        flag_without_hash = replace(candidate, geometry_changed=True)
        self.assertNotIn("geometry_changed", flag_without_hash.as_dict())


# --------------------------------------------------------------------------- #
# policy side: candidate regions must reach the action
# --------------------------------------------------------------------------- #


class TestPolicyRegionPropagation(_WorldCase):
    def _snapshot(self) -> dict:
        pool = _RegionStubManager().generate(evidence=self.evidence)
        return super()._snapshot(pool=pool)[3].as_dict()

    def _assert_copies_candidate_regions(self, snapshot: dict, decision) -> dict:
        rows = {str(row["candidate_id"]): row for row in _candidate_rows(snapshot)}
        candidate_id = decision.action.candidate_id
        self.assertIn(candidate_id, rows)
        chosen = rows[candidate_id]
        self.assertTrue(chosen.get("target_region_ids"), "fixture candidate lost its region")
        self.assertEqual(
            tuple(decision.action.target_region_ids),
            tuple(chosen.get("target_region_ids") or ()),
        )
        return chosen

    def test_select_view_copies_regions_on_completeness_branch(self) -> None:
        snapshot = self._snapshot()
        _force_evidence(snapshot, completeness=0.4, reliability=0.9, undone=0.0, frontier=0.0)
        decision = MockVLMPolicy().decide(snapshot)
        self.assertIs(decision.action.kind, DecisionAction.SELECT_VIEW)
        self._assert_copies_candidate_regions(snapshot, decision)
        self.assertTrue(DecisionValidator(snapshot).validate(decision).ok)

    def test_revisit_region_copies_regions(self) -> None:
        snapshot = self._snapshot()
        rows = _candidate_rows(snapshot)
        patches = _patch_rows(snapshot)
        target_patch = next(
            (
                patch
                for patch in patches
                if any(
                    str(patch.get("patch_id")) in (row.get("target_patch_ids") or ())
                    and row.get("feasible") is not False
                    for row in rows
                )
            ),
            None,
        )
        self.assertIsNotNone(target_patch, "no feasible candidate targets any snapshot patch")
        for patch in patches:
            patch["reliability_score"] = 0.9
        target_patch["reliability_score"] = 0.01
        _force_evidence(snapshot, completeness=0.9, reliability=0.3, undone=0.0, frontier=0.0)
        decision = MockVLMPolicy().decide(snapshot)
        self.assertIs(decision.action.kind, DecisionAction.REVISIT_REGION)
        self.assertEqual(decision.action.target_patch_ids, (str(target_patch["patch_id"]),))
        self._assert_copies_candidate_regions(snapshot, decision)
        self.assertTrue(DecisionValidator(snapshot).validate(decision).ok)

    def test_select_view_copies_regions_on_frontier_branch(self) -> None:
        snapshot = self._snapshot()
        _force_evidence(snapshot, completeness=0.8, reliability=0.9, undone=0.0, frontier=500.0)
        decision = MockVLMPolicy().decide(snapshot)
        self.assertIs(decision.action.kind, DecisionAction.SELECT_VIEW)
        self._assert_copies_candidate_regions(snapshot, decision)

    def test_select_view_copies_regions_on_fallthrough_branch(self) -> None:
        snapshot = self._snapshot()
        snapshot["reconstruction_evidence"] = {}
        decision = MockVLMPolicy().decide(snapshot)
        self.assertIs(decision.action.kind, DecisionAction.SELECT_VIEW)
        self._assert_copies_candidate_regions(snapshot, decision)

    def test_greedy_policy_copies_regions(self) -> None:
        snapshot = self._snapshot()
        decision = GreedySnapshotPolicy().decide(snapshot)
        self.assertIs(decision.action.kind, DecisionAction.SELECT_VIEW)
        self._assert_copies_candidate_regions(snapshot, decision)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
