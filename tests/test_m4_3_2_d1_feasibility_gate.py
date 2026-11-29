"""M4-3.2 D1 / P0-4: the validator must refuse *unverified* feasibility.

``feasible=None`` means "not checked" (the feasibility budget ran out), never
"feasible".  Before D1 the validator only rejected ``feasible is False``, so a
null candidate could be executed as if it had been verified.  These tests pin
the strict gate:

* ``feasible is True``  -> pass
* ``feasible is False`` -> ``candidate_infeasible`` (reason preserved)
* ``feasible is None``  -> ``feasibility_not_checked``
* REVISIT_REGION without candidate_id: one ``True`` in the patch pool passes,
  an all-``False`` pool keeps ``no_feasible_candidate_for_revisit``, and a pool
  with no ``True`` but at least one ``None`` yields ``feasibility_not_checked``.
* ``strict=False`` still runs this check; only ``require_feasible=False``
  (historical compatibility switch) skips it entirely.
"""

from __future__ import annotations

import unittest

from agent_harness.decisions import DecisionValidator, make_decision

_NOT_CHECKED = "feasibility_not_checked"


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _snapshot(candidates, *, patches=("p1",), failed_ids=()):
    return {
        "metadata": {"snapshot_id": "snap_d1", "map_version": 3, "evidence_version": 5},
        "candidate_views": {
            "candidate_list": [dict(c) for c in candidates],
            "candidate_count": len(candidates),
        },
        "agent_history": {
            "failed_candidates": [{"candidate_id": cid, "reason": "x"} for cid in failed_ids]
        },
        "reconstruction_evidence": {"evidence_index": {}},
        "task_state": {},
        "target_map": {"patches": [{"patch_id": patch} for patch in patches]},
    }


def _candidate(candidate_id="c1", feasible=True, *, patch_ids=("p1",), reason=None,
               with_feasible_key=True):
    candidate = {"candidate_id": candidate_id, "target_patch_ids": list(patch_ids)}
    if with_feasible_key:
        candidate["feasible"] = feasible
    if reason is not None:
        candidate["feasibility_reason"] = reason
    return candidate


def _select(snapshot, candidate_id="c1"):
    return make_decision(
        decision_id="decision_select",
        snapshot=snapshot,
        action={"kind": "select_view", "candidate_id": candidate_id},
        reason="unit test",
        agent_name="unit",
    )


def _revisit(snapshot, *, candidate_id=None, patch_ids=("p1",)):
    action = {"kind": "revisit_region", "target_patch_ids": list(patch_ids)}
    if candidate_id is not None:
        action["candidate_id"] = candidate_id
    return make_decision(
        decision_id="decision_revisit",
        snapshot=snapshot,
        action=action,
        reason="unit test",
        agent_name="unit",
    )


def _codes(result):
    return {issue.code for issue in result.issues}


def _region_candidate(candidate_id="c1", feasible=True, *, region_ids=("r1",)):
    return {
        "candidate_id": candidate_id,
        "target_patch_ids": [],
        "target_region_ids": list(region_ids),
        "feasible": feasible,
    }


def _revisit_region(snapshot, *, region_ids=("r1",), candidate_id=None):
    action = {"kind": "revisit_region", "target_region_ids": list(region_ids)}
    if candidate_id is not None:
        action["candidate_id"] = candidate_id
    return make_decision(
        decision_id="decision_revisit_region",
        snapshot=snapshot,
        action=action,
        reason="unit test",
        agent_name="unit",
    )


def _issue(result, code):
    return next((issue for issue in result.issues if issue.code == code), None)


# --------------------------------------------------------------------------- #
# SELECT_VIEW with an explicit candidate_id
# --------------------------------------------------------------------------- #
class TestSelectViewFeasibilityGate(unittest.TestCase):
    def test_feasible_true_passes(self) -> None:
        snapshot = _snapshot([_candidate("c1", True)])
        result = DecisionValidator(snapshot).validate(_select(snapshot))
        self.assertTrue(result.ok, result.issues)
        self.assertNotIn(_NOT_CHECKED, _codes(result))

    def test_feasible_false_is_candidate_infeasible(self) -> None:
        snapshot = _snapshot([_candidate("c1", False, reason="no_ik_solution")])
        result = DecisionValidator(snapshot).validate(_select(snapshot))
        self.assertFalse(result.ok)
        issue = _issue(result, "candidate_infeasible")
        self.assertIsNotNone(issue, _codes(result))
        self.assertIn("no_ik_solution", issue.message)

    def test_feasible_none_is_feasibility_not_checked(self) -> None:
        snapshot = _snapshot([_candidate("c1", None)])
        result = DecisionValidator(snapshot).validate(_select(snapshot))
        self.assertFalse(result.ok)
        issue = _issue(result, _NOT_CHECKED)
        self.assertIsNotNone(issue, _codes(result))
        self.assertEqual(issue.message, "candidate 'c1' has no verified feasibility result")

    def test_missing_feasible_key_is_not_checked(self) -> None:
        snapshot = _snapshot([_candidate("c1", with_feasible_key=False)])
        result = DecisionValidator(snapshot).validate(_select(snapshot))
        self.assertFalse(result.ok)
        self.assertIn(_NOT_CHECKED, _codes(result))

    def test_nested_motion_feasibility_true_does_not_bypass(self) -> None:
        # A nested claim must not stand in for the top-level verified flag.
        candidate = _candidate("c1", None)
        candidate["motion_feasibility"] = {"feasible": True, "reason": "ok"}
        snapshot = _snapshot([candidate])
        result = DecisionValidator(snapshot).validate(_select(snapshot))
        self.assertFalse(result.ok)
        self.assertIn(_NOT_CHECKED, _codes(result))


# --------------------------------------------------------------------------- #
# REVISIT_REGION with an explicit candidate_id
# --------------------------------------------------------------------------- #
class TestRevisitWithCandidateId(unittest.TestCase):
    def test_feasible_true_passes(self) -> None:
        snapshot = _snapshot([_candidate("c1", True)])
        result = DecisionValidator(snapshot).validate(_revisit(snapshot, candidate_id="c1"))
        self.assertTrue(result.ok, result.issues)

    def test_feasible_false_is_candidate_infeasible(self) -> None:
        snapshot = _snapshot([_candidate("c1", False, reason="clearance")])
        result = DecisionValidator(snapshot).validate(_revisit(snapshot, candidate_id="c1"))
        self.assertFalse(result.ok)
        issue = _issue(result, "candidate_infeasible")
        self.assertIsNotNone(issue, _codes(result))
        self.assertIn("clearance", issue.message)

    def test_feasible_none_is_feasibility_not_checked(self) -> None:
        snapshot = _snapshot([_candidate("c1", None)])
        result = DecisionValidator(snapshot).validate(_revisit(snapshot, candidate_id="c1"))
        self.assertFalse(result.ok)
        self.assertIn(_NOT_CHECKED, _codes(result))


# --------------------------------------------------------------------------- #
# REVISIT_REGION resolved through the target_patch_ids pool
# --------------------------------------------------------------------------- #
class TestRevisitPatchPool(unittest.TestCase):
    def test_pool_with_true_and_none_passes(self) -> None:
        snapshot = _snapshot(
            [_candidate("c1", None), _candidate("c2", True), _candidate("c3", False)]
        )
        result = DecisionValidator(snapshot).validate(_revisit(snapshot))
        self.assertTrue(result.ok, result.issues)

    def test_pool_all_none_is_feasibility_not_checked(self) -> None:
        snapshot = _snapshot([_candidate("c1", None), _candidate("c2", None)])
        result = DecisionValidator(snapshot).validate(_revisit(snapshot))
        self.assertFalse(result.ok)
        issue = _issue(result, _NOT_CHECKED)
        self.assertIsNotNone(issue, _codes(result))
        self.assertEqual(
            issue.message,
            "no candidate for the target patches or regions has a verified feasibility result",
        )

    def test_pool_all_false_keeps_no_feasible_candidate_for_revisit(self) -> None:
        snapshot = _snapshot([_candidate("c1", False), _candidate("c2", False)])
        result = DecisionValidator(snapshot).validate(_revisit(snapshot))
        self.assertFalse(result.ok)
        self.assertIn("no_feasible_candidate_for_revisit", _codes(result))
        self.assertNotIn(_NOT_CHECKED, _codes(result))

    def test_empty_pool_keeps_no_candidate_for_revisit(self) -> None:
        snapshot = _snapshot([_candidate("c1", True, patch_ids=("p2",))], patches=("p1", "p2"))
        result = DecisionValidator(snapshot).validate(_revisit(snapshot))
        self.assertFalse(result.ok)
        self.assertIn("no_candidate_for_revisit", _codes(result))
        self.assertNotIn(_NOT_CHECKED, _codes(result))

    def test_unknown_explicit_candidate_keeps_existing_behaviour(self) -> None:
        # Known residual gap (P0-2 owns candidate identity): REVISIT with an id
        # absent from the pool must not sprout a *new* code here.
        snapshot = _snapshot([_candidate("c1", True)])
        result = DecisionValidator(snapshot).validate(
            _revisit(snapshot, candidate_id="c_missing")
        )
        self.assertNotIn(_NOT_CHECKED, _codes(result))
        self.assertNotIn("unknown_candidate", _codes(result))


# --------------------------------------------------------------------------- #
# REVISIT_REGION resolved through the target_region_ids pool
# --------------------------------------------------------------------------- #
class TestRevisitRegionPool(unittest.TestCase):
    def test_region_only_feasible_candidate_passes(self) -> None:
        snapshot = _snapshot([_region_candidate("c1", True)])
        snapshot["metadata"]["region_index"] = [{"region_id": "r1"}]
        result = DecisionValidator(snapshot).validate(_revisit_region(snapshot))
        self.assertTrue(result.ok, result.issues)

    def test_region_only_all_false_rejected(self) -> None:
        snapshot = _snapshot([_region_candidate("c1", False)])
        result = DecisionValidator(snapshot).validate(_revisit_region(snapshot))
        self.assertFalse(result.ok)
        self.assertIn("no_feasible_candidate_for_revisit", _codes(result))

    def test_region_only_all_none_is_feasibility_not_checked(self) -> None:
        snapshot = _snapshot([_region_candidate("c1", None)])
        result = DecisionValidator(snapshot).validate(_revisit_region(snapshot))
        self.assertFalse(result.ok)
        self.assertIn(_NOT_CHECKED, _codes(result))

    def test_region_only_without_pool_is_no_candidate(self) -> None:
        snapshot = _snapshot([_region_candidate("c1", True, region_ids=("r2",))])
        result = DecisionValidator(snapshot).validate(_revisit_region(snapshot))
        self.assertFalse(result.ok)
        self.assertIn("no_candidate_for_revisit", _codes(result))

    def test_invented_region_id_is_rejected(self) -> None:
        snapshot = _snapshot([_region_candidate("c1", True)])
        snapshot["metadata"]["region_index"] = [{"region_id": "r1"}]
        result = DecisionValidator(snapshot).validate(
            _revisit_region(snapshot, region_ids=("r_invented",))
        )
        self.assertFalse(result.ok)
        self.assertIn("unknown_region", _codes(result))


# --------------------------------------------------------------------------- #
# opt-outs: strict must not help; require_feasible must fully skip
# --------------------------------------------------------------------------- #
class TestOptOuts(unittest.TestCase):
    def test_strict_false_still_rejects_unchecked_candidate(self) -> None:
        snapshot = _snapshot([_candidate("c1", None)])
        result = DecisionValidator(snapshot, strict=False).validate(_select(snapshot))
        self.assertFalse(result.ok)
        self.assertIn(_NOT_CHECKED, _codes(result))

    def test_require_feasible_false_allows_unchecked_candidate(self) -> None:
        # Historical compatibility: the whole check is skipped, unchanged.
        snapshot = _snapshot([_candidate("c1", None)])
        validator = DecisionValidator(snapshot, require_feasible=False)
        self.assertTrue(validator.validate(_select(snapshot)).ok)
        self.assertTrue(validator.validate(_revisit(snapshot)).ok)

    def test_require_feasible_false_still_allows_infeasible_candidate(self) -> None:
        snapshot = _snapshot([_candidate("c1", False, reason="rejected")])
        result = DecisionValidator(snapshot, require_feasible=False).validate(
            _select(snapshot)
        )
        self.assertTrue(result.ok, result.issues)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
