"""Batch 2A M2-D: stale-decision guard (FRESH / STALE / UNKNOWN, fail-closed)."""

from __future__ import annotations

import unittest

from agent_harness.versioning import (
    DecisionBasis,
    StaleDecisionGuard,
    VersioningConfig,
    basis_from_snapshot,
    build_vector,
)


def _vector(**overrides):
    values = {
        "map_version": 3,
        "map_content_version": 2,
        "env_version": 4,
        "env_content_version": 1,
        "state_version": 5,
        "evidence_version": 2,
        "candidate_pool_version": 1,
    }
    values.update({key: overrides.pop(key) for key in list(overrides) if key in values})
    return build_vector(**values)


def _basis(snapshot_id: str = "snap_s0003_map0002_c0002_p0001_r0001", vector=None, fingerprint: str = "abc") -> DecisionBasis:
    return DecisionBasis(
        snapshot_id=snapshot_id,
        versions=_vector() if vector is None else vector,
        state_fingerprint=fingerprint,
    )


class TestStaleGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = StaleDecisionGuard(VersioningConfig(enabled=True, stale_rebuild_limit=2))

    def _check(self, basis, current_id=None, vector=None, fingerprint="abc", rebuild_count=0):
        return self.guard.check(
            basis=basis,
            current_snapshot_id=current_id or basis.snapshot_id,
            live_versions=_vector() if vector is None else vector,
            live_state_fingerprint=fingerprint,
            decision_step=7,
            rebuild_count=rebuild_count,
        )

    def test_fresh_when_everything_matches(self) -> None:
        report = self._check(_basis())
        self.assertEqual(report.status, "FRESH")
        self.assertEqual(report.action, "EXECUTE")
        self.assertEqual(report.codes, ())
        self.assertEqual(report.checked_at_step, 7)
        self.assertEqual(set(report.compared), {
            "map_content_version",
            "env_content_version",
            "state_version",
            "evidence_version",
            "candidate_pool_version",
        })

    def test_stale_map_requests_rebuild(self) -> None:
        report = self._check(_basis(), vector=_vector(map_content_version=9))
        self.assertEqual(report.status, "STALE")
        self.assertIn("stale_map", report.codes)
        self.assertEqual(report.action, "REBUILD")

    def test_rebuild_limit_turns_into_stop_uncertain(self) -> None:
        report = self._check(_basis(), vector=_vector(map_content_version=9), rebuild_count=2)
        self.assertEqual(report.action, "STOP_UNCERTAIN")

    def test_each_version_has_its_code(self) -> None:
        cases = {
            "map_content_version": "stale_map",
            "env_content_version": "stale_environment",
            "state_version": "stale_robot_state",
            "evidence_version": "stale_evidence",
            "candidate_pool_version": "stale_candidate_pool",
        }
        for name, code in cases.items():
            report = self._check(_basis(), vector=_vector(**{name: 99}))
            self.assertIn(code, report.codes, name)

    def test_snapshot_id_mismatch(self) -> None:
        report = self._check(_basis(), current_id="snap_other")
        self.assertIn("stale_snapshot", report.codes)
        self.assertEqual(report.action, "REBUILD")

    def test_state_fingerprint_mismatch(self) -> None:
        report = self._check(_basis(), fingerprint="def")
        self.assertIn("stale_robot_state", report.codes)

    def test_missing_version_is_unknown_and_never_executes(self) -> None:
        report = self._check(_basis(), vector=_vector(map_content_version=None))
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(report.action, "STOP_UNCERTAIN")
        self.assertIn("stale_state_unknown", report.codes)

    def test_missing_fingerprint_is_unknown(self) -> None:
        report = self._check(_basis(fingerprint=None))
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(report.action, "STOP_UNCERTAIN")

    def test_empty_snapshot_id_is_unknown(self) -> None:
        report = self._check(_basis(snapshot_id=""))
        self.assertEqual(report.status, "UNKNOWN")

    def test_basis_from_snapshot_roundtrip(self) -> None:
        vector = _vector()
        snapshot = {
            "snapshot_id": "snap_s0003_map0002_c0002_p0001_r0001",
            "versions": vector.as_contract(),
            "state_fingerprint": {"digest": "abc"},
        }
        basis = basis_from_snapshot(snapshot)
        self.assertIsNotNone(basis)
        assert basis is not None
        self.assertEqual(basis.snapshot_id, snapshot["snapshot_id"])
        self.assertEqual(basis.state_fingerprint, "abc")
        self.assertEqual(basis.versions.values(), vector.values())
        self.assertEqual(self._check(basis).status, "FRESH")

    def test_basis_from_incomplete_snapshot_is_none(self) -> None:
        self.assertIsNone(basis_from_snapshot({"versions": {}}))
        self.assertIsNone(basis_from_snapshot({}))

    def test_entry(self) -> None:
        report = self._check(_basis(), vector=_vector(map_content_version=9))
        entry = self.guard.entry(report)
        self.assertEqual(entry["status"], "STALE")
        self.assertEqual(entry["action"], "REBUILD")
        self.assertEqual(entry["compared"]["map_content_version"], [2, 9])


if __name__ == "__main__":
    unittest.main()
