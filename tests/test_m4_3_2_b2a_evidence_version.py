"""Batch 2A M2-B: evidence version is signature-driven, never call-count driven."""

from __future__ import annotations

import unittest

from agent_harness.versioning import (
    EvidenceDeps,
    EvidenceVersionTracker,
    VersioningConfig,
    dependencies_drift,
    fields_from_arrays,
)


def _fields(**overrides):
    base = {
        "observation_count_by_patch": (1, 2, 3),
        "observed_directions": "dirs-a",
        "completeness_score": 0.42,
        "boundary_fraction": 0.31,
        "sample_counts_by_patch": {"p_0_0_0": 12.0, "p_0_0_1": 3.0},
    }
    base.update(overrides)
    return base


class TestEvidenceVersion(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = EvidenceVersionTracker(VersioningConfig(enabled=True), evidence_config={"patch_size_m": 0.15})

    def test_first_derivation_starts_at_one(self) -> None:
        result = self.tracker.derive(_fields(), deps=EvidenceDeps(1, 1))
        self.assertEqual(result.version, 1)
        self.assertTrue(result.changed)
        self.assertEqual(self.tracker.entry().value, 1)

    def test_identical_fields_do_not_bump(self) -> None:
        self.tracker.derive(_fields(), deps=EvidenceDeps(1, 1))
        second = self.tracker.derive(_fields(), deps=EvidenceDeps(5, 7), frame_id="f2")
        self.assertFalse(second.changed)
        self.assertEqual(second.version, 1)
        # dependencies are still recorded (cache invalidation), but not the version
        self.assertEqual(second.cache_key[1:3], (5, 7))

    def test_each_signature_field_changes_version(self) -> None:
        self.tracker.derive(_fields(), deps=EvidenceDeps(1, 1))
        expected = 1
        for override in (
            {"observation_count_by_patch": (2, 2, 3)},
            {"observed_directions": "dirs-b"},
            {"completeness_score": 0.43},
            {"boundary_fraction": 0.30},
            {"sample_counts_by_patch": {"p_0_0_0": 11.0, "p_0_0_1": 3.0}},
        ):
            expected += 1
            result = self.tracker.derive(_fields(**override), deps=EvidenceDeps(1, 1))
            self.assertTrue(result.changed, override)
            self.assertEqual(result.version, expected, override)

    def test_config_change_bumps_config_digest_not_signature(self) -> None:
        original = self.tracker.config_digest
        changed = EvidenceVersionTracker(VersioningConfig(enabled=True), evidence_config={"patch_size_m": 0.20})
        self.assertNotEqual(original, changed.config_digest)
        # cache key differs even with identical evidence fields
        a = self.tracker.derive(_fields(), deps=EvidenceDeps(1, 1), frame_id="f")
        b = changed.derive(_fields(), deps=EvidenceDeps(1, 1), frame_id="f")
        self.assertNotEqual(a.cache_key, b.cache_key)

    def test_unrelated_config_does_not_change_digest(self) -> None:
        other = EvidenceVersionTracker(
            VersioningConfig(enabled=True),
            evidence_config={"patch_size_m": 0.15, "stale_rebuild_limit": 9},
        )
        self.assertEqual(self.tracker.config_digest, other.config_digest)

    def test_dependencies_drift(self) -> None:
        self.assertTrue(dependencies_drift(EvidenceDeps(1, 2), EvidenceDeps(1, 3)))
        self.assertTrue(dependencies_drift(EvidenceDeps(1, 2), EvidenceDeps(2, 2)))
        self.assertFalse(dependencies_drift(EvidenceDeps(1, 2), EvidenceDeps(1, 2)))
        self.assertTrue(dependencies_drift(EvidenceDeps(None, 2), EvidenceDeps(1, 2)))

    def test_unavailable_entry_has_no_value(self) -> None:
        self.tracker.derive(_fields(), deps=EvidenceDeps(1, 1))
        entry = self.tracker.entry(availability="UNAVAILABLE", note="map unavailable")
        self.assertIsNone(entry.value)
        self.assertEqual(entry.availability, "UNAVAILABLE")
        self.assertEqual(entry.semantics, "EVIDENCE_STATE_VERSION")
        self.assertEqual(entry.detection, "INCREMENTAL_EVIDENCE_DIFF")

    def test_mark_unavailable_keeps_version(self) -> None:
        self.tracker.derive(_fields(), deps=EvidenceDeps(1, 1))
        result = self.tracker.mark_unavailable("no map")
        self.assertEqual(result.version, 1)
        self.assertEqual(result.availability, "UNAVAILABLE")
        self.assertFalse(result.changed)

    def test_fields_from_arrays_bincount(self) -> None:
        import numpy as np

        fields = fields_from_arrays(
            patch_ordinals=np.array([0, 0, 1, -1], dtype=np.int32),
            observation_counts=np.array([2, 3, 4, 9], dtype=np.int32),
            directions_digest="d",
            completeness_score=0.5,
            boundary_fraction=0.25,
            sample_counts_by_patch={"p1": 4},
        )
        self.assertEqual(fields["observation_count_by_patch"], (5, 4))
        self.assertEqual(fields["completeness_score"], 0.5)
        self.assertEqual(fields["sample_counts_by_patch"], {"p1": 4.0})

    def test_fields_from_arrays_tolerates_missing_inputs(self) -> None:
        fields = fields_from_arrays(
            patch_ordinals=None,
            observation_counts=None,
            directions_digest=None,
            completeness_score=None,
            boundary_fraction=None,
            sample_counts_by_patch=None,
        )
        self.assertIsNone(fields["observation_count_by_patch"])
        self.assertIsNone(fields["completeness_score"])


if __name__ == "__main__":
    unittest.main()
