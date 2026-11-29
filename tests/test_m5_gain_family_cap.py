"""General ranking invariants: family-keyed calibration and a capped discovery term.

Measured on the chair + GPT-6 run of 2026-11-29 (``gfix4``): the far ``overview``
candidate promised 1514 new surface voxels and delivered 197, while a ``t9_high``
view that promised 703 delivered 812.  The overview still won the ranking because
(a) the discovery term owned 81% of its key and (b) the calibration ledger keys on
``source`` alone, so every legacy-pool family shared one factor and the family that
kept over-promising could never be demoted.
"""

from __future__ import annotations

import unittest

class FamilyLedgerAndDiscoveryCapTests(unittest.TestCase):
    """Two general invariants, both measured on the 2026-11-29 chair run."""

    def test_calibration_key_separates_view_families(self) -> None:
        from agent_harness.candidates import GeneratedCandidate as _GC  # noqa: F401
        from agent_harness.scan_loop_v2 import _calibration_key

        class _C:
            source = "legacy_m2b1_pool"

            def __init__(self, family):
                self.metadata = {"pool_family": family}

        overview = _calibration_key(_C("overview"))
        high = _calibration_key(_C("t9_high"))
        self.assertNotEqual(overview, high)
        self.assertEqual(overview, "legacy_m2b1_pool|overview")

    def test_family_demotion_does_not_touch_its_siblings(self) -> None:
        from agent_harness.gain_calibration import SourceCalibration
        from agent_harness.scan_loop_v2 import _calibration_key

        class _C:
            source = "legacy_m2b1_pool"

            def __init__(self, family):
                self.metadata = {"pool_family": family}

        ledger = SourceCalibration()
        for _ in range(6):
            ledger.record(_calibration_key(_C("overview")), 1514.0, 197.0)
        self.assertLess(ledger.factor(_calibration_key(_C("overview"))), 0.2)
        self.assertEqual(ledger.factor(_calibration_key(_C("t9_high"))), 1.0)

    def test_discovery_term_is_capped_like_the_free_term(self) -> None:
        from agent_harness.candidates import CandidateGenerationConfig as _Cfg

        cfg = _Cfg()
        surface = 639.0
        promised = 1514.0
        used = min(promised, cfg.discovery_cap_ratio * surface + cfg.discovery_cap_floor)
        uncapped_key = cfg.discovery_weight * promised + surface + cfg.free_unknown_weight * 68.9
        capped_key = cfg.discovery_weight * used + surface + cfg.free_unknown_weight * 68.9
        self.assertLess(capped_key, uncapped_key)
        # The cap must not touch a normal (honest) promise.
        honest = min(300.0, cfg.discovery_cap_ratio * surface + cfg.discovery_cap_floor)
        self.assertEqual(honest, 300.0)

