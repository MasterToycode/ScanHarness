"""S=3 asset invariants (no Isaac runtime required)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
S3_JSON = ROOT / "assets" / "aircraft_fuselage_s3_validation.json"
S3_GT_JSON = ROOT / "assets" / "aircraft_fuselage_s3_gt.json"


class S3AssetTests(unittest.TestCase):
    def test_s3_asset_is_three_times_s1(self) -> None:
        report = json.loads(S3_JSON.read_text(encoding="utf-8"))
        self.assertEqual(report["scale"], 3.0)
        self.assertTrue(report["bottom_on_ground"])
        self.assertTrue(all(error < 1e-6 for error in report["relative_extent_error"]))
        expected = report["expected_extent_m"]
        actual = report["s3_extent_m"]
        for a, e in zip(actual, expected):
            self.assertAlmostEqual(a, e, places=6)

    def test_s3_gt_matches_asset(self) -> None:
        assets = json.loads(S3_JSON.read_text(encoding="utf-8"))
        gt = json.loads(S3_GT_JSON.read_text(encoding="utf-8"))
        for a, b in zip(assets["s3_extent_m"], gt["extent_m"]):
            self.assertAlmostEqual(a, b, places=4)
        self.assertAlmostEqual(gt["bbox_min_m"][2], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
