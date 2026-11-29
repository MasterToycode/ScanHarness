"""Regression tests for the two stop-gate defects found on 2026-11-29.

Both were measured on the live aircraft_full episode
``runs/m5_v2/m5_H_deepseek_aircraft_full_p0_smoke2_20261129_200508``, where the
gate stayed ``INCOMPLETE`` for 58 decisions while 95.8 % of the GT surface was
already covered:

* ``high_value_unobserved_count`` counted cells no camera pose can reach (the
  wing-root shadows), so it never fell to its threshold;
* ``best_gain_above_max`` compared a *raw* predicted gain (236-247 voxels)
  against a 40-voxel threshold although the same run had already measured the
  source's calibration factor at 0.035.

Neither test touches the thresholds: reachability and calibration are facts
about the evidence, not knobs.
"""

from __future__ import annotations

import unittest
from typing import Any

from agent_harness.completion_gate_v2 import _candidate_stats
from agent_harness.generic_spatial import (
    EVIDENCE_HYPOTHESIS,
    STATUS_COARSE_OBSERVED,
    STATUS_UNOBSERVED,
    DirectionalViewRegion,
    GenericRegion,
    _high_value_unobserved,
)


def _region(index: int, *, confidence: float = 0.9, observed: float = 0.0) -> GenericRegion:
    return GenericRegion(
        region_id=f"obj_abc_l1_{index}_0_0",
        level=1,
        cell=(index, 0, 0),
        parent_region_id=None,
        bounds_lo=(float(index), 0.0, 0.0),
        bounds_hi=(float(index) + 0.1, 0.1, 0.1),
        center=(float(index) + 0.05, 0.05, 0.05),
        status=STATUS_UNOBSERVED if observed == 0.0 else STATUS_COARSE_OBSERVED,
        observed_surface_count=0 if observed == 0.0 else 4,
        observed_fraction=observed,
        fine_support_ratio=0.0,
        structural_hypothesis="thin_wall",
        hypothesis_confidence=confidence,
        evidence_source=EVIDENCE_HYPOTHESIS,
    )


def _view(index: int, targets: tuple[str, ...], *, feasible: bool) -> DirectionalViewRegion:
    return DirectionalViewRegion(
        direction_id=f"dir_{index:02d}",
        direction_vector=(0.0, 0.0, 1.0),
        target_region_ids=targets,
        feasible=feasible,
    )


class UnreachableCellsTests(unittest.TestCase):
    """A blind spot is a robot limitation, not unfinished work."""

    def test_cell_only_an_infeasible_view_can_see_does_not_count(self) -> None:
        rows = (_region(0), _region(1))
        views = (
            _view(0, ("obj_abc_l1_0_0_0",), feasible=True),
            # dir_01 targets region 1 but the motion layer rejected it.
            _view(1, ("obj_abc_l1_1_0_0",), feasible=False),
        )
        self.assertEqual(_high_value_unobserved(rows, views), 1)

    def test_no_feasible_view_falls_back_to_the_conservative_count(self) -> None:
        rows = (_region(0), _region(1))
        views = (
            _view(0, ("obj_abc_l1_0_0_0",), feasible=False),
            _view(1, ("obj_abc_l1_1_0_0",), feasible=False),
        )
        # With no reachability evidence the gate must not be able to declare
        # success, so every high-value cell counts.
        self.assertEqual(_high_value_unobserved(rows, views), 2)

    def test_low_confidence_cells_stay_explorable_but_do_not_block(self) -> None:
        rows = (_region(0, confidence=0.3),)
        views = (_view(0, ("obj_abc_l1_0_0_0",), feasible=True),)
        self.assertEqual(_high_value_unobserved(rows, views), 0)

    def test_observed_cells_never_count(self) -> None:
        rows = (_region(0, observed=0.4),)
        views = (_view(0, ("obj_abc_l1_0_0_0",), feasible=True),)
        self.assertEqual(_high_value_unobserved(rows, views), 0)


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "candidate_id": "gc_x",
        "feasible": True,
        "predicted_surface_gain": 236,
        "expected_information_gain": {"surface_voxels": 236},
    }
    row.update(overrides)
    return row


class CalibratedGainTests(unittest.TestCase):
    """Saturation must be judged on the gain the source has actually earned."""

    def _stats(self, rows: list[dict[str, Any]]) -> tuple[float | None, float | None]:
        return _candidate_stats({"candidate_views": {"candidate_list": rows}})

    def test_raw_promise_is_scaled_by_the_row_factor(self) -> None:
        feasible, best = self._stats([_row(calibration_factor=0.035)])
        self.assertEqual(feasible, 1.0)
        self.assertAlmostEqual(best, 236 * 0.035, places=6)

    def test_factor_inside_metadata_is_honoured_too(self) -> None:
        _, best = self._stats([_row(metadata={"calibration_factor": 0.035})])
        self.assertAlmostEqual(best, 236 * 0.035, places=6)

    def test_row_factor_wins_over_metadata(self) -> None:
        _, best = self._stats(
            [_row(calibration_factor=0.5, metadata={"calibration_factor": 0.035})]
        )
        self.assertAlmostEqual(best, 118.0, places=6)

    def test_without_a_factor_the_old_behaviour_is_unchanged(self) -> None:
        _, best = self._stats([_row()])
        self.assertEqual(best, 236.0)

    def test_infeasible_rows_are_not_counted(self) -> None:
        _, best = self._stats(
            [_row(feasible=False, predicted_surface_gain=999, calibration_factor=1.0)]
        )
        self.assertIsNone(best)

    def test_falls_back_to_expected_information_gain(self) -> None:
        row = {
            "candidate_id": "gc_y",
            "feasible": True,
            "expected_information_gain": {"surface_voxels": 40},
            "calibration_factor": 0.25,
        }
        _, best = self._stats([row])
        self.assertAlmostEqual(best, 10.0, places=6)


if __name__ == "__main__":  # pragma: no cover - manual runs only
    unittest.main()

