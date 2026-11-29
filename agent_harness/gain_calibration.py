"""Online per-source discovery-gain calibration for the M5 scan loop.

Every candidate promises a number of new surface voxels (``predicted_*``) and
the fused map reports what the executed step actually delivered.  That promise
is not equally honest across candidate *sources* -- ``reliability_review``,
``region_probe``, ``frontier_expand``, ``direction_gap`` -- and the ratio
differs per object (on one chair 63% of picks delivered zero new surface while
the prediction promised ~95; on an aircraft only 10% did).

This module measures, online, from realised outcomes only, how much of a
source's promise survives contact with the map.  The point is to *measure*
rather than assume which candidate source actually pays off on this object: the
loop multiplies each candidate's ranking key by the source factor and pushes
sources that kept over-promising to the back of the pool.

Pure NumPy/stdlib, no I/O, no Isaac imports, deterministic.
"""

from __future__ import annotations

from typing import Any

#: A single lucky frame must not dominate the average: realised/predicted is
#: clipped to this ceiling before smoothing.
_RATIO_CEILING = 4.0

#: Lower clip for a published factor.  Measured on the chair (2026-11-28) the
#: realised/predicted ratio of a candidate source spans 0.004 to 0.2 — the old
#: 0.05 floor collapsed every bad source onto the same number, so the ledger could
#: no longer tell "10x over-promising" from "250x over-promising" and stopped
#: discriminating exactly where it mattered.  The clip now only guards against a
#: zero/degenerate ratio; demotion (not the floor) is what removes a dead source.
_DEFAULT_FLOOR = 0.001


class SourceCalibration:
    """Per-source EWMA of realised/predicted discovery gain."""

    def __init__(
        self,
        *,
        alpha: float = 0.4,
        prior: float = 0.6,
        min_samples: int = 2,
        floor: float = _DEFAULT_FLOOR,
        ceiling: float = 2.0,
        demote_below: float = 0.2,
        demote_after: int = 4,
    ) -> None:
        if not 0.0 < float(alpha) <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if float(floor) > float(ceiling):
            raise ValueError("floor must not exceed ceiling")
        if int(min_samples) < 1:
            raise ValueError("min_samples must be >= 1")
        if int(demote_after) < 1:
            raise ValueError("demote_after must be >= 1")
        self.alpha = float(alpha)
        self.prior = float(prior)
        self.min_samples = int(min_samples)
        self.floor = float(floor)
        self.ceiling = float(ceiling)
        self.demote_below = float(demote_below)
        self.demote_after = int(demote_after)
        self._ewma: dict[str, float] = {}
        self._samples: dict[str, int] = {}
        self._excluded: dict[str, int] = {}
        self._recent: dict[str, list[float]] = {}
        self._predicted_sum: dict[str, float] = {}
        self._actual_sum: dict[str, float] = {}

    def record(self, source: str, predicted: float, actual: float) -> float:
        """Fold one realised outcome in; return the source's new factor.

        A non-positive prediction cannot yield a ratio, so it is counted as
        ``excluded`` and leaves the EWMA untouched instead of inventing a
        divisor.
        """

        key = str(source)
        promised = float(predicted)
        if promised <= 0.0:
            self._excluded[key] = self._excluded.get(key, 0) + 1
            return self.factor(key)
        ratio = max(0.0, float(actual) / promised)
        ratio = min(ratio, _RATIO_CEILING)
        if key not in self._ewma:
            self._ewma[key] = self.prior
            self._samples[key] = 0
            self._recent[key] = []
            self._predicted_sum[key] = 0.0
            self._actual_sum[key] = 0.0
        self._ewma[key] = (1.0 - self.alpha) * self._ewma[key] + self.alpha * ratio
        self._samples[key] += 1
        self._predicted_sum[key] += promised
        self._actual_sum[key] += float(actual)
        recent = self._recent[key]
        recent.append(ratio)
        del recent[: -self.demote_after]
        return self.factor(key)

    def factor(self, source: str) -> float:
        """Multiplier for a source's ranking key (1.0 until ``min_samples``)."""

        key = str(source)
        samples = self._samples.get(key, 0)
        if samples < self.min_samples:
            return 1.0
        value = self._ewma.get(key, self.prior)
        return min(self.ceiling, max(self.floor, value))

    def is_demoted(self, source: str) -> bool:
        """True when the last ``demote_after`` ratios were all near zero."""

        recent = self._recent.get(str(source), ())
        if len(recent) < self.demote_after:
            return False
        return all(ratio < self.demote_below for ratio in recent[-self.demote_after :])

    def as_dict(self) -> dict[str, dict[str, float | int | bool]]:
        """JSON-ready snapshot; every number is the value the loop would use."""

        payload: dict[str, dict[str, float | int | bool]] = {}
        for key in sorted(set(self._samples) | set(self._excluded)):
            samples = int(self._samples.get(key, 0))
            payload[key] = {
                "samples": samples,
                "excluded": int(self._excluded.get(key, 0)),
                "ewma": float(self._ewma.get(key, self.prior)),
                "factor": float(self.factor(key)),
                "demoted": bool(self.is_demoted(key)),
                "predicted_sum": float(self._predicted_sum.get(key, 0.0)),
                "actual_sum": float(self._actual_sum.get(key, 0.0)),
            }
        return payload


__all__ = ["SourceCalibration"]
