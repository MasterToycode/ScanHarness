"""Adaptive fine-region allocation for the M4-2.2C multi-resolution map.

What the score is
-----------------
A candidate coarse region is ranked by three inputs, each mapped to ``[0, 1]``:

===============  =======  ====================================================
term             weight   meaning
===============  =======  ====================================================
complexity       0.45     caller-supplied geometric complexity prior (curvature
                           / normal variance / local residual).  ``None`` means
                           "not measured", contributes 0 and says so in the
                           reason string instead of being invented.
boundary         0.35     fraction of the region's in-grid 6-neighbours that
                           are ``FREE`` (a true surface silhouette); a caller
                           override wins.
unknown          0.20     fraction of in-grid 6-neighbours that are ``UNKNOWN``
                           (the observed/mapped frontier).
===============  =======  ====================================================

Why reliability is **not** a ranking input
------------------------------------------
The M4-2.2B shadow replay measured Spearman ``rho = -0.18`` between the
reliability score and the offline GT surface error (``n`` ~ hundreds of patch
observations): the sign is barely informative and the magnitude is near noise,
so using it to spend fine-resolution budget would be worse than the geometric
terms above.  ``allocate_fine_regions(..., reliability=...)`` therefore accepts
a reliability object/snapshot for *annotation only*: it never changes a score,
and every emitted reason says ``reliability_annotation_only`` when present.

Everything here is pure Python + stdlib; the map supplies numbers, this module
decides order and emits frozen allocation records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import (
    ALLOCATION_COARSE_ONLY,
    ALLOCATION_FINE,
    ALLOCATION_NONE,
    RegionAllocation,
    WorldBounds,
    _normalise_bounds,
)

COMPLEXITY_WEIGHT = 0.45
BOUNDARY_WEIGHT = 0.35
UNKNOWN_WEIGHT = 0.20
RELIABILITY_WEIGHT = 0.0

DEFAULT_WEIGHTS = (COMPLEXITY_WEIGHT, BOUNDARY_WEIGHT, UNKNOWN_WEIGHT)

#: Recorded so a reader of the reason string does not have to hunt docs.
RELIABILITY_EVIDENCE = (
    "M4-2.2B shadow replay: Spearman(reliability score, GT surface error)"
    " = -0.18; annotation only"
)


def _unit(value: float | None) -> float | None:
    """Clamp a supplied prior into ``[0, 1]``; non-finite means unavailable."""
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return min(1.0, max(0.0, number))


def _check_weights(weights: Sequence[float]) -> tuple[float, float, float]:
    values = tuple(float(value) for value in weights)
    if len(values) != 3:
        raise ValueError("weights must contain exactly three values")
    if not all(math.isfinite(value) and value >= 0.0 for value in values):
        raise ValueError("weights must be finite and >= 0")
    return values  # type: ignore[return-value]


@dataclass(frozen=True)
class RegionScore:
    """Scored candidate; the ordering record :func:`rank_region_scores` emits."""

    key: tuple[int, int, int]
    bounds_world_m: WorldBounds
    has_surface: bool
    complexity: float | None
    boundary_fraction: float | None
    unknown_fraction: float
    score: float
    reason: str = ""
    patch_id: str | None = None

    def __post_init__(self) -> None:
        if len(self.key) != 3:
            raise ValueError("key must be a (ix, iy, iz) triple")
        object.__setattr__(
            self, "key", tuple(int(value) for value in self.key)  # type: ignore[arg-type]
        )
        object.__setattr__(self, "bounds_world_m", _normalise_bounds(self.bounds_world_m))
        if not math.isfinite(float(self.score)):
            raise ValueError("score must be finite")

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": [int(value) for value in self.key],
            "bounds_world_m": [
                [float(value) for value in self.bounds_world_m[0]],
                [float(value) for value in self.bounds_world_m[1]],
            ],
            "has_surface": bool(self.has_surface),
            "complexity": self.complexity,
            "boundary_fraction": self.boundary_fraction,
            "unknown_fraction": float(self.unknown_fraction),
            "score": float(self.score),
            "reason": self.reason,
            "patch_id": self.patch_id,
        }


def score_region(
    key: Sequence[int],
    *,
    bounds_world_m: WorldBounds,
    has_surface: bool = True,
    complexity: float | None = None,
    boundary_fraction: float | None = None,
    unknown_fraction: float = 0.0,
    patch_id: str | None = None,
    reliability: Any = None,
    weights: Sequence[float] = DEFAULT_WEIGHTS,
) -> RegionScore:
    """Score one candidate; deterministic and free of hidden state."""
    key_tuple = tuple(int(value) for value in key)
    if len(key_tuple) != 3:
        raise ValueError("key must be a (ix, iy, iz) triple")
    weight_values = _check_weights(weights)

    complexity_unit = _unit(complexity)
    boundary_unit = _unit(boundary_fraction)
    unknown_unit = _unit(unknown_fraction)
    unknown_value = 0.0 if unknown_unit is None else unknown_unit

    if has_surface:
        score = (
            weight_values[0] * (0.0 if complexity_unit is None else complexity_unit)
            + weight_values[1] * (0.0 if boundary_unit is None else boundary_unit)
            + weight_values[2] * unknown_value
        )
    else:
        score = 0.0

    reasons: list[str] = ["surface" if has_surface else "not_surface"]
    if complexity_unit is None:
        reasons.append("complexity_unavailable")
    if boundary_unit is None:
        reasons.append("boundary_unavailable")
    if reliability is not None:
        reasons.append("reliability_annotation_only")
    return RegionScore(
        key=key_tuple,  # type: ignore[arg-type]
        bounds_world_m=bounds_world_m,
        has_surface=bool(has_surface),
        complexity=complexity_unit,
        boundary_fraction=boundary_unit,
        unknown_fraction=unknown_value,
        score=float(score),
        reason="; ".join(reasons),
        patch_id=None if patch_id is None else str(patch_id),
    )


def rank_region_scores(
    scores: Sequence[RegionScore], *, limit: int
) -> tuple[RegionAllocation, ...]:
    """Turn scores into ``RegionAllocation`` records.

    ``limit`` is the number of regions that may be kept at fine resolution
    (``max_fine_patches``); surface candidates beyond it are ``coarse_only`` and
    non-surface candidates are ``none``.  Ties break by ascending region key so
    the output is reproducible across runs.  Output is sorted by key.
    """
    limit_value = int(limit)
    if limit_value < 0:
        raise ValueError("limit must be >= 0")
    ordered = tuple(sorted(scores, key=lambda item: item.key))
    ranked = sorted(
        (item for item in ordered if item.has_surface),
        key=lambda item: (-item.score, item.key),
    )
    selected = {item.key for item in ranked[:limit_value]}
    rank_of = {item.key: rank for rank, item in enumerate(ranked)}

    allocations: list[RegionAllocation] = []
    for item in ordered:
        if not item.has_surface:
            allocations.append(
                RegionAllocation(
                    ix=item.key[0],
                    iy=item.key[1],
                    iz=item.key[2],
                    bounds_world_m=item.bounds_world_m,
                    allocation=ALLOCATION_NONE,
                    score=0.0,
                    reason=f"{item.reason}; allocation=none",
                    components={
                        "complexity": 0.0 if item.complexity is None else item.complexity,
                        "boundary": (
                            0.0
                            if item.boundary_fraction is None
                            else item.boundary_fraction
                        ),
                        "unknown": item.unknown_fraction,
                    },
                    patch_id=item.patch_id,
                )
            )
            continue
        selected_here = item.key in selected
        rank = rank_of[item.key]
        decision = ALLOCATION_FINE if selected_here else ALLOCATION_COARSE_ONLY
        if selected_here:
            rank_text = f"selected rank={rank + 1}/{limit_value}"
        else:
            rank_text = f"rank={rank + 1} > limit={limit_value}"
        allocation = RegionAllocation(
            ix=item.key[0],
            iy=item.key[1],
            iz=item.key[2],
            bounds_world_m=item.bounds_world_m,
            allocation=decision,
            score=item.score,
            reason=(
                f"{rank_text}; score={item.score:.4f}; {item.reason}"
            ),
            components={
                "complexity": 0.0 if item.complexity is None else item.complexity,
                "boundary": (
                    0.0 if item.boundary_fraction is None else item.boundary_fraction
                ),
                "unknown": item.unknown_fraction,
            },
            patch_id=item.patch_id,
        )
        allocations.append(allocation)
    return tuple(allocations)


__all__ = [
    "COMPLEXITY_WEIGHT",
    "BOUNDARY_WEIGHT",
    "UNKNOWN_WEIGHT",
    "RELIABILITY_WEIGHT",
    "DEFAULT_WEIGHTS",
    "RELIABILITY_EVIDENCE",
    "RegionScore",
    "score_region",
    "rank_region_scores",
]
