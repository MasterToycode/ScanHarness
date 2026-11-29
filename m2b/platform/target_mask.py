"""Target mask contracts with explicit provenance."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class TargetMaskSource(str, Enum):
    ORACLE_SEMANTIC = "oracle_semantic"
    PERCEPTION = "perception"
    FUTURE_REAL = "future_real"


@dataclass(frozen=True)
class TargetMaskResult:
    mask: np.ndarray  # bool (H, W), True = target
    source: TargetMaskSource
    source_detail: str = ""
    class_map: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.mask.ndim != 2:
            raise ValueError("mask must be (H, W)")
        if self.mask.dtype != np.bool_:
            raise ValueError("mask must be bool")
        if not isinstance(self.source, TargetMaskSource):
            raise TypeError("source must be TargetMaskSource")


class TargetMaskProvider:
    """Protocol-like base class; implementations must tag provenance."""

    source: TargetMaskSource

    def get_mask(self, sensor) -> TargetMaskResult:
        raise NotImplementedError


class OracleSemanticMaskProvider(TargetMaskProvider):
    """Debug-only provider backed by Isaac semantic segmentation.

    This is privileged simulation information.  A future VLM policy must not
    receive it unless explicitly configured as an oracle experiment.
    """

    source = TargetMaskSource.ORACLE_SEMANTIC

    def get_mask(self, sensor) -> TargetMaskResult:
        labels = getattr(sensor, "semantic_labels", None)
        if labels is None:
            raise RuntimeError("sensor has no semantic_labels annotator")
        class_map, _info = labels() if callable(labels) else labels
        mask = np.asarray(class_map, dtype=np.uint16) == getattr(sensor, "target_semantic_id", 3)
        return TargetMaskResult(
            mask=np.asarray(mask, dtype=bool),
            source=self.source,
            source_detail="isaac semantic_segmentation annotator (debug)",
            class_map=np.asarray(class_map),
        )
