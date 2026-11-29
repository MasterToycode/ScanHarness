"""Frame-level sensor quality.

Reuses the existing platform gate (``m2b.platform.quality.assess_observation``)
instead of duplicating its validity rules, then adds the breakdowns this stage
needs: separate non-finite / zero / near / far counters, target-normalised
ratios, and robust depth quantiles.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from m2b.platform.quality import (
    ObservationQuality,
    QualityConfig as GateConfig,
    assess_observation,
)

from .contracts import (
    STATUS_DEGRADED,
    STATUS_OK,
    STATUS_UNUSABLE,
    QualityConfig,
    SensorQualityReport,
)


def _quantiles(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {"min_m": None, "median_m": None, "p90_m": None, "max_m": None}
    return {
        "min_m": float(np.min(values)),
        "median_m": float(np.median(values)),
        "p90_m": float(np.quantile(values, 0.9)),
        "max_m": float(np.max(values)),
    }


def assess_sensor_quality(
    depth: np.ndarray,
    target_mask: np.ndarray | None,
    *,
    gate: ObservationQuality | None = None,
    config: QualityConfig | None = None,
    depth_min_m: float | None = None,
    depth_max_m: float | None = None,
    camera_near_plane_m: float | None = None,
    semantic_mask_status: str | None = None,
) -> SensorQualityReport:
    """Classify one frame without dropping pixels.

    ``gate`` may be the platform's already-computed ``ObservationQuality`` for
    this frame; passing it keeps the online path from running the gate twice.
    """

    cfg = config or QualityConfig()
    d = np.asarray(depth)
    if d.ndim != 2:
        raise ValueError("depth must be (H, W)")
    if not np.issubdtype(d.dtype, np.floating):
        raise TypeError("depth must be floating-point")

    if gate is not None:
        gate_config = GateConfig(
            min_depth_m=float(gate.min_depth_m),
            max_depth_m=float(gate.max_depth_m),
            camera_near_plane_m=float(gate.camera_near_plane_m),
        )
    else:
        gate_config = GateConfig(
            min_depth_m=float(depth_min_m if depth_min_m is not None else 0.05),
            max_depth_m=float(depth_max_m if depth_max_m is not None else 20.0),
            camera_near_plane_m=float(
                camera_near_plane_m if camera_near_plane_m is not None else 0.01
            ),
        )

    mask_status = semantic_mask_status
    if mask_status is None and gate is not None:
        mask_status = gate.semantic_mask_status
    if gate is None:
        gate = assess_observation(
            d,
            target_mask=target_mask,
            config=gate_config,
            semantic_mask_status=mask_status,
        )

    target = None if target_mask is None else np.asarray(target_mask, dtype=bool)
    if target is not None and target.shape != d.shape:
        raise ValueError("target_mask shape mismatch")

    finite = np.isfinite(d)
    positive = finite & (d > 0.0)
    valid = positive & (d >= gate_config.min_depth_m) & (d <= gate_config.max_depth_m)
    near = positive & (d < gate_config.min_depth_m)
    far = positive & (d > gate_config.max_depth_m)
    zero = finite & (d == 0.0)

    def count(mask: np.ndarray) -> int:
        return int(np.count_nonzero(mask))

    counts = {
        "pixels": int(d.size),
        "nan_pixels": count(np.isnan(d)),
        "inf_pixels": count(np.isinf(d)),
        "zero_pixels": count(zero),
        "near_clipped_pixels": count(near),
        "far_clipped_pixels": count(far),
        "valid_depth_pixels": count(valid),
        "non_finite_pixels": count(~finite),
    }
    if target is not None:
        counts.update(
            {
                "target_pixels": count(target),
                "valid_target_pixels": count(target & valid),
                "nan_target_pixels": count(target & np.isnan(d)),
                "inf_target_pixels": count(target & np.isinf(d)),
                "zero_target_pixels": count(target & zero),
                "near_target_pixels": count(target & near),
                "far_target_pixels": count(target & far),
            }
        )
        target_count = counts["target_pixels"]
        ratios = {
            "valid_depth_ratio": (
                None if target_count == 0 else counts["valid_target_pixels"] / target_count
            ),
            "near_clipped_ratio": (
                None if target_count == 0 else counts["near_target_pixels"] / target_count
            ),
            "far_clipped_ratio": (
                None if target_count == 0 else counts["far_target_pixels"] / target_count
            ),
            "invalid_depth_ratio": (
                None
                if target_count == 0
                else 1.0 - counts["valid_target_pixels"] / target_count
            ),
        }
    else:
        denominator = int(d.size)
        ratios = {
            "valid_depth_ratio": (None if denominator == 0 else counts["valid_depth_pixels"] / denominator),
            "near_clipped_ratio": (None if denominator == 0 else counts["near_clipped_pixels"] / denominator),
            "far_clipped_ratio": (None if denominator == 0 else counts["far_clipped_pixels"] / denominator),
            "invalid_depth_ratio": (
                None if denominator == 0 else 1.0 - counts["valid_depth_pixels"] / denominator
            ),
        }

    if target is not None and counts["target_pixels"] > 0:
        sample = d[target & valid]
        stats_scope = "target"
    else:
        sample = d[valid]
        stats_scope = "image"
    depth_stats = _quantiles(np.asarray(sample, dtype=np.float64))

    failure_reasons = [] if gate.failure_reason is None else [gate.failure_reason]
    unavailable: list[str] = []
    if target is None:
        unavailable.append("target_normalised_ratios")
    if counts["valid_target_pixels"] == 0:
        unavailable.append("depth_quantiles")

    valid_ratio = ratios["valid_depth_ratio"]
    if not gate.valid or counts["valid_target_pixels"] == 0:
        status = STATUS_UNUSABLE
    elif valid_ratio is not None and valid_ratio < 0.5:
        status = STATUS_DEGRADED
    else:
        status = STATUS_OK
    if target is not None and ratios["near_clipped_ratio"] not in (None, 0.0):
        if ratios["near_clipped_ratio"] > 0.05 and status == STATUS_OK:
            status = STATUS_DEGRADED

    return SensorQualityReport(
        target_pixel_count=int(counts.get("target_pixels", 0)),
        valid_target_pixel_count=int(counts.get("valid_target_pixels", 0)),
        counts=counts,
        ratios=ratios,
        depth_stats_m=depth_stats,
        depth_stats_scope=stats_scope,
        mask_status=str(mask_status or gate.semantic_mask_status),
        status=status,
        failure_reasons=tuple(failure_reasons),
        unavailable=tuple(unavailable),
    )


__all__ = ["assess_sensor_quality"]
