"""Offline (post-episode) evaluation for M3-2.1.

Nothing in here is imported by the online path (``agent_harness``); the GT mesh
and every number computed here stay outside the decision loop.

Public API lives in :mod:`offline_eval.metrics`.
"""

from .metrics import (
    DEFAULT_GT_SAMPLE_COUNT,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_TOLERANCES_M,
    SCHEMA_VERSION,
    closest_distance_to_samples,
    closest_points_on_mesh,
    evaluate_cloud,
    load_gt_mesh,
    sample_gt_surface,
)

__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_TOLERANCES_M",
    "DEFAULT_GT_SAMPLE_COUNT",
    "DEFAULT_SAMPLE_SEED",
    "load_gt_mesh",
    "sample_gt_surface",
    "closest_points_on_mesh",
    "closest_distance_to_samples",
    "evaluate_cloud",
]
