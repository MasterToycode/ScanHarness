"""Read-only adapter: live multires map -> snapshot segment (M4-2.3A).

The multires layer is a *parallel* representation; this adapter never mutates it
and never replaces the VoxelMap.  Its job is to expose a small, version-stamped
summary so the VLM/tools can reason about coarse vs fine coverage without
reading millions of voxels.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

MULTIRES_VIEW_SCHEMA_VERSION = "m4-2.3a.multires-view.1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _int0(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _fraction(part: int | None, whole: int | None) -> float | None:
    if part is None or not whole or whole <= 0:
        return None
    return round(float(part) / float(whole), 6)


def build_multires_view(
    multires: Any,
    *,
    map_version: int,
    decision_step: int,
    region_limit: int = 24,
) -> dict[str, Any]:
    """Return the JSON-able multires segment for ``ScanStateSnapshot.target_map``.

    ``multires`` may be ``None`` (feature off) or an ``OnlineMultiresMirror`` /
    ``MultiResolutionMap``.  Missing data is reported as unavailable — never as
    zero coverage.
    """

    if multires is None:
        return {
            "schema_version": MULTIRES_VIEW_SCHEMA_VERSION,
            "available": False,
            "reason": "multires not enabled for this episode",
            "map_version": int(map_version),
            "decision_step": int(decision_step),
        }
    try:
        summary = multires.summary() if hasattr(multires, "summary") else multires
        if hasattr(summary, "as_dict"):
            summary = summary.as_dict()
        summary = dict(summary or {})
    except Exception as exc:  # noqa: BLE001 - a view must never break a step
        return {
            "schema_version": MULTIRES_VIEW_SCHEMA_VERSION,
            "available": False,
            "reason": f"multires summary failed: {type(exc).__name__}",
            "map_version": int(map_version),
            "decision_step": int(decision_step),
        }

    coarse_res = summary.get("coarse_res_m")
    fine_res = summary.get("fine_res_m")
    surface = _int0(summary.get("surface_count"))
    fine_surface = _int0(summary.get("fine_surface_count"))
    coarse_cells = _int0(summary.get("coarse_cells"))
    fine_cells = _int0(summary.get("fine_cells"))
    unknown = _int0(summary.get("unknown_count"))
    free = _int0(summary.get("free_count"))
    allocated = _int0(summary.get("allocated_regions"))
    versions = summary.get("versions") or {}
    multires_map_version = None
    if isinstance(versions, Mapping):
        multires_map_version = _int0(versions.get("map"))

    regions = []
    raw_regions = summary.get("regions") or summary.get("coarse_regions") or ()
    for item in list(raw_regions)[: int(region_limit)]:
        if isinstance(item, Mapping):
            regions.append(dict(item))

    stale = (
        multires_map_version is not None
        and int(multires_map_version) != int(map_version)
    )
    view: dict[str, Any] = {
        "schema_version": MULTIRES_VIEW_SCHEMA_VERSION,
        "available": True,
        "source": type(multires).__name__,
        "map_version": int(map_version),
        "multires_map_version": multires_map_version,
        "stale": bool(stale),
        "coarse_res_m": coarse_res,
        "fine_res_m": fine_res,
        "coarse_surface_cells": surface,
        "fine_surface_cells": fine_surface,
        "coarse_cells": coarse_cells,
        "fine_cells": fine_cells,
        "unknown_cells": unknown,
        "free_cells": free,
        "allocated_regions": allocated,
        "allocated_fraction": _fraction(allocated, surface),
        "fine_fraction_of_coarse": _fraction(fine_surface, surface),
        "memory_bytes": _int0(summary.get("memory_bytes")),
        "observation_frames": _int0(summary.get("n_observations") or summary.get("frames")),
        "regions": regions,
        "regions_truncated": len(raw_regions) > len(regions),
        "consistency": {
            "coarse_fine_same_version": None if multires_map_version is None else not stale,
            "checked": multires_map_version is not None,
            "note": "coarse/fine are integrated from the same frames; consistency is version-level only",
        },
        "updated_utc": _utc_now(),
        "decision_step": int(decision_step),
    }
    return view
