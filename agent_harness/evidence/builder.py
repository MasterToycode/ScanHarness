"""Orchestration of the three evidence families into one versioned snapshot.

The builder is the only place that knows how completeness, reliability and
exploration fit together.  It owns:

* the :class:`SurfacePatchIndex` lifecycle (built from the map, then updated
  incrementally as the map grows),
* a bounded, exact cache for the two map-only families (their per-patch metrics
  are pure functions of the patch content, so the signature covers every input
  the cached metrics read: ``voxel_count / sum(obs_count) / OR(dirs) /
  sum(done) / boundary_fraction / sample_counts_by_patch``.  ``map_version`` is
  deliberately absent -- it stamps *observations*, not content),
* assembly of :class:`ReconstructionEvidenceSnapshot` with provenance, cost and
  the flat ``unavailable_metrics`` audit list.

Two invariants are enforced here rather than trusted:

* **Read-only inputs.**  The map, the voxel-history arrays, the current depth
  frame and the historical observations are never written to.  The evidence
  layer is a consumer of geometry, never a second fusion path.
* **No ground truth.**  Nothing in this module can reach GT: the API has no
  parameter for it, and the reliability family receives only depth/intrinsics/
  poses that were available online.

Snapshot size is bounded by ``max_patches``: the whole-scene aggregates are
always complete, per-patch detail keeps the worst patches first.  The truncation
is recorded in ``notes`` so a reader can never mistake detail for a full dump.
"""

from __future__ import annotations

import hashlib
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from . import contracts as cx
from .contracts import (
    DEFAULT_PATCH_SIZE_M,
    EVIDENCE_SCHEMA_VERSION,
    PROVENANCE,
    Availability,
    CandidatePotential,
    DirectionBin,
    FrontierBin,
    MetricValue,
    PatchEvidence,
    PatchStatus,
    ReconstructionEvidenceSnapshot,
    count_metric,
    ratio_metric,
)

#: Families merged into a snapshot, in report order.
FAMILIES: tuple[str, ...] = ("completeness", "reliability", "exploration")

#: Priority used when per-patch detail must be truncated (lower = kept first).
_STATUS_PRIORITY: Mapping[PatchStatus, int] = {
    PatchStatus.UNRELIABLE: 0,
    PatchStatus.UNDER_SAMPLED: 1,
    PatchStatus.UNEXPLORED: 2,
    PatchStatus.MIXED: 3,
    PatchStatus.WELL_OBSERVED: 4,
}


@dataclass
class EvidenceCacheStats:
    """Cache counters reported in ``computation_cost`` for the perf report."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0

    def as_dict(self) -> dict[str, float]:
        total = self.hits + self.misses
        return {
            "cache_hits": float(self.hits),
            "cache_misses": float(self.misses),
            "cache_evictions": float(self.evictions),
            "cache_hit_rate": float(self.hits / total) if total else 0.0,
        }


@dataclass
class _CacheEntry:
    #: (voxel_count, sum(obs_count), OR(dirs), sum(done), boundary_fraction,
    #: per-patch sample count or -1 when the caller gave none)
    signature: tuple[int, int, int, int, float, int]
    completeness: dict[str, MetricValue]
    exploration: dict[str, MetricValue]


class EvidenceBuilder:
    """Build :class:`ReconstructionEvidenceSnapshot` objects from a belief map.

    Parameters are the knobs that belong to *this* layer (patch granularity,
    per-family configs, detail budget); everything else is passed per call so a
    builder instance can serve a whole episode.
    """

    def __init__(
        self,
        *,
        episode_id: str,
        run_id: str,
        patch_size_m: float = DEFAULT_PATCH_SIZE_M,
        completeness_config: Any = None,
        exploration_config: Any = None,
        reliability_config: Any = None,
        max_patches: int = 256,
        worst_patch_limit: int = 8,
        enable_reliability: bool = True,
    ) -> None:
        if patch_size_m <= 0.0:
            raise ValueError("patch_size_m must be positive")
        if max_patches <= 0:
            raise ValueError("max_patches must be positive")
        self.episode_id = str(episode_id)
        self.run_id = str(run_id)
        self.patch_size_m = float(patch_size_m)
        self.completeness_config = completeness_config
        self.exploration_config = exploration_config
        self.reliability_config = reliability_config
        self.max_patches = int(max_patches)
        self.worst_patch_limit = int(worst_patch_limit)
        self.enable_reliability = bool(enable_reliability)

        self._index: Any = None
        self._cache: dict[str, _CacheEntry] = {}
        self.cache_stats = EvidenceCacheStats()
        self._build_count = 0

    # ------------------------------------------------------------------ index
    @property
    def patch_index(self) -> Any:
        return self._index

    def reset(self) -> None:
        """Drop the index and cache (new episode or map geometry change)."""

        self._index = None
        self._cache.clear()
        self.cache_stats = EvidenceCacheStats()

    def _ensure_index(self, target_map: Any) -> tuple[Any, tuple[str, ...]]:
        from .patches import SurfacePatchIndex

        if self._index is None:
            self._index = SurfacePatchIndex.from_map(target_map, patch_size_m=self.patch_size_m)
            return self._index, tuple(self._index.patch_ids)
        touched = tuple(self._index.update(target_map))
        return self._index, touched

    # ------------------------------------------------------------------ build
    def build(
        self,
        *,
        target_map: Any,
        voxel_history: Mapping[str, np.ndarray],
        map_version: int,
        observation_id: str | None = None,
        decision_step: int = 0,
        current_depth_m: np.ndarray | None = None,
        current_intrinsics: Any = None,
        current_world_from_optical: np.ndarray | None = None,
        historical: Sequence[Any] = (),
        candidate_poses_world_optical: np.ndarray | None = None,
        candidate_intrinsics: Any = None,
        sample_counts_by_patch: Mapping[str, float] | None = None,
        frame_fingerprint: str = "",
        measure_memory: bool = False,
    ) -> ReconstructionEvidenceSnapshot:
        """Compute one snapshot for ``map_version``.

        ``historical`` must contain only observations fused **before** the
        current frame; pass ``current_observation_id`` so the reliability family
        can prove it did not compare the frame against itself.
        """

        from . import completeness as completeness_mod
        from . import exploration as exploration_mod

        started = time.perf_counter()
        hits_before = int(self.cache_stats.hits)
        misses_before = int(self.cache_stats.misses)
        evictions_before = int(self.cache_stats.evictions)
        peak_mb = None
        if measure_memory:
            tracemalloc.start()
        try:
            index, touched = self._ensure_index(target_map)
            touched_set = set(touched)
            cost: dict[str, float] = {
                "patch_count": float(len(index.patch_ids)),
                "touched_patches": float(len(touched_set)),
            }

            t0 = time.perf_counter()
            completeness = completeness_mod.compute(
                target_map=target_map,
                patch_index=index,
                voxel_history=voxel_history,
                sample_counts_by_patch=sample_counts_by_patch,
                config=self.completeness_config,
            )
            cost["completeness_s"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            exploration = exploration_mod.compute(
                target_map=target_map,
                patch_index=index,
                candidate_poses_world_optical=candidate_poses_world_optical,
                intrinsics=candidate_intrinsics,
                config=self.exploration_config,
            )
            cost["exploration_s"] = time.perf_counter() - t0

            reliability_patches: dict[str, dict[str, MetricValue]] = {}
            reliability_aggregates: dict[str, MetricValue] = {}
            reliability_unavailable: tuple[str, ...] = ()
            if self.enable_reliability and current_depth_m is not None and current_intrinsics is not None and current_world_from_optical is not None:
                from . import reliability as reliability_mod

                t0 = time.perf_counter()
                reliability = reliability_mod.compute(
                    target_map=target_map,
                    patch_index=index,
                    voxel_history=voxel_history,
                    current_depth_m=current_depth_m,
                    current_intrinsics=current_intrinsics,
                    current_world_from_optical=np.asarray(current_world_from_optical, dtype=np.float64),
                    historical=tuple(historical),
                    current_observation_id=observation_id,
                    config=self.reliability_config,
                )
                reliability_patches = dict(reliability.patches)
                reliability_aggregates = dict(reliability.aggregates)
                reliability_unavailable = tuple(reliability.unavailable)
                cost["reliability_s"] = time.perf_counter() - t0
            else:
                cost["reliability_s"] = 0.0

            t0 = time.perf_counter()
            patches, cache_note = self._assemble_patches(
                target_map=target_map,
                index=index,
                touched=touched_set,
                completeness=completeness,
                exploration=exploration,
                reliability=reliability_patches,
                voxel_history=voxel_history,
                sample_counts_by_patch=sample_counts_by_patch,
            )
            cost["assemble_s"] = time.perf_counter() - t0

            aggregates = self._merge_aggregates(
                completeness=completeness,
                exploration=exploration,
                reliability=reliability_aggregates,
                patch_metrics={
                    "completeness": completeness.patches,
                    "reliability": reliability_patches,
                    "exploration": exploration.patches,
                },
                index=index,
            )
            unavailable = self._unavailable_list(
                completeness=completeness,
                exploration=exploration,
                reliability_unavailable=reliability_unavailable,
                aggregates=aggregates,
                patches=patches,
            )

            detail, truncated = self._truncate(patches)
            notes = list(cache_note)
            if truncated:
                notes.append(
                    f"per-patch detail truncated to {len(detail)} of {len(patches)} patches "
                    f"(worst-first by status); scene aggregates cover all patches"
                )

            elapsed = time.perf_counter() - started
            cost["total_s"] = elapsed
            # Per-build cache economics, plus the lifetime totals under a
            # distinct key so a reader cannot confuse the two.
            hits = int(self.cache_stats.hits) - hits_before
            misses = int(self.cache_stats.misses) - misses_before
            evictions = int(self.cache_stats.evictions) - evictions_before
            lookups = hits + misses
            cost["cache_hits"] = float(hits)
            cost["cache_misses"] = float(misses)
            cost["cache_evictions"] = float(evictions)
            cost["cache_hit_rate"] = float(hits) / float(lookups) if lookups else 0.0
            cost["cache_hits_total"] = float(self.cache_stats.hits)
            cost["cache_misses_total"] = float(self.cache_stats.misses)
            cost["snapshot_metric_values"] = float(sum(
                len(p.completeness) + len(p.reliability) + len(p.exploration) for p in detail
            ))
            if measure_memory:
                _, peak = tracemalloc.get_traced_memory()
                peak_mb = float(peak) / (1024.0 * 1024.0)
                cost["peak_python_mb"] = peak_mb
            cost["map_memory_mb"] = float(target_map.state.nbytes + target_map.dirs.nbytes + target_map.done.nbytes) / (1024.0 * 1024.0)

            self._build_count += 1
            return ReconstructionEvidenceSnapshot(
                schema_version=EVIDENCE_SCHEMA_VERSION,
                map_version=int(map_version),
                observation_id=observation_id,
                decision_step=int(decision_step),
                episode_id=self.episode_id,
                run_id=self.run_id,
                created_utc=_utc_now(),
                patch_count=len(patches),
                patch_size_m=self.patch_size_m,
                patches=detail,
                aggregates=aggregates,
                surface_frontiers=tuple(exploration.surface_frontiers),
                unknown_frontiers=tuple(exploration.unknown_frontiers),
                unexplored_view_directions=tuple(exploration.unexplored_view_directions),
                candidate_potentials=tuple(exploration.candidate_potentials),
                unavailable_metrics=unavailable,
                metric_provenance=dict(PROVENANCE),
                computation_time_s=elapsed,
                computation_cost=cost,
                frame_fingerprint=frame_fingerprint or self._fingerprint(current_depth_m, map_version),
                notes=tuple(notes),
            )
        finally:
            if measure_memory:
                tracemalloc.stop()

    # --------------------------------------------------------------- assembly
    def _assemble_patches(
        self,
        *,
        target_map: Any,
        index: Any,
        touched: set[str],
        completeness: Any,
        exploration: Any,
        reliability: Mapping[str, Mapping[str, MetricValue]],
        voxel_history: Mapping[str, np.ndarray],
        sample_counts_by_patch: Mapping[str, float] | None = None,
    ) -> tuple[list[PatchEvidence], list[str]]:
        signatures = self._patch_signatures(
            target_map,
            index,
            voxel_history,
            completeness=completeness,
            sample_counts_by_patch=sample_counts_by_patch,
        )
        patches: list[PatchEvidence] = []
        notes: list[str] = []
        stale = 0
        for patch_id in index.patch_ids:
            record = index.record(patch_id)
            if record is None:
                continue
            signature = signatures.get(patch_id)
            entry = self._cache.get(patch_id)
            if (
                entry is not None
                and signature is not None
                and entry.signature == signature
                and patch_id not in touched
            ):
                self.cache_stats.hits += 1
                comp_metrics = entry.completeness
                expl_metrics = entry.exploration
            else:
                self.cache_stats.misses += 1
                stale += 1
                comp_metrics = dict(completeness.patches.get(patch_id, {}))
                expl_metrics = dict(exploration.patches.get(patch_id, {}))
                if signature is not None:
                    self._cache[patch_id] = _CacheEntry(signature, comp_metrics, expl_metrics)
            rel_metrics = dict(reliability.get(patch_id, {}))
            patch = PatchEvidence(
                patch_id=patch_id,
                completeness=comp_metrics,
                reliability=rel_metrics,
                exploration=expl_metrics,
                status=_classify_patch(comp_metrics, rel_metrics, expl_metrics),
                notes=_patch_notes(record, comp_metrics, rel_metrics, expl_metrics),
                centroid_world_m=(
                    None
                    if getattr(record, "centroid_world_m", None) is None
                    else tuple(float(v) for v in record.centroid_world_m)
                ),
                voxel_count=int(getattr(record, "voxel_count", 0) or 0),
                area_estimate_m2=getattr(record, "area_estimate_m2", None),
                normal_world=(
                    None
                    if getattr(record, "normal_world", None) is None
                    else tuple(float(v) for v in record.normal_world)
                ),
            )
            patches.append(patch)

        # Bound the cache so a long episode cannot grow it without limit.
        if len(self._cache) > max(4096, 4 * len(index.patch_ids)):
            keep = {p.patch_id for p in patches}
            for key in [k for k in self._cache if k not in keep]:
                del self._cache[key]
                self.cache_stats.evictions += 1
        notes.append(
            f"cache hits={self.cache_stats.hits} misses={self.cache_stats.misses} "
            "(signature: voxel_count/sum(obs_count)/OR(dirs)/sum(done)/"
            "boundary_fraction/sample_counts)"
        )
        if stale and not patches:
            notes.append("no patches assembled (empty surface map)")
        return patches, notes

    @staticmethod
    def _patch_signatures(
        target_map: Any,
        index: Any,
        voxel_history: Mapping[str, np.ndarray],
        *,
        completeness: Any,
        sample_counts_by_patch: Mapping[str, float] | None = None,
    ) -> dict[str, tuple[int, int, int, int, float, int]]:
        """Exact per-patch signature of every input the cached metrics read.

        The cached families are ``completeness`` and ``exploration``; their
        per-patch values depend on

        * ``voxel_count`` -- patch extent / ``area_estimate_m2``;
        * ``sum(obs_count)`` -- ``support_observations``;
        * ``OR(dirs)`` -- ``direction_coverage`` / ``unexplored_directions``;
        * ``sum(done)`` -- ``undone_fraction`` / ``surface_frontier_voxels``;
        * ``boundary_fraction`` -- the six-face neighbour pattern, which also
          counts neighbours that live in an *adjacent* patch, so a neighbour
          added there changes this patch's fraction without changing its own
          voxels;
        * ``sample_counts_by_patch`` -- ``sampling_adequacy`` /
          ``sample_density``; a missing entry means "fall back to mean
          ``obs_count``", which is a different metric from a provided ``0``, so
          absence is keyed as ``-1``.

        ``map_version`` is deliberately **not** part of the key.  It numbers
        accepted observations, not content (``belief.py`` bumps it even for an
        identical re-observation), and it may not move while the simulator
        fuses a frame the belief rejected; keying on it would be both a false
        miss and a false hit.  What is cached is a pure function of the map
        content, so content is what the key covers.

        The boundary value is read from the completeness result that this build
        already computed for every patch (the family is not cached), so the mask
        is never computed twice.
        """

        from . import completeness as completeness_mod  # normalisation lives there

        ordinals_full = np.asarray(index.voxel_patch_ordinals())
        if ordinals_full.size == 0:
            return {}
        flat = np.flatnonzero(ordinals_full >= 0)
        if flat.size == 0:
            return {}
        ord_of = ordinals_full[flat]
        order = np.argsort(ord_of, kind="stable")
        sorted_ord = ord_of[order]
        sorted_flat = flat[order]
        unique, starts = np.unique(sorted_ord, return_index=True)
        counts = np.diff(np.append(starts, sorted_ord.size))
        obs_counts = voxel_history.get("obs_count")
        if obs_counts is not None and np.asarray(obs_counts).shape == ordinals_full.shape:
            obs = np.asarray(obs_counts, dtype=np.int64)[sorted_flat]
            obs_sum = np.add.reduceat(obs, starts)
        else:
            obs_sum = np.zeros(unique.size, dtype=np.int64)
        done = np.asarray(target_map.done[sorted_flat]).astype(np.int64)
        done_sum = np.add.reduceat(done, starts)
        dirs = np.asarray(target_map.dirs[sorted_flat]).astype(np.int64)
        dirs_or = np.bitwise_or.reduceat(dirs, starts)
        comp_patches = dict(getattr(completeness, "patches", {}) or {})
        counts_by_patch = completeness_mod._sample_counts(sample_counts_by_patch)
        out: dict[str, tuple[int, int, int, int, float, int]] = {}
        ids = list(index.patch_ids)
        for pos, ordinal in enumerate(unique):
            oi = int(ordinal)
            if not (0 <= oi < len(ids)):
                continue
            patch_id = ids[oi]
            boundary_metric = (comp_patches.get(patch_id) or {}).get("boundary_fraction")
            boundary_value = (
                -1.0
                if boundary_metric is None or boundary_metric.value is None
                else float(boundary_metric.value)
            )
            out[patch_id] = (
                int(counts[pos]),
                int(obs_sum[pos]),
                int(dirs_or[pos]),
                int(done_sum[pos]),
                boundary_value,
                int(counts_by_patch.get(patch_id, -1)),
            )
        return out

    def _merge_aggregates(
        self,
        *,
        completeness: Any,
        exploration: Any,
        reliability: Mapping[str, MetricValue],
        patch_metrics: Mapping[str, Mapping[str, Mapping[str, MetricValue]]],
        index: Any,
    ) -> dict[str, MetricValue]:
        merged: dict[str, MetricValue] = {}
        for family_name, result in (("completeness", completeness), ("reliability", reliability), ("exploration", exploration)):
            # ``reliability`` is already a plain mapping; the other two are
            # result objects.  getattr() on a dict would silently drop the whole
            # family, which is exactly the bug this branch prevents.
            source = result if isinstance(result, Mapping) else getattr(result, "aggregates", {})
            for key, metric in dict(source or {}).items():
                name = key if key not in merged else f"{family_name}.{key}"
                merged[name] = metric
        # Module-level aggregates only cover the metrics each family chose to
        # publish.  Fill the rest from the full per-patch set so a reader can
        # always see a scene-level number for a metric that exists per patch.
        for family_name, patch_map in patch_metrics.items():
            for key, metric in self._patch_weighted_aggregates(family_name, patch_map, index).items():
                if key in merged or f"{family_name}.{key}" in merged:
                    continue
                merged[key] = metric
        return merged

    def _patch_weighted_aggregates(
        self,
        family_name: str,
        patch_map: Mapping[str, Mapping[str, MetricValue]],
        index: Any,
    ) -> dict[str, MetricValue]:
        names: set[str] = set()
        for metrics in patch_map.values():
            names.update(metrics)
        out: dict[str, MetricValue] = {}
        for name in sorted(names):
            values: list[float] = []
            weights: list[float] = []
            sample_metric: MetricValue | None = None
            for patch_id, metrics in patch_map.items():
                metric = metrics.get(name)
                if metric is None or metric.availability is Availability.UNAVAILABLE or metric.value is None:
                    continue
                if sample_metric is None:
                    sample_metric = metric
                try:
                    weight = float(index.voxel_count(patch_id))
                except Exception:
                    weight = 0.0
                values.append(float(metric.value))
                weights.append(weight if weight > 0.0 else 1.0)
            if sample_metric is None or not values:
                continue
            total = float(sum(weights))
            weighted = float(sum(v * w for v, w in zip(values, weights)) / total) if total else float("nan")
            out[name] = MetricValue(
                name=name,
                value=weighted,
                unit=sample_metric.unit,
                valid_range=sample_metric.valid_range,
                availability=Availability.DEGRADED,
                provenance=f"{family_name}.{name}.patch_weighted.v1",
                unavailable_reason=None,
                sample_count=len(values),
                inputs={
                    "weighting": "surface_voxels_per_patch",
                    "patches_assessed": len(values),
                    "patches_total": len(patch_map),
                },
            )
        return out

    def _unavailable_list(
        self,
        *,
        completeness: Any,
        exploration: Any,
        reliability_unavailable: tuple[str, ...],
        aggregates: Mapping[str, MetricValue],
        patches: Sequence[PatchEvidence],
    ) -> tuple[str, ...]:
        ids: set[str] = set(reliability_unavailable)
        for family_name in FAMILIES:
            for patch in patches:
                family = getattr(patch, family_name, {})
                ids.update(cx.collect_unavailable(family, family_names=(family_name,)))
        for name, metric in aggregates.items():
            if metric.availability is Availability.UNAVAILABLE:
                ids.add(f"aggregate.{name}")
        for family_name, result in (("completeness", completeness), ("exploration", exploration)):
            prefix = f"{family_name}."
            for item in tuple(getattr(result, "unavailable", ()) or ()):
                ids.add(item if item.startswith(prefix) else f"{prefix}{item}")
        return tuple(sorted(ids))

    def _truncate(self, patches: Sequence[PatchEvidence]) -> tuple[tuple[PatchEvidence, ...], bool]:
        if len(patches) <= self.max_patches:
            return tuple(patches), False
        frontier = {
            p.patch_id: p.value("exploration", "surface_frontier_voxels") or 0.0
            for p in patches
        }
        ordered = sorted(
            patches,
            key=lambda p: (_STATUS_PRIORITY.get(p.status, 9), -frontier.get(p.patch_id, 0.0), p.patch_id),
        )
        return tuple(ordered[: self.max_patches]), True

    @staticmethod
    def _fingerprint(depth: np.ndarray | None, map_version: int) -> str:
        h = hashlib.sha1()
        h.update(f"map_version={int(map_version)};".encode("utf-8"))
        if depth is not None:
            array = np.ascontiguousarray(np.asarray(depth, dtype=np.float32))
            h.update(str(array.shape).encode("utf-8"))
            h.update(array.tobytes())
        return h.hexdigest()[:16]


def _classify_patch(
    completeness: Mapping[str, MetricValue],
    reliability: Mapping[str, MetricValue],
    exploration: Mapping[str, MetricValue],
) -> PatchStatus:
    score = getattr(completeness.get("completeness_score"), "value", None)
    rel = getattr(reliability.get("reliability_score"), "value", None)
    undone = getattr(exploration.get("undone_fraction"), "value", None)
    unexplored = getattr(exploration.get("unexplored_directions"), "value", None)
    if rel is not None and rel < 0.5:
        return PatchStatus.UNRELIABLE
    if score is not None and score < 0.5:
        return PatchStatus.UNDER_SAMPLED
    if (undone is not None and undone >= 1.0) or (unexplored is not None and unexplored >= 26.0):
        return PatchStatus.UNEXPLORED
    if score is not None and score >= 0.8 and (undone is None or undone <= 0.0) and (rel is None or rel >= 0.7):
        return PatchStatus.WELL_OBSERVED
    return PatchStatus.MIXED


def _patch_notes(
    record: Any,
    completeness: Mapping[str, MetricValue],
    reliability: Mapping[str, MetricValue],
    exploration: Mapping[str, MetricValue],
) -> tuple[str, ...]:
    notes: list[str] = []
    if getattr(record, "normal_world", None) is None:
        notes.append("normal_unavailable: fewer than 3 surface voxels, plane metrics skipped")
    if completeness.get("sample_density") is not None and completeness["sample_density"].availability is Availability.UNAVAILABLE:
        notes.append("sample_density_unavailable: per-point sample counts not provided, density basis missing")
    if reliability and all(m.availability is Availability.UNAVAILABLE for m in reliability.values()):
        notes.append("reliability_unavailable: no historical/current depth overlap for this patch")
    if not exploration:
        notes.append("exploration_unavailable: patch has no surface voxels")
    return tuple(notes)


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def aggregate_metric_summary(snapshot: ReconstructionEvidenceSnapshot, *, limit: int = 12) -> dict[str, Any]:
    """Compact, VLM-sized view of the snapshot (used by the experiment report)."""

    items: list[dict[str, Any]] = []
    for name, metric in snapshot.aggregates.items():
        items.append({"name": name, "value": metric.value, "unit": metric.unit, "availability": metric.availability.value})
    items.sort(key=lambda item: item["name"])
    return {
        "map_version": snapshot.map_version,
        "patch_count": snapshot.patch_count,
        "aggregates": items[:limit],
        "surface_frontiers": len(snapshot.surface_frontiers),
        "unknown_frontiers": len(snapshot.unknown_frontiers),
        "unexplored_directions": len(snapshot.unexplored_view_directions),
        "candidate_potentials": len(snapshot.candidate_potentials),
        "unavailable_metrics": list(snapshot.unavailable_metrics),
        "computation_time_s": snapshot.computation_time_s,
    }


__all__ = [
    "FAMILIES",
    "EvidenceBuilder",
    "EvidenceCacheStats",
    "aggregate_metric_summary",
]
