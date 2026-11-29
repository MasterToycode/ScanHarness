"""Deterministic decision policies for the M3-2 scanning agent (batch 2).

Scope of this module:

* :class:`DecisionPolicy` -- the frozen protocol a decision layer implements
  (``name`` plus ``decide(context) -> ScanDecision``).
* :class:`MockGlobalAgent` -- a deterministic *mock global agent*.  It is not a
  language model: it reads only the map-versioned
  :class:`~agent_harness.vlm_contracts.ScanContext` (three evidence families,
  candidate proposals, observation history, region hint) and returns a
  contract-valid :class:`~agent_harness.vlm_contracts.ScanDecision`.  It exists
  so the full decision path can be tested and demonstrated without a VLM.
* :class:`LegacyGreedyPolicy` -- an adapter that wraps the existing local greedy
  planner (a callable returning a 4x4 camera pose or ``None``) in the same
  decision contract, so legacy and global decisions are interchangeable.

Rules encoded here:

* every decision carries ``based_on_map_version == context.map_version``;
* every candidate id / patch id in a decision was read from the context -- the
  agent never invents a candidate, and ``VERIFY_REGION`` names only patches
  listed in ``context.region_hint["patch_ids"]``;
* no motion output: a decision names *where to look*, never how to move (no
  velocity, joint, wheel or trajectory fields, and no such words in text);
* the agent reads only the context, never ground truth, and writes nothing:
  no RNG, no clock, no file access.  Two calls with the same context return
  identical decisions.

Priority order of :class:`MockGlobalAgent` (mirrors the batch-2 task):

1. reliability defect -> verify the worst patch, or view a candidate that
   targets it;
2. completeness defect -> view the best candidate for the under-covered patch;
3. unexplored frontier -> view the candidate with the largest predicted gain;
4. otherwise -> view the candidate with the best motion/risk/quality utility;
5. no usable candidate -> ``STOP_PROPOSED`` when the measured evidence meets
   the targets, else ``UNCERTAIN`` naming the missing evidence.

A stop is a *proposal* judged from the bounded evidence the context carries
(scene aggregates plus the bounded worst-patch list); it is not a completion
proof and only the M3-1 completion controller may turn it into a termination.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .vlm_contracts import (
    VLM_CONTRACT_VERSION,
    CandidateProposal,
    EvidenceClaim,
    ScanAction,
    ScanContext,
    ScanDecision,
    StopEvidence,
)

#: Per-patch reliability below this is a reliability defect worth re-viewing.
RELIABILITY_DEFECT_SCORE = 0.5

#: Per-patch completeness below this is a completeness defect worth re-viewing.
COMPLETENESS_DEFECT_SCORE = 0.6

#: Scene-level share of unreliable patches above which a verification is asked
#: for even when the bounded worst-patch list happens to hold no patch below
#: :data:`RELIABILITY_DEFECT_SCORE`.
UNRELIABLE_PATCH_FRACTION_THRESHOLD = 0.10

#: A ``VERIFY_REGION`` decision names at most this many patches.
MAX_TARGET_PATCHES = 3

#: Aggregate metrics a defensive stop needs to have measured.
REQUIRED_STOP_METRICS: tuple[str, ...] = (
    "completeness_score",
    "reliability_score",
    "undone_surface_fraction",
)

#: Human-readable priority order; kept in code so the report can quote it.
DECISION_PRIORITY: tuple[str, ...] = (
    "reliability_defect",
    "completeness_defect",
    "unexplored_frontier",
    "utility_tradeoff",
    "stop_or_uncertain",
)

#: Which evidence family normally publishes an aggregate.  The lookup still
#: falls back to the other families (sorted by name) so a context that packs
#: every aggregate into one family is handled deterministically.
_PREFERRED_FAMILY: Mapping[str, str] = {
    "completeness_score": "completeness",
    "well_observed_patch_fraction": "completeness",
    "boundary_fraction": "completeness",
    "reliability_score": "reliability",
    "unreliable_patch_fraction": "reliability",
    "cross_view_depth_residual_m": "reliability",
    "point_to_plane_residual_m": "reliability",
    "undone_surface_fraction": "exploration",
    "surface_frontier_voxels": "exploration",
    "free_unknown_frontier_voxels": "exploration",
    "unexplored_direction_fraction": "exploration",
}


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class DecisionPolicy(Protocol):
    """What a decision layer must expose to the M3-2 harness."""

    name: str

    def decide(self, context: ScanContext) -> ScanDecision:
        """Return one contract-valid decision for ``context``."""
        ...


# ---------------------------------------------------------------------------
# utility
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UtilityWeights:
    """Initial engineering weights for local view selection.

    These are documented *starting* values for the M3-2 mock agent, not tuned
    constants.  Surface gain is the primary objective; a quality/verification
    reason for the view is worth twice as much per unit; motion cost and
    execution risk are each penalised at half weight.  ``min_total_gain`` is
    the smallest predicted total gain (surface + free-unknown) for which moving
    the camera is still worth a view: below it the agent prefers to stop or to
    report uncertainty rather than spend the budget.
    """

    surface_gain_weight: float = 1.0
    quality_priority_weight: float = 2.0
    motion_cost_weight: float = 0.5
    risk_weight: float = 0.5
    min_total_gain: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "surface_gain_weight",
            "quality_priority_weight",
            "motion_cost_weight",
            "risk_weight",
            "min_total_gain",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"UtilityWeights.{name} must be a finite number, got {value!r}")

    def utility_score(
        self,
        candidate: CandidateProposal,
        *,
        quality_priority: float,
        normalized_gain: float,
        normalized_motion_cost: float,
        execution_risk: float,
    ) -> float:
        """Linear utility of one candidate.

        ``candidate`` is part of the signature so a caller cannot score
        features detached from the object they describe; the linear form
        itself uses only the four feature arguments::

            surface_gain_weight * normalized_gain
            + quality_priority_weight * quality_priority
            - motion_cost_weight * normalized_motion_cost
            - risk_weight * execution_risk
        """
        if candidate is None:
            raise ValueError("utility_score needs a candidate")
        return (
            self.surface_gain_weight * float(normalized_gain)
            + self.quality_priority_weight * float(quality_priority)
            - self.motion_cost_weight * float(normalized_motion_cost)
            - self.risk_weight * float(execution_risk)
        )


# ---------------------------------------------------------------------------
# metric helpers (tolerant of the shapes a context producer may use)
# ---------------------------------------------------------------------------


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _metric_tuple(entry: Any) -> tuple[float | None, str, str | None]:
    """``(value, unit, availability)`` from a MetricValue / dict / raw number."""

    if entry is None:
        return (None, "", None)
    if isinstance(entry, Mapping):
        availability = entry.get("availability")
        availability = getattr(availability, "value", availability)
        availability_text = None if availability is None else str(availability)
        value = _as_float(entry.get("value"))
        if availability_text == "unavailable":
            value = None
        return (value, str(entry.get("unit") or ""), availability_text)
    availability = getattr(entry, "availability", None)
    availability = getattr(availability, "value", availability)
    value = _as_float(getattr(entry, "value", entry))
    if availability == "unavailable":
        value = None
    return (value, str(getattr(entry, "unit", "") or ""), None if availability is None else str(availability))


def _aggregate(context: ScanContext, name: str) -> tuple[float | None, str, str | None]:
    """Read one scene aggregate, preferring its canonical evidence family."""

    evidence = getattr(context, "evidence", None) or {}
    if not isinstance(evidence, Mapping):
        return (None, "", None)
    preferred = _PREFERRED_FAMILY.get(name)
    order: list[str] = [preferred] if preferred else []
    order.extend(sorted(str(family) for family in evidence if str(family) != preferred))
    for family_name in order:
        summary = evidence.get(family_name)
        aggregates = getattr(summary, "aggregates", None)
        if not isinstance(aggregates, Mapping) or name not in aggregates:
            continue
        return _metric_tuple(aggregates[name])
    return (None, "", None)


def _known_patches(context: ScanContext) -> tuple[str, ...]:
    hint = getattr(context, "region_hint", None)
    raw = hint.get("patch_ids") if isinstance(hint, Mapping) else None
    return tuple(str(item) for item in (raw or ()))


def _known_frontiers(context: ScanContext) -> tuple[str, ...]:
    hint = getattr(context, "region_hint", None)
    raw = hint.get("frontier_ids") if isinstance(hint, Mapping) else None
    return tuple(str(item) for item in (raw or ()))


def _unavailable_metric_ids(context: ScanContext) -> tuple[str, ...]:
    evidence = getattr(context, "evidence", None) or {}
    if not isinstance(evidence, Mapping):
        return ()
    ids: set[str] = set()
    for summary in evidence.values():
        for metric_id in getattr(summary, "unavailable_metrics", ()) or ():
            ids.add(str(metric_id))
    return tuple(sorted(ids))


def _fmt_number(value: float) -> str:
    return f"{float(value):.4f}"


def _fmt_metric(value: float, unit: str) -> str:
    return f"{float(value):.0f}" if unit == "count" else _fmt_number(value)


def _make_claim(
    context: ScanContext,
    name: str,
    threshold: float | None = None,
) -> EvidenceClaim | None:
    value, unit, _availability = _aggregate(context, name)
    if value is None:
        return None
    text = f"{name}={_fmt_metric(value, unit)}"
    if threshold is not None:
        text += f" (threshold {_fmt_number(threshold)})"
    return EvidenceClaim(
        claim=text,
        metric_id=name,
        value=float(value),
        unit=unit,
        threshold=None if threshold is None else float(threshold),
        source="evidence_snapshot",
    )


def _claims(
    context: ScanContext,
    spec: Sequence[tuple[str, float | None]],
) -> tuple[EvidenceClaim, ...]:
    out: list[EvidenceClaim] = []
    for name, threshold in spec:
        claim = _make_claim(context, name, threshold)
        if claim is not None:
            out.append(claim)
    return tuple(out)


# ---------------------------------------------------------------------------
# pose helpers
# ---------------------------------------------------------------------------


def _matrix_rows(value: Any) -> tuple[tuple[Any, ...], ...] | None:
    """Best-effort 2-D view of a matrix-like value (list, tuple, ndarray)."""

    if value is None:
        return None
    if isinstance(value, Mapping):
        for key in ("matrix", "pose_world_optical", "camera_pose_world_optical", "rows"):
            if key in value:
                return _matrix_rows(value[key])
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return None
    rows: list[tuple[Any, ...]] = []
    for row in value:
        inner_tolist = getattr(row, "tolist", None)
        if callable(inner_tolist):
            row = inner_tolist()
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            return None
        rows.append(tuple(row))
    return tuple(rows)


def _pose_translation(value: Any) -> tuple[float, float, float] | None:
    """World translation of a 4x4 pose, or a 3-vector, or ``None``."""

    if isinstance(value, Mapping):
        for key in ("translation_m", "translation", "position_m", "position"):
            if key in value:
                raw = value[key]
                try:
                    numbers = [_as_float(item) for item in raw]
                except TypeError:
                    return None
                if len(numbers) == 3 and all(item is not None for item in numbers):
                    return (numbers[0], numbers[1], numbers[2])  # type: ignore[return-value]
                return None
    rows = _matrix_rows(value)
    if rows is None or len(rows) < 3:
        return None
    translation: list[float] = []
    for index in range(3):
        row = rows[index]
        if len(row) < 4:
            return None
        number = _as_float(row[3])
        if number is None:
            return None
        translation.append(number)
    return (translation[0], translation[1], translation[2])


def _distance(first: Sequence[float], second: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(first, second)))


# ---------------------------------------------------------------------------
# patch evidence helpers
# ---------------------------------------------------------------------------


def _patch_id(item: Mapping[str, Any]) -> str:
    for key in ("patch_id", "id"):
        raw = item.get(key)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return ""


def _patch_status(item: Mapping[str, Any]) -> str:
    raw = item.get("status")
    raw = getattr(raw, "value", raw)
    return "" if raw is None else str(raw).lower()


def _patch_metric(item: Mapping[str, Any], family: str, name: str) -> float | None:
    """Per-patch metric from a flat key, a nested family or a ``metrics`` map."""

    if name in item:
        value = _metric_tuple(item[name])[0]
        if value is not None:
            return value
    family_payload = item.get(family)
    if isinstance(family_payload, Mapping) and name in family_payload:
        value = _metric_tuple(family_payload[name])[0]
        if value is not None:
            return value
    metrics = item.get("metrics")
    if isinstance(metrics, Mapping) and name in metrics:
        return _metric_tuple(metrics[name])[0]
    return None


@dataclass(frozen=True)
class _PatchDefect:
    patch_id: str
    metric_name: str
    score: float | None
    status: str


def _patch_defects(
    context: ScanContext,
    family: str,
    metric_name: str,
    score_threshold: float,
    status_aliases: Sequence[str],
) -> tuple[_PatchDefect, ...]:
    """Worst patches that are defective by score or by status.

    Only the bounded ``worst_patches`` list the context carries is inspected --
    the agent never asks for per-patch detail outside its evidence window.
    """

    evidence = getattr(context, "evidence", None) or {}
    summary = evidence.get(family) if isinstance(evidence, Mapping) else None
    raw_entries = tuple(getattr(summary, "worst_patches", ()) or ()) if summary is not None else ()
    aliases = {str(alias).lower() for alias in status_aliases}
    defects: list[_PatchDefect] = []
    seen: set[str] = set()
    for raw in raw_entries[:32]:
        if not isinstance(raw, Mapping):
            continue
        patch_id = _patch_id(raw)
        if not patch_id or patch_id in seen:
            continue
        score = _patch_metric(raw, family, metric_name)
        status = _patch_status(raw)
        if (score is not None and score < score_threshold) or status in aliases:
            seen.add(patch_id)
            defects.append(_PatchDefect(patch_id=patch_id, metric_name=metric_name, score=score, status=status))
    defects.sort(key=lambda item: (item.score is None, item.score if item.score is not None else 0.0, item.patch_id))
    return tuple(defects)


def _worst_patch_ids(context: ScanContext, family: str, metric_name: str) -> tuple[str, ...]:
    evidence = getattr(context, "evidence", None) or {}
    summary = evidence.get(family) if isinstance(evidence, Mapping) else None
    raw_entries = tuple(getattr(summary, "worst_patches", ()) or ()) if summary is not None else ()
    ranked: list[tuple[bool, float, str]] = []
    seen: set[str] = set()
    for raw in raw_entries[:32]:
        if not isinstance(raw, Mapping):
            continue
        patch_id = _patch_id(raw)
        if not patch_id or patch_id in seen:
            continue
        seen.add(patch_id)
        score = _patch_metric(raw, family, metric_name)
        ranked.append((score is None, score if score is not None else 0.0, patch_id))
    ranked.sort()
    return tuple(item[2] for item in ranked)


def _defect_label(defect: _PatchDefect) -> str:
    if defect.score is None:
        detail = f"status {defect.status or 'unreported'}"
    else:
        detail = f"{defect.metric_name}={_fmt_number(defect.score)}"
    return f"patch {defect.patch_id} ({detail})"


# ---------------------------------------------------------------------------
# candidate helpers
# ---------------------------------------------------------------------------


def _total_gain(candidate: CandidateProposal) -> float:
    value = _as_float(getattr(candidate, "predicted_total_gain", None))
    return 0.0 if value is None else max(0.0, value)


def _surface_gain(candidate: CandidateProposal) -> int:
    value = _as_float(getattr(candidate, "predicted_surface_gain", None))
    return 0 if value is None else max(0, int(round(value)))


def _target_patch_ids(candidate: CandidateProposal) -> tuple[str, ...]:
    return tuple(str(item) for item in (getattr(candidate, "target_patch_ids", ()) or ()))


def _targets_defect(candidate: CandidateProposal, defect_ids: set[str]) -> bool:
    return bool(defect_ids.intersection(_target_patch_ids(candidate)))


@dataclass(frozen=True)
class _CandidateFeatures:
    candidate: CandidateProposal
    utility: float
    normalized_gain: float
    normalized_motion_cost: float
    execution_risk: float
    quality_priority: float


def _best(
    candidates: Sequence[CandidateProposal],
    features: Mapping[str, _CandidateFeatures],
    mode: str,
) -> CandidateProposal:
    """Deterministic best candidate; ties break on id (ascending)."""

    def key(candidate: CandidateProposal) -> tuple[Any, ...]:
        feature = features.get(candidate.candidate_id)
        utility = feature.utility if feature is not None else 0.0
        if mode == "gain":
            return (-_total_gain(candidate), -utility, candidate.candidate_id)
        if mode == "surface":
            return (
                -float(_surface_gain(candidate)),
                -utility,
                -_total_gain(candidate),
                candidate.candidate_id,
            )
        return (-utility, -_total_gain(candidate), candidate.candidate_id)

    return min(candidates, key=key)


def _metric_clauses(context: ScanContext, names: Sequence[str]) -> tuple[str, ...]:
    clauses: list[str] = []
    for name in names:
        value, unit, _availability = _aggregate(context, name)
        if value is not None:
            clauses.append(f"{name}={_fmt_metric(value, unit)}")
    return tuple(clauses)


# ---------------------------------------------------------------------------
# mock global agent
# ---------------------------------------------------------------------------


class MockGlobalAgent:
    """Deterministic stand-in for a global (VLM-level) scanning agent.

    It is a priority rule over measured evidence, not a model: no learning, no
    sampling, no external call.  Every decision is a function of ``context``
    alone, so replays are reproducible bit-for-bit.
    """

    def __init__(
        self,
        weights: UtilityWeights | None = None,
        name: str = "mock_global_agent",
        stop_min_completeness: float = 0.75,
        stop_min_reliability: float = 0.60,
        stop_max_undone: float = 0.10,
    ) -> None:
        self.weights = UtilityWeights() if weights is None else weights
        self.name = str(name)
        self.stop_min_completeness = self._ratio("stop_min_completeness", stop_min_completeness)
        self.stop_min_reliability = self._ratio("stop_min_reliability", stop_min_reliability)
        self.stop_max_undone = self._ratio("stop_max_undone", stop_max_undone)

    # -- configuration ------------------------------------------------------
    @staticmethod
    def _ratio(field_name: str, value: float) -> float:
        number = _as_float(value)
        if number is None or number < 0.0 or number > 1.0:
            raise ValueError(f"{field_name} must be a ratio in [0, 1], got {value!r}")
        return number

    # -- public API ---------------------------------------------------------
    def decide(self, context: ScanContext) -> ScanDecision:
        candidates = tuple(
            sorted(
                (c for c in context.candidate_proposals if c.feasible is not False),
                key=lambda c: str(c.candidate_id),
            )
        )
        reliability_defects = _patch_defects(
            context, "reliability", "reliability_score", RELIABILITY_DEFECT_SCORE, ("unreliable",)
        )
        completeness_defects = _patch_defects(
            context, "completeness", "completeness_score", COMPLETENESS_DEFECT_SCORE, ("under_sampled",)
        )
        defect_ids = {item.patch_id for item in reliability_defects} | {
            item.patch_id for item in completeness_defects
        }
        stop = self._assess_stop(context, reliability_defects, completeness_defects)
        known_patches = set(_known_patches(context))
        known_frontiers = set(_known_frontiers(context))

        if not candidates:
            if stop.complete:
                return self._stop_decision(context, stop, note="no candidate proposal remains")
            return self._uncertain(context, stop, note="no feasible candidate proposal is available")

        if stop.complete:
            return self._stop_decision(
                context,
                stop,
                note="candidate proposals remain, but the measured targets are already met",
            )

        features = self._features(context, candidates, defect_ids)
        unreliable_fraction = _aggregate(context, "unreliable_patch_fraction")[0]
        if reliability_defects or (
            unreliable_fraction is not None and unreliable_fraction > UNRELIABLE_PATCH_FRACTION_THRESHOLD
        ):
            decision = self._reliability_decision(
                context,
                candidates,
                features,
                reliability_defects,
                unreliable_fraction,
                known_patches,
                known_frontiers,
            )
            if decision is not None:
                return decision

        completeness_score = _aggregate(context, "completeness_score")[0]
        undone = _aggregate(context, "undone_surface_fraction")[0]
        if (
            completeness_defects
            or (completeness_score is not None and completeness_score < self.stop_min_completeness)
            or (undone is not None and undone > self.stop_max_undone)
        ):
            return self._completeness_decision(
                context, candidates, features, completeness_defects, known_patches, known_frontiers
            )

        movable = tuple(c for c in candidates if _total_gain(c) >= self.weights.min_total_gain)
        if not movable:
            return self._uncertain(
                context,
                stop,
                note=f"every candidate is below min_total_gain={_fmt_number(self.weights.min_total_gain)}",
            )

        if self._exploration_active(context):
            best = _best(movable, features, "gain")
            reason = (
                "an unexplored frontier remains ("
                + ", ".join(_metric_clauses(context, (
                    "undone_surface_fraction",
                    "surface_frontier_voxels",
                    "unexplored_direction_fraction",
                )) or ("frontier evidence reported",))
                + "); selected the candidate with the largest predicted total gain"
            )
            return self._select_view(
                context,
                best,
                reason=reason,
                claims=_claims(context, (
                    ("undone_surface_fraction", self.stop_max_undone),
                    ("surface_frontier_voxels", None),
                    ("unexplored_direction_fraction", None),
                )),
                known_patches=known_patches,
                known_frontiers=known_frontiers,
            )

        best = _best(movable, features, "utility")
        feature = features.get(best.candidate_id)
        utility_text = _fmt_number(feature.utility) if feature is not None else "unavailable"
        reason = (
            "no frontier left to close; selected the best quality/motion trade-off "
            f"(utility={utility_text})"
        )
        return self._select_view(
            context,
            best,
            reason=reason,
            claims=_claims(context, (
                ("completeness_score", self.stop_min_completeness),
                ("reliability_score", self.stop_min_reliability),
            )),
            known_patches=known_patches,
            known_frontiers=known_frontiers,
        )

    # -- branches -----------------------------------------------------------
    def _reliability_decision(
        self,
        context: ScanContext,
        candidates: Sequence[CandidateProposal],
        features: Mapping[str, _CandidateFeatures],
        defects: Sequence[_PatchDefect],
        unreliable_fraction: float | None,
        known_patches: set[str],
        known_frontiers: set[str],
    ) -> ScanDecision | None:
        claims = _claims(context, (
            ("reliability_score", self.stop_min_reliability),
            ("unreliable_patch_fraction", UNRELIABLE_PATCH_FRACTION_THRESHOLD),
        ))
        if defects:
            defect_ids = {item.patch_id for item in defects}
            targeting = [candidate for candidate in candidates if _targets_defect(candidate, defect_ids)]
            if targeting:
                best = _best(targeting, features, "utility")
                reason = (
                    f"reliability defect on {_defect_label(defects[0])}; "
                    "selected the candidate that targets that patch"
                )
                return self._select_view(
                    context, best, reason=reason, claims=claims,
                    known_patches=known_patches, known_frontiers=known_frontiers,
                )
            targets = tuple(
                item.patch_id for item in defects if item.patch_id in known_patches
            )[:MAX_TARGET_PATCHES]
            if targets:
                patch_list = ", ".join(_defect_label(item) for item in defects[:MAX_TARGET_PATCHES])
                reason = (
                    f"reliability defect ({patch_list}); requesting another view of "
                    f"{len(targets)} patch(es) before trusting the surface"
                )
                return self._verify_region(context, targets, reason=reason, claims=claims)
            return None

        # Scene aggregate says patches are unreliable, but the bounded worst
        # list holds no per-patch failure: verify the worst measured patches.
        worst_targets = tuple(
            patch_id for patch_id in _worst_patch_ids(context, "reliability", "reliability_score")
            if patch_id in known_patches
        )[:MAX_TARGET_PATCHES]
        fraction_text = "unavailable" if unreliable_fraction is None else _fmt_number(unreliable_fraction)
        if worst_targets:
            reason = (
                f"unreliable_patch_fraction={fraction_text} above limit "
                f"{_fmt_number(UNRELIABLE_PATCH_FRACTION_THRESHOLD)}; requesting verification "
                "of the worst measured patches"
            )
            return self._verify_region(context, worst_targets, reason=reason, claims=claims)
        best = _best(candidates, features, "utility")
        reason = (
            f"unreliable_patch_fraction={fraction_text} above limit "
            f"{_fmt_number(UNRELIABLE_PATCH_FRACTION_THRESHOLD)}; selected the best view by utility"
        )
        return self._select_view(
            context, best, reason=reason, claims=claims,
            known_patches=known_patches, known_frontiers=known_frontiers,
        )

    def _completeness_decision(
        self,
        context: ScanContext,
        candidates: Sequence[CandidateProposal],
        features: Mapping[str, _CandidateFeatures],
        defects: Sequence[_PatchDefect],
        known_patches: set[str],
        known_frontiers: set[str],
    ) -> ScanDecision:
        claims = _claims(context, (
            ("completeness_score", self.stop_min_completeness),
            ("undone_surface_fraction", self.stop_max_undone),
        ))
        if defects:
            defect_ids = {item.patch_id for item in defects}
            targeting = [candidate for candidate in candidates if _targets_defect(candidate, defect_ids)]
            pool = tuple(targeting) if targeting else tuple(candidates)
            reason = (
                f"completeness gap on {_defect_label(defects[0])}; "
                "selected the candidate with the largest predicted surface gain"
            )
        else:
            pool = tuple(candidates)
            clauses = _metric_clauses(context, ("completeness_score", "undone_surface_fraction"))
            reason = (
                "completeness gap (" + (", ".join(clauses) or "aggregate below target") + "); "
                "selected the candidate with the largest predicted surface gain"
            )
        best = _best(pool, features, "surface")
        return self._select_view(
            context, best, reason=reason, claims=claims,
            known_patches=known_patches, known_frontiers=known_frontiers,
        )

    # -- decision builders --------------------------------------------------
    def _select_view(
        self,
        context: ScanContext,
        candidate: CandidateProposal,
        *,
        reason: str,
        claims: Sequence[EvidenceClaim],
        known_patches: set[str],
        known_frontiers: set[str],
    ) -> ScanDecision:
        targets = tuple(sorted({item for item in _target_patch_ids(candidate) if item in known_patches}))
        frontiers = tuple(sorted({
            str(item) for item in (getattr(candidate, "frontier_ids", ()) or ())
            if str(item) in known_frontiers
        }))
        rationale = (
            f"{reason}; selected candidate {candidate.candidate_id} "
            f"(predicted_total_gain={_fmt_number(_total_gain(candidate))}, "
            f"predicted_surface_gain={_surface_gain(candidate)})"
        )
        return ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.SELECT_VIEW,
            based_on_map_version=int(context.map_version),
            target_patch_ids=targets,
            target_frontier_ids=frontiers,
            candidate_id=candidate.candidate_id,
            claims=tuple(claims),
            rationale=rationale,
            agent_name=self.name,
        )

    def _verify_region(
        self,
        context: ScanContext,
        patch_ids: Sequence[str],
        *,
        reason: str,
        claims: Sequence[EvidenceClaim],
    ) -> ScanDecision:
        return ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.VERIFY_REGION,
            based_on_map_version=int(context.map_version),
            target_patch_ids=tuple(str(item) for item in patch_ids),
            claims=tuple(claims),
            rationale=reason,
            agent_name=self.name,
        )

    def _stop_decision(self, context: ScanContext, stop: "_StopAssessment", *, note: str) -> ScanDecision:
        summary = "measured targets met: " + ", ".join(stop.verified)
        if note:
            summary += f"; {note}"
        evidence = StopEvidence(
            summary=summary,
            verified=stop.verified,
            unverified=stop.unverified,
            blocking_conditions=(),
            remaining_undone_fraction=stop.undone,
            remaining_unknown_frontier_count=stop.unknown_frontier_count,
        )
        return ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.STOP_PROPOSED,
            based_on_map_version=int(context.map_version),
            claims=stop.claims,
            stop_evidence=evidence,
            rationale=summary,
            agent_name=self.name,
        )

    def _uncertain(self, context: ScanContext, stop: "_StopAssessment", *, note: str) -> ScanDecision:
        parts: list[str] = []
        if note:
            parts.append(note)
        if stop.missing:
            parts.append("missing evidence: " + ", ".join(stop.missing))
        if stop.blockers:
            parts.append("open quality gaps: " + "; ".join(stop.blockers))
        reason = "; ".join(parts) or "insufficient evidence to select a view"
        return ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.UNCERTAIN,
            based_on_map_version=int(context.map_version),
            claims=stop.claims,
            rationale=reason,
            uncertainty_reason=reason,
            agent_name=self.name,
        )

    # -- evidence assessment ------------------------------------------------
    def _assess_stop(
        self,
        context: ScanContext,
        reliability_defects: Sequence[_PatchDefect],
        completeness_defects: Sequence[_PatchDefect],
    ) -> "_StopAssessment":
        missing: list[str] = []
        blockers: list[str] = []
        verified: list[str] = []
        claims: list[EvidenceClaim] = []

        completeness, _, _ = _aggregate(context, "completeness_score")
        reliability, _, _ = _aggregate(context, "reliability_score")
        undone, _, _ = _aggregate(context, "undone_surface_fraction")
        fraction, _, _ = _aggregate(context, "unreliable_patch_fraction")
        free_unknown, _, _ = _aggregate(context, "free_unknown_frontier_voxels")

        checks = (
            ("completeness_score", completeness, self.stop_min_completeness, "below"),
            ("reliability_score", reliability, self.stop_min_reliability, "below"),
            ("undone_surface_fraction", undone, self.stop_max_undone, "above"),
        )
        for name, value, threshold, direction in checks:
            if value is None:
                missing.append(name)
                continue
            claim = _make_claim(context, name, threshold)
            if claim is not None:
                claims.append(claim)
            met = value >= threshold if direction == "below" else value <= threshold
            comparison = ">=" if direction == "below" else "<="
            verified.append(f"{name}={_fmt_number(value)} {comparison} {_fmt_number(threshold)}")
            if not met:
                blockers.append(
                    f"{name}={_fmt_number(value)} is {direction} the target {_fmt_number(threshold)}"
                )

        if fraction is not None:
            claim = _make_claim(context, "unreliable_patch_fraction", UNRELIABLE_PATCH_FRACTION_THRESHOLD)
            if claim is not None:
                claims.append(claim)
            if fraction > UNRELIABLE_PATCH_FRACTION_THRESHOLD:
                blockers.append(
                    f"unreliable_patch_fraction={_fmt_number(fraction)} is above the limit "
                    f"{_fmt_number(UNRELIABLE_PATCH_FRACTION_THRESHOLD)}"
                )

        for defect in reliability_defects:
            blockers.append(
                f"{_defect_label(defect)} is below the reliability limit "
                f"{_fmt_number(RELIABILITY_DEFECT_SCORE)}"
            )
        for defect in completeness_defects:
            blockers.append(
                f"{_defect_label(defect)} is below the completeness limit "
                f"{_fmt_number(COMPLETENESS_DEFECT_SCORE)}"
            )

        unverified = list(missing)
        if fraction is None:
            unverified.append("unreliable_patch_fraction")
        for metric_id in _unavailable_metric_ids(context):
            if metric_id not in unverified:
                unverified.append(metric_id)

        return _StopAssessment(
            complete=not missing and not blockers,
            missing=tuple(missing),
            blockers=tuple(blockers),
            claims=tuple(claims),
            verified=tuple(verified),
            undone=undone,
            unknown_frontier_count=None if free_unknown is None else int(round(free_unknown)),
            unverified=tuple(unverified[:8]),
        )

    # -- candidate features -------------------------------------------------
    def _features(
        self,
        context: ScanContext,
        candidates: Sequence[CandidateProposal],
        defect_ids: set[str],
    ) -> dict[str, _CandidateFeatures]:
        gains = [_total_gain(candidate) for candidate in candidates]
        max_gain = max(gains) if gains else 0.0
        origin = _pose_translation(context.camera_pose_world_optical)
        distances: list[float] = []
        for candidate in candidates:
            position = _pose_translation(getattr(candidate, "camera_pose_world_optical", None))
            distances.append(0.0 if origin is None or position is None else _distance(origin, position))
        max_cost = max(distances) if distances else 0.0

        features: dict[str, _CandidateFeatures] = {}
        for candidate, gain, cost in zip(candidates, gains, distances):
            if candidate.feasible is True:
                risk = 0.0
            elif candidate.feasible is False:
                risk = 1.0
            else:
                risk = 0.5
            quality_priority = 1.0 if _targets_defect(candidate, defect_ids) else 0.0
            normalized_gain = gain / max_gain if max_gain > 0.0 else 0.0
            normalized_cost = cost / max_cost if max_cost > 0.0 else 0.0
            utility = self.weights.utility_score(
                candidate,
                quality_priority=quality_priority,
                normalized_gain=normalized_gain,
                normalized_motion_cost=normalized_cost,
                execution_risk=risk,
            )
            features[candidate.candidate_id] = _CandidateFeatures(
                candidate=candidate,
                utility=utility,
                normalized_gain=normalized_gain,
                normalized_motion_cost=normalized_cost,
                execution_risk=risk,
                quality_priority=quality_priority,
            )
        return features

    # -- exploration signal -------------------------------------------------
    @staticmethod
    def _exploration_active(context: ScanContext) -> bool:
        """True when a frontier/direction signal says there is more surface.

        ``free_unknown_frontier_voxels`` is deliberately not used: free space
        can stay "unknown" forever outside the scanned surface, so it would
        keep the agent exploring after the object is finished.
        """

        for name in ("unexplored_direction_fraction", "surface_frontier_voxels"):
            value = _aggregate(context, name)[0]
            if value is not None and value > 0.0:
                return True
        return False


@dataclass(frozen=True)
class _StopAssessment:
    complete: bool
    missing: tuple[str, ...]
    blockers: tuple[str, ...]
    claims: tuple[EvidenceClaim, ...]
    verified: tuple[str, ...]
    undone: float | None
    unknown_frontier_count: int | None
    unverified: tuple[str, ...]


# ---------------------------------------------------------------------------
# legacy local-greedy adapter
# ---------------------------------------------------------------------------


class LegacyGreedyPolicy:
    """Wrap the existing local greedy planner in the decision contract.

    ``planner`` is any callable ``planner(context) -> (pose, diagnostics)``
    where ``pose`` is a 4x4 camera pose in world/optical convention or
    ``None``.  The adapter does not touch the robot, does not require the plan
    to be registered as a candidate, and returns the pose as a *suggestion*.
    """

    def __init__(
        self,
        planner: Callable[[ScanContext], tuple[Any, Mapping[str, Any]]],
        name: str = "legacy_greedy",
    ) -> None:
        if not callable(planner):
            raise TypeError(
                "LegacyGreedyPolicy needs a callable planner(context) -> (pose, diagnostics)"
            )
        self._planner = planner
        self.name = str(name)

    def decide(self, context: ScanContext) -> ScanDecision:
        pose, _diagnostics = self._planner(context)
        if pose is None:
            return ScanDecision(
                contract_version=VLM_CONTRACT_VERSION,
                action=ScanAction.UNCERTAIN,
                based_on_map_version=int(context.map_version),
                rationale="legacy local greedy planner returned no view",
                uncertainty_reason="legacy planner returned no view",
                agent_name=self.name,
            )
        matrix = _matrix_rows(pose)
        if matrix is None or len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError("legacy planner pose must be a 4x4 matrix")
        try:
            normalized = tuple(
                tuple(float(value) for value in row) for row in matrix
            )
        except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
            raise ValueError("legacy planner pose must be a 4x4 matrix of numbers") from exc
        if any(not math.isfinite(value) for row in normalized for value in row):
            raise ValueError("legacy planner pose contains non-finite values")
        return ScanDecision(
            contract_version=VLM_CONTRACT_VERSION,
            action=ScanAction.SELECT_VIEW,
            based_on_map_version=int(context.map_version),
            suggested_camera_pose_world_optical=normalized,
            claims=_claims(context, (
                ("completeness_score", None),
                ("reliability_score", None),
                ("undone_surface_fraction", None),
            )),
            rationale="legacy local greedy planner",
            agent_name=self.name,
        )


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------


def make_policy(kind: str, **kwargs: Any) -> DecisionPolicy:
    """Build a policy by name: ``"mock"`` or ``"legacy"`` (needs ``planner=``)."""

    key = str(kind).strip().lower()
    if key == "mock":
        return MockGlobalAgent(**kwargs)
    if key in ("legacy", "legacy_greedy"):
        planner = kwargs.pop("planner", None)
        if planner is None:
            raise ValueError("legacy policy requires planner=<callable>")
        return LegacyGreedyPolicy(planner, **kwargs)
    raise ValueError(f"unknown policy kind {kind!r}; expected 'mock' or 'legacy'")


__all__ = [
    "RELIABILITY_DEFECT_SCORE",
    "COMPLETENESS_DEFECT_SCORE",
    "UNRELIABLE_PATCH_FRACTION_THRESHOLD",
    "MAX_TARGET_PATCHES",
    "REQUIRED_STOP_METRICS",
    "DECISION_PRIORITY",
    "DecisionPolicy",
    "UtilityWeights",
    "MockGlobalAgent",
    "LegacyGreedyPolicy",
    "make_policy",
]
