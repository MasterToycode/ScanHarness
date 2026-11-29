"""Coarse-to-fine stage policy: geometric coarse sweep, then real VLM planning.

The coarse stage is deliberately *not* a fixed route and *not* a completion
claim.  It ranks the candidate pool by region novelty and predicted gain until
the global model has multi-view evidence (or a hard step cap is reached), then
hands control to the existing real-VLM global policy.  Every fine decision still
goes through the unchanged validator/executor/CompletionGate path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .decisions import DecisionAction, DecisionActionSpec, ScanDecisionV2, make_decision


@dataclass(frozen=True)
class CoarseToFineConfig:
    """Stage-transition knobs.  Engineering defaults, not completion thresholds."""

    min_coarse_captures: int = 6
    min_coarse_regions: int = 6
    min_coarse_bands: int = 2
    max_coarse_steps: int = 8
    #: The frozen M2-B4 base driver fails long A* paths (4 m / 60 waypoints
    #: timed out twice in the first real pilot).  Coarse exploration therefore
    #: prefers candidates reachable within a short base move.
    max_base_move_m: float = 1.2
    #: M5 loop: FINE may hand back to COARSE when the generic region table still
    #: reports uncovered structure; bounded so the stage cannot oscillate.
    max_coarse_expansions: int = 2
    min_fine_steps_before_expand: int = 4


class CoarseToFinePolicy:
    """Wrap a real-VLM policy with a geometric coarse stage."""

    def __init__(
        self,
        inner: Any,
        *,
        config: CoarseToFineConfig | None = None,
        log: Any | None = None,
    ) -> None:
        self.inner = inner
        self.config = config or CoarseToFineConfig()
        self.name = f"coarse_to_fine[{getattr(inner, 'name', 'inner')}]"
        self._stage = "COARSE"
        self._coarse_decisions = 0
        self._fine_decisions = 0
        self._expansions = 0
        self._visited_regions: set[str] = set()
        self._log = log or (lambda _message: None)

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def call_count(self) -> int:
        return int(getattr(self.inner, "call_count", 0) or 0)

    def bind_live_context(self, context: Mapping[str, Any]) -> None:
        binder = getattr(self.inner, "bind_live_context", None)
        if callable(binder):
            binder(context)

    def reset(self, task: Mapping[str, Any] | None = None) -> None:
        self._stage = "COARSE"
        self._coarse_decisions = 0
        self._fine_decisions = 0
        self._expansions = 0
        self._visited_regions.clear()
        reset = getattr(self.inner, "reset", None)
        if callable(reset):
            reset(task)

    # ------------------------------------------------------------------ stage
    def _region_stats(
        self, snapshot: Mapping[str, Any]
    ) -> tuple[int, int, set[str]]:
        meta = dict(snapshot.get("metadata") or {})
        rows = tuple(meta.get("region_index") or ())
        observed = [row for row in rows if int(row.get("observed_surface_count", 0) or 0) > 0]
        regions = {str(row.get("region_id", "")) for row in observed}
        if any("cell" in row for row in observed):
            # Generic grid: the axial band is the cell's first index.  Legacy
            # fuselage ids are not parsed here, so aircraft behaviour is intact.
            bands = {
                f"i{int((row.get('cell') or (0,))[0])}"
                for row in observed
                if row.get("cell")
            }
        else:
            bands = {region_id.rsplit("_", 1)[0] for region_id in regions}
        return len(regions), len(bands), regions

    def _ready(self, snapshot: Mapping[str, Any]) -> bool:
        cfg = self.config
        meta = dict(snapshot.get("metadata") or {})
        readiness = meta.get("coarse_readiness")
        if isinstance(readiness, Mapping) and "ready" in readiness:
            model = dict(meta.get("coarse_model") or {})
            captures = int(model.get("captures", 0) or 0)
            self._coarse_decisions = max(self._coarse_decisions, captures)
            return bool(readiness.get("ready"))
        if self._coarse_decisions < int(cfg.min_coarse_captures):
            return False
        region_count, band_count, _ = self._region_stats(snapshot)
        return (
            region_count >= int(cfg.min_coarse_regions)
            and band_count >= int(cfg.min_coarse_bands)
        )

    def _switch_to_fine(self, reason: str) -> None:
        if self._stage != "FINE":
            self._stage = "FINE"
            self._log(f"[coarse-to-fine] entering FINE: {reason}")

    # --------------------------------------------------------------- decision
    def _candidates(self, snapshot: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
        views = snapshot.get("candidate_views") or {}
        return tuple(
            item
            for item in (views.get("candidate_list") or ())
            if isinstance(item, Mapping) and item.get("candidate_id")
        )

    @staticmethod
    def _base_xy(snapshot: Mapping[str, Any]) -> tuple[float, float] | None:
        robot = snapshot.get("robot_state") or {}
        base = robot.get("base_pose") or {}
        position = base.get("position_m") if isinstance(base, Mapping) else None
        if position is None and isinstance(base, Mapping):
            matrix = base.get("matrix_world_base")
            if matrix:
                position = [matrix[0][3], matrix[1][3]]
        if position is None:
            return None
        return float(position[0]), float(position[1])

    @staticmethod
    def _candidate_base_xy(item: Mapping[str, Any]) -> tuple[float, float] | None:
        position = item.get("base_position_m")
        if position:
            return float(position[0]), float(position[1])
        matrix = item.get("base_pose_world")
        if matrix:
            return float(matrix[0][3]), float(matrix[1][3])
        return None

    def _coarse_decision(self, snapshot: Mapping[str, Any]) -> ScanDecisionV2 | None:
        current = self._base_xy(snapshot)
        candidates = []
        for item in self._candidates(snapshot):
            feasibility = item.get("motion_feasibility") or {}
            if feasibility.get("feasible") is not True:
                continue
            gains = item.get("expected_information_gain") or {}
            regions = tuple(str(v) for v in item.get("target_region_ids") or ())
            novelty = 0 if (regions and self._visited_regions.intersection(regions)) else 1
            base_xy = self._candidate_base_xy(item)
            distance = None
            if current is not None and base_xy is not None:
                distance = ((base_xy[0] - current[0]) ** 2 + (base_xy[1] - current[1]) ** 2) ** 0.5
            candidates.append(
                (
                    novelty,
                    float(gains.get("total", 0.0) or 0.0),
                    -(distance if distance is not None else 99.0),
                    str(item.get("candidate_id")),
                    regions,
                    distance,
                )
            )
        if not candidates:
            return None
        affordable = [
            row
            for row in candidates
            if row[5] is None or row[5] <= float(self.config.max_base_move_m)
        ]
        if affordable:
            candidates = affordable
        novelty, _gain, _neg_distance, candidate_id, regions, _distance = max(
            candidates, key=lambda row: (row[0], row[1], row[2], row[3])
        )
        meta = dict(snapshot.get("metadata") or {})
        step = int(meta.get("decision_step", meta.get("step", self._coarse_decisions)))
        decision = make_decision(
            decision_id=f"coarse_s{step}_{candidate_id}",
            snapshot=snapshot,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW,
                candidate_id=candidate_id,
            ),
            reason=(
                "coarse global scan: maximise novel-region coverage before any "
                "real VLM decision; this is a stage transition, not completion"
            ),
            agent_name="coarse_global_scan",
            confidence=1.0 if novelty else 0.5,
        )
        self._visited_regions.update(regions)
        self._coarse_decisions += 1
        return decision

    def _fine_snapshot(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(snapshot)
        meta = dict(payload.get("metadata") or {})
        meta["scan_stage"] = "FINE"
        payload["metadata"] = meta
        # Keep the VLM's executable menu within the distance the frozen base
        # driver has been reliable at.  Region-level goals still work: a
        # region whose only views are far away yields no near candidate and is
        # skipped by the local NBV instead of a 2 m base move.
        current = self._base_xy(snapshot)
        views = dict(payload.get("candidate_views") or {})
        items = [item for item in (views.get("candidate_list") or ()) if isinstance(item, Mapping)]
        near = []
        for item in items:
            base_xy = self._candidate_base_xy(item)
            distance = None
            if current is not None and base_xy is not None:
                distance = ((base_xy[0] - current[0]) ** 2 + (base_xy[1] - current[1]) ** 2) ** 0.5
            if distance is None or distance <= float(self.config.max_base_move_m):
                near.append(item)
        if near:
            views["candidate_list"] = near
            views["near_base_filter"] = {
                "max_base_move_m": float(self.config.max_base_move_m),
                "kept": len(near),
                "dropped": len(items) - len(near),
            }
            payload["candidate_views"] = views
        return payload

    def _maybe_expand(self, snapshot: Mapping[str, Any]) -> bool:
        """FINE -> EXPAND_COARSE when the generic table still lacks coverage."""

        if self._expansions >= int(self.config.max_coarse_expansions):
            return False
        if self._fine_decisions < int(self.config.min_fine_steps_before_expand):
            return False
        meta = dict(snapshot.get("metadata") or {})
        readiness = meta.get("coarse_readiness")
        if not isinstance(readiness, Mapping) or readiness.get("ready") is not False:
            return False
        reasons = tuple(str(item) for item in (readiness.get("reasons") or ()))
        # A coarse budget/capture ceiling is not evidence that structure is
        # missing; expanding again would only burn steps re-entering COARSE.
        # Extent growth is the same kind of non-evidence: the object measuring
        # larger than before is *discovery*, and re-running far views does not
        # resolve it faster than continuing the fine stage (measured 2026-11-27
        # on m5_reach_fix24: one 1.515 -> 1.738 m growth flipped readiness and
        # cost ~3 decisions in a COARSE re-entry that changed nothing).
        if reasons and all(
            reason.startswith("coarse_budget_exhausted")
            or reason.startswith("insufficient_captures")
            or reason.startswith("extent_unstable")
            for reason in reasons
        ):
            return False
        coverage = meta.get("region_coverage_fraction")
        if coverage is not None and float(coverage) >= 0.85:
            return False
        self._expansions += 1
        self._stage = "COARSE"
        self._fine_decisions = 0
        self._log(
            f"[coarse-to-fine] FINE -> EXPAND_COARSE #{self._expansions}: "
            f"reasons={list(readiness.get('reasons') or ())[:3]}"
        )
        return True

    def decide(self, snapshot: Mapping[str, Any]) -> ScanDecisionV2:
        if self._stage == "FINE":
            if self._maybe_expand(snapshot):
                coarse = self._coarse_decision(snapshot)
                if coarse is not None:
                    return coarse
            self._fine_decisions += 1
            return self.inner.decide(self._fine_snapshot(snapshot))
        if self._ready(snapshot):
            self._switch_to_fine("multi-view coarse evidence reached")
            self._fine_decisions += 1
            return self.inner.decide(self._fine_snapshot(snapshot))
        coarse = self._coarse_decision(snapshot)
        if coarse is None:
            self._switch_to_fine("no feasible coarse candidate")
            self._fine_decisions += 1
            return self.inner.decide(self._fine_snapshot(snapshot))
        if self._coarse_decisions >= int(self.config.max_coarse_steps):
            self._switch_to_fine("coarse step cap reached; VLM takes over")
        return coarse


__all__ = ["CoarseToFineConfig", "CoarseToFinePolicy"]
