"""Runtime stale-decision protection.

The guard compares the version vector a decision was made from against the live
vector at validation time.  It never mutates the published snapshot: a rejection
is written as a :class:`StaleReport` plus a decision-attempt record by the loop.

Policy (Batch 2A M2-D):
* every compared version must be ``AVAILABLE`` on both sides, otherwise the
  result is ``UNKNOWN`` (fail-closed, action ``STOP_UNCERTAIN``);
* any mismatch is ``STALE`` and asks for a rebuild (bounded by
  ``stale_rebuild_limit``, default 2);
* only a full match is ``FRESH`` and may be executed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .config import VersioningConfig
from .contracts import (
    AVAILABLE,
    FRESH,
    STALE,
    UNKNOWN,
    StaleReport,
    VersionVector,
)

COMPARED_NAMES = (
    "map_content_version",
    "env_content_version",
    "state_version",
    "evidence_version",
    "candidate_pool_version",
)

CODE_FOR_VERSION = {
    "map_content_version": "stale_map",
    "env_content_version": "stale_environment",
    "state_version": "stale_robot_state",
    "evidence_version": "stale_evidence",
    "candidate_pool_version": "stale_candidate_pool",
}


@dataclass(frozen=True)
class DecisionBasis:
    snapshot_id: str
    versions: VersionVector
    state_fingerprint: str | None = None
    evidence_signature: str | None = None


def basis_from_snapshot(snapshot: Mapping[str, Any]) -> DecisionBasis | None:
    """Extract a basis from a snapshot dict (``versions`` + metadata)."""

    try:
        versions_payload = snapshot["versions"]
        entries: dict[str, Any] = {}
        from .contracts import VersionEntry

        for name, payload in versions_payload.items():
            entries[name] = VersionEntry(
                value=payload.get("value"),
                semantics=payload.get("semantics", ""),
                detection=payload.get("detection", ""),
                availability=payload.get("availability", AVAILABLE),
            )
        vector = VersionVector(**entries)
    except Exception:
        return None
    fingerprint = snapshot.get("state_fingerprint") or {}
    return DecisionBasis(
        snapshot_id=str(snapshot.get("snapshot_id", "")),
        versions=vector,
        state_fingerprint=fingerprint.get("digest"),
    )


class StaleDecisionGuard:
    def __init__(self, config: VersioningConfig) -> None:
        self.config = config
        self.rebuild_limit = max(0, int(config.stale_rebuild_limit))

    def check(
        self,
        *,
        basis: DecisionBasis,
        current_snapshot_id: str,
        live_versions: VersionVector,
        live_state_fingerprint: str | None,
        decision_step: int,
        rebuild_count: int = 0,
    ) -> StaleReport:
        compared: dict[str, tuple[int | None, int | None]] = {}
        codes: list[str] = []
        unknown = False

        if not basis.snapshot_id or not current_snapshot_id:
            unknown = True
            codes.append("stale_state_unknown")
        elif basis.snapshot_id != current_snapshot_id:
            codes.append("stale_snapshot")

        for name in COMPARED_NAMES:
            based_entry = getattr(basis.versions, name)
            live_entry = getattr(live_versions, name)
            compared[name] = (based_entry.value, live_entry.value)
            if based_entry.availability != AVAILABLE or live_entry.availability != AVAILABLE:
                unknown = True
                codes.append("stale_state_unknown")
                continue
            if based_entry.value != live_entry.value:
                codes.append(CODE_FOR_VERSION[name])

        if basis.state_fingerprint is None or live_state_fingerprint is None:
            unknown = True
            codes.append("stale_state_unknown")
        elif basis.state_fingerprint != live_state_fingerprint:
            codes.append("stale_robot_state")

        if unknown:
            return StaleReport(
                status=UNKNOWN,
                codes=tuple(sorted(set(codes))),
                checked_at_step=int(decision_step),
                snapshot_id=basis.snapshot_id,
                compared=compared,
                action="STOP_UNCERTAIN",
            )

        if codes:
            action = "REBUILD" if int(rebuild_count) < self.rebuild_limit else "STOP_UNCERTAIN"
            return StaleReport(
                status=STALE,
                codes=tuple(sorted(set(codes))),
                checked_at_step=int(decision_step),
                snapshot_id=basis.snapshot_id,
                compared=compared,
                action=action,
            )

        return StaleReport(
            status=FRESH,
            codes=(),
            checked_at_step=int(decision_step),
            snapshot_id=basis.snapshot_id,
            compared=compared,
            action="EXECUTE",
        )

    def entry(self, report: StaleReport) -> dict[str, Any]:
        return {
            "status": report.status,
            "codes": list(report.codes),
            "action": report.action,
            "compared": {k: list(v) for k, v in report.compared.items()},
        }
