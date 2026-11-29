"""Active query orchestration helpers (M4-2.3B).

The HTTP tool-call loop lives in ``RealVLMPolicy._chat`` (already verified and
shared with M4-2).  This module supplies the *budget* and *audit* layer around
that loop: it caps how many queries a single decision may spend, summarises the
tool usage for the experiment metrics, and flags redundant / ineffective calls.

Keeping it separate makes the "active query has value" claim measurable without
forking the transport code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class QueryBudget:
    max_calls: int = 6
    max_result_bytes: int = 24_000
    max_seconds: float = 60.0

    def clamp(self) -> "QueryBudget":
        return QueryBudget(
            max_calls=max(1, min(12, int(self.max_calls))),
            max_result_bytes=max(2000, min(200_000, int(self.max_result_bytes))),
            max_seconds=max(1.0, min(300.0, float(self.max_seconds))),
        )


def _call_field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def summarize_tool_usage(registry: Any, *, snapshot: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return an experiment-friendly summary of the calls a policy made."""

    calls = list(getattr(registry, "calls", ()) or ())
    names: list[str] = []
    errors = 0
    total_bytes = 0
    rows: list[dict[str, Any]] = []
    seen_args: set[str] = set()
    duplicates = 0
    for record in calls:
        name = str(_call_field(record, "name", ""))
        ok = bool(_call_field(record, "ok", False))
        args = _call_field(record, "arguments", {}) or {}
        result = _call_field(record, "result", None)
        names.append(name)
        if not ok:
            errors += 1
        try:
            size = len(str(result))
        except Exception:  # noqa: BLE001
            size = 0
        total_bytes += size
        key = name + ":" + str(sorted(dict(args).items()))
        if key in seen_args and name in ("get_map_summary", "get_world_summary"):
            duplicates += 1
        seen_args.add(key)
        rows.append(
            {
                "tool": name,
                "ok": ok,
                "arguments": dict(args) if isinstance(args, Mapping) else str(args),
                "result_bytes": size,
                "map_version": (_call_field(record, "versions", {}) or {}).get("map_version"),
            }
        )
    snapshot_id = None
    if snapshot is not None:
        snapshot_id = (snapshot.get("metadata") or {}).get("snapshot_id")
    return {
        "snapshot_id": snapshot_id,
        "call_count": len(calls),
        "tools": names,
        "unique_tools": sorted(set(names)),
        "errors": errors,
        "result_bytes_total": total_bytes,
        "redundant_summary_calls": duplicates,
        "calls": rows,
        "note": "tool uses are read-only queries against the same map version as the snapshot",
    }


def tool_efficiency(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the Experiment-B metrics from one usage summary."""

    calls = int(summary.get("call_count") or 0)
    errors = int(summary.get("errors") or 0)
    return {
        "calls": calls,
        "unique_tools": len(summary.get("unique_tools") or ()),
        "error_rate": (errors / calls) if calls else 0.0,
        "redundant_rate": (
            int(summary.get("redundant_summary_calls") or 0) / calls if calls else 0.0
        ),
        "bytes_per_call": (
            int(summary.get("result_bytes_total") or 0) / calls if calls else 0.0
        ),
    }


def cap_query_budget(budget: QueryBudget, *, requested_calls: Sequence[str] | None = None) -> QueryBudget:
    clamped = budget.clamp()
    if requested_calls is not None and len(requested_calls) > clamped.max_calls:
        return replace_budget(clamped, max_calls=len(requested_calls))
    return clamped


def replace_budget(budget: QueryBudget, **changes: Any) -> QueryBudget:
    data = {
        "max_calls": budget.max_calls,
        "max_result_bytes": budget.max_result_bytes,
        "max_seconds": budget.max_seconds,
    }
    data.update(changes)
    return QueryBudget(**data)
