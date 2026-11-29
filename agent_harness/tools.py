"""Read-mostly tool surface for an external agent (M3-1).

Every tool returns the same envelope::

    {"ok": bool, "data": Any | None, "error": str | None}

No tool ever raises into the agent: an internal exception is converted to
``ok=False`` with the exception text.  The interface holds *references* to the
belief map, agent state and persistent memory but never mutates them:

* read tools only call ``get_*`` methods (plus attribute reads such as
  ``map_version``);
* :meth:`AgentToolInterface.propose_view` records a suggestion in an internal
  list and explicitly does **not** execute anything;
* :meth:`AgentToolInterface.submit_decision` normalises and validates a
  :class:`~agent_harness.contracts.ViewDecision`, then records it as pending.
  Applying a decision stays the job of the caller (the M2-B4 runner keeps its
  own termination semantics; M3-1 only *advises*);
* :meth:`AgentToolInterface.export_snapshot` is the only tool that writes to
  disk, and it delegates that write to the belief map.

``list_candidate_views`` has no global candidate pool in M3-1 and says so
instead of inventing candidates.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable, Mapping

from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME, Transform

from .contracts import DecisionSource, RegionStatus, ValidationReport, ViewDecision
from .viewpoint import validate_view_decision, view_decision_from_wire

NO_GLOBAL_PROVIDER_REASON = "no_global_provider_in_m3_1"

_ENVELOPE_OUTPUTS = {
    "ok": "bool",
    "data": "object | null",
    "error": "string | null",
}

_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "get_map_summary",
        "description": "Global map digest: counts, bounds, estimated coverage. Never voxel arrays.",
        "inputs": {},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "MapSummary dict"},
        "read_only": True,
    },
    {
        "name": "list_regions",
        "description": "List every spatial region with its task status, optionally filtered by status.",
        "inputs": {"status": "string | null (UNKNOWN | OBSERVED | UNRESOLVED)"},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "{regions: RegionSummary[], count: int, status_filter: string | null}"},
        "read_only": True,
    },
    {
        "name": "get_region",
        "description": "One region summary by id; unknown ids return ok=false.",
        "inputs": {"region_id": "string"},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "RegionSummary dict"},
        "read_only": True,
    },
    {
        "name": "get_observation_history",
        "description": "Most recent observation metadata, optionally restricted to one region.",
        "inputs": {"region_id": "string | null", "limit": "int >= 1 (default 50)"},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "{observations: object[], count: int}"},
        "read_only": True,
    },
    {
        "name": "get_agent_state",
        "description": "Level-3 task state snapshot: counters, poses, last action and status.",
        "inputs": {},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "AgentStateSnapshot dict"},
        "read_only": True,
    },
    {
        "name": "get_last_execution",
        "description": "Last recorded action-execution result; ok=false when nothing ran yet.",
        "inputs": {},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "{last_execution_result, last_action, decision_step, motion_step}"},
        "read_only": True,
    },
    {
        "name": "list_candidate_views",
        "description": "Global candidate views. M3-1 has no global provider, so the list is empty with a reason.",
        "inputs": {},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "{candidates: [], reason: string}"},
        "read_only": True,
    },
    {
        "name": "propose_view",
        "description": "Register a suggested view for a region. Recorded only; never executed.",
        "inputs": {"region_id": "string", "camera_pose": "camera_optical->world Transform | null"},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "{proposal_id, region_id, camera_pose, executed: false}"},
        "read_only": False,
    },
    {
        "name": "submit_decision",
        "description": "Validate and normalise a ViewDecision (CONTINUE | REOBSERVE | STOP_PROPOSED); applied=false.",
        "inputs": {
            "action": "string (required)",
            "target_region": "string | null",
            "target_camera_pose": "wire pose or Transform | null",
            "map_version_used": "int | null (defaults to current map_version)",
            "rationale": "string",
            "source": "string (DecisionSource, default EXTERNAL_AGENT)",
            "decision_id": "string | null",
        },
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "normalised ViewDecision dict + applied: false"},
        "read_only": False,
    },
    {
        "name": "export_snapshot",
        "description": "Ask the belief map to write a snapshot; returns the snapshot path.",
        "inputs": {"output_dir": "string | null (defaults to <memory_root>/snapshots)"},
        "outputs": {**_ENVELOPE_OUTPUTS, "data": "{snapshot_path: string}"},
        "read_only": False,
    },
)

_ALLOWED_DECISION_FIELDS = frozenset(
    {"decision_id", "target_region", "target_camera_pose", "map_version_used", "rationale", "source"}
)


def _ok(data: Any) -> dict[str, Any]:
    return {"ok": True, "data": data, "error": None}


def _error(message: str) -> dict[str, Any]:
    return {"ok": False, "data": None, "error": str(message)}


def _tool(method: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Convert any escaped exception into the standard ``ok=false`` envelope."""

    @functools.wraps(method)
    def wrapper(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - agent-facing tools must not raise
            return _error(f"{type(exc).__name__}: {exc}")

    return wrapper


class AgentToolInterface:
    """Uniform, side-effect-free tool surface over belief / state / memory."""

    def __init__(self, *, belief=None, state=None, memory=None, renderer=None) -> None:
        self._belief = belief
        self._state = state
        self._memory = memory
        self._renderer = renderer
        self._pending_views: list[dict[str, Any]] = []
        self._pending_decisions: list[dict[str, Any]] = []
        self._proposal_counter = 0

    # -------------------------------------------------------------- catalogue
    def tool_catalog(self) -> tuple[dict[str, Any], ...]:
        """Advertise every tool with its inputs, outputs and write permission."""
        return tuple(
            {
                "name": spec["name"],
                "description": spec["description"],
                "inputs": dict(spec["inputs"]),
                "outputs": dict(spec["outputs"]),
                "read_only": bool(spec["read_only"]),
            }
            for spec in _TOOL_SPECS
        )

    # ------------------------------------------------------------- read tools
    @_tool
    def get_map_summary(self) -> dict[str, Any]:
        if self._belief is None:
            return _error("belief_map_not_available")
        summary = self._belief.get_map_summary()
        if summary is None:
            return _error("belief_map_returned_no_summary")
        return _ok(_as_dict(summary))

    @_tool
    def list_regions(self, *, status: str | None = None) -> dict[str, Any]:
        if self._belief is None:
            return _error("belief_map_not_available")
        filter_status: RegionStatus | None = None
        if status is not None:
            try:
                filter_status = RegionStatus(str(status).strip().upper())
            except ValueError:
                return _error(f"unknown region status: {status!r}")
        rows = [
            _as_dict(region)
            for region in self._belief.get_region_summaries()
            if filter_status is None or region.status == filter_status
        ]
        return _ok(
            {
                "regions": rows,
                "count": len(rows),
                "status_filter": None if filter_status is None else filter_status.value,
            }
        )

    @_tool
    def get_region(self, region_id: str) -> dict[str, Any]:
        if self._belief is None:
            return _error("belief_map_not_available")
        if not isinstance(region_id, str) or not region_id.strip():
            return _error("region_id must be a non-empty string")
        try:
            region = self._belief.get_region_summary(region_id)
        except KeyError:
            return _error(f"unknown region_id: {region_id!r}")
        if region is None:
            return _error(f"unknown region_id: {region_id!r}")
        return _ok(_as_dict(region))

    @_tool
    def get_observation_history(self, *, region_id: str | None = None, limit: int = 50) -> dict[str, Any]:
        if region_id is not None and (not isinstance(region_id, str) or not region_id.strip()):
            return _error("region_id must be a non-empty string or null")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            return _error("limit must be an integer >= 1")

        source = self._history_source()
        if source is None:
            return _error("no_observation_history_source")
        records = source.get_observation_history(region_id=region_id)
        rows: list[dict[str, Any]] = []
        for record in records:
            if isinstance(record, Mapping):
                rows.append(dict(record))
            elif hasattr(record, "as_dict"):
                rows.append(dict(record.as_dict()))
            else:
                raise TypeError(f"observation history entry is not a mapping: {type(record).__name__}")
        rows = rows[-int(limit) :]
        return _ok({"observations": rows, "count": len(rows), "region_id": region_id, "limit": int(limit)})

    @_tool
    def get_agent_state(self) -> dict[str, Any]:
        if self._state is None:
            return _error("agent_state_not_available")
        return _ok(_as_dict(self._state.snapshot()))

    @_tool
    def get_last_execution(self) -> dict[str, Any]:
        if self._state is None:
            return _error("agent_state_not_available")
        snapshot = self._state.snapshot()
        result = getattr(snapshot, "last_execution_result", None)
        if result is None:
            return _error("no_execution_recorded")
        return _ok(
            {
                "last_execution_result": dict(result),
                "last_action": None if getattr(snapshot, "last_action", None) is None else dict(snapshot.last_action),
                "decision_step": int(getattr(snapshot, "decision_step", 0)),
                "motion_step": int(getattr(snapshot, "motion_step", 0)),
            }
        )

    @_tool
    def list_candidate_views(self) -> dict[str, Any]:
        return _ok({"candidates": [], "reason": NO_GLOBAL_PROVIDER_REASON})

    # ------------------------------------------------------- write-ish tools
    @_tool
    def propose_view(self, region_id: str, camera_pose=None) -> dict[str, Any]:
        if not isinstance(region_id, str) or not region_id.strip():
            return _error("region_id must be a non-empty string")
        if camera_pose is not None:
            if not isinstance(camera_pose, Transform):
                return _error("camera_pose must be a Transform or None")
            if camera_pose.from_frame != CAMERA_OPTICAL_FRAME or camera_pose.to_frame != WORLD_FRAME:
                return _error(
                    "camera_pose must map camera_optical -> world, got "
                    f"{camera_pose.from_frame} -> {camera_pose.to_frame}"
                )
        self._proposal_counter += 1
        proposal = {
            "proposal_id": f"prop_{self._proposal_counter:06d}",
            "region_id": region_id,
            "camera_pose": None if camera_pose is None else camera_pose.as_dict(),
            "executed": False,
        }
        self._pending_views.append(proposal)
        return _ok(dict(proposal))

    @_tool
    def submit_decision(self, action: str, **kwargs: Any) -> dict[str, Any]:
        if not isinstance(action, str) or not action.strip():
            return _error("action must be a non-empty string")
        unknown = sorted(set(kwargs) - _ALLOWED_DECISION_FIELDS)
        if unknown:
            return _error(f"unsupported decision fields: {unknown}")

        payload: dict[str, Any] = dict(kwargs)
        payload["action"] = action
        payload.setdefault("decision_id", f"dec_{len(self._pending_decisions) + 1:06d}")
        payload.setdefault("rationale", "")
        payload.setdefault("source", DecisionSource.EXTERNAL_AGENT.value)
        if "map_version_used" not in payload:
            if self._belief is None:
                return _error("map_version_used is required when no belief map is available")
            payload["map_version_used"] = int(getattr(self._belief, "map_version", 0))

        try:
            decision: ViewDecision = view_decision_from_wire(payload)
        except (TypeError, ValueError) as exc:
            return _error(f"invalid decision: {exc}")

        report: ValidationReport = validate_view_decision(
            decision, belief_map=self._belief, agent_state=self._state_snapshot()
        )
        if not report.ok:
            joined = "; ".join(report.issues) if report.issues else "validation failed"
            return {"ok": False, "data": report.as_dict(), "error": f"decision rejected: {joined}"}

        normalised = {**decision.as_dict(), "applied": False}
        self._pending_decisions.append(normalised)
        return _ok(normalised)

    @_tool
    def export_snapshot(self, output_dir=None) -> dict[str, Any]:
        if self._belief is None:
            return _error("belief_map_not_available")
        target = output_dir
        if target is None:
            root = self._memory_root()
            if root is None:
                return _error("output_dir is required when no persistent memory root is available")
            target = Path(root) / "snapshots"
        snapshot_path = self._belief.export_snapshot(target)
        if snapshot_path is None:
            return _error("belief_map_did_not_return_a_snapshot_path")
        return _ok({"snapshot_path": str(snapshot_path)})

    # ----------------------------------------------------------- introspection
    def describe(self) -> dict[str, Any]:
        """Stable summary of the tool surface and connected backends."""
        catalog = self.tool_catalog()
        return {
            "tool_count": len(catalog),
            "tools": [spec["name"] for spec in catalog],
            "read_only_tools": [spec["name"] for spec in catalog if spec["read_only"]],
            "write_tools": [spec["name"] for spec in catalog if not spec["read_only"]],
            "backends": {
                "belief": self._belief is not None,
                "state": self._state is not None,
                "memory": self._memory is not None,
                "renderer": self._renderer is not None,
            },
            "pending_view_proposals": len(self._pending_views),
            "pending_decisions": len(self._pending_decisions),
        }

    # ---------------------------------------------------------------- private
    def _history_source(self):
        for candidate in (self._belief, self._memory):
            if candidate is None:
                continue
            if callable(getattr(candidate, "get_observation_history", None)):
                return candidate
        return None

    def _state_snapshot(self):
        if self._state is None:
            return None
        try:
            return self._state.snapshot()
        except Exception:  # noqa: BLE001 - validation degrades to "unknown state"
            return None

    def _memory_root(self):
        if self._memory is None:
            return None
        for attribute in ("root", "memory_root", "root_dir"):
            value = getattr(self._memory, attribute, None)
            if value is not None:
                return value
        return None


def _as_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "as_dict"):
        return dict(value.as_dict())
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"expected an as_dict() object or a mapping, got {type(value).__name__}")
