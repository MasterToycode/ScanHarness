"""Read-only session tools exposed to a VLM through function calling.

The M3-1 harness already exposes seven read-only tools to agents
(``agent_harness/tools.py``): map summary, regions, observation history, agent
state, last execution, candidate views. A *recorded* session is a frozen
snapshot tree rather than a live harness object, so this module serves the same
five read-only queries from the recorded artifacts:

    get_map_summary        <- snapshot.target_map / environment_map / task_state
    get_patch_quality      <- snapshot.reconstruction_evidence.evidence_index
    get_frontiers          <- snapshot.reconstruction_evidence.frontier
    get_candidate_views    <- snapshot.candidate_views
    get_robot_state        <- snapshot.robot_state

Nothing here can move the robot: every handler reads a dict. The registry is the
only path the model has to these numbers, which is what keeps a hallucinated
patch id or candidate id from ever reaching the executor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

TOOL_REGISTRY_VERSION = "m4-1.session-tools.1"


class ToolError(ValueError):
    """Raised for an unknown tool or invalid arguments."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, Any]

    def as_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


@dataclass
class ToolCallRecord:
    name: str
    arguments: Mapping[str, Any]
    latency_ms: float
    ok: bool
    result_chars: int
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": dict(self.arguments),
            "latency_ms": round(self.latency_ms, 3),
            "ok": self.ok,
            "result_chars": self.result_chars,
            "error": self.error,
        }


def _round(value: Any, digits: int = 4) -> Any:
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    return value


def _evidence_index(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    evidence = snapshot.get("reconstruction_evidence") or {}
    index = evidence.get("evidence_index")
    return dict(index) if isinstance(index, Mapping) else {}


def _patch_rows(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for _ref, record in _evidence_index(snapshot).items():
        if not isinstance(record, Mapping):
            continue
        patch_id = record.get("target_patch_id")
        if not patch_id:
            continue
        bucket = rows.setdefault(str(patch_id), {"patch_id": str(patch_id)})
        kind = str(record.get("evidence_type"))
        if record.get("available") is False:
            bucket[f"{kind}__unavailable"] = record.get("unavailable_reason")
            continue
        bucket[kind] = _round(record.get("value"))
    return list(rows.values())


class SessionToolRegistry:
    """Five read-only queries over one frozen ScanStateSnapshot."""

    def __init__(self, snapshot: Mapping[str, Any]) -> None:
        if not isinstance(snapshot, Mapping):
            raise TypeError("snapshot must be a mapping")
        self.snapshot = snapshot
        self.audit: list[ToolCallRecord] = []
        self._handlers: dict[str, Callable[[Mapping[str, Any]], Any]] = {
            "get_map_summary": self._map_summary,
            "get_patch_quality": self._patch_quality,
            "get_frontiers": self._frontiers,
            "get_candidate_views": self._candidate_views,
            "get_robot_state": self._robot_state,
        }

    # -- specs ---------------------------------------------------------

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                "get_map_summary",
                "Global map summary: accumulated points, done/free/frontier voxels, "
                "estimated coverage (NOT GT), region status counts, environment occupancy, "
                "and remaining budget. Use before deciding whether to keep scanning.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                "get_patch_quality",
                "Per-patch reconstruction quality from the evidence index. Returns the "
                "worst patches first (lowest completeness_score). Optionally pass a "
                "patch_id to inspect one patch.",
                {
                    "type": "object",
                    "properties": {
                        "patch_id": {"type": "string", "description": "exact patch id, e.g. p_15_9_7"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                "get_frontiers",
                "Surface and free-unknown frontier bins with voxel counts and centroids. "
                "These are the places where the map stops being known.",
                {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["surface", "unknown", "both"], "default": "both"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 6},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                "get_candidate_views",
                "Feasible camera candidates with predicted surface/free gains and motion "
                "cost. These are the ONLY legal candidate_id values for SELECT_VIEW.",
                {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 40, "default": 10},
                        "source": {
                            "type": "string",
                            "description": "optional filter, e.g. reliability_review, under_sampled_fill, direction_gap, frontier_expand",
                        },
                        "feasible_only": {"type": "boolean", "default": True},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                "get_robot_state",
                "Robot base/camera poses, joint positions, execution status and which "
                "sensor quantities are unavailable. Read-only; no control is possible.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
        ]

    def as_openai_tools(self) -> list[dict[str, Any]]:
        return [spec.as_openai() for spec in self.specs()]

    # -- dispatch ------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        handler = self._handlers.get(name)
        if handler is None:
            raise ToolError(f"unknown tool: {name}")
        args = dict(arguments or {})
        started = time.perf_counter()
        try:
            result = handler(args)
        except ToolError as exc:
            self.audit.append(
                ToolCallRecord(name, args, (time.perf_counter() - started) * 1000.0, False, 0, str(exc))
            )
            raise
        latency = (time.perf_counter() - started) * 1000.0
        self.audit.append(
            ToolCallRecord(name, args, latency, True, len(str(result)))
        )
        return result

    # -- handlers ------------------------------------------------------

    def _map_summary(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        snapshot = self.snapshot
        target = snapshot.get("target_map") or {}
        env = snapshot.get("environment_map") or {}
        regions = list(target.get("observed_regions") or ())
        counts: dict[str, int] = {}
        for region in regions:
            key = str(region.get("status"))
            counts[key] = counts.get(key, 0) + 1
        history = snapshot.get("agent_history") or {}
        progress = history.get("exploration_progress") or {}
        return {
            "target_map": {
                "accumulated_points": target.get("accumulated_points"),
                "surface_voxels_done": target.get("done_voxels"),
                "free_voxels": target.get("free_voxels"),
                "frontier_voxels": target.get("frontier_voxels"),
                "estimated_coverage__not_gt": _round(target.get("est_coverage")),
                "surface_voxels": progress.get("surface_voxels"),
                "undone_surface_fraction": _round(progress.get("undone_surface_fraction")),
                "region_status_counts": counts,
            },
            "environment_map": {
                "occupancy_summary": env.get("occupancy_summary"),
                "support_objects": env.get("support_objects"),
                "target_clearance_m": env.get("target_clearance_m"),
            },
            "task_state": snapshot.get("task_state") or {},
            "map_version": (snapshot.get("metadata") or {}).get("map_version"),
        }

    def _patch_quality(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = int(args.get("limit", 5))
        if not 1 <= limit <= 20:
            raise ToolError("limit must be within 1..20")
        rows = _patch_rows(self.snapshot)
        wanted = args.get("patch_id")
        if wanted:
            for row in rows:
                if row["patch_id"] == str(wanted):
                    return {"patch": row, "found": True}
            return {"patch": None, "found": False, "patch_id": str(wanted)}
        rows.sort(key=lambda r: (r.get("completeness_score") is None, r.get("completeness_score", 1.0)))
        return {"patches": rows[:limit], "total_patches": len(rows), "sorted_by": "completeness_score asc"}

    def _frontiers(self, args: Mapping[str, Any]) -> dict[str, Any]:
        kind = str(args.get("kind", "both"))
        if kind not in {"surface", "unknown", "both"}:
            raise ToolError("kind must be surface|unknown|both")
        limit = int(args.get("limit", 6))
        if not 1 <= limit <= 20:
            raise ToolError("limit must be within 1..20")
        block = (self.snapshot.get("reconstruction_evidence") or {}).get("frontier") or {}
        out: dict[str, Any] = {}
        for key, label in (("surface_frontiers", "surface"), ("unknown_frontiers", "unknown")):
            if kind in {label, "both"}:
                out[label] = [
                    {
                        "frontier_id": item.get("frontier_id"),
                        "count": item.get("count"),
                        "centroid_world_m": _round(item.get("centroid_world_m")),
                        "patch_ids": list(item.get("patch_ids") or ()),
                    }
                    for item in list(block.get(key) or ())[:limit]
                ]
        out["counts"] = {
            "surface_bins": block.get("surface_bin_count"),
            "unknown_bins": block.get("unknown_bin_count"),
            "truncated": block.get("bins_truncated"),
        }
        return out

    def _candidate_views(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = int(args.get("limit", 10))
        # Clamp: a 40-candidate dump costs ~14k characters (~6k tokens) and the
        # model does not need that many to choose one. 15 keeps the tail visible
        # without letting a single tool call dominate the context.
        if not 1 <= limit <= 40:
            raise ToolError("limit must be within 1..40")
        limit = min(limit, 15)
        feasible_only = bool(args.get("feasible_only", True))
        source = args.get("source")
        view = self.snapshot.get("candidate_views") or {}
        items = list(view.get("candidate_list") or ())
        selected = []
        for cand in items:
            if feasible_only and cand.get("feasible") is not True:
                continue
            if source and str(cand.get("source")) != str(source):
                continue
            pose = cand.get("camera_pose_world_optical") or ()
            position = None
            if len(pose) >= 4 and len(pose[0]) >= 3:
                position = _round([pose[0][3], pose[1][3], pose[2][3]])
            selected.append(
                {
                    "candidate_id": cand.get("candidate_id"),
                    "source": cand.get("source"),
                    "predicted_surface_gain": cand.get("predicted_surface_gain"),
                    "predicted_free_unknown_gain": cand.get("predicted_free_unknown_gain"),
                    "predicted_total_gain": cand.get("predicted_total_gain"),
                    "motion_cost": _round(cand.get("motion_cost")),
                    "target_patch_ids": list(cand.get("target_patch_ids") or ()),
                    "camera_position_world_m": position,
                    "feasible": cand.get("feasible"),
                    "feasibility_reason": cand.get("feasibility_reason"),
                }
            )
        selected.sort(key=lambda c: float(c.get("predicted_total_gain") or 0.0), reverse=True)
        return {
            "total_candidates": view.get("candidate_count"),
            "returned": len(selected[:limit]),
            "candidates": selected[:limit],
        }

    def _robot_state(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        robot = self.snapshot.get("robot_state") or {}
        base = robot.get("base_pose") or {}
        camera = robot.get("camera") or {}
        arm = robot.get("arm") or {}
        cam_pose = camera.get("pose_world_optical") or ()
        cam_position = None
        if len(cam_pose) >= 4 and len(cam_pose[0]) >= 3:
            cam_position = _round([cam_pose[0][3], cam_pose[1][3], cam_pose[2][3]])
        return {
            "base_position_world_m": _round(base.get("position_m")),
            "base_yaw_rad": _round(base.get("yaw_rad")),
            "camera_position_world_m": cam_position,
            "camera_observation_valid": camera.get("observation_valid"),
            "camera_depth_valid_ratio": _round(camera.get("depth_valid_ratio")),
            "joint_positions_rad": _round(arm.get("joint_positions_rad")),
            "joint_limit_margin_rad": _round(arm.get("joint_limit_margin_rad")),
            "execution_status": robot.get("execution_status"),
            "unavailable": list(robot.get("unavailable") or ()),
        }


def registry_for(snapshot: Mapping[str, Any]) -> SessionToolRegistry:
    return SessionToolRegistry(snapshot)
