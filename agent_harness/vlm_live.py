"""Real DeepSeek policy + live world tools for M4-2.

This module connects the *live* Isaac scan loop to the DeepSeek chat-completions
API. It is deliberately additive: the frozen contracts (``ScanStateSnapshot``,
``ScanDecisionV2``, ``DecisionValidator``, the MotionBackend protocol) are used
as-is, and nothing here can move the robot directly. The policy only returns a
decision; the loop validates it and hands it to the existing executor.

Design notes
------------
* ``LiveWorldToolRegistry`` reads the running world model, never a recorded
  session. Every tool response embeds the four live versions so a stale
  snapshot cannot be mistaken for the current state.
* ``RealVLMPolicy`` renders its own same-version attachments, calls the API,
  optionally runs a bounded tool loop, parses one ``ScanDecisionV2`` payload
  and returns it. Failures raise; the loop counts them and never silently
  substitutes a mock decision.
* Thinking level is a *requested* budget. Probes (``runs/m4_2_probe``) showed
  ``thinking={"type": "disabled"}`` truly removes the reasoning pass while
  ``budget_tokens`` is advisory: delivered reasoning tokens vary run to run.
  The audit record stores both requested and delivered values.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .decisions import (
    DECISION_SCHEMA_VERSION,
    ScanDecisionV2,
    control_field_hits,
)

VLM_LIVE_VERSION = "m4-2.live-vlm.1"
TOOL_REGISTRY_VERSION = "m4-2.live-tools.1"

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

#: Requested thinking configurations. ``max_tokens`` must cover reasoning plus
#: the JSON answer; a probe with ``max_tokens=2000`` returned an empty content
#: because the reasoning pass consumed the entire completion budget.
THINKING_LEVELS: dict[str, dict[str, Any]] = {
    "off": {"thinking": {"type": "disabled"}, "max_tokens": 6000},
    "low": {"thinking": {"type": "enabled", "budget_tokens": 512}, "max_tokens": 8000},
    "high": {"thinking": {"type": "enabled", "budget_tokens": 4096}, "max_tokens": 12000},
    "max": {"thinking": {"type": "enabled", "budget_tokens": 16384}, "max_tokens": 26000},
}

IMAGE_KINDS: tuple[str, ...] = (
    "rgb",
    "pointcloud_views",
    "completeness_heatmap",
    "candidate_distribution",
    "frontier_distribution",
)

#: Images that actually travel with a prompt (M5 prompt slimming, 2026-11-30).
#: Two, not five: the aircraft_full GPT-6.1-sol run measured ~30k prompt tokens
#: per decision, and the completeness/reliability/frontier renders only restated
#: numbers the text summary already carries.  The RGB frame shows what the wrist
#: camera sees now; the candidate distribution shows where the next view could
#: go.  ``IMAGE_KINDS`` stays the renderer's full vocabulary.
PROMPT_IMAGE_KINDS: tuple[str, ...] = ("rgb", "candidate_distribution")

#: Hard cap on the user-message text (~15k token at the chars/4 estimate).
#: Above it ``_trim_prompt_body`` trims in a fixed order: history, then region
#: rows, then candidate rows.  Candidate id/feasibility/gain are never clipped.
MAX_PROMPT_CHARS = 60_000

SYSTEM_PROMPT = """You are the high-level policy of a 3D scanning robot.

You receive one snapshot of the robot's live spatial memory: a target
reconstruction map (surface voxels, quality evidence), a global environment map,
the robot/sensor state, the reconstruction evidence, and a list of candidate
camera views that were already checked for IK reachability and base path
feasibility. Images are same-version renders of that snapshot.

Your job: choose the next high-level observation action. You can only pick an
existing candidate view (SELECT_VIEW), request a re-observation of named bad
patches (REVISIT_REGION), ask the harness to widen candidate generation
(EXPAND_CANDIDATES), recommend stopping (STOP_COMPLETE), or report that you are
blocked (STOP_BLOCKED). You must never output joint angles, wheel speeds,
velocities, trajectories or any low-level control command.

Rules:
1. Reply with ONE JSON object and nothing else.
2. `based_on` must copy snapshot_id, map_version and evidence_version exactly.
3. `action.type` is one of SELECT_VIEW, REVISIT_REGION, EXPAND_CANDIDATES,
   STOP_COMPLETE, STOP_BLOCKED.
4. SELECT_VIEW requires `action.candidate_id` naming a candidate in the
   snapshot whose `feasible` is true (or null/unchecked, never false).
5. REVISIT_REGION requires `action.target_patch_ids` copied from
   `target_map.patches` and at least one feasible candidate for those patches.
6. EXPAND_CANDIDATES needs target_region_ids / target_frontier_ids /
   requested_view_directions and a reason; never a camera pose.
7. STOP_COMPLETE requires completeness="sufficient", reliability
   "reliable" or "partially_reliable", stop_recommendation=true, and
   evidence_refs citing both a completeness and a reliability id.
8. STOP_BLOCKED is NOT completion: set blocked_reason plus failed_candidate_ids
   or recovery_conditions, and keep stop_recommendation=false.
9. `evidence_refs` may only contain ids listed in `evidence_refs_available`.
10. `reason` must cite concrete numbers from the snapshot, not vague claims.
11. `action_menu.available` is the authoritative set of action types this
    snapshot can execute; choose a type from it only. A type under
    `unavailable` has no target in this snapshot and will be rejected. Copy
    target ids only from candidate rows, `region_index` and `target_map`.

Progress is measured by predicted *surface* gain (new target surface voxels).
`predicted_free_unknown_gain` counts unknown free space, which is exploration
value but NOT new target surface; do not treat a large free-space count as
reconstruction progress. Prefer candidates whose surface gain addresses the
worst-quality or least-observed patches, and avoid repeating a view that already
failed. If a stop is denied, the missing evidence will reappear in the next
snapshot; continue scanning instead of repeating your stop.

Answer shape:
{
  "schema_version": "m3-2.2.decision.1",
  "decision_id": "vlm_step000",
  "based_on": {"snapshot_id": "...", "map_version": 0, "evidence_version": 0},
  "reconstruction_assessment": {
    "completeness": "insufficient|sufficient|unknown",
    "geometry_reliability": "reliable|partially_reliable|unreliable|unknown",
    "exploration_status": "active|saturated|blocked|unknown",
    "structural_understanding": "sufficient|uncertain|unknown"
  },
  "action": {"type": "SELECT_VIEW", "candidate_id": "...",
             "target_patch_ids": [], "target_frontier_ids": [],
             "target_region_ids": [], "motion_cost": 0.0},
  "evidence_refs": ["completeness.completeness_score.aggregate"],
  "stop_recommendation": false,
  "reason": "...",
  "agent_name": "deepseek_vlm",
  "confidence": 0.0
}"""


class StaleSnapshotError(RuntimeError):
    """The snapshot handed to the policy no longer matches the live world."""


def load_api_key(env_var: str = "DEEPSEEK_API_KEY") -> tuple[str, str]:
    """Return ``(key, source)`` without ever logging the key itself.

    Order: explicit environment variable, then the DSH credential store
    (``~/.dsh/.credentials.yaml`` -> ``refs.<name>``). The source string is safe
    to record; the key is not.
    """

    value = os.environ.get(env_var)
    if value and value.strip():
        return value.strip(), f"env:{env_var}"
    path = pathlib.Path.home() / ".dsh" / ".credentials.yaml"
    if path.exists():
        try:
            import yaml

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            refs = data.get("refs") or {}
            candidate = refs.get(env_var)
            if candidate and str(candidate).strip():
                return str(candidate).strip(), "dsh-credential-store"
        except Exception:  # noqa: BLE001 - fall through to the explicit error
            pass
    raise RuntimeError(
        f"{env_var} is not set and no credential was found in ~/.dsh/.credentials.yaml"
    )


# --------------------------------------------------------------------- tools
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
    ok: bool
    result: Any = None
    error: str | None = None
    versions: Mapping[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": dict(self.arguments),
            "ok": bool(self.ok),
            "error": self.error,
            "versions": dict(self.versions),
        }


class ToolError(RuntimeError):
    """The model asked for an unknown tool or supplied bad arguments."""


def _versions(world: Any) -> dict[str, int]:
    return {
        "map_version": int(getattr(world, "map_version", -1)),
        "env_version": int(getattr(world, "env_version", -1)),
        "state_version": int(getattr(world, "state_version", -1)),
        "evidence_version": int(getattr(world, "evidence_version", -1)),
    }


def _int0(value: Any) -> int:
    """Coerce a possibly-missing count to an int (tools must not crash)."""

    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _patch_flat_indices(evidence: Any, patch_id: str):
    """Best-effort patch -> flat voxel indices via the patch index (or None)."""

    if not patch_id or evidence is None:
        return None
    index = getattr(evidence, "patch_index", None)
    if index is None or not hasattr(index, "flat_indices"):
        return None
    try:
        return index.flat_indices(str(patch_id))
    except Exception:  # noqa: BLE001
        return None


def _grid_map(target_map: Any):
    """The VoxelMap that owns ``lo``/``dims``/``res`` for flat-index geometry.

    ``harness.belief.target_map`` is a ``VoxelMap``; a ``TargetEnvMap`` wrapper
    exposes ``dims``/``res`` but keeps the grid origin on its ``target`` map.
    """

    if target_map is None:
        return None
    for candidate in (target_map, getattr(target_map, "target", None)):
        if candidate is None:
            continue
        if all(hasattr(candidate, name) for name in ("lo", "dims", "res")):
            return candidate
    return None


def _flat_centres(grid_map: Any, flat: Any, limit: int) -> list[list[float]]:
    """World centres of flat target-map voxels, evenly strided, capped at ``limit``.

    ``flat`` uses the map convention ``ix*dny + iy*dz + iz`` (``dny =
    dims[1]*dims[2]``) -- the same indices :meth:`SurfacePatchIndex.flat_indices`
    returns (``agent_harness/evidence/patches.py``) -- and the centre is
    ``lo + (ijk + 0.5) * res`` like ``VoxelMap._centres``.  Kept in plain Python
    so this module's import surface stays light; the query is capped anyway.
    """

    dims = [int(v) for v in grid_map.dims]
    lo = [float(v) for v in grid_map.lo]
    res = float(grid_map.res)
    if len(dims) != 3 or len(lo) != 3 or not (res > 0.0):
        raise ValueError("target map dims/lo/res are not a usable 3-D grid")
    dz = dims[2]
    dny = dims[1] * dz
    values = [int(v) for v in flat]
    cap = max(1, int(limit))
    step = max(1, len(values) // cap)
    out: list[list[float]] = []
    for index in values[::step][:cap]:
        ix, rem = divmod(index, dny)
        iy, iz = divmod(rem, dz)
        out.append(
            [
                lo[0] + (ix + 0.5) * res,
                lo[1] + (iy + 0.5) * res,
                lo[2] + (iz + 0.5) * res,
            ]
        )
    return out


#: ``robot_state`` (``RobotSensorState.as_dict()``) fields copied into the prompt.
_ROBOT_FIELD_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("meta", ("layer", "version", "status", "source", "updated_utc")),
    (
        "base_pose",
        ("position_m", "yaw_rad", "matrix_world_base", "linear_velocity_mps", "angular_velocity_radps"),
    ),
    (
        "arm",
        (
            "joint_positions_rad",
            "joint_velocities_radps",
            "joint_limit_margin_rad",
            "end_effector_pose_world",
        ),
    ),
    (
        "camera",
        ("pose_world_optical", "observation_valid", "frame_age_steps", "depth_valid_ratio", "timestamp_s"),
    ),
)

#: Fields the prompt must carry when the live state has them; absence is named.
_ROBOT_REQUIRED_FIELDS: tuple[tuple[str, str], ...] = (
    ("base_pose", "position_m"),
    ("base_pose", "yaw_rad"),
    ("arm", "joint_positions_rad"),
    ("arm", "end_effector_pose_world"),
    ("camera", "pose_world_optical"),
    ("camera", "observation_valid"),
)


def _present_fields(source: Any, keys: Sequence[str]) -> dict[str, Any]:
    """Copy the keys that exist and are not ``None``; never zero-fill."""

    if not isinstance(source, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in keys:
        value = source.get(key)
        if value is not None:
            out[key] = value
    return out


def _robot_prompt_block(robot: Any, meta: Mapping[str, Any]) -> dict[str, Any]:
    """Honest prompt view of the snapshot's ``robot_state`` segment.

    The segment is ``RobotSensorState.as_dict()`` written by
    ``agent_harness/world/snapshot.py``.  The previous code read the legacy
    ``sensor_state`` segment instead -- it only carries camera extrinsics and
    intrinsics, so every pose/joint key came out as ``null``.  Fields are copied
    verbatim and missing ones are omitted (never zero-filled, never a fabricated
    null array).  ``freshness`` is ``STALE`` when the robot layer version trails
    the snapshot's ``metadata.state_version``.
    """

    block: dict[str, Any] = {
        "available": False,
        "source": "robot_state",
        "freshness": "UNKNOWN",
        "state_version": None,
        "fields": {},
    }
    if not isinstance(robot, Mapping) or not robot:
        block["reason"] = "snapshot has no robot_state segment"
        return block

    state_meta = robot.get("meta") if isinstance(robot.get("meta"), Mapping) else {}
    snapshot_version = meta.get("state_version")
    state_version = state_meta.get("version")

    fields: dict[str, Any] = {}
    unavailable = [str(value) for value in (robot.get("unavailable") or ())]
    for name, keys in _ROBOT_FIELD_GROUPS:
        present = _present_fields(robot.get(name), keys)
        if present:
            fields[name] = present
    for name, key in _ROBOT_REQUIRED_FIELDS:
        if key not in (fields.get(name) or {}):
            unavailable.append(f"{name}.{key}")
    execution_status = robot.get("execution_status")
    if execution_status is not None:
        fields["execution_status"] = execution_status
    else:
        unavailable.append("execution_status")
    last_execution = robot.get("last_execution")
    if isinstance(last_execution, Mapping) and last_execution:
        fields["last_execution"] = dict(last_execution)
    pose_uncertainty = robot.get("pose_uncertainty_m")
    if pose_uncertainty is not None:
        fields["pose_uncertainty_m"] = pose_uncertainty
    consistency = robot.get("consistency")
    if isinstance(consistency, Mapping) and consistency:
        fields["consistency"] = dict(consistency)

    block["available"] = True
    block["state_version"] = state_version
    block["fields"] = fields
    block["unavailable"] = list(dict.fromkeys(unavailable))
    if state_version is None or snapshot_version is None:
        block["freshness"] = "UNKNOWN"
        block["freshness_reason"] = (
            "state_version missing: robot_state.meta.version="
            f"{state_version!r}, metadata.state_version={snapshot_version!r}"
        )
    elif int(state_version) < int(snapshot_version):
        block["freshness"] = "STALE"
        block["freshness_reason"] = (
            f"robot_state.meta.version={int(state_version)} < metadata.state_version={int(snapshot_version)}"
        )
    elif int(state_version) > int(snapshot_version):
        block["freshness"] = "UNKNOWN"
        block["freshness_reason"] = (
            f"robot_state.meta.version={int(state_version)} > metadata.state_version={int(snapshot_version)}"
        )
    else:
        block["freshness"] = "FRESH"
    return block


#: ``environment_map`` occupancy keys.  The live segment nests them under
#: ``occupancy_summary`` (``EnvironmentLayerSnapshot.as_dict()``); old/synthetic
#: snapshots may carry the same names flat at the top level.
_ENV_OCCUPANCY_KEYS: tuple[str, ...] = (
    "occupied_voxels",
    "free_voxels",
    "unknown_voxels",
    "unknown_fraction",
)

#: (prompt key, fallback key) for the workspace extent.  The live layer emits
#: the map extent as ``bounds_lo_m``/``bounds_hi_m`` and only fills
#: ``workspace_bounds_*`` when the loop passed an explicit workspace
#: (``agent_harness/world/env_map.py:342``).  When the fallback is used the
#: block says so in ``bounds_source`` instead of presenting the map extent as
#: if it were the robot's workspace.
_ENV_BOUNDS_KEYS: tuple[tuple[str, str], ...] = (
    ("workspace_bounds_lo_m", "bounds_lo_m"),
    ("workspace_bounds_hi_m", "bounds_hi_m"),
)


def _first_non_null(source: Mapping[str, Any], key: str) -> Any:
    if isinstance(source, Mapping) and source.get(key) is not None:
        return source[key]
    return None


def _candidate_new_surface(row: Mapping[str, Any]) -> Any:
    """Row-level discovery gain, else the nested gain block, else ``None``.

    The row-level ``predicted_new_surface_voxels`` mirrors
    ``predicted_surface_gain``; older snapshots only carry the nested
    ``expected_information_gain`` block.  A missing value stays ``None`` so the
    model can tell "not reported" from "zero new surface".
    """

    if not isinstance(row, Mapping):
        return None
    value = row.get("predicted_new_surface_voxels")
    if value is not None:
        return value
    gains = row.get("expected_information_gain")
    if isinstance(gains, Mapping):
        return gains.get("new_surface_voxels")
    return None


def _environment_prompt_block(env: Any) -> dict[str, Any]:
    """Flatten ``environment_map`` into the seven fields the prompt exposes.

    Real schema (real4 ``snap_024_map0025.json``): occupancy under
    ``occupancy_summary``, obstacles under ``obstacles.count``, extent under
    ``bounds_lo_m``/``bounds_hi_m``.  Flat top-level keys win when present so old
    sessions replay unchanged.  Missing quantities stay ``None`` and are named
    in ``unavailable``; they are never zero-filled.
    """

    if not isinstance(env, Mapping):
        env = {}
    occupancy = env.get("occupancy_summary")
    if not isinstance(occupancy, Mapping):
        occupancy = {}
    block: dict[str, Any] = {}
    unavailable: list[str] = []
    for key in _ENV_OCCUPANCY_KEYS:
        value = _first_non_null(env, key)
        if value is None:
            value = _first_non_null(occupancy, key)
        block[key] = value
        if value is None:
            unavailable.append(key)
    obstacle_count = _first_non_null(env, "obstacle_count")
    if obstacle_count is None:
        obstacles = env.get("obstacles")
        if isinstance(obstacles, Mapping):
            obstacle_count = _first_non_null(obstacles, "count")
        elif isinstance(obstacles, Sequence) and not isinstance(obstacles, (str, bytes, bytearray)):
            obstacle_count = len(obstacles)
    block["obstacle_count"] = obstacle_count
    if obstacle_count is None:
        unavailable.append("obstacle_count")
    bounds_sources: list[str] = []
    for prompt_key, fallback_key in _ENV_BOUNDS_KEYS:
        value = _first_non_null(env, prompt_key)
        if value is None:
            value = _first_non_null(env, fallback_key)
            if value is not None:
                bounds_sources.append("environment_map_extent")
        else:
            bounds_sources.append("explicit")
        block[prompt_key] = value
        if value is None:
            unavailable.append(prompt_key)
    if not bounds_sources:
        block["bounds_source"] = "unavailable"
    elif all(source == "explicit" for source in bounds_sources):
        block["bounds_source"] = "explicit"
    elif all(source == "environment_map_extent" for source in bounds_sources):
        block["bounds_source"] = "environment_map_extent"
    else:
        block["bounds_source"] = "mixed"
    block["unavailable"] = unavailable
    return block


#: Keys the loop backfills into ``agent_history.recent_decisions[-1]`` after fusion
#: (``scan_loop_v2._record_actual_gain``, M4-3.2 B01 cross-file contract).
_GAIN_CONTRACT_KEYS: tuple[str, ...] = (
    "actual_new_surface_voxels",
    "actual_new_free_voxels",
    "predicted_surface_gain",
    "predicted_new_surface_voxels",
    "predicted_total_gain",
    "gain_available",
)


def _discovery_error(last: Mapping[str, Any]) -> Any:
    """``predicted_new_surface_voxels - actual_new_surface_voxels`` or ``"UNKNOWN"``.

    This is a *discovery* error, not a completion error: the prediction counts
    never-observed surface the view would reveal, the actual counts surface
    voxels it did reveal.  Positive means the view over-predicted new surface;
    negative means it under-predicted.  It must never be computed as
    ``predicted_surface_gain - actual_new_surface_voxels`` — those are two
    different objectives (already-seen surface completed vs. first-time surface).

    Only computed for the single executed candidate: the loop fills the predicted
    gains from the pool entry matching the record's ``candidate_id``, so a record
    without a candidate id (or with either new-surface value missing, or
    ``gain_available`` false) cannot be scored and must not be zero-filled.
    """

    if last.get("gain_available") is False:
        return "UNKNOWN"
    if not str(last.get("candidate_id") or ""):
        return "UNKNOWN"
    actual_new = last.get("actual_new_surface_voxels")
    predicted_new = last.get("predicted_new_surface_voxels")
    if actual_new is None or predicted_new is None:
        return "UNKNOWN"
    return round(float(predicted_new) - float(actual_new), 3)


def _last_step_gain(history: Mapping[str, Any]) -> Any:
    """Per-step measured-vs-predicted gain of the last executed decision."""

    decisions = list(history.get("recent_decisions") or ())
    if not decisions or not isinstance(decisions[-1], Mapping):
        return "UNKNOWN"
    last = decisions[-1]
    if not any(key in last for key in _GAIN_CONTRACT_KEYS):
        return "UNKNOWN"
    entry: dict[str, Any] = {
        "step": last.get("step"),
        "candidate_id": last.get("candidate_id"),
    }
    for key in _GAIN_CONTRACT_KEYS:
        entry[key] = last.get(key)
    entry["discovery_error"] = _discovery_error(last)
    return entry


def _recent_gains(history: Mapping[str, Any]) -> Any:
    """``agent_history.exploration_progress`` verbatim (a dict), else ``"UNKNOWN"``."""

    progress = history.get("exploration_progress")
    if isinstance(progress, Mapping) and progress:
        return dict(progress)
    return "UNKNOWN"


#: Keys copied from a ``metadata.region_index`` row into the one canonical
#: region table.  The old prompt projected a stale whitelist (``role``,
#: ``observed_surface_fraction``, ``fine_surface_count``, ``frontier_voxel_count``,
#: ``last_visited_map_version``) whose names do not exist in the live rows, so it
#: emitted many ``null`` values while dropping fields the rows really carry.
_REGION_PROMPT_KEYS: tuple[str, ...] = (
    "region_id",
    "role",
    "status",
    "cell",
    "center",
    "bounds_lo",
    "bounds_hi",
    "observed_fraction",
    "coverage",
    "observed_surface_count",
    "expected_presence",
    "expected_confidence",
    "hypothesis_confidence",
    "evidence_source",
    "structural_hypothesis",
    "feasible_candidate_count",
    "rejected_candidate_count",
    "revisit_count",
    "fine_support_ratio",
    "level",
    "parent_region_id",
    "blocked_reason",
    "priority",
    "frontier_voxel_count",
    "done_surface_count",
    "observation_count",
    "first_observed_step",
    "last_observed_step",
    "angular_diversity",
)

#: Legacy ``target_map`` region rows use ``*_m`` bounds; map them to one name.
_LEGACY_REGION_FIELDS: tuple[tuple[str, str], ...] = (
    ("bounds_lo_m", "bounds_lo"),
    ("bounds_hi_m", "bounds_hi"),
)

#: Lower tier means more urgent: active gaps, then fine-scan, coarse, completed.
_REGION_STATUS_PRIORITY: dict[str, int] = {
    "UNOBSERVED": 0,
    "UNKNOWN": 0,
    "UNRESOLVED": 0,
    "NEEDS_FINE_SCAN": 1,
    "COARSE_OBSERVED": 2,
    "UNCERTAIN": 2,
    "WELL_RECONSTRUCTED": 3,
}

#: The old projection also capped the table at 48 rows; keep that cap after the
#: merge so one pathological run cannot blow up the request.
_MAX_REGION_ROWS_IN_PROMPT = 48

#: ``object_model.geometry`` repeats the object frame; only these fields are new.
_OBJECT_MODEL_GEOMETRY_KEYS: tuple[str, ...] = ("cell_size_m", "grid_bins")

#: ``object_model`` fields that have no duplicate copy elsewhere in the payload.
_OBJECT_MODEL_PROMPT_KEYS: tuple[str, ...] = (
    "coverage",
    "surface",
    "notes",
    "version",
    "structural_hypotheses",
)

#: ``coarse_model`` repeats ``object_frame``/``coarse_readiness``/``band_coverage``
#: verbatim; only these keys have no canonical copy elsewhere.
_COARSE_MODEL_PROMPT_KEYS: tuple[str, ...] = (
    "availability",
    "coarse_map",
    "counts_by_status",
    "region_table_version",
)

#: History records previously carried audit-only ids plus a repeated constant
#: definition; only decision-relevant fields stay in the prompt.
_HISTORY_DECISION_KEYS: tuple[str, ...] = (
    "step",
    "action",
    "candidate_id",
    "executed_candidate_id",
    "target_patch_ids",
    "target_region_ids",
    "validation_ok",
    "gain_available",
    "predicted_surface_gain",
    "predicted_new_surface_voxels",
    "predicted_total_gain",
    "actual_new_surface_voxels",
    "actual_new_free_voxels",
    "prediction_error",
    "position_error_m",
    "map_version",
    "reason",
)


def _region_sort_key(row: Mapping[str, Any]) -> tuple[int, float, float, float, str]:
    """Rank active regions: gaps first, then least observed, then most frontier."""

    status = str(row.get("status") or "")
    tier = _REGION_STATUS_PRIORITY.get(status, 2)
    observed = row.get("observed_fraction")
    if observed is None:
        observed = row.get("coverage")
    try:
        observed = float(observed) if observed is not None else (0.0 if tier == 0 else 1.0)
    except (TypeError, ValueError):
        observed = 1.0
    try:
        frontier = float(row.get("frontier_voxel_count") or 0.0)
    except (TypeError, ValueError):
        frontier = 0.0
    try:
        priority = float(row.get("priority") or 99.0)
    except (TypeError, ValueError):
        priority = 99.0
    return (tier, observed, -frontier, priority, str(row.get("region_id") or ""))


def _region_prompt_rows(meta: Mapping[str, Any], target: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Merge the three region representations into one canonical table.

    ``metadata.region_index`` (generic object grid) and
    ``target_map.observed_regions`` / ``unknown_regions`` (legacy fuselage grid)
    can name the same region; the old prompt serialised all of them plus
    ``object_model.unobserved_cells``.  Merging by ``region_id`` keeps every field
    once.  Completed ``WELL_RECONSTRUCTED`` rows are not listed: no decision
    should revisit them, and their aggregate count stays in
    ``coarse_model.counts_by_status``.
    """

    rows: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for raw in meta.get("region_index") or ():
        if not isinstance(raw, Mapping):
            continue
        region_id = str(raw.get("region_id") or "")
        if not region_id:
            continue
        row = _present_fields(raw, _REGION_PROMPT_KEYS)
        rows.append(row)
        by_id[region_id] = row
    for key in ("observed_regions", "unknown_regions"):
        for raw in target.get(key) or ():
            if not isinstance(raw, Mapping):
                continue
            region_id = str(raw.get("region_id") or "")
            if not region_id:
                continue
            present = {
                name: value
                for name, value in raw.items()
                if value is not None and name != "priority_basis"
            }
            for legacy_key, prompt_key in _LEGACY_REGION_FIELDS:
                if raw.get(legacy_key) is not None:
                    present[prompt_key] = raw[legacy_key]
                present.pop(legacy_key, None)
            row = by_id.get(region_id)
            if row is None:
                row = {"region_id": region_id, **present}
                rows.append(row)
                by_id[region_id] = row
            else:
                for name, value in present.items():
                    row.setdefault(name, value)
    object_model = meta.get("object_model")
    if isinstance(object_model, Mapping):
        for cell in object_model.get("unobserved_cells") or ():
            if not isinstance(cell, Mapping):
                continue
            row = by_id.get(str(cell.get("region_id") or ""))
            if row is None:
                continue
            for name in ("cell", "hypothesis_confidence", "evidence_source"):
                if row.get(name) is None and cell.get(name) is not None:
                    row[name] = cell[name]
    rows.sort(key=_region_sort_key)
    active = [
        row
        for row in rows
        if _REGION_STATUS_PRIORITY.get(str(row.get("status") or ""), 2) < 3
    ]
    return active[:_MAX_REGION_ROWS_IN_PROMPT]


def _history_prompt_row(record: Any) -> dict[str, Any]:
    """Trim one history record to its decision-relevant fields."""

    row = _present_fields(record, _HISTORY_DECISION_KEYS)
    if row.get("executed_candidate_id") == row.get("candidate_id"):
        row.pop("executed_candidate_id", None)
    return row


def _dedupe_history_reasons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the newest copy of an exactly repeated decision reason.

    The recorder caps reasons at 240 characters; a model that repeats the same
    rationale every step otherwise pays for that paragraph in every record.
    """

    latest: dict[str, int] = {}
    for position, row in enumerate(rows):
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason:
            continue
        previous = latest.get(reason)
        if previous is not None:
            rows[previous].pop("reason", None)
        latest[reason] = position
    return rows


#: Action vocabulary exposed in ``action_menu`` (M5 decision hygiene), in the
#: order the prompt rules introduce it.  Wording and field names live in
#: ``SYSTEM_PROMPT`` rules 3-8; the menu itself only filters availability.
_ACTION_MENU_ORDER: tuple[str, ...] = (
    "SELECT_VIEW",
    "REVISIT_REGION",
    "EXPAND_CANDIDATES",
    "STOP_COMPLETE",
    "STOP_BLOCKED",
)


def _action_menu(
    *,
    candidates: Sequence[Mapping[str, Any]],
    region_rows: Sequence[Mapping[str, Any]],
    target: Mapping[str, Any],
) -> dict[str, Any]:
    """List only the action types whose targets exist in this snapshot (M5).

    The 2026-11-30 aircraft episode spent 21 of 125 decision calls on
    ``expand_targets_missing`` / ``no_candidate_for_revisit``: the fixed menu
    invited actions the snapshot could not support.  Availability is derived
    from the same rows the prompt shows; an action without a target moves to
    ``unavailable`` with its reason, so the model may still emit it but is no
    longer told it is an option.  Only type names are listed: target ids already
    appear in ``candidates`` / ``region_index`` / ``target_map``, and repeating
    them would spend the prompt budget the model needs for decisions.
    """

    feasible = [row for row in candidates if row.get("feasible") is True]
    revisit = any(
        row.get("target_patch_ids") or row.get("target_region_ids") for row in feasible
    )
    expand = any(
        row.get("target_region_ids") or row.get("target_frontier_ids") for row in feasible
    )
    if not expand:
        expand = any(row.get("region_id") for row in region_rows) or any(
            isinstance(bin_row, Mapping) and bin_row.get("frontier_id")
            for bin_row in target.get("frontier_bins") or ()
        )
    availability = {
        "SELECT_VIEW": (
            bool(feasible),
            "no candidate row has a verified feasible=true result in this snapshot",
        ),
        "REVISIT_REGION": (
            revisit,
            "no feasible candidate serves a patch or region in this snapshot",
        ),
        "EXPAND_CANDIDATES": (
            bool(expand),
            "no region or frontier target exists in this snapshot",
        ),
        "STOP_COMPLETE": (True, ""),
        "STOP_BLOCKED": (True, ""),
    }
    available: list[str] = []
    unavailable: list[dict[str, str]] = []
    for name in _ACTION_MENU_ORDER:
        ok, why = availability[name]
        if ok:
            available.append(name)
        else:
            unavailable.append({"type": name, "reason": why})
    return {"available": available, "unavailable": unavailable}


def _trim_prompt_body(
    body: dict[str, Any], limit: int = MAX_PROMPT_CHARS
) -> tuple[str, dict[str, Any]]:
    """Serialize ``body`` under ``limit`` chars by trimming in a fixed order.

    M5 prompt slimming: history first (``_HISTORY_DECISION_KEYS`` rows are the
    least decision-critical), then the region table (``_MAX_REGION_ROWS_IN_PROMPT``
    rows), then candidate rows.  Candidate rows are the decision signal: a kept
    row always keeps its id/feasibility/gain fields, and the upstream top-ranked
    row is never dropped.  Returns the text and the audit record that
    ``request_log.json`` stores under ``trimmed``.
    """

    text = json.dumps(body, ensure_ascii=False, default=str)
    before = len(text)
    info: dict[str, Any] = {
        "limit_chars": int(limit),
        "before_chars": before,
        "after_chars": before,
        "segments": {},
    }
    if before <= limit:
        return text, info

    def recount() -> str:
        return json.dumps(body, ensure_ascii=False, default=str)

    history = body.get("history")
    if len(text) > limit and isinstance(history, dict):
        # Failed candidates go first, then the decision rows; the two newest
        # decisions are a floor because the last action is direct feedback.
        for key, caps in (
            ("failed_candidates", (4, 2, 0)),
            ("recent_decisions", (4, 3, 2)),
        ):
            rows = history.get(key)
            if not isinstance(rows, list) or not rows:
                continue
            original = len(rows)
            for cap in caps:
                if cap >= len(rows):
                    continue
                history[key] = rows[-cap:] if cap else []
                text = recount()
                if len(text) <= limit:
                    break
            if len(history[key]) != original:
                info["segments"].setdefault("history", {})[key] = {
                    "before": original,
                    "after": len(history[key]),
                }
            if len(text) <= limit:
                break

    if len(text) > limit:
        regions = body.get("region_index")
        if isinstance(regions, list) and regions:
            original = len(regions)
            for cap in (40, 32, 24, 16, 8, 0):
                if cap >= len(regions):
                    continue
                body["region_index"] = regions[:cap]
                text = recount()
                if len(text) <= limit:
                    break
            info["segments"]["region_index"] = {
                "before": original,
                "after": len(body["region_index"]),
            }

    if len(text) > limit:
        candidates = body.get("candidates")
        if isinstance(candidates, list) and candidates:
            original = len(candidates)
            for cap in (12, 10, 8, 6, 4, 2, 1):
                if cap >= len(candidates):
                    continue
                body["candidates"] = candidates[:cap]
                text = recount()
                if len(text) <= limit:
                    break
            info["segments"]["candidates"] = {
                "before": original,
                "after": len(body["candidates"]),
            }

    info["after_chars"] = len(text)
    return text, info


class LiveWorldToolRegistry:
    """Read-only tools over the *live* world model.

    Every response is stamped with the four live versions; a caller that sees a
    different stamp than its snapshot must discard the result.
    """

    def __init__(
        self,
        *,
        world: Any,
        snapshot: Mapping[str, Any],
        pool: Any = None,
        evidence: Any = None,
        belief: Any = None,
        target_map: Any = None,
        env_adapter: Any = None,
        provider: Any = None,
        failed_candidates: Sequence[Mapping[str, Any]] = (),
        decision_history: Sequence[Mapping[str, Any]] = (),
        multires: Any = None,
        candidate_limit: int = 15,
    ) -> None:
        self.world = world
        self.snapshot = snapshot
        self.pool = pool
        self.evidence = evidence
        self.belief = belief
        self.target_map = target_map if target_map is not None else getattr(belief, "target_map", None)
        self.env_adapter = env_adapter
        self.provider = provider
        self.failed_candidates = tuple(failed_candidates)
        self.decision_history = tuple(decision_history)
        self.multires = multires
        self.candidate_limit = int(candidate_limit)
        self.calls: list[ToolCallRecord] = []
        self._snapshot_versions = self._snapshot_versions()

    # -- bookkeeping -----------------------------------------------------
    def _snapshot_versions(self) -> dict[str, int]:
        meta = dict((self.snapshot or {}).get("metadata") or {})
        return {
            "map_version": int(meta.get("map_version", -1)),
            "env_version": int(meta.get("env_version", -1)),
            "state_version": int(meta.get("state_version", -1)),
            "evidence_version": int(meta.get("evidence_version", -1)),
        }

    @property
    def versions(self) -> dict[str, int]:
        return _versions(self.world)

    def audit(self) -> tuple[dict[str, Any], ...]:
        return tuple(record.as_dict() for record in self.calls)

    def _respond(self, data: Any) -> dict[str, Any]:
        return {"versions": self.versions, "data": data}

    # -- schemas ---------------------------------------------------------
    def specs(self) -> tuple[ToolSpec, ...]:
        return (
            ToolSpec(
                name="get_map_summary",
                description=(
                    "Current target-map and environment summary: voxel counts, map "
                    "version, frontier counts, estimated coverage and region counts. "
                    "Cheap; call it first if you need orientation."
                ),
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="get_patch_quality",
                description=(
                    "Quality metrics for target-surface patches, sorted from worst to "
                    "best completeness. Use it to find gaps that the summary hides."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                        "patch_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_frontiers",
                description=(
                    "Frontier bins that could yield new surface or unknown free space. "
                    "kind='surface' or 'free_unknown'."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["surface", "free_unknown", "all"]},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 24},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_candidate_views",
                description=(
                    "Candidate camera views with surface gain, free-unknown gain, motion "
                    "cost, feasibility and target patches. Serverside limit is 15."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 40},
                        "feasible_only": {"type": "boolean"},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_robot_state",
                description="Current base/arm/camera state, execution status and unavailable fields.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="get_region_evidence",
                description=(
                    "Region-level summaries (observed and unknown) with support counts "
                    "and status; use it to reason about global gaps."
                ),
                parameters={
                    "type": "object",
                    "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 48}},
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_world_summary",
                description=(
                    "One-shot world overview: target surface/unknown counts, environment "
                    "occupancy, coarse/fine multires counts, robot execution status and "
                    "remaining budget. Use it before deeper queries."
                ),
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="get_multires_summary",
                description=(
                    "Coarse (0.08 m) vs fine (0.02 m) multires counts, allocated region "
                    "fraction, version/staleness and memory. Read-only."
                ),
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            ),
            ToolSpec(
                name="get_scan_history",
                description=(
                    "Recent decisions, failed candidates and per-region observation counts "
                    "from the episode history (bounded)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 24},
                        "region_id": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="get_local_surface",
                description=(
                    "Surface samples for one region/patch: bounded voxel-centre points plus "
                    "fine multires cells when available. No GT, no full cloud."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "region_id": {"type": "string"},
                        "patch_id": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 400},
                    },
                    "additionalProperties": False,
                },
            ),
        )

    def as_openai_tools(self) -> list[dict[str, Any]]:
        return [spec.as_openai() for spec in self.specs()]

    # -- dispatch --------------------------------------------------------
    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        versions = self.versions
        try:
            data = self._dispatch(name, args)
        except ToolError as exc:
            record = ToolCallRecord(name=name, arguments=args, ok=False, error=str(exc), versions=versions)
            self.calls.append(record)
            raise
        except Exception as exc:  # noqa: BLE001 - tool errors are reported, not hidden
            record = ToolCallRecord(name=name, arguments=args, ok=False, error=f"{type(exc).__name__}: {exc}", versions=versions)
            self.calls.append(record)
            raise ToolError(f"{name} failed: {type(exc).__name__}: {exc}") from exc
        record = ToolCallRecord(name=name, arguments=args, ok=True, result=data, versions=versions)
        self.calls.append(record)
        return self._respond(data)

    def _dispatch(self, name: str, args: Mapping[str, Any]) -> Any:
        if name == "get_map_summary":
            return self._map_summary()
        if name == "get_patch_quality":
            return self._patch_quality(args)
        if name == "get_frontiers":
            return self._frontiers(args)
        if name == "get_candidate_views":
            return self._candidates(args)
        if name == "get_robot_state":
            return self._robot()
        if name == "get_region_evidence":
            return self._regions(args)
        if name == "get_world_summary":
            return self._world_summary()
        if name == "get_multires_summary":
            return self._multires_summary()
        if name == "get_scan_history":
            return self._history(args)
        if name == "get_local_surface":
            return self._local_surface(args)
        raise ToolError(f"unknown tool: {name!r}")

    def _map_summary(self) -> dict[str, Any]:
        target = getattr(self.world, "target", None)
        env = getattr(self.world, "environment", None)
        return {
            "map_version": int(getattr(self.world, "map_version", -1)),
            "env_version": int(getattr(self.world, "env_version", -1)),
            "target": {
                "surface_voxels": _int0(getattr(target, "surface_voxels", None)),
                "done_voxels": _int0(getattr(target, "done_voxels", None)),
                "free_voxels": _int0(getattr(target, "free_voxels", None)),
                "frontier_voxels": _int0(getattr(target, "frontier_voxels", None)),
                "est_coverage": getattr(target, "est_coverage", None),
                "est_coverage_note": "n_done/(n_done+n_frontier) style proxy over discovered surface, NOT GT coverage",
                "regions": _int0(getattr(target, "region_count", None)),
                "patches": _int0(getattr(target, "patch_count", None)),
                "accumulated_points": _int0(getattr(target, "accumulated_points", None)),
                "res_m": getattr(target, "res_m", None),
            },
            "environment": {
                "occupied_voxels": _int0(getattr(env, "occupied_voxels", None)),
                "free_voxels": _int0(getattr(env, "free_voxels", None)),
                "unknown_voxels": _int0(getattr(env, "unknown_voxels", None)),
                "unknown_fraction": getattr(env, "unknown_fraction", None),
                "obstacle_count": _int0(getattr(env, "obstacle_count", None)),
            },
        }

    def _patch_quality(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = int(args.get("limit", 8) or 8)
        limit = max(1, min(limit, 20))
        wanted = args.get("patch_id")
        patches = list((self.snapshot.get("target_map") or {}).get("patches") or ())
        rows = []
        for patch in patches:
            if not isinstance(patch, Mapping):
                continue
            if wanted and str(patch.get("patch_id")) != str(wanted):
                continue
            rows.append(dict(patch))
        rows.sort(key=lambda p: float(p.get("completeness_score") if p.get("completeness_score") is not None else -1.0))
        rows = rows[:limit]
        if wanted and not rows:
            return {"found": False, "patch_id": wanted, "note": "patch not present in the current snapshot (may be truncated)"}
        return {"found": True, "count": len(rows), "patches": rows}

    def _frontiers(self, args: Mapping[str, Any]) -> dict[str, Any]:
        kind = str(args.get("kind", "all"))
        limit = max(1, min(int(args.get("limit", 12) or 12), 24))
        ev = self.snapshot.get("reconstruction_evidence") or {}
        seg = ev.get("frontier") or {}
        surface = list(seg.get("surface_frontiers") or ())
        unknown = list(seg.get("unknown_frontiers") or ())
        if kind == "surface":
            rows = surface
        elif kind == "free_unknown":
            rows = unknown
        else:
            rows = surface + unknown
        rows = rows[:limit]
        return {
            "kind": kind,
            "count": len(rows),
            "surface_bins_total": seg.get("total_surface_bins"),
            "unknown_bins_total": seg.get("total_unknown_bins"),
            "truncated_in_snapshot": seg.get("bins_truncated"),
            "frontiers": rows,
        }

    def _candidates(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = max(1, min(int(args.get("limit", 10) or 10), self.candidate_limit))
        feasible_only = bool(args.get("feasible_only", False))
        rows = list((self.snapshot.get("candidate_views") or {}).get("candidate_list") or ())
        if feasible_only:
            rows = [row for row in rows if isinstance(row, Mapping) and row.get("feasible") is not False]
        out = []
        for row in rows[:limit]:
            if not isinstance(row, Mapping):
                continue
            out.append(
                {
                    "candidate_id": row.get("candidate_id"),
                    "source": row.get("source"),
                    "predicted_surface_gain": row.get("predicted_surface_gain"),
                    "predicted_new_surface_voxels": _candidate_new_surface(row),
                    "predicted_free_unknown_gain": row.get("predicted_free_unknown_gain"),
                    "predicted_total_gain": row.get("predicted_total_gain"),
                    "expected_information_gain": {
                        "surface_voxels": row.get("predicted_surface_gain"),
                        "new_surface_voxels": _candidate_new_surface(row),
                        "free_unknown_voxels": row.get("predicted_free_unknown_gain"),
                        "total": row.get("predicted_total_gain"),
                    },
                    "motion_cost": row.get("motion_cost"),
                    "feasible": row.get("feasible"),
                    "feasibility_reason": row.get("feasibility_reason"),
                    "target_patch_ids": row.get("target_patch_ids") or [],
                    "target_frontier_ids": row.get("target_frontier_ids") or [],
                    "standoff_m": row.get("standoff_m"),
                }
            )
        return {
            "count": len(out),
            "total_in_snapshot": len(rows),
            "note": (
                "server clamps limit to 15; surface_voxels is completion over "
                "already-seen surface, new_surface_voxels is first-time discovery"
            ),
            "candidates": out,
        }

    def _robot(self) -> dict[str, Any]:
        robot = getattr(self.world, "robot_sensor", None)
        if robot is None:
            return {"available": False}
        return {
            "available": True,
            "base_position_m": getattr(robot, "base_position_m", None),
            "base_yaw_rad": getattr(robot, "base_yaw_rad", None),
            "joint_positions_rad": list(getattr(robot, "joint_positions_rad", ()) or ()),
            "camera_pose_world_optical": getattr(robot, "camera_pose_world_optical", None),
            "observation_valid": getattr(robot, "observation_valid", None),
            "frame_age_steps": getattr(robot, "frame_age_steps", None),
            "execution_status": getattr(robot, "execution_status", None),
            "last_execution": dict(getattr(robot, "last_execution", {}) or {}),
            "unavailable": list(getattr(robot, "unavailable", ()) or ()),
        }

    def _regions(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = max(1, min(int(args.get("limit", 12) or 12), 48))
        target = self.snapshot.get("target_map") or {}
        observed = list(target.get("observed_regions") or ())
        unknown = list(target.get("unknown_regions") or ())
        return {
            "observed_count": len(observed),
            "unknown_count": len(unknown),
            "observed": observed[:limit],
            "unknown": unknown[: max(0, limit - min(limit, 4))],
            "note": "region records are platform summaries; they are not GT regions",
        }


# -------------------------------------------------------------------- policy
    # -- M4-2.3A additions -------------------------------------------------
    def _world_summary(self) -> dict[str, Any]:
        snap = self.snapshot or {}
        target = snap.get("target_map") or {}
        env = snap.get("environment_map") or {}
        robot = snap.get("robot_state") or {}
        task = snap.get("task_state") or {}
        multires_view = target.get("multires") or {}
        if self.multires is not None and not multires_view.get("available"):
            from .world.multires_adapter import build_multires_view

            meta = dict(snap.get("metadata") or {})
            multires_view = build_multires_view(
                self.multires,
                map_version=int(meta.get("map_version", -1)),
                decision_step=int(meta.get("decision_step", 0)),
            )
        return {
            "target": {
                "surface_voxels": target.get("surface_voxels"),
                "done_voxels": target.get("done_voxels"),
                "frontier_voxels": target.get("frontier_voxels"),
                "free_voxels": target.get("free_voxels"),
                "estimated_coverage": target.get("estimated_coverage"),
                "region_count": target.get("region_count"),
                "unresolved_region_count": target.get("unresolved_region_count"),
            },
            "environment": env.get("occupancy_summary") or env.get("occupancy") or {},
            "multires": multires_view,
            "robot": {
                "base_available": bool(robot.get("base_pose") or {}),
                "unavailable": list(robot.get("unavailable") or ()),
                "execution": dict(robot.get("last_execution") or {}),
            },
            "budget": task.get("remaining_budget"),
            "completed_steps": task.get("completed_steps"),
            "snapshot_uid": (snap.get("metadata") or {}).get("snapshot_uid"),
        }

    def _multires_summary(self) -> dict[str, Any]:
        snap = self.snapshot or {}
        existing = (snap.get("target_map") or {}).get("multires") or {}
        if self.multires is None:
            if existing:
                return existing
            return {"available": False, "reason": "multires not enabled for this episode"}
        from .world.multires_adapter import build_multires_view

        meta = dict(snap.get("metadata") or {})
        return build_multires_view(
            self.multires,
            map_version=int(meta.get("map_version", -1)),
            decision_step=int(meta.get("decision_step", 0)),
        )

    def _history(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = max(1, min(24, int(args.get("limit", 8) or 8)))
        region = str(args.get("region_id") or "")
        snapshot = self.snapshot or {}
        history = snapshot.get("agent_history") or {}
        regions = self._regions({"limit": 48})
        counts: dict[str, Any] = {}
        # ``_regions`` serialises ``observed``/``unknown``; accept the older
        # ``*_regions`` spelling too so region counts are never silently empty.
        observed = list(regions.get("observed") or regions.get("observed_regions") or ())
        unknown = list(regions.get("unknown") or regions.get("unknown_regions") or ())
        for item in observed + unknown:
            if isinstance(item, Mapping) and item.get("region_id"):
                counts[str(item["region_id"])] = {
                    "status": item.get("status"),
                    "surface_voxels": item.get("surface_voxels"),
                    "observation_count": item.get("observation_count"),
                }
        if region:
            counts = {k: v for k, v in counts.items() if k == region}
        decisions = list(history.get("recent_decisions") or ())[-limit:]
        failures = list(history.get("failed_candidates") or ())[-limit:]
        return {
            "decisions": decisions,
            "failed_candidates": failures,
            "failed_candidate_count": len(history.get("failed_candidates") or ()),
            "region_observation_counts": dict(list(counts.items())[:limit]),
            "note": (
                "episode-local history; gains are per step, not attributed per candidate; "
                "the executed candidate's predicted_new_surface_voxels sits next to actual_new_surface_voxels"
            ),
        }

    def _local_surface(self, args: Mapping[str, Any]) -> dict[str, Any]:
        limit = max(1, min(400, int(args.get("limit", 120) or 120)))
        region = str(args.get("region_id") or "")
        patch = str(args.get("patch_id") or "")
        fine_cells = None
        if self.multires is not None:
            try:
                summary = self.multires.summary()
                fine_cells = getattr(summary, "fine_surface_count", None)
                if fine_cells is None and isinstance(summary, Mapping):
                    fine_cells = summary.get("fine_surface_count")
            except Exception:  # noqa: BLE001
                fine_cells = None
        target_map = self.target_map
        if target_map is None:
            return {
                "available": False,
                "reason": "no target map in this session",
                "multires_fine_cells": fine_cells,
            }
        grid = _grid_map(target_map)
        samples: list[list[float]] = []
        source = "target_map_surface_sampled"
        patch_applied: bool | None = None
        if patch:
            # A patch query must return *that patch's* voxels: decode the flat
            # indices the evidence layer reports instead of slicing the global
            # cloud, and say so plainly when the patch cannot be served.
            idx = _patch_flat_indices(self.evidence, patch)
            if idx is None:
                return {
                    "available": False,
                    "reason": "patch id is not in the evidence patch index",
                    "patch_id": patch,
                    "patch_filter_applied": False,
                    "multires_fine_cells": fine_cells,
                }
            if grid is None:
                return {
                    "available": False,
                    "reason": "target map has no grid geometry for flat patch indices",
                    "patch_id": patch,
                    "patch_filter_applied": False,
                    "multires_fine_cells": fine_cells,
                }
            if not len(idx):
                return {
                    "available": False,
                    "reason": "patch has no indexed surface voxels",
                    "patch_id": patch,
                    "patch_filter_applied": True,
                    "multires_fine_cells": fine_cells,
                }
            try:
                samples = _flat_centres(grid, idx, limit)
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "reason": f"patch geometry query failed: {type(exc).__name__}",
                    "patch_id": patch,
                    "patch_filter_applied": False,
                    "multires_fine_cells": fine_cells,
                }
            source = "target_map_patch"
            patch_applied = True
        else:
            sampler = grid if grid is not None else target_map
            try:
                points = sampler.surface_points() if hasattr(sampler, "surface_points") else []
            except Exception as exc:  # noqa: BLE001
                return {
                    "available": False,
                    "reason": f"surface query failed: {type(exc).__name__}",
                    "multires_fine_cells": fine_cells,
                }
            if len(points):
                step = max(1, len(points) // limit)
                samples = [[float(v) for v in row] for row in points[::step][:limit]]
        if not samples:
            return {
                "available": False,
                "reason": "no target-map/patch data for this query",
                "multires_fine_cells": fine_cells,
            }
        return {
            "available": True,
            "source": source,
            "region_id": region or None,
            "patch_id": patch or None,
            "patch_filter_applied": patch_applied,
            "points": samples,
            "points_total_sampled": len(samples),
            "multires_fine_cells": fine_cells,
            "note": "voxel-centre samples, not raw sensor points; no GT",
        }


@dataclass(frozen=True)
class RealVLMConfig:
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    thinking_level: str = "off"
    temperature: float = 0.0
    timeout_s: float = 300.0
    max_retries: int = 2
    max_tool_rounds: int = 3
    #: Upper bound on attached images.  The prompt only ever sends
    #: ``PROMPT_IMAGE_KINDS`` (2), so call sites that still pass 5 get 2.
    max_images: int = 2
    image_side_px: int = 768
    enable_tools: bool = True
    enable_multimodal: bool = True
    output_dir: str | None = None
    max_candidates_in_prompt: int = 14
    max_patches_in_prompt: int = 8
    max_regions_in_prompt: int = 10
    max_history_in_prompt: int = 6
    name: str = "deepseek_vlm"

    def level(self) -> dict[str, Any]:
        level = THINKING_LEVELS.get(self.thinking_level)
        if level is None:
            raise ValueError(
                f"unknown thinking_level {self.thinking_level!r}; "
                f"choose from {sorted(THINKING_LEVELS)}"
            )
        return level


def _evidence_refs(snapshot: Mapping[str, Any]) -> set[str]:
    """Ids the snapshot's evidence index exposes (mirrors the prompt builder)."""

    evidence = snapshot.get("reconstruction_evidence") or {}
    index = evidence.get("evidence_index") or {}
    return {str(key) for key in index if str(key).endswith(".aggregate") or ".patch_" in str(key)}


def _redact_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace inline base64 images with a short digest (audit-safe request copy)."""

    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url", ""))
                    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
                    parts.append({"type": "image_url", "digest": digest, "chars": len(url)})
                else:
                    parts.append(part)
            out.append({**message, "content": parts})
        else:
            out.append(dict(message))
    return out


def _b64_image(path: pathlib.Path, *, side: int) -> tuple[str, int, int]:
    from PIL import Image  # local import keeps the dependency optional for tests

    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        if max(width, height) > side:
            scale = side / float(max(width, height))
            image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
            width, height = image.size
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return payload, width, height


class RealVLMPolicy:
    """DeepSeek policy implementing the same ``decide(snapshot)`` contract."""

    name = "deepseek_vlm"

    def __init__(
        self,
        config: RealVLMConfig | None = None,
        *,
        api_key: str | None = None,
        api_key_source: str | None = None,
        renderer: Any | None = None,
        log: Callable[[str], None] = print,
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config or RealVLMConfig()
        self.name = f"{self.config.name}[{self.config.thinking_level}]"
        self._log = log
        self._renderer = renderer
        if api_key is None:
            api_key, source = load_api_key()
            api_key_source = api_key_source or source
        self._api_key = api_key
        self.api_key_source = api_key_source or "provided"
        self.output_dir = (
            pathlib.Path(config.output_dir) if config.output_dir else None
        )
        self._last_snapshot_id: str | None = None
        self._attempt = 0
        self._temperature = float(config.temperature)
        self._urlopen = urlopen or urllib.request.urlopen
        self._context: Mapping[str, Any] | None = None
        self._last_registry: LiveWorldToolRegistry | None = None
        #: Image payloads rendered for the current turn only (M5 P1-2).
        self._image_payloads: list[dict[str, Any]] = []
        #: True when this turn asked for images and got none (render failure,
        #: missing renderer, or every render rejected by the version check).
        self._images_unavailable = False
        #: What ``_trim_prompt_body`` cut for the current turn (M5); stored in
        #: ``request_log.json`` so a prompt-size change is auditable.
        self._last_prompt_trim: dict[str, Any] = {}
        self.call_count = 0
        self.audit_dir: pathlib.Path | None = None
        self.last_record: dict[str, Any] = {}
        #: Everything the recorder needs to persist this attempt (M4-2.2A).
        self.last_audit: dict[str, Any] = {}
        self._planned_decision_id: str | None = None

    # -- loop hook -------------------------------------------------------
    def bind_live_context(self, context: Mapping[str, Any]) -> None:
        self._context = dict(context)

    # -- main entry ------------------------------------------------------
    def decide(self, snapshot: Mapping[str, Any]) -> ScanDecisionV2:
        started = time.perf_counter()
        ctx = self._require_context(snapshot)
        step = int(ctx.get("step", 0))
        meta = dict(snapshot.get("metadata") or {})
        world = ctx.get("world")
        live_versions = _versions(world) if world is not None else {}
        snap_versions = {
            "map_version": int(meta.get("map_version", -1)),
            "env_version": int(meta.get("env_version", -1)),
            "state_version": int(meta.get("state_version", -1)),
            "evidence_version": int(meta.get("evidence_version", -1)),
        }
        if live_versions and live_versions != snap_versions:
            raise StaleSnapshotError(
                f"snapshot versions {snap_versions} do not match live world {live_versions}"
            )

        snapshot_id_for_retry = str(meta.get("snapshot_id", ""))
        if snapshot_id_for_retry and snapshot_id_for_retry == self._last_snapshot_id:
            self._attempt += 1
        else:
            self._attempt = 0
            self._last_snapshot_id = snapshot_id_for_retry
        self._temperature = min(
            0.9, float(self.config.temperature) + 0.35 * float(self._attempt)
        )
        self.audit_dir = self._audit_dir(ctx, step)
        # M4-2.2A: the identifier space (when the loop provides one) mints the
        # decision id; the model never gets to name files.
        ids = ctx.get("id_space")
        self._planned_decision_id = None
        if ids is not None:
            try:
                self._planned_decision_id = ids.decision_id(step, self._attempt)
            except Exception:  # noqa: BLE001 - duplicate/misuse must not kill the loop
                self._planned_decision_id = None
        registry = self._registry(snapshot, ctx)
        images = self._images(snapshot, ctx, step)
        messages = self._messages(snapshot, ctx, registry, images=images)
        payload, usage, raw = self._chat(messages, registry, ctx, step)

        decision = self._parse(payload, snapshot, step, meta)
        elapsed = time.perf_counter() - started
        record = {
            "schema_version": VLM_LIVE_VERSION,
            "step": step,
            "snapshot_id": meta.get("snapshot_id"),
            "thinking_level": self.config.thinking_level,
            "thinking_request": self.config.level().get("thinking"),
            "model": self.config.model,
            "decision_id": decision.decision_id,
            "action": decision.action.kind.value,
            "candidate_id": decision.action.candidate_id,
            "validator_ok": None,  # filled by the loop / a follow-up audit write
            "usage": usage,
            "latency_s": round(elapsed, 3),
            "images": [{"kind": k, "sha256": h, "width": w, "height": hh} for k, h, w, hh in images],
            "tool_calls": [c.as_dict() for c in registry.calls],
            "raw_response_path": str(raw),
            "key_source": self.api_key_source,
        }
        self.last_record = record
        # M4-2.2A: hand the raw request/response to the step recorder.  Image
        # payloads are replaced by their digests so the record stays small.
        self.last_audit = {
            "request": {
                "model": self.config.model,
                "base_url": self.config.base_url,
                "thinking": self.config.level().get("thinking"),
                "max_tokens": self.config.level().get("max_tokens"),
                "temperature": self._temperature,
                "tool_names": [spec.name for spec in registry.specs()],
                "messages": _redact_messages(messages),
                "snapshot_id": meta.get("snapshot_id"),
            },
            "response": {
                "payload": payload,
                "usage": usage,
                "finish_reason": record.get("finish_reason"),
                "raw_path": str(raw),
            },
            "reasoning_config": self.config.level(),
            "tool_calls": [c.as_dict() for c in registry.calls],
            "attempt": int(self._attempt),
            "adapter": "deepseek",
        }
        self.call_count += 1
        self._write_audit(record, payload, raw)
        self._log(
            f"[m4-2] step {step}: deepseek {decision.action.kind.value} "
            f"{decision.action.candidate_id or ''} latency={elapsed:.1f}s "
            f"tokens={usage.get('prompt_tokens')}/{usage.get('completion_tokens')} "
            f"reasoning={usage.get('reasoning_tokens')}"
        )
        return decision

    # -- helpers ---------------------------------------------------------
    def _require_context(self, snapshot: Mapping[str, Any]) -> Mapping[str, Any]:
        ctx = self._context
        if ctx is None:
            raise RuntimeError("RealVLMPolicy has no live context; the loop must call bind_live_context first")
        snap_id = str((snapshot.get("metadata") or {}).get("snapshot_id", ""))
        bound_id = str(((ctx.get("snapshot") or {}).get("metadata") or {}).get("snapshot_id", ""))
        if snap_id and bound_id and snap_id != bound_id:
            raise StaleSnapshotError(
                f"bound context snapshot {bound_id!r} does not match decide() snapshot {snap_id!r}"
            )
        return ctx

    def _audit_dir(self, ctx: Mapping[str, Any], step: int) -> pathlib.Path:
        root = self.config.output_dir or ctx.get("audit_dir")
        if not root:
            root = str(PROJECT_ROOT / "runs" / "m4_2_live_vlm")
        # M4-2.2A: one directory per API attempt so a retried / rejected request
        # can never overwrite the previous response.
        base = pathlib.Path(str(root))
        ids = ctx.get("id_space")
        attempt = int(getattr(self, "_attempt", 0) or 0)
        if ids is not None:
            step_dir = getattr(ids, "step_dir_name", None)
            name = step_dir(step) if callable(step_dir) else f"step_{step:04d}"
            path = base / name / f"attempt_{attempt:02d}"
        else:
            path = base / f"step_{step:03d}" / f"attempt_{attempt:02d}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _registry(self, snapshot: Mapping[str, Any], ctx: Mapping[str, Any]) -> LiveWorldToolRegistry:
        registry = LiveWorldToolRegistry(
            world=ctx.get("world"),
            snapshot=snapshot,
            pool=ctx.get("pool"),
            evidence=ctx.get("evidence"),
            belief=ctx.get("belief"),
            target_map=ctx.get("target_map"),
            env_adapter=ctx.get("env_adapter"),
            provider=ctx.get("provider"),
            failed_candidates=ctx.get("failed_candidates") or (),
            decision_history=ctx.get("decision_history") or (),
            multires=ctx.get("multires"),
        )
        self._last_registry = registry
        return registry

    def _images(
        self,
        snapshot: Mapping[str, Any],
        ctx: Mapping[str, Any],
        step: int,
    ) -> list[tuple[str, str, int, int]]:
        # M5 P1-2: every turn rebuilds the payload set from scratch.  A failed
        # render must never fall back to the previous step's images, which would
        # pair a stale picture with a prompt describing the current frame.
        self._image_payloads = []
        self._images_unavailable = False
        if not self.config.enable_multimodal:
            return []
        renderer = self._renderer or ctx.get("renderer")
        world = ctx.get("world")
        if renderer is None or world is None:
            self._images_unavailable = True
            return []
        meta = dict(snapshot.get("metadata") or {})
        snapshot_id = str(meta.get("snapshot_id", ""))
        map_version = int(meta.get("map_version", 0))
        kinds = PROMPT_IMAGE_KINDS[
            : max(0, min(int(self.config.max_images), len(PROMPT_IMAGE_KINDS)))
        ]
        try:
            refs = renderer.render(
                world=world,
                sensor=ctx.get("sensor_frame"),
                evidence=ctx.get("evidence"),
                pool=ctx.get("pool"),
                snapshot_id=snapshot_id,
                map_version=map_version,
                evidence_version=int(meta.get("evidence_version", 0)),
                kinds=kinds,
                points_xyz=ctx.get("points_xyz"),
                env_points_xyz=ctx.get("env_points_xyz"),
            )
        except Exception as exc:  # noqa: BLE001 - images are optional, never fake them
            self._images_unavailable = True
            self._log(f"[m4-2] step {step}: attachment render failed: {type(exc).__name__}: {exc}")
            return []
        payloads: list[dict[str, Any]] = []
        out: list[tuple[str, str, int, int]] = []
        for ref in refs:
            path = PROJECT_ROOT / ref.path
            if not path.exists():
                continue
            ref_map_version = getattr(ref, "map_version", None)
            if ref_map_version is not None and int(ref_map_version) != map_version:
                # A render of another map version must never travel with this
                # prompt: the model would reason from a stale picture.
                self._log(
                    f"[m4-2] step {step}: dropping {getattr(ref, 'kind', 'image')} rendered "
                    f"for map_version {ref_map_version} (snapshot is {map_version})"
                )
                continue
            payload, width, height = _b64_image(path, side=self.config.image_side_px)
            digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
            out.append((ref.kind, digest, width, height))
            payloads.append(
                {
                    "kind": ref.kind,
                    "digest": digest,
                    "b64": payload,
                    "step": int(step),
                    "map_version": map_version,
                    "snapshot_id": snapshot_id,
                }
            )
            if self.audit_dir is not None:
                self.audit_dir.joinpath(f"{ref.kind}.png").write_bytes(base64.b64decode(payload))
        self._image_payloads = payloads
        self._images_unavailable = not payloads
        return out

    def _image_payloads_for_turn(
        self,
        snapshot: Mapping[str, Any],
        ctx: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Image payloads rendered for the current turn only (M5 P1-2).

        ``_images`` rebuilds ``_image_payloads`` on every call, so a render
        failure leaves this empty.  The version check is a second gate: a
        payload whose origin does not match this snapshot is dropped instead of
        being sent with a prompt that describes a different frame.
        """

        if getattr(self, "_images_unavailable", False):
            return []
        meta = snapshot.get("metadata") or {}
        expected_step = ctx.get("step")
        expected_map_version = meta.get("map_version")
        expected_snapshot_id = meta.get("snapshot_id")
        kept: list[dict[str, Any]] = []
        dropped: list[str] = []
        for item in getattr(self, "_image_payloads", ()) or ():
            kind = str(item.get("kind") or "image")
            if expected_step is not None and item.get("step") != expected_step:
                dropped.append(f"{kind}:step {item.get('step')} != {expected_step}")
                continue
            if expected_map_version is not None and item.get("map_version") != expected_map_version:
                dropped.append(
                    f"{kind}:map_version {item.get('map_version')} != {expected_map_version}"
                )
                continue
            if expected_snapshot_id and item.get("snapshot_id") != expected_snapshot_id:
                dropped.append(
                    f"{kind}:snapshot_id {item.get('snapshot_id')} != {expected_snapshot_id}"
                )
                continue
            kept.append(item)
        if dropped:
            self._log(f"[m4-2] dropping stale image payloads: {', '.join(dropped)}")
        return kept

    def _messages(
        self,
        snapshot: Mapping[str, Any],
        ctx: Mapping[str, Any],
        registry: LiveWorldToolRegistry,
        *,
        images: Sequence[tuple[str, str, int, int]],
    ) -> list[dict[str, Any]]:
        text = self._context_text(snapshot, ctx)
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for item in self._image_payloads_for_turn(snapshot, ctx):
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{item['b64']}"},
                }
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        self._pending_tools = registry.as_openai_tools() if self.config.enable_tools else None
        return messages

    def _context_text(self, snapshot: Mapping[str, Any], ctx: Mapping[str, Any]) -> str:
        meta = dict(snapshot.get("metadata") or {})
        target = snapshot.get("target_map") or {}
        env = snapshot.get("environment_map") or {}
        # The live robot layer is ``robot_state`` (``RobotSensorState.as_dict()``).
        # ``sensor_state`` still exists for compatibility but only holds camera
        # extrinsics/intrinsics, which is why reading it gave all-null pose fields.
        robot = snapshot.get("robot_state") or {}
        evidence = snapshot.get("reconstruction_evidence") or {}
        history = snapshot.get("agent_history") or {}
        candidates = list((snapshot.get("candidate_views") or {}).get("candidate_list") or ())
        feasible = [c for c in candidates if isinstance(c, Mapping) and c.get("feasible") is not False]
        # DO NOT re-sort by ``predicted_total_gain`` (or by any other raw gain).
        # ``scan_loop_v2`` already ranked this pool with ``SourceCalibration``:
        # the calibrated totals and the order it passed in are the decision
        # signal, while the raw per-candidate gains are NOT comparable across
        # sources.  Re-sorting here silently discarded that calibration and also
        # changed which candidates survived the prompt cap.  Upstream order is
        # authoritative; ``rank`` below only exposes it to the model.
        worst = list(target.get("patches") or ())
        worst.sort(key=lambda p: float(p.get("completeness_score") or 0.0))
        aggregates: dict[str, Any] = {}
        for family in ("completeness", "reliability", "exploration"):
            segment = evidence.get(family) or {}
            values = {}
            for name, value in segment.items():
                if isinstance(value, Mapping) and "value" in value:
                    values[name] = {"value": value.get("value"), "unit": value.get("unit"), "availability": value.get("availability")}
            if values:
                aggregates[family] = values
        index = evidence.get("evidence_index") or {}
        refs = [key for key in index if key.endswith(".aggregate") or ".patch_" in key]
        refs = refs[:60]
        region_rows = _region_prompt_rows(meta, target)
        coarse_model = meta.get("coarse_model")
        if isinstance(coarse_model, Mapping):
            coarse_prompt = _present_fields(coarse_model, _COARSE_MODEL_PROMPT_KEYS)
        else:
            coarse_prompt = {"availability": "unavailable"}
        object_model = meta.get("object_model")
        if isinstance(object_model, Mapping):
            object_prompt = _present_fields(object_model, _OBJECT_MODEL_PROMPT_KEYS)
            geometry = object_model.get("geometry")
            if isinstance(geometry, Mapping):
                object_prompt["geometry"] = _present_fields(
                    geometry, _OBJECT_MODEL_GEOMETRY_KEYS
                )
        else:
            object_prompt = {"availability": "unavailable"}
        candidates_prompt = [
            {
                # Upstream (calibrated) order; rank is display metadata only.
                "rank": rank,
                "candidate_id": c.get("candidate_id"),
                "source": c.get("source"),
                "predicted_surface_gain": c.get("predicted_surface_gain"),
                "predicted_new_surface_voxels": _candidate_new_surface(c),
                "predicted_free_unknown_gain": c.get("predicted_free_unknown_gain"),
                "predicted_total_gain": c.get("predicted_total_gain"),
                "expected_information_gain": {
                    "surface_voxels": c.get("predicted_surface_gain"),
                    "new_surface_voxels": _candidate_new_surface(c),
                    "free_unknown_voxels": c.get("predicted_free_unknown_gain"),
                    "total": c.get("predicted_total_gain"),
                },
                "motion_cost": c.get("motion_cost"),
                "feasible": c.get("feasible"),
                "feasibility_reason": c.get("feasibility_reason"),
                "target_patch_ids": c.get("target_patch_ids") or [],
                "target_frontier_ids": c.get("target_frontier_ids") or [],
                "standoff_m": c.get("standoff_m"),
                "camera_position_m": c.get("camera_position_m"),
                "base_position_m": c.get("base_position_m"),
                "target_point_world": c.get("target_point_world"),
                "geometric_quality_prior": c.get("geometric_quality_prior"),
                "quality_adjusted_gain": (
                    None
                    if c.get("predicted_total_gain") is None
                    or c.get("geometric_quality_prior") is None
                    else round(
                        float(c["predicted_total_gain"]) * float(c["geometric_quality_prior"]), 3
                    )
                ),
                "target_region_ids": c.get("target_region_ids") or [],
            }
            for rank, c in enumerate(
                feasible[: self.config.max_candidates_in_prompt], start=1
            )
        ]
        body = {
            "snapshot": {
                "snapshot_id": meta.get("snapshot_id"),
                "map_version": meta.get("map_version"),
                "env_version": meta.get("env_version"),
                "state_version": meta.get("state_version"),
                "evidence_version": meta.get("evidence_version"),
                "decision_step": ctx.get("step"),
                "remaining_budget": ctx.get("remaining"),
                "scan_stage": meta.get("scan_stage"),
            },
            "target_map": {
                key: target.get(key)
                for key in (
                    "surface_voxels",
                    "done_voxels",
                    "free_voxels",
                    "frontier_voxels",
                    "est_coverage",
                    "res_m",
                    "accumulated_points",
                    "region_count",
                    "patch_count",
                )
            },
            "evidence_aggregates": aggregates,
            "worst_patches": worst[: self.config.max_patches_in_prompt],
            # One canonical region table: metadata.region_index + target_map
            # observed/unknown rows, merged by id; completed rows are only counted
            # in coarse_model.counts_by_status (see _region_prompt_rows).
            "region_index": region_rows,
            "coarse_model": coarse_prompt,
            "object_frame": meta.get("object_frame") or {"availability": "unavailable"},
            "object_model": object_prompt,
            "last_action_feedback": meta.get("last_action_feedback") or {},
            "band_coverage": meta.get("band_coverage") or {},
            "coarse_readiness": meta.get("coarse_readiness") or {},
            "environment": _environment_prompt_block(env),
            "robot": _robot_prompt_block(robot, meta),
            # M5 decision hygiene: only action types whose targets exist in this
            # snapshot; computed from the same candidate/region rows below.
            "action_menu": _action_menu(
                candidates=candidates_prompt, region_rows=region_rows, target=target
            ),
            "candidates": candidates_prompt,
            "candidate_counts": {
                "visible": len(candidates),
                "feasible": len(feasible),
                "total": (snapshot.get("candidate_views") or {}).get("total_candidates"),
            },
            "history": {
                "recent_decisions": _dedupe_history_reasons(
                    [
                        _history_prompt_row(record)
                        for record in list(history.get("recent_decisions") or ())[
                            -self.config.max_history_in_prompt :
                        ]
                    ]
                ),
                "failed_candidates": list(history.get("failed_candidates") or ())[
                    -self.config.max_history_in_prompt :
                ],
                "recent_gains": _recent_gains(history),
                "last_step_gain": _last_step_gain(history),
                "stop_denials": list(ctx.get("stop_denials") or ())[:3],
            },
            "evidence_refs_available": refs,
            "notes": [
                "predicted_total_gain = surface + 0.05*min(free, 2*surface+100); free space is NOT surface",
                "surface_voxels (predicted_surface_gain) = already-seen surface this view completes; new_surface_voxels (predicted_new_surface_voxels) = surface it reveals for the first time; high completion with low discovery means the object is found but not finished",
                "est_coverage is an online proxy over discovered surface, not GT coverage",
                "observation_quality / predicted_visibility are not modelled by this provider",
                "geometric_quality_prior = (0.45 / standoff_m)^2 clipped to [0.05, 1]; it is a distance prior on expected depth error, not a measurement",
                "quality_adjusted_gain = predicted_total_gain * geometric_quality_prior; prefer high quality-adjusted gain when gains are close",
                "accumulated_points growth is raw measurement, NOT coverage growth",
                "object_model is the persistent sensor-grounded belief: measured geometry, coverage, structural hypotheses; its unobserved cells are merged into region_index and are NOT missing parts",
                "last_action_feedback reports what the previous action actually measured; use it to keep or revise a hypothesis instead of repeating the same target",
                "region_index is the single authoritative region table (merged metadata.region_index and target_map observed/unknown rows); priority 1=frontier_unresolved, 2=unknown, 3=resolved (planning heuristic only); completed WELL_RECONSTRUCTED regions appear only as coarse_model.counts_by_status; at most 48 worst active rows; target_region_ids bind a candidate to these ids",
                "history.prediction_error = predicted_surface_gain - actual_new_surface_voxels",
                "environment fields are read from occupancy_summary/obstacles/bounds_*_m; a missing value is null and named in environment.unavailable, never 0",
            ],
        }
        # One-line JSON: indentation is pure formatting, not information, and it
        # was ~29% of the pre-change user message.  Default separators keep
        # ``"key": value`` spacing that operators and older tests grep for.
        # M5 hard cap: trim the least decision-critical segments first and keep
        # the record for ``request_log.json``.
        text, trimmed = _trim_prompt_body(body, MAX_PROMPT_CHARS)
        self._last_prompt_trim = trimmed
        return text

    def _apply_prompt_cap(self, messages: list[dict[str, Any]]) -> None:
        """Enforce ``MAX_PROMPT_CHARS`` on the final user text (M5).

        ``_context_text`` already caps its own body, but subclasses (the M5
        global planner) append their own blocks *after* the parent text; this
        second pass caps whatever they produced, with the same fixed order.
        """

        for message in messages:
            content = message.get("content")
            if message.get("role") != "user" or not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text":
                    continue
                text = str(part.get("text") or "")
                if len(text) <= MAX_PROMPT_CHARS:
                    continue
                try:
                    body = json.loads(text)
                except (TypeError, ValueError):
                    continue
                if not isinstance(body, dict):
                    continue
                text, trimmed = _trim_prompt_body(body, MAX_PROMPT_CHARS)
                part["text"] = text
                self._last_prompt_trim = trimmed
                self._log(
                    f"[m5] prompt cap applied: {trimmed['before_chars']} -> "
                    f"{trimmed['after_chars']} chars "
                    f"({','.join(trimmed['segments']) or 'no trimmable segment'})"
                )
                return

    # -- API -------------------------------------------------------------
    def _chat(
        self,
        messages: list[dict[str, Any]],
        registry: LiveWorldToolRegistry,
        ctx: Mapping[str, Any],
        step: int,
    ) -> tuple[Mapping[str, Any], dict[str, Any], pathlib.Path]:
        self._apply_prompt_cap(messages)
        level = self.config.level()
        started = time.time()
        rounds = 0
        trace: list[dict[str, Any]] = []
        usage_totals: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "rounds": 0,
        }
        while True:
            payload = self._request(messages, step=step, round_index=rounds, level=level)
            usage = payload.get("usage") or {}
            usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            usage_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            usage_totals["reasoning_tokens"] += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            usage_totals["rounds"] += 1
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            tool_calls = message.get("tool_calls") or []
            content = message.get("content")
            trace.append(
                {
                    "round": rounds,
                    "finish_reason": choice.get("finish_reason"),
                    "tool_call_count": len(tool_calls),
                    "content_len": len(content or ""),
                    "usage": usage,
                }
            )
            if tool_calls and self.config.enable_tools and rounds < self.config.max_tool_rounds:
                messages.append(
                    {
                        "role": "assistant",
                        "content": content or "",
                        "tool_calls": tool_calls,
                    }
                )
                for call in tool_calls:
                    name = str((call.get("function") or {}).get("name"))
                    raw_args = (call.get("function") or {}).get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:  # noqa: BLE001
                        args = {"__raw__": str(raw_args)[:200]}
                    try:
                        result = registry.call(name, args)
                        body = json.dumps(result, ensure_ascii=False, default=str)
                    except ToolError as exc:
                        body = json.dumps({"error": str(exc), "versions": registry.versions}, ensure_ascii=False)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id"),
                            "content": body[:12000],
                        }
                    )
                rounds += 1
                continue
            if tool_calls and rounds >= self.config.max_tool_rounds:
                messages.append(
                    {
                        "role": "user",
                        "content": "Tool budget exhausted. Return the final JSON decision now, with no tools.",
                    }
                )
                payload = self._request(messages, step=step, round_index=rounds + 1, level=level)
                usage = payload.get("usage") or {}
                usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                usage_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                usage_totals["reasoning_tokens"] += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                usage_totals["rounds"] += 1
                choice = (payload.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content")
                trace.append({"round": "forced", "finish_reason": choice.get("finish_reason"), "content_len": len(content or "")})
            text = content or ""
            if not text.strip():
                # reasoning models can spend the whole completion budget on the
                # reasoning pass; retry once with a larger ceiling before failing.
                if str(choice.get("finish_reason")) == "length":
                    self._log(
                        f"[m4-2] step {step}: empty content with finish_reason=length; "
                        "retrying once with doubled max_tokens"
                    )
                    level = dict(level)
                    level["max_tokens"] = min(32000, int(level["max_tokens"]) * 2)
                    payload = self._request(messages, step=step, round_index=99, level=level)
                    usage = payload.get("usage") or {}
                    usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    usage_totals["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    usage_totals["reasoning_tokens"] += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    usage_totals["rounds"] += 1
                    choice = (payload.get("choices") or [{}])[0]
                    text = ((choice.get("message") or {}).get("content") or "")
            usage_totals["tool_calls"] = len(registry.calls)
            usage_totals["trace"] = trace
            raw_path = self.audit_dir / "response_raw.json"  # type: ignore[union-attr]
            raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            reasoning = ((payload.get("choices") or [{}])[0].get("message") or {}).get("reasoning_content")
            if reasoning:
                (self.audit_dir / "response_reasoning.txt").write_text(str(reasoning), encoding="utf-8")  # type: ignore[union-attr]
            (self.audit_dir / "response_text.txt").write_text(text, encoding="utf-8")  # type: ignore[union-attr]
            parsed = self._extract_json(text)
            try:
                self._append_api_log(
                    step=step,
                    usage=usage_totals,
                    latency_s=time.time() - started,
                    level=level,
                    snapshot_id=str((ctx.get("snapshot") or {}).get("metadata", {}).get("snapshot_id") or ""),
                )
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail a scan
                self._log(f"[m4-2] step {step}: api log write failed: {exc}")
            return parsed, usage_totals, raw_path

    def _append_api_log(
        self,
        *,
        step: int,
        usage: Mapping[str, Any],
        latency_s: float,
        level: Mapping[str, Any],
        snapshot_id: str,
    ) -> None:
        """Append one per-step API record for offline cost/latency aggregation."""

        if self.output_dir is None:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        reasoning = int(usage.get("reasoning_tokens") or 0)
        record = {
            "schema_version": VLM_LIVE_VERSION,
            "step": step,
            "snapshot_id": snapshot_id,
            "model": self.config.model,
            "thinking_level": self.config.thinking_level,
            "thinking": dict(level.get("thinking") or {}),
            "max_tokens": int(level.get("max_tokens") or 0),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": reasoning,
            "rounds": int(usage.get("rounds") or 0),
            "tool_calls": int(usage.get("tool_calls") or 0),
            "latency_s": round(float(latency_s), 3),
            "key_source": self.api_key_source,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with (self.output_dir / "api_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _request(
        self,
        messages: list[dict[str, Any]],
        *,
        step: int,
        round_index: int,
        level: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        body = {
            "model": self.config.model,
            "messages": messages,
            "temperature": float(self._temperature),
            "max_tokens": int(level["max_tokens"]),
            "thinking": dict(level["thinking"]),
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        tools = getattr(self, "_pending_tools", None)
        if tools and self.config.enable_tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        request_log = {
            "schema_version": VLM_LIVE_VERSION,
            "step": step,
            "round": round_index,
            "model": body["model"],
            "endpoint": f"{self.config.base_url.rstrip('/')}/chat/completions",
            "thinking_level": self.config.thinking_level,
            "thinking": body.get("thinking"),
            "max_tokens": body["max_tokens"],
            "temperature": body["temperature"],
            "tool_names": [t["function"]["name"] for t in (tools or [])],
            "message_roles": [m.get("role") for m in messages],
            "key_source": self.api_key_source,
            # M5 prompt slimming: what the cap cut for this turn (empty segments
            # mean the text was already under MAX_PROMPT_CHARS).
            "trimmed": dict(getattr(self, "_last_prompt_trim", {}) or {}),
            "messages_digest": hashlib.sha256(
                json.dumps(messages, ensure_ascii=False, default=str).encode()
            ).hexdigest()[:16],
        }
        self.audit_dir.joinpath("request_log.json").write_text(  # type: ignore[union-attr]
            json.dumps(request_log, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        data = json.dumps(body, ensure_ascii=False, default=str).encode()
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            request = urllib.request.Request(
                url,
                data=data,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with self._urlopen(request, timeout=self.config.timeout_s) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.config.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise last_error from exc
            except Exception as exc:  # noqa: BLE001 - timeouts and transport errors
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"deepseek request failed: {last_error}")

    # -- parsing ---------------------------------------------------------
    def _extract_json(self, text: str) -> Mapping[str, Any]:
        text = (text or "").strip()
        if not text:
            raise ValueError("model returned an empty content (reasoning may have consumed the budget)")
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"model response has no JSON object: {text[:200]!r}")
        return json.loads(text[start : end + 1])

    def _parse(
        self,
        payload: Mapping[str, Any],
        snapshot: Mapping[str, Any],
        step: int,
        meta: Mapping[str, Any],
    ) -> ScanDecisionV2:
        body = dict(payload)
        body["schema_version"] = DECISION_SCHEMA_VERSION
        if self._planned_decision_id:
            body["decision_id"] = self._planned_decision_id
        else:
            body.setdefault("decision_id", f"vlm_step{step:03d}")
        body["agent_name"] = self.name
        hits = control_field_hits(body)
        if hits:
            # The frozen decision contract cannot carry control commands; a
            # model that emits them is rejected *before* dataclass parsing,
            # because parsing would silently drop the unknown keys.
            self.audit_dir.joinpath("control_field_rejected.json").write_text(  # type: ignore[union-attr]
                json.dumps({"hits": hits, "payload": body}, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            raise ValueError(
                "deepseek response contains forbidden control fields: " + ", ".join(hits)
            )
        based = dict(body.get("based_on") or {})
        # The decision must be anchored to the exact snapshot that produced it,
        # regardless of what the model copied.
        based["snapshot_id"] = str(meta.get("snapshot_id", ""))
        based["map_version"] = int(meta.get("map_version", -1))
        based["evidence_version"] = int(meta.get("evidence_version", -1))
        body["based_on"] = based
        self.audit_dir.joinpath("decision_raw.json").write_text(  # type: ignore[union-attr]
            json.dumps(body, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        available = _evidence_refs(snapshot)
        refs = list(body.get("evidence_refs") or ())
        kept = [ref for ref in refs if str(ref) in available]
        dropped = [str(ref) for ref in refs if str(ref) not in available]
        if dropped:
            body["evidence_refs"] = kept
            notes = list(body.get("capability_notes") or ())
            notes.append("dropped_unindexed_evidence_refs:" + ",".join(dropped))
            body["capability_notes"] = notes
        decision = ScanDecisionV2.from_dict(body)
        self.audit_dir.joinpath("decision.json").write_text(  # type: ignore[union-attr]
            json.dumps(decision.as_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        return decision

    def _write_audit(self, record: Mapping[str, Any], payload: Mapping[str, Any], raw: pathlib.Path) -> None:
        if self.audit_dir is None:
            return
        self.audit_dir.joinpath("run_meta.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )


__all__ = [
    "IMAGE_KINDS",
    "LiveWorldToolRegistry",
    "MAX_PROMPT_CHARS",
    "PROMPT_IMAGE_KINDS",
    "RealVLMConfig",
    "RealVLMPolicy",
    "SYSTEM_PROMPT",
    "StaleSnapshotError",
    "THINKING_LEVELS",
    "TOOL_REGISTRY_VERSION",
    "ToolCallRecord",
    "ToolError",
    "ToolSpec",
    "VLM_LIVE_VERSION",
    "load_api_key",
]
