"""M4-3.2 Stage D1 — Experience Ledger minimal skeleton (schema ``m4-3.2.el.3``).

What this module is
-------------------
A write-side and read-side shell for one episode's execution experience: every
execution attempt (successful or failed) becomes one entry that keeps the
*predicted* gain and the *actual* gain in separate measurement scopes.  It is a
**side channel**: default off, and nothing here feeds candidate ranking, NBV
scoring or policy selection in Stage D1.  This module imports neither Isaac nor
``m2b``; wiring it into the loop is the lead's job.

On-disk projection (a documented deviation from the document-shaped schema)
---------------------------------------------------------------------------
The frozen schema describes a *document*::

    {schema_version, document_version, episode_id, entries[], ledger_status,
     ledger_ref_closure}

A JSONL line cannot carry that envelope, so the ledger streams the entries and
writes the envelope once when it closes::

    <root>/experience_ledger.jsonl       exactly one ``$defs/entry`` per line
    <root>/experience_ledger.meta.json   envelope projection from finalize()

``finalize()`` is the only writer of the meta file and writes it with tmp file +
``os.replace``; a crash in between leaves a readable JSONL and no meta
(``ledger_status`` unknown), never a half-written envelope.  The meta is a
*projection*: it carries ``entry_count`` instead of the full ``entries`` array,
so it is not itself a schema instance.

Frozen-schema constraints this writer enforces (D1-B audit)
-----------------------------------------------------------
* ``target.target_region_ids`` is always ``[]`` and
  ``target.target_region_binding`` is always ``"UNMAPPED"``: candidate region
  binding is not wired.  Caller-supplied region ids are dropped and the fact is
  recorded as ``region_aggregation: UNAVAILABLE`` in ``target.attribution_note``
  and in :meth:`ExperienceLedger.summary`.  The frozen schema is not edited.
* ``prediction.metric`` is always ``"VOXEL_EQUIVALENT"``; ``surface_gain`` and
  ``free_unknown_gain`` are ``int | null`` (the schema rejects floats), so float
  inputs are rounded to the nearest integer (Python ``round``) and the rounding
  is noted in ``target.attribution_note`` — ``prediction`` has no note field.
* ``actual.gain_scope`` is always ``"GLOBAL_STEP_DELTA"``: a one-step, whole-map
  delta, never a per-candidate or per-patch gain.
* ``comparison`` is fixed to ``DEFERRED`` / ``prediction_error: null`` /
  ``calibrated: false``; calibration is out of scope for D1.
* ``provenance`` is fixed to ``subject="EXPERIENCE_LEDGER_ENTRY"``,
  ``synthetic=false``, ``isolation_verified=true``.
* ``execution_id`` must match ``^exe_[A-Za-z0-9_.:-]+$`` and is never rewritten;
  an invalid id raises ``ValueError`` before anything touches disk.

Field gaps the frozen schema forbids (reported here, not patched)
-----------------------------------------------------------------
* ``target.target_region_ids`` has ``maxItems: 0`` — region-level actual gain
  cannot be attributed in this version, so ``region_aggregation`` is
  ``UNAVAILABLE`` everywhere.
* ``comparison.prediction_error`` may only be a number when ``status ==
  "COMPARABLE"``, which also requires calibrated prediction/actual availability;
  D1 cannot meet that, so the error stays ``null``.
* ``actual`` exposes whole-map voxel counts only: no per-patch or per-candidate
  actual gain exists, so ``attribution_status`` must stay ``PARTIAL`` or
  ``UNATTRIBUTED`` unless the caller independently proves patch attribution.
* ``ledger_ref_closure`` follows the D1 contract (every entry has a non-null
  ``identity.candidate_pool_version`` and a valid ``execution_id``).  The schema
  *description* also asks for (episode_id, execution_id) uniqueness and
  (snapshot_id, candidate_pool_version, candidate_id) traceability; that
  stricter test is not enforced here and is left for the Batch 5 decision.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import operator
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

from .recording.atomic import append_jsonl

SCHEMA_VERSION = "m4-3.2.el.3"
DOCUMENT_VERSION = "FROZEN"
LEDGER_FILENAME = "experience_ledger.jsonl"
META_FILENAME = "experience_ledger.meta.json"

EXECUTION_ID_PATTERN = re.compile(r"^exe_[A-Za-z0-9_.:-]+$")
CANDIDATE_ID_PATTERN = re.compile(r"^cand_[A-Za-z0-9_.:+\-]+$")

EXECUTION_STATUSES = ("OK", "FAILED", "INVALID_OBSERVATION", "TIMEOUT", "NOT_ATTEMPTED")
FUSION_STATUSES = ("FUSED", "REJECTED_BY_QUALITY_GATE", "NOT_ATTEMPTED", "UNKNOWN")
AVAILABILITY_VALUES = ("AVAILABLE", "DEGRADED", "UNKNOWN", "UNAVAILABLE", "STALE", "UNMAPPED")
ATTRIBUTION_STATUSES = ("ATTRIBUTED", "PARTIAL", "UNATTRIBUTED")
RECORDERS = ("StepRecorderV2", "SESSION_JSON", "SYNTHETIC_EXAMPLE")
LEDGER_STATUSES = ("OPEN", "CLOSED", "PARTIAL_WRITE")
EVIDENCE_REF_TYPES = (
    "PATCH",
    "FRONTIER",
    "REGION",
    "TOOL_RESULT",
    "SNAPSHOT",
    "HISTORY",
    "CANDIDATE",
)
ID_SCOPES = ("WORLD_GRID", "STRUCTURE_NAME", "PER_CALL", "EPISODE_LOCAL")

_PROVENANCE_SUBJECT = "EXPERIENCE_LEDGER_ENTRY"

_ENTRY_KEYS = {
    "execution_id",
    "episode_step",
    "attempt",
    "identity",
    "versions",
    "target",
    "prediction",
    "actual",
    "execution",
    "comparison",
    "provenance",
    "evidence_refs",
    "evidence_refs_availability",
}
_IDENTITY_KEYS = {
    "episode_id",
    "execution_id",
    "snapshot_id",
    "candidate_id",
    "candidate_pool_version",
    "decision_id",
    "plan_id",
}
_VERSIONS_KEYS = {
    "map_version",
    "map_content_version",
    "env_version",
    "evidence_version",
    "candidate_pool_version",
}
_TARGET_KEYS = {
    "target_patch_ids",
    "target_frontier_ids",
    "target_region_ids",
    "target_region_binding",
    "attribution_status",
    "attribution_note",
}
_PREDICTION_KEYS = {
    "surface_gain",
    "free_unknown_gain",
    "total_gain",
    "metric",
    "unit",
    "availability",
}
_ACTUAL_KEYS = {
    "new_surface_voxels",
    "new_free_voxels",
    "gain_scope",
    "availability",
    "note",
}
_EXECUTION_KEYS = {
    "status",
    "failure_reason",
    "moved",
    "position_error_m",
    "observation_valid",
    "fusion_status",
    "honest_failures",
    "executed_candidate_id",
}
_COMPARISON_KEYS = {"status", "prediction_error", "error_definition", "reason", "calibrated"}
_PROVENANCE_KEYS = {"subject", "synthetic", "isolation_verified", "recorder"}
_EVIDENCE_REF_KEYS = {"ref_type", "ref_id", "id_scope", "episode_id"}


# ---------------------------------------------------------------------------
# simulator status -> ledger enum
# ---------------------------------------------------------------------------
_STATUS_MAP = {
    "executed_ok": "OK",
    "execution_failed": "FAILED",
    "failed": "FAILED",
    "infeasible": "NOT_ATTEMPTED",
    "rejected": "NOT_ATTEMPTED",
    "safety_stopped": "NOT_ATTEMPTED",
    "not_attempted": "NOT_ATTEMPTED",
    "invalid_observation": "INVALID_OBSERVATION",
    "timeout": "TIMEOUT",
}


def ledger_execution_status(status: str) -> str:
    """Map a loop/executor status string onto the ledger ``execution.status`` enum.

    ``executed_ok`` -> ``OK``; ``execution_failed`` -> ``FAILED``;
    ``infeasible``/``rejected``/``safety_stopped`` -> ``NOT_ATTEMPTED``; every
    other unknown string also -> ``NOT_ATTEMPTED``.  A value that already is a
    ledger status is returned unchanged so the helper is idempotent.
    """

    if not isinstance(status, str):
        raise ValueError(f"execution status must be a string, got {type(status).__name__}")
    text = status.strip()
    if text in EXECUTION_STATUSES:
        return text
    return _STATUS_MAP.get(text.lower(), "NOT_ATTEMPTED")


# ---------------------------------------------------------------------------
# small validation helpers (raise, never silently rewrite)
# ---------------------------------------------------------------------------
def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _reject_unknown(mapping: Mapping[str, Any], allowed: Iterable[str], name: str) -> None:
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(f"{name} has keys the frozen schema forbids: {unknown}")


def _require_keys(mapping: Mapping[str, Any], required: Iterable[str], name: str) -> None:
    missing = sorted(set(required) - set(mapping))
    if missing:
        raise ValueError(f"{name} is missing required keys: {missing}")


def _require_enum(value: Any, allowed: Iterable[str], name: str) -> str:
    allowed = tuple(allowed)
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _optional_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be string|null, got {type(value).__name__}")
    return value


def _optional_int_strict(value: Any, name: str, *, minimum: int | None = None) -> int | None:
    """``int | null`` without rounding (versions, counters)."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be int|null, got bool")
    try:
        result = int(operator.index(value))  # also accepts numpy integers
    except TypeError as exc:
        raise ValueError(f"{name} must be int|null, got {type(value).__name__}") from exc
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    result = _optional_int_strict(value, name, minimum=minimum)
    if result is None:
        raise ValueError(f"{name} is required")
    return result


def _optional_int_rounded(value: Any, name: str, notes: list[str]) -> int | None:
    """``int | null`` with explicit float rounding (voxel-equivalent gains)."""

    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be int|null, got bool")
    try:
        return int(operator.index(value))
    except TypeError:
        pass
    if isinstance(value, (int, float)) or (
        hasattr(value, "__float__") and not isinstance(value, (str, bytes, bytearray))
    ):
        rounded = int(round(float(value)))
        notes.append(f"{name} rounded float->int ({value!r}->{rounded})")
        return rounded
    raise ValueError(f"{name} must be int|null, got {type(value).__name__}")


def _optional_number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be number|null, got bool")
    if isinstance(value, (int, float)):
        number = float(value)
    elif hasattr(value, "__float__") and not isinstance(value, (str, bytes, bytearray)):
        number = float(value)
    else:
        raise ValueError(f"{name} must be number|null, got {type(value).__name__}")
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _optional_bool(value: Any, name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if hasattr(value, "item") and isinstance(value.item(), bool):  # numpy.bool_
        return bool(value.item())
    raise ValueError(f"{name} must be bool|null, got {type(value).__name__}")


def _string_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not hasattr(value, "__iter__"):
        raise ValueError(f"{name} must be a list of strings")
    out: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise ValueError(f"{name}[{index}] must be str, got {type(item).__name__}")
        out.append(item)
    return out


def _merge_notes(existing: Any, additions: Iterable[str]) -> str | None:
    """Append caveats without duplicating them (append/re-validate is idempotent)."""

    text = ""
    if existing is not None:
        text = _require_text(existing, "note") if existing else ""
    for item in additions:
        if item not in text:
            text = f"{text}; {item}" if text else item
    return text or None


# ---------------------------------------------------------------------------
# entry normalizers (each one owns its schema node)
# ---------------------------------------------------------------------------
def _require_execution_id(value: Any) -> str:
    if not isinstance(value, str) or not EXECUTION_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"execution_id must match {EXECUTION_ID_PATTERN.pattern!r} "
            f"(server-minted, never rewritten), got {value!r}"
        )
    return value


def _normalize_identity(identity: Any, *, execution_id: str) -> dict[str, Any]:
    identity = _require_mapping(identity, "identity")
    _reject_unknown(identity, _IDENTITY_KEYS, "identity")
    _require_keys(identity, ("episode_id", "snapshot_id", "candidate_id", "candidate_pool_version"), "identity")
    data = dict(identity)
    claimed = data.get("execution_id")
    if claimed is not None and claimed != execution_id:
        raise ValueError(
            f"identity.execution_id {claimed!r} != entry execution_id {execution_id!r}"
        )
    out: dict[str, Any] = {
        "episode_id": _require_text(data["episode_id"], "identity.episode_id"),
        "execution_id": execution_id,
        "snapshot_id": _optional_text(data["snapshot_id"], "identity.snapshot_id"),
        "candidate_id": _optional_text(data["candidate_id"], "identity.candidate_id"),
        "candidate_pool_version": _optional_int_strict(
            data["candidate_pool_version"], "identity.candidate_pool_version", minimum=0
        ),
    }
    for key in ("decision_id", "plan_id"):
        if key in data:
            out[key] = _optional_text(data[key], f"identity.{key}")
    return out


def _normalize_versions(versions: Any, *, fallback_pool_version: int | None) -> dict[str, Any]:
    versions = _require_mapping(versions, "versions")
    _reject_unknown(versions, _VERSIONS_KEYS, "versions")
    data = dict(versions)
    if data.get("candidate_pool_version") is None:
        data["candidate_pool_version"] = fallback_pool_version
    _require_keys(
        data,
        ("map_version", "map_content_version", "env_version", "candidate_pool_version"),
        "versions",
    )
    out: dict[str, Any] = {
        "map_version": _optional_int_strict(data["map_version"], "versions.map_version", minimum=0),
        "map_content_version": _optional_int_strict(
            data["map_content_version"], "versions.map_content_version", minimum=0
        ),
        "env_version": _optional_int_strict(data["env_version"], "versions.env_version", minimum=0),
        "candidate_pool_version": _optional_int_strict(
            data["candidate_pool_version"], "versions.candidate_pool_version", minimum=0
        ),
    }
    if "evidence_version" in data:
        out["evidence_version"] = _optional_int_strict(
            data["evidence_version"], "versions.evidence_version", minimum=0
        )
    return out


def _normalize_target(target: Any) -> dict[str, Any]:
    target = _require_mapping(target, "target")
    _reject_unknown(target, _TARGET_KEYS, "target")
    _require_keys(
        target,
        ("target_patch_ids", "target_frontier_ids", "target_region_binding", "attribution_status"),
        "target",
    )
    patches = _string_list(target["target_patch_ids"], "target.target_patch_ids")
    frontiers = _string_list(target["target_frontier_ids"], "target.target_frontier_ids")
    dropped_regions = _string_list(target.get("target_region_ids"), "target.target_region_ids")
    binding = target["target_region_binding"]
    if not isinstance(binding, str):
        raise ValueError("target.target_region_binding must be a string")
    attribution = _require_enum(
        target["attribution_status"], ATTRIBUTION_STATUSES, "target.attribution_status"
    )
    if attribution == "ATTRIBUTED" and not patches:
        raise ValueError(
            "target.attribution_status=ATTRIBUTED requires at least one target_patch_ids entry"
        )
    notes: list[str] = []
    if dropped_regions:
        notes.append(
            "region_aggregation: UNAVAILABLE "
            "(target_region_ids dropped: frozen schema maxItems 0)"
        )
    if binding != "UNMAPPED":
        notes.append(f"target_region_binding forced to UNMAPPED (caller sent {binding!r})")
    out: dict[str, Any] = {
        "target_patch_ids": patches,
        "target_frontier_ids": frontiers,
        "target_region_ids": [],
        "target_region_binding": "UNMAPPED",
        "attribution_status": attribution,
    }
    note = _merge_notes(target.get("attribution_note"), notes)
    if note is not None:
        out["attribution_note"] = note
    return out


def _normalize_prediction(prediction: Any) -> tuple[dict[str, Any], list[str]]:
    prediction = _require_mapping(prediction, "prediction")
    _reject_unknown(prediction, _PREDICTION_KEYS, "prediction")
    _require_keys(prediction, ("surface_gain", "total_gain"), "prediction")
    notes: list[str] = []
    surface = _optional_int_rounded(
        prediction.get("surface_gain"), "prediction.surface_gain", notes
    )
    free = _optional_int_rounded(
        prediction.get("free_unknown_gain"), "prediction.free_unknown_gain", notes
    )
    total = _optional_number(prediction.get("total_gain"), "prediction.total_gain")
    metric = prediction.get("metric", "VOXEL_EQUIVALENT")
    if metric != "VOXEL_EQUIVALENT":
        raise ValueError(f"prediction.metric must be 'VOXEL_EQUIVALENT', got {metric!r}")
    availability = prediction.get("availability")
    if availability is None:
        availability = "AVAILABLE" if (surface is not None or total is not None) else "UNAVAILABLE"
    out: dict[str, Any] = {
        "surface_gain": surface,
        "total_gain": total,
        "metric": "VOXEL_EQUIVALENT",
        "availability": _require_enum(
            availability, AVAILABILITY_VALUES, "prediction.availability"
        ),
    }
    if free is not None:
        out["free_unknown_gain"] = free
    if prediction.get("unit") is not None:
        out["unit"] = _require_enum(
            prediction["unit"], ("voxel", "voxel_equivalent"), "prediction.unit"
        )
    return out, notes


def _normalize_actual(actual: Any) -> dict[str, Any]:
    actual = _require_mapping(actual, "actual")
    _reject_unknown(actual, _ACTUAL_KEYS, "actual")
    _require_keys(actual, ("new_surface_voxels", "new_free_voxels"), "actual")
    notes: list[str] = []
    surface = _optional_int_rounded(
        actual.get("new_surface_voxels"), "actual.new_surface_voxels", notes
    )
    free = _optional_int_rounded(actual.get("new_free_voxels"), "actual.new_free_voxels", notes)
    scope = actual.get("gain_scope", "GLOBAL_STEP_DELTA")
    if scope != "GLOBAL_STEP_DELTA":
        raise ValueError(f"actual.gain_scope must be 'GLOBAL_STEP_DELTA', got {scope!r}")
    availability = actual.get("availability")
    if availability is None:
        availability = "AVAILABLE" if surface is not None else "UNAVAILABLE"
    out: dict[str, Any] = {
        "new_surface_voxels": surface,
        "new_free_voxels": free,
        "gain_scope": "GLOBAL_STEP_DELTA",
        "availability": _require_enum(availability, AVAILABILITY_VALUES, "actual.availability"),
    }
    note = _merge_notes(actual.get("note"), notes)
    if note is not None:
        out["note"] = note
    return out


def _normalize_execution(execution: Any) -> dict[str, Any]:
    execution = _require_mapping(execution, "execution")
    _reject_unknown(execution, _EXECUTION_KEYS, "execution")
    _require_keys(execution, ("status", "observation_valid", "fusion_status"), "execution")
    status = execution["status"]
    if not isinstance(status, str) or status not in EXECUTION_STATUSES:
        raise ValueError(
            f"execution.status {status!r} is not a ledger status {EXECUTION_STATUSES}; "
            "map simulator status with ledger_execution_status()"
        )
    fusion = _require_enum(
        execution["fusion_status"], FUSION_STATUSES, "execution.fusion_status"
    )
    reason = _optional_text(execution.get("failure_reason"), "execution.failure_reason")
    if status == "FAILED" and not (reason and reason.strip()):
        raise ValueError("execution.status=FAILED requires a non-empty failure_reason")
    out: dict[str, Any] = {
        "status": status,
        "observation_valid": _optional_bool(
            execution["observation_valid"], "execution.observation_valid"
        ),
        "fusion_status": fusion,
    }
    if reason is not None:
        out["failure_reason"] = reason
    moved = _optional_bool(execution.get("moved"), "execution.moved")
    if moved is not None:
        out["moved"] = moved
    position_error = _optional_number(
        execution.get("position_error_m"), "execution.position_error_m"
    )
    if position_error is not None:
        out["position_error_m"] = position_error
    honest = _string_list(execution.get("honest_failures"), "execution.honest_failures")
    if honest:
        out["honest_failures"] = honest
    executed = _optional_text(
        execution.get("executed_candidate_id"), "execution.executed_candidate_id"
    )
    if executed is not None:
        if not CANDIDATE_ID_PATTERN.fullmatch(executed):
            raise ValueError(
                f"execution.executed_candidate_id {executed!r} does not match "
                f"{CANDIDATE_ID_PATTERN.pattern!r}"
            )
        out["executed_candidate_id"] = executed
    return out


def _normalize_comparison(comparison: Any) -> dict[str, Any]:
    if comparison is None:
        return {"status": "DEFERRED", "prediction_error": None, "calibrated": False}
    comparison = _require_mapping(comparison, "comparison")
    _reject_unknown(comparison, _COMPARISON_KEYS, "comparison")
    status = comparison.get("status", "DEFERRED")
    if status != "DEFERRED":
        raise ValueError(
            f"comparison.status must be DEFERRED in Stage D1 (calibration deferred), got {status!r}"
        )
    if comparison.get("prediction_error") is not None:
        raise ValueError(
            "comparison.prediction_error must be null unless status=COMPARABLE "
            "(schema only allows an error for COMPARABLE entries)"
        )
    if comparison.get("calibrated", False) is not False:
        raise ValueError("comparison.calibrated is const false in schema m4-3.2.el.3")
    if comparison.get("error_definition") is not None:
        raise ValueError("comparison.error_definition must be null unless status=COMPARABLE")
    out: dict[str, Any] = {"status": "DEFERRED", "prediction_error": None, "calibrated": False}
    reason = _optional_text(comparison.get("reason"), "comparison.reason")
    if reason is not None:
        out["reason"] = reason
    return out


def _normalize_provenance(provenance: Any) -> dict[str, Any]:
    if provenance is None:
        return {
            "subject": _PROVENANCE_SUBJECT,
            "synthetic": False,
            "isolation_verified": True,
            "recorder": "SESSION_JSON",
        }
    provenance = _require_mapping(provenance, "provenance")
    _reject_unknown(provenance, _PROVENANCE_KEYS, "provenance")
    subject = provenance.get("subject", _PROVENANCE_SUBJECT)
    if subject != _PROVENANCE_SUBJECT:
        raise ValueError(f"provenance.subject must be {_PROVENANCE_SUBJECT!r}, got {subject!r}")
    if provenance.get("synthetic", False) is not False:
        raise ValueError("provenance.synthetic is false by D1 contract")
    if provenance.get("isolation_verified", True) is not True:
        raise ValueError("provenance.isolation_verified is const true in schema m4-3.2.el.3")
    return {
        "subject": _PROVENANCE_SUBJECT,
        "synthetic": False,
        "isolation_verified": True,
        "recorder": _require_enum(
            provenance.get("recorder", "SESSION_JSON"), RECORDERS, "provenance.recorder"
        ),
    }


def _normalize_evidence_refs(refs: Any) -> list[dict[str, Any]] | None:
    if refs is None:
        return None
    if isinstance(refs, (str, bytes, bytearray)) or not hasattr(refs, "__iter__"):
        raise ValueError("evidence_refs must be a list of mappings")
    out: list[dict[str, Any]] = []
    for index, ref in enumerate(refs):
        name = f"evidence_refs[{index}]"
        ref = _require_mapping(ref, name)
        _reject_unknown(ref, _EVIDENCE_REF_KEYS, name)
        _require_keys(ref, ("ref_type", "ref_id", "episode_id"), name)
        item: dict[str, Any] = {
            "ref_type": _require_enum(ref["ref_type"], EVIDENCE_REF_TYPES, f"{name}.ref_type"),
            "ref_id": _require_text(ref["ref_id"], f"{name}.ref_id"),
            "episode_id": _require_text(ref["episode_id"], f"{name}.episode_id"),
        }
        if ref.get("id_scope") is not None:
            item["id_scope"] = _require_enum(ref["id_scope"], ID_SCOPES, f"{name}.id_scope")
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# public builder
# ---------------------------------------------------------------------------
def build_entry(
    *,
    execution_id: str,
    episode_step: int,
    attempt: int = 0,
    identity: Mapping[str, Any],
    versions: Mapping[str, Any],
    target: Mapping[str, Any],
    prediction: Mapping[str, Any],
    actual: Mapping[str, Any],
    execution: Mapping[str, Any],
    comparison: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    evidence_refs: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one schema-valid ``$defs/entry`` and validate every frozen constraint.

    Raises ``ValueError`` (never rewrites silently) for an invalid execution id,
    a missing/unknown key, an out-of-enum value, a non-null ``prediction_error``,
    a non-``DEFERRED`` comparison, or ``FUSED`` with unavailable actual gain.
    Float voxel gains are rounded to ``int`` and the rounding is noted.
    """

    execution_id = _require_execution_id(execution_id)
    step = _require_int(episode_step, "episode_step", minimum=0)
    attempt_no = _require_int(attempt, "attempt", minimum=0)

    identity_out = _normalize_identity(identity, execution_id=execution_id)
    versions_out = _normalize_versions(
        versions, fallback_pool_version=identity_out["candidate_pool_version"]
    )
    identity_pool = identity_out["candidate_pool_version"]
    versions_pool = versions_out["candidate_pool_version"]
    if identity_pool is not None and versions_pool is not None and identity_pool != versions_pool:
        raise ValueError(
            "identity.candidate_pool_version "
            f"{identity_pool} != versions.candidate_pool_version {versions_pool}"
        )

    target_out = _normalize_target(target)
    prediction_out, prediction_notes = _normalize_prediction(prediction)
    actual_out = _normalize_actual(actual)
    execution_out = _normalize_execution(execution)

    if execution_out["fusion_status"] == "FUSED" and actual_out["availability"] != "AVAILABLE":
        raise ValueError(
            "execution.fusion_status=FUSED requires actual.availability=AVAILABLE "
            "(schema allOf)"
        )
    if prediction_notes:
        target_out["attribution_note"] = _merge_notes(
            target_out.get("attribution_note"), prediction_notes
        )

    entry: dict[str, Any] = {
        "execution_id": execution_id,
        "episode_step": step,
        "attempt": attempt_no,
        "identity": identity_out,
        "versions": versions_out,
        "target": target_out,
        "prediction": prediction_out,
        "actual": actual_out,
        "execution": execution_out,
        "comparison": _normalize_comparison(comparison),
        "provenance": _normalize_provenance(provenance),
    }
    if evidence_refs is not None:
        refs = _normalize_evidence_refs(evidence_refs)
        entry["evidence_refs"] = refs
        entry["evidence_refs_availability"] = "AVAILABLE" if refs else "NOT_IMPLEMENTED"
    return entry


# ---------------------------------------------------------------------------
# streaming ledger
# ---------------------------------------------------------------------------
class ExperienceLedger:
    """Append-only JSONL experience ledger for one episode (default off).

    Lazy by design: constructing the ledger touches nothing.  The first
    ``append()`` creates the episode directory and the JSONL file; the meta
    envelope appears only when :meth:`finalize` is called.
    """

    def __init__(
        self,
        root: str | Path,
        episode_id: str,
        *,
        run_id: str | None = None,
        recorder: str = "SESSION_JSON",
    ) -> None:
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be a non-empty string")
        self.episode_id = episode_id
        self.root = Path(root)
        self.run_id = None if run_id is None else str(run_id)
        self.recorder = _require_enum(recorder, RECORDERS, "recorder")
        self.path = self.root / LEDGER_FILENAME
        self.meta_path = self.root / META_FILENAME
        self.malformed_lines = 0
        self.tail_malformed_lines = 0
        self.last_line_sha256: str | None = None

    # -- write side ---------------------------------------------------------
    def append(
        self, entry: Mapping[str, Any] | None = None, **fields: Any
    ) -> dict[str, Any]:
        """Append one entry (built from ``fields`` or re-validated when given).

        Creates the directory/file on first use, then writes exactly one JSON
        line with ``O_APPEND`` + ``fsync`` and returns the normalized entry.
        """

        if entry is not None:
            if fields:
                raise ValueError("append() takes either entry or keyword fields, not both")
            payload = self._check_entry(entry)
        else:
            if not fields:
                raise ValueError("append() needs an entry mapping or entry fields")
            identity = fields.get("identity")
            if isinstance(identity, Mapping):
                identity = dict(identity)
                identity.setdefault("episode_id", self.episode_id)
                fields["identity"] = identity
            provenance = fields.get("provenance")
            if provenance is None:
                fields["provenance"] = {
                    "subject": _PROVENANCE_SUBJECT,
                    "synthetic": False,
                    "isolation_verified": True,
                    "recorder": self.recorder,
                }
            else:
                provenance = dict(provenance)
                provenance.setdefault("recorder", self.recorder)
                fields["provenance"] = provenance
            payload = build_entry(**fields)

        identity_episode = payload["identity"]["episode_id"]
        if identity_episode != self.episode_id:
            raise ValueError(
                f"entry identity.episode_id {identity_episode!r} != ledger episode_id "
                f"{self.episode_id!r} (episode isolation)"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        self.last_line_sha256 = append_jsonl(self.path, payload)
        return payload

    def _check_entry(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(entry, Mapping):
            raise ValueError(f"entry must be a mapping, got {type(entry).__name__}")
        unknown = sorted(set(entry) - _ENTRY_KEYS)
        if unknown:
            raise ValueError(f"entry has keys the frozen schema forbids: {unknown}")
        kwargs: dict[str, Any] = {
            key: entry[key]
            for key in (
                "execution_id",
                "episode_step",
                "attempt",
                "identity",
                "versions",
                "target",
                "prediction",
                "actual",
                "execution",
                "comparison",
                "provenance",
            )
            if key in entry
        }
        for required in (
            "execution_id",
            "episode_step",
            "identity",
            "versions",
            "target",
            "prediction",
            "actual",
            "execution",
        ):
            if required not in kwargs:
                raise ValueError(f"entry is missing required key {required!r}")
        refs = entry.get("evidence_refs")
        kwargs["evidence_refs"] = refs
        built = build_entry(**kwargs)
        claimed = entry.get("evidence_refs_availability")
        if claimed is not None:
            if refs is None:
                raise ValueError("evidence_refs_availability requires evidence_refs")
            if claimed != built["evidence_refs_availability"]:
                raise ValueError(
                    "evidence_refs_availability "
                    f"{claimed!r} contradicts computed {built['evidence_refs_availability']!r}"
                )
        return built

    def finalize(self, status: str = "CLOSED") -> dict[str, Any]:
        """Write the meta envelope (tmp file + ``os.replace``) and return it."""

        status = _require_enum(status, LEDGER_STATUSES, "ledger_status")
        summary = self.summary()
        self.root.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "document_version": DOCUMENT_VERSION,
            "episode_id": self.episode_id,
            "run_id": self.run_id,
            "recorder": self.recorder,
            "entry_count": summary["entries"],
            "ledger_status": status,
            "ledger_ref_closure": summary["ledger_ref_closure"],
            "malformed_lines": summary["malformed_lines"],
            "finalized_at_utc": _utc_now(),
        }
        _write_json_atomic(self.meta_path, meta)
        return meta

    # -- read side ----------------------------------------------------------
    def read_all(self) -> list[dict[str, Any]]:
        """All parseable entries in file order; damaged lines are skipped/counted."""

        entries, malformed = self._scan()
        self.malformed_lines = malformed
        return entries

    def read_recent(self, n: int) -> list[dict[str, Any]]:
        """Up to ``n`` newest parseable entries, newest first.

        Reads backwards from the end of the file; malformed lines are skipped
        and counted in ``tail_malformed_lines`` instead of failing the read.
        """

        if not isinstance(n, int) or isinstance(n, bool):
            raise ValueError(f"read_recent(n) requires an int, got {type(n).__name__}")
        if n <= 0 or not self.path.is_file():
            self.tail_malformed_lines = 0
            return []
        entries: list[dict[str, Any]] = []
        malformed = 0
        for raw in _iter_lines_reverse(self.path):
            if not raw.strip():
                continue
            payload = _parse_line(raw)
            if payload is None:
                malformed += 1
                continue
            entries.append(payload)
            if len(entries) >= n:
                break
        self.tail_malformed_lines = malformed
        return entries

    def summary(self) -> dict[str, Any]:
        """Aggregate counters over the whole journal (read-only, no schema dep)."""

        entries, malformed = self._scan()
        self.malformed_lines = malformed
        by_candidate: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        predicted_surface = 0
        actual_surface = 0
        ratios: list[float] = []
        closure_ok = True

        for entry in entries:
            identity = entry.get("identity")
            identity = identity if isinstance(identity, Mapping) else {}
            candidate = identity.get("candidate_id")
            key = candidate if isinstance(candidate, str) and candidate else "NO_CANDIDATE"
            by_candidate[key] = by_candidate.get(key, 0) + 1

            execution = entry.get("execution")
            execution = execution if isinstance(execution, Mapping) else {}
            status = execution.get("status")
            status_key = status if isinstance(status, str) else "UNKNOWN"
            status_counts[status_key] = status_counts.get(status_key, 0) + 1

            prediction = entry.get("prediction")
            prediction = prediction if isinstance(prediction, Mapping) else {}
            actual = entry.get("actual")
            actual = actual if isinstance(actual, Mapping) else {}
            predicted_gain = prediction.get("surface_gain")
            actual_gain = actual.get("new_surface_voxels")
            if _is_int(predicted_gain):
                predicted_surface += predicted_gain
            if _is_int(actual_gain):
                actual_surface += actual_gain
            if _is_int(predicted_gain) and _is_int(actual_gain) and predicted_gain > 0:
                ratios.append(actual_gain / predicted_gain)

            pool_version = identity.get("candidate_pool_version")
            execution_id = entry.get("execution_id")
            if (
                not _is_int(pool_version)
                or not isinstance(execution_id, str)
                or not EXECUTION_ID_PATTERN.fullmatch(execution_id)
            ):
                closure_ok = False

        return {
            "entries": len(entries),
            "by_candidate": by_candidate,
            "status_counts": status_counts,
            "predicted_surface_sum": predicted_surface,
            "actual_surface_sum": actual_surface,
            "mean_ratio": (sum(ratios) / len(ratios)) if ratios else None,
            "malformed_lines": malformed,
            "region_aggregation": "UNAVAILABLE",
            "ledger_ref_closure": "CLOSED" if closure_ok else "BROKEN",
        }

    # -- internals ----------------------------------------------------------
    def _scan(self) -> tuple[list[dict[str, Any]], int]:
        if not self.path.is_file():
            return [], 0
        entries: list[dict[str, Any]] = []
        malformed = 0
        with self.path.open("rb") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                payload = _parse_line(raw)
                if payload is None:
                    malformed += 1
                    continue
                entries.append(payload)
        return entries, malformed


def load_summary(root: str | Path, episode_id: str) -> dict[str, Any]:
    """Read-only summary for an episode directory; includes ``meta`` when frozen."""

    ledger = ExperienceLedger(root, episode_id)
    summary = ledger.summary()
    meta: dict[str, Any] | None = None
    if ledger.meta_path.is_file():
        try:
            loaded = json.loads(ledger.meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"unreadable ledger meta {ledger.meta_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"ledger meta {ledger.meta_path} is not a JSON object")
        if loaded.get("episode_id") != episode_id:
            raise ValueError(
                f"ledger meta episode_id {loaded.get('episode_id')!r} != {episode_id!r}"
            )
        meta = loaded
    summary["meta"] = meta
    return summary


# ---------------------------------------------------------------------------
# file helpers
# ---------------------------------------------------------------------------
def _parse_line(raw: bytes) -> dict[str, Any] | None:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _iter_lines_reverse(path: Path, *, chunk_size: int = 65536):
    """Yield raw lines newest-first, reading backwards in bounded chunks."""

    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        remaining = handle.tell()
        buffer = b""
        while remaining > 0:
            step = min(chunk_size, remaining)
            remaining -= step
            handle.seek(remaining)
            buffer = handle.read(step) + buffer
            parts = buffer.split(b"\n")
            buffer = parts[0]
            for part in reversed(parts[1:]):
                yield part
        if buffer:
            yield buffer


def _write_json_atomic(path: Path, payload: Any) -> None:
    data = json.dumps(
        payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
