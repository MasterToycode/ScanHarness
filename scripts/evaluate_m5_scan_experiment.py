"""M5: offline evaluation of the paired Local-Greedy vs Real-VLM scan runs.

Reads completed ``run_m4_2_live_scan.py`` episodes, never Isaac.  Ground truth
is touched **only here** (offline scoring); the online loop never saw it.

GT is resolved per object from :data:`GT_REGISTRY`.  An ``object_id`` with no
registered GT is a fatal error and is never scored against the aircraft GT.
Episodes are paired on ``pair_id = object_id:init_pose_id:condition`` instead
of directory order; a pair that is not exactly one A + one B is reported as
``pair_status="incomplete"`` and is never silently averaged or dropped.

Outputs (``--out``):
    GT_RECONSTRUCTION_METRICS.csv
    COVERAGE_VS_ACTION.csv
    COVERAGE_VS_TIME.csv
    GREEDY_VS_VLM_RESULTS.csv
    API_COST_AND_LATENCY.csv
    VLM_DECISION_TRACE.jsonl
    COMPLETION_DECISION_TRACE.jsonl
    PAIR_SUMMARY.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys
from typing import Any, Iterable, Mapping

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from offline_eval.metrics import evaluate_cloud, load_gt_mesh, sample_gt_surface  # noqa: E402

DEFAULT_GT = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
DEFAULT_GT_LIFT = 0.45
DEFAULT_SAMPLES = 8000
TOLS_CM = (1, 2, 4)

# object_id -> GT mesh + the Z lift that places it in the run's world frame.
# Adding an object means adding one entry here.  There is deliberately no
# fallback entry: a run tagged with an unknown object fails instead of being
# scored against the aircraft GT.
GT_REGISTRY: dict[str, dict[str, Any]] = {
    "aircraft_s3": {"gt": PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj", "lift": 0.45},
    "aircraft_full": {
        "gt": PROJECT_ROOT / "assets" / "aircraft_full" / "processed" / "aircraft_full.obj",
        "lift": 0.45,
    },
    "mug": {"gt": PROJECT_ROOT / "assets" / "m5_generic" / "mug_gt.obj", "lift": 0.0},
    "chair": {"gt": PROJECT_ROOT / "assets" / "m5_generic" / "chair_gt.obj", "lift": 0.0},
}

PROVENANCE_FIELDS = (
    "object_id",
    "gt_sha256",
    "init_pose_id",
    "condition",
    "pair_id",
    "pair_status",
)
_RUN_PROVENANCE_KEYS = ("object_id", "init_pose_id", "condition", "pair_id", "gt_sha256")
_RUN_METADATA_BLOCKS = ("metadata", "run_metadata", "run_meta", "provenance", "experiment")
_SHA256_CACHE: dict[pathlib.Path, str] = {}


def _json(path: pathlib.Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - missing/corrupt artifact is reported, not fatal
        return default


def _write_csv(path: pathlib.Path, rows: list[Mapping[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def _write_jsonl(path: pathlib.Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _tol(block: Mapping[str, Any] | None, key: str, cm: int) -> float | None:
    if not isinstance(block, Mapping):
        return None
    value = block.get(key)
    if not isinstance(value, Mapping):
        return None
    raw = value.get(f"{cm / 100:.2f}m")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _group_of(name: str) -> str:
    lowered = name.lower()
    if "_a_" in lowered or lowered.startswith("m5_a") or "local_greedy" in lowered:
        return "A"
    if "_b_" in lowered or lowered.startswith("m5_b") or "global_vlm" in lowered:
        return "B"
    return "?"


def _text_value(value: Any) -> str | None:
    """A metadata scalar as text; blanks and structured values count as absent."""

    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _sha256_file(path: pathlib.Path) -> str:
    resolved = path.resolve()
    cached = _SHA256_CACHE.get(resolved)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _SHA256_CACHE[resolved] = value
    return value


def _run_metadata(episode: pathlib.Path, report: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Metadata blocks the run itself wrote, in lookup priority order."""

    blocks: list[Mapping[str, Any]] = [report]
    for key in _RUN_METADATA_BLOCKS:
        block = report.get(key)
        if isinstance(block, Mapping):
            blocks.append(block)
    sidecar = _json(episode / "metadata.json", {})
    if isinstance(sidecar, Mapping):
        blocks.append(sidecar)
        nested = sidecar.get("metadata")
        if isinstance(nested, Mapping):
            blocks.append(nested)
    return blocks


def _recorded_provenance(episode: pathlib.Path, report: Mapping[str, Any]) -> dict[str, str | None]:
    """Values recorded by the run; never inferred from its name or contents."""

    blocks = _run_metadata(episode, report)
    recorded: dict[str, str | None] = {}
    for key in _RUN_PROVENANCE_KEYS:
        recorded[key] = None
        for block in blocks:
            candidate = _text_value(block.get(key))
            if candidate is not None:
                recorded[key] = candidate
                break
    return recorded


def _resolve_gt(
    object_id: str | None, episode: pathlib.Path, args: argparse.Namespace
) -> tuple[pathlib.Path, float]:
    """Registry GT for a tagged run, explicit ``--gt`` only for legacy runs."""

    if object_id is None:
        path = pathlib.Path(args.gt) if args.gt else DEFAULT_GT
        lift = DEFAULT_GT_LIFT if args.gt_lift is None else float(args.gt_lift)
    else:
        entry = GT_REGISTRY.get(object_id)
        if entry is None:
            known = ", ".join(sorted(GT_REGISTRY))
            raise SystemExit(
                f"unknown object_id '{object_id}' in episode '{episode.name}': no GT registered "
                f"(known object ids: {known}); refusing to fall back to the aircraft GT"
            )
        if args.gt is not None or args.gt_lift is not None:
            raise SystemExit(
                f"episode '{episode.name}' resolves object_id '{object_id}'; --gt/--gt-lift are "
                "legacy-only, register the object in GT_REGISTRY instead"
            )
        path = pathlib.Path(entry["gt"])
        lift = float(entry["lift"])
    resolved = path.resolve()
    if not resolved.is_file():
        raise SystemExit(
            f"GT mesh for episode '{episode.name}' (object_id={object_id!r}) not found: {resolved}"
        )
    return resolved, lift


def _episode_provenance(
    episode: pathlib.Path, report: Mapping[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """Provenance for one episode: run metadata first, command line second."""

    recorded = _recorded_provenance(episode, report)
    provenance: dict[str, Any] = {
        "object_id": recorded["object_id"] or _text_value(args.object_id),
        "init_pose_id": recorded["init_pose_id"] or _text_value(args.init_pose_id),
        "condition": recorded["condition"] or _text_value(args.condition),
    }
    computed_pair = (
        f"{provenance['object_id']}:{provenance['init_pose_id']}:{provenance['condition']}"
        if all(provenance[key] for key in ("object_id", "init_pose_id", "condition"))
        else None
    )
    if recorded["pair_id"] and computed_pair and recorded["pair_id"] != computed_pair:
        raise SystemExit(
            f"episode '{episode.name}' records pair_id '{recorded['pair_id']}' but its "
            f"object_id/init_pose_id/condition imply '{computed_pair}'"
        )
    if recorded["pair_id"] and not computed_pair:
        absent = [
            key
            for key in ("object_id", "init_pose_id", "condition")
            if not provenance[key]
        ]
        raise SystemExit(
            f"episode '{episode.name}' records pair_id '{recorded['pair_id']}' without "
            f"{', '.join(absent)}; refusing to score a pair whose GT object is unknown"
        )
    provenance["pair_id"] = recorded["pair_id"] or computed_pair
    gt_path, lift = _resolve_gt(provenance["object_id"], episode, args)
    provenance["gt_path"] = gt_path
    provenance["lift"] = lift
    # The run's recorded hash wins: it is the GT the data was captured against.
    provenance["gt_sha256"] = recorded["gt_sha256"] or _sha256_file(gt_path)
    return provenance


def _provenance_columns(provenance: Mapping[str, Any]) -> dict[str, Any]:
    return {key: provenance.get(key) for key in _RUN_PROVENANCE_KEYS}


def _load_gt(
    provenance: Mapping[str, Any],
    cache: dict[tuple[str, float], tuple[Any, np.ndarray]],
    samples: int,
) -> tuple[Any, np.ndarray]:
    key = (str(provenance["gt_path"]), float(provenance["lift"]))
    if key not in cache:
        mesh = load_gt_mesh(provenance["gt_path"], lift_m=float(provenance["lift"]))
        gt_samples, _sampling = sample_gt_surface(mesh, count=int(samples))
        cache[key] = (mesh, gt_samples)
    return cache[key]


def _group_by_pair(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        pair_id = row.get("pair_id")
        if pair_id:
            grouped.setdefault(str(pair_id), []).append(row)
    return grouped


def _validate_pair_gt(groups: Mapping[str, list[Mapping[str, Any]]]) -> None:
    """One pair must be scored against exactly one GT (fatal otherwise)."""

    for pair_id, members in groups.items():
        observed: dict[str, list[str]] = {}
        for member in members:
            observed.setdefault(str(member.get("gt_sha256")), []).append(str(member.get("episode")))
        if len(observed) > 1:
            detail = "; ".join(f"{digest}: {', '.join(names)}" for digest, names in observed.items())
            raise SystemExit(
                f"fatal GT mismatch inside pair_id '{pair_id}' (same pair, different GT): {detail}"
            )


def _pair_entries(groups: Mapping[str, list[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Pair summary that never averages or hides a non-1:1 pair."""

    entries: list[dict[str, Any]] = []
    for index, (pair_id, members) in enumerate(sorted(groups.items())):
        arms: dict[str, list[str]] = {}
        for member in members:
            arms.setdefault(str(member.get("group")), []).append(str(member.get("episode")))
        counts = {group: len(names) for group, names in arms.items()}
        missing = [group for group in ("A", "B") if counts.get(group, 0) == 0]
        duplicated = [group for group in ("A", "B") if counts.get(group, 0) > 1]
        unexpected = sorted(group for group in arms if group not in ("A", "B"))
        complete = counts.get("A") == 1 and counts.get("B") == 1 and not unexpected
        entry: dict[str, Any] = {
            "pair": index,
            "pair_id": pair_id,
            "pair_status": "complete" if complete else "incomplete",
            "gt_sha256": members[0].get("gt_sha256"),
            "arm_counts": counts,
            "arms": arms,
            "missing_arms": missing,
            "duplicate_arms": duplicated,
            "unexpected_arms": unexpected,
            "A": arms["A"][0] if len(arms.get("A", ())) == 1 else None,
            "B": arms["B"][0] if len(arms.get("B", ())) == 1 else None,
        }
        if complete:
            a = next(member for member in members if member.get("group") == "A")
            b = next(member for member in members if member.get("group") == "B")
            entry["delta_recall_2cm"] = _delta(b.get("recall_2cm"), a.get("recall_2cm"))
            entry["delta_recall_4cm"] = _delta(b.get("recall_4cm"), a.get("recall_4cm"))
            entry["delta_steps"] = _delta(b.get("decision_steps"), a.get("decision_steps"))
            entry["detail"] = "expected 1 A + 1 B; got A=1, B=1"
        else:
            entry["delta_recall_2cm"] = None
            entry["delta_recall_4cm"] = None
            entry["delta_steps"] = None
            parts = [
                "expected 1 A + 1 B; got "
                + ", ".join(f"{group}={count}" for group, count in sorted(counts.items()))
            ]
            if missing:
                parts.append("missing " + "/".join(missing))
            if duplicated:
                parts.append("duplicated " + "/".join(duplicated))
            if unexpected:
                parts.append("unexpected group(s) " + "/".join(unexpected))
            entry["detail"] = "; ".join(parts)
        entries.append(entry)
    return entries


def _group_means(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_group.setdefault(str(row.get("group")), []).append(row)
    means: dict[str, Any] = {}
    for group, members in by_group.items():
        means[group] = {
            "basis": "all_episodes (descriptive only; not a pair delta)",
            "n": len(members),
            "episodes": [member.get("episode") for member in members],
            "recall_2cm_mean": _mean(members, "recall_2cm"),
            "recall_4cm_mean": _mean(members, "recall_4cm"),
            "precision_2cm_mean": _mean(members, "precision_2cm"),
            "decision_steps_mean": _mean(members, "decision_steps"),
            "api_calls_mean": _mean(members, "api_calls"),
        }
    return means


def _step_clouds(episode: pathlib.Path) -> dict[int, pathlib.Path]:
    clouds: dict[int, pathlib.Path] = {}
    folder = episode / "clouds"
    if not folder.is_dir():
        return clouds
    for path in sorted(folder.glob("step_*.npz")):
        try:
            step = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        clouds[step] = path
    return clouds


def _cloud_points(path: pathlib.Path) -> np.ndarray:
    with np.load(path) as data:
        points = np.asarray(data["points"], dtype=np.float64)
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    return points


def _api_rows(episode: pathlib.Path, group: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for meta_path in sorted((episode / "vlm").glob("step_*/attempt_*/run_meta.json")):
        meta = _json(meta_path, {}) or {}
        try:
            step = int(meta_path.parent.parent.name.split("_")[-1])
        except ValueError:
            step = -1
        usage = meta.get("usage") or {}
        rows.append(
            {
                "episode": episode.name,
                "group": group,
                "step": step,
                "attempt": meta_path.parent.name,
                "model": meta.get("model"),
                "thinking_level": meta.get("thinking_level"),
                "action": meta.get("action"),
                "candidate_id": meta.get("candidate_id"),
                "validator_ok": meta.get("validator_ok"),
                "latency_s": meta.get("latency_s"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": usage.get("reasoning_tokens"),
                "rounds": usage.get("rounds"),
                "tool_calls": usage.get("tool_calls"),
                "images": len(meta.get("images") or ()),
                "key_source": meta.get("key_source"),
            }
        )
    return rows


def _step_records(episode: pathlib.Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = _json(episode / "m4_2_loop.json", {}) or {}
    steps = list((report.get("loop") or {}).get("steps") or ())
    log = list(report.get("step_log") or ())
    by_step: dict[int, dict[str, Any]] = {}
    for item in log:
        try:
            by_step[int(item.get("step", -1))] = item
        except (TypeError, ValueError):
            continue
    merged: list[dict[str, Any]] = []
    for index, record in enumerate(steps):
        try:
            step = int(record.get("step", index))
        except (TypeError, ValueError):
            step = index
        row = dict(record)
        row.update({f"log_{k}": v for k, v in (by_step.get(step) or {}).items()})
        merged.append(row)
    return report, merged


def _dig(block: Any, *keys: str) -> Any:
    current: Any = block
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _step_number(directory: pathlib.Path) -> int | None:
    match = re.search(r"step_(\d+)", directory.name)
    return int(match.group(1)) if match else None


def _attempt_number(name: str) -> int | None:
    match = re.search(r"attempt_(\d+)", name)
    return int(match.group(1)) if match else None


def _attempt_dirs(episode: pathlib.Path) -> list[pathlib.Path]:
    folder = episode / "vlm"
    if not folder.is_dir():
        return []
    found = set(folder.glob("step_*/attempt_*")) | set(folder.glob("step_*_*/attempt_*"))
    return sorted(found, key=lambda item: (_step_number(item.parent) or -1, item.name))


def _raw_intent(intent: Mapping[str, Any] | None, decision: Mapping[str, Any] | None) -> Any:
    """Original model request, before compilation (never inferred from the run)."""

    if isinstance(intent, Mapping) and intent:
        return {
            "action": _dig(intent, "planning", "next_action"),
            "candidate_id": _dig(intent, "planning", "candidate_id"),
            "target_regions": list(_dig(intent, "global_goal", "target_regions") or ()),
            "target_patches": list(_dig(intent, "global_goal", "target_patches") or ()),
            "recommendation": _dig(intent, "completion_assessment", "recommendation"),
            "reconstruction_state": _dig(intent, "assessment", "reconstruction_state"),
            "source": "global_intent.json",
        }
    if isinstance(decision, Mapping) and decision:
        action = decision.get("action")
        if isinstance(action, Mapping):
            action_name = action.get("type") or action.get("kind")
            candidate_id = action.get("candidate_id")
        else:
            action_name, candidate_id = action, decision.get("candidate_id")
        return {
            "action": action_name,
            "candidate_id": candidate_id,
            "target_regions": list(decision.get("target_region_ids") or ()),
            "target_patches": list(decision.get("target_patch_ids") or ()),
            "recommendation": None,
            "reconstruction_state": None,
            "source": "decision.json",
        }
    return "unavailable"


def _compiled_action(compile_report: Any, raw: Any) -> Any:
    if not isinstance(compile_report, Mapping) or not compile_report:
        return "unavailable"
    action = compile_report.get("intent_action")
    raw_candidate = raw.get("candidate_id") if isinstance(raw, Mapping) else None
    return {
        "action": action,
        "candidate_id": raw_candidate if action == "SELECT_VIEW" else None,
        "target_patch_ids": list(compile_report.get("target_patches") or ()),
        "target_region_ids": list(compile_report.get("target_regions") or ()),
        "strict": compile_report.get("strict"),
        "source": "compile_report.json",
    }


def _executed_action(record: Mapping[str, Any] | None) -> tuple[Any, str]:
    if not isinstance(record, Mapping):
        return "unavailable", "unavailable"
    return (
        {
            "action": record.get("action"),
            "candidate_id": record.get("executed_candidate_id") or record.get("candidate_id"),
            "moved": record.get("moved"),
            "position_error_m": record.get("position_error_m"),
            "source": "m4_2_loop.loop.steps",
        },
        str(record.get("execution_status") or "unavailable"),
    )


def _v2_reports_by_step(report: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    block = report.get("completion_v2_gate")
    by_step: dict[int, Mapping[str, Any]] = {}
    if not isinstance(block, Mapping):
        return by_step
    for item in block.get("reports") or ():
        if not isinstance(item, Mapping):
            continue
        try:
            step = int(item.get("decision_step"))
        except (TypeError, ValueError):
            continue
        by_step[step] = item
    return by_step


def _termination_role(
    step: int,
    last_step: int | None,
    v2: Any,
    mode: str,
    termination: Mapping[str, Any] | None,
) -> str:
    """What this decision's gate verdict did to the episode termination."""

    if not isinstance(v2, Mapping):
        return "unavailable"
    if v2.get("allowed") is True:
        return "v2_stop_enforced" if mode == "enforce" else "v2_stop_allowed_shadow"
    code = str((termination or {}).get("code") or "")
    reason = str((termination or {}).get("reason") or "")
    if step == last_step and code == "STOP_COMPLETE" and "CompletionGateV2" in reason:
        return "last_decision_before_v2_stop"
    return "continued"


def build_vlm_decision_trace(episode: pathlib.Path, group: str = "?") -> list[dict[str, Any]]:
    """One row per API call, joined from the VLM audit dir and the loop report.

    ``decision.json`` is the M4-1/M4-2.3a artifact; the M5 live loop only emits
    ``global_intent.json`` + ``compile_report.json`` + ``run_meta.json``, so the
    intent is the documented fallback.  An attempt directory with neither file
    raises instead of silently shrinking the trace.
    """

    report, merged_steps = _step_records(episode)
    by_step: dict[int, Mapping[str, Any]] = {}
    for record in merged_steps:
        try:
            by_step[int(record.get("step"))] = record
        except (TypeError, ValueError):
            continue
    v2_by_step = _v2_reports_by_step(report)
    v2_block = report.get("completion_v2_gate")
    v2_mode = str((v2_block or {}).get("mode") or "unavailable") if isinstance(v2_block, Mapping) else "unavailable"
    termination = report.get("termination") or (report.get("loop") or {}).get("termination") or {}
    last_step = max(by_step) if by_step else None

    rows: list[dict[str, Any]] = []
    for attempt_dir in _attempt_dirs(episode):
        step = _step_number(attempt_dir.parent)
        if step is None:
            raise RuntimeError(f"cannot parse the decision step from {attempt_dir.parent}")
        decision = _json(attempt_dir / "decision.json")
        intent = _json(attempt_dir / "global_intent.json")
        decision_ok = isinstance(decision, Mapping) and bool(decision)
        intent_ok = isinstance(intent, Mapping) and bool(intent)
        # A failed API call still leaves an attempt directory (request_log + the
        # transport error in run_meta).  It must appear as a row rather than
        # abort the export, otherwise one 5xx hides every other decision.
        attempt_status = "ok" if (decision_ok or intent_ok) else "no_artifacts"
        compile_report = _json(attempt_dir / "compile_report.json")
        meta = _json(attempt_dir / "run_meta.json", {}) or {}
        raw = _raw_intent(intent if intent_ok else None, decision if decision_ok else None)
        compiled = _compiled_action(compile_report, raw)
        executed, execution_status = _executed_action(by_step.get(step))
        v2 = v2_by_step.get(step)
        rows.append(
            {
                "episode": episode.name,
                "group": group,
                "step": step,
                "attempt": _attempt_number(attempt_dir.name),
                "attempt_dir": attempt_dir.relative_to(episode).as_posix(),
                "vlm_attempt_status": attempt_status,
                "decision_id": (meta or {}).get("decision_id") if isinstance(meta, Mapping) else None,
                "snapshot_id": (meta or {}).get("snapshot_id") if isinstance(meta, Mapping) else None,
                "raw_intent": raw,
                "compiled_action": compiled,
                "executed_action": executed,
                "execution_status": execution_status,
                "v2_verdict": str(v2.get("status") or "unavailable") if isinstance(v2, Mapping) else "unavailable",
                "v2_allowed": v2.get("allowed") if isinstance(v2, Mapping) else None,
                "v2_stable_count": v2.get("stable_count") if isinstance(v2, Mapping) else None,
                "v2_decision_step": v2.get("decision_step") if isinstance(v2, Mapping) else None,
                "v2_mode": v2_mode,
                "termination_role": _termination_role(step, last_step, v2, v2_mode, termination),
                "model": (meta or {}).get("model") if isinstance(meta, Mapping) else None,
                "thinking_level": (meta or {}).get("thinking_level") if isinstance(meta, Mapping) else None,
                "validator_ok": (meta or {}).get("validator_ok") if isinstance(meta, Mapping) else None,
                "latency_s": (meta or {}).get("latency_s") if isinstance(meta, Mapping) else None,
            }
        )
    return rows


def _gate_columns(report: Mapping[str, Any]) -> dict[str, Any]:
    """V2 is the operational gate; v1 is reported only as a legacy shadow column."""

    v2_block = report.get("completion_v2_gate")
    v2_reports = [
        item for item in (v2_block.get("reports") or () if isinstance(v2_block, Mapping) else ())
        if isinstance(item, Mapping)
    ]
    final_v2 = v2_reports[-1] if v2_reports else None
    legacy_block = report.get("completion_gate")
    legacy_reports = [
        item for item in (legacy_block.get("reports") or () if isinstance(legacy_block, Mapping) else ())
        if isinstance(item, Mapping)
    ]
    final_legacy = legacy_reports[-1] if legacy_reports else None
    return {
        "gate_mode": str(v2_block.get("mode") or "unavailable") if isinstance(v2_block, Mapping) else "unavailable",
        "gate_final_status": str((final_v2 or {}).get("status") or "unavailable"),
        "gate_final_allowed": (final_v2 or {}).get("allowed"),
        "gate_final_step": (final_v2 or {}).get("decision_step"),
        "v2_report_count": len(v2_reports),
        "legacy_gate_shadow_mode": str(legacy_block.get("mode") or "unavailable")
        if isinstance(legacy_block, Mapping)
        else "unavailable",
        "legacy_gate_shadow_status": str((final_legacy or {}).get("status") or "unavailable"),
        "legacy_gate_shadow_allowed": (final_legacy or {}).get("allowed"),
        "protocol_status": str(report.get("protocol_status") or "unavailable"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--gt",
        default=None,
        help="legacy runs only: explicit GT mesh when the run records no object_id",
    )
    parser.add_argument(
        "--gt-lift",
        type=float,
        default=None,
        help=f"legacy runs only: GT Z lift in metres (default {DEFAULT_GT_LIFT} for --gt)",
    )
    parser.add_argument("--object-id", default=None, help="object id registered in GT_REGISTRY")
    parser.add_argument("--init-pose-id", default=None, help="initial-pose id of the run")
    parser.add_argument("--condition", default=None, help="experimental condition id of the run")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument(
        "--episode",
        action="append",
        default=None,
        help="only evaluate episode names containing this substring (repeatable)",
    )
    args = parser.parse_args()

    root = pathlib.Path(args.episode_root)
    episodes = sorted(path for path in root.iterdir() if path.is_dir() and (path / "m4_2_loop.json").is_file())
    if args.episode:
        wanted = tuple(str(item) for item in args.episode)
        episodes = [path for path in episodes if any(token in path.name for token in wanted)]
    if not episodes:
        raise SystemExit(f"no completed episodes under {root}")

    prepared: list[dict[str, Any]] = []
    for episode in episodes:
        report, steps = _step_records(episode)
        prepared.append(
            {
                "episode": episode,
                "report": report,
                "steps": steps,
                "group": _group_of(episode.name),
                "provenance": _episode_provenance(episode, report, args),
            }
        )

    # Provenance checks run before anything is written: an unknown object or a
    # pair scored against two different GT files must not leave a half-written
    # evaluation behind.
    meta_groups = _group_by_pair(
        {
            "episode": item["episode"].name,
            "group": item["group"],
            **_provenance_columns(item["provenance"]),
        }
        for item in prepared
    )
    _validate_pair_gt(meta_groups)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gt_cache: dict[tuple[str, float], tuple[Any, np.ndarray]] = {}

    gt_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    time_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    vlm_rows: list[dict[str, Any]] = []
    completion_rows: list[dict[str, Any]] = []
    api_rows: list[dict[str, Any]] = []

    for item in prepared:
        episode = item["episode"]
        report = item["report"]
        steps = item["steps"]
        group = item["group"]
        provenance = item["provenance"]
        termination = (report.get("loop") or {}).get("termination") or report.get("termination") or {}
        clouds = _step_clouds(episode)
        step_metrics: dict[int, dict[str, Any]] = {}
        if clouds:
            mesh, gt_samples = _load_gt(provenance, gt_cache, int(args.samples))
            for step, path in clouds.items():
                points = _cloud_points(path)
                evaluation = evaluate_cloud(points, mesh=mesh, samples=gt_samples)
                recall = evaluation.get("recall") or {}
                precision = evaluation.get("precision") or {}
                chamfer = evaluation.get("chamfer") or {}
                distance = (evaluation.get("distance") or {}).get("recon_to_gt") or {}
                metrics = {
                    "point_count": evaluation.get("point_count"),
                    "recall_1cm": _tol({"r": recall}, "r", 1),
                    "recall_2cm": _tol({"r": recall}, "r", 2),
                    "recall_4cm": _tol({"r": recall}, "r", 4),
                    "precision_1cm": _tol({"p": precision}, "p", 1),
                    "precision_2cm": _tol({"p": precision}, "p", 2),
                    "precision_4cm": _tol({"p": precision}, "p", 4),
                    "chamfer_l1_m": chamfer.get("l1_m"),
                    "chamfer_l2_m2": chamfer.get("l2_m2"),
                    "recon_to_gt_median_m": distance.get("median_m"),
                    "recon_to_gt_p90_m": distance.get("p90_m"),
                }
                step_metrics[step] = metrics

        for record in steps:
            try:
                step = int(record.get("step", -1))
            except (TypeError, ValueError):
                step = -1
            log = {key[4:]: value for key, value in record.items() if key.startswith("log_")}
            metrics = step_metrics.get(step, {})
            action_rows.append(
                {
                    "episode": episode.name,
                    "group": group,
                    "step": step,
                    "action": record.get("action"),
                    "candidate_id": record.get("executed_candidate_id") or record.get("candidate_id"),
                    "execution_status": record.get("execution_status"),
                    "moved": record.get("moved"),
                    "position_error_m": record.get("position_error_m"),
                    "new_surface_voxels": record.get("new_surface_voxels"),
                    "elapsed_s": log.get("elapsed_s"),
                    "guard_status": record.get("stop_status"),
                    "completeness": log.get("completeness"),
                    "recall_2cm": metrics.get("recall_2cm"),
                    "recall_4cm": metrics.get("recall_4cm"),
                    "point_count": metrics.get("point_count"),
                }
            )
            time_rows.append(
                {
                    "episode": episode.name,
                    "group": group,
                    "step": step,
                    "elapsed_s": log.get("elapsed_s"),
                    "action": record.get("action"),
                    "moved": record.get("moved"),
                    **metrics,
                }
            )

        vlm_rows.extend(build_vlm_decision_trace(episode, group))

        gate = report.get("completion_gate") or {}
        for report_item in gate.get("reports") or ():
            completion_rows.append(
                {
                    "episode": episode.name,
                    "group": group,
                    "gate": "legacy_gate_shadow",
                    **dict(report_item),
                }
            )
        v2_gate = report.get("completion_v2_gate") or {}
        for report_item in v2_gate.get("reports") or ():
            row = {
                "episode": episode.name,
                "group": group,
                "gate": "completion_v2",
                **dict(report_item),
            }
            row.setdefault("v2_verdict", row.get("status"))
            completion_rows.append(row)

        last_step = max(step_metrics) if step_metrics else None
        final = step_metrics.get(last_step, {}) if last_step is not None else {}
        episode_api = _api_rows(episode, group)
        api_rows.extend(episode_api)
        prompt_tokens = sum(float(row.get("prompt_tokens") or 0) for row in episode_api)
        completion_tokens = sum(float(row.get("completion_tokens") or 0) for row in episode_api)
        latencies = [float(row["latency_s"]) for row in episode_api if row.get("latency_s") is not None]
        summary_rows.append(
            {
                "episode": episode.name,
                "group": group,
                **_provenance_columns(provenance),
                "pair_status": "unavailable",
                "policy": report.get("policy"),
                "thinking_level": report.get("thinking_level"),
                "termination_code": termination.get("code"),
                "termination_reason": termination.get("reason"),
                "decision_steps": termination.get("decision_steps"),
                "map_version_final": termination.get("map_version_final"),
                "wall_time_s": termination.get("wall_time_s"),
                **_gate_columns(report),
                "point_count": final.get("point_count"),
                "recall_1cm": final.get("recall_1cm"),
                "recall_2cm": final.get("recall_2cm"),
                "recall_4cm": final.get("recall_4cm"),
                "precision_2cm": final.get("precision_2cm"),
                "chamfer_l1_m": final.get("chamfer_l1_m"),
                "recon_to_gt_median_m": final.get("recon_to_gt_median_m"),
                "api_calls": len(episode_api),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "api_latency_s_total": round(sum(latencies), 3) if latencies else None,
                "api_latency_s_mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
                "step_clouds": len(clouds),
            }
        )

    pair_entries = _pair_entries(_group_by_pair(summary_rows))
    pair_status = {entry["pair_id"]: entry["pair_status"] for entry in pair_entries}
    provenance_by_episode = {item["episode"].name: item["provenance"] for item in prepared}
    for rows in (summary_rows, action_rows, time_rows, vlm_rows, completion_rows, api_rows):
        for row in rows:
            provenance = provenance_by_episode.get(str(row.get("episode")))
            if provenance is not None:
                row.update(_provenance_columns(provenance))
            row["pair_status"] = pair_status.get(str(row.get("pair_id")), "unavailable")

    _write_jsonl(out / "VLM_DECISION_TRACE.jsonl", vlm_rows)
    _write_jsonl(out / "COMPLETION_DECISION_TRACE.jsonl", completion_rows)
    _write_csv(
        out / "API_COST_AND_LATENCY.csv",
        api_rows,
        [
            "episode",
            "group",
            *PROVENANCE_FIELDS,
            "step",
            "attempt",
            "model",
            "thinking_level",
            "action",
            "candidate_id",
            "validator_ok",
            "latency_s",
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "rounds",
            "tool_calls",
            "images",
            "key_source",
        ],
    )
    _write_csv(
        out / "COVERAGE_VS_TIME.csv",
        time_rows,
        [
            "episode",
            "group",
            *PROVENANCE_FIELDS,
            "step",
            "elapsed_s",
            "action",
            "moved",
            "point_count",
            "recall_1cm",
            "recall_2cm",
            "recall_4cm",
            "precision_1cm",
            "precision_2cm",
            "precision_4cm",
            "chamfer_l1_m",
            "chamfer_l2_m2",
            "recon_to_gt_median_m",
            "recon_to_gt_p90_m",
        ],
    )
    _write_csv(
        out / "COVERAGE_VS_ACTION.csv",
        action_rows,
        [
            "episode",
            "group",
            *PROVENANCE_FIELDS,
            "step",
            "action",
            "candidate_id",
            "execution_status",
            "moved",
            "position_error_m",
            "new_surface_voxels",
            "elapsed_s",
            "guard_status",
            "completeness",
            "recall_2cm",
            "recall_4cm",
            "point_count",
        ],
    )
    _write_csv(out / "GREEDY_VS_VLM_RESULTS.csv", summary_rows, list(summary_rows[0].keys()))
    _write_csv(
        out / "GT_RECONSTRUCTION_METRICS.csv",
        summary_rows,
        [
            "episode",
            "group",
            *PROVENANCE_FIELDS,
            "policy",
            "decision_steps",
            "point_count",
            "recall_1cm",
            "recall_2cm",
            "recall_4cm",
            "precision_2cm",
            "chamfer_l1_m",
            "recon_to_gt_median_m",
            "termination_code",
        ],
    )

    paired: dict[str, Any] = {
        "pair_basis": "pair_id = object_id:init_pose_id:condition",
        "pairs": pair_entries,
        "unpaired": [row["episode"] for row in summary_rows if not row.get("pair_id")],
        "group_means": _group_means(summary_rows),
    }
    (out / "PAIR_SUMMARY.json").write_text(
        json.dumps(paired, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(json.dumps(paired, indent=2, ensure_ascii=False, default=str))
    return 0


def _mean(rows: list[Mapping[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return round(sum(values) / len(values), 6) if values else None


def _delta(left: Any, right: Any) -> float | None:
    try:
        return round(float(left) - float(right), 6)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
