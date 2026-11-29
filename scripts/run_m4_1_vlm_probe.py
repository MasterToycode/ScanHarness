"""M4-1 probe: replay a recorded Scan Session through the real DeepSeek API.

This is deliberately a *thin* probe, not a framework:

  recorded ScanStateSnapshot + attachments
    -> compact text context + 4 selected images
    -> DeepSeek chat.completions (model: deepseek-flash)
    -> parsed ScanDecisionV2
    -> existing DecisionValidator (no second validator implemented here)

Everything is logged under ``runs/m4_1/<label>/``: the request (without the
API key and without inline base64), the raw response, the parsed decision and
the validator report.

Usage:
    python scripts/run_m4_1_vlm_probe.py --session-episode <dir> --step 2 --label first_call

The API key is read from ``DEEPSEEK_API_KEY``; if that is absent it falls back
to the DSH credential store (``~/.dsh/.credentials.yaml``) and says so in the
log. The key value is never written to disk or printed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_harness.decisions import (  # noqa: E402
    DECISION_SCHEMA_VERSION,
    DecisionAction,
    DecisionValidator,
    ScanDecisionV2,
)

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
MAX_IMAGES = 4

# Which of the seven attachment kinds carry information the text block cannot.
# rgb            : proves what the camera actually saw this step
# completeness   : WHERE the reconstruction is thin (patch-level, colour coded)
# reliability    : WHERE geometry is untrustworthy
# candidate_dist : WHERE the feasible candidates sit relative to the target
# depth / pointcloud_views / environment_topdown are redundant with the above
# for a decision task: depth is the raw input, the point cloud view repeats the
# target layer, and the environment is already summarised numerically.
PREFERRED_ATTACHMENT_KINDS = (
    "rgb",
    "completeness_heatmap",
    "reliability_heatmap",
    "candidate_distribution",
)


# ---------------------------------------------------------------------------
# session loading
# ---------------------------------------------------------------------------


def _find_session_episode(path: pathlib.Path) -> pathlib.Path:
    """Accept either the session root or the inner episode directory."""
    if (path / "snapshots").is_dir():
        return path
    candidates = [p for p in path.iterdir() if p.is_dir() and (p / "snapshots").is_dir()]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit(f"no session episode (with snapshots/) under {path}")
    raise SystemExit("multiple session episodes under %s; pass the inner directory" % path)


def load_snapshot(episode_dir: pathlib.Path, step: int) -> tuple[dict[str, Any], pathlib.Path]:
    snaps = sorted((episode_dir / "snapshots").glob("*.json"))
    if not snaps:
        raise SystemExit(f"no snapshots under {episode_dir}")
    chosen = None
    for path in snaps:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("metadata", {}).get("decision_step", -1)) == step:
            chosen = (payload, path)
            break
    if chosen is None:
        raise SystemExit(f"no snapshot for step {step}; steps={[json.loads(p.read_text(encoding='utf-8'))['metadata']['decision_step'] for p in snaps]}")
    return chosen


# ---------------------------------------------------------------------------
# context compaction
# ---------------------------------------------------------------------------


def _aggregates(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    evidence = snapshot.get("reconstruction_evidence") or {}
    for family in ("completeness", "reliability", "exploration", "frontier"):
        block = evidence.get(family)
        if not isinstance(block, Mapping):
            continue
        agg: dict[str, Any] = {}
        for key, value in block.items():
            if key in {"available", "reason"} or not isinstance(value, Mapping):
                continue
            entry = {
                "availability": value.get("availability"),
                "value": value.get("value"),
                "unit": value.get("unit"),
            }
            if value.get("unavailable_reason"):
                entry["unavailable_reason"] = value["unavailable_reason"]
            agg[key] = entry
        out[family] = agg
    return out


def _patch_ranking(snapshot: Mapping[str, Any], limit: int = 8) -> list[dict[str, Any]]:
    """Rank patches by the evidence index; no recomputation of any metric."""
    index = (snapshot.get("reconstruction_evidence") or {}).get("evidence_index") or {}
    per_patch: dict[str, dict[str, Any]] = {}
    for ref, record in index.items():
        if not isinstance(record, Mapping):
            continue
        patch_id = record.get("target_patch_id")
        if not patch_id:
            continue
        bucket = per_patch.setdefault(str(patch_id), {})
        kind = str(record.get("evidence_type"))
        if record.get("available") is False:
            bucket[f"{kind}_unavailable"] = True
            continue
        bucket[kind] = record.get("value")
    rows: list[dict[str, Any]] = []
    for patch_id, values in per_patch.items():
        rows.append({"patch_id": patch_id, **values})
    # Lower completeness_score first: those need the most attention.
    rows.sort(key=lambda r: (r.get("completeness_score") is None, r.get("completeness_score", 1.0)))
    return rows[:limit]


def _frontiers(snapshot: Mapping[str, Any], limit: int = 8) -> dict[str, Any]:
    block = (snapshot.get("reconstruction_evidence") or {}).get("frontier") or {}
    surface = list(block.get("surface_frontiers") or [])[:limit]
    unknown = list(block.get("unknown_frontiers") or [])[:limit]
    def compact(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "frontier_id": item.get("frontier_id"),
                "kind": item.get("kind"),
                "count": item.get("count"),
                "centroid_world_m": _round(item.get("centroid_world_m")),
                "patch_ids": list(item.get("patch_ids") or ()),
            }
            for item in items
        ]
    return {"surface": compact(surface), "unknown": compact(unknown)}


def _candidates(snapshot: Mapping[str, Any], limit: int = 20) -> list[dict[str, Any]]:
    view = snapshot.get("candidate_views") or {}
    items = list(view.get("candidate_list") or [])
    feasible = [c for c in items if c.get("feasible") is True]
    feasible.sort(key=lambda c: float(c.get("predicted_total_gain") or 0.0), reverse=True)
    out = []
    for cand in feasible[:limit]:
        pose = cand.get("camera_pose_world_optical") or ()
        position = None
        if len(pose) == 4 and len(pose[3]) >= 3:
            position = _round([pose[0][3], pose[1][3], pose[2][3]])
        out.append(
            {
                "candidate_id": cand.get("candidate_id"),
                "source": cand.get("source"),
                "predicted_surface_gain": cand.get("predicted_surface_gain"),
                "predicted_free_unknown_gain": cand.get("predicted_free_unknown_gain"),
                "predicted_total_gain": cand.get("predicted_total_gain"),
                "motion_cost": _round(cand.get("motion_cost")),
                "target_patch_ids": list(cand.get("target_patch_ids") or ()),
                "camera_position_world_m": position,
            }
        )
    return out


def _round(value: Any, digits: int = 4) -> Any:
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    return value


def _robot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    robot = snapshot.get("robot_state") or {}
    base = robot.get("base_pose") or {}
    camera = robot.get("camera") or {}
    arm = robot.get("arm") or {}
    execution = robot.get("last_execution") or {}
    cam_pose = camera.get("pose_world_optical") or ()
    cam_position = None
    if len(cam_pose) >= 4 and len(cam_pose[0]) >= 3:
        cam_position = _round([cam_pose[0][3], cam_pose[1][3], cam_pose[2][3]])
    return {
        "base_position_world_m": _round(base.get("position_m")),
        "base_yaw_rad": _round(base.get("yaw_rad")),
        "camera_position_world_m": cam_position,
        "camera_depth_valid_ratio": _round(camera.get("depth_valid_ratio")),
        "camera_observation_valid": camera.get("observation_valid"),
        "joint_positions_rad": _round(arm.get("joint_positions_rad")),
        "joint_limit_margin_rad": _round(arm.get("joint_limit_margin_rad")),
        "execution_status": robot.get("execution_status"),
        "last_execution": {
            "status": execution.get("status"),
            "detail": execution.get("detail"),
        } if execution else None,
        "consistency": robot.get("consistency"),
        "unavailable": list(robot.get("unavailable") or ()),
    }


def _history(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    hist = snapshot.get("agent_history") or {}
    decisions = []
    for item in list(hist.get("recent_decisions") or ())[-4:]:
        if isinstance(item, Mapping):
            decisions.append(
                {
                    "action": item.get("action") or item.get("kind"),
                    "candidate_id": item.get("candidate_id"),
                    "reason": (item.get("reason") or "")[:160],
                }
            )
    return {
        "failed_candidates": list(hist.get("failed_candidates") or ()),
        "recent_decisions": decisions,
        "map_changes": list(hist.get("map_changes") or ())[-3:],
    }


def _session_history(episode_dir: pathlib.Path, upto_step: int, limit: int = 3) -> dict[str, Any]:
    """Recent decisions / executions on disk, because the snapshot history may be empty."""
    decisions = sorted((episode_dir / "decisions").glob("*.json"))
    executions = {p.stem: p for p in (episode_dir / "execution_results").glob("*.json")}
    rows: list[dict[str, Any]] = []
    for path in decisions:
        payload = json.loads(path.read_text(encoding="utf-8"))
        step_text = str(payload.get("decision_id") or "")
        step = None
        if "step" in step_text:
            try:
                step = int(step_text.rsplit("step", 1)[1])
            except ValueError:
                step = None
        meta = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
        if step is None:
            step = meta.get("decision_step")
        if isinstance(step, int) and step >= upto_step:
            continue
        action = payload.get("action") or {}
        execution_id = f"exec_step{step:03d}" if isinstance(step, int) else None
        execution = None
        if execution_id and execution_id in executions:
            result = json.loads(executions[execution_id].read_text(encoding="utf-8"))
            wrapper = result.get("execution") if isinstance(result.get("execution"), Mapping) else {}
            inner = wrapper.get("execution") if isinstance(wrapper.get("execution"), Mapping) else {}
            detail = inner.get("detail") if isinstance(inner.get("detail"), Mapping) else {}
            execution = {
                "status": wrapper.get("status"),
                "moved": wrapper.get("moved"),
                "position_error_m": _round(inner.get("position_error_m")),
                "arm_reached": detail.get("arm_reached"),
                "honest_failures": detail.get("honest_failures"),
            }
        rows.append(
            {
                "step": step,
                "action": action.get("type"),
                "candidate_id": action.get("candidate_id"),
                "target_patch_ids": list(action.get("target_patch_ids") or ()),
                "reason": (payload.get("reason") or "")[:160],
                "execution": execution,
            }
        )
    return {"recent_decisions": rows[-limit:]}


def build_context(snapshot: Mapping[str, Any], episode_dir: pathlib.Path | None = None) -> dict[str, Any]:
    meta = snapshot.get("metadata") or {}
    target = snapshot.get("target_map") or {}
    regions = list(target.get("observed_regions") or ())
    status_counts: dict[str, int] = {}
    for region in regions:
        key = str(region.get("status"))
        status_counts[key] = status_counts.get(key, 0) + 1
    env = snapshot.get("environment_map") or {}
    return {
        "snapshot": {
            "snapshot_id": meta.get("snapshot_id"),
            "decision_step": meta.get("decision_step"),
            "map_version": meta.get("map_version"),
            "evidence_version": meta.get("evidence_version"),
            "state_version": meta.get("state_version"),
            "episode_id": meta.get("episode_id"),
            "schema_version": meta.get("schema_version"),
        },
        "task_state": snapshot.get("task_state") or {},
        "target_map": {
            "accumulated_points": target.get("accumulated_points"),
            "surface_voxels_done": target.get("done_voxels"),
            "free_voxels": target.get("free_voxels"),
            "frontier_voxels": target.get("frontier_voxels"),
            "estimated_coverage__not_gt": target.get("est_coverage"),
            "bounds_lo_m": _round(target.get("bounds_lo_m")),
            "bounds_hi_m": _round(target.get("bounds_hi_m")),
            "region_status_counts": status_counts,
            "region_count": len(regions),
        },
        "environment_map": {
            "occupancy_summary": env.get("occupancy_summary"),
            "support_objects": env.get("support_objects"),
            "target_clearance_m": env.get("target_clearance_m"),
        },
        "reconstruction_evidence": {
            "aggregates": _aggregates(snapshot),
            "worst_patches": _patch_ranking(snapshot),
            "frontiers": _frontiers(snapshot),
            "unavailable_metrics": list((snapshot.get("reconstruction_evidence") or {}).get("unavailable_metrics") or ()),
        },
        "candidate_views": {
            "total": (snapshot.get("candidate_views") or {}).get("candidate_count"),
            "feasible_listed": len(_candidates(snapshot)),
            "candidates": _candidates(snapshot),
        },
        "robot_state": _robot(snapshot),
        "agent_history": {
            **_history(snapshot),
            **(
                _session_history(episode_dir, int(meta.get("decision_step", 0)))
                if episode_dir is not None
                else {}
            ),
        },
    }


def evidence_refs_available(snapshot: Mapping[str, Any], limit: int = 40) -> list[str]:
    index = (snapshot.get("reconstruction_evidence") or {}).get("evidence_index") or {}
    refs = []
    for ref, record in index.items():
        if not isinstance(record, Mapping):
            continue
        if record.get("available") is False or record.get("valid") is False:
            continue
        refs.append(str(ref))
    refs.sort()
    return refs[:limit]


# ---------------------------------------------------------------------------
# prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are the decision head of an autonomous RGB-D scanning robot.
You receive ONE frozen ScanStateSnapshot rendered as text plus a few images.
Your job: choose exactly one next action that improves the 3D reconstruction of
the target object, or stop when the evidence genuinely supports stopping.

Hard rules:
1. Output ONE JSON object only, no markdown, no prose outside JSON.
2. action.type must be one of: SELECT_VIEW, REVISIT_REGION, EXPAND_CANDIDATES,
   STOP_COMPLETE, STOP_BLOCKED.
3. SELECT_VIEW must reference a candidate_id from the provided feasible list.
   Never invent ids.
4. REVISIT_REGION must reference target_patch_ids that appear in the provided
   worst_patches / candidate target_patch_ids, and should also pick a candidate.
5. EXPAND_CANDIDATES must NOT contain a camera pose; give region/frontier ids or
   unit view directions instead.
6. STOP_COMPLETE requires completeness="sufficient", geometry_reliability in
   {"reliable","partially_reliable"}, stop_recommendation=true, and evidence_refs
   that cite at least one completeness.* and one reliability.* evidence id.
7. STOP_BLOCKED requires an auditable blocked_reason plus either
   failed_candidate_ids or recovery_conditions, and stop_recommendation=false.
8. Never emit motion-control fields: no joint angles, wheel speeds, velocities,
   torques, trajectories or waypoints. You only choose WHICH view to take.
9. based_on must copy snapshot_id, map_version and evidence_version exactly.
10. If the images and numbers disagree, trust the numbers and say so in reason.

Schema (all keys required unless marked optional):
{
  "schema_version": "m3-2.2.decision.1",
  "decision_id": "<snapshot_id>-vlm",
  "based_on": {"snapshot_id": "...", "map_version": <int>, "evidence_version": <int>},
  "reconstruction_assessment": {
      "completeness": "sufficient|insufficient|unknown",
      "geometry_reliability": "reliable|partially_reliable|unreliable|unknown",
      "exploration_status": "active|saturated|blocked|unknown",
      "structural_understanding": "sufficient|uncertain|unknown"},
  "action": {"type": "...", "candidate_id": "..." (optional),
             "target_patch_ids": [] (optional), "target_frontier_ids": [] (optional),
             "target_region_ids": [] (optional),
             "requested_view_directions": [] (optional),
             "expand_reason": null (optional), "blocked_reason": null (optional),
             "failed_candidate_ids": [] (optional), "recovery_conditions": [] (optional)},
  "evidence_refs": ["completeness.<...>", "reliability.<...>"],
  "stop_recommendation": false,
  "reason": "one or two sentences citing the decisive numbers",
  "agent_name": "deepseek-flash",
  "capability_notes": [],
  "confidence": 0.0
}"""


def user_prompt(context: Mapping[str, Any], refs: Sequence[str], image_kinds: Sequence[str]) -> str:
    payload = json.dumps(context, ensure_ascii=False, indent=1)
    lines = [
        "ScanStateSnapshot (JSON):",
        payload,
        "",
        "Valid evidence_refs you may cite (exact ids):",
        json.dumps(list(refs), ensure_ascii=False),
        "",
        f"Images attached, in order: {list(image_kinds) or 'none'}.",
        "Use them for spatial intuition only; all numbers above are authoritative.",
        "",
        "Return the JSON decision now.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def _credential() -> tuple[str, str]:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key, "env:DEEPSEEK_API_KEY"
    path = pathlib.Path(os.path.expanduser("~/.dsh/.credentials.yaml"))
    if path.exists():
        import yaml  # local import: only needed for the fallback path

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entry = (data.get("refs") or {}).get("DEEPSEEK_API_KEY")
        if isinstance(entry, Mapping):
            entry = entry.get("secret") or entry.get("value")
        if entry:
            return str(entry), "dsh-credential-store"
    raise SystemExit("DEEPSEEK_API_KEY is not set and no DSH credential found")


def select_images(snapshot: Mapping[str, Any], kinds: Sequence[str]) -> list[tuple[str, pathlib.Path]]:
    attachments = {a.get("kind"): a.get("path") for a in (snapshot.get("attachments") or ())}
    chosen: list[tuple[str, pathlib.Path]] = []
    for kind in kinds:
        rel = attachments.get(kind)
        if not rel:
            continue
        path = pathlib.Path(rel)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.exists():
            chosen.append((kind, path))
    return chosen


def prepare_images(
    images: Sequence[tuple[str, pathlib.Path]], out_dir: pathlib.Path, max_side: int
) -> list[tuple[str, pathlib.Path, pathlib.Path]]:
    """Downscale attachments to bound prompt tokens; keep the originals untouched."""
    if max_side <= 0:
        return [(kind, path, path) for kind, path in images]
    from PIL import Image  # local import: only needed when downscaling

    target_dir = out_dir / "images_sent"
    target_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[tuple[str, pathlib.Path, pathlib.Path]] = []
    for kind, path in images:
        with Image.open(path) as img:
            width, height = img.size
            if max(width, height) <= max_side:
                prepared.append((kind, path, path))
                continue
            scale = max_side / float(max(width, height))
            resized = img.convert("RGB").resize(
                (max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS
            )
            dest = target_dir / f"{kind}.png"
            resized.save(dest)
            prepared.append((kind, path, dest))
    return prepared


def call_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system: str,
    user_text: str,
    images: Sequence[tuple[str, pathlib.Path]],
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    image_paths: Sequence[pathlib.Path] | None = None,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    payload_paths = list(image_paths) if image_paths is not None else [p for _k, p in images]
    for path in payload_paths:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}
        )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:  # keep the body: it explains 400s
        detail = exc.read().decode("utf-8", "replace")[:2000]
        raise SystemExit(f"HTTP {exc.code} from {base_url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"network error calling {base_url}: {exc}") from exc
    latency_ms = (time.perf_counter() - started) * 1000.0
    parsed = json.loads(body)
    parsed["_latency_ms"] = latency_ms
    return parsed


def strip_json(text: str) -> dict[str, Any]:
    """Accept a raw JSON object; tolerate accidental code fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start : end + 1])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session-episode", required=True, type=pathlib.Path)
    parser.add_argument("--step", type=int, default=-1, help="decision_step to replay (default: last)")
    parser.add_argument("--label", default="first_call")
    parser.add_argument("--out", type=pathlib.Path, default=PROJECT_ROOT / "runs" / "m4_1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--max-images", type=int, default=MAX_IMAGES)
    parser.add_argument("--max-image-side", type=int, default=768, help="downscale sent images; 0 keeps originals")
    parser.add_argument("--images", default="auto", help="auto|none|kind1,kind2")
    parser.add_argument("--dry-run", action="store_true", help="build the prompt and stop")
    args = parser.parse_args(argv)

    episode_dir = _find_session_episode(pathlib.Path(args.session_episode).resolve())
    args.out = pathlib.Path(args.out).resolve()
    steps = sorted(
        int(json.loads(p.read_text(encoding="utf-8"))["metadata"]["decision_step"])
        for p in (episode_dir / "snapshots").glob("*.json")
    )
    step = steps[-1] if args.step < 0 else args.step
    snapshot, snapshot_path = load_snapshot(episode_dir, step)

    if args.images == "auto":
        kinds = list(PREFERRED_ATTACHMENT_KINDS)
    elif args.images == "none":
        kinds = []
    else:
        kinds = [k.strip() for k in args.images.split(",") if k.strip()]
    out_dir = args.out / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    def _rel(path: pathlib.Path) -> str:
        try:
            return str(path.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            return str(path)

    images = select_images(snapshot, kinds)[: args.max_images]
    prepared = prepare_images(images, out_dir, args.max_image_side)

    context = build_context(snapshot, episode_dir)
    refs = evidence_refs_available(snapshot)
    text = user_prompt(context, refs, [k for k, _p, _s in prepared])

    request_log = {
        "model": args.model,
        "base_url": args.base_url,
        "endpoint": "/chat/completions",
        "session_episode": _rel(episode_dir),
        "snapshot_path": _rel(snapshot_path),
        "snapshot_id": (snapshot.get("metadata") or {}).get("snapshot_id"),
        "decision_step": step,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "images": [
            {
                "kind": k,
                "original_path": _rel(p_orig),
                "original_sha256": sha256_file(p_orig),
                "sent_path": _rel(p_sent),
                "sent_sha256": sha256_file(p_sent),
                "sent_bytes": p_sent.stat().st_size,
            }
            for k, p_orig, p_sent in prepared
        ],
        "text_prompt": text,
        "system_prompt": SYSTEM_PROMPT,
        "json_context": context,
        "evidence_refs_offered": refs,
    }
    (out_dir / "request_log.json").write_text(
        json.dumps(request_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "snapshot_used.json").write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[m4-1] snapshot {request_log['snapshot_id']} step={step} images={[k for k,_p,_s in prepared]}")
    print(f"[m4-1] context chars={len(text)} refs={len(refs)}")
    if args.dry_run:
        print(f"[m4-1] dry-run: wrote {out_dir/'request_log.json'}")
        return 0

    api_key, key_source = _credential()
    response = call_api(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        system=SYSTEM_PROMPT,
        user_text=text,
        images=images,
        image_paths=[p_sent for _k, _p, p_sent in prepared],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout_s=args.timeout_s,
    )
    message = (response.get("choices") or [{}])[0].get("message") or {}
    raw_text = message.get("content") or ""
    (out_dir / "response_raw.json").write_text(
        json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "response_text.txt").write_text(raw_text, encoding="utf-8")
    reasoning = message.get("reasoning_content")
    if reasoning:
        (out_dir / "response_reasoning.txt").write_text(reasoning, encoding="utf-8")

    parse_error = None
    decision_payload: dict[str, Any] | None = None
    try:
        decision_payload = strip_json(raw_text)
    except Exception as exc:  # noqa: BLE001 - a failed parse is data we must log
        parse_error = f"{type(exc).__name__}: {exc}"
    meta = {
        "model": response.get("model"),
        "created": response.get("created"),
        "usage": response.get("usage"),
        "latency_ms": response.get("_latency_ms"),
        "key_source": key_source,
        "parse_error": parse_error,
        "response_id": response.get("id"),
        "finish_reason": (response.get("choices") or [{}])[0].get("finish_reason"),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if decision_payload is None:
        print(f"[m4-1] PARSE FAILED: {parse_error}")
        print(f"[m4-1] raw text saved to {out_dir/'response_text.txt'}")
        return 2

    (out_dir / "decision_raw.json").write_text(
        json.dumps(decision_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    validator = DecisionValidator(snapshot)
    try:
        decision = ScanDecisionV2.from_dict(decision_payload)
        validation = validator.validate(decision)
        decision_out = decision.as_dict()
        validation_out = {
            "ok": validation.ok,
            "checked": list(validation.checked),
            "issues": [
                {"code": i.code, "message": i.message, "severity": i.severity}
                for i in validation.issues
            ],
            "fallbacks": list(validation.fallbacks),
        }
    except Exception as exc:  # noqa: BLE001 - from_dict failure is also a result
        decision_out = None
        validation_out = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "checked": [], "issues": [], "fallbacks": ["request_regeneration"]}

    (out_dir / "decision.json").write_text(json.dumps(decision_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "validation.json").write_text(json.dumps(validation_out, ensure_ascii=False, indent=2), encoding="utf-8")

    usage = meta["usage"] or {}
    print(
        f"[m4-1] decision={decision_payload.get('action', {}).get('type')} "
        f"ok={validation_out.get('ok')} issues={[i['code'] for i in validation_out.get('issues', [])]}"
    )
    print(
        f"[m4-1] tokens: prompt={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')} "
        f"latency={meta['latency_ms']:.0f} ms; logs -> {out_dir}"
    )
    return 0 if validation_out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
