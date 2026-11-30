"""Run the D arm: a plain look-at loop with no harness.

Same Isaac scene, same camera, same ``MOVE_TO_VIEW`` primitive, same recorder,
same per-step cloud saving, same offline GT evaluator as the H arm. What is
missing on purpose: voxel map, evidence layer, candidate pool, feasibility
filter, completion gate, region table, snapshot rendering.

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\run_direct_scan.py --gui \
        --object-id aircraft_s3 --init-pose-id p0 --condition D_gpt6 \
        --api-model codex/gpt-6-astra --api-base-url http://127.0.0.1:3425/v1 \
        --max-steps 0 --wall-clock-budget-s 3000 --label m5_D_gpt6_p0_free
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Imported before ``SimulationApp`` on purpose: the harness modules pull in
# numpy / PIL / the project's own stack, and importing that stack *after* Kit has
# booted kills the app silently.  The H runner has the same order requirement.
from agent_harness.direct_vlm import (  # noqa: E402
    DirectVLMConfig,
    DirectVLMPolicy,
    config_sha256,
)
from m2b.platform.episode import EpisodeRecorder  # noqa: E402
from m2b.platform.runner import run_scan_episode  # noqa: E402
from scripts.run_m4_2_live_scan import (  # noqa: E402
    _TARGET_PHRASES,
    _sha256_file,
    append_run_registry,
    artifacts_manifest,
    code_manifest,
    code_manifest_hash,
    registry_row,
)

#: Files whose bytes define "the code that produced this episode".
DIRECT_CODE_MODULES = (
    "agent_harness/direct_vlm.py",
    "scripts/run_direct_scan.py",
    "m2b/platform/isaac_sim.py",
    "m2b/platform/runner.py",
    "rgbd_recon/geometry.py",
)

#: Pre-registered D-arm configuration fingerprints, keyed by ``--condition``.
#: A run is ``main`` only when its fingerprint appears here *and* matches; every
#: other run is ``exploratory`` and must be labelled that way in any report.
#: Registering a new arm (another model, another image budget) means adding the
#: hash computed for that exact configuration before running it.
PREREGISTERED_DIRECT_CONFIG_SHA256: dict[str, str] = {
    # gpt-6-astra via the magpie gateway, 1 raw RGB, 768 px, standoff 0.35-0.90 m,
    # 3000 s wall budget.  Hashes of *this* file's config, nothing else.
    "D_gpt6": "8f02b21247b86e7453b5669a937a6981045ea4b4a716bc00416d4428d9419749",
    # DeepSeek-direct with the same image/standoff/budget policy but a 6000-token
    # completion cap: deepseek-flash is a reasoning model and spends the first
    # thousands of tokens thinking, so 2000 leaves nothing for the JSON answer.
    "D_deepseek": "ddd43bc1a2dc1f37e5f87e76a5c9db30a5efebb97c0598e8668a0c3dcb1853a3",
    # 2026-11-29: same policy, but the wall clock is a watchdog (15000 s) instead
    # of the 3000 s budget, and the run is capped by *actions* so the two arms
    # compare at equal steps.  Needed because aircraft_full (2.71 m span) takes
    # 115-230 s per action on the direct path; a 3000 s wall cut it off at ~18
    # actions while H ran 58.  The control run at 2026-11-29 21:59 used this
    # config while carrying --condition D_deepseek, so it reports itself as
    # exploratory; every later main-table cell must use this key.
    "D_deepseek_v2": "726c871e928dcd9a9417e68538413a56156f7eda2c00719ca371416d8e991fc7",
    # 2026-12-01: GPT-6.1-sol through the same magpie gateway.  The wall clock is a
    # watchdog (15000 s), not the cost axis: the direct path needs 90-230 s per
    # action on this 2.71 m object, so the 3000 s config would have cut it at ~18
    # actions while the paired harness cell ran 55 decisions.  Same image budget
    # (1 RGB, 768 px), same 2000-token completion cap and standoff policy.
    "D_gpt61sol": "c4fdec85033dc5323638592e106e3a5b35f25a11084852c9db28d3d846017865",
}


def _log(message: str) -> None:
    print(message, flush=True)


def _write_vlm_audit(episode_dir, step: int, policy, decision) -> None:
    """Record what the D arm actually sent and got back, without the base64 noise.

    Same audit shape the H arm writes (``vlm/step_NNN/attempt_00/...``) so a
    reviewer can diff the two arms step by step: the image payload becomes a
    digest, the text stays verbatim.
    """

    request = getattr(policy, "last_request", None) or {}
    response = getattr(policy, "last_response", None) or {}
    if not request:
        return
    step_dir = episode_dir / "vlm" / f"step_{int(step):03d}" / "attempt_00"
    step_dir.mkdir(parents=True, exist_ok=True)
    messages = []
    for message in request.get("messages") or ():
        content = message.get("content")
        if isinstance(content, str):
            messages.append({"role": message.get("role"), "text": content})
            continue
        texts, images = [], []
        for part in content or ():
            if part.get("type") == "text":
                texts.append(part.get("text") or "")
            elif part.get("type") == "image_url":
                payload = ((part.get("image_url") or {}).get("url") or "")
                images.append(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16])
        messages.append({"role": message.get("role"), "text": "\n".join(texts),
                         "image_sha256_16": images})
    request_log = {
        "model": request.get("model"),
        "base_url": request.get("base_url"),
        "image_count": request.get("image_count"),
        "text_chars": request.get("text_chars"),
        "prompt_sha256": hashlib.sha256(
            json.dumps(messages, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "messages": messages,
    }
    (step_dir / "request_log.json").write_text(
        json.dumps(request_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (step_dir / "response_raw.json").write_text(
        json.dumps(response, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    action = decision.action
    (step_dir / "decision.json").write_text(
        json.dumps(
            {
                "action": action.action_type.value,
                "look_at_world": list(action.look_at_world or ()),
                "standoff_m": action.standoff_m,
                "eye_world_m": (list(action.target_camera_pose_world.translation)
                                if action.target_camera_pose_world is not None else None),
                "reason": decision.reason,
                "diagnostics": decision.diagnostics,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    from m2b.platform.safety import add_safety_filter_args

    add_safety_filter_args(parser)
    parser.add_argument("--label", default="m5_D")
    parser.add_argument("--episode-root", default=str(PROJECT_ROOT / "runs" / "m4_2"))
    parser.add_argument("--max-steps", type=int, default=0, help="0 = unlimited (wall clock decides)")
    parser.add_argument("--wall-clock-budget-s", type=float, default=3000.0)
    parser.add_argument("--max-consecutive-failures", type=int, default=3)
    parser.add_argument("--map-res", type=float, default=0.02)
    parser.add_argument("--scene-usd", default=None)
    parser.add_argument("--gui", dest="gui", action="store_true", default=True)
    parser.add_argument("--headless", dest="gui", action="store_false")
    parser.add_argument("--api-model", default="codex/gpt-6-astra")
    parser.add_argument("--api-base-url", default="http://127.0.0.1:3425/v1")
    parser.add_argument("--images", dest="images", action="store_true", default=True)
    parser.add_argument("--no-images", dest="images", action="store_false")
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--object-id", default="aircraft_s3")
    parser.add_argument("--init-pose-id", default="p0")
    parser.add_argument("--condition", default="D_gpt6")
    parser.add_argument(
        "--spawn-x", type=float, default=None,
        help="Base spawn X (m). Omitted keeps the simulator default.",    )
    parser.add_argument(
        "--spawn-y", type=float, default=None,
        help="Base spawn Y (m). Omitted keeps the simulator default.",
    )
    parser.add_argument(
        "--spawn-yaw-deg", type=float, default=None,
        help="Base spawn yaw (deg). Omitted keeps the simulator default.",
    )
    parser.add_argument(
        "--map-bounds-lo-m", type=float, nargs=3, default=None,
        help="Map lower corner (x y z) in metres; needs --map-bounds-hi-m too.",
    )
    parser.add_argument(
        "--map-bounds-hi-m", type=float, nargs=3, default=None,
        help="Map upper corner (x y z) in metres; needs --map-bounds-lo-m too.",
    )
    parser.add_argument("--save-step-clouds", dest="save_step_clouds", action="store_true", default=True)
    parser.add_argument("--no-save-step-clouds", dest="save_step_clouds", action="store_false")
    parser.add_argument("--save-step-images", dest="save_step_images", action="store_true", default=True)
    parser.add_argument("--no-save-step-images", dest="save_step_images", action="store_false")
    return parser


def main() -> int:
    args = _parser().parse_args()
    started = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    episode_id = f"{args.label}_{stamp}"
    episode_root = pathlib.Path(args.episode_root)
    episode_dir = episode_root / episode_id
    # ``EpisodeRecorder`` owns creating ``<root>/<episode_id>`` and refuses to
    # write into an existing directory; only the parent is ours to create.
    episode_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})
    try:
        _log("[direct] app ready; building the Isaac scan simulator")
        from m2b.platform.isaac_sim import DEFAULT_SCENE_USD, IsaacScanConfig, IsaacScanSimulator

        config = IsaacScanConfig(
            scene_usd=str(args.scene_usd) if args.scene_usd else str(DEFAULT_SCENE_USD),
            map_res_m=float(args.map_res),
            safety_filter_enabled=bool(args.safety_filter),
            save_views=False,
            # Passive M5 physical audit: same file layout in both arms.  The
            # recorder creates ``episode_dir`` below; only the path is fixed here.
            physics_log_path=str(episode_dir / "physics.jsonl"),
            # Objects larger than the default workcell (aircraft_full spans
            # 2.71 m) need a bigger map or the wingtips fall outside it.  Only
            # applied when given, so existing runs keep their exact bounds.
            **(
                {}
                if args.map_bounds_lo_m is None or args.map_bounds_hi_m is None
                else {
                    "map_bounds_lo_m": tuple(float(v) for v in args.map_bounds_lo_m),
                    "map_bounds_hi_m": tuple(float(v) for v in args.map_bounds_hi_m),
                }
            ),
            # Same rule as the H runner: override only when asked, so a run
            # without spawn flags keeps the simulator defaults exactly.
            **(
                {}
                if args.spawn_x is None and args.spawn_y is None and args.spawn_yaw_deg is None
                else {
                    "spawn_xyz_m": (
                        float(args.spawn_x if args.spawn_x is not None else 1.35),
                        float(args.spawn_y if args.spawn_y is not None else 0.0),
                        0.30,
                    ),
                    "spawn_yaw_rad": math.radians(
                        float(args.spawn_yaw_deg) if args.spawn_yaw_deg is not None else 180.0
                    ),
                }
            ),
        )
        recorder = EpisodeRecorder(episode_root, episode_id)
        (episode_dir / "clouds").mkdir(parents=True, exist_ok=True)
        if args.save_step_images:
            (episode_dir / "rgb").mkdir(parents=True, exist_ok=True)
        _log(f"[direct] episode dir {episode_dir}")
        simulator = IsaacScanSimulator(
            app, episode_dir=episode_dir, episode_id=episode_id, config=config
        )
        _log("[direct] simulator ready")
        direct_config = DirectVLMConfig(
            model=args.api_model,
            base_url=args.api_base_url,
            send_images=bool(args.images),
            max_tokens=int(args.max_tokens),
            wall_clock_budget_s=float(args.wall_clock_budget_s),
        )
        policy = DirectVLMPolicy(direct_config, log=_log)
        direct_config_sha = config_sha256(direct_config)
        _log(f"[direct] config sha256 {direct_config_sha}")
        _log("[direct] entering scan loop")
        _log(
            f"[direct] episode={episode_id} model={args.api_model} base={args.api_base_url} "
            f"images={bool(args.images)} key_source={policy.api_key_source}"
        )
        step_log: list[dict] = []

        def on_step(step: int, observation, decision, result) -> None:
            entry = {
                "step": int(step),
                "action": decision.action.action_type.value,
                "look_at_world": list(decision.action.look_at_world or ()),
                "standoff_m": decision.action.standoff_m,
                "eye_world_m": (list(decision.action.target_camera_pose_world.translation)
                                if decision.action.target_camera_pose_world is not None else None),
                "execution_status": result.execution_status,
                "observation_valid": bool(result.observation_valid),
                "target_pixels": int(result.valid_target_pixels),
                "depth_pixels": int(result.valid_depth_pixels),
                "failure_reason": result.failure_reason,
                "elapsed_s": round(time.time() - started, 1),
            }
            step_log.append(entry)
            _write_vlm_audit(episode_dir, int(step), policy, decision)
            if args.save_step_clouds:
                cloud = observation.accumulated_target_cloud
                if cloud is not None and len(cloud):
                    import numpy as np

                    np.savez_compressed(
                        episode_dir / "clouds" / f"step_{int(step):03d}.npz",
                        points=np.asarray(cloud, dtype="float32"),
                    )
            if args.save_step_images:
                try:
                    from PIL import Image

                    Image.fromarray(observation.sensor.rgb).save(
                        episode_dir / "rgb" / f"step_{int(step):03d}.png"
                    )
                except Exception:  # noqa: BLE001 - images are evidence, not a precondition
                    pass
            _log(
                f"[direct] step {int(step)+1} action={entry['action']} "
                f"status={result.execution_status} target_px={entry['target_pixels']} "
                f"elapsed={entry['elapsed_s']}s"
            )

        task = {
            "task_description": (
                f"scan {_TARGET_PHRASES.get(args.object_id, 'the target object')} "
                "with the wrist camera; cover as much of its surface as possible "
                "from new angles"
            ),
            "scene_usd": config.scene_usd,
            "policy": "direct_vlm",
        }
        budget_steps = int(args.max_steps) if int(args.max_steps) > 0 else 1_000_000
        summary = run_scan_episode(
            simulator=simulator,
            policy=policy,
            task=task,
            episode_id=episode_id,
            recorder=recorder,
            max_steps=budget_steps,
            max_consecutive_failures=int(args.max_consecutive_failures),
            on_step=on_step,
        )
        evaluation = summary.get("evaluation") or {}
        raw_termination = dict(summary.get("termination") or {})
        usage = policy.usage()
        stop_reason = str(usage.get("stop_reason") or "")
        termination = dict(raw_termination)
        termination["code"] = (
            raw_termination.get("code") or raw_termination.get("terminated_reason")
        )
        termination["reason"] = (
            raw_termination.get("reason")
            or raw_termination.get("detail_reason")
            or termination.get("code")
        )
        if stop_reason.startswith("wall_clock_budget"):
            termination = {
                "code": "STOP_BUDGET",
                "reason": f"wall clock budget: {stop_reason} (not completion)",
                "simulator_termination": raw_termination.get("terminated_reason"),
                "decision_steps": int(summary.get("decision_steps") or 0),
            }

        manifest = code_manifest()
        for relative in DIRECT_CODE_MODULES:
            manifest.setdefault(relative, _sha256_file(PROJECT_ROOT / relative) or "unavailable")
        artifacts = artifacts_manifest(episode_dir)
        expected_sha = PREREGISTERED_DIRECT_CONFIG_SHA256.get(args.condition)
        if expected_sha is None:
            protocol_status = "exploratory"
            protocol_reason = f"no pre-registered D config for condition {args.condition!r}"
        elif expected_sha != direct_config_sha:
            protocol_status = "exploratory"
            protocol_reason = (
                f"config sha {direct_config_sha} != pre-registered {expected_sha}"
            )
        else:
            protocol_status = "main"
            protocol_reason = "config sha256 matches the pre-registration"
        report = {
            "schema_version": "m5.direct.1",
            "episode_id": episode_id,
            "episode_dir": str(episode_dir),
            "policy": policy.name,
            "condition": args.condition,
            "object_id": args.object_id,
            "init_pose_id": args.init_pose_id,
            "pair_id": f"{args.object_id}:{args.init_pose_id}:{args.condition}",
            "arm": "D_direct_vlm",
            "max_steps": int(args.max_steps),
            "wall_clock_budget_s": float(args.wall_clock_budget_s),
            "termination": termination,
            "decision_steps": int(summary.get("decision_steps") or 0),
            "steps": summary.get("steps") or [],
            "step_log": step_log,
            "vlm": usage,
            "vlm_records": policy.records,
            "evaluation": evaluation,
            "harness": {"enabled": False, "reason": "D arm: no map, no evidence, no gate"},
            "code_manifest": manifest,
            "code_manifest_hash": code_manifest_hash(manifest),
            "direct_vlm_config": dataclasses.asdict(direct_config),
            "direct_vlm_config_sha256": direct_config_sha,
            "protocol_status": protocol_status,
            "protocol_status_reason": protocol_reason,
            "artifacts": artifacts,
            "wall_time_s": round(time.time() - started, 1),
            "simulator_config": dataclasses.asdict(config),
            "task": task,
        }
        (episode_dir / "direct_loop.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        append_run_registry(
            PROJECT_ROOT / "runs" / "registry.jsonl",
            registry_row(
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                label=args.label,
                episode_id=episode_id,
                episode_dir=str(episode_dir.resolve()),
                session_dir=None,
                policy=policy.name,
                object_id=args.object_id,
                init_pose_id=args.init_pose_id,
                condition=args.condition,
                pair_id=report["pair_id"],
                model=args.api_model,
                thinking_level=None,
                max_steps=int(args.max_steps),
                steps_run=int(report["decision_steps"]),
                termination=str(termination.get("code")),
                protocol_status=report["protocol_status"],
                completion_v2_config_sha256=None,
                code_manifest_hash=report["code_manifest_hash"],
                api_calls=int(usage.get("calls") or 0),
                wall_s=report["wall_time_s"],
                harness_config_path=None,
            ),
        )
        _log(
            f"[direct] finished: {termination.get('code')} after "
            f"{report['decision_steps']} step(s); api_calls={usage.get('calls')}"
        )
        print("M5_DIRECT_RESULT " + json.dumps(report, ensure_ascii=False), flush=True)
        return 0
    except BaseException:  # noqa: BLE001 - Kit's fastShutdown hides tracebacks
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
