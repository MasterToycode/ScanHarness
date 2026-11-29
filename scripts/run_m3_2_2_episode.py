"""M3-2.2: run one episode through the unified world model + frozen VLM contract.

Pipeline per step (all layers are real objects, none of it is a report):

    observation -> evidence -> candidates -> WorldState -> ScanStateSnapshot
        -> policy.decide -> DecisionValidator -> executor -> M2-B4 motion
        -> fuse -> session record -> repeat

Policies (``--policy``):

* ``mock_vlm``   -- deterministic rule policy over the frozen snapshot.
* ``mock_agent`` -- the M3-2 Batch 2 MockGlobalAgent, bridged through the
                    snapshot<->ScanContext adapter (no logic duplicated).
* ``greedy``     -- evidence-greedy reference over the same snapshot.

Ground truth is never read here, by construction or by policy.  The session
directory keeps every snapshot / decision / execution so a reader can replay the
episode without re-running Isaac.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from agent_harness.adapters import InstrumentedSimulator, wrap_if_enabled  # noqa: E402
from agent_harness.candidates import (  # noqa: E402
    CandidateGenerationConfig,
    GlobalCandidateProvider,
)
from agent_harness.config import HarnessConfig, PluginSection  # noqa: E402
from agent_harness.decisions import DecisionValidator  # noqa: E402
from agent_harness.executor import DecisionExecutor  # noqa: E402
from agent_harness.motion_wiring import (  # noqa: E402
    HonestExecutionConfig,
    IsaacMotionBackend,
    IsaacPosePlanner,
)
from agent_harness.plugins import describe as describe_harness  # noqa: E402
from agent_harness.policies_v2 import (  # noqa: E402
    GreedySnapshotPolicy,
    MockAgentBridgePolicy,
    MockVLMPolicy,
)
from agent_harness.scan_loop_v2 import AgentScanLoopV2, LoopConfigV2  # noqa: E402
from agent_harness.stop_guard import StopGuard, StopGuardConfig  # noqa: E402
from agent_harness.viewpoint_manager import GlobalViewpointManager  # noqa: E402
from agent_harness.world.attachments import AttachmentRenderer  # noqa: E402
from agent_harness.world.env_map import EnvironmentMapAdapter  # noqa: E402
from agent_harness.world.session import ScanSession  # noqa: E402
from agent_harness.world.snapshot import SnapshotBuilder  # noqa: E402
from agent_harness.world.world_state import WorldModel, WorldModelConfig  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "m3_agent.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    from m2b.platform.safety import add_safety_filter_args

    add_safety_filter_args(parser)
    parser.add_argument("--policy", choices=("mock_vlm", "mock_agent", "greedy"), default="mock_vlm")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--label", default="m3_2_2")
    parser.add_argument("--episode-root", default=str(ROOT / "runs" / "m3_2_2"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--memory-root", default=None)
    parser.add_argument("--map-res", type=float, default=0.02)
    parser.add_argument("--scene-usd", default=None)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    parser.add_argument("--stop-guard-mode", choices=("shadow", "budget", "enforce"), default=None)
    parser.add_argument("--attachments", action="store_true", help="render PNG attachments per snapshot")
    parser.add_argument("--session-root", default=None, help="override session root (relative to repo)")
    parser.add_argument("--no-session", action="store_true")
    parser.add_argument("--decision-log", default=None)
    parser.add_argument("--save-map", default=None)
    parser.add_argument("--candidate-limit", type=int, default=72)
    parser.add_argument("--pool-share", type=float, default=None)
    parser.add_argument("--no-fuse", action="store_true", help="diagnostic: skip simulator.update")
    parser.add_argument("--max-consecutive-failures", type=int, default=None)
    parser.add_argument("--record-steps", action="store_true", help="M4-2.2A unified per-step record")
    parser.add_argument("--no-record-steps", action="store_true", help="disable per-step recording")
    parser.add_argument("--integrity", action="store_true", help="run the session content verifier at the end")
    parser.add_argument("--quality", action="store_true", help="M4-2.3A: enable the observation-quality estimator")
    parser.add_argument("--region-binding", action="store_true", help="D1: bind candidates to regions and publish region_index")
    parser.add_argument("--candidate-identity", action="store_true", help="D1: attach geometry_hash/pool_version to candidates")
    parser.add_argument("--experience-ledger-dir", default=None, help="D1: append a schema-valid experience ledger here")
    parser.add_argument("--recording-root", default=None, help="override recording root (relative)")
    parser.add_argument(
        "--multires-mirror",
        action="store_true",
        help="M4-2.2C: mirror each fused frame into a passive coarse+fine map (C1)",
    )
    parser.add_argument("--save-multires", default=None, help="write the mirror map npz to this path")
    parser.add_argument(
        "--motion-trace-dir",
        default=None,
        help="R1: record base attitude every physics tick into <dir>/base_attitude.csv",
    )
    parser.add_argument(
        "--no-attitude-monitor",
        action="store_true",
        help="diagnostic: disable R2 arm-window drift detection (safety default is on)",
    )
    parser.add_argument(
        "--max-attitude-drift-deg",
        type=float,
        default=3.0,
        help="R2 arm-window tilt-drift tolerance in degrees (calibrated per run)",
    )
    parser.add_argument(
        "--max-yaw-drift-deg",
        type=float,
        default=5.0,
        help="R2 arm-window yaw-drift tolerance in degrees (calibrated per run)",
    )
    parser.add_argument(
        "--no-pool-safety",
        action="store_true",
        help="diagnostic: disable R4 pool filter (safety default is on)",
    )
    return parser


def _harness_config(args) -> HarnessConfig:
    config = HarnessConfig.from_yaml(args.config)
    sections = dict(config.sections)

    def enable(name: str, **options):
        section = sections.get(name, PluginSection(False, {}))
        merged = dict(section.options)
        merged.update(options)
        sections[name] = PluginSection(True, merged)

    enable("reconstruction_evidence", patch_size_m=0.15, max_patches=256, reliability=True, history_observations=6)
    enable("candidate_provider", max_candidates=int(args.candidate_limit))
    enable("decision_loop", max_steps=int(args.max_steps))
    enable("world_model")
    if getattr(args, "quality", False):
        enable("observation_quality", patch_size_m=0.15, cross_view=True, store_reliability=True)
    enable("scan_state", attachments=bool(args.attachments))
    enable("decision", stop_guard_mode=str(args.stop_guard_mode or config.stop_guard_mode))
    if args.no_session:
        sections["session"] = PluginSection(False, dict(sections["session"].options))
    else:
        enable("session", **({"root": str(args.session_root)} if args.session_root else {}))
    if getattr(args, "record_steps", False) or getattr(args, "integrity", False):
        recording_options = {
            "record_steps": not getattr(args, "no_record_steps", False),
            "integrity_check": bool(getattr(args, "integrity", False)),
        }
        if args.recording_root:
            recording_options["root"] = str(args.recording_root)
        enable("recording", **recording_options)
    config = dataclasses.replace(config, enabled=True, sections=sections)
    if args.memory_root:
        config = dataclasses.replace(config, memory_root=args.memory_root)
    return config


def _stop_guard_config(config: HarnessConfig) -> StopGuardConfig:
    """Build StopGuardConfig from the YAML section instead of hard-coding it."""

    section = config.sections.get("stop_guard")
    options = dict(section.options) if section is not None else {}
    allowed = {field.name for field in dataclasses.fields(StopGuardConfig)}
    return StopGuardConfig(**{k: v for k, v in options.items() if k in allowed})


def _policy(kind: str):
    if kind == "mock_vlm":
        return MockVLMPolicy()
    if kind == "mock_agent":
        return MockAgentBridgePolicy()
    return GreedySnapshotPolicy()


def _fallback_policy(kind: str):
    if kind == "mock_vlm":
        return MockAgentBridgePolicy()
    if kind == "mock_agent":
        return GreedySnapshotPolicy()
    return None


DIAG_SUMMARY_NAME = "stage_c_yaw_diag_summary.json"


def _diag_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _arm_window_ticks(directory: Path) -> dict[str, list[str]] | None:
    """Per-action expected arm ticks from the R2.1 arm-window CSVs."""

    if not directory.is_dir():
        return None
    expected: dict[str, list[str]] = {}
    for path in sorted(directory.glob("*.csv")):
        rows = _diag_csv_rows(path)
        action_id = path.stem
        ticks: list[str] = []
        for row in rows:
            action_id = str(row.get("action_id") or action_id)
            tick = row.get("physics_tick")
            if tick not in (None, ""):
                ticks.append(str(tick))
        expected[action_id] = ticks
    return expected


def _finalize_diag(
    simulator,
    *,
    run_status: str,
    episode_dir: Path | None,
    run_id: str | None = None,
) -> dict | None:
    """Flush/close the Stage C diag writer once and publish an honest summary.

    Only the entry script may call this; ``m2b.platform.isaac_sim`` is frozen.
    Repeated calls are no-ops, so normal / safety-stop / exception paths can all
    call it without producing duplicate reports.  Diagnostic errors never
    propagate: the caller's original exception must stay the primary one.
    """

    if simulator is None:
        return None
    inner = getattr(simulator, "_inner", simulator)
    if getattr(inner, "_c1_diag_finalized", False):
        cached = dict(getattr(inner, "_c1_diag_summary", {}) or {})
        cached["finalize_status"] = "ALREADY_FINALIZED"
        return cached

    writer = getattr(inner, "_diag_writer", None)
    if writer is None:
        # Diagnostics were never enabled / never sampled: touch nothing.
        return None

    csv_path = Path(str(getattr(writer, "path", "")))
    finalize_error: str | None = None
    flush_ok = False
    try:
        report = getattr(inner, "_diag_report", None)
        if callable(report):
            report()
        else:  # pragma: no cover - defensive fallback
            writer.flush()
            writer.close()
        flush_ok = True
    except Exception as exc:  # noqa: BLE001 - diagnostics must not mask real errors
        finalize_error = f"{type(exc).__name__}: {exc}"

    close_ok = getattr(writer, "_handle", None) is None
    read_error: str | None = None
    rows: list[dict[str, str]] = []
    if not csv_path.exists() and int(getattr(writer, "rows", 0)) == 0:
        rows = []  # diagnostics enabled but no tick was ever sampled
    else:
        try:
            rows = _diag_csv_rows(csv_path)
        except Exception as exc:  # noqa: BLE001
            read_error = f"{type(exc).__name__}: {exc}"

    ticks = [r for r in rows if r.get("sample_role") == "tick"]
    settle = sum(1 for r in rows if r.get("sample_role") == "settle")
    pre = sum(1 for r in rows if r.get("sample_role") == "pre")
    tick_pairs = [
        (str(r.get("action_id") or ""), str(r.get("arm_physics_tick") or ""))
        for r in ticks
    ]
    duplicate_ticks = len(tick_pairs) - len(set(tick_pairs))

    expected = _arm_window_ticks((episode_dir or Path(".")) / "arm_windows")
    if expected is None:
        expected_ticks: int | str = "unavailable"
        missing_ticks: int | str = "unavailable"
        join_mismatch: list[str] = []
    else:
        expected_ticks = sum(len(v) for v in expected.values())
        missing = 0
        join_mismatch = []
        for action_id, want in expected.items():
            have = {t for a, t in tick_pairs if a == action_id}
            miss = len(set(want) - have)
            missing += miss
            if miss or len(have - set(want)):
                join_mismatch.append(action_id)
        missing_ticks = missing

    bad_step_index = sum(
        1
        for r in rows
        if str(r.get("step_index") or "") in ("", "unavailable", "None")
    )
    step_source_unavailable = sum(
        1
        for r in rows
        if str(r.get("step_index_source") or "") in ("", "unavailable", "None")
    )
    first_tick = min((int(r["physics_tick"]) for r in rows if str(r.get("physics_tick", "")).isdigit()), default=None)
    last_tick = max((int(r["physics_tick"]) for r in rows if str(r.get("physics_tick", "")).isdigit()), default=None)

    if finalize_error or read_error or not close_ok:
        integrity = "FAILED"
    elif expected is None or missing_ticks not in (0, "unavailable") or duplicate_ticks or bad_step_index:
        integrity = "PARTIAL"
    else:
        integrity = "PASS"

    payload = {
        "schema": "m4-3.2.stage-c1-yawdiag-summary.1",
        "run_id": run_id or getattr(writer, "run_id", None) or "unavailable",
        "run_status": str(run_status),
        "diagnostic_enabled": True,
        "expected_arm_ticks": expected_ticks,
        "written_arm_ticks": len(ticks),
        "missing_arm_ticks": missing_ticks,
        "duplicate_arm_ticks": duplicate_ticks,
        "settle_sample_count": settle,
        "pre_sample_count": pre,
        "first_physics_tick": first_tick if first_tick is not None else "unavailable",
        "last_physics_tick": last_tick if last_tick is not None else "unavailable",
        "csv_path": str(csv_path),
        "csv_flush_success": bool(flush_ok and not finalize_error),
        "csv_close_success": bool(close_ok),
        "finalize_status": "ERROR" if finalize_error or read_error else "FINALIZED",
        "integrity_status": integrity,
        "csv_rows": len(rows),
        "tick_rows": len(ticks),
        "join_mismatch_actions": join_mismatch,
        "step_index_unavailable_rows": bad_step_index,
        "step_index_source_unavailable_rows": step_source_unavailable,
        "expected_source": "arm_window_csv_join" if expected is not None else "unavailable",
        "summary_matches_csv": False,
        "finalize_error": finalize_error,
        "read_error": read_error,
        "summary_written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    summary_path = csv_path.with_name(DIAG_SUMMARY_NAME)
    try:
        tmp = summary_path.with_name(summary_path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, summary_path)
        written = json.loads(summary_path.read_text(encoding="utf-8"))
        payload["summary_matches_csv"] = bool(
            int(written.get("written_arm_ticks", -1)) == len(ticks)
            and int(written.get("csv_rows", -1)) == len(rows)
        )
        if written.get("summary_matches_csv") is not payload["summary_matches_csv"]:
            tmp = summary_path.with_name(summary_path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, summary_path)
    except Exception as exc:  # noqa: BLE001
        payload["finalize_status"] = "ERROR"
        payload["integrity_status"] = "FAILED"
        payload["summary_matches_csv"] = False
        payload["finalize_error"] = f"summary write failed: {type(exc).__name__}: {exc}"

    inner._c1_diag_finalized = True
    inner._c1_diag_summary = payload
    return payload


def main() -> int:
    args = _build_parser().parse_args()
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be >= 1")

    harness_config = _harness_config(args)
    episode_root = Path(args.episode_root)
    episode_root.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": not args.gui, "width": 1280, "height": 720})
    try:
        import run_m2b3_episode as base
        from m2b.platform.isaac_sim import DEFAULT_SCENE_USD, IsaacScanConfig, IsaacScanSimulator

        episode_id = base._make_unique_episode_id(episode_root, args.label)
        episode_dir = episode_root / episode_id
        episode_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"run_{episode_id}"

        isaac_config = IsaacScanConfig(
            scene_usd=str(args.scene_usd) if args.scene_usd else str(DEFAULT_SCENE_USD),
            map_res_m=float(args.map_res),
            safety_filter_enabled=bool(args.safety_filter),
            save_views=False,
            motion_trace_dir=str(args.motion_trace_dir) if args.motion_trace_dir else None,
        )
        simulator = IsaacScanSimulator(app, episode_dir=episode_dir, episode_id=episode_id, config=isaac_config)
        wrapped = wrap_if_enabled(
            simulator,
            harness_config,
            episode_id=episode_id,
            run_id=run_id,
            anchor_episode_dir=str(episode_dir),
        )
        if not isinstance(wrapped, InstrumentedSimulator):
            raise SystemExit("the M3-2.2 loop requires the M3-1 harness to be enabled")

        # R1: sample the base attitude every physics tick (adapter layer only).
        recorder = None
        if args.motion_trace_dir:
            from agent_harness.motion_trace import BaseAttitudeRecorder

            trace_target = Path(args.motion_trace_dir)
            trace_path = trace_target if trace_target.suffix == ".csv" else trace_target / "base_attitude.csv"
            recorder = BaseAttitudeRecorder(trace_path, episode_id=episode_id)
            print(f"[m3-2.2] motion trace attached: {recorder.attach(wrapped)}", flush=True)

        provider_kwargs: dict[str, object] = {"max_candidates": int(args.candidate_limit)}
        if args.pool_share is not None:
            provider_kwargs["pool_share"] = float(args.pool_share)
            # Legacy pool defaults off; an explicit share is an explicit
            # request for that arm (reproduces the pre-fix CLI).
            provider_kwargs["use_legacy_view_pool"] = True
        provider = GlobalCandidateProvider(CandidateGenerationConfig(**provider_kwargs))
        manager = GlobalViewpointManager(provider, limit=int(args.candidate_limit))

        planner = IsaacPosePlanner(wrapped)
        backend = IsaacMotionBackend(
            wrapped,
            planner=planner,
            execution_config=HonestExecutionConfig(
                attitude_monitor=not args.no_attitude_monitor,
                max_attitude_drift_deg=float(args.max_attitude_drift_deg),
                max_yaw_drift_deg=float(args.max_yaw_drift_deg),
            ),
        )
        guard = StopGuard(_stop_guard_config(harness_config))
        log_dir = Path(args.decision_log) if args.decision_log else episode_dir / "decisions"
        executor = DecisionExecutor(backend, trace=None, decision_log_dir=log_dir, stop_guard=guard)

        policy = _policy(args.policy)
        fallback = _fallback_policy(args.policy)

        renderer = None
        attachment_dir = episode_dir / "attachments"
        if harness_config.attachments_enabled:
            attachment_dir.mkdir(parents=True, exist_ok=True)
            renderer = AttachmentRenderer(attachment_dir)

        session = None
        if harness_config.session_enabled:
            session = ScanSession(
                ROOT / harness_config.session_root,
                episode_id=episode_id,
                run_id=run_id,
            )

        world_limits = harness_config.world_limits
        snapshot_limits = harness_config.snapshot_limits

        def world_factory(sim):
            return WorldModel(
                episode_id=episode_id,
                run_id=run_id,
                belief=sim.harness.belief,
                env_adapter=EnvironmentMapAdapter(sim.target_env),
                chain=getattr(getattr(sim, "robot", None), "chain", None),
                config=WorldModelConfig(
                    max_regions=world_limits["max_regions"],
                    max_frontiers=world_limits["max_frontiers"],
                    max_patches=world_limits["max_patches"],
                ),
            )

        snapshot_builder = SnapshotBuilder(
            episode_id,
            run_id,
            max_patches=snapshot_limits["max_patches"],
            max_frontiers=snapshot_limits["max_frontiers"],
            max_candidates=snapshot_limits["max_candidates"],
            max_history=snapshot_limits["max_history"],
            attachments_enabled=harness_config.attachments_enabled,
            attachment_renderer=renderer,
        )

        mirror = None
        if args.multires_mirror:
            from agent_harness.multires.online import OnlineMultiresMirror

            def mirror_factory(*, bounds):
                return OnlineMultiresMirror(episode_id=episode_id, bounds=bounds)

            mirror = mirror_factory

        loop = AgentScanLoopV2(
            wrapped,
            policy=policy,
            viewpoint_manager=manager,
            executor=executor,
            stop_guard=guard,
            world_model=world_factory,
            snapshot_builder=snapshot_builder,
            session=session,
            validator_factory=DecisionValidator,
            fallback_policy=fallback,
            multires_mirror=mirror,
            config=LoopConfigV2(
                max_steps=int(args.max_steps),
                stop_guard_mode=str(harness_config.stop_guard_mode),
                fuse_after_execution=not args.no_fuse,
                multires_mirror=bool(args.multires_mirror),
                pool_safety_enabled=not args.no_pool_safety,
                region_binding_enabled=bool(args.region_binding),
                candidate_identity_enabled=bool(args.candidate_identity),
                experience_ledger_enabled=bool(args.experience_ledger_dir),
                experience_ledger_dir=(
                    str(args.experience_ledger_dir)
                    if args.experience_ledger_dir
                    else None
                ),
                record_steps=bool(harness_config.recording_enabled and harness_config.recording_options["record_steps"]),
                integrity_check=bool(harness_config.recording_enabled and harness_config.recording_options["integrity_check"]),
                recording_checkpoint_every=int(
                    harness_config.recording_options["checkpoint_every"]
                    if harness_config.recording_enabled
                    else 5
                ),
                **(
                    {}
                    if args.max_consecutive_failures is None
                    else {"max_consecutive_failures": int(args.max_consecutive_failures)}
                ),
            ),
        )
        result = loop.run(
            f"scan the S3 aircraft fuselage with {getattr(policy, 'name', args.policy)}"
        )
        try:
            run_status = str((result.termination or {}).get("stop_status") or "COMPLETED")
            if run_status.startswith("StopStatus."):
                run_status = run_status.split(".", 1)[1]
        except Exception:  # noqa: BLE001 - diagnostics must not mask the run
            run_status = "COMPLETED"
        diag_summary = _finalize_diag(
            simulator,
            run_status=run_status,
            episode_dir=episode_dir,
            run_id=run_id,
        )
        trace_summary = None
        if recorder is not None:
            trace_summary = recorder.detach()
            try:
                recorder.save()
            except Exception as exc:  # noqa: BLE001 - the trace is diagnostic
                print(f"[m3-2.2] motion trace save failed: {exc}", flush=True)
        harness = wrapped.harness

        report = {
            "episode_id": episode_id,
            "episode_dir": str(episode_dir),
            "policy": getattr(policy, "name", args.policy),
            "max_steps": int(args.max_steps),
            "steps_run": len(result.steps),
            "termination": result.termination,
            "map_summary": harness.map_summary().as_dict(),
            "harness_config": harness_config.as_dict(),
            "plugins": describe_harness(harness_config),
            "loop": result.as_dict(),
            "session_dir": result.session_dir,
            "multires": result.multires,
            "motion_trace": trace_summary or {"enabled": False},
            "diagnostics": diag_summary
            or {"diagnostic_enabled": False, "finalize_status": "DIAGNOSTICS_DISABLED"},
            "safety": {
                "attitude_monitor": not args.no_attitude_monitor,
                "pool_safety": not args.no_pool_safety,
                "gate": True,
                "max_base_tilt_deg": 12.0,
                "max_attitude_drift_deg": float(args.max_attitude_drift_deg),
                "max_yaw_drift_deg": float(args.max_yaw_drift_deg),
            },
        }
        (episode_dir / "m3_2_2_loop.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        if result.multires is not None:
            (episode_dir / "multires_mirror.json").write_text(
                json.dumps(result.multires, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
        if args.save_multires and loop.multires_mirror is not None:
            try:
                loop.multires_mirror.save_npz(args.save_multires)
            except Exception as exc:  # noqa: BLE001 - mirror export is best effort
                print(f"[m3-2.2] multires export failed: {exc}", flush=True)

        if args.save_map:
            belief = harness.belief
            points = belief.target_map.surface_points()
            np.savez_compressed(
                args.save_map,
                points=np.asarray(points, dtype=np.float64),
                map_version=np.asarray([harness.map_version], dtype=np.int64),
            )
        if session is not None:
            (episode_dir / "session_link_report.json").write_text(
                json.dumps(session.link_report(), indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )

        print("M3_2_2_RESULT " + json.dumps(report, default=str), flush=True)
        if args.gui and args.hold_seconds > 0:
            time.sleep(float(args.hold_seconds))
        return 0
    except BaseException:  # noqa: BLE001 - surface the real error to disk
        import traceback

        detail = traceback.format_exc()
        try:
            _finalize_diag(
                locals().get("simulator"),
                run_status="ERROR",
                episode_dir=locals().get("episode_dir") or episode_root,
                run_id=locals().get("run_id"),
            )
        except Exception:  # noqa: BLE001 - never mask the original failure
            pass
        try:
            if "recorder" in locals() and recorder is not None:
                recorder.detach()
                recorder.save()
        except Exception:  # noqa: BLE001
            pass
        try:
            (episode_root / "m3_2_2_error.txt").write_text(detail, encoding="utf-8")
        except Exception:
            pass
        print("M3_2_2_ERROR " + detail, flush=True)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
