"""M4-2: live DeepSeek VLM as the policy of the Isaac Sim scanning loop.

The pipeline is the validated M3-2.2 loop; this entry point only swaps in:

* ``RealVLMPolicy`` -- real DeepSeek chat-completions calls with a thinking
  level, multimodal attachments, function calling over *live* world tools and
  per-step audit logs;
* an optional ``omni.ui`` status panel + live point-cloud publication so the
  Isaac GUI run is observable while it happens.

Ground truth is never read here.  The policy can only return a decision; the
existing validator, executor and motion backend do the rest.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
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
from agent_harness.config import HarnessConfig  # noqa: E402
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
from agent_harness.completion_gate import load_completion_gate  # noqa: E402
from agent_harness.completion_gate_v2 import (  # noqa: E402
    CompletionGateV2Config,
    load_completion_gate_v2,
)
from agent_harness.stop_guard import StopGuard  # noqa: E402
from agent_harness.viewpoint_manager import GlobalViewpointManager  # noqa: E402
from agent_harness.vlm_live import RealVLMConfig, RealVLMPolicy, THINKING_LEVELS  # noqa: E402
from agent_harness.world.attachments import AttachmentRenderer  # noqa: E402
from agent_harness.world.env_map import EnvironmentMapAdapter  # noqa: E402
from agent_harness.world.session import ScanSession  # noqa: E402
from agent_harness.world.snapshot import SnapshotBuilder  # noqa: E402
from agent_harness.world.world_state import WorldModel, WorldModelConfig  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "m3_agent.yaml"

#: Pre-registered completion-v2 config hash.  ``None`` means no protocol hash
#: has been frozen on disk yet, so every run must call itself ``exploratory``.
PREREGISTERED_COMPLETION_V2_CONFIG_SHA256: str | None = (
    # 2026-11-30 停规则重标定轮后的值（相对残余收益 + 未解析前沿收缩 +
    # 扫描器产出枯竭 STOP_NO_PROGRESS；绝对 best_gain/growth 退为 legacy）。
    # 修订记录见 configs/COMPLETION_GATE_V2_MAIN_NOTE.md 文末；旧 run 用
    # 旧 sha 复核（6aab3465… = 2026-11-29 轮，52b8828e… = 更早）。
    "64d3c2abbe6ffdbe1e3e4083872e6a5d8451317216a83a5e57396c2ae1868a10"  # configs/completion_gate_v2_main.json
)

#: Modules whose exact bytes decide what an M5 run did (P0-3 code manifest).
PROVENANCE_CODE_MODULES = (
    "agent_harness/scan_loop_v2.py",
    "agent_harness/generic_spatial.py",
    "agent_harness/completion_gate_v2.py",
    "agent_harness/vlm_live.py",
    "agent_harness/coarse_map_view.py",
    "scripts/run_m4_2_live_scan.py",
)


def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def code_manifest() -> dict[str, str]:
    """sha256 of every module that can change an M5 run; never raises."""

    manifest: dict[str, str] = {}
    for relative in PROVENANCE_CODE_MODULES:
        manifest[relative] = _sha256_file(ROOT / relative) or "unavailable"
    return manifest


def completion_v2_provenance(
    config_path: str | None, *, stable_rounds: int = 2, mode: str = "off"
) -> dict:
    """Which completion-v2 config actually governed the run (P0-3).

    Records the absolute path, the sha256 and the *expanded* values, so a later
    reader can tell a pre-registered main run from an ad-hoc exploratory one.
    Unreadable inputs become ``unavailable``; this never raises.
    """

    path = Path(config_path).resolve() if config_path else None
    sha = _sha256_file(path) if path is not None else None
    values = None
    source = "unavailable"
    error = None
    if path is not None and sha is not None:
        try:
            values = load_completion_gate_v2(str(path)).as_dict()
            source = "file"
        except Exception as exc:  # noqa: BLE001 - a bad config is reported, not fatal
            error = f"{type(exc).__name__}: {exc}"
    elif path is not None:
        error = f"unreadable config file: {path}"
    elif mode != "off":
        values = CompletionGateV2Config(stable_rounds=int(stable_rounds)).as_dict()
        source = "defaults"

    name = path.name.lower() if path is not None else ""
    if path is None:
        status, reason = "exploratory", "no --completion-v2-config file was recorded"
    elif sha is None:
        status, reason = "exploratory", f"config file is unreadable: {path}"
    elif "saturated" in name or "exploratory" in name:
        status, reason = "exploratory", f"config filename marks a non-main protocol: {path.name}"
    elif PREREGISTERED_COMPLETION_V2_CONFIG_SHA256 is None:
        status, reason = "exploratory", "no pre-registered completion-v2 config hash is on record"
    elif sha != PREREGISTERED_COMPLETION_V2_CONFIG_SHA256:
        status, reason = "exploratory", "config sha256 differs from the pre-registered hash"
    else:
        status, reason = "main", "config sha256 matches the pre-registered hash"
    return {
        "completion_v2_config_path": str(path) if path is not None else "unavailable",
        "completion_v2_config_sha256": sha or "unavailable",
        "completion_v2_config_values": values if values is not None else "unavailable",
        "completion_v2_config_values_source": source,
        "completion_v2_config_error": error,
        "protocol_status": status,
        "protocol_status_reason": reason,
        "code_manifest": code_manifest(),
    }


def _log(message: str) -> None:
    """One operational line that must still be visible when a write fails."""

    print(f"[m4-2] {message}", flush=True)


#: Every field a run-registry row carries, in recording order.  An unknown
#: value is written as ``null`` -- never ``0`` and never a guessed default.
REGISTRY_FIELDS: tuple[str, ...] = (
    "utc",
    "label",
    "episode_id",
    "episode_dir",
    "session_dir",
    "policy",
    "object_id",
    "init_pose_id",
    "condition",
    "pair_id",
    "model",
    "thinking_level",
    "max_steps",
    "steps_run",
    "termination",
    "protocol_status",
    "completion_v2_config_sha256",
    "code_manifest_hash",
    "api_calls",
    "wall_s",
    "harness_config_path",
)

#: Append-only index of every live run: one JSON object per line.
RUN_REGISTRY_PATH = ROOT / "runs" / "registry.jsonl"


#: How the target is named in the task sentence handed to the policy.  The
#: sentence is part of what the VLM reads, so a cross-object run must not tell
#: the model it is looking at the aircraft.
_TARGET_PHRASES: dict[str, str] = {
    "aircraft_s3": "the S3 aircraft fuselage",
    "aircraft_full": "the complete aircraft on the stand",
    "mug": "the mug on the pedestal",
    "chair": "the chair on the pedestal",
}


def resolve_session_root(
    episode_dir: Path, explicit_root: str | None, config_root: str
) -> Path:
    """Session root for one run.

    Without ``--session-root`` the session is kept inside the episode directory
    (``<episode_dir>/session``) so a run's products stay together.  An explicit
    ``--session-root`` keeps the historical behaviour (``<repo>/<session.root>``).
    """

    if explicit_root:
        return ROOT / config_root
    return Path(episode_dir) / "session"


def artifacts_manifest(
    episode_dir: Path, session_dir: Path | str | None = None
) -> dict[str, str | None]:
    """Absolute paths of the run's artifact directories; absent ones are ``null``.

    Nothing is fabricated: a directory is only reported when it exists on disk
    (``vlm/`` for a mock policy, for example, stays ``null``).
    """

    episode = Path(episode_dir).expanduser().resolve()
    session = None if session_dir is None else Path(session_dir).expanduser().resolve()
    paths: dict[str, Path | None] = {
        "episode_dir": episode,
        "session_dir": session,
        "vlm_dir": episode / "vlm",
        "clouds_dir": episode / "clouds",
        "gui_shots_dir": episode / "gui_shots",
        "live_attachments_dir": episode / "live_attachments",
    }
    return {
        name: str(path) if path is not None and path.is_dir() else None
        for name, path in paths.items()
    }


def code_manifest_hash(manifest: dict[str, str]) -> str:
    """Stable sha256 over the code manifest, independent of dict ordering."""

    payload = json.dumps(
        dict(manifest), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def registry_row(**fields: Any) -> dict[str, Any]:
    """One registry row with exactly :data:`REGISTRY_FIELDS`; missing -> ``null``."""

    return {name: fields.get(name) for name in REGISTRY_FIELDS}


def append_run_registry(path: Path | str, row: dict[str, Any]) -> bool:
    """Append one JSON line to the run registry; never rewrites earlier lines.

    Failures are logged and reported as ``False`` -- recording must never stop
    or change the scan itself.
    """

    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(row), ensure_ascii=False, default=str)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return True
    except Exception as exc:  # noqa: BLE001 - evidence must not break the run
        _log(f"run registry append failed ({path}): {type(exc).__name__}: {exc}")
        return False


def _runtime_harness_config(
    config: HarnessConfig, policy: Any, fallback: Any
) -> dict:
    """harness_config block from what actually ran, not from YAML defaults.

    ``configs/m3_agent.yaml`` is the M3 default template (``legacy_greedy`` /
    ``fuselage``); the live runner overrides the policy on the command line, so
    writing the YAML labels verbatim would mislabel every M5 run (P0-5).
    """

    block = config.as_dict()
    overrides: dict[str, str | None] = {}
    actual_policy = type(policy).__name__
    actual_fallback = type(fallback).__name__ if fallback is not None else None
    if block.get("policy_type") != actual_policy:
        overrides["policy_type"] = f"{block.get('policy_type')} -> {actual_policy}"
        block["policy_type"] = actual_policy
    block["policy_name"] = getattr(policy, "name", None)
    sections = block.get("sections")
    decision = sections.get("decision_loop") if isinstance(sections, dict) else None
    options = decision.get("options") if isinstance(decision, dict) else None
    if isinstance(options, dict) and options.get("fallback_policy") != actual_fallback:
        overrides["sections.decision_loop.options.fallback_policy"] = (
            f"{options.get('fallback_policy')} -> {actual_fallback}"
        )
        options["fallback_policy"] = actual_fallback
    block["region_profile_note"] = (
        "the harness region grid is built from this profile (agent_harness/plugins.py); "
        "generic_spatial enables a separate generic state layer and does not relabel the grid"
    )
    block["runtime_overrides"] = overrides
    return block


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    from m2b.platform.safety import add_safety_filter_args

    add_safety_filter_args(parser)
    parser.add_argument(
        "--policy",
        choices=(
            "deepseek",
            "global_vlm",
            "coarse_to_fine",
            "generic_c2f",
            "generic_mock",
            "mock_vlm",
            "mock_agent",
            "greedy",
            "legacy",
        ),
        default="deepseek",
    )
    parser.add_argument(
        "--thinking",
        choices=tuple(THINKING_LEVELS),
        default="off",
        help="requested DeepSeek thinking level for the whole episode",
    )
    parser.add_argument("--max-steps", type=int, default=36)
    parser.add_argument("--label", default="m4_2")
    parser.add_argument("--episode-root", default=str(ROOT / "runs" / "m4_2"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--memory-root", default=None)
    parser.add_argument("--map-res", type=float, default=0.02)
    # The voxel map is the planning volume: an object whose stand ring or wings
    # fall outside it is invisible to A* and to the candidate provider.  Bounds
    # are a workcell property (how big the room is), so they are a flag, not a
    # constant baked for one object's size.
    parser.add_argument("--map-bounds-lo-m", type=float, nargs=3, default=None)
    parser.add_argument("--map-bounds-hi-m", type=float, nargs=3, default=None)
    parser.add_argument("--scene-usd", default=None)
    parser.add_argument("--gui", dest="gui", action="store_true", default=True)
    parser.add_argument("--headless", dest="gui", action="store_false")
    parser.add_argument("--hold-seconds", type=float, default=0.0)
    parser.add_argument("--stop-guard-mode", choices=("shadow", "budget", "enforce"), default="enforce")
    parser.add_argument("--completion-gate-config", default=None)
    parser.add_argument("--completion-gate-mode", choices=("off", "shadow", "enforce"), default="off")
    parser.add_argument(
        "--coarse-completion-mode",
        choices=("off", "shadow", "enforce"),
        default="off",
        help="global-structure + local-quality + saturation CompletionGate",
    )
    parser.add_argument(
        "--completion-v2-mode",
        choices=("off", "shadow", "enforce"),
        default="off",
        help="five-evidence M5 completion gate (coverage/quality/consistency/residual/structural)",
    )
    parser.add_argument("--completion-v2-stable-rounds", type=int, default=2)
    parser.add_argument(
        "--completion-v2-config",
        default=None,
        help="JSON threshold file for the five-evidence completion gate",
    )
    parser.add_argument(
        "--generic-spatial",
        action="store_true",
        default=False,
        help="object-agnostic OBB grid + Fibonacci view sectors (M5); replaces the fuselage table",
    )
    parser.add_argument("--generic-cell-m", type=float, default=0.10)
    parser.add_argument("--generic-max-cells", type=int, default=6)
    parser.add_argument("--generic-direction-count", type=int, default=12)
    parser.add_argument("--wall-clock-budget-s", type=float, default=None)
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=0,
        help=(
            "0 = unlimited. N stops the episode as STOP_API_BUDGET once the policy "
            "has spent N model calls. Measured 2026-11-29: after saturation the loop "
            "spent a third of the 5-hour window for 0.03 coverage."
        ),
    )
    parser.add_argument(
        "--region-binding",
        action="store_true",
        default=False,
        help="publish metadata.region_index and bind candidates to regions (D1 region delegation)",
    )
    parser.add_argument("--max-attitude-drift-deg", type=float, default=3.0)
    parser.add_argument("--max-yaw-drift-deg", type=float, default=5.0)
    parser.add_argument("--save-step-clouds", dest="save_step_clouds", action="store_true", default=True)
    parser.add_argument("--no-save-step-clouds", dest="save_step_clouds", action="store_false")
    parser.add_argument("--attachments", action="store_true", default=False)
    parser.add_argument("--session-root", default=None)
    parser.add_argument("--no-session", action="store_true")
    parser.add_argument(
        "--object-id",
        default=None,
        help=(
            "Experiment object id (e.g. aircraft_s3, mug, chair). Recorded in "
            "m4_2_loop.json so the offline evaluator can pair runs and load the "
            "matching GT instead of assuming the aircraft."
        ),
    )
    parser.add_argument(
        "--init-pose-id",
        default=None,
        help="Initial-pose id; the replication unit for pairing runs.",
    )
    parser.add_argument(
        "--condition",
        default=None,
        help="Arm/condition label, e.g. H (harness) or D (direct VLM).",
    )
    parser.add_argument(
        "--spawn-x", type=float, default=None,
        help="Base spawn X (m). Omitted keeps the simulator default.",
    )
    parser.add_argument(
        "--spawn-y", type=float, default=None,
        help="Base spawn Y (m). Omitted keeps the simulator default.",
    )
    parser.add_argument(
        "--spawn-yaw-deg", type=float, default=None,
        help="Base spawn yaw (deg). Omitted keeps the simulator default.",
    )
    parser.add_argument("--decision-log", default=None)
    parser.add_argument("--save-map", default=None)
    parser.add_argument("--candidate-limit", type=int, default=72)
    parser.add_argument("--pool-share", type=float, default=None)
    # Discovery (never-observed surface revealed for the first time) vs completion
    # (already-known frontier voxels reaching their direction quota).  Measured
    # 2026-11-28: on a chair the completion prediction promised a median 95
    # voxels per pick while 0 new surface voxels were discovered, because a
    # compact object is quickly found but never finished; the reported metric is
    # discovery (recall of the object's surface).  Default weights discovery 2x.
    parser.add_argument("--discovery-weight", type=float, default=2.0)
    parser.add_argument(
        "--standoff-relative-k",
        type=float,
        default=0.30,
        help=(
            "candidate standoff = clamp(k * largest observed object extent, 0.30, 0.90); "
            "0 reproduces the legacy fixed list (0.45, 0.60). k is the only shape "
            "parameter, so the same value serves a 0.3 m mug and a 1.7 m fuselage."
        ),
    )
    parser.add_argument("--max-discovery-cells", type=int, default=4096)
    parser.add_argument("--no-fuse", action="store_true")
    parser.add_argument("--max-consecutive-failures", type=int, default=None)
    parser.add_argument(
        "--validator-fallback-after",
        type=int,
        default=3,
        help=(
            "cross-step validator rejections before the loop decides locally from "
            "the calibrated pool instead of paying for another model round trip "
            "(capped by the policy-error budget; 0 disables the fallback)"
        ),
    )
    parser.add_argument("--images", dest="images", action="store_true", default=True)
    parser.add_argument("--no-images", dest="images", action="store_false")
    parser.add_argument("--tools", dest="tools", action="store_true", default=True)
    parser.add_argument("--no-tools", dest="tools", action="store_false")
    parser.add_argument("--live-cloud-dir", default=str(ROOT / "runs" / "live_cloud"))
    parser.add_argument("--no-live-cloud", action="store_true")
    parser.add_argument("--no-ui", action="store_true")
    parser.add_argument("--gui-shots", dest="gui_shots", action="store_true", default=True)
    parser.add_argument("--no-gui-shots", dest="gui_shots", action="store_false")
    parser.add_argument("--api-model", default="deepseek-flash")
    parser.add_argument("--api-base-url", default="https://api.deepseek.com")
    return parser


def _harness_config(args: argparse.Namespace) -> HarnessConfig:
    # Reuse the validated M3-2.2 enablement logic, with harness attachments off:
    # the live policy renders its own same-version images, and duplicating them
    # in the session would double the storage per step.
    from run_m3_2_2_episode import _harness_config as base_config

    args.attachments = False
    return base_config(args)


def _stop_guard_config(config: HarnessConfig) -> Any:
    from run_m3_2_2_episode import _stop_guard_config as base_guard

    return base_guard(config)


class _StatusPanel:
    """Best-effort omni.ui window; failures never stop the scan."""

    def __init__(self) -> None:
        self.window = None
        self.labels: dict[str, Any] = {}
        try:
            import omni.ui as ui

            self.window = ui.Window("M4-2 Live VLM", width=480, height=240)
            with self.window.frame:
                with ui.VStack(spacing=4):
                    for key in (
                        "step",
                        "action",
                        "candidate",
                        "map",
                        "quality",
                        "frontier",
                        "execution",
                        "vlm",
                    ):
                        self.labels[key] = ui.Label("-", height=24, style={"font_size": 16})
        except Exception as exc:  # noqa: BLE001 - UI is optional
            print(f"[m4-2] omni.ui panel unavailable: {type(exc).__name__}: {exc}", flush=True)
            self.window = None

    def update(self, values: dict[str, str]) -> None:
        for key, text in values.items():
            label = self.labels.get(key)
            if label is not None and label.text != text:
                label.text = text


def _status_texts(payload: dict, policy_name: str) -> dict[str, str]:
    snap = payload.get("snapshot") or {}
    evidence = snap.get("reconstruction_evidence") or {}
    completeness = (evidence.get("completeness") or {}).get("completeness_score") or {}
    reliability = (evidence.get("reliability") or {}).get("reliability_score") or {}
    exploration = evidence.get("exploration") or {}
    frontier = exploration.get("surface_frontier_voxels") or {}
    target = snap.get("target_map") or {}
    record = payload.get("record")
    return {
        "step": f"step {payload.get('step')} | remaining {payload.get('remaining')}",
        "action": f"action {payload.get('action')}",
        "candidate": f"candidate {payload.get('candidate_id')}",
        "map": f"map_v {payload.get('map_version')} | surface {target.get('surface_voxels')} | done {target.get('done_voxels')}",
        "quality": f"completeness {_fmt(completeness.get('value'))} | reliability {_fmt(reliability.get('value'))}",
        "frontier": f"surface frontier {_fmt(frontier.get('value'), digits=0)} voxels",
        "execution": f"execution {payload.get('execution_status')} moved={payload.get('moved')} "
        f"+{payload.get('new_surface_voxels')} surface voxels",
        "vlm": f"policy {policy_name} | guard {payload.get('guard_status')}",
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _publish_cloud(points: np.ndarray, *, payload: dict, out_dir: Path) -> None:
    """Publish one live-cloud frame; the viewer title carries the live status."""

    if points.size == 0:
        return
    try:
        from publish_live_cloud import publish_frame

        z = points[:, 2]
        lo, hi = float(np.min(z)), float(np.max(z))
        span = max(1e-6, hi - lo)
        ramp = np.clip((z - lo) / span, 0.0, 1.0)
        colors = np.stack(
            [255.0 * (1.0 - ramp), 128.0 + 127.0 * ramp, 255.0 * ramp], axis=1
        ).astype(np.uint8)
        view_id = (
            f"LIVE capture{payload.get('capture_index', '?')} [{payload.get('phase', 'SCAN')}] step{payload.get('step')} {payload.get('action')} | "
            f"map_v{payload.get('map_version')} | comp {_fmt((((payload.get('snapshot') or {}).get('reconstruction_evidence') or {}).get('completeness') or {}).get('completeness_score', {}).get('value'))} | "
            f"pts {points.shape[0]}"
        )
        publish_frame(
            out_dir,
            points,
            colors_rgb=colors,
            frame_id=int(payload.get("capture_index", payload.get("step", 0))),
            view_id=view_id,
        )
    except Exception as exc:  # noqa: BLE001 - publishing is diagnostic
        print(f"[m4-2] live cloud publish failed: {type(exc).__name__}: {exc}", flush=True)


def _capture_viewport(app: Any, path: Path, *, pump: int = 40) -> bool:
    """Capture the real Isaac GUI viewport to a PNG (works while the desktop is locked)."""

    try:
        import omni.kit.viewport.utility as viewport_utils

        viewport = viewport_utils.get_active_viewport()
        if viewport is None:
            print("[m4-2] viewport capture skipped: no active viewport", flush=True)
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(8):
            app.update()
        viewport_utils.capture_viewport_to_file(viewport, str(path))
        for _ in range(pump):
            app.update()
        ok = path.is_file() and path.stat().st_size > 0
        if not ok:
            print(f"[m4-2] viewport capture wrote no bytes: {path}", flush=True)
        return ok
    except Exception as exc:  # noqa: BLE001 - capture is evidence, not control flow
        print(f"[m4-2] viewport capture failed: {type(exc).__name__}: {exc}", flush=True)
        return False


class _LegacyLivePolicy:
    """A0 baseline: the frozen M2-B4 Local Greedy planner, wrapped in the V2 policy API.

    The planner consumes the live ``ObservationBundle`` (bound by the loop), selects a
    camera pose, and that pose is matched back to the snapshot's candidate list so the
    shared executor still drives the same motion path. When no candidate matches within
    tolerance the pose is reported honestly as an unmatched selection.
    """

    name = "legacy_greedy_live"

    def __init__(self, planner: Any, *, match_position_m: float = 0.08) -> None:
        self._planner = planner
        self._match_position_m = float(match_position_m)
        self._context: dict[str, Any] | None = None
        self._used: set[str] = set()

    def bind_live_context(self, context: dict[str, Any]) -> None:
        self._context = context

    def decide(self, snapshot: Any) -> Any:
        import numpy as np

        from agent_harness.decisions import (
            DecisionAction,
            DecisionActionSpec,
            make_decision,
        )
        from agent_harness.viewpoint_manager import ViewCandidateSet

        context = self._context or {}
        observation = context.get("observation")
        if observation is None:
            raise RuntimeError("legacy policy has no live observation bound")
        pool = context.get("pool")
        visible = set()
        views = (snapshot.get("candidate_views") if isinstance(snapshot, dict) else getattr(snapshot, "candidate_views", None))
        items = ()
        if isinstance(views, dict):
            items = views.get("candidate_list") or ()
        elif views is not None:
            items = getattr(views, "candidate_list", ()) or ()
        for item in items:
            if isinstance(item, dict):
                visible.add(str(item.get("candidate_id")))
            else:
                candidate_id = getattr(item, "candidate_id", None)
                if candidate_id:
                    visible.add(str(candidate_id))
        if not visible:
            ctx_snapshot = context.get("snapshot")
            ctx_views = getattr(ctx_snapshot, "candidate_views", None) if ctx_snapshot is not None else None
            if isinstance(ctx_views, dict):
                views = ctx_views
                items = ctx_views.get("candidate_list") or ()
                for item in items:
                    if isinstance(item, dict):
                        visible.add(str(item.get("candidate_id")))
        views = {"candidate_list": [item if isinstance(item, dict) else item.__dict__
                                    for item in items if not isinstance(item, dict)]} if items and not isinstance(views, dict) else views
        _pool_all = list(getattr(pool, "candidates", ()) or ())
        candidates = [candidate for candidate in _pool_all
                      if candidate.candidate_id in visible and getattr(candidate, "feasible", None) is True]
        if not candidates and visible:
            # The pool may hold candidates the snapshot truncated away.  Fall back to
            # the snapshot's own list so the decision never references an id the
            # validator cannot see.
            from types import SimpleNamespace

            for item in (views.get("candidate_list") or ()):
                if not isinstance(item, dict) or item.get("feasible") is not True:
                    continue
                pose = item.get("camera_pose_world_optical") or item.get("camera_pose")
                try:
                    import numpy as _np

                    matrix = _np.asarray(pose, dtype=_np.float64)
                except Exception:  # noqa: BLE001
                    continue
                candidates.append(
                    SimpleNamespace(
                        candidate_id=str(item.get("candidate_id")),
                        camera_pose_world_optical=matrix,
                        predicted_total_gain=float(item.get("predicted_total_gain") or 0.0),
                        motion_cost=float(item.get("motion_cost") or 0.0),
                    )
                )
        pose, _diag = self._planner(observation)
        if pose is None:
            return make_decision(
                decision_id="legacy_step",
                snapshot=snapshot,
                action=DecisionActionSpec(
                    kind=DecisionAction.STOP_BLOCKED,
                    blocked_reason="legacy planner returned no view",
                    failed_candidate_ids=tuple(sorted(self._used)),
                    recovery_conditions=("a new batch of checked candidates is required",),
                ),
                reason="the frozen M2-B4 local greedy planner produced no view for this observation",
                agent_name=self.name,
            )
        target = np.asarray(pose.matrix() if hasattr(pose, "matrix") else pose, dtype=np.float64)
        best = None
        best_distance = float("inf")
        unused = [candidate for candidate in candidates if candidate.candidate_id not in self._used]
        for candidate in unused:
            matrix = np.asarray(candidate.camera_pose_world_optical, dtype=np.float64)
            distance = float(np.linalg.norm(matrix[:3, 3] - target[:3, 3]))
            if distance < best_distance:
                best, best_distance = candidate, distance
        if best is not None and best_distance <= self._match_position_m:
            self._used.add(best.candidate_id)
            return make_decision(
                decision_id="legacy_step",
                snapshot=snapshot,
                action=DecisionActionSpec(
                    kind=DecisionAction.SELECT_VIEW, candidate_id=best.candidate_id
                ),
                reason=(
                    "M2-B4 local greedy planner pose matched to a checked candidate "
                    f"({best_distance * 1000:.1f} mm)"
                ),
                agent_name=self.name,
            )
        # The planner keeps proposing a view the snapshot no longer offers (usually the
        # view just used).  Stay inside the shared contract: pick the best feasible,
        # not-yet-used candidate by the planner's own greedy ratio.
        def _ratio(candidate: Any) -> tuple[float, float]:
            gain = float(getattr(candidate, "predicted_total_gain", 0.0) or 0.0)
            cost = float(getattr(candidate, "motion_cost", 0.0) or 0.0)
            return (gain / max(cost, 1e-6), gain)

        ranked = sorted(unused, key=_ratio, reverse=True)
        if not ranked and candidates:
            # Everything visible was already used once.  Revisit is still legal and
            # better than fabricating a stop; the decision records the revisit reason.
            ranked = sorted(candidates, key=_ratio, reverse=True)
        if not ranked and visible:
            from types import SimpleNamespace

            for item in (views.get("candidate_list") or ()):
                if not isinstance(item, dict) or item.get("feasible") is not True:
                    continue
                ranked.append(
                    SimpleNamespace(
                        candidate_id=str(item.get("candidate_id")),
                        predicted_total_gain=float(item.get("predicted_total_gain") or 0.0),
                        motion_cost=float(item.get("motion_cost") or 0.0),
                    )
                )
            ranked.sort(key=_ratio, reverse=True)
        if ranked:
            replacement = ranked[0]
            self._used.add(replacement.candidate_id)
            return make_decision(
                decision_id="legacy_step",
                snapshot=snapshot,
                action=DecisionActionSpec(
                    kind=DecisionAction.SELECT_VIEW, candidate_id=replacement.candidate_id
                ),
                reason=(
                    "local greedy planner view was already used or is not in this snapshot; "
                    f"greedy replacement {replacement.candidate_id} "
                    f"(gain/motion {_ratio(replacement)[0]:.1f})"
                ),
                agent_name=self.name,
            )
        if best is None or best_distance > self._match_position_m:
            return make_decision(
                decision_id="legacy_step",
                snapshot=snapshot,
                action=DecisionActionSpec(
                    kind=DecisionAction.STOP_BLOCKED,
                    blocked_reason=(
                        "legacy planner pose has no matching checked candidate "
                        f"(nearest {best_distance:.3f} m)"
                    ),
                    failed_candidate_ids=tuple(sorted(self._used)),
                    recovery_conditions=("expand candidate pool around the planned pose",),
                ),
                reason=(
                    "the local greedy planner selected a pose outside the snapshot's checked "
                    "candidate set, so the shared executor cannot drive it faithfully"
                ),
                agent_name=self.name,
            )
        return make_decision(
            decision_id="legacy_step",
            snapshot=snapshot,
            action=DecisionActionSpec(
                kind=DecisionAction.SELECT_VIEW, candidate_id=best.candidate_id
            ),
            reason=(
                "M2-B4 local greedy planner pose matched to a checked candidate "
                f"({best_distance * 1000:.1f} mm)"
            ),
            agent_name=self.name,
        )


def _policy(args: argparse.Namespace, episode_dir: Path, renderer: Any) -> tuple[Any, Any]:
    if args.policy == "deepseek":
        config = RealVLMConfig(
            model=args.api_model,
            base_url=args.api_base_url,
            thinking_level=args.thinking,
            enable_tools=bool(args.tools),
            enable_multimodal=bool(args.images),
            output_dir=str(episode_dir / "vlm"),
            name="deepseek_vlm",
        )
        policy = RealVLMPolicy(config, renderer=renderer)
        policy.name = f"deepseek_vlm[{args.thinking}]"
        return policy, None
    if args.policy in ("global_vlm", "coarse_to_fine", "generic_c2f"):
        from agent_harness.global_planner.policy import GlobalReconstructionPolicy

        config = RealVLMConfig(
            model=args.api_model,
            base_url=args.api_base_url,
            thinking_level=args.thinking,
            enable_tools=bool(args.tools),
            enable_multimodal=bool(args.images),
            output_dir=str(episode_dir / "vlm"),
            name="global_vlm",
            max_images=5,
        )
        inner = GlobalReconstructionPolicy(config, renderer=renderer)
        inner.name = f"global_vlm[{args.thinking}]"
        if args.policy == "global_vlm":
            return inner, None
        from agent_harness.coarse_to_fine_policy import CoarseToFinePolicy

        policy = CoarseToFinePolicy(inner, log=lambda message: print(message, flush=True))
        return policy, None
    if args.policy == "generic_mock":
        from agent_harness.coarse_to_fine_policy import CoarseToFinePolicy

        policy = CoarseToFinePolicy(
            MockAgentBridgePolicy(), log=lambda message: print(message, flush=True)
        )
        policy.name = "generic_mock"
        return policy, None
    if args.policy == "mock_vlm":
        return MockVLMPolicy(), None
    if args.policy == "mock_agent":
        return MockAgentBridgePolicy(), None
    if args.policy == "legacy":
        return "legacy_placeholder", None
    return GreedySnapshotPolicy(), None


def main() -> int:
    args = _build_parser().parse_args()
    if args.max_steps < 0:
        raise SystemExit("--max-steps must be >= 0 (0 = no step cap)")
    if args.policy in ("generic_c2f", "generic_mock"):
        args.generic_spatial = True
        args.region_binding = True
    if str(args.completion_gate_mode) != "off" and not args.completion_gate_config:
        raise SystemExit(
            "--completion-gate-mode "
            f"{args.completion_gate_mode} requires --completion-gate-config"
        )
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
        print(f"[m4-2] episode {episode_id} policy={args.policy} thinking={args.thinking} gui={args.gui}", flush=True)

        isaac_config = IsaacScanConfig(
            scene_usd=str(args.scene_usd) if args.scene_usd else str(DEFAULT_SCENE_USD),
            map_res_m=float(args.map_res),
            safety_filter_enabled=bool(args.safety_filter),
            save_views=False,
            # Passive M5 physical audit: same file layout in both arms.
            physics_log_path=str(episode_dir / "physics.jsonl"),
            # Only override the spawn when asked: an experiment that varies the
            # initial pose must be able to, and a run that does not must keep the
            # simulator defaults byte for byte.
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
            **(
                {}
                if args.map_bounds_lo_m is None or args.map_bounds_hi_m is None
                else {
                    "map_bounds_lo_m": tuple(float(v) for v in args.map_bounds_lo_m),
                    "map_bounds_hi_m": tuple(float(v) for v in args.map_bounds_hi_m),
                }
            ),
        )
        simulator = IsaacScanSimulator(
            app, episode_dir=episode_dir, episode_id=episode_id, config=isaac_config
        )
        wrapped = wrap_if_enabled(
            simulator,
            harness_config,
            episode_id=episode_id,
            run_id=run_id,
            anchor_episode_dir=str(episode_dir),
        )
        if not isinstance(wrapped, InstrumentedSimulator):
            raise SystemExit("the M4-2 loop requires the M3-1 harness to be enabled")

        provider_kwargs: dict[str, object] = {"max_candidates": int(args.candidate_limit)}
        if args.pool_share is not None:
            provider_kwargs["pool_share"] = float(args.pool_share)
            # Legacy pool defaults off; an explicit share is an explicit
            # request for that arm (reproduces the pre-fix CLI).
            provider_kwargs["use_legacy_view_pool"] = True
        if args.discovery_weight is not None:
            provider_kwargs["discovery_weight"] = float(args.discovery_weight)
        if args.max_discovery_cells is not None:
            provider_kwargs["max_discovery_cells"] = int(args.max_discovery_cells)
        provider_kwargs["standoff_relative_k"] = float(args.standoff_relative_k)
        provider = GlobalCandidateProvider(CandidateGenerationConfig(**provider_kwargs))
        manager = GlobalViewpointManager(provider, limit=int(args.candidate_limit))

        planner = IsaacPosePlanner(wrapped)
        backend = IsaacMotionBackend(
            wrapped,
            planner=planner,
            execution_config=HonestExecutionConfig(
                max_attitude_drift_deg=float(args.max_attitude_drift_deg),
                max_yaw_drift_deg=float(args.max_yaw_drift_deg),
            ),
        )
        guard = StopGuard(_stop_guard_config(harness_config))
        log_dir = Path(args.decision_log) if args.decision_log else episode_dir / "decisions"
        executor = DecisionExecutor(backend, trace=None, decision_log_dir=log_dir, stop_guard=guard)

        renderer = AttachmentRenderer(episode_dir / "live_attachments")
        policy, fallback = _policy(args, episode_dir, renderer)
        if policy == "legacy_placeholder":
            legacy_planner = base._make_local_planner(wrapped, log=print)
            policy = _LegacyLivePolicy(legacy_planner)

        session = None
        if harness_config.session_enabled:
            session = ScanSession(
                resolve_session_root(
                    episode_dir, args.session_root, harness_config.session_root
                ),
                episode_id=episode_id,
                run_id=run_id,
            )

        world_limits = harness_config.world_limits
        snapshot_limits = harness_config.snapshot_limits

        def world_factory(sim: Any) -> WorldModel:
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
            attachments_enabled=False,
            attachment_renderer=None,
        )

        panel = None if args.no_ui or not args.gui else _StatusPanel()
        overlay = None
        if args.gui:
            try:
                from visualization.live_scan_overlay import IsaacLiveCloud

                import omni.usd

                overlay = IsaacLiveCloud(omni.usd.get_context().get_stage())
                print("[m4-2] Isaac-native live cloud enabled (/World/LiveScan)", flush=True)
            except Exception as exc:  # noqa: BLE001 - overlay is evidence, not control
                print(f"[m4-2] Isaac-native live cloud unavailable: {type(exc).__name__}: {exc}", flush=True)
        live_cloud_dir = Path(args.live_cloud_dir)
        step_log: list[dict[str, Any]] = []
        episode_started = time.time()
        status_path = episode_dir / "live_status.json"

        def on_step(payload: dict) -> None:
            payload = dict(payload)
            payload.setdefault("phase", str(getattr(policy, "stage", "SCAN_STEP")))
            payload["capture_index"] = int(wrapped.harness.valid_observation_count)
            values = _status_texts(payload, getattr(policy, "name", args.policy))
            record = payload.get("record")
            snapshot = payload.get("snapshot") or {}
            evidence = snapshot.get("reconstruction_evidence") or {}
            status = {
                "episode_id": episode_id,
                "phase": payload.get("phase", "SCAN_STEP"),
                "capture_index": payload["capture_index"],
                "step": int(payload.get("step", 0)),
                "action": payload.get("action"),
                "candidate_id": payload.get("candidate_id"),
                "execution_status": payload.get("execution_status"),
                "moved": bool(payload.get("moved")),
                "map_version": int(payload.get("map_version", 0)),
                "new_surface_voxels": int(payload.get("new_surface_voxels") or 0),
                # Discovery prediction/realisation and the two M5 mechanisms that
                # use them.  These live on the StepRecord, not on the payload's
                # top level, so read the record (the authoritative object).
                "predicted_new_surface_voxels": getattr(record, "predicted_new_surface_voxels", None),
                "predicted_surface_gain": getattr(record, "predicted_surface_gain", None),
                "prediction_error": getattr(record, "prediction_error", None),
                "calibration_factor": getattr(record, "calibration_factor", None),
                "source_calibration_factor": getattr(record, "source_calibration_factor", None),
                "source_calibration_demoted": getattr(record, "source_calibration_demoted", None),
                "fallback_used": bool(getattr(record, "fallback_used", False)),
                "fallback_reason": getattr(record, "fallback_reason", None),
                "guard_status": payload.get("guard_status"),
                "remaining": int(payload.get("remaining", 0)),
                "completeness": _value_of(evidence.get("completeness", {}), "completeness_score"),
                "reliability": _value_of(evidence.get("reliability", {}), "reliability_score"),
                "surface_frontier_voxels": _value_of(evidence.get("exploration", {}), "surface_frontier_voxels"),
                "policy": getattr(policy, "name", args.policy),
                "thinking_level": args.thinking,
                "elapsed_s": round(time.time() - episode_started, 3),
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            step_log.append(status)
            status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
            if panel is not None:
                panel.update(values)
            points = wrapped.harness.belief.target_map.surface_points()
            cloud_stem = "initial" if payload.get("phase") == "INITIAL_CAPTURE" else f"step_{int(payload.get('step', 0)):03d}"
            if args.save_step_clouds:
                clouds_dir = episode_dir / "clouds"
                clouds_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    clouds_dir / f"{cloud_stem}.npz",
                    points=np.asarray(points, dtype=np.float64),
                    map_version=np.asarray([payload.get("map_version", 0)], dtype=np.int64),
                )
            if overlay is not None:
                try:
                    overlay.update(points)
                    for _ in range(3):
                        app.update()
                    status["isaac_cloud_points"] = overlay.last_count
                except Exception as exc:  # noqa: BLE001
                    status["isaac_cloud_error"] = f"{type(exc).__name__}: {exc}"
            if not args.no_live_cloud:
                _publish_cloud(np.asarray(points, dtype=np.float64), payload=payload, out_dir=live_cloud_dir)
            if args.gui and args.gui_shots:
                shot = episode_dir / "gui_shots" / f"{cloud_stem}.png"
                status["gui_shot"] = (
                    str(shot.relative_to(episode_dir)) if _capture_viewport(app, shot) else None
                )
            print("[m4-2-status] " + json.dumps(status, ensure_ascii=False), flush=True)

        def on_initial_observation(observation: Any, harness: Any) -> None:
            target = harness.belief.target_map
            on_step({
                "phase": "INITIAL_CAPTURE", "step": -1, "action": "INITIAL_CAPTURE",
                "candidate_id": None, "moved": False,
                "execution_status": "OK" if observation.sensor.observation_valid else "INVALID_OBSERVATION",
                "map_version": int(harness.map_version),
                "new_surface_voxels": int(target.n_surface),
                "remaining": -1 if int(args.max_steps) == 0 else int(args.max_steps),
                "snapshot": {"target_map": {
                    "surface_voxels": int(target.n_surface), "done_voxels": int(target.n_done),
                }},
            })

        completion_gate = (
            load_completion_gate(args.completion_gate_config)
            if args.completion_gate_config
            else None
        )
        loop = AgentScanLoopV2(
            wrapped,
            policy=policy,
            viewpoint_manager=manager,
            executor=executor,
            stop_guard=guard,
            completion_gate=completion_gate,
            completion_v2_config=(
                (
                    load_completion_gate_v2(args.completion_v2_config)
                    if args.completion_v2_config
                    else CompletionGateV2Config(
                        stable_rounds=int(args.completion_v2_stable_rounds)
                    )
                )
                if str(args.completion_v2_mode) != "off"
                else None
            ),
            world_model=world_factory,
            snapshot_builder=snapshot_builder,
            session=session,
            validator_factory=DecisionValidator,
            fallback_policy=fallback,
            renderer=None,
            config=LoopConfigV2(
                max_steps=int(args.max_steps),
                validator_fallback_after=int(args.validator_fallback_after),
                stop_guard_mode=str(harness_config.stop_guard_mode),
                completion_gate_mode=str(args.completion_gate_mode),
                coarse_completion_mode=str(args.coarse_completion_mode),
                completion_v2_mode=str(args.completion_v2_mode),
                completion_v2_stable_rounds=int(args.completion_v2_stable_rounds),
                wall_clock_budget_s=args.wall_clock_budget_s,
                max_api_calls=int(args.max_api_calls),
                region_binding_enabled=bool(args.region_binding)
                or args.policy in ("coarse_to_fine", "generic_c2f")
                or bool(args.generic_spatial),
                generic_spatial_enabled=bool(args.generic_spatial),
                generic_cell_m=float(args.generic_cell_m),
                generic_max_cells_per_axis=int(args.generic_max_cells),
                generic_direction_count=int(args.generic_direction_count),
                fuse_after_execution=not args.no_fuse,
                continue_on_denied_stop=(
                    args.policy in ("deepseek", "global_vlm", "coarse_to_fine", "generic_c2f")
                ),
                **((
                    {"max_consecutive_failures": int(args.max_consecutive_failures)}
                ) if args.max_consecutive_failures is not None else {}),
            ),
            on_step=on_step,
            on_initial_observation=on_initial_observation,
        )
        result = loop.run(
            f"scan {_TARGET_PHRASES.get(args.object_id, 'the target object')} "
            f"with {getattr(policy, 'name', args.policy)}"
        )
        # The H loop never calls ``evaluate()``; finalize the passive physical
        # audit here.  Idempotent, and a failure must not lose the episode.
        try:
            simulator.finalize_physics_audit()
        except Exception as exc:  # pragma: no cover - monitoring must not block
            print(f"[m4-2] physics summary skipped: {type(exc).__name__}: {exc}", flush=True)
        harness = wrapped.harness
        terminal_status = dict(step_log[-1] if step_log else {"episode_id": episode_id})
        terminal_status.update(phase="TERMINATED", termination=result.termination,
                               action=result.termination.get("code"),
                               decision_steps=len(result.steps), map_version=int(harness.map_version),
                               capture_index=int(harness.valid_observation_count))
        status_path.write_text(json.dumps(terminal_status, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.no_live_cloud:
            _publish_cloud(np.asarray(harness.belief.target_map.surface_points()), payload={
                "phase": "TERMINATED", "step": len(result.steps), "action": result.termination.get("code"),
                "map_version": int(harness.map_version),
                "capture_index": int(harness.valid_observation_count),
            }, out_dir=live_cloud_dir)

        report = {
            "schema_version": "m4-2.live-run.1",
            "episode_id": episode_id,
            "episode_dir": str(episode_dir),
            "policy": getattr(policy, "name", args.policy),
            "thinking_level": args.thinking,
            "thinking_request": THINKING_LEVELS[args.thinking]["thinking"],
            "max_steps": int(args.max_steps),
            "steps_run": len(result.steps),
            "termination": result.termination,
            "map_summary": harness.map_summary().as_dict(),
            "harness_config": _runtime_harness_config(harness_config, policy, fallback),
            "plugins": describe_harness(harness_config),
            "loop": result.as_dict(),
            "session_dir": result.session_dir,
            "step_log": step_log,
            "live_cloud_dir": str(live_cloud_dir),
            "gui": bool(args.gui),
            "tools_enabled": bool(args.tools),
            "images_enabled": bool(args.images),
            "completion_gate": {
                "enabled": completion_gate is not None,
                "mode": str(args.completion_gate_mode),
                "config": (
                    completion_gate.config.as_dict()
                    if completion_gate is not None
                    else None
                ),
                "reports": list(result.completion_reports),
            },
            "coarse_completion_gate": {
                "mode": str(args.coarse_completion_mode),
                "reports": list(result.coarse_completion_reports),
            },
            "completion_v2_gate": {
                "mode": str(args.completion_v2_mode),
                "stable_rounds": int(args.completion_v2_stable_rounds),
                "reports": list(result.completion_v2_reports),
            },
        }
        api_policy = getattr(policy, "inner", policy)
        if isinstance(api_policy, RealVLMPolicy):
            report["vlm"] = {
                "calls": int(api_policy.call_count),
                "api_key_source": api_policy.api_key_source,
                "model": api_policy.config.model,
                "thinking_level": api_policy.config.thinking_level,
                "audit_dir": str(episode_dir / "vlm"),
                "last_record": api_policy.last_record,
            }
        if hasattr(policy, "stage"):
            report["scan_stage"] = str(policy.stage)
            report["coarse_decisions"] = int(getattr(policy, "_coarse_decisions", 0))
        report["config_path"] = str(Path(args.config).resolve())
        provenance = completion_v2_provenance(
            args.completion_v2_config,
            stable_rounds=int(args.completion_v2_stable_rounds),
            mode=str(args.completion_v2_mode),
        )
        report.update(provenance)
        session_dir_abs = None
        if session is not None:
            try:
                session_dir_abs = str(session.session_dir())
            except Exception as exc:  # noqa: BLE001 - artifacts are evidence only
                _log(f"session_dir unavailable for artifacts: {type(exc).__name__}: {exc}")
        report["artifacts"] = artifacts_manifest(episode_dir, session_dir_abs)
        # Experiment provenance (object / initial pose / arm).  The offline
        # evaluator refuses to guess these: it pairs strictly by
        # ``<object_id>:<init_pose_id>:<condition>`` and hard-errors on an
        # unknown object, so the producer side has to record them here.
        report["object_id"] = args.object_id
        report["init_pose_id"] = args.init_pose_id
        report["condition"] = args.condition
        report["pair_id"] = (
            f"{args.object_id}:{args.init_pose_id}:{args.condition}"
            if args.object_id and args.init_pose_id and args.condition
            else None
        )
        (episode_dir / "m4_2_loop.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        if args.save_map:
            points = harness.belief.target_map.surface_points()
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
        registry_model = (
            api_policy.config.model if isinstance(api_policy, RealVLMPolicy) else None
        )
        registry_api_calls = (
            int(api_policy.call_count) if isinstance(api_policy, RealVLMPolicy) else None
        )
        completion_sha = provenance.get("completion_v2_config_sha256")
        append_run_registry(
            RUN_REGISTRY_PATH,
            registry_row(
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                label=args.label,
                episode_id=episode_id,
                episode_dir=str(Path(episode_dir).resolve()),
                session_dir=session_dir_abs,
                policy=getattr(policy, "name", args.policy),
                object_id=getattr(args, "object_id", None),
                init_pose_id=getattr(args, "init_pose_id", None),
                condition=getattr(args, "condition", None),
                pair_id=(
                    f"{args.object_id}:{args.init_pose_id}:{args.condition}"
                    if getattr(args, "object_id", None)
                    and getattr(args, "init_pose_id", None)
                    and getattr(args, "condition", None)
                    else None
                ),
                model=registry_model,
                thinking_level=args.thinking,
                max_steps=int(args.max_steps),
                steps_run=len(result.steps),
                termination=result.termination.get("code"),
                protocol_status=provenance.get("protocol_status"),
                completion_v2_config_sha256=(
                    None if completion_sha in (None, "unavailable") else completion_sha
                ),
                code_manifest_hash=code_manifest_hash(
                    provenance.get("code_manifest") or {}
                ),
                api_calls=registry_api_calls,
                wall_s=round(time.time() - episode_started, 3),
                harness_config_path=str(Path(args.config).resolve()),
            ),
        )
        print("M4_2_RESULT " + json.dumps(report, default=str), flush=True)
        if args.gui and args.hold_seconds > 0:
            time.sleep(float(args.hold_seconds))
        return 0
    except BaseException:  # noqa: BLE001 - surface the real error to disk
        import traceback

        detail = traceback.format_exc()
        try:
            (episode_root / "m4_2_error.txt").write_text(detail, encoding="utf-8")
        except Exception:
            pass
        print("M4_2_ERROR " + detail, flush=True)
        raise
    finally:
        app.close()


def _value_of(segment: Any, name: str) -> Any:
    if not isinstance(segment, dict):
        return None
    metric = segment.get(name)
    if isinstance(metric, dict):
        return metric.get("value")
    return metric


if __name__ == "__main__":
    raise SystemExit(main())


