"""M2-A.2: interactive Isaac Sim GUI scanner for the independent S=3 aircraft.

This entry point adds a non-blocking state machine and an ``omni.ui`` control
panel on top of the verified headless pipeline in
``scripts/run_s3_robot_scan.py``.  Nothing in that script, the S=3 assets or the
canonical runs is touched: this scanner always writes a fresh
``runs/m2a2_gui_<timestamp>/`` directory with ``S3_scan_result_gui.usd`` and
``sequence_gui.json``.

One frame is ``app.update()`` plus one state-machine tick.  The arm is driven by
linear joint-target interpolation (never a camera or joint teleport), pause
stops issuing new targets, stop holds the current joint positions, and reset
removes the visualisation prims and the machine state.

Per viewpoint the runner reads the actual joint angles, refreshes the camera,
computes the FK camera pose, captures RGB-D, and rebuilds the same 13 files the
headless runner writes.  ``GENERATING_LOCAL_CLOUD`` and
``TRANSFORMING_TO_WORLD`` are the two public halves of
``rgbd_recon.geometry.reconstruct_frame`` (unprojection, then FK transform), so
the state names describe real work and the unprojection math is unchanged.

Scope limits (identical to M2-A): no ICP / SLAM / NBV / mobile base, no camera
intrinsics or unprojection changes, and the base repositioning between
viewpoints is a fixture swap — not a planned base motion.

Usage::

    # interactive GUI (opens Isaac Sim, panel starts in IDLE)
    python scripts/run_s3_scan_gui.py --gui

    # headless smoke test of the whole state machine (no window needed)
    python scripts/run_s3_scan_gui.py --headless --limit-views 1
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

from rgbd_recon.scan import ScanState, ScanStateMachine  # noqa: E402

S3_USD = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3.usd"
S3_GT = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"

#: Same depth gate as the headless M2-A.2 run (ground plane / far background).
MIN_DEPTH_M = 0.25
#: Same fusion voxel as the headless run (no ICP: concatenation + voxel pass).
VOXEL_SIZE_M = 0.0015
LOCAL_CLOUD = "LocalPointCloud"
FUSED_CLOUD = "FusedPointCloud"
S3_BOUNDS_MIN = np.asarray([-0.87, -0.145, 0.003], dtype=np.float64)
S3_BOUNDS_MAX = np.asarray([0.87, 0.145, 0.27], dtype=np.float64)


def _aircraft_only(points: np.ndarray, colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop ground/robot returns for the display prims (raw PLY is untouched)."""
    mask = np.all((points >= S3_BOUNDS_MIN) & (points <= S3_BOUNDS_MAX), axis=1)
    return points[mask], colors[mask]


def _depth_colors(depth: np.ndarray) -> np.ndarray:
    """Turbo colour map over the valid depth range (display only)."""
    from matplotlib import colormaps

    valid = np.isfinite(depth) & (depth > MIN_DEPTH_M)
    z = depth[valid].astype(np.float64)
    lo, hi = np.percentile(z, [1.0, 99.0])
    span = max(float(hi - lo), 1e-6)
    rgba = colormaps["turbo"](np.clip((z - lo) / span, 0.0, 1.0))
    return (rgba[:, :3] * 255.0).astype(np.uint8)


def _normal_colors(
    depth: np.ndarray,
    points_camera: np.ndarray,
    intrinsics,
    world_from_camera,
) -> np.ndarray:
    """Approximate normal shading from the depth gradient (display only)."""
    valid = np.isfinite(depth) & (depth > MIN_DEPTH_M)
    z = np.where(valid, depth, 0.0).astype(np.float64)
    dzdu = np.gradient(z, axis=1)
    dzdv = np.gradient(z, axis=0)
    u, v = np.meshgrid(np.arange(depth.shape[1]), np.arange(depth.shape[0]))
    u = u.astype(np.float64)
    v = v.astype(np.float64)
    fx, fy = float(intrinsics.fx), float(intrinsics.fy)
    cx, cy = float(intrinsics.cx), float(intrinsics.cy)
    pu = np.stack(
        [z / fx + (u - cx) / fx * dzdu, (v - cy) / fy * dzdu, dzdu], axis=-1
    )
    pv = np.stack(
        [(u - cx) / fx * dzdv, z / fy + (v - cy) / fy * dzdv, dzdv], axis=-1
    )
    n = np.cross(pu, pv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(norm, 1e-9)
    n = n[valid]
    n = n * np.where(np.sum(n * points_camera, axis=1, keepdims=True) > 0.0, -1.0, 1.0)
    n_world = n @ np.asarray(world_from_camera.rotation, dtype=np.float64).T
    rgb = ((np.clip(n_world, -1.0, 1.0) * 0.5 + 0.5) * 255.0).astype(np.uint8)
    return rgb
VISUALIZATION_ROOT = "/World/Visualization"
MAX_DISPLAY_POINTS = 300000
JOINT_ERROR_LIMIT_RAD = 0.03
POSE_TRANSLATION_LIMIT_M = 0.005
POSE_ROTATION_LIMIT_DEG = 0.5

REQUIRED_VIEW_FILES = (
    "RGB.png",
    "Depth.npy",
    "Depth.png",
    "intrinsics.json",
    "joint_states.json",
    "commanded_joint_positions.json",
    "fk_camera_pose.json",
    "gt_camera_pose.json",
    "camera_pose_error.json",
    "pointcloud_camera.ply",
    "pointcloud_world_fk.ply",
    "pointcloud_world_gt.ply",
    "metadata.json",
)


@dataclass(frozen=True)
class GuiView:
    """One hard-coded viewpoint; values match ``scripts/run_s3_robot_scan.py``."""

    name: str
    eye_world_m: tuple[float, float, float]
    target_world_m: tuple[float, float, float]
    up_world_m: tuple[float, float, float]
    base_world_m: tuple[float, float, float]


VIEWS = (
    GuiView("left", (0.0, -1.25, 0.55), (0.0, 0.0, 0.13), (0.0, 0.0, 1.0), (0.0, -1.65, 0.0)),
    GuiView("top", (0.0, 0.0, 1.00), (0.0, 0.0, 0.13), (0.0, 1.0, 0.0), (0.0, -0.70, 0.0)),
    GuiView("right", (0.0, 1.25, 0.55), (0.0, 0.0, 0.13), (0.0, 0.0, 1.0), (0.0, 1.65, 0.0)),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--label", default="m2a2_gui")
    parser.add_argument("--headless", action="store_true", help="no window; auto-start and exit when the scan ends")
    parser.add_argument("--gui", action="store_true", help="force the interactive window")
    parser.add_argument(
        "--color-mode",
        choices=("rgb", "depth", "normal"),
        default="rgb",
        help="point-cloud display colouring (display only)",
    )
    parser.add_argument("--autorun", action="store_true", help="start scanning without pressing Start")
    parser.add_argument("--exit-on-finish", action="store_true", help="close after the scan reaches a terminal state")
    parser.add_argument("--limit-views", type=int, default=len(VIEWS))
    parser.add_argument("--steps", type=int, default=300, help="joint-target interpolation steps per viewpoint")
    parser.add_argument("--capture-updates", type=int, default=120)
    parser.add_argument("--stability-error-rad", type=float, default=JOINT_ERROR_LIMIT_RAD)
    parser.add_argument("--stability-frames", type=int, default=8)
    parser.add_argument("--stability-timeout-ticks", type=int, default=400)
    return parser.parse_args()


def view_id_for(index: int, view: GuiView) -> str:
    """Same identifier scheme as the headless runner (``view_000_left``)."""
    return f"view_{index:03d}_{view.name}"


def _pose_error(a, b) -> dict:
    """Translation (m) and rotation (°) between two ``Transform`` objects."""
    dt = np.asarray(a.translation) - np.asarray(b.translation)
    r = a.rotation @ b.rotation.T
    trace = float(np.trace(r))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return {
        "translation_m": float(np.linalg.norm(dt)),
        "translation_vector_m": dt.tolist(),
        "rotation_deg": float(np.degrees(np.arccos(cos_theta))),
    }


def _setup_demo_camera(stage, eye, target) -> None:
    """Frame robot + aircraft in the GUI viewport (never used for reconstruction)."""
    _setup_camera(stage, "/World/DemoCamera", eye, target)


def _setup_camera(stage, path: str, eye, target) -> None:
    """Author a perspective camera for a GUI-only viewport."""
    from pxr import Gf, UsdGeom

    from rgbd_recon.transforms import look_at_rotation, quaternion_wxyz_from_matrix

    camera = UsdGeom.Camera.Define(stage, path)
    xform = UsdGeom.Xformable(camera)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, eye)))
    quat = quaternion_wxyz_from_matrix(look_at_rotation(eye, target))
    w, x, y, z = (float(value) for value in quat)
    xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    camera.GetFocalLengthAttr().Set(35.0)
    camera.GetHorizontalApertureAttr().Set(36.0)
    camera.GetVerticalApertureAttr().Set(20.25)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))


class ScanGuiController:
    """Drives the robot and the file output for every state-machine phase.

    ``tick()`` is called once per ``app.update()`` and never loops on its own,
    so the window keeps repainting while the arm moves.  Two calls inside a
    tick are bounded blocking calls inherited from the verified pipeline:
    ``capture_frame`` (waits for a ready RGB-D payload, ≤ ``--capture-updates``
    updates) and the per-view PLY/JSON writes.
    """

    def __init__(self, *, app, robot, visualizer, stage, args, total_views: int) -> None:
        self.app = app
        self.robot = robot
        self.visualizer = visualizer
        self.stage = stage
        self.args = args
        self.sm = ScanStateMachine(total_views)

        self.plans: list[tuple[GuiView, object, object]] = []
        self.run_dir: Path | None = None
        self.views_dir: Path | None = None
        self.records: list[dict] = []
        self.checks: dict[str, bool] = {}
        self.fk_sets: list[np.ndarray] = []
        self.fk_colors: list[np.ndarray] = []
        self.fk_depth_colors: list[np.ndarray] = []
        self.fk_normal_colors: list[np.ndarray] = []
        self.gt_sets: list[np.ndarray] = []
        self.gt_colors: list[np.ndarray] = []
        self._local_points: np.ndarray | None = None
        self._local_colors: np.ndarray | None = None
        self._local_depth_colors: np.ndarray | None = None
        self._local_normal_colors: np.ndarray | None = None
        self._display_mode = "rgb"
        self.fused_stats: dict | None = None
        self.export_path: Path | None = None

        self._pending: dict | None = None
        self._move: dict | None = None
        self._target_q: np.ndarray | None = None
        self._stable_frames = 0
        self._stability_ticks = 0
        self._mesh_visible = True
        self._started_at = time.time()
        self._push_telemetry()

    # ------------------------------------------------------------------ properties

    @property
    def finished(self) -> bool:
        return self.sm.is_terminal

    def snapshot(self) -> dict:
        snap = self.sm.snapshot()
        snap["run_dir"] = None if self.run_dir is None else str(self.run_dir)
        snap["checks_passed"] = sum(1 for ok in self.checks.values() if ok)
        snap["checks_total"] = len(self.checks)
        snap["checks_ok"] = all(self.checks.values()) if self.checks else None
        return snap

    # ------------------------------------------------------------------ operator controls

    def start(self) -> bool:
        if not self.sm.can_start:
            return False
        self._clear_session()
        self._started_at = time.time()
        started = self.sm.start()
        print(f"START state={self.sm.state.value}", flush=True)
        return started

    def pause(self) -> bool:
        paused = self.sm.pause()
        if paused:
            # Freeze the arm where it actually is: no further interpolation step
            # is commanded and the residual tracking error is not allowed to
            # carry the arm on towards the viewpoint.
            self._hold()
            print(f"PAUSE {self.sm.view_id or '-'} progress={self.sm.progress:.3f}", flush=True)
        return paused

    def resume(self) -> bool:
        resumed = self.sm.resume()
        if resumed:
            print(f"RESUME state={self.sm.state.value}", flush=True)
        return resumed

    def stop(self) -> bool:
        """Hold the arm where it is, then write the partial artifacts once."""
        stopped = self.sm.stop()
        if not stopped:
            return False
        self._hold()
        self._move = None
        self._pending = None
        print(f"STOP completed_views={self.sm.completed_views}", flush=True)
        if self.run_dir is not None and self.records:
            try:
                self._export_usd()
            except Exception:  # keep the operator's stop working even if export fails
                traceback.print_exc()
                self.checks["usd_result_export"] = False
            self._write_sequence(completed=False, stopped=True)
            self._show_points_only()
        return True

    def reset(self) -> bool:
        """Clear clouds, prims, records and machine state; leaves IDLE behind."""
        if self.sm.can_stop:
            self.sm.stop(note="reset")
        self._hold()
        self._clear_session()
        self.set_display_mode("rgb")
        if not self._mesh_visible:
            self.toggle_mesh()
        self.sm.reset()
        self._push_telemetry()
        print("RESET state=IDLE", flush=True)
        return True

    def set_display_mode(self, mode: str) -> None:
        """Switch the live display between source RGB, depth turbo, and normals."""
        if mode not in {"rgb", "depth", "normal"}:
            raise ValueError(f"unsupported display mode: {mode}")
        self._display_mode = mode
        self._refresh_display_clouds()
        print(f"DISPLAY_MODE {mode}", flush=True)

    def _refresh_display_clouds(self) -> None:
        """Re-author the two display prims from the stored per-view colour sets."""
        if not self.fk_sets or self._local_points is None:
            return
        from visualization import PointCloudArrays

        if self._display_mode == "rgb":
            local_colors = self._local_colors
            fused_colors = self.fk_colors
        elif self._display_mode == "depth":
            local_colors = self._local_depth_colors
            fused_colors = self.fk_depth_colors
        else:
            local_colors = self._local_normal_colors
            fused_colors = self.fk_normal_colors
        if local_colors is None:
            return

        local_points, local_colors = _aircraft_only(self._local_points, local_colors)
        if local_points.shape[0] > 0:
            self.visualizer.update(LOCAL_CLOUD, PointCloudArrays(local_points, local_colors), width_m=0.006)

        display_points = np.concatenate(self.fk_sets, axis=0)
        display_colors = np.concatenate(fused_colors, axis=0)
        display_points, display_colors = _aircraft_only(display_points, display_colors)
        if display_points.shape[0] > MAX_DISPLAY_POINTS:
            stride = max(1, display_points.shape[0] // MAX_DISPLAY_POINTS)
            display_points = display_points[::stride]
            display_colors = display_colors[::stride]
        self.visualizer.update(FUSED_CLOUD, PointCloudArrays(display_points, display_colors), width_m=0.006)
        self._set_mesh_visible(False)

    def toggle_mesh(self) -> bool:
        """Show/hide the source aircraft mesh so the points are visible."""
        return self._set_mesh_visible(not self._mesh_visible)

    def _set_mesh_visible(self, visible: bool) -> bool:
        from pxr import UsdGeom

        prim = self.stage.GetPrimAtPath("/World/Aircraft")
        if not prim:
            return False
        imageable = UsdGeom.Imageable(prim)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()
        self._mesh_visible = bool(visible)
        print(f"MESH visible={self._mesh_visible}", flush=True)
        return self._mesh_visible

    def _show_points_only(self) -> None:
        """After a successful GUI scan, hide the coincident mesh (points remain)."""
        if self.args.headless:
            return
        from pxr import UsdGeom

        prim = self.stage.GetPrimAtPath("/World/Aircraft")
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible()
            self._mesh_visible = False

    # ------------------------------------------------------------------ frame tick

    def tick(self) -> None:
        state = self.sm.state
        try:
            if state is ScanState.INITIALIZING:
                self._tick_plan()
            elif state in (ScanState.MOVING_TO_VIEWPOINT, ScanState.MOVING_TO_NEXT_VIEWPOINT):
                self._tick_move()
            elif state is ScanState.WAITING_FOR_STABILITY:
                self._tick_stability()
            elif state is ScanState.CAPTURING_RGBD:
                self._tick_capture()
            elif state is ScanState.GENERATING_LOCAL_CLOUD:
                self._tick_local_cloud()
            elif state is ScanState.TRANSFORMING_TO_WORLD:
                self._tick_world_cloud()
            elif state is ScanState.UPDATING_POINTCLOUD:
                self._tick_update_pointcloud()
            elif state is ScanState.FINALIZING:
                self._tick_finalize()
        except Exception as exc:  # a GUI must survive; the scan must not pretend to continue
            traceback.print_exc()
            self._hold()
            self.sm.fail(f"{type(exc).__name__}: {exc}")
            print(f"ERROR {type(exc).__name__}: {exc}", flush=True)

    # ------------------------------------------------------------------ phases

    def _tick_plan(self) -> None:
        from rgbd_recon.robot.camera_mount import camera_optical_from_look_at, tool_target_from_camera_target
        from rgbd_recon.robot.ik import solve_ik

        if self.run_dir is None:
            from rgbd_recon.io import create_run_dir

            self.run_dir = create_run_dir(self.args.runs_root, label=self.args.label)
            self.views_dir = self.run_dir / "views"
            self.views_dir.mkdir(parents=True, exist_ok=False)
            print(f"RUN_DIR {self.run_dir}", flush=True)

        index = len(self.plans)
        if index >= self.sm.total_views:
            self.sm.set_detail(f"planned {len(self.plans)} viewpoints")
            self.sm.planning_done()
            print("PLANNING_DONE", flush=True)
            return

        view = VIEWS[index]
        self.robot.set_base_pose(view.base_world_m)
        self.app.update()
        q_initial = self.robot.read_joint_positions()
        camera_target = camera_optical_from_look_at(view.eye_world_m, view.target_world_m, up_world=view.up_world_m)
        tool_target = tool_target_from_camera_target(
            camera_target,
            world_from_base=self.robot.base_from_world,
            translation_m=self.robot.config.camera_mount_translation_m,
        )
        ik = solve_ik(self.robot.chain, tool_target, initial_q=q_initial, seed=0)
        if not ik.ok:
            self.sm.fail(
                f"{view.name}: IK failed (pos={ik.position_error_m:.6f} m, "
                f"rot={ik.rotation_error_deg:.4f} deg)"
            )
            return
        self.plans.append((view, tool_target, ik))
        self.sm.set_detail(f"planned {len(self.plans)}/{self.sm.total_views} viewpoints")
        print(
            f"IK_OK {view.name} pos_err={ik.position_error_m:.6f} rot_err_deg={ik.rotation_error_deg:.5f}",
            flush=True,
        )

    def _begin_move(self, index: int) -> None:
        view, _, ik = self.plans[index]
        # The base is a fixture: each viewpoint uses the base pose recorded in
        # the headless plan.  Joint targets are then interpolated from wherever
        # the arm actually is, so the arm never jumps in joint space.
        self.robot.set_base_pose(view.base_world_m)
        self.app.update()
        q_start = self.robot.read_joint_positions()
        self._target_q = np.asarray(ik.q, dtype=np.float64).copy()
        self._move = {
            "index": index,
            "q_start": q_start,
            "q_target": self._target_q.copy(),
            "step": 0,
            "steps": max(1, int(self.args.steps)),
        }
        self.sm.set_view(index, view_id_for(index, view))
        self.sm.set_motion_progress(0.0)
        print(f"MOVE {self.sm.view_id} base={view.base_world_m}", flush=True)

    def _tick_move(self) -> None:
        index = self.sm.view_index
        if self._move is None or self._move["index"] != index:
            self._begin_move(index)
            return
        move = self._move
        if move["step"] < move["steps"]:
            move["step"] += 1
            alpha = move["step"] / move["steps"]
            self.robot.set_joint_targets(move["q_start"] + (move["q_target"] - move["q_start"]) * alpha)
            self.sm.set_motion_progress(alpha)
            self._push_telemetry()
            return
        self._move = None
        self._stable_frames = 0
        self._stability_ticks = 0
        self.sm.settled()

    def _tick_stability(self) -> None:
        q = self.robot.read_joint_positions()
        error = float(np.max(np.abs(q - self._target_q)))
        self._push_telemetry()
        self._stability_ticks += 1
        if error <= self.args.stability_error_rad:
            self._stable_frames += 1
            if self._stable_frames >= self.args.stability_frames:
                self.sm.stable()
            return
        self._stable_frames = 0
        if self._stability_ticks >= self.args.stability_timeout_ticks:
            self.sm.fail(
                f"{self.sm.view_id}: arm did not settle within {self.args.stability_timeout_ticks} updates "
                f"(max joint error {error:.4f} rad > {self.args.stability_error_rad})"
            )

    def _tick_capture(self) -> None:
        from rgbd_recon.sim.capture import capture_frame

        view_id = self.sm.view_id
        q_actual = self.robot.read_joint_positions()
        self.robot.camera.refresh()
        fk_pose = self.robot.camera_pose()
        gt_pose = self.robot.camera.camera_pose
        pose_error = _pose_error(fk_pose, gt_pose)
        q_error = np.asarray(q_actual) - self._target_q
        self.sm.set_detail(f"capturing {view_id}")
        # The source mesh is only needed for the RGB-D render; restore it for
        # capture, then hide it again once the new points are on screen.
        self._set_mesh_visible(True)
        frame, capture_info = capture_frame(
            self.app,
            self.robot.camera,
            frame_id=view_id,
            max_updates=max(1, int(self.args.capture_updates)),
        )
        self._pending = {
            "view_id": view_id,
            "frame": frame,
            "capture_info": capture_info,
            "fk_pose": fk_pose,
            "gt_pose": gt_pose,
            "pose_error": pose_error,
            "q_actual": np.asarray(q_actual, dtype=np.float64),
            "q_error": np.asarray(q_error, dtype=np.float64),
        }
        self._push_telemetry(fk_pose)
        print(f"CAPTURE {view_id} finite_depth={capture_info['depth_finite_pixels']}", flush=True)
        self.sm.captured()

    def _tick_local_cloud(self) -> None:
        from rgbd_recon.geometry import colors_from_rgb, depth_to_camera_points

        pending = self._pending
        if pending is None:
            raise RuntimeError("no captured frame in memory")
        fk_frame = replace(pending["frame"], camera_pose=pending["fk_pose"], frame_id=pending["view_id"])
        points_camera, pixel_uv, stats = depth_to_camera_points(
            fk_frame.depth, fk_frame.intrinsics, min_depth_m=MIN_DEPTH_M
        )
        if stats.valid_pixels == 0:
            raise ValueError(f"{pending['view_id']}: no valid depth pixels after filtering; stats={stats.as_dict()}")
        pending["fk_frame"] = fk_frame
        pending["points_camera"] = points_camera
        pending["colors"] = colors_from_rgb(fk_frame.rgb, pixel_uv)
        pending["depth_colors"] = _depth_colors(fk_frame.depth)
        pending["normal_colors"] = _normal_colors(
            fk_frame.depth, points_camera, fk_frame.intrinsics, pending["fk_pose"]
        )
        pending["stats"] = stats
        self.sm.set_detail(f"local cloud {stats.valid_pixels} pixels")
        self.sm.local_cloud_ready()

    def _tick_world_cloud(self) -> None:
        from rgbd_recon.geometry import transform_camera_points_to_world

        pending = self._pending
        if pending is None or "points_camera" not in pending:
            raise RuntimeError("no camera-frame cloud in memory")
        pending["points_world"] = transform_camera_points_to_world(pending["points_camera"], pending["fk_pose"])
        self.sm.set_detail(f"world cloud {pending['points_world'].shape[0]} points")
        self.sm.world_cloud_ready()

    def _tick_update_pointcloud(self) -> None:
        from rgbd_recon.geometry import reconstruct_frame
        from rgbd_recon.io import (
            save_camera_pose_json,
            save_depth_npy,
            save_depth_vis_png,
            save_intrinsics_json,
            save_pointcloud_ply,
            save_rgb_png,
            write_json,
        )
        from rgbd_recon.types import PointCloud
        from rgbd_recon.geometry import ReconstructionResult
        from rgbd_recon.transforms import CAMERA_OPTICAL_FRAME, WORLD_FRAME

        pending = self._pending
        if pending is None or "points_world" not in pending:
            raise RuntimeError("no world-frame cloud in memory")
        if self.views_dir is None:
            raise RuntimeError("run directory was not created")

        index = self.sm.view_index
        view = self.plans[index][0]
        view_id = pending["view_id"]
        frame = pending["frame"]
        fk_pose = pending["fk_pose"]
        gt_pose = pending["gt_pose"]
        q_actual = pending["q_actual"]
        q_error = pending["q_error"]
        pose_error = pending["pose_error"]
        colors = pending["colors"]

        view_dir = self.views_dir / f"view_{index:03d}"
        view_dir.mkdir(parents=False, exist_ok=False)

        pointcloud_camera = PointCloud(
            points=pending["points_camera"],
            colors=colors,
            coordinate_frame=CAMERA_OPTICAL_FRAME,
            timestamp=frame.timestamp,
        )
        pointcloud_world = PointCloud(
            points=pending["points_world"],
            colors=colors,
            coordinate_frame=WORLD_FRAME,
            timestamp=frame.timestamp,
        )
        result_fk = ReconstructionResult(
            pointcloud_camera=pointcloud_camera,
            pointcloud_world=pointcloud_world,
            stats=pending["stats"],
        )
        result_gt = reconstruct_frame(frame, min_depth_m=MIN_DEPTH_M)

        save_rgb_png(view_dir / "RGB.png", frame.rgb)
        save_depth_npy(view_dir / "Depth.npy", frame.depth)
        save_depth_vis_png(view_dir / "Depth.png", frame.depth)
        save_intrinsics_json(view_dir / "intrinsics.json", frame.intrinsics)
        save_camera_pose_json(view_dir / "fk_camera_pose.json", fk_pose)
        save_camera_pose_json(view_dir / "gt_camera_pose.json", gt_pose)
        write_json(
            view_dir / "joint_states.json",
            {
                "joint_names": self.robot.chain.joint_names,
                "positions_rad": [float(x) for x in q_actual],
                "commanded_positions_rad": [float(x) for x in self._target_q],
                "position_error_rad": [float(x) for x in q_error],
                "max_abs_position_error_rad": float(np.max(np.abs(q_error))),
            },
        )
        write_json(view_dir / "commanded_joint_positions.json", [float(x) for x in self._target_q])
        write_json(view_dir / "camera_pose_error.json", pose_error)
        save_pointcloud_ply(view_dir / "pointcloud_camera.ply", pointcloud_camera)
        save_pointcloud_ply(view_dir / "pointcloud_world_fk.ply", pointcloud_world)
        save_pointcloud_ply(view_dir / "pointcloud_world_gt.ply", result_gt.pointcloud_world)

        metadata = {
            "view_id": view_id,
            "frame_id": view_id,
            "capture_mode": "gui",
            "timestamp": float(frame.timestamp),
            "resolution_hw": [int(frame.height), int(frame.width)],
            "intrinsics": frame.intrinsics.as_dict(),
            "coordinate_frames": {
                "world": "world",
                "camera": "camera_optical",
                "fk_camera_pose": "camera_optical -> world",
            },
            "joint_states_rad": [float(x) for x in q_actual],
            "commanded_joint_positions_rad": [float(x) for x in self._target_q],
            "max_abs_joint_error_rad": float(np.max(np.abs(q_error))),
            "fk_camera_pose": fk_pose.as_dict(),
            "gt_camera_pose": gt_pose.as_dict(),
            "camera_pose_error": pose_error,
            "capture": pending["capture_info"],
            "reconstruction_fk": result_fk.stats.as_dict(),
            "reconstruction_gt": result_gt.stats.as_dict(),
            "world_points_fk": int(pointcloud_world.size),
            "world_points_gt": int(result_gt.pointcloud_world.size),
            "scene_usd": str(S3_USD),
            "base_world_m": list(view.base_world_m),
            "camera_api": "isaacsim.sensors.experimental.rtx.RtxCamera + CameraSensor",
        }
        write_json(view_dir / "metadata.json", metadata)

        self.checks[f"{view_id}_files"] = all(
            (view_dir / name).is_file() and (view_dir / name).stat().st_size > 0 for name in REQUIRED_VIEW_FILES
        )
        self.checks[f"{view_id}_world_clouds"] = bool(
            pointcloud_world.size > 0 and result_gt.pointcloud_world.size > 0
        )
        self.checks[f"{view_id}_joint_error"] = bool(float(np.max(np.abs(q_error))) <= JOINT_ERROR_LIMIT_RAD)
        self.checks[f"{view_id}_fk_gt_translation"] = bool(pose_error["translation_m"] <= POSE_TRANSLATION_LIMIT_M)
        self.checks[f"{view_id}_fk_gt_rotation"] = bool(pose_error["rotation_deg"] <= POSE_ROTATION_LIMIT_DEG)
        self.checks[f"{view_id}_depth_finite"] = bool(pending["capture_info"]["depth_finite_pixels"] > 0)

        self.records.append(metadata)
        self.fk_sets.append(pointcloud_world.points)
        self.fk_colors.append(pointcloud_world.colors)
        self.fk_depth_colors.append(pending["depth_colors"])
        self.fk_normal_colors.append(pending["normal_colors"])
        self.gt_sets.append(result_gt.pointcloud_world.points)
        self.gt_colors.append(result_gt.pointcloud_world.colors)
        self._local_points = pointcloud_world.points
        self._local_colors = pointcloud_world.colors
        self._local_depth_colors = pending["depth_colors"]
        self._local_normal_colors = pending["normal_colors"]
        self._refresh_display_clouds()

        cumulative = int(sum(int(points.shape[0]) for points in self.fk_sets))
        print(
            json.dumps(
                {
                    "view": view_id,
                    "joint_error_rad": float(np.max(np.abs(q_error))),
                    "pose_error": pose_error,
                    "world_points_fk": int(pointcloud_world.size),
                    "world_points_gt": int(result_gt.pointcloud_world.size),
                    "cumulative_points": cumulative,
                }
            ),
            flush=True,
        )
        self._pending = None
        self.sm.view_done(local_points=int(pointcloud_world.size), cumulative_points=cumulative)

    def _tick_finalize(self) -> None:
        from rgbd_recon.io import save_pointcloud_ply

        if self.run_dir is None:
            raise RuntimeError("run directory was not created")
        from rgbd_recon.multiview.fusion import FusionConfig, fuse_arrays

        fused_fk = fuse_arrays(self.fk_sets, self.fk_colors, FusionConfig(voxel_size_m=VOXEL_SIZE_M))
        fused_gt = fuse_arrays(self.gt_sets, self.gt_colors, FusionConfig(voxel_size_m=VOXEL_SIZE_M))
        fused_dir = self.run_dir / "fused"
        fused_dir.mkdir(parents=False, exist_ok=False)
        save_pointcloud_ply(fused_dir / "fused_fk_full.ply", fused_fk.as_pointcloud())
        save_pointcloud_ply(fused_dir / "fused_gt_full.ply", fused_gt.as_pointcloud())
        self.fused_stats = {"fk_full": fused_fk.stats, "gt_full": fused_gt.stats}
        self.checks["fusion_nonempty"] = bool(fused_fk.points.shape[0] > 0 and fused_gt.points.shape[0] > 0)

        # Keep the display colour mode selected by the user (RGB / depth /
        # normal); the fused PLY on disk always keeps the real RGB.
        self._refresh_display_clouds()
        self._export_usd()
        self.sm.scan_done()
        self._write_sequence(completed=True, stopped=False)
        self._show_points_only()
        print(
            json.dumps(
                {
                    "run_dir": str(self.run_dir),
                    "checks": self.checks,
                    "all_checks_passed": all(self.checks.values()),
                },
                indent=2,
            ),
            flush=True,
        )

    # ------------------------------------------------------------------ artifacts

    def _export_usd(self) -> Path:
        if self.run_dir is None:
            raise RuntimeError("run directory was not created")
        export_path = self.run_dir / "S3_scan_result_gui.usd"
        self.stage.GetRootLayer().Export(str(export_path))
        self.export_path = export_path
        self.checks["usd_result_export"] = bool(export_path.is_file() and export_path.stat().st_size > 0)
        print(f"EXPORTED {export_path}", flush=True)
        return export_path

    def _write_sequence(self, *, completed: bool, stopped: bool) -> Path:
        from rgbd_recon.io import write_json

        if self.run_dir is None:
            raise RuntimeError("run directory was not created")
        stop = time.time()
        summary = {
            "run_dir": str(self.run_dir),
            "run_mode": "headless" if self.args.headless else "gui",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version,
            "platform": platform.platform(),
            "completed": bool(completed),
            "stopped": bool(stopped),
            "error": self.sm.snapshot()["error"],
            "config": {
                "total_views": int(self.sm.total_views),
                "joint_steps_per_viewpoint": int(self.args.steps),
                "stability_error_rad": float(self.args.stability_error_rad),
                "stability_frames": int(self.args.stability_frames),
                "min_depth_m": MIN_DEPTH_M,
                "voxel_size_m": VOXEL_SIZE_M,
                "resolution_hw": [int(self.robot.config.resolution_hw[0]), int(self.robot.config.resolution_hw[1])],
                "scene_usd": str(S3_USD),
                "scene_gt": str(S3_GT),
            },
            "state_history": self.sm.history(),
            "views": [
                {
                    "view_id": record["view_id"],
                    "fk_camera_pose": record["fk_camera_pose"],
                    "gt_camera_pose": record["gt_camera_pose"],
                    "camera_pose_error": record["camera_pose_error"],
                    "joint_states_rad": record["joint_states_rad"],
                    "world_points_fk": record["world_points_fk"],
                    "world_points_gt": record["world_points_gt"],
                }
                for record in self.records
            ],
            "fusion": self.fused_stats,
            "checks": dict(self.checks),
            "all_checks_passed": bool(all(self.checks.values())) if self.checks else False,
            "counts": self.sm.snapshot(),
            "export_usd": None if self.export_path is None else str(self.export_path),
            "timings_s": {"total": stop - self._started_at},
        }
        path = write_json(self.run_dir / "sequence_gui.json", summary)
        self.checks["sequence_gui_json"] = bool(path.is_file() and path.stat().st_size > 0)
        summary["checks"] = dict(self.checks)
        summary["all_checks_passed"] = bool(all(self.checks.values()))
        write_json(path, summary)
        print(f"WROTE {path}", flush=True)
        return path

    # ------------------------------------------------------------------ helpers

    def _hold(self) -> None:
        """Command the current joint positions so the arm stops where it is."""
        try:
            self.robot.set_joint_targets(self.robot.read_joint_positions())
        except Exception:
            traceback.print_exc()

    def _push_telemetry(self, fk_pose=None) -> None:
        pose = self.robot.camera_pose() if fk_pose is None else fk_pose
        self.sm.set_telemetry(
            joint_positions=self.robot.read_joint_positions(),
            fk_translation=pose.translation,
            fk_rotation=pose.rotation,
        )

    def _clear_session(self) -> None:
        """Drop planning, records, clouds and prims for a fresh scan."""
        from visualization import UsdPointCloudVisualizer

        self.plans = []
        self.records = []
        self.checks = {}
        self.fk_sets = []
        self.fk_colors = []
        self.fk_depth_colors = []
        self.fk_normal_colors = []
        self.gt_sets = []
        self.gt_colors = []
        self._local_points = None
        self._local_colors = None
        self._local_depth_colors = None
        self._local_normal_colors = None
        self.fused_stats = None
        self.export_path = None
        self.run_dir = None
        self.views_dir = None
        self._pending = None
        self._move = None
        self._target_q = None
        self._stable_frames = 0
        self._stability_ticks = 0

        from pxr import Sdf

        for name in (LOCAL_CLOUD, FUSED_CLOUD):
            path = Sdf.Path(f"{VISUALIZATION_ROOT}/{name}")
            if self.stage.GetPrimAtPath(path):
                self.stage.RemovePrim(path)
        self.visualizer = UsdPointCloudVisualizer(self.stage)


class ScanControlPanel:
    """``omni.ui`` control panel: five buttons plus live state telemetry.

    Widgets are created once and only their ``text`` changes, so the panel costs
    a few string compares per frame and never rebuilds its widgets.  (``omni.ui``
    3.3 ``Label`` only accepts a ``str`` in its constructor, so the live rows are
    labels whose ``text`` is assigned on refresh.)
    """

    def __init__(self, controller: ScanGuiController) -> None:
        import omni.ui as ui

        self._ui = ui
        self._controller = controller
        self._labels: dict[str, object] = {}
        self._buttons: dict[str, object] = {}
        self._progress = ui.SimpleFloatModel(0.0)
        self._state_label = None
        self._window = ui.Window(
            "S3 scan control (M2-A.2)",
            width=430,
            height=520,
            dockPreference=ui.DockPreference.LEFT_BOTTOM,
        )
        with self._window.frame:
            with ui.ScrollingFrame():
                self._build()
        self.refresh()

    def _build(self) -> None:
        ui = self._ui
        with ui.VStack(spacing=6):
            ui.Label("M2-A.2 S3 live scan", height=24, style={"font_size": 18})
            with ui.HStack(height=28, spacing=6):
                self._buttons["start"] = ui.Button("Start", clicked_fn=self._controller.start)
                self._buttons["pause"] = ui.Button("Pause", clicked_fn=self._controller.pause)
                self._buttons["resume"] = ui.Button("Resume", clicked_fn=self._controller.resume)
                self._buttons["stop"] = ui.Button("Stop", clicked_fn=self._controller.stop)
                self._buttons["reset"] = ui.Button("Reset", clicked_fn=self._controller.reset)
                self._buttons["mesh"] = ui.Button("Mesh", clicked_fn=self._controller.toggle_mesh)
            with ui.HStack(height=26, spacing=6):
                ui.Label("Color", width=52, style={"color": 0xFFAAAAAA})
                self._buttons["rgb"] = ui.Button(
                    "RGB", clicked_fn=lambda: self._controller.set_display_mode("rgb")
                )
                self._buttons["depth"] = ui.Button(
                    "Depth", clicked_fn=lambda: self._controller.set_display_mode("depth")
                )
                self._buttons["normal"] = ui.Button(
                    "Normal", clicked_fn=lambda: self._controller.set_display_mode("normal")
                )
            self._state_label = ui.Label("IDLE", height=26, style={"font_size": 18, "color": 0xFF7FC4FF})
            ui.ProgressBar(self._progress, height=14)
            self._row("view", "view")
            self._row("completed", "completed")
            self._row("local_points", "local points")
            self._row("cumulative", "cumulative")
            self._row("joints", "joints (rad)")
            self._row("fk_pose", "FK camera", height=64)
            self._row("detail", "detail", height=36)
            self._row("checks", "checks")
            ui.Spacer(height=6)
            ui.Label(
                "Start plans the three IK viewpoints and scans them. "
                "Pause freezes the arm at its current joint positions; Resume continues the same interpolated path. "
                "Stop holds the current pose and writes partial artifacts. "
                "Reset clears the point-cloud prims and the state machine.",
                height=72,
                word_wrap=True,
                style={"color": 0xFF999999},
            )

    def _label(self, key: str, initial: str, **kwargs):
        label = self._ui.Label(initial, **kwargs)
        self._labels[key] = label
        return label

    def _row(self, key: str, title: str, *, height: int = 20) -> None:
        ui = self._ui
        with ui.HStack(height=height):
            ui.Label(title, width=110, style={"color": 0xFFAAAAAA})
            self._label(key, "-", width=ui.Fraction(1), word_wrap=True)

    def refresh(self) -> None:
        snap = self._controller.snapshot()
        self._progress.set_value(float(snap["progress"]))
        if self._state_label is not None and self._state_label.text != str(snap["state"]):
            self._state_label.text = str(snap["state"])
        self._set(
            "view",
            f'{snap["view_number"]} / {snap["total_views"]}   {snap["view_id"] or "-"}',
        )
        self._set("completed", f'{snap["completed_views"]} / {snap["total_views"]}')
        self._set("local_points", f'{int(snap["local_points"]):,}')
        self._set("cumulative", f'{int(snap["cumulative_points"]):,}')
        self._set("joints", self._format_joints(snap["joint_positions_rad"]))
        self._set("fk_pose", self._format_pose(snap["fk_camera_translation_m"], snap["fk_camera_rotation"]))
        self._set("detail", str(snap["detail"]))
        self._set("checks", self._format_checks(snap))

        state_machine = self._controller.sm
        self._buttons["start"].enabled = state_machine.can_start
        self._buttons["pause"].enabled = state_machine.can_pause
        self._buttons["resume"].enabled = state_machine.can_resume
        self._buttons["stop"].enabled = state_machine.can_stop
        self._buttons["reset"].enabled = True

    # ------------------------------------------------------------------ formatting

    def _set(self, key: str, text: str) -> None:
        label = self._labels[key]
        if label.text != text:
            label.text = text

    @staticmethod
    def _format_joints(values) -> str:
        if not values:
            return "-"
        return "[" + ", ".join(f"{value:+.3f}" for value in values) + "]"

    @staticmethod
    def _format_pose(translation, rotation) -> str:
        if translation is None:
            return "-"
        lines = ["t=(" + ", ".join(f"{value:+.3f}" for value in translation) + ") m"]
        if rotation is not None:
            for row in rotation:
                lines.append("R[" + ", ".join(f"{value:+.3f}" for value in row) + "]")
        return "\n".join(lines)

    @staticmethod
    def _format_checks(snap: dict) -> str:
        total = int(snap["checks_total"])
        if total == 0:
            return "no checks yet"
        passed = int(snap["checks_passed"])
        return f"{passed}/{total} passed" + (" (all ok)" if passed == total else " (FAIL)")


def _exit_code(controller: ScanGuiController) -> int:
    state = controller.sm.state
    if state is ScanState.ERROR:
        return 3
    if state is not ScanState.COMPLETED:
        return 4
    return 0 if (controller.checks and all(controller.checks.values())) else 2


def main() -> int:
    args = _parse_args()
    if args.gui:
        args.headless = False

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": bool(args.headless), "width": 1280, "height": 720})

    import isaacsim.core.experimental.utils.app as app_utils
    import omni.kit.viewport.utility as viewport_utils
    import omni.usd
    from pxr import Sdf

    from rgbd_recon.robot.loader import RobotArm, RobotConfig
    from rgbd_recon.sim.scene import AircraftSceneSpec, build_aircraft_scene
    from visualization import UsdPointCloudVisualizer

    build_aircraft_scene(AircraftSceneSpec(usd_path=S3_USD, center_world_m=(0.0, 0.0, 0.0)))
    total_views = max(1, min(int(args.limit_views), len(VIEWS)))

    robot = RobotArm(app, RobotConfig(base_world_m=VIEWS[0].base_world_m))
    robot.initialize()
    app_utils.play(commit=True)

    stage = omni.usd.get_context().get_stage()
    visualizer = UsdPointCloudVisualizer(stage)
    if not args.headless:
        _setup_demo_camera(stage, (2.0, -2.2, 1.5), (0.0, 0.0, 0.25))
        viewport = viewport_utils.get_active_viewport()
        if viewport is not None:
            viewport.camera_path = Sdf.Path("/World/DemoCamera")

    controller = ScanGuiController(
        app=app,
        robot=robot,
        visualizer=visualizer,
        stage=stage,
        args=args,
        total_views=total_views,
    )
    if args.color_mode != "rgb":
        controller.set_display_mode(args.color_mode)
    # The panel is authored in both modes: it keeps the widget code path under
    # the headless smoke test.  Headless simply never shows the window.
    panel = ScanControlPanel(controller)
    if not args.headless:
        # A second viewport, independent of the robot-framing DemoCamera, is
        # dedicated to the growing point cloud.  Both viewports share the stage,
        # so the scheduled mesh visibility switch keeps the points unobstructed.
        _setup_camera(stage, "/World/CloudViewCamera", (1.6, -1.8, 0.9), (0.0, 0.0, 0.12))
        from omni.kit.viewport.utility import create_viewport_window

        controller.cloud_window = create_viewport_window(
            "Live Point Cloud",
            width=560,
            height=520,
            position_x=20,
            position_y=380,
            camera_path=Sdf.Path("/World/CloudViewCamera"),
        )
        # Prefer a docked split over a floating OS window.  ViewportWindow
        # exposes the same WindowHandle docking API as a regular omni.ui panel.
        try:
            import omni.ui as ui

            target = ui.Workspace.get_window("Viewport")
            if target is not None and hasattr(controller.cloud_window, "dock_in"):
                controller.cloud_window.dock_in(target, ui.DockPosition.RIGHT, 0.34)
        except Exception as exc:  # pragma: no cover - GUI backend dependent
            print(f"CLOUD_VIEWPORT_DOCK_SKIPPED {exc}", flush=True)
    print(
        f"READY headless={bool(args.headless)} total_views={total_views} "
        f"resolution={robot.config.resolution_hw[1]}x{robot.config.resolution_hw[0]}",
        flush=True,
    )

    if args.headless or args.autorun:
        controller.start()

    while app.is_running():
        app.update()
        controller.tick()
        panel.refresh()
        if controller.finished and (args.headless or args.exit_on_finish):
            break

    exit_code = _exit_code(controller)
    print(
        json.dumps(
            {
                "state": controller.sm.state.value,
                "completed_views": controller.sm.completed_views,
                "run_dir": controller.snapshot()["run_dir"],
                "all_checks_passed": bool(controller.checks) and all(controller.checks.values()),
                "exit_code": exit_code,
            },
            indent=2,
        ),
        flush=True,
    )
    app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())


