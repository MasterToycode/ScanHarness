#!/usr/bin/env python
r"""Standalone Open3D live point-cloud viewer (never runs inside Isaac Sim Kit).

The scanner process publishes one file, ``latest_cloud.npz``, written
atomically (``.tmp`` + ``os.replace``).  This viewer polls that file, repaints a
single reusable Open3D ``PointCloud`` in place, and leaves the camera where the
user put it.

Colour modes: ``1`` = RGB, ``2`` = depth, ``3`` = normals.  ``R`` resets the
view, ``Q``/``Esc`` quits.

Examples::

    & D:\isaac\sim62\Scripts\python.exe scripts\live_cloud_viewer.py --dir runs\live_cloud
    ... --headless --screenshot runs\live_cloud_last.png ^
        --strip runs\live_cloud_strip.png --exit-after-frames 3

See ``docs/LIVE_CLOUD_VIEWER.md`` for the file contract and integration notes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CLOUD_FILENAME = "latest_cloud.npz"
DEFAULT_LIVE_DIR = ROOT / "runs" / "live_cloud"
WINDOW_TITLE_BASE = "isaac-embodied live cloud"
MODES = ("rgb", "depth", "normal")
COLOR_FIELDS = {"rgb": "colors_rgb", "depth": "colors_depth", "normal": "colors_normal"}
REQUIRED_FIELDS = (
    "points",
    "colors_rgb",
    "colors_depth",
    "colors_normal",
    "frame_id",
    "timestamp",
    "view_id",
    "mode",
)

GLFW_PRESS = 1
KEY_ESCAPE = 256


def normalize_mode(mode: str) -> str:
    """Lower-case and validate a colour mode name."""
    key = str(mode).strip().lower()
    if key not in COLOR_FIELDS:
        raise ValueError(f"unknown colour mode {mode!r}; expected one of {list(MODES)}")
    return key


@dataclass(frozen=True)
class LiveCloudFrame:
    """One validated frame read from ``latest_cloud.npz``."""

    points: np.ndarray  # (N, 3) float64, world frame
    colors: dict[str, np.ndarray]  # mode -> (N, 3) uint8
    frame_id: int
    timestamp: float
    view_id: str
    mode: str

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


def _scalar_int(value, field: str) -> int:
    arr = np.asarray(value)
    if arr.ndim != 0:
        raise ValueError(f"{field}: expected a scalar, got shape {arr.shape}")
    try:
        return int(arr.item())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field}: expected an integer, got {arr.item()!r}") from exc


def _scalar_float(value, field: str) -> float:
    arr = np.asarray(value)
    if arr.ndim != 0:
        raise ValueError(f"{field}: expected a scalar, got shape {arr.shape}")
    try:
        return float(arr.item())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field}: expected a float, got {arr.item()!r}") from exc


def _scalar_str(value, field: str) -> str:
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"{field}: expected a single string, got shape {arr.shape}")
    item = arr.reshape(-1)[0].item()
    if isinstance(item, bytes):
        return item.decode("utf-8", "replace")
    return str(item)


def _color_array(value, shape: tuple[int, int], field: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != shape:
        raise ValueError(f"{field}: expected shape {shape}, got {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{field}: expected integer RGB in 0..255, got dtype {arr.dtype}")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 255):
        raise ValueError(f"{field}: RGB values must be in 0..255, got {int(arr.min())}..{int(arr.max())}")
    return arr.astype(np.uint8)


def load_live_cloud(path) -> LiveCloudFrame:
    """Read and validate one published npz file.

    The file is fully read and closed here; on Windows an open handle would
    block the publisher's ``os.replace``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    with np.load(path, allow_pickle=False) as data:
        raw = {name: data[name] for name in data.files}
    missing = [name for name in REQUIRED_FIELDS if name not in raw]
    if missing:
        raise ValueError(f"{path.name}: missing field(s) {', '.join(missing)}")

    points = np.asarray(raw["points"])
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points: expected shape (N, 3), got {points.shape}")
    if points.dtype.kind != "f":
        raise ValueError(f"points: expected float32 world coordinates, got dtype {points.dtype}")
    if points.size and not np.isfinite(points).all():
        raise ValueError("points: contains non-finite values")
    points = points.astype(np.float64)

    shape = (int(points.shape[0]), 3)
    colors = {mode: _color_array(raw[field], shape, field) for mode, field in COLOR_FIELDS.items()}

    try:
        mode = normalize_mode(_scalar_str(raw["mode"], "mode"))
    except ValueError as exc:
        print(f"[viewer] {exc}; falling back to rgb", flush=True)
        mode = "rgb"

    return LiveCloudFrame(
        points=points,
        colors=colors,
        frame_id=_scalar_int(raw["frame_id"], "frame_id"),
        timestamp=_scalar_float(raw["timestamp"], "timestamp"),
        view_id=_scalar_str(raw["view_id"], "view_id") or "live",
        mode=mode,
    )


def select_colors(frame: LiveCloudFrame, mode: str) -> np.ndarray:
    """Return the per-point uint8 colours for *mode*."""
    return frame.colors[normalize_mode(mode)]


def apply_frame_to_cloud(cloud, frame: LiveCloudFrame, mode: str):
    """Rewrite *cloud*'s points and per-point colours in place.

    The Open3D geometry object is reused; the visualizer then needs
    ``update_geometry``.
    """
    import open3d as o3d

    colors = select_colors(frame, mode).astype(np.float64) / 255.0
    cloud.points = o3d.utility.Vector3dVector(frame.points)
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return cloud


def frame_signature(path) -> tuple[int, int] | None:
    """Cheap change detector for polling: ``(mtime_ns, size)`` or ``None``."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    return (int(stat.st_mtime_ns), int(stat.st_size))


def format_title(frame: LiveCloudFrame, mode: str) -> str:
    """Window title showing view / point count / colour mode."""
    return (
        f"{WINDOW_TITLE_BASE} | view={frame.view_id} | points={frame.n_points} | "
        f"mode={mode.upper()} | frame={frame.frame_id}"
    )


def format_waiting_title(path) -> str:
    return f"{WINDOW_TITLE_BASE} | waiting for {CLOUD_FILENAME} | {Path(path).parent}"


class WindowTitle:
    """Best-effort dynamic window title for Open3D's GLFW window.

    Open3D 0.20 exposes no title setter, so on Windows the native window handle
    is resolved once via ``FindWindowW`` and updated with ``SetWindowTextW``.
    Elsewhere the title simply stays at its launch value.
    """

    def __init__(self, base: str):
        self.base = base
        self.hwnd = 0

    def bind(self, visualizer) -> None:  # noqa: ARG002 - API symmetry with set()
        if sys.platform != "win32":
            print("[viewer] non-Windows host: window title stays fixed", flush=True)
            return
        import ctypes

        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
        self.hwnd = int(user32.FindWindowW(None, self.base) or 0)
        if not self.hwnd:
            print("[viewer] window handle not found: window title stays fixed", flush=True)

    def set(self, text: str, visualizer=None) -> None:
        setter = getattr(visualizer, "update_window_title", None)
        if setter is not None:
            try:
                setter(text)
                return
            except Exception:  # noqa: BLE001 - fall through to the Win32 path
                pass
        if sys.platform != "win32" or not self.hwnd:
            return
        import ctypes

        user32 = ctypes.windll.user32
        if not user32.IsWindow(ctypes.c_void_p(self.hwnd)):
            self.hwnd = 0
            return
        user32.SetWindowTextW(ctypes.c_void_p(self.hwnd), text)


def save_frame_strip(captures: list[tuple[Path, str]], path, *, panel=(640, 360), label_height=28):
    """Stack captured frames side by side with labels, proving progressive updates."""
    from PIL import Image, ImageDraw, ImageFont

    images = []
    for item, _ in captures:
        with Image.open(item) as handle:
            images.append(handle.convert("RGB").resize(panel))
    width, height = panel
    strip = Image.new("RGB", (width * len(images), height + label_height), (16, 16, 18))
    draw = ImageDraw.Draw(strip)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for index, (image, (_, label)) in enumerate(zip(images, captures)):
        strip.paste(image, (index * width, label_height))
        draw.text((index * width + 8, 5), label, fill=(235, 235, 235), font=font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(path)
    return path


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=DEFAULT_LIVE_DIR, help="directory holding latest_cloud.npz")
    parser.add_argument("--ply", type=Path, default=None, help="show a saved PLY statically instead of following live data")
    parser.add_argument("--headless", action="store_true", help="hidden window; for screenshots and checks")
    parser.add_argument("--screenshot", type=Path, default=None, help="save every rendered frame here (last one wins)")
    parser.add_argument("--strip", type=Path, default=None, help="save a labelled strip of all rendered frames")
    parser.add_argument(
        "--exit-after-frames", type=int, default=0, help="exit once this many frames were applied (0 = never)"
    )
    parser.add_argument("--duration", type=float, default=None, help="maximum runtime in seconds")
    parser.add_argument("--poll-interval", type=float, default=0.1, help="seconds between file polls")
    parser.add_argument("--follow-mode", action="store_true", help="adopt the publisher's mode on every frame")
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="ignore an existing latest_cloud.npz until the publisher writes a new frame",
    )
    parser.add_argument("--point-size", type=float, default=3.0)
    parser.add_argument("--zoom", type=float, default=0.5, help="Open3D zoom after framing; lower is closer")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args(argv)


def run_viewer(args: argparse.Namespace) -> int:
    import open3d as o3d

    target = Path(args.dir) / CLOUD_FILENAME
    vis = o3d.visualization.VisualizerWithKeyCallback()
    title = WindowTitle(WINDOW_TITLE_BASE)
    created = vis.create_window(
        window_name=WINDOW_TITLE_BASE,
        width=int(args.width),
        height=int(args.height),
        visible=not args.headless,
    )
    if not created:
        raise RuntimeError("Open3D could not create a window (headless mode needs a display/GL context)")
    title.bind(vis)
    render = vis.get_render_option()
    render.point_size = float(args.point_size)
    render.background_color = np.asarray([0.05, 0.05, 0.06])

    cloud = o3d.geometry.PointCloud()
    plan_file = Path(args.dir) / "latest_plan.npz"
    plan_line = o3d.geometry.LineSet()
    plan_candidates = o3d.geometry.PointCloud()
    plan_cameras = o3d.geometry.PointCloud()
    plan_selected = o3d.geometry.PointCloud()
    plan_base = o3d.geometry.TriangleMesh.create_sphere(radius=0.04)
    plan_base.paint_uniform_color([0.15, 0.45, 1.0])
    plan_selected_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.05)
    plan_selected_mesh.paint_uniform_color([1.0, 0.1, 0.05])
    plan_state = {"added": False, "sig": None}
    state = {"mode": "rgb", "dirty": False, "quit": False, "added": False, "frame": None}
    frames_applied = 0
    last_sig = frame_signature(target) if args.no_preload else None
    bad_sig = None
    waiting_logged = False
    duration = args.duration if args.duration is not None else (20.0 if args.headless else 0.0)
    started = time.monotonic()
    strip_dir = Path(tempfile.mkdtemp(prefix="live_cloud_strip_")) if args.strip else None
    captures: list[tuple[Path, str]] = []

    def _set_mode(callback_mode: str):
        def callback(visualizer, action, mods):  # noqa: ARG001 - Open3D signature
            if action != GLFW_PRESS:
                return False
            state["mode"] = callback_mode
            state["dirty"] = True
            return False

        return callback

    def _frame_view(visualizer) -> None:
        if not state["added"]:
            return
        visualizer.reset_view_point(True)
        visualizer.get_view_control().set_zoom(float(args.zoom))
        visualizer.update_renderer()

    def _on_reset(visualizer, action, mods):  # noqa: ARG001
        if action == GLFW_PRESS:
            _frame_view(visualizer)
        return False

    def _on_quit(visualizer, action, mods):  # noqa: ARG001
        if action == GLFW_PRESS:
            state["quit"] = True
        return False

    def _update_plan(visualizer) -> None:
        try:
            st = plan_file.stat()
        except OSError:
            return
        sig = (st.st_mtime_ns, st.st_size)
        if sig == plan_state["sig"]:
            return
        try:
            with np.load(plan_file) as data:
                cand = np.asarray(data["candidate_xy"], dtype=np.float64).reshape(-1, 2)
                path = np.asarray(data["path_xy"], dtype=np.float64).reshape(-1, 2)
                sel = np.asarray(data["selected_xy"], dtype=np.float64).reshape(2)
                base = np.asarray(data["base_xy"], dtype=np.float64).reshape(2)
                camera_xyz = (
                    np.asarray(data["camera_xyz"], dtype=np.float64).reshape(-1, 3)
                    if "camera_xyz" in data
                    else np.zeros((0, 3), dtype=np.float64)
                )
                iteration = int(np.asarray(data["iteration"]))
                selected_id = str(np.asarray(data["selected_id"]))
                gain = float(np.asarray(data["gain"]))
                feasible_count = int(np.asarray(data["feasible_count"]))
        except (OSError, KeyError, ValueError):
            return
        plan_state["sig"] = sig
        z = 0.06
        if cand.shape[0]:
            plan_candidates.points = o3d.utility.Vector3dVector(
                np.column_stack([cand, np.full(cand.shape[0], z)])
            )
            plan_candidates.colors = o3d.utility.Vector3dVector(
                np.tile([0.35, 0.85, 0.35], (cand.shape[0], 1))
            )
        if camera_xyz.shape[0]:
            plan_cameras.points = o3d.utility.Vector3dVector(camera_xyz)
            plan_cameras.colors = o3d.utility.Vector3dVector(
                np.tile([1.0, 0.55, 0.1], (camera_xyz.shape[0], 1))
            )
        plan_selected.points = o3d.utility.Vector3dVector(
            np.asarray([[sel[0], sel[1], z + 0.02]])
        )
        plan_selected.colors = o3d.utility.Vector3dVector(np.asarray([[1.0, 0.15, 0.1]]))
        plan_selected_mesh.translate(
            -plan_selected_mesh.get_center() + np.asarray([sel[0], sel[1], z + 0.02]),
            relative=False,
        )
        plan_base.translate(
            -plan_base.get_center() + np.asarray([base[0], base[1], 0.09]), relative=False
        )
        if path.shape[0] >= 2:
            pts = np.column_stack([path, np.full(path.shape[0], z)])
            lines = np.column_stack([np.arange(path.shape[0] - 1), np.arange(1, path.shape[0])])
            plan_line.points = o3d.utility.Vector3dVector(pts)
            plan_line.lines = o3d.utility.Vector2iVector(lines.astype(np.int32))
            plan_line.colors = o3d.utility.Vector3dVector(
                np.tile([1.0, 0.75, 0.1], (lines.shape[0], 1))
            )
        if not plan_state["added"]:
            visualizer.add_geometry(plan_line, reset_bounding_box=False)
            visualizer.add_geometry(plan_candidates, reset_bounding_box=False)
            visualizer.add_geometry(plan_cameras, reset_bounding_box=False)
            visualizer.add_geometry(plan_selected, reset_bounding_box=False)
            visualizer.add_geometry(plan_selected_mesh, reset_bounding_box=False)
            visualizer.add_geometry(plan_base, reset_bounding_box=False)
            plan_state["added"] = True
        else:
            visualizer.update_geometry(plan_line)
            visualizer.update_geometry(plan_candidates)
            visualizer.update_geometry(plan_cameras)
            visualizer.update_geometry(plan_selected)
            visualizer.update_geometry(plan_selected_mesh)
            visualizer.update_geometry(plan_base)
        print(
            f"[viewer] plan iter={iteration} selected={selected_id} gain={gain:.1f}",
            flush=True,
        )
        frame = state.get("frame")
        if frame is not None:
            title.set(
                f"{format_title(frame, state['mode'])} | iter={iteration} "
                f"gain={gain:.0f} feasible={feasible_count} sel={selected_id[:18]}",
                visualizer,
            )

    for key, callback_mode in ((ord("1"), "rgb"), (ord("2"), "depth"), (ord("3"), "normal")):
        vis.register_key_action_callback(key, _set_mode(callback_mode))
    vis.register_key_action_callback(ord("R"), _on_reset)
    vis.register_key_action_callback(ord("Q"), _on_quit)
    vis.register_key_action_callback(KEY_ESCAPE, _on_quit)

    if args.ply is not None:
        source = Path(args.ply)
        if not source.is_file():
            print(f"[viewer] PLY not found: {source}", flush=True)
            vis.destroy_window()
            return 2
        static_cloud = o3d.io.read_point_cloud(str(source))
        if static_cloud.is_empty():
            print(f"[viewer] PLY has no points: {source}", flush=True)
            vis.destroy_window()
            return 2
        cloud.points = static_cloud.points
        cloud.colors = static_cloud.colors
        vis.add_geometry(cloud, reset_bounding_box=True)
        state["added"] = True
        title.set(f"{WINDOW_TITLE_BASE} | loaded {source.name} | {len(static_cloud.points)} pts", vis)
        _frame_view(vis)
        vis.update_renderer()
        if args.screenshot is not None:
            out = Path(args.screenshot)
            out.parent.mkdir(parents=True, exist_ok=True)
            vis.capture_screen_image(str(out), do_render=True)
        if args.headless:
            vis.destroy_window()
            return 0
        while vis.poll_events():
            if state["quit"]:
                break
            vis.update_renderer()
            time.sleep(max(args.poll_interval, 0.0))
        vis.destroy_window()
        return 0

    title.set(format_waiting_title(target), vis)
    try:
        while True:
            if state["quit"]:
                break
            if duration and time.monotonic() - started >= duration:
                print(f"[viewer] duration {duration:g}s reached", flush=True)
                break
            if not vis.poll_events():
                break
            if state["quit"]:
                break

            capture_needed = False
            sig = frame_signature(target)
            if sig is None or sig == last_sig:
                if sig is None and not waiting_logged:
                    print(f"[viewer] waiting for {target} ...", flush=True)
                    title.set(format_waiting_title(target), vis)
                    waiting_logged = True
            elif sig != bad_sig:
                try:
                    frame = load_live_cloud(target)
                except (ValueError, OSError) as exc:
                    bad_sig = sig
                    last_sig = sig
                    print(f"[viewer] ignoring bad frame: {exc}", flush=True)
                    title.set(f"{WINDOW_TITLE_BASE} | bad frame: {str(exc)[:90]}", vis)
                else:
                    bad_sig = None
                    last_sig = sig
                    waiting_logged = False
                    state["frame"] = frame
                    if args.follow_mode or frames_applied == 0:
                        state["mode"] = frame.mode
                    if frame.n_points == 0:
                        print(f"[viewer] frame={frame.frame_id} view={frame.view_id} has 0 points", flush=True)
                    else:
                        apply_frame_to_cloud(cloud, frame, state["mode"])
                        if not state["added"]:
                            if vis.add_geometry(cloud, reset_bounding_box=True):
                                state["added"] = True
                                _frame_view(vis)
                        else:
                            vis.update_geometry(cloud)
                        print(
                            f"[viewer] frame={frame.frame_id} view={frame.view_id} "
                            f"points={frame.n_points} mode={state['mode'].upper()} "
                            f"t={time.monotonic() - started:.2f}s",
                            flush=True,
                        )
                    title.set(format_title(frame, state["mode"]), vis)
                    frames_applied += 1
                    capture_needed = True

            if state["dirty"]:
                state["dirty"] = False
                frame = state["frame"]
                if frame is not None and state["added"]:
                    apply_frame_to_cloud(cloud, frame, state["mode"])
                    vis.update_geometry(cloud)
                    title.set(format_title(frame, state["mode"]), vis)
                    capture_needed = True

            _update_plan(vis)
            vis.update_renderer()
            if capture_needed:
                frame = state["frame"]
                print(f"[viewer-rendered] frame={frame.frame_id} view={frame.view_id} points={frame.n_points}", flush=True)
                if args.screenshot is not None:
                    out = Path(args.screenshot)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    vis.capture_screen_image(str(out), do_render=True)
                if strip_dir is not None:
                    shot = strip_dir / f"frame_{len(captures):03d}.png"
                    vis.capture_screen_image(str(shot), do_render=True)
                    label = (
                        f"frame {len(captures)} | {state['frame'].view_id} | "
                        f"{state['mode'].upper()} | {state['frame'].n_points} pts"
                    )
                    captures.append((shot, label))
            if args.exit_after_frames and frames_applied >= args.exit_after_frames:
                print(f"[viewer] applied {frames_applied} frame(s); exiting", flush=True)
                break
            time.sleep(max(args.poll_interval, 0.0))
    finally:
        try:
            vis.destroy_window()
        except Exception:  # noqa: BLE001 - the window may already be gone
            pass

    exit_code = 0
    if strip_dir is not None:
        if captures:
            strip_path = save_frame_strip(captures, args.strip)
            print(f"[viewer] frame strip: {strip_path} ({len(captures)} frames)", flush=True)
        else:
            print("[viewer] no frames captured; frame strip not written", flush=True)
            exit_code = 1
        shutil.rmtree(strip_dir, ignore_errors=True)
    if args.exit_after_frames and frames_applied < args.exit_after_frames:
        print(
            f"[viewer] only {frames_applied} of {args.exit_after_frames} requested frame(s) arrived",
            flush=True,
        )
        exit_code = exit_code or 1
    return exit_code


def main(argv=None) -> int:
    args = _parse_args(argv)
    return run_viewer(args)


if __name__ == "__main__":
    raise SystemExit(main())
