"""M3-2.1 candidate-pool visualization: 3 orthographic views + one 3D view.

Reads the per-round decision payloads of a Batch2 episode
(``<episode>/decisions/round_NNN.json``) and renders the candidate camera
positions in world coordinates:

* ``candidates_round_NNN.png``    - XY / XZ / YZ projections, candidates
  coloured by ``candidate_source``, marker shape encoding ``feasible``
  (True solid, False cross, None hollow), selected candidate as a star with
  its ``candidate_id`` annotated, optional observed surface points and the
  robot base position.
* ``candidates_3d_round_NNN.png`` - one mpl_toolkits.mplot3d scatter, so that
  a candidate set hugging one plane is immediately visible.

Only PNG files are written (no JSON), therefore no absolute path is ever
persisted into a machine-readable artifact.

Exit codes
----------
0  all requested rounds rendered
2  bad input (missing episode / decisions directory / round file / surface
   npz); a warning is printed to stderr and no traceback is raised.

Usage
-----
    python scripts/plot_candidates_3views.py \\
        --episode runs/m3_2_batch2/batch2_mock12b_20261116_211140 \\
        --out runs/m3_2_batch2/viz --rounds 1,2,3 \\
        --surface-npz runs/m3_2_batch2/mock12b_surface.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

EXIT_OK = 0
EXIT_BAD_INPUT = 2

PROJECTIONS = (("XY", 0, 1), ("XZ", 0, 2), ("YZ", 1, 2))
AXIS_NAMES = ("x", "y", "z")

# Stable colour per known candidate_source; unknown sources get a fallback
# colour in sorted order.  Known keys match the Batch2 GlobalCandidateProvider.
SOURCE_COLOURS = {
    "reliability_review": "#1f77b4",
    "under_sampled_fill": "#ff7f0e",
    "direction_gap": "#2ca02c",
    "frontier_expand": "#d62728",
    "legacy": "#9467bd",
}
FALLBACK_COLOURS = ("#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")

SURFACE_COLOUR = "#b0b0b0"
SURFACE_KEYS = ("points", "surface_points")


def warn(message: str) -> None:
    print(f"[warn] {message}", file=sys.stderr)


def parse_rounds(text: str) -> list[int]:
    """Parse ``"1,2,3"`` into a de-duplicated list of positive round numbers."""

    rounds: list[int] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            value = int(chunk)
        except ValueError as exc:
            raise ValueError(f"invalid round {chunk!r} in --rounds {text!r}") from exc
        if value < 1:
            raise ValueError(f"round numbers must be >= 1, got {value}")
        if value not in rounds:
            rounds.append(value)
    if not rounds:
        raise ValueError("--rounds must name at least one round")
    return rounds


def load_surface_points(path: Path, max_points: int) -> np.ndarray:
    """Load an observed-surface npz and deterministically cap its point count."""

    with np.load(path) as payload:
        points = None
        for key in SURFACE_KEYS:
            if key in payload:
                points = np.asarray(payload[key], dtype=float)
                break
    if points is None:
        raise ValueError(f"{path.name} has none of the keys {SURFACE_KEYS}")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{path.name} surface array must be (N, 3), got {points.shape}")
    if points.shape[0] > max_points:
        stride = int(np.ceil(points.shape[0] / float(max_points)))
        points = points[::stride]
    return points


def _matrix_position(pose) -> np.ndarray | None:
    """Return the translation part of a 4x4 pose, or None when malformed."""

    if pose is None:
        return None
    array = np.asarray(pose, dtype=float)
    if array.shape != (4, 4) or not np.all(np.isfinite(array)):
        return None
    return array[:3, 3]


def extract_round(payload: dict) -> dict:
    """Normalize one round payload into the fields the plots need."""

    step = payload.get("step") or {}
    candidates = (payload.get("candidate_pool") or {}).get("candidates") or []
    records = []
    skipped = 0
    for candidate in candidates:
        position = _matrix_position(candidate.get("camera_pose_world_optical"))
        if position is None:
            skipped += 1
            continue
        feasible = candidate.get("feasible")
        records.append(
            {
                "candidate_id": str(candidate.get("candidate_id") or "?"),
                "source": str(candidate.get("candidate_source") or "unknown"),
                "feasible": feasible if isinstance(feasible, bool) else None,
                "position": position,
            }
        )
    selected = step.get("candidate_id")
    if not selected:
        selected = (step.get("decision") or {}).get("candidate_id")
    return {
        "round": None,  # filled in by the caller
        "step_number": step.get("step"),
        "map_version_before": step.get("map_version_before"),
        "map_version_after": step.get("map_version_after"),
        "selected": selected,
        "records": records,
        "skipped": skipped,
        "robot": extract_robot_position(payload),
    }


def extract_robot_position(payload: dict) -> np.ndarray | None:
    """Robot base position in world from ``context.robot_state.base_pose``."""

    robot_state = (payload.get("context") or {}).get("robot_state") or {}
    base_pose = robot_state.get("base_pose") or {}
    translation = base_pose.get("translation_to_from_m")
    if isinstance(translation, (list, tuple)) and len(translation) == 3:
        array = np.asarray(translation, dtype=float)
        if np.all(np.isfinite(array)):
            return array
    return _matrix_position(base_pose.get("matrix_to_from"))


def source_colours(sources: list[str]) -> dict[str, str]:
    """Deterministic source -> colour map (known sources first)."""

    mapping: dict[str, str] = {}
    fallback = iter(FALLBACK_COLOURS)
    for source in sources:
        if source in SOURCE_COLOURS:
            mapping[source] = SOURCE_COLOURS[source]
        else:
            mapping[source] = next(fallback, "#444444")
    return mapping


def _group_positions(records: list[dict]) -> dict[tuple[str, bool | None], np.ndarray]:
    groups: dict[tuple[str, bool | None], list[np.ndarray]] = {}
    for record in records:
        groups.setdefault((record["source"], record["feasible"]), []).append(record["position"])
    return {key: np.asarray(value) for key, value in groups.items()}


def _scatter2d(ax, points: np.ndarray, axes, colour: str, feasible, size: float = 1.0) -> None:
    x, y = points[:, axes[0]], points[:, axes[1]]
    if feasible is True:
        ax.scatter(x, y, s=38 * size, marker="o", facecolors=colour, edgecolors="white",
                   linewidths=0.5, alpha=0.95, zorder=3)
    elif feasible is False:
        ax.scatter(x, y, s=34 * size, marker="x", c=colour, linewidths=1.1, alpha=0.9, zorder=3)
    else:
        ax.scatter(x, y, s=44 * size, marker="o", facecolors="none", edgecolors=colour,
                   linewidths=1.0, alpha=0.5, zorder=2)


def _scatter3d(ax, points: np.ndarray, colour: str, feasible, size: float = 1.25) -> None:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    if feasible is True:
        ax.scatter(x, y, z, s=34 * size, marker="o", facecolors=colour, edgecolors="white",
                   linewidths=0.4, alpha=0.95, depthshade=False)
    elif feasible is False:
        ax.scatter(x, y, z, s=30 * size, marker="x", c=colour, linewidths=1.0, alpha=0.9,
                   depthshade=False)
    else:
        ax.scatter(x, y, z, s=40 * size, marker="o", facecolors="none", edgecolors=colour,
                   linewidths=0.9, alpha=0.5, depthshade=False)


def _legend_handles(records, selected, colours, surface_count, robot) -> list[Line2D]:
    handles: list[Line2D] = []
    counts: dict[str, int] = {}
    for record in records:
        counts[record["source"]] = counts.get(record["source"], 0) + 1
    for source, colour in colours.items():
        handles.append(
            Line2D([], [], linestyle="none", marker="o", markersize=6,
                   markerfacecolor=colour, markeredgecolor="white",
                   label=f"{source} (n={counts.get(source, 0)})")
        )
    handles.extend(
        [
            Line2D([], [], linestyle="none", marker="o", markersize=6,
                   markerfacecolor="#444444", markeredgecolor="white", label="feasible=True"),
            Line2D([], [], linestyle="none", marker="x", markersize=6, color="#444444",
                   label="feasible=False"),
            Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor="none",
                   markeredgecolor="#444444", label="feasible=None (unchecked)"),
        ]
    )
    if selected:
        handles.append(
            Line2D([], [], linestyle="none", marker="*", markersize=12,
                   markerfacecolor="#444444", markeredgecolor="black", label="selected view")
        )
    if surface_count:
        handles.append(
            Line2D([], [], linestyle="none", marker=".", markersize=5, color=SURFACE_COLOUR,
                   label=f"observed surface ({surface_count} pts)")
        )
    if robot is not None:
        handles.append(
            Line2D([], [], linestyle="none", marker="^", markersize=7, color="black",
                   label="robot base")
        )
    return handles


def _wrapped_id(candidate_id: str, width: int = 22) -> str:
    """Wrap a long candidate id so an annotation stays inside the axes."""

    lines = textwrap.wrap(candidate_id, width=width, break_long_words=True)
    return "\n".join(lines) if lines else candidate_id


def _subtitle(info: dict) -> str:
    records = info["records"]
    n_feasible = sum(1 for record in records if record["feasible"] is True)
    n_rejected = sum(1 for record in records if record["feasible"] is False)
    n_unchecked = sum(1 for record in records if record["feasible"] is None)
    parts = [
        f"{len(records)} candidates",
        f"feasible={n_feasible}",
        f"rejected={n_rejected}",
        f"unchecked={n_unchecked}",
    ]
    if info["selected"]:
        parts.append(f"selected={info['selected']}")
    else:
        parts.append("selected=<none>")
    if info["skipped"]:
        parts.append(f"skipped {info['skipped']} malformed pose(s)")
    return " · ".join(parts)


def render_3views(episode_name: str, info: dict, surface: np.ndarray | None, out_path: Path) -> None:
    """Render the XY / XZ / YZ candidate figure."""

    records = info["records"]
    selected = info["selected"]
    sources = sorted({record["source"] for record in records})
    colours = source_colours(sources)
    groups = _group_positions(records)
    selected_record = next((r for r in records if r["candidate_id"] == selected), None)
    robot = info["robot"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=150)
    for ax, (label, i, j) in zip(axes, PROJECTIONS):
        if surface is not None:
            ax.scatter(surface[:, i], surface[:, j], s=1.0, c=SURFACE_COLOUR, alpha=0.35,
                       linewidths=0, zorder=1)
        for (source, feasible), points in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            _scatter2d(ax, points, (i, j), colours[source], feasible)
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        if robot is not None:
            ax.scatter([robot[i]], [robot[j]], marker="^", s=190, c="black", edgecolors="white",
                       linewidths=0.8, zorder=6)
            label_right = robot[i] < 0.5 * (x_lo + x_hi)
            ax.annotate("robot", (robot[i], robot[j]),
                        xytext=(8 if label_right else -8, -13), textcoords="offset points",
                        ha="left" if label_right else "right",
                        fontsize=7, color="black", zorder=6)
        if selected_record is not None:
            position = selected_record["position"]
            ax.scatter([position[i]], [position[j]], marker="*", s=330,
                       c=colours[selected_record["source"]], edgecolors="black",
                       linewidths=0.9, zorder=7)
            label_right = position[i] < 0.55 * (x_lo + x_hi)
            ax.annotate(_wrapped_id(selected), (position[i], position[j]),
                        xytext=(8 if label_right else -8, 8), textcoords="offset points",
                        ha="left" if label_right else "right", fontsize=6.5, zorder=7,
                        linespacing=1.0,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.7})
        ax.set_xlabel(f"world {AXIS_NAMES[i]} [m]")
        ax.set_ylabel(f"world {AXIS_NAMES[j]} [m]")
        ax.set_title(f"{label} projection", fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")

    handles = _legend_handles(records, selected, colours, 0 if surface is None else len(surface), robot)
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(0.995, 0.5), fontsize=8,
               frameon=True, framealpha=0.9)
    fig.suptitle(f"{episode_name}  round {info['round']:03d}  "
                 f"(step {info['step_number']}, map v{info['map_version_before']}"
                 f"->{info['map_version_after']})", fontsize=12, y=0.985)
    fig.text(0.5, 0.945, "candidate camera positions in world frame", ha="center",
             va="top", fontsize=9, color="#444444")
    fig.text(0.5, 0.918, _subtitle(info), ha="center", va="top", fontsize=8.5, color="#444444")
    fig.subplots_adjust(top=0.845, bottom=0.10, left=0.05, right=0.83, wspace=0.30)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_3d(episode_name: str, info: dict, surface: np.ndarray | None, out_path: Path) -> None:
    """Render the single 3D scatter figure."""

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers projection="3d")

    records = info["records"]
    selected = info["selected"]
    sources = sorted({record["source"] for record in records})
    colours = source_colours(sources)
    groups = _group_positions(records)
    selected_record = next((r for r in records if r["candidate_id"] == selected), None)
    robot = info["robot"]

    fig = plt.figure(figsize=(10.2, 7.4), dpi=150)
    ax = fig.add_axes((0.045, 0.0, 0.76, 0.87), projection="3d")
    extents = []
    if surface is not None:
        ax.scatter(surface[:, 0], surface[:, 1], surface[:, 2], s=1.6, c=SURFACE_COLOUR,
                   alpha=0.40, linewidths=0)
        extents.append(surface)
    for (source, feasible), points in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        _scatter3d(ax, points, colours[source], feasible)
        extents.append(points)
    if robot is not None:
        ax.scatter([robot[0]], [robot[1]], [robot[2]], marker="^", s=190, c="black",
                   edgecolors="white", linewidths=0.8)
        ax.text(robot[0], robot[1], robot[2], "  robot", fontsize=8, color="black")
        extents.append(robot.reshape(1, 3))
    if selected_record is not None:
        position = selected_record["position"]
        ax.scatter([position[0]], [position[1]], [position[2]], marker="*", s=360,
                   c=colours[selected_record["source"]], edgecolors="black", linewidths=0.9)
        ax.text(position[0], position[1], position[2], "  " + _wrapped_id(selected), fontsize=6.5,
                linespacing=1.0)
        extents.append(position.reshape(1, 3))

    if extents:
        stacked = np.vstack(extents)
        spans = np.ptp(stacked, axis=0)
        spans[spans < 1e-6] = 1e-3
        ax.set_box_aspect(tuple(spans), zoom=1.12)
        ax.set_xlim(stacked[:, 0].min(), stacked[:, 0].max())
        ax.set_ylim(stacked[:, 1].min(), stacked[:, 1].max())
        ax.set_zlim(stacked[:, 2].min(), stacked[:, 2].max())
    ax.set_xlabel("world x [m]", labelpad=6)
    ax.set_ylabel("world y [m]", labelpad=6)
    ax.set_zlabel("world z [m]", labelpad=4)
    ax.view_init(elev=28, azim=-62)

    handles = _legend_handles(records, selected, colours, 0 if surface is None else len(surface), robot)
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.998, 0.925), fontsize=7.5,
               framealpha=0.9)
    fig.suptitle(f"{episode_name} · round {info['round']:03d} · 3D candidate camera positions",
                 fontsize=11.5, y=0.985)
    fig.text(0.40, 0.948, _subtitle(info), ha="center", fontsize=8.5, color="#444444")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _missing_rounds(decisions_dir: Path, rounds: list[int]) -> list[int]:
    return [number for number in rounds if not (decisions_dir / f"round_{number:03d}.json").is_file()]


def validate_inputs(episodes: list[Path], rounds: list[int], surface_path: Path | None) -> tuple[bool, list[Path]]:
    """Check every input up-front; return (ok, surface_points_or_empty)."""

    ok = True
    for episode in episodes:
        decisions_dir = episode / "decisions"
        if not episode.is_dir():
            warn(f"episode directory not found: {episode}")
            ok = False
            continue
        if not decisions_dir.is_dir():
            warn(f"decisions directory not found: {decisions_dir}")
            ok = False
            continue
        missing = _missing_rounds(decisions_dir, rounds)
        if missing:
            warn(f"round file(s) missing for {episode.name}: "
                 + ", ".join(f"round_{number:03d}.json" for number in missing))
            ok = False
    if surface_path is not None and not surface_path.is_file():
        warn(f"surface npz not found: {surface_path}")
        ok = False
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", action="append", required=True,
                        help="Batch2 episode directory (repeatable)")
    parser.add_argument("--out", required=True, help="output directory for the PNGs")
    parser.add_argument("--rounds", default="1", help="comma-separated round numbers, e.g. 1,2,3")
    parser.add_argument("--surface-npz", default=None,
                        help="optional observed surface npz (keys 'points' or 'surface_points')")
    parser.add_argument("--max-points", type=int, default=20000,
                        help="cap on plotted surface points (default 20000)")
    args = parser.parse_args(argv)

    try:
        rounds = parse_rounds(args.rounds)
    except ValueError as exc:
        warn(str(exc))
        return EXIT_BAD_INPUT
    if args.max_points < 1:
        warn(f"--max-points must be >= 1, got {args.max_points}")
        return EXIT_BAD_INPUT

    episodes = [Path(item).resolve() for item in args.episode]
    surface_path = Path(args.surface_npz).resolve() if args.surface_npz else None
    if not validate_inputs(episodes, rounds, surface_path):
        return EXIT_BAD_INPUT

    surface = None
    if surface_path is not None:
        try:
            surface = load_surface_points(surface_path, args.max_points)
        except (OSError, ValueError) as exc:
            warn(f"cannot use surface npz {surface_path.name}: {exc}")
            return EXIT_BAD_INPUT
        if len(surface) < args.max_points:
            print(f"[info] surface points plotted: {len(surface)}")

    out_root = Path(args.out).resolve()
    multi = len(episodes) > 1
    used_names: set[str] = set()
    failures = 0
    for episode in episodes:
        name = episode.name
        if multi or name in used_names:
            suffix = 2
            candidate_name = name
            while candidate_name in used_names:
                candidate_name = f"{name}_{suffix}"
                suffix += 1
            name = candidate_name
        used_names.add(name)
        out_dir = out_root / name if multi else out_root
        for number in rounds:
            payload_path = episode / "decisions" / f"round_{number:03d}.json"
            try:
                payload = json.loads(payload_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                warn(f"cannot read {payload_path.name}: {exc}")
                failures += 1
                continue
            info = extract_round(payload)
            info["round"] = number
            if not info["records"]:
                warn(f"{episode.name} round {number:03d}: no candidates with a usable pose")
            if info["skipped"]:
                warn(f"{episode.name} round {number:03d}: skipped {info['skipped']} candidate(s) "
                     "with malformed camera_pose_world_optical")
            png_2d = out_dir / f"candidates_round_{number:03d}.png"
            png_3d = out_dir / f"candidates_3d_round_{number:03d}.png"
            render_3views(episode.name, info, surface, png_2d)
            render_3d(episode.name, info, surface, png_3d)
            print(f"[ok] {png_2d}  ({len(info['records'])} candidates, "
                  f"{png_2d.stat().st_size // 1024} KiB)")
            print(f"[ok] {png_3d}  ({png_3d.stat().st_size // 1024} KiB)")
    return EXIT_BAD_INPUT if failures else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
