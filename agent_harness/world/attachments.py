"""Multimodal attachments for the M3-2.2 world model (PNG, matplotlib Agg only).

Seven fixed kinds, one file each, every one stamped with the map and evidence
versions it was drawn from::

    rgb                     sensor RGB frame
    depth                   depth greyscale + validity mask, colourbar in metres
    pointcloud_views        target surface points, XY / XZ / YZ
    completeness_heatmap    patch centroids coloured by completeness_score
    reliability_heatmap     patch centroids coloured by reliability_score
    environment_topdown     environment occupancy points + bounds + robot base
    candidate_distribution  candidate targets coloured by source, marker by
                            feasibility, star on the decision's selection

Rules
-----
* Rendering only: nothing here touches the simulator, a voxel map or a solver.
  No Isaac / omni / Open3D import, and no GT field is read (the world model has
  none to begin with).
* Missing input never becomes fake data.  A missing array produces an empty axis
  carrying an explicit ``unavailable`` / ``no_points`` / ``no_candidates``
  marker, and the reason is recorded in :attr:`AttachmentRenderer.last_notes`.
* Returned paths are *relative to the project root* so they can be stored in
  JSON.  :attr:`AttachmentRenderer.last_titles` keeps the exact title text of
  each image for tests and for provenance checks.
* ``matplotlib.use("Agg")`` is selected before ``pyplot`` is imported, so no
  window is ever opened.  DPI is clamped to at least 140.
"""

from __future__ import annotations

import os
import struct
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

#: The snapshot module is written by another work stream.  Until it lands, a
#: field-identical local stand-in keeps this module importable; the origin is
#: exposed through :func:`attachment_ref_origin` so callers can see which one is
#: in use.
_REF_IMPORT_ERROR: str | None = None
try:  # pragma: no cover - exercised by whichever state the tree is in
    from .snapshot import AttachmentRef
except Exception as exc:  # noqa: BLE001 - the file may still be mid-write
    _REF_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

    @dataclass(frozen=True)
    class AttachmentRef:  # type: ignore[no-redef]
        """Local stand-in for :class:`agent_harness.world.snapshot.AttachmentRef`."""

        kind: str
        path: str
        map_version: int
        evidence_version: int
        width: int
        height: int
        camera_pose_world_optical: tuple[tuple[float, ...], ...] | None = None
        timestamp_utc: str = ""

        def as_dict(self) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "kind": self.kind,
                "path": self.path,
                "map_version": int(self.map_version),
                "evidence_version": int(self.evidence_version),
                "width": int(self.width),
                "height": int(self.height),
                "timestamp_utc": self.timestamp_utc,
            }
            payload["camera_pose_world_optical"] = (
                None
                if self.camera_pose_world_optical is None
                else [list(row) for row in self.camera_pose_world_optical]
            )
            return payload


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_KINDS: tuple[str, ...] = (
    "rgb",
    "depth",
    "pointcloud_views",
    "completeness_heatmap",
    "reliability_heatmap",
    "environment_topdown",
    "candidate_distribution",
    "frontier_distribution",
)
KNOWN_KINDS = frozenset(DEFAULT_KINDS)

#: Same palette as ``scripts/plot_candidates_3views.py`` so the two figures agree.
SOURCE_COLOURS = {
    "reliability_review": "#1f77b4",
    "under_sampled_fill": "#ff7f0e",
    "direction_gap": "#2ca02c",
    "frontier_expand": "#d62728",
    "legacy": "#9467bd",
}
_FALLBACK_COLOURS = ("#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")

_MIN_DPI = 140
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: PatchSummary field holding each family's score.
PATCH_SCORE_FIELDS = {
    "completeness": "completeness_score",
    "reliability": "reliability_score",
}
_EVIDENCE_METRIC_NAMES = {
    "completeness": "completeness_score",
    "reliability": "reliability_score",
}


# --------------------------------------------------------------------------- #
# tolerant accessors
# --------------------------------------------------------------------------- #
def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping or an object, without assuming either."""

    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_xyz(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size < 3 or not np.all(np.isfinite(arr[:3])):
        return None
    return arr[:3].copy()


def _as_points(value: Any) -> np.ndarray:
    """Return a finite ``(N, 3)`` array; an unusable input becomes ``(0, 3)``."""

    if value is None:
        return np.zeros((0, 3), dtype=np.float64)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return np.zeros((0, 3), dtype=np.float64)
    arr = arr[:, :3]
    return arr[np.all(np.isfinite(arr), axis=1)]


def _as_pose_translation(value: Any) -> np.ndarray | None:
    """Translation of a 4x4 pose, if one is present."""

    if value is None:
        return None
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return None
    return matrix[:3, 3].copy()


def _subsample(count: int, cap: int) -> np.ndarray:
    """Evenly spaced, de-duplicated indices covering the whole input."""

    if count <= 0:
        return np.zeros(0, dtype=np.int64)
    if count <= cap:
        return np.arange(count, dtype=np.int64)
    return np.unique(np.linspace(0, count - 1, cap).round().astype(np.int64))


def _sanitize_tag(text: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-+") else "_" for ch in str(text))
    return cleaned.strip("_") or ""


def attachment_filename(kind: str, map_version: int, tag: str) -> str:
    """``<kind>_map<NNNN>_<tag>.png`` -- the only naming scheme used."""

    return f"{kind}_map{int(map_version):04d}_{tag}.png"


def build_title(kind: str, map_version: int, evidence_version: int, tag: str) -> str:
    """Title line shared by every image (versions are mandatory in it)."""

    return (
        f"{kind} | map_v{int(map_version):04d} | "
        f"evidence_v{int(evidence_version):04d} | snapshot={tag}"
    )


def attachment_ref_origin() -> str:
    """Where :class:`AttachmentRef` came from (real snapshot module or fallback)."""

    if _REF_IMPORT_ERROR is None:
        return "agent_harness.world.snapshot"
    return f"local fallback ({_REF_IMPORT_ERROR})"


def _relative_path(path: Path) -> str:
    """Project-root-relative POSIX path; never an absolute path."""

    target = os.path.abspath(str(path))
    try:
        rel = os.path.relpath(target, str(PROJECT_ROOT))
    except ValueError:
        # output_dir lives on another drive (temp dirs in tests do this).  The
        # path is still kept relative -- anchored at that drive -- and flagged,
        # because a drive-less path cannot resolve against the project root.
        warnings.warn(
            f"attachment output is outside the project drive: {target}; "
            "returning a drive-relative path",
            RuntimeWarning,
            stacklevel=3,
        )
        rel = os.path.relpath(target, Path(target).anchor or os.sep)
    return Path(rel).as_posix()


def _png_size(path: Path) -> tuple[int, int]:
    """Width/height straight from the PNG IHDR chunk."""

    with open(path, "rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != _PNG_SIGNATURE:
        raise ValueError(f"not a PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _evidence_patches(evidence: Any) -> dict[str, Any]:
    """Index an evidence payload (sidecar mapping or snapshot object) by patch id."""

    entries = _get(evidence, "patches", None)
    if not entries:
        return {}
    indexed: dict[str, Any] = {}
    for entry in entries:
        patch_id = _get(entry, "patch_id", None)
        if patch_id:
            indexed[str(patch_id)] = entry
    return indexed


def _as_score(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _evidence_value(entry: Any, family: str, metric: str) -> float | None:
    if entry is None:
        return None
    family_payload = _get(entry, family, None)
    if family_payload is not None:
        metric_payload = (
            family_payload.get(metric)
            if isinstance(family_payload, Mapping)
            else getattr(family_payload, metric, None)
        )
        if metric_payload is not None:
            value = (
                metric_payload.get("value")
                if isinstance(metric_payload, Mapping)
                else getattr(metric_payload, "value", None)
            )
            return _as_score(value)
    getter = getattr(entry, "value", None)  # PatchEvidence-style accessor
    if callable(getter):
        try:
            return _as_score(getter(family, metric))
        except Exception:  # noqa: BLE001 - an exotic payload must not break rendering
            return None
    return None


def patch_scores(
    world: Any, family: str = "completeness", evidence: Any = None
) -> tuple[dict[str, Any], ...]:
    """Per-patch centroid and score, filling gaps from the evidence payload.

    Returns one dict per patch with ``patch_id``, ``centroid`` (``np.ndarray`` or
    ``None``), ``score`` (``float`` or ``None``) and ``status``.
    """

    if family not in PATCH_SCORE_FIELDS:
        raise ValueError(f"unknown patch score family {family!r}")
    field = PATCH_SCORE_FIELDS[family]
    metric = _EVIDENCE_METRIC_NAMES[family]
    evidence_index = _evidence_patches(evidence)

    rows: list[dict[str, Any]] = []
    for patch in _get(_get(world, "target", None), "patches", ()) or ():
        patch_id = str(_get(patch, "patch_id", "") or "")
        score = _get(patch, field, None)
        if score is not None:
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = None
            else:
                if not np.isfinite(score):
                    score = None
        if score is None and patch_id in evidence_index:
            score = _evidence_value(evidence_index[patch_id], family, metric)
        rows.append(
            {
                "patch_id": patch_id,
                "centroid": _as_xyz(_get(patch, "centroid_world_m", None)),
                "score": score,
                "status": str(_get(patch, "status", "") or ""),
            }
        )
    return tuple(rows)


def _candidate_records(pool: Any) -> list[Any]:
    if pool is None:
        return []
    if isinstance(pool, Mapping):
        candidates = pool.get("candidates")
    elif isinstance(pool, (list, tuple)):
        return list(pool)
    else:
        candidates = getattr(pool, "candidates", None)
    return [] if candidates is None else list(candidates)


def _candidate_position(candidate: Any) -> np.ndarray | None:
    """Where the candidate wants to look, falling back to where it wants to go."""

    for key in ("target_point_world", "target_point_m", "position_world_m"):
        position = _as_xyz(_get(candidate, key, None))
        if position is not None:
            return position
    for key in ("camera_pose_world_optical", "camera_pose_world", "base_pose_world"):
        position = _as_pose_translation(_get(candidate, key, None))
        if position is not None:
            return position
    return None


def _feasibility_label(feasible: Any) -> str:
    if feasible is True:
        return "feasible"
    if feasible is False:
        return "infeasible"
    return "unchecked"


_FEASIBILITY_MARKERS = ((True, "o"), (False, "x"), (None, "^"))


# --------------------------------------------------------------------------- #
# renderer
# --------------------------------------------------------------------------- #
class AttachmentRenderer:
    """Render the seven attachment kinds for one decision point."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        *,
        dpi: int = 140,
        max_points: int = 20000,
        max_candidates: int = 48,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.dpi = max(_MIN_DPI, int(dpi))
        self.max_points = max(1, int(max_points))
        self.max_candidates = max(1, int(max_candidates))
        #: kind -> reasons the image had to fall back (empty means fully drawn).
        self.last_notes: dict[str, tuple[str, ...]] = {}
        #: kind -> exact title text drawn on that image.
        self.last_titles: dict[str, str] = {}

    # -- public entry point -------------------------------------------------
    def render(
        self,
        *,
        world: Any,
        sensor: Any = None,
        evidence: Any = None,
        pool: Any = None,
        decision: Any = None,
        snapshot_id: str = "",
        map_version: int = 0,
        evidence_version: int = 0,
        kinds: Sequence[str] = DEFAULT_KINDS,
        points_xyz: Any = None,
        env_points_xyz: Any = None,
    ) -> tuple[AttachmentRef, ...]:
        """Write the requested kinds and return one ref per written file.

        ``map_version`` / ``evidence_version`` of 0 inherit the world's versions;
        ``snapshot_id`` empty falls back to ``step<NNN>`` so every filename is
        unique per decision point.  ``points_xyz`` is the target surface cloud
        (``(N, 3)``) and ``env_points_xyz`` the environment occupancy cloud; when
        omitted the corresponding image says so instead of inventing points.
        """

        if isinstance(kinds, str):
            kinds = (kinds,)

        resolved_map = int(map_version) if map_version else int(_get(world, "map_version", 0) or 0)
        resolved_evidence = (
            int(evidence_version)
            if evidence_version
            else int(_get(world, "evidence_version", 0) or 0)
        )
        step = int(_get(world, "decision_step", 0) or 0)
        tag = _sanitize_tag(snapshot_id) or f"step{step:03d}"

        ordered: list[str] = []
        for kind in kinds:
            if kind not in KNOWN_KINDS:
                warnings.warn(
                    f"unknown attachment kind {kind!r}; ignored (known: "
                    f"{', '.join(DEFAULT_KINDS)})",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            if kind not in ordered:
                ordered.append(kind)

        self.last_notes = {}
        self.last_titles = {}
        if not ordered:
            return ()

        self.output_dir.mkdir(parents=True, exist_ok=True)

        context = {
            "world": world,
            "sensor": sensor,
            "evidence": evidence,
            "pool": pool,
            "decision": decision,
            "points_xyz": points_xyz,
            "env_points_xyz": env_points_xyz,
            "map_version": resolved_map,
            "evidence_version": resolved_evidence,
            "tag": tag,
        }
        handlers = {
            "rgb": self._render_rgb,
            "depth": self._render_depth,
            "pointcloud_views": self._render_pointcloud_views,
            "completeness_heatmap": self._render_completeness_heatmap,
            "reliability_heatmap": self._render_reliability_heatmap,
            "environment_topdown": self._render_environment_topdown,
            "candidate_distribution": self._render_candidate_distribution,
            "frontier_distribution": self._render_frontier_distribution,
        }

        refs: list[AttachmentRef] = []
        for kind in ordered:
            try:
                path, notes = handlers[kind](context)
            finally:
                plt.close("all")
            width, height = _png_size(path)
            self.last_notes[kind] = tuple(notes)
            refs.append(
                self._make_ref(
                    kind=kind,
                    path=_relative_path(path),
                    map_version=resolved_map,
                    evidence_version=resolved_evidence,
                    width=width,
                    height=height,
                    camera_pose_world_optical=_camera_pose(world),
                    timestamp_utc=str(_get(world, "updated_utc", "") or ""),
                    snapshot_id=tag,
                    dpi=self.dpi,
                )
            )
        return tuple(refs)

    # -- shared helpers -----------------------------------------------------
    @staticmethod
    def _make_ref(**values: Any) -> AttachmentRef:
        """Build a ref, tolerating extra/missing optional fields on the import."""

        fields = getattr(AttachmentRef, "__dataclass_fields__", None)
        if fields:
            values = {key: value for key, value in values.items() if key in fields}
        return AttachmentRef(**values)

    def _save(self, fig: Any, kind: str, context: Mapping[str, Any]) -> Path:
        fig.canvas.draw()
        path = self.output_dir / attachment_filename(
            kind, context["map_version"], context["tag"]
        )
        fig.savefig(path, dpi=self.dpi)
        return path

    @staticmethod
    def _style_axes(ax: Any, xlabel: str, ylabel: str) -> None:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, color="#d9d9d9", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_aspect("equal", adjustable="datalim")

    def _titled(
        self,
        kind: str,
        context: Mapping[str, Any],
        subtitle: str,
        fig: Any,
    ) -> str:
        title = build_title(
            kind,
            context["map_version"],
            context["evidence_version"],
            context["tag"],
        )
        world = context["world"]
        origin = (
            f"episode={_get(world, 'episode_id', '') or '-'} "
            f"step={_get(world, 'decision_step', -1)} "
            f"utc={_get(world, 'updated_utc', '') or '-'}"
        )
        self.last_titles[kind] = title
        fig.suptitle(f"{title}\n{subtitle}\n{origin}", fontsize=9.5)
        return title

    @staticmethod
    def _placeholder(ax: Any, text: str) -> None:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="#b00020",
        )
        for spine in ax.spines.values():
            spine.set_color("#b00020")
            spine.set_linestyle("--")

    @staticmethod
    def _panel(ax: Any, label: str) -> None:
        ax.set_title(label, fontsize=9)

    # -- sensors ------------------------------------------------------------
    def _render_rgb(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        sensor = context["sensor"]
        fig, ax = plt.subplots(figsize=(8.6, 6.2), dpi=self.dpi, constrained_layout=True)
        rgb = _get(sensor, "rgb", None)
        notes: list[str] = []
        if rgb is None:
            notes.append("rgb_unavailable")
            ax.axis("off")
            self._placeholder(ax, "rgb_unavailable")
            subtitle = "no RGB frame supplied"
        else:
            image = np.asarray(rgb)
            if image.ndim == 2:
                ax.imshow(image, cmap="gray")
            elif image.ndim == 3 and image.shape[2] == 4:
                ax.imshow(image[:, :, :3])
            elif image.ndim == 3 and image.shape[2] >= 3:
                ax.imshow(image[:, :, :3])
            else:
                notes.append("rgb_unusable")
                ax.axis("off")
                self._placeholder(ax, "rgb_unavailable")
                subtitle = f"rgb shape {image.shape} is not an image"
                self._titled("rgb", context, subtitle, fig)
                return self._save(fig, "rgb", context), notes
            ax.axis("off")
            subtitle = f"rgb {image.shape[1]}x{image.shape[0]} px"
        self._titled("rgb", context, subtitle, fig)
        return self._save(fig, "rgb", context), notes

    def _render_depth(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        sensor = context["sensor"]
        depth = _get(sensor, "depth", None)
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=self.dpi, constrained_layout=True)
        notes: list[str] = []

        if depth is None:
            notes.append("depth_unavailable")
            self._placeholder(axes[0], "depth_unavailable")
            self._placeholder(axes[1], "depth_unavailable")
            subtitle = "no depth frame supplied"
        else:
            array = np.asarray(depth, dtype=np.float64)
            if array.ndim != 2:
                notes.append("depth_unusable")
                self._placeholder(axes[0], "depth_unavailable")
                self._placeholder(axes[1], "depth_unavailable")
                subtitle = f"depth shape {array.shape} is not 2-D"
            else:
                valid = np.isfinite(array) & (array > 0.0)
                values = array[valid]
                if values.size == 0:
                    notes.append("depth_all_invalid")
                    self._placeholder(axes[0], "depth_unavailable")
                    self._placeholder(axes[1], "depth_unavailable")
                    subtitle = "depth contains no finite positive samples"
                else:
                    lo = float(np.percentile(values, 1.0))
                    hi = float(np.percentile(values, 99.0))
                    if hi <= lo:
                        lo, hi = float(values.min()), float(values.max() + 1e-6)
                    shown = np.where(valid, array, np.nan)
                    axes[0].set_facecolor("#c8372d")
                    image = axes[0].imshow(shown, cmap="gray", vmin=lo, vmax=hi)
                    colorbar = fig.colorbar(image, ax=axes[0], shrink=0.82)
                    colorbar.set_label("depth [m]")
                    self._panel(axes[0], "depth (invalid pixels red)")
                    axes[0].set_xticks([])
                    axes[0].set_yticks([])

                    mask = valid.astype(np.float64)
                    axes[1].imshow(mask, cmap="gray", vmin=0.0, vmax=1.0)
                    axes[1].set_xticks([])
                    axes[1].set_yticks([])
                    self._panel(
                        axes[1],
                        f"valid mask ({100.0 * values.size / array.size:.1f}% valid)",
                    )
                    subtitle = (
                        f"depth {array.shape[1]}x{array.shape[0]} px, "
                        f"{values.size} valid samples, range {lo:.3f}-{hi:.3f} m"
                    )
        self._titled("depth", context, subtitle, fig)
        return self._save(fig, "depth", context), notes

    # -- point cloud --------------------------------------------------------
    def _render_pointcloud_views(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        points = _as_points(context["points_xyz"])
        fig = plt.figure(figsize=(20.0, 5.2), dpi=self.dpi, constrained_layout=True)
        axes = [fig.add_subplot(1, 4, index) for index in (1, 2, 3)]
        iso = fig.add_subplot(1, 4, 4, projection="3d")
        notes: list[str] = []
        views = (
            ("XY (top-down)", 0, 1, "x [m]", "y [m]"),
            ("XZ (side)", 0, 2, "x [m]", "z [m]"),
            ("YZ (front)", 1, 2, "y [m]", "z [m]"),
        )
        if points.shape[0] == 0:
            notes.append("no_points")
            for ax, view in zip(axes, views):
                ax.set_xlabel(view[3])
                ax.set_ylabel(view[4])
                self._panel(ax, view[0])
                self._placeholder(ax, "no_points")
            self._panel(iso, "isometric")
            iso.text2D(0.5, 0.5, "no_points", transform=iso.transAxes,
                       ha="center", va="center", fontsize=9, color="#666666")
            iso.set_axis_off()
            subtitle = "target surface points: no_points"
        else:
            indices = _subsample(points.shape[0], self.max_points)
            shown = points[indices]
            for ax, view in zip(axes, views):
                _, ix, iy, xlabel, ylabel = view
                ax.scatter(
                    shown[:, ix],
                    shown[:, iy],
                    s=1.2,
                    c="#2c6fbb",
                    alpha=0.55,
                    linewidths=0,
                )
                self._style_axes(ax, xlabel, ylabel)
                self._panel(ax, view[0])
            iso.scatter(
                shown[:, 0],
                shown[:, 1],
                shown[:, 2],
                s=1.0,
                c="#2c6fbb",
                alpha=0.45,
                linewidths=0,
            )
            iso.view_init(elev=24.0, azim=-58.0)
            iso.set_xlabel("x [m]")
            iso.set_ylabel("y [m]")
            iso.set_zlabel("z [m]")
            self._panel(iso, "isometric")
            subtitle = f"target surface points: {shown.shape[0]} / {points.shape[0]} shown"
        self._titled("pointcloud_views", context, subtitle, fig)
        return self._save(fig, "pointcloud_views", context), notes

    # -- evidence heatmaps --------------------------------------------------
    def _render_score_heatmap(
        self, context: Mapping[str, Any], family: str, cmap: str, label: str
    ) -> tuple[Path, list[str]]:
        kind = f"{family}_heatmap"
        rows = patch_scores(context["world"], family, context["evidence"])
        scored = [row for row in rows if row["score"] is not None and row["centroid"] is not None]
        missing = [row for row in rows if row["centroid"] is not None and row["score"] is None]
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), dpi=self.dpi, constrained_layout=True)
        notes: list[str] = []

        if not scored:
            notes.append("unavailable")
            for ax in axes:
                self._placeholder(ax, "unavailable")
            self._style_axes(axes[0], "x [m]", "y [m]")
            self._style_axes(axes[1], "x [m]", "z [m]")
            self._panel(axes[0], "XY (top-down)")
            self._panel(axes[1], "XZ (side)")
            subtitle = f"{label}: unavailable (patches={len(rows)})"
        else:
            scores = np.array([row["score"] for row in scored], dtype=np.float64)
            centroids = np.array([row["centroid"] for row in scored], dtype=np.float64)
            for ax, (ix, iy, xlabel, ylabel, title) in zip(
                axes,
                (
                    (0, 1, "x [m]", "y [m]", "XY (top-down)"),
                    (0, 2, "x [m]", "z [m]", "XZ (side)"),
                ),
            ):
                scatter = ax.scatter(
                    centroids[:, ix],
                    centroids[:, iy],
                    c=scores,
                    cmap=cmap,
                    norm=Normalize(vmin=0.0, vmax=1.0),
                    s=90,
                    edgecolors="#333333",
                    linewidths=0.4,
                )
                if missing:
                    ax.scatter(
                        [row["centroid"][ix] for row in missing],
                        [row["centroid"][iy] for row in missing],
                        marker="x",
                        c="#777777",
                        s=34,
                        linewidths=1.0,
                    )
                self._style_axes(ax, xlabel, ylabel)
                self._panel(ax, title)
            sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap)
            sm.set_array(np.zeros(0))
            colorbar = fig.colorbar(sm, ax=list(axes), shrink=0.85)
            colorbar.set_label(label)
            subtitle = (
                f"{label}: {len(scored)} scored, {len(missing)} without score "
                f"(mean {float(scores.mean()):.3f})"
            )
        self._titled(kind, context, subtitle, fig)
        return self._save(fig, kind, context), notes

    def _render_completeness_heatmap(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        return self._render_score_heatmap(
            context, "completeness", "RdYlGn", "completeness_score [0-1]"
        )

    def _render_reliability_heatmap(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        return self._render_score_heatmap(
            context, "reliability", "viridis", "reliability_score [0-1]"
        )

    def _render_frontier_distribution(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        """Surface vs free-unknown frontier bins as marker sizes on the target cloud."""

        kind = "frontier_distribution"
        world = context["world"]
        evidence = context["evidence"]
        target = _get(world, "target", None)
        frontiers = list(_get(target, "frontiers", ()) or ())
        surface_f = [bin_ for bin_ in frontiers if _get(bin_, "kind", "") != "free_unknown"]
        unknown_f = [bin_ for bin_ in frontiers if _get(bin_, "kind", "") == "free_unknown"]
        points = _as_points(context["points_xyz"])
        notes: list[str] = []
        if not frontiers:
            notes.append("no_frontier_bins")
        fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), dpi=self.dpi, constrained_layout=True)
        for ax, (ix, iy, xlabel, ylabel, title) in zip(
            axes,
            (
                (0, 1, "x [m]", "y [m]", "XY (top-down)"),
                (0, 2, "x [m]", "z [m]", "XZ (side)"),
                (1, 2, "y [m]", "z [m]", "YZ (side)"),
            ),
        ):
            if points.size:
                ax.scatter(points[:, ix], points[:, iy], s=1.5, c="#c9c9c9", alpha=0.7, linewidths=0)
            for bins, colour, label in (
                (surface_f, "#d62728", "surface frontier"),
                (unknown_f, "#1f77b4", "free-unknown frontier"),
            ):
                if not bins:
                    continue
                centroids = np.array(
                    [_get(bin_, "centroid_world_m", (0.0, 0.0, 0.0)) for bin_ in bins],
                    dtype=np.float64,
                )
                counts = np.array([float(_get(bin_, "count", 0) or 0) for bin_ in bins])
                sizes = 18.0 + 190.0 * counts / max(1.0, float(counts.max()))
                ax.scatter(
                    centroids[:, ix],
                    centroids[:, iy],
                    s=sizes,
                    c=colour,
                    alpha=0.85,
                    edgecolors="#222222",
                    linewidths=0.4,
                    label=label,
                )
            self._style_axes(ax, xlabel, ylabel)
            self._panel(ax, title)
        axes[0].legend(loc="best", fontsize=8)
        subtitle = (
            f"{len(frontiers)} frontier bins: {len(surface_f)} surface, {len(unknown_f)} "
            f"free-unknown (marker size ∝ voxel count)"
        )
        self._titled(kind, context, subtitle, fig)
        return self._save(fig, kind, context), notes

    # -- environment --------------------------------------------------------
    def _render_environment_topdown(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        world = context["world"]
        environment = _get(world, "environment", None)
        occupied = _as_points(context["env_points_xyz"])
        fig, ax = plt.subplots(figsize=(9.0, 7.6), dpi=self.dpi, constrained_layout=True)
        notes: list[str] = []

        drawn = 0
        if occupied.shape[0]:
            indices = _subsample(occupied.shape[0], self.max_points)
            shown = occupied[indices]
            ax.scatter(shown[:, 0], shown[:, 1], s=2.0, c="#4c4c4c", alpha=0.35, linewidths=0)
            drawn = shown.shape[0]
        elif occupied.shape[0] == 0:
            notes.append("env_points_unavailable")

        bounds_lo = _as_xyz(_get(environment, "bounds_lo_m", None))
        bounds_hi = _as_xyz(_get(environment, "bounds_hi_m", None))
        if bounds_lo is not None and bounds_hi is not None:
            ax.add_patch(
                Rectangle(
                    (bounds_lo[0], bounds_lo[1]),
                    bounds_hi[0] - bounds_lo[0],
                    bounds_hi[1] - bounds_lo[1],
                    fill=False,
                    edgecolor="#7f7f7f",
                    linestyle="--",
                    linewidth=1.0,
                    label="environment bounds XY",
                )
            )

        workspace_lo = _as_xyz(_get(environment, "workspace_bounds_lo_m", None))
        workspace_hi = _as_xyz(_get(environment, "workspace_bounds_hi_m", None))
        if workspace_lo is not None and workspace_hi is not None:
            ax.add_patch(
                Rectangle(
                    (workspace_lo[0], workspace_lo[1]),
                    workspace_hi[0] - workspace_lo[0],
                    workspace_hi[1] - workspace_lo[1],
                    fill=False,
                    edgecolor="#2ca02c",
                    linestyle="-",
                    linewidth=1.2,
                    label="workspace bounds XY",
                )
            )

        obstacle_lo = _as_xyz(_get(environment, "obstacle_bbox_lo_m", None))
        obstacle_hi = _as_xyz(_get(environment, "obstacle_bbox_hi_m", None))
        if obstacle_lo is not None and obstacle_hi is not None:
            ax.add_patch(
                Rectangle(
                    (obstacle_lo[0], obstacle_lo[1]),
                    obstacle_hi[0] - obstacle_lo[0],
                    obstacle_hi[1] - obstacle_lo[1],
                    fill=False,
                    edgecolor="#ff7f0e",
                    linestyle="-",
                    linewidth=1.4,
                    label="obstacle bbox XY",
                )
            )

        base = _as_xyz(_get(_get(world, "robot_sensor", None), "base_position_m", None))
        if base is not None:
            ax.scatter([base[0]], [base[1]], marker="^", s=160, c="#d62728", label="robot base")
            yaw = float(_get(_get(world, "robot_sensor", None), "base_yaw_rad", 0.0) or 0.0)
            ax.annotate(
                "",
                xy=(base[0] + 0.30 * np.cos(yaw), base[1] + 0.30 * np.sin(yaw)),
                xytext=(base[0], base[1]),
                arrowprops={"arrowstyle": "->", "color": "#d62728", "linewidth": 1.6},
            )
        else:
            notes.append("robot_base_unavailable")

        unknown_fraction = _get(environment, "unknown_fraction", None)
        lines = [
            f"res = {float(_get(environment, 'res_m', 0.0) or 0.0):.3f} m",
            (
                f"occupied = {int(_get(environment, 'occupied_voxels', 0) or 0)}"
                f"   free = {int(_get(environment, 'free_voxels', 0) or 0)}"
                f"   unknown = {int(_get(environment, 'unknown_voxels', 0) or 0)}"
            ),
            (
                "unknown_fraction = "
                + ("unavailable" if unknown_fraction is None else f"{float(unknown_fraction):.3f}")
            ),
            (
                f"obstacles = {int(_get(environment, 'obstacle_count', 0) or 0)}"
                f"   z band = {float(_get(environment, 'obstacle_z_lo_m', 0.0) or 0.0):.2f}"
                f"-{float(_get(environment, 'obstacle_z_hi_m', 0.0) or 0.0):.2f} m"
            ),
            (
                f"floor = {int(_get(environment, 'floor_voxels', 0) or 0)}"
                f"   elevated = {int(_get(environment, 'elevated_voxels', 0) or 0)}"
            ),
        ]
        footprint = _get(environment, "robot_footprint_radius_m", None)
        clearance = _get(environment, "target_clearance_m", None)
        lines.append(
            "footprint r = "
            + ("unavailable" if footprint is None else f"{float(footprint):.3f} m")
            + "   clearance = "
            + ("unavailable" if clearance is None else f"{float(clearance):.3f} m")
        )
        if drawn:
            lines.append(f"occupied points = {drawn} / {occupied.shape[0]} shown")
        else:
            lines.append("occupied points = unavailable")
        ax.text(
            0.015,
            0.985,
            "\n".join(lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.5,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
        )

        self._style_axes(ax, "x [m]", "y [m]")
        self._panel(ax, "environment occupancy (top-down, metres)")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles=handles, labels=labels, loc="lower right", fontsize=7, framealpha=0.9)
        subtitle = (
            f"environment layer v{int(_get(_get(environment, 'meta', None), 'version', 0) or 0):d}"
            f", occupied {int(_get(environment, 'occupied_voxels', 0) or 0)} voxels"
        )
        self._titled("environment_topdown", context, subtitle, fig)
        return self._save(fig, "environment_topdown", context), notes

    # -- candidates ---------------------------------------------------------
    def _render_candidate_distribution(self, context: Mapping[str, Any]) -> tuple[Path, list[str]]:
        world = context["world"]
        candidates = _candidate_records(context["pool"])
        decision = context["decision"]
        selected_id = _get(decision, "candidate_id", None)
        if selected_id is None:
            selected_id = _get(decision, "selected_candidate_id", None)
        selected_id = None if selected_id is None else str(selected_id)

        fig, ax = plt.subplots(figsize=(9.4, 7.8), dpi=self.dpi, constrained_layout=True)
        notes: list[str] = []

        records: list[dict[str, Any]] = []
        skipped = 0
        for candidate in candidates:
            position = _candidate_position(candidate)
            if position is None:
                skipped += 1
                continue
            source = str(_get(candidate, "candidate_source", "") or "unknown")
            feasibility = _get(candidate, "feasible", None)
            if feasibility is not None:
                feasibility = bool(feasibility)
            records.append(
                {
                    "id": str(_get(candidate, "candidate_id", "") or ""),
                    "position": position,
                    "source": source,
                    "feasible": feasibility,
                }
            )

        if skipped:
            notes.append(f"skipped_no_position={skipped}")

        if not records:
            notes.append("no_candidates")
            self._placeholder(ax, "no_candidates")
            self._panel(ax, "candidate targets (XY)")
            subtitle = f"candidate pool: 0 candidates (input {len(candidates)})"
        else:
            keep = _subsample(len(records), self.max_candidates)
            kept = [records[index] for index in keep]
            if selected_id is not None:
                selected_index = next(
                    (i for i, record in enumerate(records) if record["id"] == selected_id), None
                )
                if selected_index is not None and selected_index not in set(keep.tolist()):
                    kept = kept[:-1] + [records[selected_index]]

            groups: dict[tuple[str, Any], list[dict[str, Any]]] = {}
            for record in kept:
                groups.setdefault((record["source"], record["feasible"]), []).append(record)
            for (source, feasibility), group in groups.items():
                marker = dict(_FEASIBILITY_MARKERS)[feasibility]
                ax.scatter(
                    [record["position"][0] for record in group],
                    [record["position"][1] for record in group],
                    marker=marker,
                    s=46,
                    c=_source_colour(source),
                    edgecolors=None if marker == "x" else "#333333",
                    linewidths=0.4,
                    alpha=0.9,
                )

            selected = [record for record in kept if record["id"] == selected_id]
            if selected:
                ax.scatter(
                    [record["position"][0] for record in selected],
                    [record["position"][1] for record in selected],
                    marker="*",
                    s=320,
                    c="#111111",
                    edgecolors="white",
                    linewidths=0.9,
                )
            elif selected_id:
                notes.append("selected_not_in_pool")

            target_lo = _as_xyz(_get(_get(world, "target", None), "bounds_lo_m", None))
            target_hi = _as_xyz(_get(_get(world, "target", None), "bounds_hi_m", None))
            if target_lo is not None and target_hi is not None:
                ax.add_patch(
                    Rectangle(
                        (target_lo[0], target_lo[1]),
                        target_hi[0] - target_lo[0],
                        target_hi[1] - target_lo[1],
                        fill=False,
                        edgecolor="#7f7f7f",
                        linestyle="--",
                        linewidth=1.0,
                    )
                )

            base = _as_xyz(_get(_get(world, "robot_sensor", None), "base_position_m", None))
            if base is not None:
                ax.scatter([base[0]], [base[1]], marker="^", s=150, c="#d62728")

            counts = {"feasible": 0, "infeasible": 0, "unchecked": 0}
            for record in kept:
                counts[_feasibility_label(record["feasible"])] += 1
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker=marker,
                    color="none",
                    markerfacecolor="#333333",
                    markeredgecolor="#333333",
                    markersize=6,
                    label=_feasibility_label(feasibility),
                )
                for feasibility, marker in _FEASIBILITY_MARKERS
            ]
            handles += [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=_source_colour(source),
                    markeredgecolor="#333333",
                    markersize=6,
                    label=source,
                )
                for source in sorted({record["source"] for record in kept})
            ]
            if selected:
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="*",
                        color="none",
                        markerfacecolor="#111111",
                        markeredgecolor="white",
                        markersize=12,
                        label=f"selected {selected_id}",
                    )
                )
            ax.legend(handles=handles, loc="best", fontsize=7, framealpha=0.9, ncol=2)

            self._style_axes(ax, "x [m]", "y [m]")
            self._panel(ax, "candidate targets (XY, metres)")
            subtitle = (
                f"candidates {len(kept)} / {len(candidates)} shown, "
                f"feasible={counts['feasible']} infeasible={counts['infeasible']} "
                f"unchecked={counts['unchecked']}, selected={selected_id or 'none'}"
            )
        self._titled("candidate_distribution", context, subtitle, fig)
        return self._save(fig, "candidate_distribution", context), notes


def _source_colour(source: str) -> str:
    if source in SOURCE_COLOURS:
        return SOURCE_COLOURS[source]
    digest = sum(ord(char) for char in source)
    return _FALLBACK_COLOURS[digest % len(_FALLBACK_COLOURS)]


def _camera_pose(world: Any) -> tuple[tuple[float, ...], ...] | None:
    matrix = _get(_get(world, "robot_sensor", None), "camera_pose_world_optical", None)
    if matrix is None:
        return None
    try:
        array = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape != (4, 4) or not np.all(np.isfinite(array)):
        return None
    return tuple(tuple(float(value) for value in row) for row in array)


__all__ = [
    "DEFAULT_KINDS",
    "KNOWN_KINDS",
    "PROJECT_ROOT",
    "SOURCE_COLOURS",
    "AttachmentRef",
    "AttachmentRenderer",
    "attachment_filename",
    "attachment_ref_origin",
    "build_title",
    "patch_scores",
]
