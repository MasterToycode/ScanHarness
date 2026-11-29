"""Data access for the M4-2.1 visualisation (offline; GT is read here only).

The six final surface clouds were produced by the M4-2 ablation runs.  This
module only reads them plus the shared offline evaluator; it never touches the
online stack and never starts Isaac.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # allow ``python scripts/render_m4_2_1.py``
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_GT = PROJECT_ROOT / "assets" / "aircraft_fuselage_s3_gt.obj"
DEFAULT_GT_LIFT_M = 0.45
DEFAULT_GT_SAMPLES = 8000
DEFAULT_EVAL = PROJECT_ROOT / "runs" / "m4_2_ablation" / "evaluation" / "eval.json"
DEFAULT_OUT = PROJECT_ROOT / "runs" / "m4_2_1" / "viz"
SURFACE_DIR = PROJECT_ROOT / "runs" / "m4_2"

TOLERANCES_M = (0.01, 0.02, 0.04)
HEATMAP_CLAMP_M = 0.04
VIEWS = ("front", "back", "top", "bottom", "isometric")


@dataclass(frozen=True)
class Group:
    key: str
    label: str
    short: str
    stem: str


GROUPS = (
    Group("A0", "A0 thinking off", "A0 off", "A0_thinking_off"),
    Group("A1", "A1 thinking low", "A1 low", "A1_thinking_low"),
    Group("A2", "A2 thinking high", "A2 high", "A2_thinking_high"),
    Group("A3", "A3 thinking max", "A3 max", "A3_thinking_max"),
    Group("B0", "B0 local greedy", "B0 local", "B0_local_greedy"),
    Group("B1", "B1 mock agent", "B1 mock", "B1_mock_agent"),
)
GROUP_BY_KEY = {group.key: group for group in GROUPS}


def select_groups(spec: str | None) -> list[Group]:
    """Resolve a comma-separated ``A0,A1`` selector (default: all six)."""

    if not spec:
        return list(GROUPS)
    keys = [part.strip().upper() for part in spec.split(",") if part.strip()]
    unknown = [key for key in keys if key not in GROUP_BY_KEY]
    if unknown:
        raise SystemExit(
            f"unknown group(s): {', '.join(unknown)}; choose from {', '.join(GROUP_BY_KEY)}"
        )
    return [GROUP_BY_KEY[key] for key in keys]


def surface_npz(group: Group) -> Path:
    return SURFACE_DIR / f"m4_2_{group.stem}_surface.npz"


def load_cloud(group: Group) -> tuple[np.ndarray, int | None, Path]:
    """Load one final surface cloud and its map version."""

    path = surface_npz(group)
    if not path.is_file():
        raise SystemExit(f"surface cloud missing: {path}")
    with np.load(path) as data:
        points = np.asarray(data["points"], dtype=np.float64)
        version = int(np.asarray(data["map_version"]).reshape(-1)[0]) if "map_version" in data.files else None
    if points.ndim != 2 or points.shape[1] != 3:
        raise SystemExit(f"surface cloud must be (N, 3): {path} -> {points.shape}")
    return points, version, path


def load_eval_rows(eval_json: Path) -> dict[str, dict]:
    """Read the already-computed offline evaluation (one row per group)."""

    if not eval_json.is_file():
        raise SystemExit(
            f"eval.json missing: {eval_json}\n"
            "run scripts/evaluate_m4_2_runs.py first (GT is read only there and here)"
        )
    rows = json.loads(eval_json.read_text(encoding="utf-8"))
    by_group = {str(row.get("group")): row for row in rows}
    missing = [group.key for group in GROUPS if group.key not in by_group]
    if missing:
        raise SystemExit(f"eval.json has no row for: {', '.join(missing)}")
    return by_group


def load_gt(eval_json: Path, gt_path: Path, lift_m: float, sample_count: int):
    """Load the lifted GT mesh and the cached GT surface samples."""

    from offline_eval.metrics import load_gt_mesh, sample_gt_surface

    if not gt_path.is_file():
        raise SystemExit(f"GT mesh missing: {gt_path}")
    mesh = load_gt_mesh(gt_path, lift_m=lift_m)
    # Same cache the evaluator uses, so heatmaps and eval.json share samples.
    samples, meta = sample_gt_surface(
        mesh, count=sample_count, cache_path=eval_json.parent / "gt_samples_8000.npy"
    )
    return mesh, samples, meta


def distance_fields(points: np.ndarray, mesh, gt_samples: np.ndarray):
    """The two directed distances used by the heatmaps (same primitives as the evaluator)."""

    from offline_eval.metrics import closest_distance_to_samples, closest_points_on_mesh

    gt_to_recon = closest_distance_to_samples(gt_samples, points)
    recon_to_gt, _closest, _face_ids = closest_points_on_mesh(mesh, points)
    return gt_to_recon, recon_to_gt


def distance_stats(distances: np.ndarray) -> dict:
    distances = np.asarray(distances, dtype=np.float64)
    return {
        "count": int(distances.size),
        "mean_m": float(np.mean(distances)),
        "median_m": float(np.median(distances)),
        "p90_m": float(np.percentile(distances, 90)),
        "max_m": float(np.max(distances)),
        "above_clamp_count": int(np.count_nonzero(distances > HEATMAP_CLAMP_M)),
        "above_clamp_fraction": float(np.count_nonzero(distances > HEATMAP_CLAMP_M)) / float(distances.size),
    }


def srgb_to_linear(rgb):
    """Convert sRGB [0, 1] to the linear colour Open3D's renderer expects."""

    arr = np.asarray(rgb, dtype=np.float64)
    srgb = arr[..., :3]
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    if arr.shape[-1] == 4:
        linear = np.concatenate([linear, arr[..., 3:]], axis=-1)
    return linear
