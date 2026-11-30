"""One ruler for every M5 reconstruction cloud.

Two arms, two GT objects, one set of thresholds: this script is the single place
where a cloud becomes numbers, so a comparison cannot silently use a different
GT sample set, a different voxel-grid origin or a different tolerance per arm.

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\evaluate_clouds.py \
        --episode runs\\m4_2\\m5_H_deepseek_chair_p0_gfix2_20261128_181435 \
        --object-id chair --out %TEMP%\\chair_H.json

    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\evaluate_clouds.py \
        --cloud runs\\m4_2\\m5_H_demo_surface.npz runs\\m4_2\\m5_D_demo_surface.npz \
        --object-id mug --out %TEMP%\\mug_HD.json

What it reports, and against what:

* ``recall_2cm`` / ``precision_2cm`` / ``f1_2cm`` / ``chamfer_l1_m`` and the two
  distance percentiles come from :func:`offline_eval.metrics.evaluate_cloud` --
  the same GT->cloud cKDTree and cloud->GT triangle distances every other M5
  evaluator uses. Nothing about distance is re-implemented here.
* ``recall_1pctL`` uses a threshold of ``0.01 * L`` where ``L`` is the GT mesh
  bounding-box diagonal, so the same tolerance means "1% of this object" for a
  0.3 m mug and a 1.7 m fuselage.
* ``voxel_recall`` / ``voxel_precision`` snap both sides to voxel **centres** on
  one grid: ``index = floor((p - origin) / res)``, and a voxel is the set of
  points sharing an index (its centre is ``origin + (index + 0.5) * res``). The
  GT samples and the cloud use the same ``origin`` and ``res``; a run that
  changed either is a different ruler, which is why both are written into every
  row.
* ``physics_violation_steps`` / ``physics_max_penetration_m`` /
  ``physics_available`` come from the passive per-step monitor's
  ``physics.jsonl`` at the episode root
  (``m2b/platform/physics_audit.py::audit_step``). This script only aggregates
  that log over the actions a cloud owns -- it never re-measures a distance, so
  both arms are judged by one detector. An episode without the log reports
  ``null`` and ``physics_available = False``, never ``0``;
  ``--require-physics`` turns a missing log into a hard error for the main
  tables. The log's ``step`` is an ``executed_action_ordinal`` (0-based count of
  dispatched actions, as the monitor writes it), which is *not* the cloud's
  ``step_K`` label; the bridge is the same actions axis
  ``scripts/evaluate_budget_curve.py`` uses (``K`` pre-action for D, the ``K``-th
  saved cloud post-action for H), resolved by
  :func:`physics_cloud_convention`.

Reproducibility: the GT samples come from
:func:`offline_eval.metrics.sample_gt_surface`, which pins seed ``0`` (the seed
is recorded in every row). Cloud subsampling, if any, also uses seed ``0``.
No timestamps or output paths enter the JSON, so scoring the same inputs twice
produces byte-identical files.

``git_commit`` is a metadata probe only (``git rev-parse HEAD`` in a subprocess
with a timeout); a missing ``.git`` -- this checkout has none -- is recorded as
``"unavailable"``, never invented.

The ``ruler`` also records the physics detector's parameters (``physics_detector``:
wall thickness, penetration tolerance, radius source), so a change of detector
is visible in every row instead of silently changing the meaning of a column.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any, Sequence

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#: GT paths and lifts live in one place; the budget-curve script owns the table.
from scripts.evaluate_budget_curve import GT_REGISTRY, cloud_convention  # noqa: E402

SCHEMA_VERSION = "m5.eval.clouds.1"
DEFAULT_VOXEL_SIZE_M = 0.005
DEFAULT_GT_SAMPLES = 8000
DEFAULT_SEED = 0
DEFAULT_MAX_POINTS = 0
#: Fixed tolerance the pre-registered tables use, in metres.
RECALL_TOLERANCE_M = 0.02
#: R@1%L: the scale-free tolerance, as a fraction of the GT diagonal.
SCALE_FRACTION = 0.01

#: Passive per-step physics log at the episode root, one JSON object per line,
#: written by the online monitor (``m2b/platform/physics_audit.py::audit_step``).
PHYSICS_FILENAME = "physics.jsonl"
#: Wall thickness the detector assumes for the target, in metres. The GT mesh is a
#: single-sided shell (not watertight), so "inside" is undefined and the audit
#: judges contact by the distance to the surface collapsing; there is no wall term.
PHYSICS_WALL_M = 0.0
#: Numerical tolerance the detector applies to a computed penetration, in metres.
PHYSICS_EPS_M = 0.005
#: Where the nominal UR10e link radii come from (shoulder 0.11 / elbow 0.08 /
#: forearm 0.055 / wrist 0.045-0.05 m, as recorded in
#: ``docs/M5_PHYSICAL_AUDIT_20261130.md``). The offline ruler does not re-derive
#: them: it reads the numbers the monitor already wrote.
PHYSICS_RADII_SOURCE = "m2b/platform/physics_audit.py"
#: What the monitor's ``step`` field counts: the 0-based ordinal of the actions
#: the simulator actually dispatched (``step_source`` in every log line). It is
#: not the cloud's ``step_K`` label, so a cloud is mapped through the actions
#: axis, never by comparing the two labels directly.
PHYSICS_STEP_AXIS = "executed_action_ordinal"

CSV_NAME_SUFFIX = ".csv"


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: Any) -> str:
    """sha256 of the array bytes actually scored (float64, C order)."""

    import numpy as np

    values = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    return hashlib.sha256(values.tobytes()).hexdigest()


def git_commit() -> str:
    """Best-effort HEAD hash; ``"unavailable"`` when there is no git checkout."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    value = (result.stdout or "").strip()
    if result.returncode != 0 or not value:
        return "unavailable"
    return value


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def gt_diagonal_m(mesh) -> float:
    """Bounding-box diagonal of the GT mesh, in metres (the ``L`` of R@1%L)."""

    import numpy as np

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    return float(np.linalg.norm(bounds[1] - bounds[0]))


def scale_tolerance_m(mesh, fraction: float = SCALE_FRACTION) -> float:
    """Tolerance equal to ``fraction`` of the GT diagonal (metres)."""

    if fraction <= 0.0:
        raise ValueError(f"fraction must be positive, got {fraction}")
    return float(fraction) * gt_diagonal_m(mesh)


def tolerance_label(tolerance_m: float) -> str:
    """The key ``evaluate_cloud`` uses for this tolerance."""

    return f"{float(tolerance_m):g}m"


def subsample(points: Any, max_points: int, *, seed: int = DEFAULT_SEED) -> Any:
    """Deterministic subset of at most ``max_points`` points (sorted indices)."""

    import numpy as np

    values = np.asarray(points, dtype=np.float64)
    limit = int(max_points)
    if limit <= 0 or values.shape[0] <= limit:
        return values
    rng = np.random.default_rng(int(seed))
    keep = rng.choice(values.shape[0], size=limit, replace=False)
    return values[np.sort(keep)]


def _as_voxel_index(points: Any, origin: Any, voxel_size: float) -> Any:
    import numpy as np

    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.floor((values - np.asarray(origin, dtype=np.float64).reshape(3)) / float(voxel_size)).astype(
        np.int64
    )


def voxel_recall_precision(
    cloud_points: Any,
    gt_points: Any,
    *,
    origin: Sequence[float],
    voxel_size: float,
) -> dict[str, Any]:
    """Voxel recall/precision with both sides snapped to voxel centres.

    ``index = floor((p - origin) / voxel_size)``; a voxel is identified by that
    index, i.e. by its centre ``origin + (index + 0.5) * voxel_size``. Both sides
    must share ``origin`` and ``voxel_size`` -- the caller passes one value, so
    they cannot drift apart.

    An empty cloud has recall ``0.0`` (it covers no GT voxel) and precision
    ``None`` (no predicted voxel exists to be right or wrong), never ``0``.
    """

    import numpy as np

    res = float(voxel_size)
    if not res > 0.0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}")

    gt = np.asarray(gt_points, dtype=np.float64).reshape(-1, 3)
    if gt.shape[0] == 0:
        raise ValueError("gt_points is empty: voxel recall has no denominator")
    gt_index = _as_voxel_index(gt, origin, res)
    gt_keys = np.unique(gt_index, axis=0)

    cloud = np.asarray(cloud_points, dtype=np.float64).reshape(-1, 3)
    if cloud.shape[0] == 0:
        return {
            "voxel_recall": 0.0,
            "voxel_precision": None,
            "voxel_hit": 0,
            "voxel_gt_count": int(gt_keys.shape[0]),
            "voxel_cloud_count": 0,
        }

    cloud_keys = np.unique(_as_voxel_index(cloud, origin, res), axis=0)
    low = np.minimum(gt_keys.min(axis=0), cloud_keys.min(axis=0))
    high = np.maximum(gt_keys.max(axis=0), cloud_keys.max(axis=0))
    dims = high - low + 1
    width = int(dims[0]) * int(dims[1]) * int(dims[2])
    if width >= 2**62:
        raise ValueError(
            f"voxel grid spans {width} cells at res={res} m: too large to key; "
            "pass a coarser --voxel-size"
        )
    stride = np.array([int(dims[1]) * int(dims[2]), int(dims[2]), 1], dtype=np.int64)
    gt_flat = np.unique(((gt_keys - low) @ stride).astype(np.int64))
    cloud_flat = np.unique(((cloud_keys - low) @ stride).astype(np.int64))
    hit = int(np.intersect1d(gt_flat, cloud_flat).size)
    return {
        "voxel_recall": float(hit) / float(gt_flat.size),
        "voxel_precision": float(hit) / float(cloud_flat.size),
        "voxel_hit": hit,
        "voxel_gt_count": int(gt_flat.size),
        "voxel_cloud_count": int(cloud_flat.size),
    }


# --------------------------------------------------------------------------- #
# cloud discovery
# --------------------------------------------------------------------------- #
def episode_clouds(episode: pathlib.Path) -> list[tuple[str, int | None, pathlib.Path]]:
    """``(label, step, path)`` for ``clouds/step_*.npz`` in one episode.

    ``initial.npz`` is deliberately not part of this list: the episode entry
    point is specified as the step clouds, and the 0-action frame belongs to the
    budget curve, not to the per-cloud ruler.
    """

    rows: list[tuple[str, int | None, pathlib.Path]] = []
    clouds = episode / "clouds"
    if not clouds.is_dir():
        return rows
    for path in sorted(clouds.glob("step_*.npz")):
        try:
            step = int(path.stem.split("_")[-1])
        except ValueError:
            step = None
        rows.append((f"{episode.name}/{path.stem}", step, path))
    return rows


def _load_points(path: pathlib.Path) -> Any:
    import numpy as np

    with np.load(path) as payload:
        if "points" not in payload:
            raise SystemExit(f"{path}: npz has no 'points' array")
        return np.asarray(payload["points"], dtype=np.float64)


# --------------------------------------------------------------------------- #
# physics audit (passive, per step)
# --------------------------------------------------------------------------- #
def load_physics_records(episode: pathlib.Path) -> list[dict[str, Any]] | None:
    """Per-step records from ``<episode>/physics.jsonl``; ``None`` if there is none.

    One JSON object per line, written by the online passive monitor
    (``m2b/platform/physics_audit.py::audit_step``): ``step``,
    ``camera_clear_m``, ``link_clear_m``, ``min_clear_m``, ``penetration_m``,
    ``violations`` (``part`` / ``clear_m`` / ``depth_m``) and
    ``n_surface_points``.  The offline ruler aggregates these numbers; it does
    not query the GT mesh for them, so both arms are judged by one detector.
    """

    path = episode / PHYSICS_FILENAME
    if not path.is_file():
        return None
    records: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        try:
            record = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{number}: not JSON ({exc})")
        if not isinstance(record, dict) or "step" not in record:
            raise SystemExit(f"{path}:{number}: no 'step' field")
        if isinstance(record["step"], bool) or not isinstance(record["step"], int):
            raise SystemExit(f"{path}:{number}: 'step' must be an integer, got {record['step']!r}")
        records.append(record)
    return records


def physics_cloud_convention(episode: pathlib.Path) -> tuple[str, str]:
    """``(convention, source)`` for this episode's ``clouds/step_*.npz`` labels.

    Reuses ``scripts/evaluate_budget_curve.py::cloud_convention`` -- the one place
    that knows the H arm writes post-action clouds (``clouds/initial.npz``) and
    the D arm pre-action ones (``direct_loop.json``). Hand-built episodes
    (diagnostics, tests) carry neither marker and would make that function refuse
    to guess; those fall back to ``pre_action`` -- where the label ``step_K`` is
    already the action count -- and the ruler records the fallback through
    ``physics_detector.cloud_convention_source``, so the guess stays visible.
    """

    try:
        return cloud_convention(episode), "auto"
    except SystemExit:
        return "pre_action", "fallback"


def physics_window(
    records: Sequence[dict[str, Any]], *, after_actions: int, actions: int
) -> list[dict[str, Any]]:
    """Records for executed-action ordinals in ``[after_actions, actions - 1]``.

    ``physics.jsonl`` labels each line with the ordinal of the action the
    simulator dispatched (``step_source = "executed_action_ordinal"``), which is
    one less than the number of actions the cloud then holds. The bridge is the
    actions axis ``scripts/evaluate_budget_curve.py`` already owns: a cloud with
    ``K`` actions (``K`` pre-action for D, the ``K``-th saved cloud post-action
    for H) was produced by ordinals ``0..K-1``. A cloud therefore owns the
    ordinals since the previous saved cloud, so an executed action that wrote no
    cloud is attributed to the next cloud instead of being dropped.
    """

    first = int(after_actions)
    last = int(actions) - 1
    return [record for record in records if first <= int(record["step"]) <= last]


def physics_columns(
    *, window: Sequence[dict[str, Any]] | None, available: bool
) -> dict[str, Any]:
    """The three physics columns of one row: null, never ``0``, when unmeasured.

    ``available=False`` means the episode has no usable ``physics.jsonl``;
    ``available=True`` with ``window=None`` means the log exists but this cloud's
    step could not be mapped (an unparsable ``step_*.npz`` name), so the values
    stay null while the column still says the audit is present.  A window with no
    records reports ``0`` violation steps and a ``null`` maximum penetration, so
    "nothing was recorded for these steps" stays visible in the max column.
    """

    if not available:
        return {
            "physics_violation_steps": None,
            "physics_max_penetration_m": None,
            "physics_available": False,
        }
    if window is None:
        return {
            "physics_violation_steps": None,
            "physics_max_penetration_m": None,
            "physics_available": True,
        }
    violation_steps = sum(1 for record in window if record.get("violations"))
    penetrations = [
        float(record["penetration_m"])
        for record in window
        if record.get("penetration_m") is not None
    ]
    return {
        "physics_violation_steps": int(violation_steps),
        "physics_max_penetration_m": max(penetrations) if penetrations else None,
        "physics_available": True,
    }


# --------------------------------------------------------------------------- #
# one cloud -> one row
# --------------------------------------------------------------------------- #
def snap_to_voxel_centres(points: Any, *, origin: Any, voxel_size: float) -> Any:
    """Snap every point to the centre of the cell it falls in.

    The H arm's cloud is fused voxel centres while the D arm's is raw
    accumulated points; snapping both to one grid is the cross-arm sensitivity
    control for that difference (``--snap-clouds``).  Duplicates are kept -- the
    distance metrics do not care and de-duplicating would silently change the
    precision denominator.
    """

    import numpy as np

    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3)
    base = np.asarray(origin, dtype=np.float64)
    index = np.floor((pts - base) / float(voxel_size))
    return base + (index + 0.5) * float(voxel_size)


def score_cloud(
    *,
    label: str,
    path: pathlib.Path | None,
    points: Any,
    step: int | None,
    mesh: Any,
    samples: Any,
    ruler: dict[str, Any],
    physics: dict[str, Any],
) -> dict[str, Any]:
    """Score one cloud and return a flat, self-describing row."""

    import numpy as np

    from offline_eval.metrics import evaluate_cloud

    scored = subsample(points, int(ruler["max_points"]))
    if ruler.get("cloud_preprocessing") == "voxel_centre":
        scored = snap_to_voxel_centres(
            scored, origin=ruler["voxel_origin_m"], voxel_size=float(ruler["voxel_size_m"])
        )
    point_count = int(np.asarray(scored).shape[0])
    tolerances = tuple(float(value) for value in ruler["tolerances_m"])
    metrics = evaluate_cloud(scored, mesh=mesh, samples=samples, tolerances=tolerances)
    scored_ok = metrics["recall"] is not None
    if scored_ok:
        two_cm = tolerance_label(RECALL_TOLERANCE_M)
        recall_2cm = metrics["recall"][two_cm]
        precision_2cm = metrics["precision"][two_cm]
        f1_2cm = metrics["f1"][two_cm]
        recall_scale = metrics["recall"][tolerance_label(ruler["tau_1pctL_m"])]
        chamfer_l1_m = None if metrics["chamfer"] is None else metrics["chamfer"]["l1_m"]
        gt_to_recon = metrics["distance"]["gt_to_recon"]
        recon_to_gt = metrics["distance"]["recon_to_gt"]
        gt_p50 = gt_to_recon["median_m"]
        gt_p90 = gt_to_recon["p90_m"]
        recon_p50 = recon_to_gt["median_m"]
        recon_p90 = recon_to_gt["p90_m"]
    else:
        # an empty cloud has no distances: null, never 0
        recall_2cm = precision_2cm = f1_2cm = recall_scale = chamfer_l1_m = None
        gt_p50 = gt_p90 = recon_p50 = recon_p90 = None
    voxels = voxel_recall_precision(
        scored, samples, origin=ruler["voxel_origin_m"], voxel_size=ruler["voxel_size_m"]
    )
    row: dict[str, Any] = {
        "label": label,
        "step": step,
        "source": "unavailable" if path is None else str(path),
        "points": point_count,
        "availability": "ok" if scored_ok else "empty_cloud",
        **physics,
        "recall_2cm": recall_2cm,
        "precision_2cm": precision_2cm,
        "f1_2cm": f1_2cm,
        "recall_1pctL": recall_scale,
        "tau_1pctL_m": float(ruler["tau_1pctL_m"]),
        "tau_2cm_m": RECALL_TOLERANCE_M,
        "chamfer_l1_m": chamfer_l1_m,
        "gt_to_recon_p50_m": gt_p50,
        "gt_to_recon_p90_m": gt_p90,
        "recon_to_gt_p50_m": recon_p50,
        "recon_to_gt_p90_m": recon_p90,
        **voxels,
        "cloud_sha256": sha256_array(scored),
        "npz_sha256": "unavailable" if path is None else sha256_file(path),
        "voxel_size_m": float(ruler["voxel_size_m"]),
        "voxel_origin_x": float(ruler["voxel_origin_m"][0]),
        "voxel_origin_y": float(ruler["voxel_origin_m"][1]),
        "voxel_origin_z": float(ruler["voxel_origin_m"][2]),
        "gt_samples": int(ruler["gt_samples"]),
        "seed": int(ruler["seed"]),
        "gt_sha256": ruler["gt_sha256"],
        "gt_diagonal_m": float(ruler["gt_diagonal_m"]),
        "gt_object_id": ruler["gt_object_id"],
        "gt_path": ruler["gt_path"],
        "gt_lift_m": float(ruler["gt_lift_m"]),
        "max_points": int(ruler["max_points"]),
        "git_commit": ruler["git_commit"],
        "metric_schema": str(metrics["schema_version"]),
    }
    return row


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cloud", nargs="+", help="explicit .npz clouds")
    source.add_argument("--episode", default=None, help="episode dir; scores clouds/step_*.npz")
    gt = parser.add_mutually_exclusive_group(required=True)
    gt.add_argument("--object-id", default=None, help=f"one of {sorted(GT_REGISTRY)}")
    gt.add_argument("--gt-mesh", default=None, help="GT mesh path (lift defaults to 0)")
    parser.add_argument(
        "--gt-lift",
        type=float,
        default=0.0,
        help="z lift for --gt-mesh (registry objects use their registered lift)",
    )
    parser.add_argument("--voxel-size", type=float, default=DEFAULT_VOXEL_SIZE_M)
    parser.add_argument(
        "--voxel-origin",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="voxel-grid origin (default: GT mesh bounds minimum)",
    )
    parser.add_argument("--gt-samples", type=int, default=DEFAULT_GT_SAMPLES)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="GT sampling seed; only 0 is supported so every arm shares the sample set",
    )
    parser.add_argument("--max-points", type=int, default=DEFAULT_MAX_POINTS)
    parser.add_argument(
        "--snap-clouds",
        action="store_true",
        help=(
            "snap cloud points to their voxel centres before scoring (cross-arm "
            "sensitivity: H stores fused centres, D stores raw points)"
        ),
    )
    parser.add_argument(
        "--require-physics",
        action="store_true",
        help=(
            "fail instead of writing null physics columns when the episode has no "
            "usable physics.jsonl (use for the main comparison tables)"
        ),
    )
    parser.add_argument("--out", required=True, help="JSON path; the CSV is written beside it")
    return parser


def _resolve_gt(args: argparse.Namespace) -> tuple[pathlib.Path, float, str]:
    if args.object_id:
        if args.object_id not in GT_REGISTRY:
            raise SystemExit(
                f"unknown --object-id {args.object_id!r}; known: {sorted(GT_REGISTRY)}"
            )
        relative, lift = GT_REGISTRY[args.object_id]
        return PROJECT_ROOT / relative, float(lift), str(args.object_id)
    path = pathlib.Path(args.gt_mesh).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"--gt-mesh is not a file: {path}")
    return path, float(args.gt_lift), ""


def main() -> int:
    args = _parser().parse_args()
    if int(args.seed) != DEFAULT_SEED:
        raise SystemExit(
            f"--seed {args.seed} is not supported: sample_gt_surface pins seed "
            f"{DEFAULT_SEED} and a per-arm seed would break the shared ruler"
        )
    if int(args.gt_samples) <= 0:
        raise SystemExit("--gt-samples must be positive")

    from offline_eval.metrics import load_gt_mesh, sample_gt_surface

    gt_path, lift, object_id = _resolve_gt(args)
    mesh = load_gt_mesh(gt_path, lift_m=lift)
    samples, sampling = sample_gt_surface(mesh, count=int(args.gt_samples))
    if int(sampling.get("seed") or DEFAULT_SEED) != DEFAULT_SEED:
        raise SystemExit(f"GT sampling used seed {sampling.get('seed')}, expected {DEFAULT_SEED}")

    origin = (
        [float(value) for value in args.voxel_origin]
        if args.voxel_origin is not None
        else [float(value) for value in mesh.bounds[0]]
    )
    tau_1pctL = scale_tolerance_m(mesh, SCALE_FRACTION)
    tolerances = sorted({RECALL_TOLERANCE_M, tau_1pctL})
    ruler = {
        "voxel_size_m": float(args.voxel_size),
        "voxel_origin_m": origin,
        "gt_samples": int(samples.shape[0]),
        "seed": DEFAULT_SEED,
        "gt_sha256": sha256_file(gt_path),
        "gt_diagonal_m": gt_diagonal_m(mesh),
        "gt_object_id": object_id,
        "gt_path": str(gt_path),
        "gt_lift_m": float(lift),
        "tau_1pctL_m": float(tau_1pctL),
        "tolerances_m": [float(value) for value in tolerances],
        "max_points": int(args.max_points),
        "git_commit": git_commit(),
        "voxelization": (
            "index = floor((p - origin) / voxel_size) on one grid shared by the GT "
            "samples and the cloud; a voxel is identified by its centre "
            "origin + (index + 0.5) * voxel_size"
        ),
        "metric_schema": "offline_eval.metrics.evaluate_cloud",
        "cloud_preprocessing": "voxel_centre" if args.snap_clouds else "raw",
        "physics_detector": {
            "wall_m": PHYSICS_WALL_M,
            "eps_m": PHYSICS_EPS_M,
            "radii_source": PHYSICS_RADII_SOURCE,
            "step_axis": PHYSICS_STEP_AXIS,
        },
    }

    physics_records: list[dict[str, Any]] | None = None
    physics_available = False
    if args.episode:
        episode = pathlib.Path(args.episode).expanduser().resolve()
        if not episode.is_dir():
            raise SystemExit(f"--episode is not a directory: {episode}")
        inputs = episode_clouds(episode)
        if not inputs:
            raise SystemExit(f"no clouds/step_*.npz under {episode}")
        # an empty file is "unmeasured", not a clean run: the columns stay null
        physics_records = load_physics_records(episode)
        physics_available = bool(physics_records)
    else:
        inputs = []
        for raw in args.cloud:
            path = pathlib.Path(raw).expanduser().resolve()
            if not path.is_file():
                raise SystemExit(f"--cloud is not a file: {path}")
            inputs.append((path.stem, None, path))
    if args.require_physics and not physics_available:
        if args.episode:
            raise SystemExit(
                f"--require-physics: {args.episode} has no usable {PHYSICS_FILENAME} "
                "(missing or empty); refusing to report physics columns as null"
            )
        raise SystemExit(
            f"--require-physics needs --episode: standalone --cloud files carry no "
            f"{PHYSICS_FILENAME}"
        )

    rows: list[dict[str, Any]] = []
    convention: str | None = None
    if physics_available:
        convention, convention_source = physics_cloud_convention(episode)
        ruler["physics_detector"]["cloud_convention"] = convention
        ruler["physics_detector"]["cloud_convention_source"] = convention_source
    previous_actions = 0
    for index, (label, step, path) in enumerate(inputs):
        if not physics_available:
            physics = physics_columns(window=None, available=False)
        elif step is None:
            physics = physics_columns(window=None, available=True)
        else:
            # the actions axis: pre-action D labels carry their own count, the H
            # arm's Nth saved cloud is N actions (``evaluate_budget_curve`` rule)
            actions = step if convention == "pre_action" else index + 1
            physics = physics_columns(
                window=physics_window(
                    physics_records, after_actions=previous_actions, actions=actions
                ),
                available=True,
            )
            previous_actions = max(previous_actions, actions)
        rows.append(
            score_cloud(
                label=label,
                path=path,
                points=_load_points(path),
                step=step,
                mesh=mesh,
                samples=samples,
                ruler=ruler,
                physics=physics,
            )
        )

    out = pathlib.Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": SCHEMA_VERSION, "ruler": ruler, "rows": rows}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = out.with_suffix(CSV_NAME_SUFFIX)
    fieldnames = list(rows[0]) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[clouds] {len(rows)} cloud(s) -> {out} and {csv_path.name}")
    print(
        f"{'label':<46}{'points':>8}{'R@2cm':>8}{'P@2cm':>8}{'F1':>8}"
        f"{'R@1%L':>8}{'chamfer_mm':>12}{'vox_R':>8}{'vox_P':>8}"
        f"{'phys_steps':>12}{'phys_max_mm':>13}"
    )
    for row in rows:
        print(
            f"{row['label']:<46}{row['points']:>8}"
            f"{_fmt(row['recall_2cm']):>8}{_fmt(row['precision_2cm']):>8}"
            f"{_fmt(row['f1_2cm']):>8}{_fmt(row['recall_1pctL']):>8}"
            f"{_fmt(row['chamfer_l1_m'], 1000.0):>12}"
            f"{_fmt(row['voxel_recall']):>8}{_fmt(row['voxel_precision']):>8}"
            f"{_int(row['physics_violation_steps']):>12}"
            f"{_fmt(row['physics_max_penetration_m'], 1000.0):>13}"
        )
    return 0


def _int(value: Any) -> str:
    return "n/a" if value is None else str(int(value))


def _fmt(value: Any, scale: float = 1.0) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * scale:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
