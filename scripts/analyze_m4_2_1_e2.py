"""E2: commanded-vs-actual pose error from M4-2 decision logs and sessions.

The executor writes ``decisions/decision_NNNN_stepXXX.json`` with the planned
goal pose and the honest execution result.  This script measures the gap between
the *goal the backend was asked to reach* and the *pose actually reached*, plus
base/arm-level errors.  No Isaac, no GT.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib

import numpy as np

GROUPS = {
    "A0": "m4_2_A0_thinking_off_20261118_175425",
    "A1": "m4_2_A1_thinking_low_20261118_180243",
    "A2": "m4_2_A2_thinking_high_20261118_181824",
    "A3": "m4_2_A3_thinking_max_20261118_183811",
    "B0": "m4_2_B0_local_greedy_20261118_192936",
    "B1": "m4_2_B1_mock_agent_20261118_190534",
}


def _matrix(value) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, dict) and "matrix_to_from" in value:
        return np.asarray(value["matrix_to_from"], dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def _rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    cos = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _step_new_surface(episode_dir: pathlib.Path) -> dict[int, float]:
    path = episode_dir / "m4_2_loop.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(r["step"]): float(r.get("new_surface_voxels") or 0.0) for r in data.get("step_log") or []}


def collect(episode_dir: pathlib.Path, group: str):
    rows = []
    gains = _step_new_surface(episode_dir)
    for path in sorted((episode_dir / "decisions").glob("decision_*_step*.json")):
        step = int(path.stem.split("_step")[-1])
        payload = json.loads(path.read_text(encoding="utf-8"))
        outcome = payload.get("outcome") or {}
        plan = outcome.get("plan") or {}
        goal = plan.get("goal") or {}
        execution = outcome.get("execution") or {}
        detail = execution.get("detail") or {}
        commanded = _matrix(goal.get("pose_world_optical"))
        actual = _matrix(execution.get("reached_camera_pose_world_optical"))
        trans = rot = None
        if commanded is not None and actual is not None:
            trans = float(np.linalg.norm(commanded[:3, 3] - actual[:3, 3]))
            rot = _rotation_error_deg(commanded, actual)
        rows.append(
            {
                "group": group,
                "step": step,
                "status": outcome.get("status"),
                "action": outcome.get("action"),
                "candidate_id": outcome.get("candidate_id"),
                "commanded_camera_pose": "plan_goal" if commanded is not None else "missing",
                "translation_error_m": trans,
                "rotation_error_deg": rot,
                "honest_position_error_m": execution.get("position_error_m"),
                "base_error_m": detail.get("base_error_m"),
                "base_tilt_deg": detail.get("base_tilt_deg"),
                "base_yaw_error_deg": detail.get("base_yaw_error_deg"),
                "base_path_length_m": detail.get("base_path_length_m"),
                "arm_joint_error_rad": detail.get("arm_joint_error_rad"),
                "arm_reached": detail.get("arm_reached"),
                "plan_ik_error_m": (detail.get("arm_ik") or {}).get("position_error_m"),
                "fk_position_error_m": (detail.get("pose_diagnostics") or {}).get("fk_position_error_m"),
                "observation_valid": detail.get("observation_valid"),
                "honest_failures": ",".join(detail.get("honest_failures") or ()),
                "new_surface_voxels": gains.get(step),
            }
        )
    return rows


def _stats(values):
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "max": round(float(arr.max()), 6),
    }


def _spearman(x, y) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    xs = np.asarray([p[0] for p in pairs], dtype=np.float64)
    ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
    rx = np.argsort(np.argsort(xs)).astype(np.float64)
    ry = np.argsort(np.argsort(ys)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return round(float(rx @ ry / denom), 4) if denom else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs/m4_2")
    parser.add_argument("--out", default="runs/m4_2_1/e2")
    args = parser.parse_args()
    root = pathlib.Path(args.root)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_rows, summary = [], {}
    for group, episode_id in GROUPS.items():
        rows = collect(root / episode_id, group)
        all_rows.extend(rows)
        trans = [r["translation_error_m"] for r in rows]
        rot = [r["rotation_error_deg"] for r in rows]
        ok = [r for r in rows if r["status"] == "executed_ok"]
        summary[group] = {
            "episode_id": episode_id,
            "steps": len(rows),
            "executed_ok": len(ok),
            "failed": sum(1 for r in rows if r["status"] in {"execution_failed", "infeasible", "rejected"}),
            "translation_error_m": _stats(trans),
            "rotation_error_deg": _stats(rot),
            "base_error_m": _stats([r["base_error_m"] for r in rows]),
            "base_tilt_deg": _stats([r["base_tilt_deg"] for r in rows]),
            "base_yaw_error_deg": _stats([r["base_yaw_error_deg"] for r in rows]),
            "arm_joint_error_rad": _stats([r["arm_joint_error_rad"] for r in rows]),
            "plan_ik_error_m": _stats([r["plan_ik_error_m"] for r in rows]),
            "fk_position_error_m": _stats([r["fk_position_error_m"] for r in rows]),
            "over_2cm": sum(1 for v in trans if v is not None and v > 0.02),
            "over_5cm": sum(1 for v in trans if v is not None and v > 0.05),
            "over_5deg": sum(1 for v in rot if v is not None and v > 5.0),
            "invalid_observations": sum(1 for r in rows if r["observation_valid"] is False),
            "spearman_gain_vs_new_surface": _spearman(
                [r["new_surface_voxels"] for r in rows], [r["translation_error_m"] for r in rows]
            ),
        }

    with (out / "pose_steps.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    (out / "pose_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(GROUPS)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, key, title, unit in (
        (axes[0], "translation_error_m", "goal vs reached camera translation", "m"),
        (axes[1], "rotation_error_deg", "goal vs reached camera rotation", "deg"),
        (axes[2], "base_error_m", "base pose error (plan vs actual)", "m"),
    ):
        data = [[r[key] for r in all_rows if r["group"] == g and r[key] is not None] for g in groups]
        ax.boxplot(data, labels=groups, showfliers=True)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "pose_error_box.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 5))
    for g in groups:
        pts = [(r["translation_error_m"], r["new_surface_voxels"]) for r in all_rows if r["group"] == g]
        pts = [(a, b) for a, b in pts if a is not None and b is not None]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=26, label=g, alpha=0.8)
    ax.set_xlabel("goal-vs-reached camera translation error [m]")
    ax.set_ylabel("new surface voxels in that step")
    ax.set_title("execution error vs reconstruction gain")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pose_error_vs_gain.png", dpi=140)
    plt.close(fig)

    for g, s in summary.items():
        print(g, "steps", s["steps"], "ok", s["executed_ok"], "fail", s["failed"],
              "| trans med/p90", (s["translation_error_m"] or {}).get("median"),
              (s["translation_error_m"] or {}).get("p90"),
              "| rot p90", (s["rotation_error_deg"] or {}).get("p90"),
              "| over5cm", s["over_5cm"], "| invalid", s["invalid_observations"],
              "| rho(gain,err)", s["spearman_gain_vs_new_surface"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
