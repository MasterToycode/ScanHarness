"""Build a synthetic candidate session from recorded executions (pose replay).

Used by ``collect_m4_2_1_frames.py`` to re-occupy the *executed* camera poses of
an episode whose policy (e.g. legacy greedy) never wrote a candidate pool.  The
script only reads the recorded session and writes a small replay directory; it
never touches the map, the simulator or the original Session.

Usage::

    python scripts/prepare_m4_2_1_pose_replay.py \
        --session runs/m4_2_session/scan_session/run_.../episode \
        --out runs/m4_2_1/replay/B0_poses
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


def _decision_files(session: pathlib.Path) -> list[pathlib.Path]:
    files = sorted((session / "decisions").glob("*.json"))
    return [p for p in files if "validation" not in p.name]


def _pose_matrix(pose: object) -> list[list[float]] | None:
    if isinstance(pose, dict):
        matrix = pose.get("matrix_to_from") or pose.get("matrix")
        if matrix is not None:
            return [[float(v) for v in row] for row in matrix]
        rotation = pose.get("rotation_to_from")
        translation = pose.get("translation_to_from_m")
        if rotation is not None and translation is not None:
            return [
                [float(rotation[0][0]), float(rotation[0][1]), float(rotation[0][2]), float(translation[0])],
                [float(rotation[1][0]), float(rotation[1][1]), float(rotation[1][2]), float(translation[1])],
                [float(rotation[2][0]), float(rotation[2][1]), float(rotation[2][2]), float(translation[2])],
                [0.0, 0.0, 0.0, 1.0],
            ]
    if isinstance(pose, list) and len(pose) == 4:
        return [[float(v) for v in row] for row in pose]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()

    session = pathlib.Path(args.session)
    if not session.is_absolute():
        session = (pathlib.Path(__file__).resolve().parents[1] / session).resolve()
    out = pathlib.Path(args.out)
    if not out.is_absolute():
        out = (pathlib.Path(__file__).resolve().parents[1] / out).resolve()

    entries: list[dict] = []
    for path in _decision_files(session):
        payload = json.loads(path.read_text(encoding="utf-8"))
        outcome = payload.get("outcome") or {}
        plan = outcome.get("plan") or {}
        goal = plan.get("goal") or {}
        camera_pose = _pose_matrix(goal.get("pose_world_optical"))
        base_pose = _pose_matrix(goal.get("base_pose_world"))
        if camera_pose is None:
            execution = outcome.get("execution") or {}
            camera_pose = _pose_matrix(execution.get("reached_camera_pose_world_optical"))
        if camera_pose is None:
            continue
        entries.append(
            {
                "decision_file": path.name,
                "candidate_id": f"replay_{path.stem}",
                "camera_pose_world_optical": camera_pose,
                "base_pose_world": base_pose,
                "standoff_m": float(goal.get("standoff_m") or 0.55),
            }
        )

    if not entries:
        # Fallback: world-state snapshots carry the pose the robot actually held.
        for path in sorted((session / "world_states").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            sensor = (payload.get("robot_sensor") or {}).get("camera") or {}
            camera_pose = _pose_matrix(sensor.get("pose_world_optical"))
            if camera_pose is None:
                continue
            entries.append(
                {
                    "decision_file": path.name,
                    "candidate_id": f"replay_{path.stem}",
                    "camera_pose_world_optical": camera_pose,
                    "base_pose_world": None,
                    "standoff_m": 0.55,
                }
            )

    entries = entries[: max(1, args.limit)]
    if not entries:
        raise SystemExit(f"no replayable poses in {session}")

    candidates_dir = out / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    for stale in candidates_dir.glob("candidates_s*.json"):
        stale.unlink()
    for index, entry in enumerate(entries):
        pool = {
            "candidates": [
                {
                    "candidate_id": entry["candidate_id"],
                    "source": "pose_replay",
                    "standoff_m": entry["standoff_m"],
                    "camera_pose_world_optical": entry["camera_pose_world_optical"],
                    "base_pose_world": entry["base_pose_world"],
                    "target_patch_ids": [],
                    "target_frontier_ids": [],
                    "target_region_ids": [],
                    "motion_cost": 0.0,
                    "path_length_m": None,
                    "provenance": "pose_replay",
                    "quality_priority": 0.0,
                    "expected_information_gain": {},
                    "predicted_visibility_m2": None,
                    "predicted_observation_quality": None,
                    "rejection_reason": None,
                    "metadata": {"family": "local", "decision_file": entry["decision_file"]},
                    "motion_feasibility": {
                        "feasible": True,
                        "reason": "originally_executed",
                        "collision_status": "path_and_ik_feasible",
                    },
                }
            ],
            "count": 1,
            "episode_id": session.name,
            "map_version": index,
            "pool": "pose_replay",
            "run_id": "m4_2_1_pose_replay",
        }
        (candidates_dir / f"candidates_s{index:04d}.json").write_text(
            json.dumps(pool, indent=2), encoding="utf-8"
        )
    print(f"wrote {len(entries)} replay steps -> {candidates_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
