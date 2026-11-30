"""Read-only physical-plausibility audit for the M5 aircraft_full episodes.

Question it answers: did any camera pose, arm joint or mobile base come into
contact with (or pass through) the aircraft during the recorded episodes?

Method
------
The GT mesh is a single-sided shell (not watertight, ~31k loose bodies), so
"inside the object" is undefined. Contact therefore shows up as the distance to
the surface collapsing to ~0. For every executed step this script measures:

* camera -> aircraft surface distance (directly recorded pose),
* every UR10e joint origin -> surface distance, after forward kinematics,
* mobile base -> each support-stand axis distance in the plane,
* the straight chord between consecutive camera poses (a *proxy* only: the arm
  does not travel in a straight line, so a low chord distance is not evidence
  of a pass-through).

The URDF chain does not include the arm's mounting offset on the chassis, so the
offset is fitted per episode from the recorded camera poses (base-frame constant)
and the residual spread is reported as the model error.

Known boundary: this harness has no continuous collision checking and records
poses per step, not per simulation tick. Step-level poses can be certified; the
continuous path cannot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
GT_DEFAULT = ROOT / "assets/aircraft_full/processed/aircraft_full.obj"
LIFT_M = 0.45
GRAZE_M = 0.02
MOUNT_M = 0.08  # camera offset beyond wrist_3
STAND_FRACS = (0.794, -0.550)  # stations used by make_aircraft_full_scene.py

EPISODES = {
    "D·DeepSeek": ROOT / "runs/m5_v2/m5_D_deepseek_aircraft_full_p0_control42b_20261129_215919",
    "D·GPT-6": ROOT / "runs/m5_v2/m5_D_gpt6_aircraft_full_p0_r1_20261130_033613",
    "H·DeepSeek": ROOT / "runs/m5_v2/m5_H_deepseek_aircraft_full_p0_smoke2_20261129_200508",
    "H·GPT-6": ROOT / "runs/m5_v2/m5_H_gpt6_aircraft_full_p0_gate1_20261129_222919",
}


def _chain():
    from rgbd_recon.robot.urdf_chain import load_ur10e_chain

    return load_ur10e_chain()


def joint_origins(chain, q: np.ndarray) -> np.ndarray:
    from rgbd_recon.robot.urdf_chain import _joint_origin

    t = np.eye(4)
    out = [t.copy()]
    i = 0
    for joint in chain.chain:
        t = t @ _joint_origin(joint)
        out.append(t.copy())
        if joint.type == "revolute":
            out.append(t @ chain._revolute_matrix(joint, float(q[i])))
            t = out[-1]
            i += 1
    return np.stack([m[:3, 3] for m in out])


def d_arm_steps(ep: Path):
    for frame_dir in sorted(p for p in ep.glob("frames/*") if p.is_dir()):
        rec = json.loads((frame_dir / "record.json").read_text(encoding="utf-8"))
        res = rec.get("action_result")
        if not res:
            continue
        yield (
            int(rec["frame"]),
            np.asarray(res["actual_camera_pose"]["translation_to_from_m"], float),
            np.asarray(res["actual_base_pose"]["matrix_to_from"], float),
            np.asarray(res["actual_arm_state_rad"], float),
        )


def h_arm_steps(ep: Path):
    runs = list((ep / "session" / "scan_session").glob("*/*"))
    if not runs:
        return
    for path in sorted(runs[0].glob("execution_results/*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("status") != "executed_ok":
            continue
        plan = rec["execution"].get("plan") or {}
        q = plan.get("q_goal_rad")
        base = plan.get("base_pose_world")
        cam = rec["execution"]["execution"].get("reached_camera_pose_world_optical")
        if q is None or base is None or cam is None:
            continue
        cam = np.asarray(cam, float)
        if cam.ndim == 2:
            cam = cam[:3, 3]
        base = np.asarray(base["matrix_to_from"] if isinstance(base, dict) else base, float)
        yield int(rec["execution"]["decision_step"]), cam, base, np.asarray(q, float)


def chord(a: np.ndarray, b: np.ndarray, n: int = 21) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n)[:, None]
    return a[None, :] * (1 - ts) + b[None, :] * ts


def audit(name: str, episode: Path, mesh: trimesh.Trimesh, chain, query) -> dict:
    steps = list((d_arm_steps if name.startswith("D·") else h_arm_steps)(episode))
    if not steps:
        return {"arm": name, "episode": episode.name, "steps": 0}

    mount = np.eye(4)
    mount[2, 3] = MOUNT_M
    offsets = []
    for _idx, cam, base, q in steps:
        predicted = (base @ chain.fk_matrix(q) @ mount)[:3, 3]
        offsets.append(base[:3, :3].T @ (cam - predicted))
    offset = np.mean(offsets, axis=0)
    spread = float(np.linalg.norm(np.std(offsets, axis=0)))

    cam_d, joint_d = [], []
    worst_joint = (-1, 9.9, -1)
    for idx, cam, base, q in steps:
        origins = joint_origins(chain, q) + offset
        world = (base @ np.hstack([origins, np.ones((len(origins), 1))]).T).T[:, :3]
        pts = np.vstack([cam[None, :], world])
        dist = np.linalg.norm(query.on_surface(pts)[0] - pts, axis=1)
        cam_d.append(float(dist[0]))
        joint_d.append(float(dist[1:].min()))
        if dist[1:].min() < worst_joint[1]:
            worst_joint = (idx, float(dist[1:].min()), int(np.argmin(dist[1:])))

    cams = np.asarray([s[1] for s in steps], float)
    path = np.vstack([chord(cams[i], cams[i + 1]) for i in range(len(cams) - 1)])
    path_d = np.linalg.norm(query.on_surface(path)[0] - path, axis=1)

    half_length = float(np.asarray(mesh.vertices, float)[:, 0].max() - LIFT_M * 0)  # x half extent
    stands = [(f * half_length, 0.0) for f in STAND_FRACS]
    base_clear = []
    for idx, _cam, base, _q in steps:
        bx, by, bz = base[0, 3], base[1, 3], base[2, 3]
        base_clear.append(min(float(np.hypot(bx - sx, by - sy)) for sx, sy in stands))

    return {
        "arm": name,
        "episode": episode.name,
        "steps": len(steps),
        "mount_offset_m": [round(float(v), 4) for v in offset],
        "mount_fit_spread_m": round(spread, 4),
        "camera_min_m": round(min(cam_d), 4),
        "camera_median_m": round(float(np.median(cam_d)), 4),
        "joint_min_m": round(min(joint_d), 4),
        "joint_min_step": worst_joint[0],
        "joint_min_index": worst_joint[2],
        "chord_min_m": round(float(path_d.min()), 4),
        "base_stand_min_m": round(min(base_clear), 4),
        "base_height_m": round(float(steps[0][2][2, 3]), 3),
        "graze_steps": {
            "camera": sum(1 for v in cam_d if v < GRAZE_M),
            "joints": sum(1 for v in joint_d if v < GRAZE_M),
            "chord": int((path_d < GRAZE_M).sum()),
            "base_stand": sum(1 for v in base_clear if v < 0.30),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=GT_DEFAULT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--episode", action="append", default=None,
                        help="name=path; omit to audit the four recorded episodes")
    args = parser.parse_args()

    mesh = trimesh.load(args.gt, force="mesh")
    mesh.apply_translation([0.0, 0.0, LIFT_M])
    query = trimesh.proximity.ProximityQuery(mesh)
    chain = _chain()

    targets = dict(EPISODES)
    if args.episode:
        targets = {}
        for item in args.episode:
            name, _, path = item.partition("=")
            targets[name] = Path(path)

    results = [audit(name, path, mesh, chain, query) for name, path in targets.items()]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
