"""M2-B4 independent base-motion test (no arm, no NBV, no GT).

Commands a straight segment and an in-place turn through the real wheel
drives, then reports measured displacement/yaw and tilt.  This is deliberately
separate from the scan episode so a base regression cannot be hidden by a
policy stop.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def tilt_deg(pose) -> float:
    up = np.asarray(pose.rotation, dtype=np.float64)[:, 2]
    return float(math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0)))))


def main() -> int:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 480})
    try:
        import isaacsim.core.experimental.utils.app as app_utils

        try:
            from m2b.mobile.base import DifferentialDrive, spawn_carter_base
            from m2b.mobile.kinematics import wheel_speeds_from_twist
        except BaseException:
            import traceback

            Path(r"D:\isaac\embodied_ai\runs\m2b4_base_motion_test.error.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            raise

        # The base app already has an empty /World stage; spawning the asset
        # references it there.  Do not call create_new_stage(): in some Isaac
        # 6.2 headless builds that closes the startup stage before our asset is
        # referenced, and the process exits silently.
        try:
            # The bare base app has no floor; add one so wheel contact (and tilt)
            # is meaningful.
            from isaacsim.core.experimental.objects import GroundPlane

            GroundPlane(
                "/World/Ground",
                sizes=6.0,
                positions=[[0.0, 0.0, 0.0]],
                colors="gray",
            )
            spawn_carter_base(spawn_xyz_m=(0.0, 0.0, 0.30), yaw_rad=0.0)
        except BaseException:
            import traceback

            Path(r"D:\isaac\embodied_ai\runs\m2b4_base_motion_test.error.txt").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            raise
        print("SPAWN_OK", flush=True)
        drive = DifferentialDrive(app)
        drive.initialize()
        print("INIT_OK", flush=True)
        app_utils.play(commit=True)
        drive.step(120)
        print("SETTLE_OK", flush=True)

        start = drive.read_pose()
        v = 0.25
        omega = 0.0
        left, right = wheel_speeds_from_twist(
            v, omega,
            wheel_radius_m=drive.config.wheel_radius_m,
            wheel_base_m=drive.config.wheel_base_m,
        )
        drive.set_wheel_velocity(left, right)
        drive.step(180)
        drive.stop()
        drive.step(20)
        after_straight = drive.read_pose()

        turn = drive.read_pose()
        left, right = wheel_speeds_from_twist(
            0.0, 0.5,
            wheel_radius_m=drive.config.wheel_radius_m,
            wheel_base_m=drive.config.wheel_base_m,
        )
        drive.set_wheel_velocity(left, right)
        drive.step(90)
        drive.stop()
        drive.step(20)
        after_turn = drive.read_pose()

        straight_m = float(
            np.linalg.norm(after_straight.translation[:2] - start.translation[:2])
        )
        turn_deg = float(
            math.degrees(
                math.atan2(
                    np.sin(_yaw(after_turn) - _yaw(turn)),
                    np.cos(_yaw(after_turn) - _yaw(turn)),
                )
            )
        )
        result = {
            "ok": True,
            "straight_distance_m": straight_m,
            "straight_expected_m": float(v * 3.0),
            "straight_tilt_deg": tilt_deg(after_straight),
            "turn_yaw_deg": turn_deg,
            "turn_tilt_deg": tilt_deg(after_turn),
            "updates": 120 + 180 + 20 + 90 + 20,
            "physics_dt_s": float(drive.physics_dt),
            "sim_time_s": float(drive.sim_time),
            "note": "independent of scan policy/GT; wheel drives only",
        }
        out = Path(r"D:\isaac\embodied_ai\runs\m2b4_base_motion_test.json")
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0
    except BaseException:
        import traceback

        Path(r"D:\isaac\embodied_ai\runs\m2b4_base_motion_test.error.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise
    finally:
        app.close()


def _yaw(pose) -> float:
    m = np.asarray(pose.rotation, dtype=np.float64)
    return float(math.atan2(m[1, 0], m[0, 0]))


if __name__ == "__main__":
    raise SystemExit(main())
