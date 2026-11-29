"""R1: per-physics-tick base attitude recorder.

The frozen motion stack (``m2b/**``) only traces ``base_x/base_y/base_yaw`` and
drops tilt, which is exactly the signal the 2026-11-21 forensics needed.  Rather
than edit the frozen files, this recorder wraps one tick source at the adapter
boundary:

1. ``simulator._inner.app.update`` - one sample per physics tick (preferred);
2. ``simulator._inner.robot.world_from_base`` - sampled whenever the motion
   stack asks for the base pose (fallback, still several samples per motion).

Sampling never raises into the simulation: a broken pose is reported as an empty
tilt value and the episode continues.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .motion_safety import tilt_deg, yaw_deg

CSV_HEADER = "sample,monotonic_s,source,x_m,y_m,z_m,yaw_deg,tilt_deg"


def _csv_number(value: float | None) -> str:
    return "nan" if value is None else f"{float(value):.6f}"


class BaseAttitudeRecorder:
    """Records ``(x, y, z, yaw, tilt)`` of the base for every tick it can see."""

    def __init__(self, path: str | Path, *, episode_id: str = "", source: str = "mobile_base") -> None:
        self.path = Path(path)
        self.episode_id = str(episode_id)
        self.source = str(source)
        self.rows: list[dict[str, Any]] = []
        self.mode: str | None = None
        self._inner: Any = None
        self._robot: Any = None
        self._restore: tuple[Any, str, Any] | None = None

    # ------------------------------------------------------------- lifecycle
    def attach(self, simulator: Any) -> str:
        inner = getattr(simulator, "_inner", simulator)
        self._inner = inner
        app = getattr(inner, "app", None)
        if app is not None:
            try:
                original = app.update
                recorder = self

                def wrapped_update(*args: Any, **kwargs: Any) -> Any:
                    result = original(*args, **kwargs)
                    recorder._sample()
                    return result

                app.update = wrapped_update
                self._restore = (app, "update", original)
                self.mode = "app_update"
                return self.mode
            except Exception:  # noqa: BLE001 - pybind/hosted objects may refuse
                self._restore = None

        robot = getattr(inner, "robot", None)
        if robot is None:
            raise RuntimeError(
                "motion trace: the robot is not spawned yet; attach after the first reset"
            )
        self._robot = robot
        original = robot.world_from_base
        recorder = self

        def wrapped_world_from_base() -> Any:
            pose = original()
            recorder._sample(pose)
            return pose

        self._robot.world_from_base = wrapped_world_from_base
        self._restore = (self._robot, "world_from_base", original)
        self.mode = "world_from_base"
        return self.mode

    def detach(self) -> dict[str, Any]:
        if self._restore is not None:
            target, name, original = self._restore
            try:
                setattr(target, name, original)
            except Exception:  # noqa: BLE001 - best effort, never crash teardown
                pass
            self._restore = None
        return self.summary()

    def save(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [CSV_HEADER]
        for row in self.rows:
            lines.append(
                "{sample},{monotonic_s:.6f},{source},{x_m:.9f},{y_m:.9f},{z_m:.9f},{yaw},{tilt}".format(
                    sample=row["sample"],
                    monotonic_s=row["monotonic_s"],
                    source=row["source"],
                    x_m=row["x_m"],
                    y_m=row["y_m"],
                    z_m=row["z_m"],
                    yaw=_csv_number(row["yaw_deg"]),
                    tilt=_csv_number(row["tilt_deg"]),
                )
            )
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return self.path

    # ---------------------------------------------------------------- sample
    def _sample(self, pose: Any = None) -> None:
        robot = self._robot if self._robot is not None else getattr(self._inner, "robot", None)
        if robot is None:
            return
        if pose is None:
            try:
                pose = robot.world_from_base()
            except Exception:  # noqa: BLE001 - sampling must never break a tick
                return
        try:
            getter = getattr(pose, "matrix", None)
            matrix = np.asarray(getter() if callable(getter) else pose, dtype=np.float64)
            if matrix.shape != (4, 4):
                return
            x, y, z = (float(v) for v in matrix[:3, 3])
            yaw = yaw_deg(pose)
            tilt = tilt_deg(pose)
        except Exception:  # noqa: BLE001
            return
        self.rows.append(
            {
                "sample": len(self.rows) + 1,
                "monotonic_s": float(time.monotonic()),
                "source": self.source,
                "x_m": x,
                "y_m": y,
                "z_m": z,
                "yaw_deg": yaw,
                "tilt_deg": tilt,
            }
        )

    def summary(self) -> dict[str, Any]:
        tilts = [float(row["tilt_deg"]) for row in self.rows if row["tilt_deg"] is not None]
        return {
            "mode": self.mode,
            "samples": len(self.rows),
            "path": str(self.path),
            "max_tilt_deg": max(tilts) if tilts else None,
            "first_tilt_deg": tilts[0] if tilts else None,
            "last_tilt_deg": tilts[-1] if tilts else None,
        }


__all__ = ["BaseAttitudeRecorder", "CSV_HEADER"]
