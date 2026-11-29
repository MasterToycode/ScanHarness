"""Debug base probe: print each bootstrap step to a file."""
from __future__ import annotations
import traceback
from pathlib import Path

LOG = Path(r"D:\isaac\embodied_ai\runs\base_probe_debug.log")


def say(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
        fh.flush()


def main() -> int:
    LOG.write_text("start\n", encoding="utf-8")
    try:
        from isaacsim import SimulationApp
        say("import app")
        app = SimulationApp({"headless": True, "width": 640, "height": 480})
        say("boot")
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        say(f"stage={stage}")
        from m2b.mobile.base import spawn_carter_base
        say("import base")
        spawn_carter_base(spawn_xyz_m=(0.0, 0.0, 0.30), yaw_rad=0.0)
        say("spawn")
        app.update()
        say("update")
        app.close()
        say("closed")
        return 0
    except BaseException:
        say(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
