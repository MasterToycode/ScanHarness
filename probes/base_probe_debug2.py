import sys
from pathlib import Path
sys.path.insert(0, r"D:\isaac\embodied_ai")
from isaacsim import SimulationApp
PATH = Path(r"D:\isaac\embodied_ai\runs\base_probe_debug2.log")


def say(m):
    with PATH.open("a", encoding="utf-8") as f:
        f.write(m + "\n")
        f.flush()


PATH.write_text("start\n", encoding="utf-8")
app = SimulationApp({"headless": True, "width": 640, "height": 480})
say("boot")
try:
    from m2b.mobile.base import spawn_carter_base
    say("import")
    spawn_carter_base(spawn_xyz_m=(0, 0, 0.3), yaw_rad=0)
    say("spawn")
    app.update()
    say("update")
except BaseException:
    import traceback
    say(traceback.format_exc())
finally:
    app.close()
