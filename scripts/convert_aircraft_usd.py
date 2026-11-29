"""Convert the Blender-exported fuselage OBJ to USD with Isaac's asset converter.

Run with:
    D:\\isaac\\sim62\\Scripts\\python.exe scripts\\convert_aircraft_usd.py
"""

from __future__ import annotations

import asyncio
import json
import pathlib

ROOT = pathlib.Path(r"D:\isaac\embodied_ai")
INPUT = ROOT / "assets" / "aircraft_fuselage" / "processed" / "aircraft_fuselage_blender.obj"
OUTPUT_DIR = ROOT / "assets" / "aircraft_fuselage" / "isaac"
OUTPUT = OUTPUT_DIR / "aircraft_fuselage.usd"
REPORT = OUTPUT_DIR / "usd_validation.json"


def main() -> int:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        import omni.kit.asset_converter
        import omni.usd
        from pxr import Usd, UsdGeom

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if OUTPUT.exists():
            OUTPUT.unlink()

        context = omni.kit.asset_converter.AssetConverterContext()
        context.use_meter_as_world_unit = True
        context.single_mesh = True
        context.smooth_normals = True
        context.ignore_materials = False
        context.ignore_animations = True
        context.ignore_camera = True
        context.ignore_light = True
        context.create_world_as_default_root_prim = True
        context.merge_all_meshes = True
        # Keep the aircraft_local Z-up convention in the stage metadata.
        context.convert_stage_up_z = True
        context.convert_stage_up_y = False

        print("CONVERT_INPUT", INPUT)
        print("CONVERT_OUTPUT", OUTPUT)
        task = omni.kit.asset_converter.get_instance().create_converter_task(
            str(INPUT), str(OUTPUT), None, context
        )
        # The native converter starts inside wait_until_finished()/__aenter__;
        # polling is_finished() alone never starts it.
        success = asyncio.run(task.wait_until_finished())
        if not success:
            raise RuntimeError(f"converter failed: {task.get_error_message()}")
        if not OUTPUT.exists() or OUTPUT.stat().st_size == 0:
            raise RuntimeError(f"converter did not write output: {task.get_error_message()}")

        stage = Usd.Stage.Open(str(OUTPUT))
        if stage is None:
            raise RuntimeError("converted USD could not be opened")
        up_axis = UsdGeom.GetStageUpAxis(stage)
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        root = stage.GetDefaultPrim()
        if not root:
            root = stage.GetPseudoRoot()
        bbox = cache.ComputeWorldBound(root).ComputeAlignedRange()
        lo = [float(v) for v in bbox.GetMin()]
        hi = [float(v) for v in bbox.GetMax()]
        prims = [p.GetPath().pathString for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        report = {
            "input_obj": str(INPUT),
            "output_usd": str(OUTPUT),
            "usd_size_bytes": OUTPUT.stat().st_size,
            "default_prim": root.GetPath().pathString,
            "up_axis": up_axis,
            "meters_per_unit": meters_per_unit,
            "bbox_min_m": lo,
            "bbox_max_m": hi,
            "extent_m": [hi[i] - lo[i] for i in range(3)],
            "mesh_prim_count": len(prims),
            "mesh_prims": prims[:20],
            "converter_status": str(task.get_status()),
            "converter_error": task.get_error_message(),
        }
        REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("USD_VALIDATION", json.dumps(report, indent=2))
        return 0
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
