"""Create an independent S=3 aircraft USD by referencing the S=1 asset.

The source USD is never modified.  The referenced mesh is placed under a
single parent Xform so the scale is applied exactly once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parents[1]
SOURCE_USD = ROOT / "assets" / "aircraft_fuselage" / "isaac" / "aircraft_fuselage.usd"
OUTPUT_USD = ROOT / "assets" / "aircraft_fuselage_s3.usd"
REPORT_JSON = ROOT / "assets" / "aircraft_fuselage_s3_validation.json"


def _bbox(stage, prim_path: str):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()
    return list(box.GetMin()), list(box.GetMax())


def _trace(message: str) -> None:
    path = ROOT / "runs" / "build_s3_trace.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def main() -> int:
    _trace("start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_USD)
    parser.add_argument("--output", type=Path, default=OUTPUT_USD)
    parser.add_argument("--scale", type=float, default=3.0)
    args = parser.parse_args()

    app = SimulationApp({"headless": True})
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom

        if not args.source.is_file():
            raise FileNotFoundError(args.source)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output}")

        source_stage = Usd.Stage.Open(str(args.source))
        _trace("source opened")
        src_min, src_max = _bbox(source_stage, "/World")
        _trace(f"source bbox {src_min} {src_max}")

        stage = Usd.Stage.CreateNew(str(args.output))
        _trace("output stage created")
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        parent = UsdGeom.Xform.Define(stage, "/World/AircraftFuselage_S3")
        # Copy the source geometry (and its local looks) under one parent.  A
        # reference is avoided here because the source stage's default prim
        # cannot be re-rooted reliably while preserving its world transform.
        Sdf.CopySpec(
            source_stage.GetRootLayer(),
            "/World",
            stage.GetRootLayer(),
            "/World/AircraftFuselage_S3/Geometry",
        )
        _trace("copied spec")
        xform = UsdGeom.Xformable(parent.GetPrim())
        scale_op = xform.AddScaleOp()
        scale_op.Set(Gf.Vec3f(args.scale, args.scale, args.scale))
        translate_op = xform.AddTranslateOp()

        # Measure with zero translation, then put the scaled bottom on z=0 and
        # keep the longitudinal/lateral centre at x=y=0.
        stage.Save()
        _trace("saved stage")
        measure = Usd.Stage.Open(str(args.output))
        min0, max0 = _bbox(measure, "/World/AircraftFuselage_S3")
        _trace(f"zero bbox {min0} {max0}")
        cx = 0.5 * (min0[0] + max0[0])
        cy = 0.5 * (min0[1] + max0[1])
        translate_op.Set(Gf.Vec3d(-cx / args.scale, -cy / args.scale, -min0[2] / args.scale))
        stage.Save()
        measure = Usd.Stage.Open(str(args.output))
        min1, max1 = _bbox(measure, "/World/AircraftFuselage_S3")
        extent = [max1[i] - min1[i] for i in range(3)]
        report = {
            "source_usd": str(args.source),
            "source_never_modified": True,
            "output_usd": str(args.output),
            "scale": args.scale,
            "up_axis": UsdGeom.GetStageUpAxis(measure),
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(measure),
            "source_bbox_min_m": src_min,
            "source_bbox_max_m": src_max,
            "s1_extent_m": [src_max[i] - src_min[i] for i in range(3)],
            "s3_bbox_min_m": min1,
            "s3_bbox_max_m": max1,
            "s3_extent_m": extent,
            "expected_extent_m": [3.0 * (src_max[i] - src_min[i]) for i in range(3)],
            "bottom_on_ground": abs(min1[2]) < 1e-5,
            "relative_extent_error": [
                abs(extent[i] - 3.0 * (src_max[i] - src_min[i])) / (3.0 * (src_max[i] - src_min[i]))
                for i in range(3)
            ],
        }
        REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return 0
    except Exception as exc:
        import traceback
        _trace("EXCEPTION " + repr(exc))
        _trace(traceback.format_exc())
        raise
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
