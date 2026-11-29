"""Static M1-A scene: ground plane, dome light and one known-size cube.

The baseline target is intentionally a primitive with exactly known dimensions
so the reconstructed cloud can be checked against ground truth.  The same module
also provides the ``MeshTargetSpec`` hook for an external USD asset (for example
an aircraft fuselage); the camera and geometry layers never depend on which
target is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PrimitiveTargetSpec:
    """A simple analytic target; only the cube is used by the M1-A baseline."""

    shape: str = "cube"  # cube | sphere | cylinder
    size_m: float = 0.6  # cube edge, sphere diameter, or cylinder diameter
    height_m: float | None = None  # cylinder height; defaults to size_m
    center_world_m: tuple[float, float, float] = (0.0, 0.0, 0.3)
    color: str = "steelblue"


@dataclass(frozen=True)
class MeshTargetSpec:
    """Reference an external USD asset as the target.

    ``usd_path`` is deliberately caller-supplied: no aircraft asset is baked
    into this repository.  The asset is referenced under an Xform so its own
    transform is not modified.
    """

    usd_path: str | Path | None = None
    prim_path: str = "/World/TargetMesh"
    center_world_m: tuple[float, float, float] = (0.0, 0.0, 0.3)
    orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0)


def build_primitive_target(
    spec: PrimitiveTargetSpec | None = None,
    path: str = "/World/TargetPrimitive",
):
    """Create a cube, sphere or cylinder and return its Isaac wrapper."""
    from isaacsim.core.experimental.objects import Cube, Cylinder, Sphere

    spec = spec or PrimitiveTargetSpec()
    if spec.size_m <= 0.0:
        raise ValueError("size_m must be positive")
    position = np.asarray([spec.center_world_m], dtype=np.float64)
    if spec.shape == "cube":
        return Cube(path, sizes=spec.size_m, colors=spec.color, positions=position)
    if spec.shape == "sphere":
        return Sphere(path, radii=spec.size_m / 2.0, colors=spec.color, positions=position)
    if spec.shape == "cylinder":
        height = spec.size_m if spec.height_m is None else float(spec.height_m)
        if height <= 0.0:
            raise ValueError("height_m must be positive")
        return Cylinder(
            path,
            radii=spec.size_m / 2.0,
            heights=height,
            colors=spec.color,
            positions=position,
        )
    raise ValueError(f"unsupported primitive shape {spec.shape!r}; expected cube, sphere or cylinder")


def build_mesh_target(spec: MeshTargetSpec | None = None):
    """Reference ``spec.usd_path`` under an Xform and set its world pose/scale.

    The referred asset must contain a default prim or a prim that the stage can
    resolve.  This is the only hook needed to swap the cube for an aircraft
    fuselage; the camera and geometry layers are asset-agnostic.
    """
    if spec is None or spec.usd_path is None:
        raise ValueError("MeshTargetSpec.usd_path is required")
    usd_path = Path(spec.usd_path)
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD target does not exist: {usd_path}")
    if not spec.prim_path.startswith("/"):
        raise ValueError("prim_path must be an absolute USD path")

    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("no active USD stage; build the scene after SimulationApp boot")
    xform = UsdGeom.Xform.Define(stage, spec.prim_path)
    prim = xform.GetPrim()
    prim.GetReferences().AddReference(usd_path.resolve().as_posix())

    q = np.asarray(spec.orientation_wxyz, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-9:
        raise ValueError("orientation_wxyz must be a finite non-zero wxyz quaternion")
    q /= np.linalg.norm(q)

    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*map(float, spec.center_world_m)))
    xformable.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    xformable.AddScaleOp().Set(Gf.Vec3f(*map(float, spec.scale_xyz)))
    return xformable


@dataclass(frozen=True)
class SceneSpec:
    """Metric description of the M1-A scene (Isaac world frame, metres)."""

    cube_size_m: float = 0.6
    cube_center_world_m: tuple[float, float, float] = (0.0, 0.0, 0.3)
    ground_size_m: float = 6.0
    light_intensity: float = 1000.0
    cube_color: str = "steelblue"


def build_scene(spec: SceneSpec | None = None) -> dict:
    """Create the static cube scene and return the created prims by role."""
    from isaacsim.core.experimental.objects import DomeLight, GroundPlane

    spec = spec or SceneSpec()
    if spec.cube_size_m <= 0.0:
        raise ValueError("cube_size_m must be positive")

    dome = DomeLight("/World/DomeLight")
    dome.set_intensities(spec.light_intensity)
    ground = GroundPlane(
        "/World/Ground",
        sizes=spec.ground_size_m,
        colors="gray",
        templates=None,
        positions=np.array([[0.0, 0.0, 0.0]]),
    )
    cube = build_primitive_target(
        PrimitiveTargetSpec(
            shape="cube",
            size_m=spec.cube_size_m,
            center_world_m=spec.cube_center_world_m,
            color=spec.cube_color,
        ),
        path="/World/TargetCube",
    )
    return {"dome_light": dome, "ground": ground, "target_cube": cube}


@dataclass(frozen=True)
class AircraftSceneSpec:
    """Static aircraft scene for M1-B0 (one fixed RGB-D camera, one target)."""

    usd_path: str | Path | None = None
    prim_path: str = "/World/Aircraft"
    center_world_m: tuple[float, float, float] = (0.0, 0.0, 0.35)
    orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    ground_size_m: float = 6.0
    light_intensity: float = 1000.0
    ground_color: str = "gray"


def build_aircraft_scene(spec: AircraftSceneSpec | None = None) -> dict:
    """Build the fixed aircraft scene from an already-converted USD asset.

    The aircraft USD is referenced under ``spec.prim_path``.  Its local frame
    must be metres with +X toward the nose, +Y lateral and +Z up (the GT frame
    produced by ``scripts/build_aircraft_gt.py``).
    """
    from isaacsim.core.experimental.objects import DomeLight, GroundPlane

    spec = spec or AircraftSceneSpec()
    if spec.usd_path is None:
        raise ValueError("AircraftSceneSpec.usd_path is required")
    if spec.ground_size_m <= 0.0:
        raise ValueError("ground_size_m must be positive")

    dome = DomeLight("/World/DomeLight")
    dome.set_intensities(spec.light_intensity)
    ground = GroundPlane(
        "/World/Ground",
        sizes=spec.ground_size_m,
        colors=spec.ground_color,
        templates=None,
        positions=np.array([[0.0, 0.0, 0.0]]),
    )
    target = build_mesh_target(
        MeshTargetSpec(
            usd_path=spec.usd_path,
            prim_path=spec.prim_path,
            center_world_m=spec.center_world_m,
            orientation_wxyz=spec.orientation_wxyz,
        )
    )
    return {"dome_light": dome, "ground": ground, "target_aircraft": target}
