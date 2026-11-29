"""Author world-space point clouds as lightweight USD ``Points`` prims.

Only one prim per cloud is created; subsequent updates replace the point,
colour, width and extent arrays.  Points are always in the world frame and the
containing Xform has an identity transform, so they must never be parented
under the scaled aircraft asset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from pxr import Gf, UsdGeom, Vt


@dataclass(frozen=True)
class PointCloudArrays:
    points: np.ndarray
    colors: np.ndarray

    def __post_init__(self) -> None:
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        if self.colors.shape != self.points.shape:
            raise ValueError("colors must have the same shape as points")
        if not np.isfinite(self.points).all():
            raise ValueError("points must be finite")


def _extent(points: np.ndarray, margin_m: float = 1e-4) -> tuple[Gf.Vec3f, Gf.Vec3f]:
    lo = np.min(points, axis=0) - margin_m
    hi = np.max(points, axis=0) + margin_m
    return Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))


class UsdPointCloudVisualizer:
    """One reusable USD Points prim per named cloud."""

    def __init__(self, stage, root_path: str = "/World/Visualization") -> None:
        self.stage = stage
        self.root_path = root_path.rstrip("/")
        UsdGeom.Xform.Define(stage, self.root_path)
        self._prims: dict[str, UsdGeom.Points] = {}
        self._widths: dict[str, float] = {}

    def _prim(self, name: str, width_m: float) -> UsdGeom.Points:
        if name in self._prims:
            if width_m != self._widths[name]:
                self._widths[name] = float(width_m)
            return self._prims[name]
        path = f"{self.root_path}/{name}"
        prim = UsdGeom.Points.Define(self.stage, path)
        prim.CreatePointsAttr(Vt.Vec3fArray())
        prim.CreateDisplayColorAttr(Vt.Vec3fArray())
        color_attr = prim.GetDisplayColorAttr()
        if color_attr is not None:
            color_attr.SetMetadata("interpolation", "vertex")
        prim.CreateWidthsAttr(Vt.FloatArray())
        prim.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        prim.CreateExtentAttr(Vt.Vec3fArray())
        self._prims[name] = prim
        self._widths[name] = float(width_m)
        return prim

    def update(self, name: str, cloud: PointCloudArrays, *, width_m: float = 0.003) -> None:
        if cloud.points.shape[0] == 0:
            self.clear(name)
            return
        prim = self._prim(name, width_m)
        prim.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(cloud.points.astype(np.float32)))
        prim.GetDisplayColorAttr().Set(
            Vt.Vec3fArray.FromNumpy(cloud.colors.astype(np.float32) / 255.0)
        )
        prim.GetWidthsAttr().Set(Vt.FloatArray([float(width_m)] * len(cloud.points)))
        lo, hi = _extent(cloud.points)
        prim.GetExtentAttr().Set(Vt.Vec3fArray([lo, hi]))

    def clear(self, name: str) -> None:
        prim = self._prims.get(name)
        if prim is not None:
            prim.GetPointsAttr().Set(Vt.Vec3fArray())
            prim.GetDisplayColorAttr().Set(Vt.Vec3fArray())
            prim.GetWidthsAttr().Set(Vt.FloatArray())
            prim.GetExtentAttr().Set(Vt.Vec3fArray())

    def cloud_path(self, name: str) -> str:
        return f"{self.root_path}/{name}"
