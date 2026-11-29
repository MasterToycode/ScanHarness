"""Deterministic multi-view camera positions around a static target.

The long axis is inferred from the target's world-space bounding box unless the
caller explicitly overrides it.  No assumption that the aircraft is X-aligned is
baked in: the same generator works for a Y- or Z-long target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ViewpointConfig:
    """Configuration for the 3-station + 2-end-view layout.

    ``stations_fraction`` is measured from the bbox centre along the inferred
    long axis, in units of half the bbox length.  Positive fractions point
    toward the +axis side (nose for the current aircraft asset).
    """

    distance_m: float = 0.65
    elevation_deg: float = 25.0
    azimuths_deg: tuple[float, ...] = (45.0, 135.0, 225.0, 315.0)
    stations_fraction: tuple[float, ...] = (0.55, 0.0, -0.55)
    station_labels: tuple[str, ...] = ("front", "mid", "rear")
    end_distance_m: float = 0.65
    end_elevation_deg: float = 12.0
    long_axis: str = "auto"  # auto | x | y | z
    ground_clearance_m: float = 0.12

    def validate(self) -> None:
        if self.distance_m <= 0.0:
            raise ValueError("distance_m must be positive")
        if self.end_distance_m <= 0.0:
            raise ValueError("end_distance_m must be positive")
        if not 0.0 < self.elevation_deg < 89.0:
            raise ValueError("elevation_deg must be in (0, 89)")
        if not 0.0 <= self.end_elevation_deg < 89.0:
            raise ValueError("end_elevation_deg must be in [0, 89)")
        if not self.azimuths_deg:
            raise ValueError("at least one azimuth is required")
        if len(self.stations_fraction) != len(self.station_labels):
            raise ValueError("stations_fraction and station_labels must have equal length")
        if self.long_axis not in {"auto", "x", "y", "z"}:
            raise ValueError("long_axis must be auto, x, y or z")
        if self.ground_clearance_m < 0.0:
            raise ValueError("ground_clearance_m must be non-negative")


@dataclass(frozen=True)
class ViewSpec:
    index: int
    view_id: str
    section: str
    eye_world_m: tuple[float, float, float]
    target_world_m: tuple[float, float, float]
    up_world_m: tuple[float, float, float]
    azimuth_deg: float | None
    elevation_deg: float
    distance_m: float

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "view_id": self.view_id,
            "section": self.section,
            "eye_world_m": list(self.eye_world_m),
            "target_world_m": list(self.target_world_m),
            "up_world_m": list(self.up_world_m),
            "azimuth_deg": self.azimuth_deg,
            "elevation_deg": self.elevation_deg,
            "distance_m": self.distance_m,
        }


@dataclass(frozen=True)
class ViewpointLayout:
    views: tuple[ViewSpec, ...]
    center_world_m: tuple[float, float, float]
    extent_m: tuple[float, float, float]
    long_axis_name: str
    long_axis_world: tuple[float, float, float]
    side_axis_world: tuple[float, float, float]
    up_world: tuple[float, float, float]

    def as_dict(self) -> dict:
        return {
            "view_count": len(self.views),
            "center_world_m": list(self.center_world_m),
            "extent_m": list(self.extent_m),
            "long_axis_name": self.long_axis_name,
            "long_axis_world": list(self.long_axis_world),
            "side_axis_world": list(self.side_axis_world),
            "up_world": list(self.up_world),
            "views": [v.as_dict() for v in self.views],
        }


def _unit(vec: np.ndarray, name: str) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        raise ValueError(f"{name} must be non-zero")
    return vec / norm


def _select_long_axis(extent: np.ndarray, override: str) -> tuple[str, np.ndarray]:
    if override == "auto":
        index = int(np.argmax(extent))
        name = "xyz"[index]
    else:
        name = override
        index = "xyz".index(name)
    if extent[index] <= 0.0:
        raise ValueError("target has zero extent along the selected long axis")
    return name, np.eye(3)[index]


def generate_viewpoints(
    bounds_min: Iterable[float],
    bounds_max: Iterable[float],
    config: ViewpointConfig | None = None,
    *,
    up_world=(0.0, 0.0, 1.0),
    ground_z_m: float = 0.0,
) -> ViewpointLayout:
    """Generate the 3x4 station views plus nose/tail end views."""
    config = config or ViewpointConfig()
    config.validate()

    lo = np.asarray(bounds_min, dtype=np.float64).reshape(3)
    hi = np.asarray(bounds_max, dtype=np.float64).reshape(3)
    if np.any(hi <= lo):
        raise ValueError("bounds_max must be greater than bounds_min")
    center = (lo + hi) / 2.0
    extent = hi - lo
    long_name, long_axis = _select_long_axis(extent, config.long_axis)

    up = _unit(np.asarray(up_world, dtype=np.float64), "up_world")
    if abs(float(np.dot(up, long_axis))) > 0.95:
        raise ValueError("up_world must not be parallel to the long axis")
    side = _unit(np.cross(up, long_axis), "side axis")

    half_length = float(extent["xyz".index(long_name)]) / 2.0
    ground_clearance = float(config.ground_clearance_m)
    views: list[ViewSpec] = []

    def add_view(section: str, view_id: str, target: np.ndarray, direction: np.ndarray,
                 distance: float, elevation_deg: float, azimuth_deg: float | None) -> None:
        elevation = np.deg2rad(float(elevation_deg))
        eye = target + distance * (
            np.cos(elevation) * direction + np.sin(elevation) * up
        )
        if float(eye[2]) < ground_z_m + ground_clearance:
            raise ValueError(
                f"view {view_id} eye z={eye[2]:.3f} m is below ground clearance "
                f"({ground_z_m + ground_clearance:.3f} m)"
            )
        views.append(
            ViewSpec(
                index=len(views),
                view_id=view_id,
                section=section,
                eye_world_m=tuple(float(v) for v in eye),
                target_world_m=tuple(float(v) for v in target),
                up_world_m=tuple(float(v) for v in up),
                azimuth_deg=None if azimuth_deg is None else float(azimuth_deg),
                elevation_deg=float(elevation_deg),
                distance_m=float(distance),
            )
        )

    for fraction, label in zip(config.stations_fraction, config.station_labels):
        station = center + float(fraction) * half_length * long_axis
        for azimuth in config.azimuths_deg:
            azimuth_rad = np.deg2rad(float(azimuth))
            direction = (
                np.cos(azimuth_rad) * long_axis
                + np.sin(azimuth_rad) * side
            )
            view_id = f"{label}_az{int(round(float(azimuth))) % 360:03d}"
            add_view(
                section=label,
                view_id=view_id,
                target=station,
                direction=_unit(direction, "view direction"),
                distance=config.distance_m,
                elevation_deg=config.elevation_deg,
                azimuth_deg=float(azimuth),
            )

    nose_center = center + half_length * long_axis
    tail_center = center - half_length * long_axis
    add_view(
        section="nose",
        view_id="nose_end",
        target=nose_center,
        direction=long_axis,
        distance=config.end_distance_m,
        elevation_deg=config.end_elevation_deg,
        azimuth_deg=0.0,
    )
    add_view(
        section="tail",
        view_id="tail_end",
        target=tail_center,
        direction=-long_axis,
        distance=config.end_distance_m,
        elevation_deg=config.end_elevation_deg,
        azimuth_deg=180.0,
    )

    expected = len(config.stations_fraction) * len(config.azimuths_deg) + 2
    if len(views) != expected:
        raise RuntimeError(f"internal viewpoint count error: {len(views)} != {expected}")

    return ViewpointLayout(
        views=tuple(views),
        center_world_m=tuple(float(v) for v in center),
        extent_m=tuple(float(v) for v in extent),
        long_axis_name=long_name,
        long_axis_world=tuple(float(v) for v in long_axis),
        side_axis_world=tuple(float(v) for v in side),
        up_world=tuple(float(v) for v in up),
    )
