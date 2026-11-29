"""Shared data containers for the M1-A pipeline.

Every container documents its shape, dtype, units and coordinate frame.  The
module deliberately imports nothing from Isaac Sim so that it can be unit
tested with a plain CPython interpreter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transforms import CAMERA_OPTICAL_FRAME, Transform

DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE = "distance_to_image_plane"
SUPPORTED_DEPTH_TYPES = (DEPTH_TYPE_DISTANCE_TO_IMAGE_PLANE,)


@dataclass(frozen=True, eq=False)
class CameraIntrinsics:
    """Pinhole intrinsics for a ``(height, width)`` image.

    Pixel convention: ``u`` grows to the right and ``v`` grows downwards; the
    centre of the top-left pixel is ``(u=0, v=0)``.  ``fx``/``fy`` are in
    pixels, ``cx``/``cy`` are in pixels, and all quantities are finite.

    ``K`` is the usual 3x3 matrix::

        [[fx,  0, cx],
         [ 0, fy, cy],
         [ 0,  0,  1]]
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if not isinstance(self.width, (int, np.integer)) or int(self.width) <= 0:
            raise ValueError(f"width must be a positive integer, got {self.width!r}")
        if not isinstance(self.height, (int, np.integer)) or int(self.height) <= 0:
            raise ValueError(f"height must be a positive integer, got {self.height!r}")
        for name in ("fx", "fy", "cx", "cy"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if float(self.fx) <= 0.0 or float(self.fy) <= 0.0:
            raise ValueError(f"fx and fy must be positive, got fx={self.fx}, fy={self.fy}")
        if not (0.0 <= float(self.cx) <= float(self.width)):
            raise ValueError(f"cx must lie in [0, width], got cx={self.cx}, width={self.width}")
        if not (0.0 <= float(self.cy) <= float(self.height)):
            raise ValueError(f"cy must lie in [0, height], got cy={self.cy}, height={self.height}")
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))
        object.__setattr__(self, "fx", float(self.fx))
        object.__setattr__(self, "fy", float(self.fy))
        object.__setattr__(self, "cx", float(self.cx))
        object.__setattr__(self, "cy", float(self.cy))

    @property
    def K(self) -> np.ndarray:
        """3x3 camera matrix as float64."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "K": self.K.tolist(),
            "units": "pixels",
            "pixel_convention": "u right, v down, integer coordinates at pixel centres",
        }


@dataclass(eq=False)
class RGBDFrame:
    """One registered RGB-D frame.

    Parameters
    ----------
    rgb:
        ``(H, W, 3)`` uint8 sRGB image (no alpha channel).
    depth:
        ``(H, W)`` float32 depth in **metres**.  ``depth_type`` records the
        geometric meaning; only ``distance_to_image_plane`` is supported by
        this version.
    intrinsics:
        :class:`CameraIntrinsics` for the same ``(H, W)``.
    camera_pose:
        ``T_world_from_camera_optical`` (or another named target frame).  Its
        ``from_frame`` must be ``camera_optical``.
    timestamp:
        Wall-clock seconds since the Unix epoch (float).
    frame_id:
        Human-readable frame identifier, e.g. ``"cube_front"``.
    depth_type:
        Must be ``"distance_to_image_plane"`` for this version.
    """

    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: CameraIntrinsics
    camera_pose: Transform
    timestamp: float
    frame_id: str
    depth_type: str

    def __post_init__(self) -> None:
        rgb = np.asarray(self.rgb)
        depth = np.asarray(self.depth)
        if rgb.dtype != np.uint8:
            raise TypeError(f"rgb must be uint8, got {rgb.dtype}")
        if depth.dtype != np.float32:
            raise TypeError(f"depth must be float32 metres, got {depth.dtype}")
        if depth.ndim != 2:
            raise ValueError(f"depth must have shape (H, W), got {depth.shape}")
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must have shape (H, W, 3), got {rgb.shape}")
        if rgb.shape[:2] != depth.shape:
            raise ValueError(f"rgb shape {rgb.shape[:2]} does not match depth shape {depth.shape}")
        if not isinstance(self.intrinsics, CameraIntrinsics):
            raise TypeError("intrinsics must be a CameraIntrinsics instance")
        if (self.intrinsics.height, self.intrinsics.width) != depth.shape:
            raise ValueError(
                f"intrinsics (H={self.intrinsics.height}, W={self.intrinsics.width}) "
                f"does not match depth shape {depth.shape}"
            )
        if not isinstance(self.camera_pose, Transform):
            raise TypeError("camera_pose must be a Transform instance")
        if self.camera_pose.from_frame != CAMERA_OPTICAL_FRAME:
            raise ValueError(
                f"camera_pose.from_frame must be {CAMERA_OPTICAL_FRAME!r}, "
                f"got {self.camera_pose.from_frame!r}"
            )
        if self.depth_type not in SUPPORTED_DEPTH_TYPES:
            raise ValueError(
                f"unsupported depth_type {self.depth_type!r}; supported: {SUPPORTED_DEPTH_TYPES}. "
                "A plain z-depth map would need a different unprojection formula."
            )
        timestamp = float(self.timestamp)
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError(f"timestamp must be finite and non-negative, got {timestamp!r}")
        if not isinstance(self.frame_id, str) or not self.frame_id:
            raise ValueError("frame_id must be a non-empty string")
        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "timestamp", timestamp)

    @property
    def height(self) -> int:
        return int(self.depth.shape[0])

    @property
    def width(self) -> int:
        return int(self.depth.shape[1])


@dataclass(eq=False)
class PointCloud:
    """Coloured point cloud in a named frame.

    Parameters
    ----------
    points:
        ``(N, 3)`` float32, metres.
    colors:
        ``(N, 3)`` uint8 RGB, one colour per point.
    coordinate_frame:
        Name of the frame the points are expressed in (``"camera_optical"`` or
        ``"world"`` for M1-A).
    timestamp:
        Wall-clock seconds since the Unix epoch, inherited from the RGB-D frame.
    """

    points: np.ndarray
    colors: np.ndarray
    coordinate_frame: str
    timestamp: float

    def __post_init__(self) -> None:
        points = np.asarray(self.points)
        colors = np.asarray(self.colors)
        if points.dtype != np.float32:
            raise TypeError(f"points must be float32, got {points.dtype}")
        if colors.dtype != np.uint8:
            raise TypeError(f"colors must be uint8, got {colors.dtype}")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {points.shape}")
        if colors.shape != points.shape:
            raise ValueError(f"colors shape {colors.shape} does not match points shape {points.shape}")
        if not np.all(np.isfinite(points)):
            raise ValueError("points contain non-finite values")
        if not isinstance(self.coordinate_frame, str) or not self.coordinate_frame:
            raise ValueError("coordinate_frame must be a non-empty string")
        timestamp = float(self.timestamp)
        if not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError(f"timestamp must be finite and non-negative, got {timestamp!r}")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "timestamp", timestamp)

    @property
    def size(self) -> int:
        return int(self.points.shape[0])

    def __len__(self) -> int:
        return self.size
